"""Unit tests for teacher-free weight edits. No GPU and no hub downloads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.distill.screen import generate_jobs, method_needs_teacher, run_chain_method
from tardigrad.edit.accounting import estimate_edit_gpu_hours
from tardigrad.edit.components import Component, iter_components, parameter_count, snapshot_state, zero_ablation
from tardigrad.edit.data import TRAIN_SEED, VAL_SEED, _procedural, assert_allowed_split, parse_gsm_answer
from tardigrad.edit.edits import (
    ablate_component_weights,
    bake_steering,
    orthogonalize_module,
    project_out,
    refit_linear,
    region_swap,
    targeted_finetune,
)
from tardigrad.edit.guard import regression_guard
from tardigrad.edit.localize import TokenBatch, localize
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.report import write_heatmap
from tardigrad.eval import SPLIT_SEEDS


def _tiny_llama() -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def test_project_out_removes_the_direction():
    weight = torch.randn(5, 4)
    direction = torch.randn(5)
    unit = direction / torch.linalg.vector_norm(direction)
    projected = project_out(weight, direction)
    assert torch.allclose(projected.T @ unit, torch.zeros(4), atol=1e-5)
    assert projected.shape == weight.shape


def test_bake_steering_matches_the_mean_input():
    weight = torch.randn(5, 4)
    direction = torch.randn(5)
    unit = direction / torch.linalg.vector_norm(direction)
    mean_input = torch.randn(4)
    alpha = 1.5
    baked = bake_steering(weight, direction, alpha, mean_input)
    expected = weight @ mean_input + alpha * unit
    assert torch.allclose(baked @ mean_input, expected, atol=1e-5)


def test_refit_reduces_error_and_respects_the_cap():
    torch.manual_seed(0)
    weight = torch.randn(4, 6)
    keys = torch.randn(6, 8)
    values = torch.randn(4, 8)
    solved = refit_linear(weight, keys, values, lam=0.0, max_relative_delta=None)
    before = torch.linalg.vector_norm(weight @ keys - values)
    after = torch.linalg.vector_norm(solved @ keys - values)
    assert float(after) < float(before)

    capped = refit_linear(weight, keys, values, lam=0.0, max_relative_delta=0.05)
    relative = torch.linalg.vector_norm(capped - weight) / torch.linalg.vector_norm(weight)
    assert float(relative) <= 0.05 + 1e-5


def test_refit_preserve_keeps_general_outputs_closer():
    torch.manual_seed(1)
    weight = torch.randn(4, 6)
    keys = torch.randn(6, 8)
    values = torch.randn(4, 8)
    preserve = torch.randn(6, 5)
    free = refit_linear(weight, keys, values, preserve=None, lam=0.0, preserve_weight=0.0, max_relative_delta=None)
    held = refit_linear(weight, keys, values, preserve=preserve, lam=0.0, preserve_weight=100.0, max_relative_delta=None)
    free_hold = torch.linalg.vector_norm((free - weight) @ preserve)
    held_hold = torch.linalg.vector_norm((held - weight) @ preserve)
    assert float(held_hold) < float(free_hold)
    assert float(torch.linalg.vector_norm(held - weight)) < float(torch.linalg.vector_norm(free - weight))


def test_zero_ablation_hook_restores_the_model():
    torch.manual_seed(2)
    model = _tiny_llama()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    ids = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        base = model(input_ids=ids).logits.clone()
        with zero_ablation(model, Component("mlp", 0)):
            changed = model(input_ids=ids).logits.clone()
        restored = model(input_ids=ids).logits.clone()
    assert not torch.allclose(base, changed)
    assert torch.equal(base, restored)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_head_ablation_zeros_only_that_slice():
    model = _tiny_llama()
    before = parameter_count(model)
    keys = list(model.state_dict())
    other = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    ablate_component_weights(model, [Component("head", 0, 1)])
    updated = model.model.layers[0].self_attn.o_proj.weight
    assert torch.equal(updated[:, 8:16], torch.zeros_like(updated[:, 8:16]))
    assert torch.equal(updated[:, :8], other[:, :8])
    assert torch.equal(updated[:, 16:], other[:, 16:])
    assert parameter_count(model) == before
    assert list(model.state_dict()) == keys


def test_region_swap_replaces_or_averages_one_block():
    student = _tiny_llama()
    donor = _tiny_llama()
    with torch.no_grad():
        student.model.layers[0].mlp.down_proj.weight.zero_()
        donor.model.layers[0].mlp.down_proj.weight.fill_(2)
        untouched = student.model.layers[1].mlp.down_proj.weight.detach().clone()
    region_swap(student, donor, [Component("mlp", 0)], alpha=1.0)
    assert torch.allclose(student.model.layers[0].mlp.down_proj.weight, torch.full_like(untouched, 2))
    assert torch.equal(student.model.layers[1].mlp.down_proj.weight, untouched)

    with torch.no_grad():
        student.model.layers[0].mlp.down_proj.weight.zero_()
    region_swap(student, donor, [Component("mlp", 0)], alpha=0.5)
    assert torch.allclose(student.model.layers[0].mlp.down_proj.weight, torch.ones_like(untouched))


def test_region_swap_attn_only():
    student = _tiny_llama()
    donor = _tiny_llama()
    with torch.no_grad():
        student.model.layers[0].self_attn.q_proj.weight.zero_()
        donor.model.layers[0].self_attn.q_proj.weight.fill_(3)
        student.model.layers[0].mlp.down_proj.weight.zero_()
        donor.model.layers[0].mlp.down_proj.weight.fill_(9)
    changed = region_swap(student, donor, [Component("attn", 0)], alpha=1.0)
    assert torch.allclose(student.model.layers[0].self_attn.q_proj.weight, torch.full_like(student.model.layers[0].self_attn.q_proj.weight, 3))
    assert student.model.layers[0].mlp.down_proj.weight.sum() == 0
    assert any("self_attn.q_proj" in name for name in changed)
    assert not any(".mlp." in name for name in changed)


def test_targeted_finetune_trains_one_mlp_and_keeps_the_count():
    torch.manual_seed(3)
    model = _tiny_llama()
    before = parameter_count(model)
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if "layers.0.mlp." not in name
    }
    ids = torch.randint(0, 128, (6,))
    labels = ids.clone()
    labels[:2] = -100
    batch = {"input_ids": ids, "labels": labels}
    result = targeted_finetune(
        model,
        [batch],
        [Component("mlp", 0)],
        PassLedger(),
        steps=25,
        lr=0.2,
    )
    assert result["losses"][-1] < result["losses"][0]
    assert parameter_count(model) == before
    for name, param in model.named_parameters():
        if name in frozen:
            assert torch.equal(param, frozen[name])


def test_orthogonalize_module_removes_the_write():
    model = _tiny_llama()
    linear = model.model.layers[0].mlp.down_proj
    direction = torch.randn(linear.out_features)
    unit = direction / torch.linalg.vector_norm(direction)
    leftover = orthogonalize_module(linear, direction)
    probe = torch.randn(4, linear.in_features)
    written = torch.nn.functional.linear(probe, linear.weight)
    assert abs(leftover) < 1e-4
    assert torch.allclose(written @ unit, torch.zeros(4), atol=1e-4)


def test_localize_covers_every_component_and_restores_logits():
    torch.manual_seed(4)
    model = _tiny_llama()
    ids = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        before = model(input_ids=ids).logits.clone()
    comps = iter_components(model)
    item = TokenBatch(
        skill="toy",
        split="train",
        input_ids=torch.randint(0, 128, (6,)),
        prompt_len=3,
        corrupted_ids=torch.randint(0, 128, (6,)),
        corrupted_prompt_len=3,
    )
    ledger = PassLedger()
    report = localize(model, {"toy": [item]}, comps, ledger, top_k=4)
    rows = report["skills"]["toy"]["components"]
    assert {row["name"] for row in rows} == {comp.name for comp in comps}
    validation = report["skills"]["toy"]["attribution_validation"]
    for key, value in validation.items():
        if key == "k":
            continue
        assert value == value
        assert -1.0 <= value <= 1.0
    assert ledger.forward_passes > 0
    assert ledger.backward_passes > 0
    with torch.no_grad():
        after = model(input_ids=ids).logits.clone()
    assert torch.equal(before, after)


def test_guard_rejects_regressions_and_accepts_a_tie():
    worse = regression_guard(
        {"procedural": [1.0, 1.0, 1.0, 1.0]},
        {"procedural": [0.0, 0.0, 0.0, 0.0]},
        {"procedural": True},
    )
    assert worse["advance"] is False
    ppl = regression_guard(
        {"general_ppl": [2.0, 2.0, 2.1, 1.9]},
        {"general_ppl": [3.0, 3.0, 3.1, 2.9]},
        {"general_ppl": False},
    )
    assert ppl["advance"] is False
    tie = regression_guard(
        {"procedural": [1.0, 0.0, 1.0], "general_ppl": [2.0, 2.0, 2.0]},
        {"procedural": [1.0, 0.0, 1.0], "general_ppl": [2.0, 2.0, 2.0]},
        {"procedural": True, "general_ppl": False},
    )
    assert tie["advance"] is True


def test_procedural_pools_stay_off_the_eval_splits():
    train = _procedural("train", 6, 0)
    val = _procedural("val", 6, 0)
    assert {row.prompt for row in train}.isdisjoint({row.prompt for row in val})
    assert TRAIN_SEED not in SPLIT_SEEDS.values()
    assert VAL_SEED not in SPLIT_SEEDS.values()
    with pytest.raises(ValueError):
        assert_allowed_split("test")
    assert parse_gsm_answer("work\n#### 42") == "42"


def test_screen_skips_teacher_and_generate_for_edits():
    assert method_needs_teacher({"kind": "edit", "source": "teacher"}) is False
    jobs = generate_jobs(
        [
            {"name": "map", "kind": "edit", "source": "teacher"},
            {
                "name": "stack",
                "kind": "chain",
                "steps": [
                    {"source": "answer", "objective": "sft"},
                    {"kind": "edit", "edit": {"op": "direction_ablation"}},
                ],
            },
        ],
        [0],
    )
    assert len(jobs) == 1
    assert jobs[0][0]["name"] == "stack__0"
    assert jobs[0][1] == 0


def test_chain_dry_run_does_not_call_the_runner(tmp_path: Path):
    calls = []

    def run(cmd, log, dry):
        calls.append((cmd, log, dry))

    def eval_command(**kwargs):
        calls.append(kwargs)
        return ["python", "-m", "experiments.distill.evaluate"]

    run_chain_method(
        method={
            "name": "only_edit",
            "kind": "chain",
            "steps": [{"kind": "edit", "edit": {"op": "direction_ablation"}}],
        },
        out_dir=tmp_path,
        seeds=[0],
        budgets=[{"name": "matched", "max_steps": 1, "max_tokens": 1}],
        student_path="HuggingFaceTB/SmolLM2-135M-Instruct",
        train_cfg={},
        teacher_cfg={},
        data_cfg={"tasks": ["copy"], "variants": ["gold"]},
        quality_cfg={},
        common_generate=[],
        base_model="HuggingFaceTB/SmolLM2-135M-Instruct",
        eval_command=eval_command,
        eval_cfg={},
        split_name="selection",
        run=run,
        dry_run=True,
        skip_train=False,
        skip_eval=False,
        limit=0,
        forbidden_texts=[],
        ngram_n=8,
    )
    assert calls == []


def test_gpu_hour_estimate_matches_the_stage_config():
    estimate = estimate_edit_gpu_hours()
    assert estimate["hours"] == 6.47
    assert estimate["low_hours"] == 3.88
    assert estimate["high_hours"] == 10.35
    assert estimate["beam_expansions"] == 94
    text = Path("experiments/distill/configs/screen-stage1-edit.yaml").read_text()
    assert "6.47 GPU hours" in text
    assert "3.89 GPU hours" in text


def test_attribution_product_uses_the_activation_when_the_difference_is_unread():
    from tardigrad.edit.localize import _product

    clean = torch.tensor([1.0, 2.0])
    corrupt = torch.tensor([1.0, 5.0])
    grad = torch.tensor([3.0, 0.0])
    assert _product(clean, corrupt, grad) == pytest.approx(3.0)
    assert _product(clean, torch.tensor([0.0, 2.0]), grad) == pytest.approx(3.0)


def test_fit_pair_keeps_a_long_prompt_answer():
    from experiments.distill.edit_factor import _fit_pair

    class Tok:
        eos_token_id = 1

        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
            ids = [min(99, 2 + ord(ch)) for ch in text]
            if truncation and max_length is not None:
                ids = ids[: max_length]
            return {"input_ids": ids}

    full, prompt_len = _fit_pair(Tok(), "Q" * 200, "42", 32)
    answer = Tok()(" 42")["input_ids"]
    assert len(full) <= 32
    assert prompt_len < len(full)
    assert full[prompt_len:] == answer


def test_heatmap_writes_svg(tmp_path: Path):
    rows = [
        {"name": "L0.H0", "layer": 0, "zero_effect": 0.2},
        {"name": "L0.MLP", "layer": 0, "zero_effect": -0.1},
        {"name": "L0.LAYER", "layer": 0, "zero_effect": 0.0},
    ]
    path = tmp_path / "toy.svg"
    write_heatmap("toy", rows, path, n_heads=1)
    body = path.read_text()
    assert body.startswith("<svg")
    assert "L0.H0" in body


def test_stacked_edits_keep_the_parameter_count():
    model = _tiny_llama()
    before = parameter_count(model)
    keys = list(model.state_dict())
    direction = torch.randn(model.model.layers[0].mlp.down_proj.out_features)
    unit = direction / torch.linalg.vector_norm(direction)
    orthogonalize_module(model.model.layers[0].mlp.down_proj, direction)
    ablate_component_weights(model, [Component("mlp", 1)])
    probe = torch.randn(3, model.model.layers[0].mlp.down_proj.in_features)
    written = torch.nn.functional.linear(probe, model.model.layers[0].mlp.down_proj.weight)
    assert torch.allclose(written @ unit, torch.zeros(3), atol=1e-4)
    assert torch.equal(
        model.model.layers[1].mlp.down_proj.weight,
        torch.zeros_like(model.model.layers[1].mlp.down_proj.weight),
    )
    assert parameter_count(model) == before
    assert list(model.state_dict()) == keys


def test_repair_layers_follow_the_cut_and_do_not_wrap():
    from tardigrad.edit.heal import mix_batches, repair_layer_ids

    assert repair_layer_ids(4, [1], 2) == [2, 3]
    assert repair_layer_ids(4, [3], 2) == [3]
    with pytest.raises(ValueError):
        repair_layer_ids(4, [1], 0)
    general = [{"id": "g"}]
    skill = [{"id": "s"}]
    assert mix_batches(general, skill, 1.0) == general
    mixed = mix_batches(general, skill, 0.5)
    assert {row["id"] for row in mixed} == {"g", "s"}
    assert mix_batches(general, [], 0.5) == general


def test_heal_candidates_skip_layer_zero_by_default():
    """L0.MLP and the L0 heads are the default exclusion. An empty list keeps them."""
    from tardigrad.edit.beam import top_candidates
    from tardigrad.edit.heal import excluded_layers

    report = {
        "skills": {
            "procedural": {
                "components": [
                    {"name": "L0.MLP", "kind": "mlp", "layer": 0, "head": None, "zero_effect": 9.0},
                    {"name": "L0.H0", "kind": "head", "layer": 0, "head": 0, "zero_effect": 8.0},
                    {"name": "L1.MLP", "kind": "mlp", "layer": 1, "head": None, "zero_effect": 3.0},
                    {"name": "L2.H1", "kind": "head", "layer": 2, "head": 1, "zero_effect": 2.0},
                ]
            }
        }
    }
    assert excluded_layers({}) == (0,)
    assert excluded_layers({"exclude_layers": []}) == ()
    assert excluded_layers({"exclude_layers": [0, 1]}) == (0, 1)
    skipped = top_candidates(report, "procedural", 2, ("mlp", "head"), exclude_layers=excluded_layers({}))
    assert [comp.name for comp in skipped] == ["L1.MLP", "L2.H1"]
    kept = top_candidates(report, "procedural", 2, ("mlp", "head"), exclude_layers=excluded_layers({"exclude_layers": []}))
    assert [comp.name for comp in kept] == ["L0.MLP", "L0.H0"]


def test_credit_requires_the_guard_and_a_win_over_the_control():
    from tardigrad.edit.heal import credit_edit

    base = {"toy": [0.0]}
    repaired = {"toy": [1.0]}
    higher = {"toy": True}
    assert credit_edit(base, repaired, {"toy": [1.0]}, higher, {"advance": True}) is False
    assert credit_edit(base, repaired, {"toy": [0.0]}, higher, {"advance": True}) is True
    assert credit_edit(base, repaired, {"toy": [0.0]}, higher, {"advance": False}) is False


def test_beam_count_and_search_keep_chains_below_the_base():
    import random

    from tardigrad.edit.beam import chain_eval_count, matched_random, search_beam

    assert chain_eval_count(4, 2, 2) == 10
    assert chain_eval_count(8, 3, 3) == 47
    candidates = [Component("mlp", 0), Component("mlp", 1)]
    heldout_calls = {"n": 0}

    def evaluate(chain):
        return -1.0 if chain[-1].layer == 0 else -5.0

    def heldout(_chain):
        heldout_calls["n"] += 1
        return 0.0

    found = search_beam(candidates, beam=1, depth=1, evaluate=evaluate, base_score=0.0, source="map")
    assert heldout_calls["n"] == 0
    assert found["best_chain"][0].name == "L0.MLP"
    assert found["log"][0]["below_base"] is True
    assert found["frontier"]
    pool = [Component("mlp", index) for index in range(4)] + [Component("head", 0, index) for index in range(3)]
    chosen = [Component("mlp", 0), Component("head", 0, 0)]
    picked = matched_random(chosen, pool, random.Random(0), exclude={comp.name for comp in chosen})
    assert [comp.kind for comp in picked] == ["mlp", "head"]
    assert {comp.name for comp in picked}.isdisjoint({comp.name for comp in chosen})


def test_search_split_stays_off_train_val_and_the_eval_pools():
    from tardigrad.edit.data import SEARCH_SEED, SEARCH_TEXT, load_skill

    assert SEARCH_SEED not in SPLIT_SEEDS.values()
    assert_allowed_split("search")
    with pytest.raises(ValueError):
        assert_allowed_split("test")
    rows = load_skill("procedural", n_train=4, n_val=4, n_search=4, seed=0)
    pools = {split: {row.prompt for row in rows if row.split == split} for split in ("train", "val", "search")}
    assert all(len(pools[split]) == 4 for split in pools)
    assert pools["train"].isdisjoint(pools["val"])
    assert pools["train"].isdisjoint(pools["search"])
    assert pools["val"].isdisjoint(pools["search"])
    general = load_skill("general_ppl", n_train=4, n_val=4, n_search=4, seed=0)
    search_prompts = {row.prompt for row in general if row.split == "search"}
    train_prompts = {row.prompt for row in general if row.split == "train"}
    val_prompts = {row.prompt for row in general if row.split == "val"}
    assert search_prompts == set(SEARCH_TEXT[:4])
    assert search_prompts.isdisjoint(train_prompts)
    assert search_prompts.isdisjoint(val_prompts)


def test_heal_keeps_the_cut_and_trains_the_next_layer():
    from tardigrad.edit.heal import _apply_cut, run_ablate_and_heal

    biased = _tiny_llama()
    linear = biased.model.layers[0].mlp.down_proj
    linear.bias = nn.Parameter(torch.zeros(linear.out_features))
    mean = torch.arange(linear.out_features, dtype=torch.float32)
    _apply_cut(
        biased,
        "mean",
        [Component("mlp", 0)],
        means={"L0.MLP": mean},
        pack=None,
        donor=None,
        writers=("mlp",),
        max_layers=2,
        alpha=1.0,
    )
    assert torch.count_nonzero(linear.weight) == 0
    assert torch.allclose(linear.bias.detach().float(), mean)

    model = _tiny_llama()
    before = parameter_count(model)
    keys = list(model.state_dict())
    next_weight = model.model.layers[1].mlp.down_proj.weight.detach().clone()
    ids = torch.randint(0, 128, (8,))
    batch = {"input_ids": ids, "labels": ids.clone()}
    ledger = PassLedger()

    def score_fn():
        value = float(model.model.layers[1].mlp.down_proj.weight.detach().abs().mean())
        return {"toy": [value]}

    result = run_ablate_and_heal(
        model,
        components=[Component("mlp", 0)],
        mode="zero",
        batches=[batch],
        ledger=ledger,
        score_fn=score_fn,
        steps=5,
        lr=0.2,
        repair_k=1,
    )
    assert torch.count_nonzero(model.model.layers[0].mlp.down_proj.weight) == 0
    assert not torch.equal(model.model.layers[1].mlp.down_proj.weight, next_weight)
    assert parameter_count(model) == before
    assert list(model.state_dict()) == keys
    assert "raw_scores" in result and "edited_scores" in result and "control_scores" in result
    assert len(result["control_losses"]) == 5
    assert result["repair_layers"] == [1]
    assert ledger.optimizer_steps == 10


def test_heal_repairs_a_zeroed_mlp_and_the_control_stays_near_the_base():
    """SGD at the screen learning rate does not repair. Adam does.

    The no-cut control uses the same Adam steps and stays near the base loss.
    The returned weights are the repaired cut.
    """
    from tardigrad.edit.heal import run_ablate_and_heal

    torch.manual_seed(0)
    model = _tiny_llama()
    ids = torch.randint(1, 128, (16,))
    row = {"input_ids": ids, "labels": ids.clone()}
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _step in range(40):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids.unsqueeze(0), labels=ids.unsqueeze(0)).loss
        loss.backward()
        opt.step()
    model.eval()
    trained = snapshot_state(model)

    def current_loss() -> float:
        with torch.no_grad():
            return float(model(input_ids=ids.unsqueeze(0), labels=ids.unsqueeze(0)).loss)

    base_loss = current_loss()
    sgd_model = _tiny_llama()
    sgd_model.load_state_dict(trained)
    with torch.no_grad():
        sgd_model.model.layers[0].mlp.down_proj.weight.zero_()
    sgd = targeted_finetune(
        sgd_model,
        [row],
        [Component("layer", 1)],
        PassLedger(),
        steps=30,
        lr=1e-3,
        optimizer="sgd",
    )

    def score_fn():
        return {"toy": [current_loss()]}

    result = run_ablate_and_heal(
        model,
        components=[Component("mlp", 0)],
        mode="zero",
        batches=[row],
        ledger=PassLedger(),
        score_fn=score_fn,
        steps=30,
        lr=1e-3,
        repair_k=1,
    )
    assert result["optimizer"] == "adam"
    assert result["repair_losses"][-1] < 0.2 * result["repair_losses"][0]
    assert result["repair_losses"][-1] < sgd["losses"][-1]
    assert sgd["losses"][-1] > 0.5 * sgd["losses"][0]
    assert result["control_losses"][0] < base_loss * 5
    assert result["control_losses"][-1] < result["control_losses"][0] * 3
    assert torch.count_nonzero(model.model.layers[0].mlp.down_proj.weight) == 0
    saved = snapshot_state(model)
    q_name = "model.layers.0.self_attn.q_proj.weight"
    embed_name = "model.embed_tokens.weight"
    assert torch.equal(saved[q_name], trained[q_name])
    assert torch.equal(saved[embed_name], trained[embed_name])
    assert not torch.equal(saved["model.layers.1.mlp.down_proj.weight"], trained["model.layers.1.mlp.down_proj.weight"])
    assert score_fn()["toy"] == result["edited_scores"]["toy"]


def test_beam_scores_held_out_only_after_both_searches():
    from tardigrad.edit.beam import chain_eval_count, run_edit_beam

    model = _tiny_llama()
    candidates = [Component("head", 0, 0), Component("head", 0, 1)]
    pool = [comp for comp in iter_components(model) if comp.kind == "head"]
    held = {"n": 0}
    ids = torch.randint(0, 128, (4,))
    batch = {"input_ids": ids, "labels": ids.clone()}

    def score_search() -> float:
        return float(-model.model.layers[0].mlp.down_proj.weight.detach().abs().mean())

    def score_heldout() -> dict:
        held["n"] += 1
        return {"toy": [0.0]}

    result = run_edit_beam(
        model,
        candidates=candidates,
        pool=pool,
        beam=1,
        depth=1,
        seed=0,
        score_search=score_search,
        score_heldout=score_heldout,
        repair_between=False,
        repair_k=1,
        batches=[batch],
        ledger=PassLedger(),
        repair_steps=1,
        repair_lr=0.1,
    )
    assert held["n"] == 2
    assert result["n_evaluated"] == 1 + chain_eval_count(2, 1, 1) * 2
    assert result["edited_scores"] == {"toy": [0.0]}
    assert result["random_scores"] == {"toy": [0.0]}
    assert result["chain_log"][0]["source"] == "base"
    assert {row["source"] for row in result["chain_log"]} == {"base", "map", "random"}


def test_effect_interval_and_card_line():
    from tardigrad.edit.cards import effect_interval, log10_ppl_delta, pattern_scores, ppl_delta, render_card

    assert effect_interval(1.0, 0.0, 1) == (1.0, 1.0)
    lo, hi = effect_interval(1.0, 2.0, 4)
    assert lo < 1.0 < hi
    assert ppl_delta(-1.0, 0.5) > 0.0
    shown, clamped = log10_ppl_delta(0.0, 40.0)
    assert clamped and shown == 6.0
    quiet, quiet_flag = log10_ppl_delta(-5.0, 7.84)
    assert quiet_flag is False and quiet < 4.0
    attn = pattern_scores(torch.eye(4), [1, 2, 1, 2])
    assert set(attn) == {"prev", "sink", "duplicate", "induction"}
    line = render_card(
        {
            "name": "L0.MLP",
            "kind": "mlp",
            "effects": {"procedural": {"zero": 1.0, "lo": 0.5, "hi": 1.5, "n": 4}},
            "log10_ppl_delta": 0.301,
            "ppl_delta": 366630.0,
            "tokens_up": ["yes"],
            "tokens_down": ["no"],
            "snippets": ["the well"],
            "attention": None,
            "direction_overlap": {"run_on": 0.25},
            "interactions": [{"other": "L1.H0", "value": 0.1}],
        }
    )
    assert line.startswith("L0.MLP mlp procedural=1.000")
    assert "log10pplΔ=0.301" in line
    assert "366630" not in line
    assert "run_on=0.25" in line
    clamped_line = render_card(
        {
            "name": "L0.MLP",
            "kind": "mlp",
            "effects": {},
            "log10_ppl_delta": 6.0,
            "log10_ppl_clamped": True,
            "ppl_delta": 366630.0,
            "tokens_up": [],
            "tokens_down": [],
            "snippets": [],
        }
    )
    assert "log10pplΔ=6.000 clamp" in clamped_line
    assert "366630" not in clamped_line


def test_proposal_parser_drops_invalid_rows_and_keeps_search_history():
    from tardigrad.edit.proposer import build_prompt, parse_proposals, relabel_cards

    text = """```json
    {"proposals": [
      {"op": "ablate", "target": "L0.MLP", "params": {"mode": "zero"}, "rationale": "cut the early mlp"},
      {"op": "dance", "target": "L0.MLP", "params": {}, "rationale": "not an edit"},
      {"op": "ablate", "target": "L9.MLP", "params": {}, "rationale": "unknown card"},
      {"op": "block_refit", "target": "L0.H0", "params": {}, "rationale": "heads are not blocks"}
    ]}
    ```"""
    valid, dropped = parse_proposals(text, {"L0.MLP", "L0.H0"}, 10)
    assert [row["target"] for row in valid] == ["L0.MLP"]
    assert dropped == 3
    cards = [
        {"name": "L0.MLP", "kind": "mlp", "layer": 0, "head": None, "effects": {"procedural": {"zero": 1.0, "lo": 1.0, "hi": 1.0}}},
        {"name": "L1.MLP", "kind": "mlp", "layer": 1, "head": None, "effects": {"procedural": {"zero": 0.2, "lo": 0.2, "hi": 0.2}}},
    ]
    swapped = relabel_cards(cards, [1, 0])
    assert swapped[0]["name"] == "L1.MLP"
    assert swapped[0]["effects"]["procedural"]["zero"] == 1.0
    assert swapped[1]["name"] == "L0.MLP"
    prompt = build_prompt(
        cards,
        [{"round": 0, "op": "ablate", "target": "L0.MLP", "search_macro": -1.5, "search_advance": False, "rationale": "cut the early mlp"}],
        4,
    )
    assert "search_macro=-1.500" in prompt
    assert "held-out" not in prompt
    assert "validation" not in prompt


def test_teacher_window_unloads_when_the_body_raises():
    import json

    from experiments.distill.teacher_vram import QWEN_MODEL_ID, teacher_window

    class Resp:
        def __init__(self, body: bytes):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.body

    class Router:
        def __init__(self):
            self.status = "unloaded"

        def __call__(self, request, timeout=30):
            url = request.full_url
            if url.endswith("/v1/models"):
                body = json.dumps({"data": [{"id": QWEN_MODEL_ID, "status": {"value": self.status}}]}).encode()
            else:
                if url.endswith("/models/load"):
                    self.status = "loaded"
                if url.endswith("/models/unload"):
                    self.status = "unloaded"
                body = b'{"success": true}'
            return Resp(body)

    router = Router()
    times: dict = {}
    with pytest.raises(RuntimeError):
        with teacher_window("http://127.0.0.1:8080/v1", QWEN_MODEL_ID, enabled=True, opener=router, times=times):
            assert router.status == "loaded"
            raise RuntimeError("proposal failed")
    assert router.status == "unloaded"
    assert times["unload_seconds"] >= 0.0
    assert "load_seconds" in times


def test_cards_and_proposer_loop_stay_on_the_search_split():
    import json

    from tardigrad.edit.cards import build_cards
    from tardigrad.edit.localize import TokenBatch
    from tardigrad.edit.proposer import run_proposer

    class Tok:
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
            ids = [min(120, 3 + (ord(ch) % 40)) for ch in text[: max_length or 32]]
            return {"input_ids": ids or [1, 2]}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids)

    model = _tiny_llama()
    row = {
        "name": "L0.MLP",
        "kind": "mlp",
        "layer": 0,
        "head": None,
        "zero_effect": 1.0,
        "zero_std": 0.2,
    }
    head = {
        "name": "L0.H0",
        "kind": "head",
        "layer": 0,
        "head": 0,
        "zero_effect": 0.4,
        "zero_std": 0.1,
    }
    report = {
        "skills": {
            "procedural": {"n_train": 2, "baseline_logprob": -1.0, "components": [row, head]},
            "general_ppl": {
                "n_train": 2,
                "baseline_logprob": -2.0,
                "components": [{**row, "zero_effect": 0.3}, {**head, "zero_effect": 0.1}],
            },
        }
    }
    item = TokenBatch(
        skill="procedural",
        split="train",
        input_ids=torch.randint(0, 128, (6,)),
        prompt_len=2,
        corrupted_ids=torch.randint(0, 128, (6,)),
        corrupted_prompt_len=2,
    )
    cards = build_cards(
        model,
        Tok(),
        report,
        limit=2,
        interaction_k=2,
        corpus_limit=2,
        packs=None,
        items=[item],
        ledger=PassLedger(),
    )
    assert {card["name"] for card in cards} == {"L0.MLP", "L0.H0"}
    head_card = next(card for card in cards if card["kind"] == "head")
    assert head_card["attention"] is None or set(head_card["attention"]) == {"prev", "sink", "duplicate", "induction"}
    assert cards[0]["tokens_up"] and cards[0]["tokens_down"]
    assert "ppl_delta" in next(card["effects"]["general_ppl"] for card in cards)
    prompts = []

    def fake_chat(base_url, model_id, prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps(
            {
                "proposals": [
                    {"op": "ablate", "target": "L0.MLP", "params": {"mode": "zero"}, "rationale": "cut the early mlp"},
                    {"op": "ablate", "target": "L0.H0", "params": {"mode": "zero"}, "rationale": "cut the sink head"},
                ]
            }
        )

    search_calls = {"n": 0}
    held_calls = {"n": 0}

    def score_search():
        search_calls["n"] += 1
        return {"toy": [0.0]}

    def score_heldout():
        held_calls["n"] += 1
        return {"toy": [1.0]}

    result = run_proposer(
        model,
        Tok(),
        report,
        packs={},
        items=[item],
        sequences=[item.input_ids],
        skill_ids=[item.input_ids],
        preserve_ids=[],
        batches=[{"input_ids": item.input_ids, "labels": item.input_ids.clone()}],
        ledger=PassLedger(),
        score_search=score_search,
        score_heldout=score_heldout,
        higher={"toy": True},
        card_limit=2,
        interaction_k=2,
        corpus_limit=2,
        rounds=1,
        batch=2,
        seed=0,
        repair_cap=1,
        repair_k=1,
        repair_lr=0.1,
        donor=None,
        card_dir=None,
        base_url="http://127.0.0.1:8080/v1",
        model_id="fake-proposer",
        router_load=False,
        min_free_mb=0,
        max_tokens=200,
        control_ops=("ablate",),
        complete=fake_chat,
    )
    assert result["qwen_calls"] == 2
    assert result["qwen_status"] == "skipped"
    assert held_calls["n"] == 3
    assert search_calls["n"] >= 1
    assert {row["source"] for row in result["proposal_log"]} == {"proposer", "shuffled", "random"}
    assert all("held" not in prompt and "validation" not in prompt for prompt in prompts)
    assert result["edited_scores"] == {"toy": [1.0]}
    assert result["winner"]["rationale"] == "cut the early mlp"


def test_proposer_gpu_hour_estimate_matches_the_stage_config():
    from tardigrad.edit.accounting import estimate_proposer_gpu_hours

    estimate = estimate_proposer_gpu_hours()
    text = Path("experiments/distill/configs/screen-stage1-proposer.yaml").read_text()
    assert estimate["summary"] in text
    assert estimate["qwen_loads"] == 6
    assert estimate["hours"] > 0


def test_dial_passes_only_when_the_curve_beats_random():
    from tardigrad.edit.targets import judge_dial, render_target_card, suppressing_alpha

    real = [{"alpha": -1.0, "score": 0.0}, {"alpha": 0.0, "score": 0.2}, {"alpha": 1.0, "score": 0.5}]
    rand = [{"alpha": -1.0, "score": 0.2}, {"alpha": 0.0, "score": 0.2}, {"alpha": 1.0, "score": 0.21}]
    judged = judge_dial(real, rand)
    assert judged["passed"] and judged["monotone"]
    assert judged["span"] > judged["random_span"]
    flat = [{"alpha": -1.0, "score": 0.2}, {"alpha": 0.0, "score": 0.2}, {"alpha": 1.0, "score": 0.2}]
    assert judge_dial(flat, rand)["passed"] is False
    falling = [{"alpha": -1.0, "score": 0.5}, {"alpha": 0.0, "score": 0.2}, {"alpha": 1.0, "score": 0.0}]
    assert judge_dial(falling, rand)["monotone"] is False
    one_sided = [{"alpha": -1.0, "score": -0.1875}, {"alpha": 0.0, "score": 0.0625}, {"alpha": 1.0, "score": 0.0}]
    flat_rand = [{"alpha": -1.0, "score": 0.0625}, {"alpha": 0.0, "score": 0.0625}, {"alpha": 1.0, "score": 0.0625}]
    opened = judge_dial(one_sided, flat_rand)
    assert opened["passed"] and opened["side"] == "suppress" and opened["bake_side"] == "suppress"
    assert judge_dial(one_sided, flat_rand, strict_two_sided=True)["passed"] is False
    wiggle = [{"alpha": -1.0, "score": 0.0}, {"alpha": 0.0, "score": 0.004}, {"alpha": 1.0, "score": 0.008}]
    quieter = [{"alpha": -1.0, "score": 0.0}, {"alpha": 0.0, "score": 0.0}, {"alpha": 1.0, "score": -0.01}]
    assert judge_dial(wiggle, quieter)["passed"] is False
    assert suppressing_alpha(real) == -1.0
    assert suppressing_alpha(flat) == 0.0
    line = render_target_card(
        {
            "name": "looping",
            "layer": 3,
            "span": judged["span"],
            "random_span": judged["random_span"],
            "best_alpha": -1.0,
            "passed": True,
            "dial": real,
            "random_dial": rand,
            "components": [{"name": "L3.MLP", "effect": 0.25}],
        }
    )
    assert line.startswith("looping L3 span=")
    assert "random_span=" in line and "L3.MLP=0.250" in line


def test_target_card_line_can_enter_the_proposer_prompt():
    from tardigrad.edit.proposer import build_prompt

    prompt = build_prompt(
        [{"name": "L0.MLP", "kind": "mlp", "effects": {}, "tokens_up": [], "tokens_down": [], "snippets": []}],
        [],
        2,
        ["looping L3 span=0.500 random_span=0.010 best_alpha=-1.00 pass=1 dial -1.0:0.000 +1.0:0.500 random -1.0:0.000 +1.0:0.010 top L3.MLP=0.200"],
    )
    assert "Behaviour targets:" in prompt
    assert "looping L3 span=0.500" in prompt
    assert "validation" not in prompt


def test_behaviour_targets_keep_fit_pairs_off_the_dial():
    from tardigrad.edit.targets import (
        TARGET_NAMES,
        build_copy_pairs,
        build_option_pairs,
        run_behaviour_targets,
        split_pairs,
    )

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None, return_tensors=None):
            ids = [min(120, 3 + (ord(ch) % 40)) for ch in text[: max_length or 48]] or [1, 2]
            if return_tensors is not None:
                return {"input_ids": torch.tensor([ids])}
            return {"input_ids": ids}

    fit, held = split_pairs(build_copy_pairs(4, torch.Generator().manual_seed(1)), 2)
    assert len(fit) == 2 and len(held) == 2
    assert fit[0]["positive"] != fit[0]["negative"]
    notes = [row["note"] for row in build_option_pairs(4, torch.Generator().manual_seed(2))]
    assert notes == ["position_a", "longest", "position_a", "longest"]

    def sample_fn(problem, slot):
        return problem["answer"] if slot == 0 else "0"

    calls = {"n": 0}

    def score_fn():
        calls["n"] += 1
        return {"toy": [1.0, 1.0], "general_ppl": [3.0, 3.0]}

    result = run_behaviour_targets(
        _tiny_llama(),
        Tok(),
        PassLedger(),
        pairs=2,
        fit_pairs=1,
        alphas=[-1.0, 0.0, 1.0],
        patch_pairs=1,
        patch_kinds=("mlp",),
        max_length=32,
        seed=0,
        sample_n=2,
        max_new=2,
        score_fn=score_fn,
        higher={"toy": True, "general_ppl": False},
        sample_fn=sample_fn,
    )
    assert [row["name"] for row in result["targets"]] == list(TARGET_NAMES)
    for row in result["targets"]:
        assert [item["alpha"] for item in row["dial"]] == [-1.0, 0.0, 1.0]
        assert len(row["random_dial"]) == 3
        assert row["n_fit"] == 1 and row["n_held"] == 1
        assert row["guard"]["advance"] is True
    wrong = next(row for row in result["targets"] if row["name"] == "wrong_reasoning")
    assert wrong["student_pairs"] == 2
    assert calls["n"] == 1 + len(TARGET_NAMES)
    assert result["benchmark"] == "projection_scale"
    assert "edited_scores" not in result
    assert result["constant_push_savable"] is False


def test_baked_writer_matches_the_projection_hook_and_the_saved_weights(tmp_path: Path):
    from tardigrad.edit.components import restore_state, snapshot_state
    from tardigrad.edit.directions import steering_hook
    from tardigrad.edit.edits import project_out, project_scale
    from tardigrad.edit.targets import bake_residual_writers, constant_push_savable, writer_projection_hook

    model = _tiny_llama()
    hidden = int(model.config.hidden_size)
    direction = torch.randn(hidden)
    direction = direction / direction.norm()
    weight = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    assert torch.allclose(project_scale(weight, direction, 1.0), project_out(weight, direction))
    ids = torch.randint(0, 128, (1, 6))
    embed = model.get_input_embeddings().weight.detach().clone()
    base = snapshot_state(model)
    alpha = 0.8
    with steering_hook(model, [0], {0: direction}, alpha):
        constant = model(input_ids=ids).logits.detach().clone()
    restore_state(model, base)
    with writer_projection_hook(model, [0], direction, -alpha):
        projected = model(input_ids=ids).logits.detach().clone()
    bake_residual_writers(model, [0], direction, -alpha, embed=False)
    baked = model(input_ids=ids).logits.detach().clone()
    assert torch.allclose(projected, baked, atol=1e-4, rtol=1e-4)
    assert torch.equal(embed, model.get_input_embeddings().weight.detach())
    assert not torch.allclose(constant, baked, atol=1e-3, rtol=1e-3)
    assert constant_push_savable(model, [0]) is False
    scored = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    path = tmp_path / "baked.pt"
    torch.save(scored, path)
    loaded = torch.load(path, weights_only=True)
    for key, value in scored.items():
        assert torch.equal(value, loaded[key])
    model.load_state_dict(loaded)
    assert torch.allclose(model(input_ids=ids).logits, baked, atol=1e-5, rtol=1e-5)


def test_targets_gpu_hour_estimate_matches_the_stage_config():
    from tardigrad.edit.accounting import estimate_targets_gpu_hours

    estimate = estimate_targets_gpu_hours()
    text = Path("experiments/distill/configs/screen-stage1-targets.yaml").read_text()
    assert estimate["summary"] in text
    assert estimate["targets"] == 7
    assert estimate["pairs"] == 256
    assert estimate["hours"] > 0
