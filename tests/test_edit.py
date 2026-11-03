"""Unit tests for teacher-free weight edits. No GPU and no hub downloads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.distill.screen import generate_jobs, method_needs_teacher, run_chain_method
from tardigrad.edit.accounting import estimate_edit_gpu_hours
from tardigrad.edit.components import Component, iter_components, parameter_count, zero_ablation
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
