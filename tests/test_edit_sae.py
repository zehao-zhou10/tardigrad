"""CPU tests for residual SAEs and map-guided targeted training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.distill.edit_factor import apply_edit
from tardigrad.edit.accounting import PassLedger, estimate_sae_gpu_hours, estimate_targeted_gpu_hours
from tardigrad.edit.components import Component, snapshot_state
from tardigrad.edit.data import GENERAL_TEXT, SkillExample
from tardigrad.edit.edits import writable_plan
from tardigrad.edit.proposer import build_prompt
from tardigrad.edit.sae import (
    SparseAutoencoder,
    apply_feature_edit,
    clamp_feature_delta,
    ce_recovered,
    collect_residuals,
    dead_feature_count,
    dictionary_size,
    feature_cards,
    fixed_corpus,
    link_behaviour_targets,
    projection_matches_bake,
    render_feature_card,
    resolve_layers,
    sae_metrics,
    separate_features,
    splice_perplexity,
    sweep_decoder_dial,
    train_sae,
)
from tardigrad.edit.targeted import (
    TrainTarget,
    judge_targeted,
    lora_parameter_count,
    match_lora_rank,
    run_targeted_train,
    slice_plan,
    targets_from_spec,
    train_lora,
    train_selected,
    trainable_numel,
)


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


class TinyTok:
    eos_token_id = 0

    def __call__(self, text, return_tensors=None, truncation=True, max_length=64, add_special_tokens=False):
        raw = [((ord(ch) + index) % 97) + 1 for index, ch in enumerate(str(text)[: int(max_length)])] or [1]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([raw], dtype=torch.long)}
        return {"input_ids": raw}

    def decode(self, ids):
        if isinstance(ids, int):
            return f"t{ids}"
        values = list(ids)
        return f"t{int(values[0])}" if values else "t"


def _batch() -> dict:
    ids = torch.tensor([3, 8, 12, 4, 9, 2], dtype=torch.long)
    labels = ids.clone()
    labels[0] = -100
    return {"input_ids": ids, "labels": labels}


def _examples() -> dict:
    skill = SkillExample("procedural", "train", "add two numbers", "4", "5")
    general = SkillExample("general_ppl", "train", "the cat sat on the mat", "the cat sat on the mat", "the cat", checker="ppl")
    return {"procedural": [skill], "general_ppl": [general]}


def test_dictionary_and_layers():
    assert dictionary_size(576, 8) == 4608
    assert dictionary_size(576, 16) == 9216
    assert resolve_layers(30) == [10, 15, 20]
    assert resolve_layers(30, [1, 15, 99]) == [1, 15]
    assert resolve_layers(2) == [1]
    with pytest.raises(ValueError):
        dictionary_size(576, 0)


def test_fixed_corpus_is_the_general_pool():
    rows = fixed_corpus(3)
    assert rows[0] == str(GENERAL_TEXT[0])
    assert rows[1] == str(GENERAL_TEXT[1])
    assert len(fixed_corpus(len(GENERAL_TEXT) + 1)) == len(GENERAL_TEXT) + 1


def test_topk_l0_and_relu_are_nonnegative():
    topk = SparseAutoencoder(6, 10, kind="topk", k=3)
    features = topk.encode(torch.randn(5, 6))
    assert int((features != 0).sum(dim=-1).min()) == 3
    relu = SparseAutoencoder(6, 4, kind="relu")
    encoded = relu.encode(torch.randn(5, 6))
    assert torch.all(encoded >= 0)
    metrics = sae_metrics(topk, torch.randn(8, 6))
    for key in ("mse", "explained_variance", "l0", "dead_features", "n_features"):
        assert key in metrics
    assert metrics["l0"] == 3
    dead = torch.zeros(4, 5)
    dead[:, 1] = 1
    assert dead_feature_count(dead) == 4


def test_train_sae_reduces_reconstruction_error():
    torch.manual_seed(0)
    width, count, k = 8, 8, 2
    teacher = SparseAutoencoder(width, count, kind="topk", k=k)
    with torch.no_grad():
        codes = torch.zeros(80, count)
        for row in codes:
            pick = torch.randperm(count)[:k]
            row[pick] = torch.rand(k) + 0.4
        data = teacher.decode(codes)
    before = sae_metrics(SparseAutoencoder(width, count, kind="topk", k=k), data)["mse"]
    fitted = train_sae(
        data, n_features=count, kind="topk", k=k, steps=400, lr=2e-2, batch=32, seed=0, normalize=False
    )
    after = sae_metrics(fitted, data)["mse"]
    assert after < before
    assert after == after


def test_normalized_training_reports_outlier_variance_and_a_round_trip():
    torch.manual_seed(0)
    rows = torch.randn(80, 6)
    rows[:, 0] = torch.rand(80) * 40 + 40
    before = sae_metrics(SparseAutoencoder(6, 12, kind="topk", k=2), rows)["mse"]
    fitted = train_sae(
        rows,
        n_features=12,
        kind="topk",
        k=2,
        steps=200,
        lr=2e-2,
        batch=32,
        seed=0,
        normalize=True,
        aux_k=0,
        resample_every=0,
    )
    metrics = sae_metrics(fitted, rows)
    assert metrics["mse"] < before
    assert metrics["outlier_dims"] >= 1
    assert metrics["explained_variance_per_dim"] == metrics["explained_variance_per_dim"]
    assert metrics["explained_variance_non_outlier"] == metrics["explained_variance_non_outlier"]
    assert torch.allclose(fitted._color(fitted._whiten(rows)), rows, atol=1e-4, rtol=1e-4)


def test_total_variance_can_hide_a_missed_dimension():
    torch.manual_seed(0)
    rows = torch.randn(64, 4)
    rows[:, 0] = torch.rand(64) * 40 + 40
    sae = SparseAutoencoder(4, 4, kind="topk", k=1)
    with torch.no_grad():
        sae.encoder.weight.zero_()
        sae.encoder.bias.zero_()
        sae.decoder.weight.zero_()
        sae.decoder.bias.copy_(rows.mean(0))
        sae.decoder.bias[0] = 0
        sae.encoder.weight[0, 0] = 1
        sae.decoder.weight[0, 0] = 1
    metrics = sae_metrics(sae, rows)
    assert metrics["explained_variance"] > 0.9
    assert metrics["explained_variance_non_outlier"] < 0.2
    assert metrics["explained_variance_per_dim"] < metrics["explained_variance"]
    assert metrics["outlier_dims"] >= 1


def test_ce_recovered_is_the_gap_from_the_floor():
    assert ce_recovered(1.0, 1.0, 0.0) == 1.0
    assert ce_recovered(1.0, 0.0, 0.0) == 0.0
    assert ce_recovered(1.0, 0.5, 0.0) == 0.5
    assert ce_recovered(2.0, 2.0, 2.0) == 1.0


def test_collect_skips_the_first_position_and_tiles_to_the_budget():
    model = _tiny_llama()
    tok = TinyTok()
    collected = collect_residuals(
        model,
        tok,
        ["abcd", "ef", "abcd"],
        [0],
        PassLedger(),
        max_length=16,
        token_budget=20,
    )
    assert collected["unique_texts"] == 2
    assert collected["unique_tokens"] == 4
    assert collected["tokens"] == 20
    assert all(int(row["position"]) != 0 for row in collected["records"][:4])
    assert collected["skipped_bos"] is True


def test_auxk_and_resample_leave_fewer_dead_features():
    torch.manual_seed(0)
    width, active, k = 8, 4, 2
    teacher = SparseAutoencoder(width, active, kind="topk", k=k)
    with torch.no_grad():
        codes = torch.zeros(160, active)
        for row in codes:
            pick = torch.randperm(active)[:k]
            row[pick] = torch.rand(k) + 0.5
        data = teacher.decode(codes)
    common = dict(
        n_features=24,
        kind="topk",
        k=k,
        steps=80,
        lr=1e-2,
        batch=40,
        seed=1,
        normalize=False,
        dead_window=4,
    )
    plain = train_sae(data, aux_k=0, resample_every=0, **common)
    revived = train_sae(data, aux_k=8, resample_every=8, **common)
    plain_dead = sae_metrics(plain, data)["dead_features"]
    revived_dead = sae_metrics(revived, data)["dead_features"]
    assert plain_dead >= 12
    assert revived_dead < plain_dead
    assert revived.dead_trace[-1] <= revived.dead_trace[0] or revived_dead < plain_dead


def test_feature_cards_and_proposer_lines():
    model = _tiny_llama()
    sae = SparseAutoencoder(32, 8, kind="topk", k=2)
    acts = torch.randn(4, 32)
    records = [{"snippet": "alpha beta"} for _ in range(4)]
    cards = feature_cards(sae, acts, records, model=model, tokenizer=TinyTok(), top_features=1)
    assert cards[0]["snippets"]
    assert cards[0]["tokens_up"]
    line = render_feature_card(cards[0], layer=0)
    card = {"name": "L0.MLP", "kind": "mlp"}
    plain = build_prompt([card], [], 1)
    with_sae = build_prompt([card], [], 1, sae_lines=[line])
    assert "SAE features:" not in plain
    assert "SAE features:" in with_sae
    assert line in with_sae


def test_collect_and_splice_are_finite():
    model = _tiny_llama()
    tok = TinyTok()
    ledger = PassLedger()
    collected = collect_residuals(model, tok, ["one two three four", "five six seven"], [10, 0], ledger, max_length=16)
    assert collected["layers"] == [0]
    sae = train_sae(collected["acts"][0], n_features=8, kind="relu", steps=1, k=2)
    hit = splice_perplexity(model, tok, sae, 0, ["one two three four"], ledger, max_length=16)
    assert hit["ppl_hit"] == hit["ppl_hit"]
    assert "delta_logprob" in hit


def test_separation_and_decoder_dial():
    sae = SparseAutoencoder(4, 3, kind="relu")
    with torch.no_grad():
        sae.encoder.weight.zero_()
        sae.encoder.bias.zero_()
        sae.decoder.bias.zero_()
        sae.encoder.weight[0, 0] = 5
        sae.decoder.weight.zero_()
        sae.decoder.weight[0, 0] = 1
    ranked = separate_features(sae, torch.ones(6, 4), -torch.ones(6, 4))
    assert ranked[0]["feature"] == 0
    assert ranked[0]["separation"] > ranked[1]["abs_separation"]

    model = _tiny_llama()
    direction = torch.zeros(32)
    direction[0] = 1
    ids = torch.randint(1, 40, (1, 4))
    layer = model.model.layers[0]

    def score_at() -> float:
        captured = {}

        def post(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["h"] = hidden.detach()[0, -1].float().cpu()
            return output

        handle = layer.register_forward_hook(post)
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            handle.remove()
        return float(torch.dot(captured["h"], direction))

    judged = sweep_decoder_dial(model, 0, direction, [-1.0, 0.0, 1.0], score_at, seed=0, margin=0.05)
    assert judged["passed"] is True
    assert judged["strict_two_sided"] is False
    assert judged["span"] > judged["random_span"]


def test_clamp_is_not_baked_and_scale_matches_the_hook():
    model = _tiny_llama()
    direction = torch.randn(32)
    direction = direction / torch.linalg.vector_norm(direction)
    before = snapshot_state(model)
    clamped = apply_feature_edit(model, 0, direction, mode="clamp", ceiling=0.25)
    assert clamped["input_dependent"] is True
    assert clamped["baked"] is False
    for key, value in snapshot_state(model).items():
        assert torch.equal(value, before[key])

    identity = apply_feature_edit(model, 0, direction, mode="scale", scale=1.0)
    assert identity["baked"] is True
    assert identity["changed"] is False
    for key, value in snapshot_state(model).items():
        assert torch.equal(value, before[key])

    ids = torch.randint(1, 40, (1, 5))
    assert projection_matches_bake(model, 0, direction, 1.0, ids)
    for key, value in snapshot_state(model).items():
        assert torch.equal(value, before[key])
    baked = apply_feature_edit(model, 0, direction, mode="ablate")
    assert baked["baked"] is True
    assert baked["input_dependent"] is False
    assert baked["bake_alpha"] == 1.0
    weight = model.model.layers[0].self_attn.o_proj.weight.detach()
    assert not torch.equal(weight, before["model.layers.0.self_attn.o_proj.weight"])

    sae = SparseAutoencoder(8, 4, kind="relu")
    with torch.no_grad():
        sae.encoder.weight.zero_()
        sae.encoder.bias.zero_()
        sae.decoder.weight.zero_()
        sae.decoder.bias.zero_()
        sae.encoder.weight[0, 0] = 4
        sae.decoder.weight[0, 0] = 1
    high = torch.zeros(1, 8)
    high[0, 0] = 3
    low = torch.zeros(1, 8)
    low[0, 0] = -3
    assert float(clamp_feature_delta(sae, high, 0, 0.0).abs().sum()) > 0
    assert float(clamp_feature_delta(sae, low, 0, 0.0).abs().sum()) == 0


def test_contrast_link_uses_the_dial_rule():
    model = _tiny_llama()
    tok = TinyTok()
    ledger = PassLedger()
    collected = collect_residuals(model, tok, ["alpha beta gamma", "delta epsilon"], [0], ledger, max_length=16)
    sae = train_sae(collected["acts"][0], n_features=8, kind="topk", k=2, steps=1)
    rows = link_behaviour_targets(
        model,
        tok,
        {0: sae},
        ledger,
        pairs=2,
        fit_pairs=2,
        alphas=[-1.0, 0.0, 1.0],
        targets=["looping"],
        max_length=32,
    )
    assert rows[0]["name"] == "looping"
    assert "separation" in rows[0]
    assert "random_span" in rows[0]
    assert rows[0]["strict_two_sided"] is False
    assert "direction" in rows[0]


def test_head_slices_include_gqa_kv_and_leave_the_rest():
    model = _tiny_llama()
    plan = slice_plan(model, [TrainTarget(Component("head", 0, 2))])
    k_name = next(name for name in plan if name.endswith("k_proj.weight"))
    o_name = next(name for name in plan if name.endswith("o_proj.weight"))
    assert plan[k_name]["slices"] == [(8, 16)]
    assert plan[k_name]["axis"] == 0
    assert plan[o_name]["slices"] == [(16, 24)]
    assert plan[o_name]["axis"] == 1
    old = writable_plan(model, [Component("head", 0, 0)])
    assert all(not name.endswith("k_proj.weight") for name in old)
    assert any(name.endswith("q_proj.weight") for name in old)

    before = snapshot_state(model)
    ledger = PassLedger()
    skill = {**_batch(), "tag": "skill"}
    general = {**_batch(), "tag": "general"}
    detail = run_targeted_train(
        model,
        [TrainTarget(Component("head", 0, 0), ("q", "k", "v", "o"))],
        [skill],
        [general],
        ledger,
        steps=2,
        lr=1.0,
        general_frac=0.5,
        seed=1,
        mode="slices",
    )
    after = snapshot_state(model)
    q = "model.layers.0.self_attn.q_proj.weight"
    k = "model.layers.0.self_attn.k_proj.weight"
    o = "model.layers.0.self_attn.o_proj.weight"
    assert not torch.equal(before[q][:8], after[q][:8])
    assert torch.equal(before[q][8:], after[q][8:])
    assert not torch.equal(before[k][:8], after[k][:8])
    assert torch.equal(before[k][8:], after[k][8:])
    assert not torch.equal(before[o][:, :8], after[o][:, :8])
    assert torch.equal(before[o][:, 8:], after[o][:, 8:])
    assert torch.equal(before["model.layers.0.mlp.down_proj.weight"], after["model.layers.0.mlp.down_proj.weight"])
    assert torch.equal(before["model.layers.1.self_attn.q_proj.weight"], after["model.layers.1.self_attn.q_proj.weight"])
    assert detail["mix"]["n_general"] == 1 and detail["mix"]["n_skill"] == 1
    assert detail["controls"]["random"]["count"] == 1
    assert detail["controls"]["random"]["trainable"] == trainable_numel(model, [TrainTarget(Component("head", 0, 0))])
    assert detail["controls"]["lora_all"]["rank"] == 1
    assert detail["controls"]["lora_all"]["trainable"] == detail["trainable"]
    assert ledger.optimizer_steps == 6
    assert detail["compute"]["backward_passes"] == 6
    assert list(model.state_dict()) == list(before)


def test_lora_base_stays_until_merge_and_rank_matches():
    model = _tiny_llama()
    budget = trainable_numel(model, [TrainTarget(Component("head", 0, 0))])
    rank = match_lora_rank(model, budget)
    assert rank == 1
    assert lora_parameter_count(model, rank) == budget
    before = snapshot_state(model)
    held = train_lora(model, [_batch()], PassLedger(), steps=2, lr=0.5, rank=1, plan=None, merge=False)
    for key, value in snapshot_state(model).items():
        assert torch.equal(value, before[key])
    assert held["merged"] is False
    train_lora(
        model,
        [_batch()],
        PassLedger(),
        steps=2,
        lr=0.5,
        rank=1,
        plan=slice_plan(model, [TrainTarget(Component("head", 0, 0))]),
        merge=True,
    )
    after = snapshot_state(model)
    q = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.equal(before[q][:8], after[q][:8])
    assert torch.equal(before[q][8:], after[q][8:])
    assert torch.equal(before["model.layers.1.mlp.down_proj.weight"], after["model.layers.1.mlp.down_proj.weight"])
    assert list(model.state_dict()) == list(before)


def test_judge_uses_the_guard_and_rejects_the_test_split():
    base = {"procedural": [0.0, 0.0, 0.0, 0.0]}
    edited = {"procedural": [1.0, 1.0, 1.0, 1.0]}
    higher = {"procedural": True}
    default = judge_targeted(base, edited, higher)
    assert default["guard_mode"] == "regression"
    assert default["advance"] is True
    assert default["split"] == "val"
    trade = judge_targeted(base, edited, higher, guard="tradeoff")
    assert "tradeoff" in trade
    assert "regression" in trade
    with pytest.raises(ValueError):
        judge_targeted(base, edited, higher, split="test")
    spec = targets_from_spec({"sae_layers": [1]})
    assert spec[0].component.name == "L1.MLP"
    assert spec[0].parts == ("gate", "up", "down")
    named = targets_from_spec({"components": ["L0.H1"]})
    assert named[0].component.name == "L0.H1"


def test_apply_edit_wires_sae_and_targeted(tmp_path: Path):
    model = _tiny_llama()
    tok = TinyTok()
    examples = _examples()
    before = snapshot_state(model)
    sae = apply_edit(
        model,
        tok,
        {
            "op": "sae",
            "layers": [0],
            "corpus": 2,
            "expansion": 2,
            "kind": "topk",
            "k": 2,
            "steps": 1,
            "splice_items": 1,
            "top_features": 1,
            "link_targets": False,
            "card_dir": str(tmp_path),
            "feature_edit": {"mode": "clamp", "feature": 0, "layer": 0, "ceiling": 0.0},
        },
        examples,
        {},
        {},
        PassLedger(),
        {"max_length": 32},
    )
    assert sae["changed"] is False
    assert sae["clamp_baked"] is False
    assert sae["feature_edit"]["input_dependent"] is True
    assert sae["sae_lines"]
    assert (tmp_path / "cards.txt").read_text().strip()
    for key, value in snapshot_state(model).items():
        assert torch.equal(value, before[key])
    trained = apply_edit(
        model,
        tok,
        {"op": "targeted_train", "components": ["L0.MLP"], "max_steps": 1, "lr": 0.2, "general_frac": 0.5, "split": "val"},
        examples,
        {},
        {},
        PassLedger(),
        {"max_length": 32, "focus_skill": "procedural"},
    )
    assert trained["changed"] is True
    assert trained["guard_mode"] == "regression"
    assert trained["controls"]["random"]["trainable"] == trained["trainable"]
    assert trained["compute"]["backward_passes"] == 3
    with pytest.raises(ValueError):
        apply_edit(
            model,
            tok,
            {"op": "targeted_train", "components": ["L0.MLP"], "split": "heldout"},
            examples,
            {},
            {},
            PassLedger(),
            {"max_length": 32},
        )


def test_adam_drops_the_loss_and_the_controls_are_scored():
    """SGD with a grad clip of 1 stays flat. Adam at the same rate moves."""
    torch.manual_seed(0)
    model = _tiny_llama()
    ids = torch.randint(1, 128, (16,))
    row = {"input_ids": ids, "labels": ids.clone()}
    base = snapshot_state(model)
    target = [TrainTarget(Component("layer", 0))]
    adam_model = _tiny_llama()
    adam_model.load_state_dict(base)
    sgd_model = _tiny_llama()
    sgd_model.load_state_dict(base)
    adam = train_selected(adam_model, [row], target, PassLedger(), steps=40, lr=1e-3, optimizer="adam")
    sgd = train_selected(sgd_model, [row], target, PassLedger(), steps=40, lr=1e-3, optimizer="sgd")
    assert adam["optimizer"] == "adam"
    assert adam["losses"][-1] < adam["losses"][0] * 0.92
    assert adam["losses"][-1] < sgd["losses"][-1]
    assert sgd["losses"][-1] > sgd["losses"][0] * 0.99

    calls = {"n": 0}

    def score_fn():
        calls["n"] += 1
        return {"procedural": [float(calls["n"])], "general_ppl": [30.0], "facts": [0.25]}

    scored = _tiny_llama()
    detail = run_targeted_train(
        scored,
        target,
        [row],
        [row],
        PassLedger(),
        steps=1,
        lr=1e-3,
        seed=0,
        optimizer="adam",
        score_fn=score_fn,
    )
    assert calls["n"] == 3
    assert detail["optimizer"] == "adam"
    assert "control_scores" not in detail
    assert detail["edited_scores"]["procedural"] == [1.0]
    assert detail["edited_scores"]["facts"] == [0.25]
    assert detail["controls"]["random"]["scores"]["procedural"] == [2.0]
    assert detail["controls"]["random"]["scores"]["general_ppl"] == [30.0]
    assert detail["controls"]["lora_all"]["scores"]["procedural"] == [3.0]
    assert detail["losses"][-1] == detail["losses"][-1]


def test_stage1_sae_yaml_settings_smoke_on_tiny_model():
    """Mirrors screen-stage1-sae.yaml SAE knobs (one layer, token_budget tiling, AuxK)."""
    from tardigrad.edit.sae import run_sae_edit

    model = _tiny_llama()
    tok = TinyTok()
    ledger = PassLedger()
    detail = run_sae_edit(
        model,
        tok,
        {
            "op": "sae",
            "layers": [0],
            "corpus": 32,
            "token_budget": 2048,
            "expansion": 8,
            "kind": "topk",
            "k": 32,
            "steps": 400,
            "batch": 128,
            "aux_k": 256,
            "aux_coef": 0.03125,
            "resample_every": 200,
            "dead_window": 32,
            "max_length": 64,
            "splice_items": 4,
            "link_targets": False,
        },
        ledger,
    )
    assert detail["tokens"] == 2048
    assert detail["unique_tokens"] < detail["tokens"]
    assert detail["aux_k"] == 256
    metrics = detail["layers"][0]["metrics"]
    assert metrics["rows"] == 2048
    dead_frac = metrics["dead_features"] / metrics["n_features"]
    assert dead_frac < 0.5, f"dead fraction {dead_frac:.3f}"
    assert metrics["splice"]["ce_recovered"] > 0.85


def test_stage1_targeted_yaml_settings_adam_drops_loss():
    """Mirrors screen-stage1-targeted.yaml lr=1e-4 and optimizer=adam vs sgd."""
    torch.manual_seed(0)
    ids = torch.randint(1, 128, (24,))
    row = {"input_ids": ids, "labels": ids.clone()}
    target = [TrainTarget(Component("mlp", 0))]
    base = snapshot_state(_tiny_llama())
    adam_model = _tiny_llama()
    adam_model.load_state_dict(base)
    sgd_model = _tiny_llama()
    sgd_model.load_state_dict(base)
    adam = train_selected(adam_model, [row], target, PassLedger(), steps=40, lr=1e-4, optimizer="adam")
    sgd = train_selected(sgd_model, [row], target, PassLedger(), steps=40, lr=1e-4, optimizer="sgd")
    assert adam["optimizer"] == "adam"
    assert adam["losses"][-1] < sgd["losses"][-1]
    assert sgd["losses"][-1] > sgd["losses"][0] * 0.99


def test_cost_estimates_match_the_stage_configs():
    sae = estimate_sae_gpu_hours()
    targeted = estimate_targeted_gpu_hours()
    sae_text = Path("experiments/distill/configs/screen-stage1-sae.yaml").read_text()
    targeted_text = Path("experiments/distill/configs/screen-stage1-targeted.yaml").read_text()
    assert sae["summary"] in sae_text
    assert targeted["summary"] in targeted_text
    assert "Not launched" in sae_text and "Not launched" in targeted_text
    assert "free_teacher_vram: false" in sae_text
    for name in ("screen-edit-sae-smoke.yaml", "screen-edit-targeted-smoke.yaml"):
        smoke = Path("experiments/distill/configs") / name
        text = smoke.read_text()
        assert "free_teacher_vram: false" in text
        assert "skip_localize: true" in text
        assert "\nstage:" not in text
