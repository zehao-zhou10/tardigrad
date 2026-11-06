"""CPU smokes for fine-grained Stage B parameter masking and the driver."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tardigrad.circuits.fine_stage_b import (
    STAGE_B_TRAIN_POOL,
    _probe_at,
    build_fine_target_set,
    build_held_out_examples,
    build_stage_b_examples,
    draw_matched_random_units,
    filter_pool,
    parity_check,
    tokenize_stage_b_rows,
    train_fine_target_set,
)
from tardigrad.circuits.fine_units import fit_direction_bases
from tardigrad.circuits.label_free import discover_and_cluster, select_k
from tardigrad.circuits.units import CircuitUnit
from tardigrad.edit.components import decoder_layers, snapshot_state
from tardigrad.primitives.tokenize import expand_batches_all_step_targets
from tests.test_primitives import _fake_tokenizer, _tiny_llama


def _item(seed: int = 0):
    torch.manual_seed(seed)
    ids = torch.randint(0, 128, (8,))
    corrupt = ids.clone()
    corrupt[2:5] = (corrupt[2:5] + 11) % 128
    from tardigrad.edit.localize import TokenBatch

    return TokenBatch(
        skill="toy",
        split="discovery",
        input_ids=ids,
        prompt_len=3,
        corrupted_ids=corrupt,
        corrupted_prompt_len=3,
    )


def _bases(model, rank: int = 2):
    return fit_direction_bases(
        model,
        [_item(1)],
        kinds=("mlp_direction", "head_direction"),
        direction_rank=rank,
    )


def _complement(weight: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
    return weight - span.transpose(0, 1) @ (span @ weight)


def test_neuron_reset_touches_only_target_slices():
    torch.manual_seed(0)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    units = [CircuitUnit("mlp_neuron", 0, index=2), CircuitUnit("mlp_neuron", 0, index=7)]
    target = build_fine_target_set(model, units, bases)
    before = snapshot_state(model)
    target.reset(model, seed=1)
    after = snapshot_state(model)

    layer = decoder_layers(model)[0]
    gate = "model.layers.0.mlp.gate_proj.weight"
    up = "model.layers.0.mlp.up_proj.weight"
    down = "model.layers.0.mlp.down_proj.weight"
    for name in before:
        if name in (gate, up, down):
            continue
        assert torch.equal(before[name], after[name]), name
    for name in (gate, up):
        rows = torch.tensor([2, 7])
        keep = torch.ones(before[name].shape[0], dtype=torch.bool)
        keep[rows] = False
        assert torch.equal(before[name][keep], after[name][keep])
        assert not torch.equal(before[name][rows], after[name][rows])
    cols = torch.tensor([2, 7])
    keep = torch.ones(before[down].shape[1], dtype=torch.bool)
    keep[cols] = False
    assert torch.equal(before[down][:, keep], after[down][:, keep])
    assert not torch.equal(before[down][:, cols], after[down][:, cols])
    assert int(target.param_count) == 2 * 3 * 32


def test_direction_reset_preserves_orthogonal_complement():
    torch.manual_seed(2)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("mlp_direction", 0, index=0)
    target = build_fine_target_set(model, [unit], bases)
    down = decoder_layers(model)[0].mlp.down_proj.weight.detach().clone()
    span = bases["L0.MLP"].directions[:1]
    before = snapshot_state(model)
    target.reset(model, seed=3)
    after = decoder_layers(model)[0].mlp.down_proj.weight.detach()
    assert torch.allclose(_complement(after, span), _complement(down, span), atol=1e-6, rtol=1e-5)
    assert not torch.equal(after, down)
    # Other matrices are untouched bit-for-bit.
    after_state = snapshot_state(model)
    for name, value in before.items():
        if name.endswith("mlp.down_proj.weight"):
            continue
        assert torch.equal(value, after_state[name]), name


def test_head_direction_reset_preserves_other_heads_and_complement():
    torch.manual_seed(4)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("head_direction", 0, head=1, index=0)
    target = build_fine_target_set(model, [unit], bases)
    o_proj = decoder_layers(model)[0].self_attn.o_proj.weight.detach().clone()
    before = snapshot_state(model)
    target.reset(model, seed=5)
    after = decoder_layers(model)[0].self_attn.o_proj.weight.detach()
    span = bases["L0.H1"].directions[:1]
    block_before = o_proj[:, 8:16]
    block_after = after[:, 8:16]
    assert torch.allclose(
        _complement(block_after, span), _complement(block_before, span), atol=1e-6, rtol=1e-5
    )
    assert torch.equal(after[:, :8], o_proj[:, :8])
    assert torch.equal(after[:, 16:], o_proj[:, 16:])
    for name, value in before.items():
        if name.endswith("o_proj.weight"):
            continue
        assert torch.equal(value, snapshot_state(model)[name])
    assert int(target.param_count) == 8


def test_mixed_target_neurons_and_direction_compose():
    torch.manual_seed(6)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    units = [
        CircuitUnit("mlp_neuron", 0, index=3),
        CircuitUnit("mlp_direction", 0, index=0),
    ]
    target = build_fine_target_set(model, units, bases)
    assert "model.layers.0.mlp.down_proj.weight" in target.matrices
    spec = target.matrices["model.layers.0.mlp.down_proj.weight"]
    assert spec.span is not None and spec.cols is not None
    down_before = decoder_layers(model)[0].mlp.down_proj.weight.detach().clone()
    target.reset(model, seed=7)
    down_after = decoder_layers(model)[0].mlp.down_proj.weight.detach()
    span = spec.span
    cols = spec.cols
    keep = ~cols
    assert torch.allclose(
        _complement(down_after * keep.unsqueeze(0), span),
        _complement(down_before * keep.unsqueeze(0), span),
        atol=1e-6,
        rtol=1e-5,
    )
    # The neuron column is wholly fresh (target), so it should change.
    assert not torch.equal(down_after[:, cols], down_before[:, cols])
    assert int(target.param_count) == 3 * 32 + 64


def test_training_keeps_complement_and_param_counts_match():
    torch.manual_seed(8)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("mlp_neuron", 0, index=1)
    target = build_fine_target_set(model, [unit], bases)
    tokenizer = _fake_tokenizer()
    examples = build_stage_b_examples(
        seed=3,
        n_train_per_surface=1,
        n_val_per_surface=0,
        forbidden_prompts=(),
    )
    train = filter_pool(examples, STAGE_B_TRAIN_POOL)[:2]
    rows = tokenize_stage_b_rows(tokenizer, train, max_length=32)
    before = snapshot_state(model)
    detail = train_fine_target_set(
        model,
        target,
        rows,
        steps=2,
        lr=1e-3,
        batch_size=1,
        seed=0,
    )
    assert detail["steps"] == 2
    after = snapshot_state(model)
    gate = "model.layers.0.mlp.gate_proj.weight"
    up = "model.layers.0.mlp.up_proj.weight"
    down = "model.layers.0.mlp.down_proj.weight"
    keep_rows = torch.ones(before[gate].shape[0], dtype=torch.bool)
    keep_rows[1] = False
    assert torch.equal(before[gate][keep_rows], after[gate][keep_rows])
    assert torch.equal(before[up][keep_rows], after[up][keep_rows])
    keep_cols = torch.ones(before[down].shape[1], dtype=torch.bool)
    keep_cols[1] = False
    assert torch.equal(before[down][:, keep_cols], after[down][:, keep_cols])
    assert not torch.equal(before[down][:, 1], after[down][:, 1])

    # Kind-matched random set has exactly the same nominal parameter count.
    cluster = [
        CircuitUnit("mlp_neuron", 0, index=1),
        CircuitUnit("mlp_direction", 0, index=0),
        CircuitUnit("head_direction", 0, head=0, index=0),
    ]
    cluster_target = build_fine_target_set(model, cluster, bases)
    random_units = draw_matched_random_units(
        model,
        cluster,
        bases,
        seed=11,
        exclude={"L0.MLP.n2"},
        direction_rank=2,
        layer_window=1,
    )
    assert random_units
    assert all(unit.name not in {"L0.MLP.n1", "L0.MLP.d0", "L0.H0.d0"} for unit in random_units)
    random_target = build_fine_target_set(model, random_units, bases)
    parity = parity_check(model, cluster_target, random_target)
    assert parity["equal"] is True
    assert parity["cluster_param_count"] == parity["random_param_count"]


def test_direction_training_preserves_complement():
    torch.manual_seed(12)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("mlp_direction", 0, index=1)
    target = build_fine_target_set(model, [unit], bases)
    tokenizer = _fake_tokenizer()
    examples = build_stage_b_examples(
        seed=4,
        n_train_per_surface=1,
        n_val_per_surface=0,
    )
    train = filter_pool(examples, STAGE_B_TRAIN_POOL)[:2]
    rows = tokenize_stage_b_rows(tokenizer, train, max_length=32)
    down_before = decoder_layers(model)[0].mlp.down_proj.weight.detach().clone()
    before = snapshot_state(model)
    train_fine_target_set(
        model,
        target,
        rows,
        steps=2,
        lr=1e-3,
        batch_size=1,
        seed=0,
    )
    down_after = decoder_layers(model)[0].mlp.down_proj.weight.detach()
    span = bases["L0.MLP"].directions[1:2]
    assert torch.allclose(
        _complement(down_after, span), _complement(down_before, span), atol=1e-6, rtol=1e-5
    )
    after = snapshot_state(model)
    for name, value in before.items():
        if name.endswith("mlp.down_proj.weight"):
            continue
        assert torch.equal(value, after[name]), name


def test_random_units_exclude_generic_and_cluster():
    torch.manual_seed(9)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    cluster = [CircuitUnit("mlp_neuron", 0, index=0)]
    generic = "L0.MLP.n5"
    random_units = draw_matched_random_units(
        model,
        cluster,
        bases,
        seed=2,
        exclude={generic},
        direction_rank=2,
        layer_window=0,
    )
    names = {unit.name for unit in random_units}
    assert generic not in names
    assert "L0.MLP.n0" not in names
    assert names


def test_select_k_respects_lower_bound_when_units_suffice():
    rng = torch.Generator().manual_seed(0)
    profiles = {}
    for index in range(30):
        base = torch.randn(5, generator=rng).tolist()
        profiles[f"unit{index}"] = {f"step:{j}": float(base[j]) for j in range(5)}
    report = select_k(
        profiles,
        k_range=[6, 10],
        seed=0,
        n_init=2,
        progress=None,
    )
    assert report["capped_below_lower_bound"] is False
    assert report["chosen_k"] >= 6
    assert [row["k"] for row in report["table"]] == list(range(6, 11))
    assert report["silhouette_curve"]
    assert report["effective_k_range"] == [6, 10]


def test_skip_component_discovery_and_incremental_probe(tmp_path: Path):
    torch.manual_seed(10)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    from tardigrad.circuits.label_free_data import build_label_free_splits
    from experiments.distill.edit_factor import tokenize_example
    from tardigrad.edit.accounting import PassLedger

    examples = build_label_free_splits(
        seed=1,
        n_discovery_per_surface=1,
        n_confirmation_per_surface=0,
        n_held_out_per_surface=1,
        reasoning_n_train=1,
        reasoning_n_val=0,
    )
    raw = {}
    for skill, items in examples.items():
        raw[skill] = []
        for item in items:
            if str((item.meta or {}).get("pool") or item.split) != "discovery":
                continue
            raw[skill].append(tokenize_example(tokenizer, item, 32))
    batches = expand_batches_all_step_targets(raw, examples, tokenizer, max_length=32)
    partials: list[tuple[str, dict]] = []
    ledger = PassLedger()
    result = discover_and_cluster(
        model,
        batches,
        examples,
        examples,
        ledger,
        {
            "circuit_size": 2,
            "structure_modes": [],
            "unit_sample": 0,
            "profile_top_units": 4,
            "n_clusters": 2,
            "k_range": [2, 3],
            "cluster_n_init": 2,
            "stability_resamples": 2,
            "seed": 0,
            "max_length": 32,
            "_tokenizer": tokenizer,
            "unit_granularity": "mixed",
            "fine_unit_kinds": ["mlp_neuron", "head_direction", "mlp_direction"],
            "direction_rank": 2,
            "screen_top_units": 6,
            "screen_min_per_kind": 1,
            "cluster_proof_max_units": 4,
            "sufficiency_min_gap": 0.0,
            "sufficiency_min_items": 15,
            "progress_every": 100,
            "_partial_writer": lambda payload, stage: partials.append((stage, payload)),
        },
    )
    assert result["discovery_skipped"] is True
    assert result["discovery"]["structure"]["kind"] == "skipped"
    assert result["clusters"]
    stages = [stage for stage, _ in partials]
    assert "profiled_and_clustered" in stages
    assert "cluster_proof" in stages
    assert all(payload["n_clusters"] >= 1 for _, payload in partials)


def test_stage_b_driver_smoke_writes_all_arms(tmp_path: Path):
    from experiments.distill.label_free_stage_b import run_stage_b

    cfg = {
        "probe_dir": "",
        "synthetic_probe": True,
        "model": "tiny",
        "device": "cpu",
        "train_dtype": "float32",
        "max_length": 32,
        "seeds": [0],
        "train": {"steps": 2, "lr": 0.001, "batch_size": 2, "eval_every": 1},
        "data": {
            "n_train_per_surface": 1,
            "n_val_per_surface": 1,
            "reasoning_n_train": 0,
            "reasoning_n_val": 0,
        },
        "held_out": {
            "n_discovery_per_surface": 1,
            "n_confirmation_per_surface": 0,
            "n_held_out_per_surface": 1,
        },
        "reasoning_eval": {"n_val": 0},
        "eval": {
            "skills": [],
            "n_facts": 0,
            "n_arc": 0,
            "n_ifeval": 0,
            "n_ppl": 0,
            "max_held_out_items": 2,
            "max_reasoning_items": 2,
            "reset_eval_seeds": [0],
        },
        "recheck": {"enabled": False},
    }
    payload = run_stage_b(cfg, tmp_path, smoke=True)
    path = tmp_path / "stage_b.json"
    assert path.exists()
    saved = json.loads(path.read_text())
    assert saved["partial"] is False
    assert saved["status"] == "done"
    for arm in (
        "circuit_reset_train",
        "random_reset_train",
        "circuit_train_only",
        "data_control",
    ):
        assert arm in saved["arms"]
        assert str(0) in saved["arms"][arm]
    assert saved["cluster"]["param_count"] > 0
    assert saved["data"]["overlap_with_held_out"] == 0
    assert isinstance(payload["summary"]["a_beats_random_reset"], bool)
    assert "primitive_step_accuracy" in payload["summary"]["a_beats_random_reset_detail"]


def test_training_records_probe_history_at_every_eval():
    """The probe hook keeps a learning curve, not just the final readout."""
    torch.manual_seed(21)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("mlp_neuron", 0, index=1)
    target = build_fine_target_set(model, [unit], bases)
    tokenizer = _fake_tokenizer()
    examples = build_stage_b_examples(
        seed=5,
        n_train_per_surface=1,
        n_val_per_surface=0,
        forbidden_prompts=(),
    )
    rows = tokenize_stage_b_rows(
        tokenizer, filter_pool(examples, STAGE_B_TRAIN_POOL)[:2], max_length=32
    )
    calls: list[int] = []

    def probe(live_model):
        calls.append(1)
        was = live_model.training
        live_model.eval()
        try:
            return {"step_accuracy": 0.5, "n_step_tokens": 4}
        finally:
            live_model.train(was)

    detail = train_fine_target_set(
        model,
        target,
        rows,
        steps=4,
        lr=1e-3,
        batch_size=1,
        seed=0,
        eval_every=2,
        probe_fn=probe,
    )
    assert len(calls) == 2
    assert [entry["step"] for entry in detail["probe_history"]] == [2, 4]
    assert detail["probe_history"][0]["probe"]["step_accuracy"] == 0.5
    # No val rows means no best step, so the final probe is the readout.
    assert detail["probe_at_best_step"]["step"] == 4


def test_probe_failure_is_recorded_without_losing_training():
    torch.manual_seed(22)
    model = _tiny_llama()
    bases = _bases(model, rank=2)
    unit = CircuitUnit("mlp_neuron", 0, index=2)
    target = build_fine_target_set(model, [unit], bases)
    tokenizer = _fake_tokenizer()
    examples = build_stage_b_examples(
        seed=6,
        n_train_per_surface=1,
        n_val_per_surface=0,
        forbidden_prompts=(),
    )
    rows = tokenize_stage_b_rows(
        tokenizer, filter_pool(examples, STAGE_B_TRAIN_POOL)[:2], max_length=32
    )

    def probe(live_model):
        raise RuntimeError("boom")

    detail = train_fine_target_set(
        model,
        target,
        rows,
        steps=2,
        lr=1e-3,
        batch_size=1,
        seed=0,
        eval_every=1,
        probe_fn=probe,
    )
    assert detail["steps"] == 2
    assert "boom" in detail["probe_history"][0]["probe"]["error"]


def test_probe_at_picks_closest_earlier_entry():
    history = [{"step": 25, "probe": {"step_accuracy": 0.1}}, {"step": 50, "probe": {"step_accuracy": 0.2}}]
    assert _probe_at(history, 50)["probe"]["step_accuracy"] == 0.2
    assert _probe_at(history, 40)["step"] == 25
    assert _probe_at(history, 0)["step"] == 50
    assert _probe_at([], 10) is None


def test_probe_examples_prefer_focus_primitive_and_stay_deterministic():
    from experiments.distill.label_free_stage_b import _probe_examples

    examples = build_held_out_examples(
        seed=0,
        n_discovery_per_surface=2,
        n_confirmation_per_surface=1,
        n_held_out_per_surface=2,
    )
    picked = _probe_examples(examples, {}, n=6, focus="position_format")
    again = _probe_examples(examples, {}, n=6, focus="position_format")
    assert [str(item.prompt) for item in picked] == [str(item.prompt) for item in again]
    assert len(picked) == min(6, len(examples))

    def focus_steps(item) -> list[str]:
        return [str(step.get("primitive")) for step in (item.meta or {}).get("steps") or []]

    if any("position_format" in focus_steps(item) for item in examples):
        assert all("position_format" in focus_steps(item) for item in picked)
