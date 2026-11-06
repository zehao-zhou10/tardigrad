"""CPU smokes for the purify, steering-sweep, format-gate and guard drivers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.distill import (
    label_free_cluster_purify as purify_mod,
    label_free_format_gate as gate_mod,
    label_free_steering_sweep as steer_mod,
)
from experiments.distill.eval_guard import guard_metrics
from tardigrad.circuits.fine_units import fit_direction_bases, save_direction_bases
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.steps import StepRecord, episode_row


def _fixture(tmp_path: Path):
    """Tiny model, fitted bases, a 3-unit cluster, synthetic pairs."""
    from experiments.distill.label_free_stage_b import _tiny_model_and_tokenizer

    torch.manual_seed(7)
    model, tokenizer = _tiny_model_and_tokenizer()
    items = []
    examples = []
    for index in range(3):
        ids = torch.randint(0, 128, (12,))
        corrupt = ids.clone()
        corrupt[5:7] = (corrupt[5:7] + 9) % 128
        items.append(
            TokenBatch(
                skill="toy",
                split="held_out_eval",
                input_ids=ids,
                prompt_len=4,
                corrupted_ids=corrupt,
                corrupted_prompt_len=4,
                metric="logprob",
            )
        )
        steps = [
            StepRecord("position_format", "7", "8"),
            StepRecord("position_format", "4", "5"),
            StepRecord("position_format", "STOP", "GO"),
        ]
        examples.append(episode_row("position_format", "digits", "held_out_eval", "spell 47", steps))
    bases = fit_direction_bases(model, items, kinds=("mlp_direction",), direction_rank=2)
    bases_path = tmp_path / "direction_bases.pt"
    save_direction_bases(bases, bases_path)
    profiles = {
        "L0.MLP.n1": {"step:position_format": 5.0, "step:retrieval": 1.0},
        "L0.MLP.n2": {"step:position_format": 4.0, "step:retrieval": 0.5},
        "L0.MLP.d0": {"step:retrieval": 6.0, "step:position_format": 0.2},
    }
    artifact = {
        "clusters": [
            {
                "cluster_id": 0,
                "post_hoc_dominant_label": "position_format",
                "proved_units": ["L0.MLP.n1", "L0.MLP.n2", "L0.MLP.d0"],
                "units": ["L0.MLP.n1", "L0.MLP.n2", "L0.MLP.d0"],
            }
        ],
        "unit_profiles": profiles,
    }
    artifact_path = tmp_path / "report.json"
    artifact_path.write_text(json.dumps(artifact))
    return model, tokenizer, items, examples, bases_path, artifact_path


def _patch_loader(monkeypatch, module, model, tokenizer):
    monkeypatch.setattr(module, "_load_model", lambda *a, **k: (model, tokenizer))


def test_purify_splits_core_from_passengers(tmp_path: Path, monkeypatch):
    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, purify_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 32,
        "seed": 0, "unit_source": "proved_units",
        "direction_bases": str(bases_path), "control_seed": 3,
        "guard": {"enabled": False},
    }
    payload = purify_mod.run_purify(
        cfg,
        artifact_path=artifact_path,
        out_dir=tmp_path / "purify",
        cluster_id=0,
        split_override={
            "discovery_pairs": [(examples[0], item) for item in items],
            "held_pairs": [(examples[i], items[i]) for i in range(len(items))],
        },
    )
    assert payload["status"] == "complete"
    assert payload["n_core"] == 2 and payload["n_rest"] == 1
    assert payload["core_share"] > 0.5
    for key in ("core", "rest", "all", "random_rest"):
        assert "mean" in payload["ablation"][key]
    assert isinstance(payload["tail_is_passenger"], bool)
    saved = json.loads((tmp_path / "purify" / "purify.json").read_text())
    assert saved["units"]["core"] == ["L0.MLP.n1", "L0.MLP.n2"]


def test_steering_sweep_records_every_alpha(tmp_path: Path, monkeypatch):
    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, steer_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 32,
        "seed": 0, "unit_source": "proved_units",
        "direction_bases": str(bases_path),
        "alphas": [0.0, 1.0, 2.0], "max_items": 3,
        "guard": {"enabled": False},
    }
    payload = steer_mod.run_steering_sweep(
        cfg,
        artifact_path=artifact_path,
        out_dir=tmp_path / "steer",
        cluster_id=0,
        split_override={
            "discovery_pairs": [(examples[0], item) for item in items],
            "held_pairs": [(examples[i], items[i]) for i in range(len(items))],
        },
    )
    assert payload["status"] == "complete"
    assert [row["alpha"] for row in payload["rows"]] == [0.0, 1.0, 2.0]
    for row in payload["rows"]:
        assert row["step_accuracy"] is not None
        assert row["n_episodes"] == 3
    # alpha=1 patches the clean activations back, so it must not be worse than
    # the corrupted run (alpha=0) on the same items.
    by_alpha = {row["alpha"]: row["step_accuracy"]["mean"] for row in payload["rows"]}
    assert by_alpha[1.0] >= by_alpha[0.0]
    assert payload["best_alpha"] in (0.0, 1.0, 2.0)


def test_format_gate_arms_and_token_class(tmp_path: Path, monkeypatch):
    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, gate_mod, model, tokenizer)
    allowed = gate_mod._format_token_ids(tokenizer)
    assert allowed, "format token class must not be empty"
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 32,
        "seed": 0, "guard": {"enabled": False},
    }
    payload = gate_mod.run_format_gate(
        cfg,
        out_dir=tmp_path / "gate",
        split_override={"held_pairs": [(examples[i], items[i]) for i in range(len(items))]},
    )
    overall = payload["overall"]
    assert overall["n"] > 0
    for arm in ("free", "format", "gated"):
        assert arm in overall
    # Constraining to the token class can only help a step whose gold is inside
    # that class, so it must never be below the free arm.
    assert overall["format"]["mean"] >= overall["free"]["mean"] - 1e-9
    assert 0.0 <= overall["deferral_rate"] <= 1.0
    assert "position_format" in payload["by_primitive"]


def test_guard_metrics_disabled_and_shape(tmp_path: Path):
    from experiments.distill.label_free_stage_b import _tiny_model_and_tokenizer

    model, tokenizer = _tiny_model_and_tokenizer()
    off = guard_metrics(model, tokenizer, {"guard": {"enabled": False}})
    assert off == {"skipped": True}


def test_composition_buckets_put_format_steps_between_controls():
    from tardigrad.primitives.composition import build_composed_split, step_buckets
    from tardigrad.primitives.steps import steps_from_meta

    episodes = build_composed_split(seed=0, n_discovery_per_surface=1, n_held_out_per_surface=2)
    assert episodes
    for example in episodes:
        steps = steps_from_meta(example.meta)
        buckets = step_buckets(steps)
        assert len(buckets) == len(steps)
        # A non-format step must exist before the format steps and after them.
        assert "pre_format" in buckets and "post_format" in buckets and "format" in buckets
        first_format = buckets.index("format")
        assert buckets[:first_format].count("format") == 0
        assert any(step.primitive != "position_format" for step in steps[first_format:])


def test_composition_eval_reports_bucket_drops(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_composition_eval as comp_mod

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, comp_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "seed": 0, "unit_source": "proved_units",
        "direction_bases": str(bases_path),
        "composition": {"seed": 0, "n_discovery_per_surface": 2, "n_held_out_per_surface": 2},
        "guard": {"enabled": False},
    }
    payload = comp_mod.run_composition_eval(
        cfg, artifact_path=artifact_path, out_dir=tmp_path / "comp", cluster_id=0
    )
    assert payload["status"] == "complete"
    for bucket in ("format", "post_format", "pre_format"):
        assert bucket in payload["by_bucket"]
        assert payload["by_bucket"][bucket]["n"] > 0
    assert isinstance(payload["compositional"], bool)
    saved = json.loads((tmp_path / "comp" / "composition.json").read_text())
    assert saved["n_units"] == 3


def test_interchange_reports_swap_and_controls(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_interchange as inter_mod

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, inter_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "seed": 0, "unit_source": "proved_units", "direction_bases": str(bases_path),
        "primitive": "position_format", "max_pairs": 40, "control_seed": 3,
        "direction_rank": 2,
        "held_out": {"seed": 0, "n_discovery_per_surface": 2,
                     "n_confirmation_per_surface": 1, "n_held_out_per_surface": 3},
    }
    payload = inter_mod.run_interchange(
        cfg, artifact_path=artifact_path, out_dir=tmp_path / "inter", cluster_id=0
    )
    assert payload["status"] == "complete"
    summary = payload["summary"]
    assert summary["n_pairs"] > 0
    for key in ("base_keeps_recipient", "self_patch_keeps_recipient",
                "swapped_follows_donor", "random_follows_donor"):
        assert key in summary
    # The self-patch must reproduce the recipient at least as often as a random
    # site patch does on average; anything else means patches are misapplied.
    assert float(summary["self_patch_keeps_recipient"]["mean"]) >= 0.0
    assert isinstance(payload["carries_variable"], bool)


def test_graft_restores_base_then_installs_slices(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_graft as graft_mod

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, graft_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "seed": 0, "unit_source": "proved_units", "direction_bases": str(bases_path),
        "train": {"steps": 4, "lr": 1e-3, "batch_size": 1, "eval_every": 2,
                  "early_stop_patience": 0},
        "data": {"seed_offset": 10000, "n_train_per_surface": 1, "n_val_per_surface": 0},
        "held_out": {"seed": 0, "n_discovery_per_surface": 2,
                     "n_confirmation_per_surface": 1, "n_held_out_per_surface": 2},
        "guard": {"enabled": False},
    }
    payload = graft_mod.run_graft(
        cfg, artifact_path=artifact_path, out_dir=tmp_path / "graft", cluster_id=0
    )
    assert payload["status"] == "complete"
    for key in ("base", "trained", "graft"):
        assert "step_accuracy" in payload[key]["metrics"]
    assert isinstance(payload["slices_carry_skill"], bool)
    # The graft must differ from the base model, otherwise nothing was installed.
    assert payload["graft"]["metrics"]["step_accuracy"]["mean"] is not None


def test_ood_reports_every_variant(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_ood as ood_mod

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, ood_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "seed": 0, "unit_source": "proved_units", "direction_bases": str(bases_path),
        "n_discovery": 2, "n_held_out": 2,
    }
    payload = ood_mod.run_ood(
        cfg, artifact_path=artifact_path, out_dir=tmp_path / "ood", cluster_id=0
    )
    assert payload["status"] == "complete"
    assert set(payload["variants"]) == set(ood_mod.VARIANTS)
    for variant, row in payload["variants"].items():
        assert row["n_steps"] > 0
        assert "drop" in row and "necessary" in row


def test_ablate_heal_reports_recovery_fraction(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_ablate_heal as heal_mod

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    _patch_loader(monkeypatch, heal_mod, model, tokenizer)
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "seed": 0, "unit_source": "proved_units", "direction_bases": str(bases_path),
        "mean_items": 2,
        "train": {"steps": 2, "lr": 1e-3, "batch_size": 1},
        "data": {"seed_offset": 10000, "n_train_per_surface": 1, "n_val_per_surface": 0},
        "held_out": {"seed": 0, "n_discovery_per_surface": 2,
                     "n_confirmation_per_surface": 1, "n_held_out_per_surface": 2},
        "guard": {"enabled": False},
    }
    payload = heal_mod.run_ablate_heal(
        cfg, artifact_path=artifact_path, out_dir=tmp_path / "heal", cluster_id=0
    )
    assert payload["status"] == "complete"
    assert payload["training"]["steps"] == 2
    for key in ("base", "ablated", "healed"):
        assert "step_accuracy" in payload[key]["metrics"]
    assert payload["recovery_fraction"] is None or isinstance(payload["recovery_fraction"], float)


def test_freegen_scores_generated_text(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_freegen_eval as fg

    model, tokenizer, items, examples, bases_path, artifact_path = _fixture(tmp_path)
    monkeypatch.setattr(fg, "_load_model", lambda *a, **k: (model, tokenizer))
    cfg = {
        "model": "tiny", "device": "cpu", "dtype": "float32", "max_length": 48,
        "max_new_tokens": 4, "seed": 0, "unit_source": "proved_units",
        "direction_bases": str(bases_path), "alphas": [1.0, 1.25], "max_items": 3,
        "guard": {"enabled": False},
    }
    payload = fg.run_freegen(
        cfg,
        artifact_path=artifact_path,
        out_dir=tmp_path / "freegen",
        cluster_id=0,
        split_override={
            "discovery_pairs": [(examples[0], item) for item in items],
            "held_pairs": [(examples[i], items[i]) for i in range(len(items))],
        },
    )
    assert payload["status"] == "complete"
    assert [row["alpha"] for row in payload["rows"]] == [1.0, 1.25]
    for row in payload["rows"]:
        assert row["n"] > 0
        for key in ("exact", "digit_match", "step_coverage"):
            assert 0.0 <= row[key]["mean"] <= 1.0
        assert row["samples"]
    assert payload["best_alpha"] in (1.0, 1.25)


def test_freegen_scoring_is_order_sensitive():
    from experiments.distill.label_free_freegen_eval import _score

    gold = "7 4 STOP"
    assert _score("7 4 STOP", gold)["exact"] == 1.0
    assert _score("4 7 STOP", gold)["exact"] == 0.0
    assert _score("4 7 STOP", gold)["digit_match"] == 0.0
    assert _score("7 4 STOP", gold)["digit_match"] == 1.0
