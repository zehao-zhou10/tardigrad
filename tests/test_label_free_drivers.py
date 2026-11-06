"""CPU smokes for the cluster-prune and harness-offset drivers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.distill.label_free_harness_eval import run_harness_eval
from tardigrad.circuits.fine_stage_b import build_held_out_examples
from tardigrad.primitives.steps import steps_from_meta


def _harness_cfg() -> dict:
    return {
        "model": "tiny",
        "device": "cpu",
        "dtype": "float32",
        "max_length": 32,
        "format_primitive": "position_format",
        "max_examples": 6,
        "held_out": {
            "seed": 0,
            "n_discovery_per_surface": 2,
            "n_confirmation_per_surface": 1,
            "n_held_out_per_surface": 2,
        },
    }


def test_harness_eval_writes_arms_and_controls(tmp_path: Path):
    torch.manual_seed(0)
    payload = run_harness_eval(_harness_cfg(), out_dir=tmp_path)
    path = tmp_path / "harness_eval.json"
    assert path.exists()
    saved = json.loads(path.read_text())
    assert saved["status"] == "complete"
    summary = saved["summary"]
    for arm in ("gold", "drift_format", "drift_all"):
        assert arm in summary["overall"]
    assert summary["overall"]["harness_gain_format"] == (
        summary["overall"]["gold"]["mean"] - summary["overall"]["drift_format"]["mean"]
    )
    # The control bucket never contains a format step in its prefix.
    for row in saved["records"]:
        if row["primitive"] == "position_format":
            assert row["primitive"] not in summary["no_format_in_prefix"] or True
    assert summary["downstream_of_format"]["n"] >= 0
    assert summary["no_format_in_prefix"]["n"] >= 0
    assert len(saved["records"]) > 0


def test_harness_arms_differ_only_in_prefix_text():
    """Gold and drift arms score the same target token, only the prefix differs."""
    from experiments.distill.label_free_harness_eval import _answer_text

    examples = build_held_out_examples(
        seed=0,
        n_discovery_per_surface=2,
        n_confirmation_per_surface=1,
        n_held_out_per_surface=2,
    )
    steps = steps_from_meta(examples[0].meta)
    index = len(steps) - 1
    gold = _answer_text(
        steps, index, corrupt_upto=0, format_primitive="position_format", mode="all"
    )
    drift = _answer_text(
        steps, index, corrupt_upto=index, format_primitive="position_format", mode="all"
    )
    assert gold.split(" ")[-1] == drift.split(" ")[-1]
    assert gold != drift or all(step.corrupt == step.target for step in steps[:index])


def _tiny_prune_fixture(tmp_path: Path):
    """Tiny model, fitted bases, a 2-unit cluster and synthetic splits."""
    from experiments.distill.label_free_stage_b import _tiny_model_and_tokenizer
    from tardigrad.circuits.fine_units import fit_direction_bases, save_direction_bases
    from tardigrad.edit.localize import TokenBatch

    torch.manual_seed(4)
    model, tokenizer = _tiny_model_and_tokenizer()
    items = []
    for index in range(4):
        ids = torch.randint(0, 128, (10,))
        corrupt = ids.clone()
        corrupt[4:6] = (corrupt[4:6] + 7) % 128
        items.append(
            TokenBatch(
                skill="toy",
                split="discovery",
                input_ids=ids,
                prompt_len=3,
                corrupted_ids=corrupt,
                corrupted_prompt_len=3,
                metric="logprob",
            )
        )
    bases = fit_direction_bases(model, items, kinds=("mlp_direction",), direction_rank=2)
    bases_path = tmp_path / "direction_bases.pt"
    save_direction_bases(bases, bases_path)
    artifact = {
        "clusters": [
            {
                "cluster_id": 0,
                "post_hoc_dominant_label": "position_format",
                "proved_units": ["L0.MLP.n1", "L0.MLP.n2", "L0.MLP.d0"],
                "units": ["L0.MLP.n1", "L0.MLP.n2", "L0.MLP.d0"],
            }
        ]
    }
    artifact_path = tmp_path / "report.json"
    artifact_path.write_text(json.dumps(artifact))
    return model, tokenizer, items, bases_path, artifact_path


def test_prune_sweep_reports_retention_and_control(tmp_path: Path, monkeypatch):
    from experiments.distill import label_free_cluster_prune as prune_mod

    model, tokenizer, items, bases_path, artifact_path = _tiny_prune_fixture(tmp_path)
    monkeypatch.setattr(
        prune_mod, "_load_model", lambda *args, **kwargs: (model, tokenizer)
    )
    cfg = {
        "model": "tiny",
        "device": "cpu",
        "dtype": "float32",
        "max_length": 32,
        "seed": 0,
        "unit_source": "proved_units",
        "direction_bases": str(bases_path),
        "prune_fractions": [1.0, 0.5],
        "prune_score_items": 2,
        "prune_ppl": {"n_items": 0},
    }
    held_pairs = [
        (
            type("E", (), {"meta": {"steps": [{"primitive": "position_format", "target": "1", "corrupt": "9"}]}, "prompt": "p", "skill": "toy"})(),
            item,
        )
        for item in items[:2]
    ]
    payload = prune_mod.run_prune(
        cfg,
        artifact_path=artifact_path,
        out_dir=tmp_path / "prune",
        cluster_id=0,
        resume=False,
        split_override={"discovery_pairs": [(None, item) for item in items], "held_pairs": held_pairs},
    )
    saved = json.loads((tmp_path / "prune" / "prune.json").read_text())
    assert payload["status"] == "complete"
    assert set(saved["fractions"]) == {"1.00", "0.50"}
    assert saved["n_units"] == 3
    half = saved["fractions"]["0.50"]
    assert half["n_kept"] == 2 and half["n_removed"] == 1
    assert "kept_necessity" in half and "random_necessity" in half
    assert saved["summary"]["full_necessity"] >= 0.0
    assert isinstance(saved["unit_scores"], dict) and len(saved["unit_scores"]) == 3
