"""Ensure stale eval.json in a run dir does not skip edits when forced."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import yaml

from experiments.distill import edit_factor


def test_run_edit_method_skips_when_eval_exists(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "screen-stage1-sae"
    eval_path = out_dir / "sae" / "matched" / "seed-0" / "eval.json"
    eval_path.parent.mkdir(parents=True)
    eval_path.write_text("{}\n")
    calls: list[str] = []

    def fake_run(**kwargs):
        calls.append(kwargs["method_name"])
        return kwargs["model_path"], {}

    monkeypatch.setattr(edit_factor, "run_edit_on_checkpoint", fake_run)
    config = yaml.safe_load(
        (Path("experiments/distill/configs/screen-stage1-sae.yaml")).read_text()
    )
    edit_factor.run_edit_method(
        method={"name": "sae", "kind": "edit", "edit": config["baseline"]["edit"]},
        config=config,
        out_dir=out_dir,
        budgets=[{"name": "matched"}],
        seeds=[0],
        student_path="HuggingFaceTB/SmolLM2-135M-Instruct",
        eval_cfg={},
        data_cfg={},
        split_name="selection",
        dry_run=False,
        skip_eval=False,
        limit=0,
    )
    assert calls == []


def test_run_edit_method_reruns_when_forced(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "screen-stage1-sae"
    eval_path = out_dir / "sae" / "matched" / "seed-0" / "eval.json"
    eval_path.parent.mkdir(parents=True)
    eval_path.write_text("{}\n")
    calls: list[str] = []

    def fake_run(**kwargs):
        calls.append(kwargs["method_name"])
        return kwargs["model_path"], {}

    monkeypatch.setattr(edit_factor, "run_edit_on_checkpoint", fake_run)
    config = yaml.safe_load(
        (Path("experiments/distill/configs/screen-stage1-sae.yaml")).read_text()
    )
    config["edit"]["force_rerun"] = True
    edit_factor.run_edit_method(
        method={"name": "sae", "kind": "edit", "edit": config["baseline"]["edit"]},
        config=config,
        out_dir=out_dir,
        budgets=[{"name": "matched"}],
        seeds=[0],
        student_path="HuggingFaceTB/SmolLM2-135M-Instruct",
        eval_cfg={},
        data_cfg={},
        split_name="selection",
        dry_run=False,
        skip_eval=False,
        limit=0,
    )
    assert calls == ["sae"]
