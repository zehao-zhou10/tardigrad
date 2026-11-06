#!/usr/bin/env python3
"""Weight transplant: do the *trained slice weights* carry the skill?

Stage B trains the cluster's slices and evaluates in place, which cannot tell
"the weights learned something that belongs to these slices" from "the model as
a whole moved". This driver separates the two: train the slices, snapshot them,
restore the untouched base model, then install only the trained slice values
into that base and re-evaluate.

If format accuracy rises on the grafted model, the skill is carried by those
slices. If it does not, the earlier gain came from the surrounding weights.

Guard metrics are recorded for the base, the trained model and the graft.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import (
    build_fine_target_set,
    build_held_out_examples,
    build_stage_b_examples,
    filter_pool,
    load_direction_bases,
    tokenize_stage_b_rows,
    train_fine_target_set,
    units_from_names,
)
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import restore_state, snapshot_state

from experiments.distill.eval_guard import guard_metrics
from experiments.distill.label_free_cluster_recheck import _load_model, _write_json


def _step_accuracy(model, tokenizer, examples, *, max_length: int, ledger) -> dict[str, Any]:
    from experiments.distill.label_free_stage_b import _example_step_pairs, _step_metrics

    was = model.training
    model.eval()
    try:
        records = _example_step_pairs(model, tokenizer, examples, max_length=max_length, ledger=ledger)
    finally:
        model.train(was)
    summary = _step_metrics(records, seed=0)["summary"]
    return {
        "step_accuracy": summary["step_accuracy"],
        "episode_accuracy": summary["episode_accuracy"],
        "by_type": {
            kind: round(float(ci["mean"]), 4)
            for kind, ci in (summary.get("step_accuracy_by_type") or {}).items()
        },
    }


def run_graft(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "graft.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    artifact = json.loads(Path(artifact_path).read_text())
    cluster = list(artifact.get("clusters") or [])[cluster_id]
    unit_source = str(cfg.get("unit_source") or "proved_units")
    limit = int(cfg.get("cluster_proof_max_units") or 0)
    names = list(cluster.get(unit_source) or cluster.get("units") or [])
    if limit > 0:
        names = names[:limit]
    units = units_from_names([str(n) for n in names])

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("graft_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("graft_model_load_done")

    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    max_length = int(cfg.get("max_length") or 128)
    target = build_fine_target_set(model, units, bases)

    held_cfg = dict(cfg.get("held_out") or {})
    held_examples = build_held_out_examples(
        seed=int(held_cfg.get("seed") or 0),
        n_discovery_per_surface=int(held_cfg.get("n_discovery_per_surface") or 4),
        n_confirmation_per_surface=int(held_cfg.get("n_confirmation_per_surface") or 2),
        n_held_out_per_surface=int(held_cfg.get("n_held_out_per_surface") or 5),
    )
    forbidden = {str(example.prompt) for example in held_examples}
    data_cfg = dict(cfg.get("data") or {})
    examples = build_stage_b_examples(
        seed=int(cfg.get("seed") or 0) + int(data_cfg.get("seed_offset") or 10_000),
        n_train_per_surface=int(data_cfg.get("n_train_per_surface") or 14),
        n_val_per_surface=int(data_cfg.get("n_val_per_surface") or 2),
        forbidden_prompts=forbidden,
    )
    train_rows = tokenize_stage_b_rows(
        tokenizer, filter_pool(examples, "stage_b_train"), max_length=max_length
    )
    val_rows = tokenize_stage_b_rows(
        tokenizer, filter_pool(examples, "stage_b_val"), max_length=max_length
    )
    if not train_rows:
        raise ValueError("no stage-b training rows")
    emit("graft_data_ready", train=len(train_rows), held_out=len(held_examples))

    ledger = PassLedger()
    base_state = snapshot_state(model)
    base_metrics = _step_accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    base_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    emit("graft_base_done", step=round(float(base_metrics["step_accuracy"]["mean"]), 4))

    train_cfg = dict(cfg.get("train") or {})
    detail = train_fine_target_set(
        model,
        target,
        train_rows,
        steps=int(train_cfg.get("steps") or 400),
        lr=float(train_cfg.get("lr") or 3e-4),
        batch_size=int(train_cfg.get("batch_size") or 8),
        seed=int(cfg.get("seed") or 0),
        eval_every=int(train_cfg.get("eval_every") or 25),
        val_rows=val_rows,
        early_stop_patience=train_cfg.get("early_stop_patience", 6),
        progress=progress,
    )
    trained_metrics = _step_accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    trained_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    trained_slices = target.snapshot(model)
    emit("graft_trained_done", step=round(float(trained_metrics["step_accuracy"]["mean"]), 4))

    # Graft: untouched base weights + only the trained slice values.
    restore_state(model, base_state)
    target.restore(model, trained_slices)
    graft_metrics = _step_accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    graft_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    emit("graft_applied_done", step=round(float(graft_metrics["step_accuracy"]["mean"]), 4))

    def mean_of(entry: dict[str, Any]) -> float:
        return float(entry["step_accuracy"]["mean"])

    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "n_units": len(units),
        "param_count": int(target.param_count),
        "config": cfg,
        "training": detail,
        "base": {"metrics": base_metrics, "guard": base_guard},
        "trained": {"metrics": trained_metrics, "guard": trained_guard},
        "graft": {"metrics": graft_metrics, "guard": graft_guard},
        "graft_gain": mean_of(graft_metrics) - mean_of(base_metrics),
        "training_gain": mean_of(trained_metrics) - mean_of(base_metrics),
        "slices_carry_skill": bool(
            mean_of(graft_metrics) - mean_of(base_metrics) > 0.05
            and mean_of(graft_metrics) >= 0.5 * mean_of(trained_metrics) + 0.5 * mean_of(base_metrics)
        ),
    }
    _write_json(path, payload)
    emit("graft_done", gain=round(payload["graft_gain"], 4), carries=payload["slices_carry_skill"])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cluster-id", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    progress_path = args.out_dir / "progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **fields}
        print(json.dumps(row), flush=True)
        with progress_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    payload = run_graft(
        cfg, artifact_path=args.artifact, out_dir=args.out_dir, cluster_id=int(args.cluster_id), progress=progress
    )
    print(json.dumps({k: payload[k] for k in ("graft_gain", "training_gain", "slices_carry_skill")}, indent=2))


if __name__ == "__main__":
    main()
