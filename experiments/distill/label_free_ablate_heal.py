#!/usr/bin/env python3
"""Ablate and heal: can the rest of the model reabsorb the circuit?

Deleting the cluster costs format accuracy. The interesting question is whether
that loss is permanent: keep the cluster's sites pinned to their mean (so those
units cannot contribute) and fine-tune the *whole rest* of the model on the same
training data. Then remove the pins and re-evaluate.

* recovery with the pins removed means the substrate can reabsorb the function,
  i.e. the 0.15% of parameters is redundant in practice, not just in principle,
* no recovery means the circuit is genuinely load-bearing and irreplaceable at
  this budget.

Guard metrics are recorded before ablation, after ablation, and after healing,
so "healing" cannot be a fluency collapse with format luck.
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
    FineTargetSet,
    build_fine_target_set,
    build_held_out_examples,
    build_stage_b_examples,
    filter_pool,
    lm_batch_loss,
    load_direction_bases,
    tokenize_stage_b_rows,
    units_from_names,
)
from tardigrad.circuits.fine_units import fine_unit_means, patch_fine_units
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import restore_state, snapshot_state

from experiments.distill.eval_guard import guard_metrics
from experiments.distill.label_free_cluster_recheck import _load_model, _write_json


def _accuracy(model, tokenizer, examples, *, max_length: int, ledger) -> dict[str, Any]:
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


def _collate(rows, device):
    from tardigrad.circuits.fine_stage_b import _collate as collate

    return collate(rows, device=device)


def run_ablate_heal(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ablate_heal.json"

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
    emit("heal_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("heal_model_load_done")

    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    max_length = int(cfg.get("max_length") or 128)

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
    train_examples = filter_pool(examples, "stage_b_train")
    train_rows = tokenize_stage_b_rows(tokenizer, train_examples, max_length=max_length)
    if not train_rows:
        raise ValueError("no training rows")

    ledger = PassLedger()
    base_metrics = _accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    base_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    emit("heal_base_done", step=round(float(base_metrics["step_accuracy"]["mean"]), 4))

    # Ablation is a mean patch, so the pin set needs discovery means over
    # TokenBatch items (fine_unit_means reads .input_ids, not the LM rows).
    from experiments.distill.edit_factor import tokenize_example

    discovery_examples = train_examples[: int(cfg.get("mean_items") or 64)]
    discovery_batches = [
        tokenize_example(tokenizer, example, max_length) for example in discovery_examples
    ]
    means = fine_unit_means(model, discovery_batches, units, bases)
    pins = {unit.name: means[unit.name] for unit in units if unit.name in means}
    if not pins:
        raise ValueError("no mean pins available for the cluster")
    emit("heal_pins_ready", n_pins=len(pins))

    ablated_metrics = _accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    # The same measurement as above but with the cluster pinned down.
    model.eval()
    try:
        with patch_fine_units(model, pins, units, bases):
            ablated_metrics = _accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
            ablated_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    finally:
        model.train()
    emit("heal_ablated_done", step=round(float(ablated_metrics["step_accuracy"]["mean"]), 4))

    # Heal: fine-tune everything while the cluster stays pinned.
    train_cfg = dict(cfg.get("train") or {})
    steps = int(train_cfg.get("steps") or 200)
    lr = float(train_cfg.get("lr") or 1e-4)
    batch_size = int(train_cfg.get("batch_size") or 8)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    generator = torch.Generator().manual_seed(int(cfg.get("seed") or 0))
    model.train()
    losses: list[float] = []
    with patch_fine_units(model, pins, units, bases):
        for step in range(steps):
            index = torch.randint(0, len(train_rows), (batch_size,), generator=generator).tolist()
            batch = _collate([train_rows[i] for i in index], device)
            optimizer.zero_grad(set_to_none=True)
            loss = lm_batch_loss(model, batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
            if progress is not None and (step + 1) % 25 == 0:
                progress("heal_step", step=step + 1, steps=steps, loss=round(losses[-1], 4))
    optimizer.zero_grad(set_to_none=True)
    emit("heal_training_done", steps=len(losses), last_loss=round(losses[-1], 4) if losses else None)

    healed_metrics = _accuracy(model, tokenizer, held_examples, max_length=max_length, ledger=ledger)
    healed_guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)

    def mean_of(entry: dict[str, Any]) -> float:
        return float(entry["step_accuracy"]["mean"])

    base_mean = mean_of(base_metrics)
    ablated_mean = mean_of(ablated_metrics)
    healed_mean = mean_of(healed_metrics)
    loss_from_ablation = base_mean - ablated_mean
    recovered = healed_mean - ablated_mean
    fraction = (recovered / loss_from_ablation) if loss_from_ablation > 1e-6 else None

    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "n_units": len(units),
        "config": cfg,
        "base": {"metrics": base_metrics, "guard": base_guard},
        "ablated": {"metrics": ablated_metrics, "guard": ablated_guard},
        "healed": {"metrics": healed_metrics, "guard": healed_guard},
        "loss_from_ablation": loss_from_ablation,
        "recovered": recovered,
        "recovery_fraction": fraction,
        "substrate_reabsorbs": bool(fraction is not None and fraction >= 0.5),
        "training": {"steps": len(losses), "first_loss": losses[0] if losses else None,
                     "last_loss": losses[-1] if losses else None, "lr": lr},
    }
    _write_json(path, payload)
    emit("heal_done", recovery=fraction, reabsorbs=payload["substrate_reabsorbs"])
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

    payload = run_ablate_heal(
        cfg, artifact_path=args.artifact, out_dir=args.out_dir, cluster_id=int(args.cluster_id), progress=progress
    )
    print(json.dumps({k: payload[k] for k in ("recovery_fraction", "substrate_reabsorbs")}, indent=2))


if __name__ == "__main__":
    main()
