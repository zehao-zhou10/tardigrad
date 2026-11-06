#!/usr/bin/env python3
"""Turn the cluster into a continuous dial: alpha on the clean-minus-corrupt delta.

Ablation asks "is the set necessary" and answers with a single number.  This
driver asks the question you actually need for intervention: *how much of the
cluster's signal should be injected?*  At every member site it patches

    value(alpha) = corrupt_act + alpha * (clean_act - corrupt_act)

and sweeps alpha.  alpha=0 reproduces the corrupted run, alpha=1 reproduces the
clean run, alpha>1 over-drives.  Sufficiency was measured above 1.0, so there is
real headroom past alpha=1 - but fluency is the constraint, so every point also
records perplexity, arc and facts.

Read the result as two curves: format-step accuracy against alpha, and guard
metrics against alpha.  The usable dial setting is the largest alpha that keeps
accuracy at its plateau without moving the guard.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import load_direction_bases, units_from_names
from tardigrad.circuits.fine_units import capture_fine_activations, patch_fine_units
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patching import _score_start, sequence_score
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.steps import join_targets, steps_from_meta

from experiments.distill.eval_guard import guard_delta, guard_metrics
from experiments.distill.label_free_cluster_recheck import (
    _build_split,
    _data_counts,
    _load_model,
    _write_json,
)


def _alphas(raw: Any) -> list[float]:
    values = [float(v) for v in (raw or [0.0, 0.5, 1.0, 1.5, 2.0])]
    return sorted(set(values))


def _step_target_ids(tokenizer, example, max_length: int) -> list[tuple[list[int], int]]:
    """(prefix ids, gold token) for every step boundary in the episode."""
    from experiments.distill.edit_factor import _fit_pair

    steps = steps_from_meta(example.meta)
    out: list[tuple[list[int], int]] = []
    for index in range(len(steps)):
        through = join_targets(steps[: index + 1])
        full, _ = _fit_pair(tokenizer, example.prompt, through, int(max_length))
        if len(full) < 2:
            continue
        out.append((full[:-1], int(full[-1])))
    return out


def run_steering_sweep(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    split_override: dict[str, list] | None = None,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "steering.json"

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
    dominant = str(cluster.get("post_hoc_dominant_label") or "")

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("steering_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("steering_model_load_done")

    max_length = int(cfg.get("max_length") or 128)
    base_seed = int(cfg.get("seed") or 0)
    held_cfg = dict(cfg.get("held_out") or {})
    held_seed = int(held_cfg.get("seed_offset") or (base_seed + 1))
    if split_override:
        held_pairs = list(split_override.get("held_pairs") or [])
    else:
        _, held_pairs = _build_split(
            tokenizer, seed=held_seed, counts=_data_counts(cfg, "held_out"),
            max_length=max_length, pools=("held_out_eval",),
        )
    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    ledger = PassLedger()

    from tardigrad.circuits.label_free import _example_bucket

    picked: list[tuple[Any, Any]] = []
    for example, batch in held_pairs:
        bucket = _example_bucket(example, batch, tokenizer=tokenizer, max_length=max_length)
        if dominant and bucket.startswith("step:") and bucket.split(":", 1)[-1] == dominant:
            picked.append((example, batch))
    if not picked:
        picked = list(held_pairs)
    max_items = int(cfg.get("max_items") or 0)
    if max_items > 0:
        picked = picked[:max_items]
    if not picked:
        raise ValueError("no held-out episodes for the steering sweep")
    emit("steering_data_ready", n_episodes=len(picked))

    # Per-episode activation pairs at the cluster sites: clean vs corrupted run.
    act_cache: list[dict[str, Any]] = []
    for example, batch in picked:
        clean = capture_fine_activations(model, batch.input_ids, units, bases)
        corrupt = capture_fine_activations(model, batch.corrupted_ids, units, bases)
        act_cache.append(
            {"clean": clean, "corrupt": corrupt, "batch": batch, "example": example,
             "targets": _step_target_ids(tokenizer, example, max_length)}
        )
    emit("steering_acts_captured", n=len(act_cache))

    alphas = _alphas(cfg.get("alphas"))
    rows: list[dict[str, Any]] = []
    guard_base = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    for alpha in alphas:
        accs: list[float] = []
        for entry in act_cache:
            batch = entry["batch"]
            clean, corrupt = entry["clean"], entry["corrupt"]
            patches = {
                name: corrupt[name] + float(alpha) * (clean[name] - corrupt[name])
                for name in clean
                if name in corrupt
            }
            with torch.inference_mode(), patch_fine_units(model, patches, units, bases):
                score = float(
                    sequence_score(model, batch.input_ids, _score_start(batch), ledger).detach()
                )
                preds = []
                for prefix, gold in entry["targets"]:
                    ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                    logits = model(input_ids=ids).logits[0, -1]
                    preds.append(float(int(logits.argmax(dim=-1).item()) == gold))
                if preds:
                    accs.append(sum(preds) / len(preds))
            entry.setdefault("scores", {})[alpha] = score
        row = {
            "alpha": alpha,
            "step_accuracy": bootstrap_ci(accs, seed=101) if accs else None,
            "guard": guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device),
            "n_episodes": len(accs),
        }
        row["guard_delta"] = guard_delta(guard_base, row["guard"])
        rows.append(row)
        emit("steering_alpha_done", alpha=alpha,
             acc=round(float((row["step_accuracy"] or {}).get("mean", 0.0)), 4))

    # alpha=1 is the clean run, so its accuracy is the ceiling reference.
    reference = next((r for r in rows if abs(float(r["alpha"]) - 1.0) < 1e-9), None)
    best = max(
        rows,
        key=lambda r: float((r.get("step_accuracy") or {}).get("mean") or 0.0),
    )
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "dominant_label": dominant,
        "config": cfg,
        "n_units": len(units),
        "alphas": alphas,
        "rows": rows,
        "guard_baseline": guard_base,
        "alpha_1_accuracy": (reference or {}).get("step_accuracy"),
        "best_alpha": best.get("alpha"),
        "best_accuracy": best.get("step_accuracy"),
    }
    _write_json(path, payload)
    emit("steering_done", best_alpha=best.get("alpha"))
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

    payload = run_steering_sweep(
        cfg,
        artifact_path=args.artifact,
        out_dir=args.out_dir,
        cluster_id=int(args.cluster_id),
        progress=progress,
    )
    print(json.dumps({"best_alpha": payload["best_alpha"],
                      "best_accuracy": payload["best_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
