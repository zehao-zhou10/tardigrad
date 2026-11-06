#!/usr/bin/env python3
"""Turn the cluster into a continuous dial: alpha on the clean-minus-corrupt delta.

Ablation asks "is the set necessary" and answers with a single number.  This
driver asks the question you actually need for intervention: *how much of the
cluster's signal should be injected?*  At every member site it patches

    value(alpha) = mean_act + alpha * (clean_act - mean_act)

and sweeps alpha.  alpha=0 is the standard mean-ablation baseline (the drop we
already measure as necessity), alpha=1 is the intact model, alpha>1 over-drives.
Both endpoints are captured on the same input, so sequence lengths always match;
using the corrupted-run activations instead makes the delta undefined whenever
the corrupt text tokenises to a different length.  Sufficiency was measured above 1.0, so there is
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
from tardigrad.circuits.fine_units import (
    capture_fine_activations,
    fine_unit_means,
    patch_fine_units,
)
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

    # alpha=0 anchor: each unit's mean activation over DISCOVERY data (the same
    # mean-ablation baseline the necessity numbers use).
    if split_override:
        discovery_pairs = list(split_override.get("discovery_pairs") or [])
    else:
        # Same discovery seed convention as the prune and recheck drivers, so
        # the mean anchor comes from the data the cluster was actually found on.
        _, discovery_pairs = _build_split(
            tokenizer,
            seed=int(dict(cfg.get("data") or {}).get("seed_offset") or (int(cfg.get("seed") or 0) + 1)),
            counts=_data_counts(cfg, "data"),
            max_length=max_length,
            pools=("discovery",),
        )
    discovery_items = [batch for _, batch in discovery_pairs]
    if not discovery_items:
        raise ValueError("steering sweep needs discovery items for the mean anchor")
    means = fine_unit_means(model, discovery_items, units, bases)
    # Episode-independent clean statistics, used only for the guard: guard text
    # is not one of the scored episodes, so it needs a constant patch.
    clean_totals: dict[str, torch.Tensor] = {}
    for item in discovery_items:
        acts = capture_fine_activations(model, item.input_ids, units, bases)
        for name, value in acts.items():
            flat = value.detach().float().mean()
            clean_totals[name] = clean_totals.get(name, torch.zeros_like(flat)) + flat
    clean_mean = {
        name: (total / max(1, len(discovery_items))) for name, total in clean_totals.items()
    }
    emit("steering_means_done", n_units=len(means))

    # Clean activations at the cluster sites for each held-out episode.
    act_cache: list[dict[str, Any]] = []
    for example, batch in picked:
        clean = capture_fine_activations(model, batch.input_ids, units, bases)
        act_cache.append(
            {"clean": clean, "batch": batch, "example": example,
             "targets": _step_target_ids(tokenizer, example, max_length)}
        )
    emit("steering_acts_captured", n=len(act_cache))

    # Reasoning accuracy per alpha (generation-based exact match). The Stage B
    # reasoning block used n=12 and the base model scored 0.0, so it had no
    # headroom; this measures the dial against a real reasoning readout.
    reasoning_cfg = dict(cfg.get("reasoning") or {})
    reasoning_examples = []
    if int(reasoning_cfg.get("n_per_skill") or 0) > 0:
        try:
            from tardigrad.edit.data import load_skills

            loaded = load_skills(
                list(reasoning_cfg.get("skills") or ["procedural", "gsm8k", "arc"]),
                n_train=0,
                n_val=int(reasoning_cfg.get("n_per_skill") or 0),
                seed=int(reasoning_cfg.get("seed") or 0),
            )
            reasoning_examples = [row for rows in loaded.values() for row in rows]
            emit("steering_reasoning_ready", n=len(reasoning_examples))
        except Exception as exc:
            emit("steering_reasoning_skipped", error=f"{type(exc).__name__}: {exc}")

    alphas = _alphas(cfg.get("alphas"))
    rows: list[dict[str, Any]] = []
    guard_base = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    for alpha in alphas:
        accs: list[float] = []
        preds_all: list[int] = []
        golds_all: list[int] = []
        for entry in act_cache:
            batch = entry["batch"]
            clean = entry["clean"]
            patches = {}
            for name, value in clean.items():
                anchor = means.get(name)
                if anchor is None:
                    continue
                anchor = anchor.to(device=value.device, dtype=value.dtype)
                patches[name] = anchor + float(alpha) * (value - anchor)
            with torch.inference_mode(), patch_fine_units(model, patches, units, bases):
                score = float(
                    sequence_score(model, batch.input_ids, _score_start(batch), ledger).detach()
                )
                preds = []
                for prefix, gold in entry["targets"]:
                    ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                    logits = model(input_ids=ids).logits[0, -1]
                    predicted = int(logits.argmax(dim=-1).item())
                    preds.append(float(predicted == gold))
                    preds_all.append(predicted)
                    golds_all.append(int(gold))
                if preds:
                    accs.append(sum(preds) / len(preds))
            entry.setdefault("scores", {})[alpha] = score
        guard_patches = {}
        for name, anchor in means.items():
            if name not in clean_mean:
                continue
            anchor_value = anchor.to(device=clean_mean[name].device, dtype=clean_mean[name].dtype)
            guard_patches[name] = anchor_value + float(alpha) * (clean_mean[name] - anchor_value)
        was_training = model.training
        model.eval()
        try:
            with patch_fine_units(model, guard_patches, units, bases):
                guard = guard_metrics(
                    model, tokenizer, cfg, ledger, max_length=max_length, device=device
                )
        finally:
            model.train(was_training)
        distinct_predictions = len(set(preds_all))
        top_prediction_share = (
            max((preds_all.count(token) for token in set(preds_all)), default=0) / len(preds_all)
            if preds_all
            else None
        )
        reasoning_scores = None
        if reasoning_examples:
            try:
                from experiments.distill.edit_factor import score_examples

                was_r = model.training
                model.eval()
                try:
                    with torch.no_grad(), patch_fine_units(model, guard_patches, units, bases):
                        grouped = score_examples(
                            model,
                            tokenizer,
                            reasoning_examples,
                            ledger,
                            int(reasoning_cfg.get("max_new") or 8),
                        )
                finally:
                    model.train(was_r)
                flat = [float(v) for values in grouped.values() for v in values]
                if flat:
                    reasoning_scores = bootstrap_ci(flat, seed=202)
                    reasoning_scores["n"] = len(flat)
            except Exception as exc:
                reasoning_scores = {"error": f"{type(exc).__name__}: {exc}"}
        row = {
            "alpha": alpha,
            "reasoning_accuracy": reasoning_scores,
            "step_accuracy": bootstrap_ci(accs, seed=101) if accs else None,
            "n_step_tokens": len(preds_all),
            "distinct_predictions": distinct_predictions,
            "top_prediction_share": top_prediction_share,
            "predictions": preds_all,
            "golds": golds_all,
            "guard": guard,
            "n_episodes": len(accs),
        }
        row["guard_delta"] = guard_delta(guard_base, row["guard"])
        rows.append(row)
        emit("steering_alpha_done", alpha=alpha,
             acc=round(float((row["step_accuracy"] or {}).get("mean", 0.0)), 4))

    # alpha=1 restores the intact model, so it is the ceiling reference.
    reference = next((r for r in rows if abs(float(r["alpha"]) - 1.0) < 1e-9), None)
    best = max(
        rows,
        key=lambda r: float((r.get("step_accuracy") or {}).get("mean") or 0.0),
    )
    collapsed = [
        r["alpha"]
        for r in rows
        if r.get("top_prediction_share") is not None and r["top_prediction_share"] >= 0.95
    ]
    payload = {
        "ok": True,
        "status": "complete",
        "collapsed_alphas": collapsed,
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
