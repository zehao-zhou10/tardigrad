#!/usr/bin/env python3
"""How much of a proved fine cluster is redundant?

The ultrawide cluster for ``position_format`` has 250 members and its
restoration recovery is above 1.0, i.e. it can out-recover the clean baseline.
That is the signature of an over-complete scaffold: some members are doing the
work and the rest are duplicates.  This driver measures that directly instead of
guessing from the discovery-time profile.

For each nested keep-fraction of the cluster (ranked by measured per-unit
necessity on held-out own-step items) it reports

* ``kept_necessity``   - ablation drop of the kept subset (should stay high),
* ``removed_necessity``- ablation drop of the removed subset (~0 means redundant),
* ``ppl_delta_removed``- perplexity cost of permanently mean-ablating the
  removed subset, against ``ppl_delta_random`` for a same-size random subset.

A subset that is safe to delete shows ``removed_necessity`` near 0 with
``ppl_delta_removed`` inside the random control's noise.  Writes ``prune.json``
after every fraction so an interrupted run resumes with ``--resume``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import (
    evaluate_lm_loss,
    load_direction_bases,
    tokenize_stage_b_rows,
    units_from_names,
)
from tardigrad.circuits.fine_units import (
    fine_set_ablation_drops,
    fine_unit_ablation_effect,
    fine_unit_means,
    patch_fine_units,
)
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger

from experiments.distill.label_free_cluster_recheck import (
    _build_split,
    _data_counts,
    _load_model,
    _write_json,
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _keep_fractions(raw: Any) -> list[float]:
    values = [float(v) for v in (raw or [1.0, 0.9, 0.75, 0.5, 0.25])]
    cleaned = sorted({min(1.0, max(0.05, v)) for v in values}, reverse=True)
    return cleaned


def _unit_scores(
    model,
    items,
    units,
    means,
    bases,
    ledger: PassLedger,
    *,
    max_items: int,
    progress=None,
) -> dict[str, float]:
    """Per-unit mean absolute-ablation drop, summed over a held-out subsample."""
    chosen = items[: max_items] if max_items > 0 else items
    scores: dict[str, float] = {unit.name: 0.0 for unit in units}
    if not chosen:
        return scores
    for index, item in enumerate(chosen):
        for unit in units:
            mean = means.get(unit.name)
            if mean is None:
                continue
            scores[unit.name] += fine_unit_ablation_effect(
                model, item, unit, mean, bases, ledger
            )
        if progress is not None and (index % 10 == 0):
            progress(
                "prune_unit_scores",
                item=index + 1,
                n_items=len(chosen),
                n_units=len(units),
            )
    return {name: value / len(chosen) for name, value in scores.items()}


def _patches_ready(units, means) -> bool:
    """True when every unit actually has a mean to patch with.

    A silent all-skip patch produced an identical `ppl_removed` at every
    fraction in the first run, which looked like a safe removal and was really
    no measurement at all.  Refuse the ppl arm unless patches will apply.
    """
    if not units:
        return False
    return all(unit.name in means for unit in units)


def _ppl(
    model,
    rows,
    device,
    *,
    units=None,
    means=None,
    bases=None,
    batch_size: int = 8,
) -> float:
    """Perplexity (``exp`` of mean token loss) on the given rows."""
    if not rows:
        return float("nan")
    def _score() -> float:
        loss = float(evaluate_lm_loss(model, rows, device=device, batch_size=batch_size))
        return float(math.exp(min(loss, 20.0)))

    if units:
        patches = {unit.name: means[unit.name] for unit in units if unit.name in means}
        if not patches:
            return float("nan")  # nothing to apply: never report a fake delta
        with patch_fine_units(model, patches, units, bases):
            return _score()
    return _score()


def run_prune(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    resume: bool = True,
    progress=None,
    split_override: dict[str, list] | None = None,
) -> dict[str, Any]:
    """Prune-fraction sweep for one frozen cluster.

    ``split_override`` (``{"discovery_pairs": [...], "held_pairs": [...]}``)
    skips the label-free data build so the sweep can be exercised on CPU
    fixtures without the HF datasets.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prune_path = out_dir / "prune.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    existing = _load_json(prune_path) if resume else None
    if existing and existing.get("status") == "complete":
        emit("prune_already_complete")
        return existing

    artifact = json.loads(Path(artifact_path).read_text())
    clusters = list(artifact.get("clusters") or [])
    if cluster_id < 0 or cluster_id >= len(clusters):
        raise IndexError(f"cluster_id {cluster_id} outside artifact clusters ({len(clusters)})")
    cluster = clusters[cluster_id]
    unit_source = str(cfg.get("unit_source") or "proved_units")
    proof_limit = int(cfg.get("cluster_proof_max_units") or 0)
    names = list(cluster.get(unit_source) or cluster.get("units") or [])
    if proof_limit > 0:
        names = names[:proof_limit]
    if not names:
        raise ValueError("cluster has no units to prune")
    units = units_from_names([str(name) for name in names])
    dominant = str(cluster.get("post_hoc_dominant_label") or "")

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("prune_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("prune_model_load_done")

    max_length = int(cfg.get("max_length") or 128)
    base_seed = int(cfg.get("seed") or 0)
    data_cfg = dict(cfg.get("data") or {})
    held_cfg = dict(cfg.get("held_out") or {})
    discovery_seed = int(data_cfg.get("seed_offset") or (base_seed + 1))
    held_seed = int(held_cfg.get("seed_offset") or discovery_seed)
    discovery_counts = _data_counts(cfg, "data")
    held_counts = _data_counts(cfg, "held_out")
    if split_override:
        discovery_pairs = list(split_override.get("discovery_pairs") or [])
        held_pairs = list(split_override.get("held_pairs") or [])
    else:
        _, discovery_pairs = _build_split(
            tokenizer,
            seed=discovery_seed,
            counts=discovery_counts,
            max_length=max_length,
            pools=("discovery",),
        )
        _, held_pairs = _build_split(
            tokenizer,
            seed=held_seed,
            counts=held_counts,
            max_length=max_length,
            pools=("held_out_eval",),
        )
    discovery_items = [batch for _, batch in discovery_pairs]
    held_items = [batch for _, batch in held_pairs]
    if not held_items:
        raise ValueError("held-out build produced no items")
    emit("prune_data_ready", discovery=len(discovery_items), held_out=len(held_items))

    from tardigrad.circuits.label_free import _example_bucket

    bucket_by_id: dict[int, str] = {}
    for example, batch in held_pairs:
        bucket_by_id[id(batch)] = _example_bucket(
            example, batch, tokenizer=tokenizer, max_length=max_length
        )
    own_items = [
        batch
        for batch in held_items
        if bucket_by_id.get(id(batch), "").startswith("step:")
        and dominant
        and bucket_by_id[id(batch)].split(":", 1)[-1] == dominant
    ]
    own_ids = {id(batch) for batch in own_items}
    off_items = [batch for batch in held_items if id(batch) not in own_ids]
    target_items = own_items or held_items
    emit("prune_items_ready", own=len(target_items), off=len(off_items))

    bases_path = Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    if bases_path.exists():
        bases = load_direction_bases(bases_path)
    else:
        raise FileNotFoundError(f"direction bases missing: {bases_path}")

    ledger = PassLedger()
    means = fine_unit_means(model, discovery_items, units, bases)
    emit("prune_means_done")

    scores = (
        existing.get("unit_scores")
        if existing and existing.get("unit_scores")
        else None
    )
    if not scores:
        scores = _unit_scores(
            model,
            target_items,
            units,
            means,
            bases,
            ledger,
            max_items=int(cfg.get("prune_score_items") or 24),
            progress=progress,
        )
    ranked = sorted(units, key=lambda unit: abs(scores.get(unit.name, 0.0)), reverse=True)

    ppl_cfg = dict(cfg.get("prune_ppl") or {})
    ppl_rows: list = []
    if int(ppl_cfg.get("n_items") or 0) > 0:
        try:
            from tardigrad.edit.data import load_skill

            rows = load_skill(
                "general_ppl",
                n_train=0,
                n_val=int(ppl_cfg.get("n_items") or 16),
                seed=base_seed,
            )
            rows = [row for row in rows if row.split == "val"]
            ppl_rows = tokenize_stage_b_rows(tokenizer, rows, max_length=max_length)
        except Exception as exc:  # dataset access is optional
            emit("prune_ppl_unavailable", error=f"{type(exc).__name__}: {exc}")

    payload: dict[str, Any] = existing or {}
    payload.update(
        {
            "ok": True,
            "status": "running",
            "started_at": payload.get("started_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "artifact": str(artifact_path),
            "cluster_id": int(cluster_id),
            "post_hoc_dominant_label": dominant,
            "n_units": len(units),
            "n_target_items": len(target_items),
            "n_off_items": len(off_items),
            "config": cfg,
            "model": model_name,
        }
    )
    payload["unit_scores"] = {name: round(value, 6) for name, value in scores.items()}
    payload.setdefault("fractions", {})
    _write_json(prune_path, payload)

    base_ppl = _ppl(model, ppl_rows, device) if ppl_rows else float("nan")
    emit("prune_ppl_baseline", ppl=base_ppl if ppl_rows else None)

    fractions = _keep_fractions(cfg.get("prune_fractions"))
    for fraction in fractions:
        key = f"{fraction:.2f}"
        if payload["fractions"].get(key, {}).get("done"):
            emit("prune_skip_done", fraction=fraction)
            continue
        keep = max(1, int(round(len(ranked) * fraction)))
        kept, removed = ranked[:keep], ranked[keep:]
        row: dict[str, Any] = {
            "fraction": fraction,
            "n_kept": len(kept),
            "n_removed": len(removed),
        }
        if removed:
            drops = fine_set_ablation_drops(
                model,
                target_items,
                [kept, removed],
                means,
                bases,
                ledger,
                progress=progress,
            )
            row["kept_necessity"] = bootstrap_ci(drops[0], seed=301)
            row["removed_necessity"] = bootstrap_ci(drops[1], seed=302)
            # A same-size control is only drawable while the kept set is at
            # least as large as the removed set; past 50% keep there is nothing
            # left to sample from, so record that instead of crashing.
            removed_names = {unit.name for unit in removed}
            candidates = [unit for unit in ranked if unit.name not in removed_names]
            control_size = min(len(removed), len(candidates))
            random_subset = (
                random.Random(int(base_seed) + len(removed)).sample(candidates, control_size)
                if control_size > 0
                else []
            )
            row["random_control_size"] = control_size
            if not random_subset:
                row["random_control_unavailable"] = True
            if random_subset:
                random_drops = fine_set_ablation_drops(
                    model, target_items, [random_subset], means, bases, ledger
                )
                row["random_necessity"] = bootstrap_ci(random_drops[0], seed=303)
            if ppl_rows and _patches_ready(removed, means):
                row["ppl_removed"] = _ppl(
                    model, ppl_rows, device, units=removed, means=means, bases=bases
                )
                row["ppl_random"] = (
                    _ppl(model, ppl_rows, device, units=random_subset, means=means, bases=bases)
                    if random_subset
                    else None
                )
                row["ppl_delta_removed"] = float(row["ppl_removed"] - base_ppl)
                row["ppl_delta_random"] = float(row["ppl_random"] - base_ppl)
                row["removal_ppl_safe"] = bool(
                    row["ppl_delta_removed"] <= max(row["ppl_delta_random"], 0.0) + 0.05 * base_ppl
                )
        else:
            drops = fine_set_ablation_drops(
                model, target_items, [kept], means, bases, ledger, progress=progress
            )
            row["kept_necessity"] = bootstrap_ci(drops[0], seed=301)
        row["done"] = True
        payload["fractions"][key] = row
        payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _write_json(prune_path, payload)
        emit(
            "prune_fraction_done",
            fraction=fraction,
            n_kept=len(kept),
            kept_necessity=round(float(row["kept_necessity"]["mean"]), 4),
            removed_necessity=round(float(row.get("removed_necessity", {}).get("mean", 0.0)), 4),
        )

    payload["ppl_baseline"] = base_ppl if ppl_rows else None
    payload["status"] = "complete"
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload["summary"] = _summarise(payload)
    _write_json(prune_path, payload)
    emit("prune_done", fractions=len(fractions))
    return payload


def _summarise(payload: dict[str, Any]) -> dict[str, Any]:
    kept_full = payload.get("fractions", {}).get("1.00", {})
    full_necessity = float((kept_full.get("kept_necessity") or {}).get("mean") or 0.0)
    summary: dict[str, Any] = {
        "full_necessity": full_necessity,
        "smallest_safe_fraction": None,
        "rows": [],
    }
    for key in sorted(payload.get("fractions", {}), reverse=True):
        row = payload["fractions"][key]
        kept_ci = row.get("kept_necessity") or {}
        retained = (
            float(kept_ci.get("mean") or 0.0) / full_necessity if full_necessity else 0.0
        )
        entry = {
            "fraction": row.get("fraction"),
            "n_kept": row.get("n_kept"),
            "retained_necessity": round(retained, 4),
            "removed_necessity": round(
                float((row.get("removed_necessity") or {}).get("mean") or 0.0), 4
            ),
            "ppl_delta_removed": row.get("ppl_delta_removed"),
            "removal_ppl_safe": row.get("removal_ppl_safe"),
        }
        summary["rows"].append(entry)
        smallest = summary["smallest_safe_fraction"]
        smaller = smallest is None or float(row["fraction"]) < float(smallest)
        if row.get("removal_ppl_safe") and retained >= 0.9 and smaller:
            summary["smallest_safe_fraction"] = float(row["fraction"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cluster-id", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="recompute every fraction, ignoring rows left by an older build",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    progress_path = args.out_dir / "progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **fields}
        print(json.dumps(row), flush=True)
        with progress_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    payload = run_prune(
        cfg,
        artifact_path=args.artifact,
        out_dir=args.out_dir,
        cluster_id=int(args.cluster_id),
        resume=False if args.fresh else bool(args.resume),
        progress=progress,
    )
    print(json.dumps({"status": payload.get("status"), "summary": payload.get("summary")}, indent=2))


if __name__ == "__main__":
    main()
