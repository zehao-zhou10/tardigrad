#!/usr/bin/env python3
"""Recheck frozen fine clusters on fresh held-out episodes.

The discovery run chooses clusters from a stochastic profile matrix.  This
driver takes a frozen ``probe.json``-style artifact (cluster members plus their
post-hoc labels) and re-runs the held-out proof on new data, with several
random-control seeds.  It mirrors the fine ``held_out_proof`` block produced by
:func:`tardigrad.circuits.label_free.discover_fine_and_cluster`:

* size/kind/layer matched random units,
* necessity and specificity bootstrap CIs,
* sufficiency against an all-corrupt component baseline,
* the same step-target and off-target bucket split.

Writes ``recheck.json`` after every seed/cluster so an interrupted run can be
continued with ``--resume``; ``progress.jsonl`` is the stall-watchdog log.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.label_free import (
    _example_bucket,
    align_example_batch_pairs,
)
from tardigrad.circuits.label_free_data import build_label_free_splits
from tardigrad.circuits.label_free_resume import ensure_out_dir_ready
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patch_cache import warm_item_patch_caches
from tardigrad.circuits.patching import baseline_units_for_model
from tardigrad.circuits.fine_units import (
    fine_set_ablation_drops,
    fine_structure_sufficiency,
    fine_unit_means,
    fine_units_for_granularity,
    fit_direction_bases,
    matched_fine_random_sets,
    site_key,
)
from tardigrad.circuits.fine_stage_b import load_direction_bases
from tardigrad.edit.accounting import PassLedger


def _load_model(name: str, device: torch.device, dtype: torch.dtype):
    if name in ("tiny", "tiny-llama", "random"):
        from experiments.distill.label_free_stage_b import _tiny_model_and_tokenizer

        return _tiny_model_and_tokenizer()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, trust_remote_code=True)
    model.to(device)
    model.eval()
    return model, tokenizer


def _data_counts(cfg: dict, section: str) -> dict[str, int]:
    values = dict(cfg.get(section) or {})
    defaults = dict(cfg.get("data") or {})
    merged = {**defaults, **values}
    return {
        "n_discovery_per_surface": int(merged.get("n_discovery_per_surface") or 8),
        "n_confirmation_per_surface": int(merged.get("n_confirmation_per_surface") or 4),
        "n_held_out_per_surface": int(merged.get("n_held_out_per_surface") or 10),
        "reasoning_n_train": int(merged.get("reasoning_n_train") or 12),
        "reasoning_n_val": int(merged.get("reasoning_n_val") or 8),
    }


def _build_split(
    tokenizer,
    *,
    seed: int,
    counts: dict[str, int],
    max_length: int,
    pools: tuple[str, ...],
):
    from experiments.distill.label_free_structure_search import _build_batches

    examples = build_label_free_splits(seed=seed, **counts)
    batches = _build_batches(tokenizer, examples, max_length, pools=pools)
    pairs = [
        (example, batch)
        for example, batch in align_example_batch_pairs(examples, batches)
        if str(batch.split) in pools
    ]
    return examples, pairs


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)


def _cluster_members(cluster: dict, unit_source: str, limit: int) -> list[str]:
    names = list(cluster.get(unit_source) or [])
    if not names:
        fallback = "members" if unit_source != "members" else "proved_units"
        names = list(cluster.get(fallback) or [])
    if not names:
        raise ValueError("frozen cluster has no members")
    if limit > 0:
        names = names[: int(limit)]
    return [str(name) for name in names]


def _proof_seed(seed: int, cluster_id: int) -> int:
    return int(seed) + int(cluster_id) * 10


def _recheck_cluster(
    model,
    tokenizer,
    *,
    cluster_id: int,
    cluster: dict,
    cfg: dict,
    bases,
    fine_pool,
    discovery_items,
    held_pairs,
    held_caches,
    held_cache_by_id,
    held_bucket_by_id,
    ledger: PassLedger,
    seed: int,
    progress,
) -> dict[str, Any]:
    started = time.perf_counter()
    unit_source = str(cfg.get("unit_source") or "members")
    proof_limit = int(
        cfg.get("cluster_proof_max_units") or cfg.get("proof_max_units") or 0
    )
    names = _cluster_members(cluster, unit_source, proof_limit)
    from tardigrad.circuits.fine_stage_b import units_from_names

    cluster_units = units_from_names(names)
    held_items = [batch for _, batch in held_pairs]
    if not held_items:
        return {"skipped": True, "reason": "no held-out items"}

    random_sets = matched_fine_random_sets(
        cluster_units,
        fine_pool,
        random.Random(_proof_seed(seed, cluster_id) + 50),
        int(cfg.get("sufficiency_random_sets") or 3),
    )
    random_units = random_sets[0] if random_sets else []
    if not random_units:
        random_units = list(cluster_units)
        random_sets = [random_units]

    union_units: list = list(cluster_units)
    seen = {unit.name for unit in union_units}
    for unit in (unit for unit_set in random_sets for unit in unit_set):
        if unit.name not in seen:
            union_units.append(unit)
            seen.add(unit.name)
    means = fine_unit_means(
        model,
        discovery_items,
        union_units,
        bases,
        progress=progress,
    )

    dominant = cluster.get("post_hoc_dominant_label")
    own_items = [
        batch
        for batch in held_items
        if held_bucket_by_id.get(id(batch), "").startswith("step:")
        and dominant is not None
        and held_bucket_by_id[id(batch)].split(":", 1)[-1] == dominant
    ]
    other_step_items = [
        batch
        for batch in held_items
        if held_bucket_by_id.get(id(batch), "").startswith("step:")
        and (dominant is None or held_bucket_by_id[id(batch)].split(":", 1)[-1] != dominant)
    ]
    all_step_items = own_items + other_step_items
    target_items = own_items or held_items
    off_items = other_step_items or held_items
    proof_seed = _proof_seed(seed, cluster_id)
    target_drops = (
        fine_set_ablation_drops(
            model,
            target_items,
            [cluster_units, random_units],
            means,
            bases,
            ledger,
            progress=progress,
        )
        if target_items
        else [[], []]
    )
    off_drops = (
        fine_set_ablation_drops(
            model,
            off_items,
            [cluster_units],
            means,
            bases,
            ledger,
            progress=progress,
        )
        if off_items
        else [[]]
    )
    held_drops = (
        fine_set_ablation_drops(
            model,
            held_items,
            [cluster_units, random_units],
            means,
            bases,
            ledger,
            progress=progress,
        )
        if held_items
        else [[], []]
    )
    necessity = {
        "target_circuit": bootstrap_ci(target_drops[0], seed=proof_seed),
        "target_random": bootstrap_ci(target_drops[1], seed=proof_seed + 1),
        "off_target_circuit": bootstrap_ci(off_drops[0], seed=proof_seed + 2),
        "necessity_gap": bootstrap_ci(
            [c - r for c, r in zip(target_drops[0], target_drops[1], strict=False)],
            seed=proof_seed + 4,
        ),
        "specificity_gap": bootstrap_ci(
            [c - o for c, o in zip(target_drops[0], off_drops[0], strict=False)],
            seed=proof_seed + 5,
        ),
    }
    necessity["necessity_beats_random"] = float(necessity["target_circuit"]["mean"]) > float(
        necessity["target_random"]["hi"]
    )
    held_cluster_ci = bootstrap_ci(held_drops[0], seed=0)
    held_random_ci = bootstrap_ci(held_drops[1], seed=1)
    held_out_vs_random = {
        "cluster_ablation": held_cluster_ci,
        "random_ablation": held_random_ci,
        "cluster_beats_random": float(held_cluster_ci["mean"]) > float(held_random_ci["hi"]),
    }

    min_gap = float(cfg.get("sufficiency_min_gap", 0.2))
    min_items = int(cfg.get("sufficiency_min_items") or 15)
    sufficiency = (
        fine_structure_sufficiency(
            model,
            target_items,
            baseline_units_for_model(model, ["head", "mlp"]),
            cluster_units,
            random_sets,
            bases,
            [held_cache_by_id[id(batch)] for batch in target_items],
            ledger,
            neuron_group_size=0,
            min_gap=min_gap,
            min_items=min_items,
            seed=proof_seed + 6,
            progress=progress,
        )
        if target_items and held_caches
        else {}
    )
    sufficiency["n_target_items"] = len(target_items)
    sufficiency_all_steps = (
        fine_structure_sufficiency(
            model,
            all_step_items,
            baseline_units_for_model(model, ["head", "mlp"]),
            cluster_units,
            random_sets,
            bases,
            [held_cache_by_id[id(batch)] for batch in all_step_items],
            ledger,
            neuron_group_size=0,
            min_gap=min_gap,
            min_items=min_items,
            seed=proof_seed + 16,
            progress=progress,
        )
        if all_step_items and held_caches
        else {}
    )
    sufficiency_all_steps["n_all_step_items"] = len(all_step_items)
    specificity: dict[str, Any] = {}
    if own_items and other_step_items:
        own_drops = fine_set_ablation_drops(
            model,
            own_items,
            [cluster_units],
            means,
            bases,
            ledger,
            progress=progress,
        )
        other_drops = fine_set_ablation_drops(
            model,
            other_step_items,
            [cluster_units],
            means,
            bases,
            ledger,
            progress=progress,
        )
        specificity = {
            "own_step_ablation": bootstrap_ci(own_drops[0], seed=proof_seed + 7),
            "other_step_ablation": bootstrap_ci(other_drops[0], seed=proof_seed + 8),
            "own_vs_other_gap": bootstrap_ci(
                [o - t for o, t in zip(own_drops[0], other_drops[0], strict=False)],
                seed=proof_seed + 9,
            ),
        }

    return {
        "skipped": False,
        "cluster_id": int(cluster_id),
        "source_cluster_id": int(cluster.get("cluster_id", cluster_id)),
        "post_hoc_dominant_label": dominant,
        "unit_source": unit_source,
        "members": names,
        "n_members": len(names),
        "full_size": int(cluster.get("full_size") or len(names)),
        "proved_size": int(cluster.get("proved_size") or len(names)),
        "truncated": bool(cluster.get("truncated", False)),
        "proof_max_units": proof_limit,
        "random_units": [unit.name for unit in random_units],
        "random_sets": [[unit.name for unit in unit_set] for unit_set in random_sets],
        "n_held_out_items": len(held_items),
        "n_own_step_items": len(own_items),
        "n_other_step_items": len(other_step_items),
        "n_all_step_items": len(all_step_items),
        "target_items": len(target_items),
        "off_target_items": len(off_items),
        "dominant_step_label": dominant,
        "necessity": necessity,
        "sufficiency": sufficiency,
        "sufficiency_all_steps": sufficiency_all_steps,
        "specificity": specificity,
        "held_out_vs_random": held_out_vs_random,
        "seed": int(seed),
        "proof_seed": proof_seed,
        "seconds": round(time.perf_counter() - started, 3),
    }


def _load_artifact(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("clusters"), dict):
        raise ValueError(f"artifact {path} does not contain a clusters object")
    return payload


def _load_recheck(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"recheck file {path} is not a JSON object")
    return payload


def _resume_compatible(payload: dict[str, Any] | None, *, artifact: str, unit_source: str) -> None:
    if not payload:
        return
    if payload.get("artifact") and str(payload["artifact"]) != artifact:
        raise ValueError(
            "recheck.json belongs to a different artifact; use a new out-dir or "
            "remove the old recheck.json"
        )
    if payload.get("unit_source") and str(payload["unit_source"]) != unit_source:
        raise ValueError(
            "recheck.json uses a different unit_source; use a new out-dir"
        )


def run_recheck(
    cfg: dict,
    out_dir: Path,
    *,
    resume: bool,
    progress,
) -> dict[str, Any]:
    run_cfg = dict(cfg.get("label_free") or cfg)
    artifact_value = str(
        run_cfg.get("frozen_clusters_path")
        or run_cfg.get("artifact")
        or "experiments/distill/artifacts/wide-20261105-0048-pass-clusters.json"
    )
    artifact_path = Path(artifact_value)
    if not artifact_path.is_absolute():
        artifact_path = Path(__file__).resolve().parents[2] / artifact_path
    artifact = _load_artifact(artifact_path)
    cluster_ids = [
        int(value)
        for value in (run_cfg.get("cluster_ids") or run_cfg.get("clusters") or [])
    ]
    if not cluster_ids:
        cluster_ids = sorted(int(key) for key in artifact["clusters"])
    unit_source = str(run_cfg.get("unit_source") or "members")
    seeds = [int(value) for value in (run_cfg.get("seeds") or [run_cfg.get("seed") or 0])]
    max_length = int(run_cfg.get("max_length") or 128)
    device = torch.device(str(run_cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(run_cfg.get("dtype") or "bfloat16"))
    model_name = str(run_cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    direction_rank = max(1, int(run_cfg.get("direction_rank") or 16))
    fine_unit_kinds = list(
        run_cfg.get("fine_unit_kinds") or ["mlp_neuron", "head_direction", "mlp_direction"]
    )

    recheck_path = out_dir / "recheck.json"
    existing = _load_recheck(recheck_path) if resume else None
    _resume_compatible(existing, artifact=str(artifact_path), unit_source=unit_source)
    payload: dict[str, Any] = existing or {}
    payload.update(
        {
            "ok": True,
            "partial": True,
            "status": "running",
            "started_at": payload.get("started_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "artifact": str(artifact_path),
            "artifact_source_probe": artifact.get("source_probe"),
            "unit_source": unit_source,
            "config": cfg,
            "model": model_name,
            "device": str(device),
            "dtype": str(dtype),
            "seeds": payload.get("seeds") or {},
        }
    )
    _write_json(recheck_path, payload)

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    emit("recheck_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("recheck_model_load_done")

    data_cfg = dict(run_cfg.get("data") or {})
    held_cfg = dict(run_cfg.get("held_out") or {})
    base_seed = int(run_cfg.get("seed") or 0)
    offset_value = run_cfg.get("held_out_seed_offset")
    default_offset = int(offset_value) if offset_value is not None else 0
    discovery_seed = int(data_cfg.get("seed_offset") or (base_seed + default_offset))
    held_seed = int(held_cfg.get("seed_offset") or discovery_seed)
    discovery_counts = _data_counts(run_cfg, "data")
    held_counts = _data_counts(run_cfg, "held_out")
    emit("recheck_data_build_start", discovery_seed=discovery_seed, held_seed=held_seed)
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
    if not discovery_items or not held_items:
        raise ValueError("recheck data build produced no discovery or held-out items")
    emit(
        "recheck_data_build_done",
        discovery_items=len(discovery_items),
        held_out_items=len(held_items),
    )

    bases_path_cfg = run_cfg.get("direction_bases")
    if bases_path_cfg:
        bases = load_direction_bases(Path(str(bases_path_cfg)))
        emit("recheck_bases_loaded", path=str(bases_path_cfg), sites=len(bases))
    else:
        direction_kinds = [kind for kind in fine_unit_kinds if kind.endswith("_direction")]
        bases = (
            fit_direction_bases(
                model,
                discovery_items,
                kinds=direction_kinds,
                direction_rank=direction_rank,
                progress=progress,
            )
            if direction_kinds
            else {}
        )
        emit("recheck_bases_fit_done", sites=len(bases))

    fine_pool = fine_units_for_granularity(
        model,
        "mixed",
        fine_unit_kinds=fine_unit_kinds,
        direction_rank=direction_rank,
    )
    fine_pool = [
        unit
        for unit in fine_pool
        if not unit.kind.endswith("_direction")
        or (
            bases.get(site_key(unit.kind, unit.layer, unit.head)) is not None
            and int(unit.index)
            < int(bases[site_key(unit.kind, unit.layer, unit.head)].directions.shape[0])
        )
    ]

    ledger = PassLedger()
    baseline_units = baseline_units_for_model(model, ["head", "mlp"])
    emit("recheck_held_cache_start", items=len(held_items), units=len(baseline_units))
    held_caches = warm_item_patch_caches(
        model,
        held_items,
        baseline_units,
        ledger,
        neuron_group_size=0,
        progress=progress,
    )
    held_cache_by_id = {
        id(batch): cache for (_, batch), cache in zip(held_pairs, held_caches)
    }
    held_bucket_by_id: dict[int, str] = {}
    for example, batch in held_pairs:
        held_bucket_by_id[id(batch)] = _example_bucket(
            example, batch, tokenizer=tokenizer, max_length=max_length
        )
    emit("recheck_held_cache_done", items=len(held_caches))

    for seed in seeds:
        seed_key = str(seed)
        seed_state = payload["seeds"].setdefault(seed_key, {"clusters": {}})
        clusters_state = seed_state.setdefault("clusters", {})
        for cluster_id in cluster_ids:
            cluster_key = str(cluster_id)
            existing = clusters_state.get(cluster_key)
            if existing and not existing.get("skipped"):
                emit("recheck_skip_completed", seed=seed, cluster=cluster_id)
                continue
            cluster = artifact["clusters"].get(cluster_key)
            if cluster is None:
                emit("recheck_missing_cluster", seed=seed, cluster=cluster_id)
                clusters_state[cluster_key] = {
                    "skipped": True,
                    "reason": "cluster missing from artifact",
                }
                _write_json(recheck_path, payload)
                continue
            emit("recheck_cluster_start", seed=seed, cluster=cluster_id)
            try:
                result = _recheck_cluster(
                    model,
                    tokenizer,
                    cluster_id=cluster_id,
                    cluster=cluster,
                    cfg=run_cfg,
                    bases=bases,
                    fine_pool=fine_pool,
                    discovery_items=discovery_items,
                    held_pairs=held_pairs,
                    held_caches=held_caches,
                    held_cache_by_id=held_cache_by_id,
                    held_bucket_by_id=held_bucket_by_id,
                    ledger=ledger,
                    seed=seed,
                    progress=progress,
                )
            except Exception as exc:  # one bad cluster must not lose the rest
                result = {
                    "skipped": True,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            clusters_state[cluster_key] = result
            payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            _write_json(recheck_path, payload)
            emit(
                "recheck_cluster_done",
                seed=seed,
                cluster=cluster_id,
                skipped=bool(result.get("skipped")),
                seconds=result.get("seconds"),
            )

    payload["partial"] = False
    payload["status"] = "complete"
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    payload["summary"] = _summarize(payload, cluster_ids, seeds)
    _write_json(recheck_path, payload)
    emit("recheck_done", seeds=len(seeds), clusters=len(cluster_ids))
    return payload


def _summarize(payload: dict[str, Any], cluster_ids: list[int], seeds: list[int]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for cluster_id in cluster_ids:
        rows = []
        for seed in seeds:
            row = (
                payload.get("seeds", {})
                .get(str(seed), {})
                .get("clusters", {})
                .get(str(cluster_id))
            )
            if row and not row.get("skipped"):
                rows.append(row)
        if not rows:
            continue
        summary[str(cluster_id)] = {
            "n_rechecks": len(rows),
            "necessity_gap_mean": _mean(
                [row["necessity"]["necessity_gap"]["mean"] for row in rows]
            ),
            "specificity_gap_mean": _mean(
                [row["necessity"]["specificity_gap"]["mean"] for row in rows]
            ),
            "sufficiency_gap_mean": _mean(
                [
                    row["sufficiency"]["paired_gap"]["mean"]
                    for row in rows
                    if row.get("sufficiency", {}).get("paired_gap")
                ]
            ),
            "necessity_beats_random": _all_true(
                [row["necessity"].get("necessity_beats_random") for row in rows]
            ),
            "cluster_beats_random": _all_true(
                [row.get("held_out_vs_random", {}).get("cluster_beats_random") for row in rows]
            ),
        }
    return summary


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(float(value) for value in values) / len(values))


def _all_true(values: list[Any]) -> bool | None:
    present = [bool(value) for value in values if value is not None]
    if not present:
        return None
    return all(present)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ["TARDIGRAD_FORCE_EDIT"] = "1"
    os.environ.setdefault("FORCE_RERUN", "1")
    cfg = yaml.safe_load(args.config.read_text()) or {}
    try:
        ensure_out_dir_ready(args.out_dir, resume=args.resume)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from tardigrad.run_progress import ProgressLog

    stall = float(os.environ.get("TARDIGRAD_STALL_SECONDS") or 900)
    progress = ProgressLog(args.out_dir / "progress.jsonl", stall_seconds=stall)
    try:
        out = run_recheck(cfg, args.out_dir, resume=args.resume, progress=progress.line)
        print(json.dumps(out, indent=2, default=str))
    except Exception as exc:
        failed = _load_recheck(args.out_dir / "recheck.json") or {}
        failed.update(
            {
                "ok": False,
                "partial": True,
                "status": "failed",
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "config": cfg,
            }
        )
        _write_json(args.out_dir / "recheck.json", failed)
        progress.line("recheck_failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        progress.close()


if __name__ == "__main__":
    main()
