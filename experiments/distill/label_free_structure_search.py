#!/usr/bin/env python3
"""Label-free structure search on SmolLM2-135M (discovery + cluster + confirm)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml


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


def _build_batches(tokenizer, examples, max_length: int, pools: tuple[str, ...]):
    from experiments.distill.edit_factor import tokenize_example
    from tardigrad.primitives.tokenize import expand_batches_all_step_targets

    raw: dict[str, list] = {}
    for skill, items in examples.items():
        raw[skill] = []
        for item in items:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool not in pools:
                continue
            batch = tokenize_example(tokenizer, item, max_length)
            if batch.metric == "ppl":
                continue
            raw[skill].append(batch)
    return expand_batches_all_step_targets(raw, examples, tokenizer, max_length=max_length)


def extrapolate_gpu_hours(
    probe_hours: float,
    *,
    probe_unit_sample: int,
    full_unit_sample: int,
    probe_mask_steps: int,
    full_mask_steps: int,
    parallel_share: float = 0.55,
    stage_seconds: dict | None = None,
    probe_profile_top_units: int = 0,
    full_profile_top_units: int = 0,
    probe_clusters: int = 0,
    full_clusters: int = 0,
    probe_screen_top_units: int = 0,
    full_screen_top_units: int = 0,
    item_ratio: float = 1.0,
) -> dict:
    """Scale the probe's measured per-stage wall time to the full config.

    ``stage_seconds`` comes from ``discover_and_cluster`` (discovery,
    profiling, clustering, cluster_proof). Profiling scales with the number of
    profiled units and the unit-sample ratio; clustering shells out over the
    same units, while cluster proof scales with the number of clusters.
    """
    unit_ratio = (full_unit_sample or 480) / max(1, probe_unit_sample)
    mask_ratio = full_mask_steps / max(1, probe_mask_steps)
    probe_top = max(1, int(probe_profile_top_units or 0))
    full_top = int(full_profile_top_units or 0) or probe_top
    top_ratio = full_top / probe_top
    probe_cluster_count = max(1, int(probe_clusters or 0))
    full_cluster_count = int(full_clusters or 0) or probe_cluster_count
    cluster_ratio = full_cluster_count / probe_cluster_count
    item_ratio = max(0.1, float(item_ratio))
    if stage_seconds:
        measured = {key: float(value) for key, value in stage_seconds.items()}
        discovery_s = measured.get("discovery", 0.0) * unit_ratio * (0.7 + 0.3 * mask_ratio)
        fine_mode = "attribution_screen" in measured
        exact_ratio = (
            (full_screen_top_units or probe_screen_top_units) / max(1, probe_screen_top_units)
            if fine_mode
            else 1.0
        )
        direction_s = measured.get("direction_fit", 0.0) * item_ratio
        screening_s = measured.get("attribution_screen", 0.0) * item_ratio
        if fine_mode:
            profiling_s = measured.get("profiling", 0.0) * exact_ratio * item_ratio
            clustering_s = measured.get("clustering", 0.0) * exact_ratio
        else:
            profiling_s = (
                measured.get("profiling", 0.0) * top_ratio * (0.5 + 0.5 * unit_ratio) * item_ratio
            )
            clustering_s = measured.get("clustering", 0.0) * top_ratio
        cluster_proof_s = measured.get("cluster_proof", 0.0) * cluster_ratio * item_ratio
        total_s = discovery_s + direction_s + screening_s + profiling_s + clustering_s + cluster_proof_s
        total_h = total_s / 3600.0 / max(parallel_share, 0.1)
        return {
            "method": "measured_stage_scaling",
            "probe_gpu_h": probe_hours,
            "probe_stage_seconds": stage_seconds,
            "stage_scaling": {
                "unit_ratio": unit_ratio,
                "mask_ratio": mask_ratio,
                "profile_top_ratio": top_ratio,
                "cluster_ratio": cluster_ratio,
                "exact_profile_ratio": exact_ratio,
                "item_ratio": item_ratio,
            },
            "discovery_gpu_h": discovery_s / 3600.0,
            "direction_fit_gpu_h": direction_s / 3600.0,
            "attribution_screen_gpu_h": screening_s / 3600.0,
            "profiling_gpu_h": profiling_s / 3600.0,
            "clustering_gpu_h": clustering_s / 3600.0,
            "cluster_proof_gpu_h": cluster_proof_s / 3600.0,
            "total_gpu_h": total_h,
            "within_4_gpu_h": total_h <= 4.0,
        }
    discovery = probe_hours * unit_ratio * (0.7 + 0.3 * mask_ratio)
    clustering = discovery * 0.25
    total = (discovery + clustering) / max(parallel_share, 0.1)
    return {
        "method": "heuristic",
        "probe_gpu_h": probe_hours,
        "discovery_gpu_h": discovery,
        "clustering_gpu_h": clustering,
        "total_gpu_h": total,
        "within_4_gpu_h": total <= 4.0,
    }


def _structure_summary(structure: dict) -> dict:
    kind = structure.get("kind")
    if kind == "component_set":
        comps = structure.get("components") or []
        layers = []
        for name in comps:
            if str(name).startswith("L"):
                layers.append(int(str(name)[1:].split(".")[0]))
        return {
            "kind": kind,
            "size": len(comps),
            "layer_span": [min(layers), max(layers)] if layers else None,
            "components": comps[:20],
        }
    if kind == "neuron_mask":
        mask = structure.get("mask") or {}
        return {"kind": kind, "size": len(mask)}
    if kind == "low_rank_subspace":
        sub = structure.get("subspace") or {}
        layers = sub.get("layers") or []
        return {
            "kind": kind,
            "rank": sub.get("rank"),
            "n_layers": len(layers),
            "layer_span": [min(layers), max(layers)] if layers else None,
        }
    return {"kind": kind}


def _cap_probe_batches(batches: dict, cap: int) -> dict:
    trimmed: dict = {}
    for skill, rows in batches.items():
        if not rows:
            continue
        discovery = [row for row in rows if str(row.split) == "discovery"]
        other = [row for row in rows if str(row.split) != "discovery"]
        trimmed[skill] = discovery[:cap] + other
    return trimmed


def _write_probe_json(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _run(cfg: dict, out_dir: Path, *, probe: bool, progress, resume: bool = False) -> dict:
    from tardigrad.circuits.label_free import discover_and_cluster
    from tardigrad.circuits.label_free_data import build_label_free_splits, split_counts
    from tardigrad.edit.accounting import PassLedger

    run_cfg = dict(cfg.get("label_free") or {})
    device = torch.device(str(run_cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(run_cfg.get("dtype") or "bfloat16"))
    model_name = str(run_cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    max_length = int(run_cfg.get("max_length") or 128)
    seed = int(run_cfg.get("seed") or 0)
    data_cfg = dict(run_cfg.get("data") or {})

    progress.line("data_build_start")
    t_data = time.perf_counter()
    examples = build_label_free_splits(
        seed=seed,
        n_discovery_per_surface=int(data_cfg.get("n_discovery_per_surface") or 6),
        n_confirmation_per_surface=int(data_cfg.get("n_confirmation_per_surface") or 3),
        n_held_out_per_surface=int(data_cfg.get("n_held_out_per_surface") or 3),
        reasoning_n_train=int(data_cfg.get("reasoning_n_train") or 8),
        reasoning_n_val=int(data_cfg.get("reasoning_n_val") or 6),
    )
    counts = split_counts(examples)
    data_seconds = time.perf_counter() - t_data
    progress.line("data_build_done", seconds=round(data_seconds, 3), **counts)
    (out_dir / "split_counts.json").write_text(json.dumps(counts, indent=2) + "\n")

    progress.line("model_load_start", model=model_name)
    t_model = time.perf_counter()
    model, tokenizer = _load_model(model_name, device, dtype)
    model_load_seconds = time.perf_counter() - t_model
    progress.line("model_load_done", seconds=round(model_load_seconds, 3))
    ledger = PassLedger()
    t0 = time.perf_counter()

    def _partial_probe(payload: dict, stage: str) -> None:
        """Write a resumable probe.json while discovery/proof is still running."""
        if not probe:
            return
        now = time.perf_counter() - t0
        stage_seconds = dict(payload.get("stage_seconds") or {})
        stage_seconds["data_build"] = round(data_seconds, 3)
        stage_seconds["model_load"] = round(model_load_seconds, 3)
        stage_seconds["partial_total"] = round(now, 3)
        _write_probe_json(
            out_dir,
            {
                "split_counts": counts,
                "gpu_hours": now / 3600.0,
                "probe_gpu_hours": now / 3600.0,
                "partial": True,
                "partial_stage": stage,
                "ok": True,
                **payload,
                "stage_seconds": stage_seconds,
            },
        )

    pools = ("discovery",) if probe else ("discovery", "confirmation", "held_out_eval")
    batches = _build_batches(tokenizer, examples, max_length, pools=("discovery", "confirmation", "held_out_eval"))
    if probe:
        cap = int(run_cfg.get("probe_max_batches_per_skill") or 6)
        batches = _cap_probe_batches({k: v for k, v in batches.items() if v}, cap)

    k_range_cfg = run_cfg.get("k_range", [3, 12])
    k_range = list(k_range_cfg) if k_range_cfg else None
    discover_cfg = {
        "circuit_size": int(run_cfg.get("circuit_size") or 8),
        "structure_modes": (
            list(run_cfg.get("structure_modes"))
            if run_cfg.get("structure_modes") is not None
            else ["components", "mask", "subspace"]
        ),
        "mask_steps": int(run_cfg.get("mask_steps") or 16),
        "subspace_rank": int(run_cfg.get("subspace_rank") or 3),
        "unit_kinds": ["head", "mlp"],
        "unit_sample": int(run_cfg.get("unit_sample") or 0),
        "profile_top_units": int(run_cfg.get("profile_top_units") or 30),
        "n_clusters": int(run_cfg.get("n_clusters") or 5),
        "k_range": k_range,
        "unit_granularity": str(run_cfg.get("unit_granularity") or "component"),
        "fine_unit_kinds": list(run_cfg.get("fine_unit_kinds") or []),
        "direction_rank": int(run_cfg.get("direction_rank") or 16),
        "screen_top_units": int(run_cfg.get("screen_top_units") or 400),
        "screen_min_per_kind": int(run_cfg.get("screen_min_per_kind") or 32),
        "sufficiency_min_items": int(run_cfg.get("sufficiency_min_items") or 15),
        "cluster_n_init": int(run_cfg.get("cluster_n_init") or 8),
        "profile_normalization": str(run_cfg.get("profile_normalization") or "l2"),
        "cluster_distance": str(run_cfg.get("cluster_distance") or "cosine"),
        "cluster_proof_max_units": int(run_cfg.get("cluster_proof_max_units") or 16),
        "generic_entropy_threshold": float(run_cfg.get("generic_entropy_threshold", 0.95)),
        "generic_magnitude_quantile": float(run_cfg.get("generic_magnitude_quantile", 0.90)),
        "generic_broadness_threshold": float(run_cfg.get("generic_broadness_threshold", 0.6)),
        "generic_broadness_magnitude_quantile": float(
            run_cfg.get("generic_broadness_magnitude_quantile", 0.75)
        ),
        "stability_resamples": int(run_cfg.get("stability_resamples") or 5),
        "sufficiency_min_gap": float(run_cfg.get("sufficiency_min_gap", 0.5)),
        "sufficiency_random_sets": int(run_cfg.get("sufficiency_random_sets") or 3),
        "cluster_stability_seeds": list(run_cfg.get("cluster_stability_seeds") or []),
        "profile_target_units": int(run_cfg.get("profile_target_units") or 0),
        "profile_top_fraction": float(run_cfg.get("profile_top_fraction", 0.5)),
        "profile_bottom_seed": int(run_cfg.get("profile_bottom_seed") or seed),
        "profile_chunk_size": int(run_cfg.get("profile_chunk_size") or 0),
        "consensus_min_jaccard": float(run_cfg.get("consensus_min_jaccard") or 0.0),
        "resume": bool(resume),
        "seed": seed,
        "max_length": max_length,
        "_tokenizer": tokenizer,
    }
    if probe:
        discover_cfg["unit_sample"] = int(run_cfg.get("probe_unit_sample") or 80)
        discover_cfg["mask_steps"] = int(run_cfg.get("probe_mask_steps") or 8)
        discover_cfg["profile_top_units"] = int(run_cfg.get("probe_profile_top_units") or 12)
        discover_cfg["max_train_items"] = int(run_cfg.get("probe_max_train_items") or 48)
        probe_modes = run_cfg.get("probe_discovery_modes")
        if probe_modes is not None:
            # An explicit empty list disables the component-level stage.
            discover_cfg["structure_modes"] = list(probe_modes)
        if bool(run_cfg.get("skip_component_discovery", False)):
            discover_cfg["skip_component_discovery"] = True

    discover_cfg["_out_dir"] = str(out_dir)
    discover_cfg["progress"] = progress.line
    discover_cfg["progress_every"] = int(run_cfg.get("progress_every") or 5)
    if probe:
        discover_cfg["_partial_writer"] = _partial_probe
    progress.line("discovery_start", probe=probe)
    result = discover_and_cluster(model, batches, examples, examples, ledger, discover_cfg)
    progress.line("discovery_done", n_clusters=len(result.get("clusters") or []))
    run_seconds = time.perf_counter() - t0
    gpu_h = run_seconds / 3600.0
    discovery = result.get("discovery") or {}
    structure = discovery.get("structure") or {}
    stage_seconds = dict(result.get("stage_seconds") or {})
    stage_seconds["data_build"] = round(data_seconds, 3)
    stage_seconds["model_load"] = round(model_load_seconds, 3)
    stage_seconds["run_total"] = round(run_seconds, 3)
    payload = {
        "split_counts": counts,
        "gpu_hours": gpu_h,
        "probe_gpu_hours": gpu_h,
        "held_out_eval_items": int(result.get("held_out_eval_items") or 0),
        "n_held_out_batches": int(result.get("n_held_out_batches") or 0),
        "cluster_quality": result.get("cluster_quality"),
        "k_selection": result.get("k_selection"),
        "stability": result.get("stability"),
        "unit_magnitudes": result.get("unit_magnitudes"),
        "generic_units": result.get("generic_units"),
        "generic_summary": result.get("generic_summary"),
        "unit_granularity": result.get("unit_granularity") or "component",
        "discovery_skipped": bool(result.get("discovery_skipped", False)),
        "attribution_screen": result.get("attribution_screen"),
        "direction_bases": result.get("direction_bases"),
        "label_map": result.get("label_map"),
        "profile_normalization": result.get("profile_normalization"),
        "cluster_distance": result.get("cluster_distance"),
        "stage_seconds": stage_seconds,
        "structure_summary": result.get("structure_summary") or _structure_summary(structure),
        "discovery_structure": structure,
        "n_clusters": len(result.get("clusters") or []),
        "clusters": result.get("clusters"),
        "estimated_gpu_h": run_cfg.get("estimated_gpu_h"),
        "projected_total_gpu_h": run_cfg.get("estimated_gpu_h"),
        "budget_gpu_h": run_cfg.get("budget_gpu_h"),
        "profile_target_units": int(run_cfg.get("profile_target_units") or 0),
        "profile_chunk_size": int(run_cfg.get("profile_chunk_size") or 0),
        "consensus_min_jaccard": float(run_cfg.get("consensus_min_jaccard") or 0.0),
    }
    if probe:
        extrap = extrapolate_gpu_hours(
            gpu_h,
            probe_unit_sample=int(run_cfg.get("probe_unit_sample") or 80),
            full_unit_sample=int(run_cfg.get("unit_sample") or 0) or 480,
            probe_mask_steps=int(run_cfg.get("probe_mask_steps") or 8),
            full_mask_steps=int(run_cfg.get("mask_steps") or 16),
            stage_seconds=stage_seconds,
            probe_profile_top_units=int(run_cfg.get("probe_profile_top_units") or 12),
            full_profile_top_units=int(run_cfg.get("profile_top_units") or 32),
            probe_clusters=len(result.get("clusters") or []),
            full_clusters=len(result.get("clusters") or []),
            probe_screen_top_units=int(
                run_cfg.get("probe_profile_target_units")
                or run_cfg.get("probe_screen_top_units")
                or run_cfg.get("screen_top_units")
                or 400
            ),
            full_screen_top_units=int(
                run_cfg.get("profile_target_units")
                or run_cfg.get("screen_top_units")
                or 400
            ),
            item_ratio=float(run_cfg.get("probe_full_item_ratio") or 1.0),
        )
        payload["ok"] = True
        payload["partial"] = False
        payload["partial_stage"] = "done"
        payload["extrapolation"] = extrap
        payload["total_gpu_h"] = extrap["total_gpu_h"]
        payload["within_4_gpu_h"] = extrap["within_4_gpu_h"]
        _write_probe_json(out_dir, payload)
        return payload
    (out_dir / "label_free_report.json").write_text(json.dumps({**payload, **result}, indent=2, default=str) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ["TARDIGRAD_FORCE_EDIT"] = "1"
    os.environ.setdefault("FORCE_RERUN", "1")
    cfg = yaml.safe_load(args.config.read_text())
    from tardigrad.circuits.label_free_resume import ensure_out_dir_ready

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
        out = _run(
            cfg,
            args.out_dir,
            probe=args.probe_only,
            progress=progress,
            resume=args.resume,
        )
        print(json.dumps(out, indent=2, default=str))
    except Exception as exc:
        if args.probe_only:
            _write_probe_json(
                args.out_dir,
                {
                    "ok": False,
                    "partial": True,
                    "status": "failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        print(traceback.format_exc(), file=sys.stderr)
        sys.exit(1)
    finally:
        progress.close()


if __name__ == "__main__":
    main()
