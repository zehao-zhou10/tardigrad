#!/usr/bin/env python3
"""Label-free structure search on SmolLM2-135M (discovery + cluster + confirm)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml


def _load_model(name: str, device: torch.device, dtype: torch.dtype):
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
) -> float:
    unit_ratio = (full_unit_sample or 480) / max(1, probe_unit_sample)
    mask_ratio = full_mask_steps / max(1, probe_mask_steps)
    # Clustering adds ~25% on top of discovery wall.
    total = probe_hours * unit_ratio * (0.7 + 0.3 * mask_ratio) * 1.25
    return total / max(parallel_share, 0.1)


def _run(cfg: dict, out_dir: Path, *, probe: bool) -> dict:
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

    examples = build_label_free_splits(
        seed=seed,
        n_discovery_per_surface=int(data_cfg.get("n_discovery_per_surface") or 6),
        n_confirmation_per_surface=int(data_cfg.get("n_confirmation_per_surface") or 3),
        n_held_out_per_surface=int(data_cfg.get("n_held_out_per_surface") or 3),
        reasoning_n_train=int(data_cfg.get("reasoning_n_train") or 8),
        reasoning_n_val=int(data_cfg.get("reasoning_n_val") or 6),
    )
    counts = split_counts(examples)
    (out_dir / "split_counts.json").write_text(json.dumps(counts, indent=2) + "\n")

    model, tokenizer = _load_model(model_name, device, dtype)
    ledger = PassLedger()
    t0 = time.perf_counter()

    pools = ("discovery",) if probe else ("discovery", "confirmation", "held_out_eval")
    batches = _build_batches(tokenizer, examples, max_length, pools=("discovery", "confirmation", "held_out_eval"))
    if probe:
        batches = {k: v for k, v in batches.items() if v}
        for skill in list(batches.keys()):
            batches[skill] = batches[skill][: int(run_cfg.get("probe_max_batches_per_skill") or 6)]

    discover_cfg = {
        "circuit_size": int(run_cfg.get("circuit_size") or 8),
        "structure_modes": list(run_cfg.get("structure_modes") or ["components", "mask", "subspace"]),
        "mask_steps": int(run_cfg.get("mask_steps") or 16),
        "subspace_rank": int(run_cfg.get("subspace_rank") or 3),
        "unit_kinds": ["head", "mlp"],
        "unit_sample": int(run_cfg.get("unit_sample") or 0),
        "profile_top_units": int(run_cfg.get("profile_top_units") or 30),
        "n_clusters": int(run_cfg.get("n_clusters") or 5),
        "seed": seed,
        "max_length": max_length,
        "_tokenizer": tokenizer,
    }
    if probe:
        discover_cfg["unit_sample"] = int(run_cfg.get("probe_unit_sample") or 80)
        discover_cfg["mask_steps"] = int(run_cfg.get("probe_mask_steps") or 8)
        discover_cfg["profile_top_units"] = int(run_cfg.get("probe_profile_top_units") or 12)

    result = discover_and_cluster(model, batches, examples, examples, ledger, discover_cfg)
    gpu_h = (time.perf_counter() - t0) / 3600.0
    payload = {
        "split_counts": counts,
        "gpu_hours": gpu_h,
        "n_clusters": len(result.get("clusters") or []),
        "clusters": result.get("clusters"),
        "discovery_structure": (result.get("discovery") or {}).get("structure"),
    }
    if probe:
        extrap = extrapolate_gpu_hours(
            gpu_h,
            probe_unit_sample=int(run_cfg.get("probe_unit_sample") or 80),
            full_unit_sample=int(run_cfg.get("unit_sample") or 0) or 480,
            probe_mask_steps=int(run_cfg.get("probe_mask_steps") or 8),
            full_mask_steps=int(run_cfg.get("mask_steps") or 16),
        )
        payload["extrapolated_gpu_hours_parallel"] = extrap
        payload["within_5_5h_wall"] = extrap <= 5.5
        (out_dir / "probe.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
        return payload
    (out_dir / "label_free_report.json").write_text(json.dumps({**payload, **result}, indent=2, default=str) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    os.environ["TARDIGRAD_FORCE_EDIT"] = "1"
    os.environ.setdefault("FORCE_RERUN", "1")
    cfg = yaml.safe_load(args.config.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = _run(cfg, args.out_dir, probe=args.probe_only)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
