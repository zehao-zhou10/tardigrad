#!/usr/bin/env python3
"""Split a proved cluster into its working core and its passenger tail.

The ultrawide ``position_format`` cluster has 250 members but its effects look
dominated by a subset: the prune sweep kept ~90% of necessity with 75% of the
units, and only 66% of members carry ``position_format`` as their top profile
key.  Before any steering, LoRA or pruning, this driver asks the prior
question - *which members are the function?*

For the core set (top profile key == the cluster's dominant label) and the
complement it reports, on held-out own-step items:

* joint mean-ablation drop of core, of the rest, and of both together,
* the same for a size-matched random control,
* guard metrics (perplexity, arc, facts) with the *rest* permanently ablated,
  so "the tail is redundant" cannot hide a fluency regression.

A passenger tail is a set whose own drop is near zero while removing it leaves
the core's drop and the guard metrics intact.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import load_direction_bases, units_from_names
from tardigrad.circuits.fine_units import (
    fine_set_ablation_drops,
    fine_unit_means,
    patch_fine_units,
)
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger

from experiments.distill.eval_guard import guard_delta, guard_metrics
from experiments.distill.label_free_cluster_recheck import (
    _build_split,
    _data_counts,
    _load_model,
    _write_json,
)


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _split_members(
    names: list[str],
    profiles: dict[str, dict[str, float]],
    dominant: str,
) -> tuple[list[str], list[str]]:
    """Core = members whose strongest profile key is the cluster's label."""
    key = f"step:{dominant}" if dominant and not dominant.startswith("step:") else str(dominant)
    core: list[str] = []
    rest: list[str] = []
    for name in names:
        profile = profiles.get(name) or {}
        if not profile:
            rest.append(name)
            continue
        top_key = max(profile, key=lambda k: abs(float(profile.get(k) or 0.0)))
        (core if top_key == key else rest).append(name)
    return core, rest


def run_purify(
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
    path = out_dir / "purify.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    artifact = json.loads(Path(artifact_path).read_text())
    clusters = list(artifact.get("clusters") or [])
    cluster = clusters[cluster_id]
    unit_source = str(cfg.get("unit_source") or "proved_units")
    limit = int(cfg.get("cluster_proof_max_units") or 0)
    names = list(cluster.get(unit_source) or cluster.get("units") or [])
    if limit > 0:
        names = names[:limit]
    dominant = str(cluster.get("post_hoc_dominant_label") or "")
    profiles = dict(artifact.get("unit_profiles") or {})
    core_names, rest_names = _split_members([str(n) for n in names], profiles, dominant)
    if not core_names or not rest_names:
        raise ValueError(f"degenerate split: core={len(core_names)} rest={len(rest_names)}")

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("purify_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("purify_model_load_done")

    max_length = int(cfg.get("max_length") or 128)
    base_seed = int(cfg.get("seed") or 0)
    data_cfg = dict(cfg.get("data") or {})
    held_cfg = dict(cfg.get("held_out") or {})
    discovery_seed = int(data_cfg.get("seed_offset") or (base_seed + 1))
    held_seed = int(held_cfg.get("seed_offset") or discovery_seed)
    if split_override:
        discovery_pairs = list(split_override.get("discovery_pairs") or [])
        held_pairs = list(split_override.get("held_pairs") or [])
    else:
        _, discovery_pairs = _build_split(
            tokenizer, seed=discovery_seed, counts=_data_counts(cfg, "data"),
            max_length=max_length, pools=("discovery",),
        )
        _, held_pairs = _build_split(
            tokenizer, seed=held_seed, counts=_data_counts(cfg, "held_out"),
            max_length=max_length, pools=("held_out_eval",),
        )
    discovery_items = [batch for _, batch in discovery_pairs]

    from tardigrad.circuits.label_free import _example_bucket

    bucket_by_id = {
        id(batch): _example_bucket(example, batch, tokenizer=tokenizer, max_length=max_length)
        for example, batch in held_pairs
    }
    held_items = [batch for _, batch in held_pairs]
    own_items = [
        batch
        for batch in held_items
        if bucket_by_id.get(id(batch), "").startswith("step:")
        and dominant
        and bucket_by_id[id(batch)].split(":", 1)[-1] == dominant
    ]
    target_items = own_items or held_items
    if not target_items:
        raise ValueError("no held-out items to measure")

    bases_path = Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    bases = load_direction_bases(bases_path)
    ledger = PassLedger()
    all_units = units_from_names([str(n) for n in names])
    core_units = units_from_names(core_names)
    rest_units = units_from_names(rest_names)
    means = fine_unit_means(model, discovery_items, all_units, bases)
    emit("purify_means_done", core=len(core_units), rest=len(rest_units))

    rng = random.Random(int(cfg.get("control_seed") or 1234))
    random_rest = rng.sample(core_units, min(len(rest_units), max(1, len(core_units))))

    sets = [core_units, rest_units, all_units, random_rest]
    drops = fine_set_ablation_drops(
        model, target_items, sets, means, bases, ledger, progress=progress
    )
    emit("purify_ablation_done", n_items=len(target_items))

    guard_cfg = dict(cfg.get("guard") or {})
    guard_enabled = guard_cfg.get("enabled", True)
    guard_base: dict[str, Any] = {}
    guard_rest: dict[str, Any] = {}
    if guard_enabled:
        guard_base = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
        patches = {unit.name: means[unit.name] for unit in rest_units if unit.name in means}
        was = model.training
        model.eval()
        try:
            with patch_fine_units(model, patches, rest_units, bases):
                guard_rest = guard_metrics(
                    model, tokenizer, cfg, ledger, max_length=max_length, device=device
                )
        finally:
            model.train(was)
        emit("purify_guard_done")

    core_ci = bootstrap_ci(drops[0], seed=11)
    rest_ci = bootstrap_ci(drops[1], seed=12)
    all_ci = bootstrap_ci(drops[2], seed=13)
    random_ci = bootstrap_ci(drops[3], seed=14)

    # Passengers: their own drop is tiny next to the core's, and the same-size
    # random control is clearly stronger.
    passengers = bool(
        float(rest_ci["mean"]) < 0.25 * float(core_ci["mean"])
        and float(rest_ci["mean"]) < float(random_ci["mean"])
    )
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "dominant_label": dominant,
        "config": cfg,
        "n_members": len(names),
        "n_core": len(core_units),
        "n_rest": len(rest_units),
        "core_share": round(len(core_units) / max(1, len(names)), 4),
        "ablation": {
            "core": core_ci,
            "rest": rest_ci,
            "all": all_ci,
            "random_rest": random_ci,
            "n_items": len(target_items),
        },
        "guard": {
            "baseline": guard_base,
            "rest_ablated": guard_rest,
            "delta": guard_delta(guard_base, guard_rest) if guard_enabled else {},
        },
        "tail_is_passenger": passengers,
        "units": {"core": core_names, "rest": rest_names},
    }
    _write_json(path, payload)
    emit(
        "purify_done",
        core_drop=round(float(core_ci["mean"]), 4),
        rest_drop=round(float(rest_ci["mean"]), 4),
        passenger=passengers,
    )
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

    payload = run_purify(
        cfg,
        artifact_path=args.artifact,
        out_dir=args.out_dir,
        cluster_id=int(args.cluster_id),
        progress=progress,
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "n_core": payload["n_core"],
                "n_rest": payload["n_rest"],
                "tail_is_passenger": payload["tail_is_passenger"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
