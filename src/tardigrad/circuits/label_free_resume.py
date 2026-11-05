"""Resume, mixed-rank selection, and consensus helpers for long fine runs.

This module deliberately avoids importing torch so the pure selection /
checkpoint / consensus logic can be unit-tested on machines without a deep
learning stack.  The GPU drivers in :mod:`tardigrad.circuits.label_free` own
the tensor work; here we only deal with names, JSON-serialisable effect rows,
and bookkeeping.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable

OUT_DIR_SENTINELS: tuple[str, ...] = ("progress.jsonl", "probe.json", "recheck.json")
PROFILE_CHECKPOINT_VERSION = 1


def previous_run_files(out_dir: str | Path) -> list[str]:
    """Return sentinel files already present in ``out_dir``."""
    path = Path(out_dir)
    return [name for name in OUT_DIR_SENTINELS if (path / name).exists()]


def ensure_out_dir_ready(out_dir: str | Path, *, resume: bool) -> None:
    """Refuse to clobber a previous run unless ``resume`` is explicitly set."""
    found = previous_run_files(out_dir)
    if found and not resume:
        joined = ", ".join(found)
        raise FileExistsError(
            f"out-dir {Path(out_dir)} already contains {joined}; "
            "pass --resume to continue or choose a new --out-dir"
        )


def profile_checkpoint_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / "profile_checkpoint.json"


def profile_signature(
    candidate_names: Iterable[str],
    *,
    n_items: int,
    max_length: int,
    direction_rank: int,
    seed: int,
    granularity: str = "mixed",
    extra: dict[str, Any] | None = None,
) -> str:
    """Stable digest binding a checkpoint to the exact profiling inputs."""
    payload = {
        "version": PROFILE_CHECKPOINT_VERSION,
        "candidates": list(candidate_names),
        "n_items": int(n_items),
        "max_length": int(max_length),
        "direction_rank": int(direction_rank),
        "seed": int(seed),
        "granularity": str(granularity),
        "extra": extra or {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_mixed_rank_candidates(
    ranked: Iterable[str],
    target_units: int,
    *,
    top_fraction: float = 0.5,
    seed: int = 0,
    exclude: Iterable[str] = (),
) -> dict[str, Any]:
    """Pick profiling candidates from both ends of an attribution ranking.

    ``ranked`` must be ordered best-first.  Roughly ``top_fraction`` of the
    target comes from the top of the ranking; the remainder is sampled
    uniformly from the rest of the pool.  This keeps high-attribution units
    while giving low-ranked units a fair chance to join a cluster.
    """
    excluded = set(str(name) for name in exclude)
    pool: list[str] = []
    seen: set[str] = set()
    for name in ranked:
        text = str(name)
        if text in seen or text in excluded:
            continue
        seen.add(text)
        pool.append(text)

    target = max(0, int(target_units))
    fraction = max(0.0, min(1.0, float(top_fraction)))
    if target <= 0:
        return {
            "selected": [],
            "top": [],
            "bottom": [],
            "metadata": {
                "method": "mixed_attribution_rank",
                "target_units": 0,
                "top_fraction": fraction,
                "top_units": 0,
                "bottom_units": 0,
                "pool_units": len(pool),
                "seed": int(seed),
                "top_rank_cutoff": 0,
                "bottom_pool_size": 0,
            },
        }
    if target >= len(pool):
        return {
            "selected": list(pool),
            "top": list(pool),
            "bottom": [],
            "metadata": {
                "method": "mixed_attribution_rank",
                "target_units": target,
                "top_fraction": fraction,
                "top_units": len(pool),
                "bottom_units": 0,
                "pool_units": len(pool),
                "seed": int(seed),
                "top_rank_cutoff": len(pool),
                "bottom_pool_size": 0,
                "note": "target covered the whole pool",
            },
        }

    top_n = min(len(pool), max(0, int(math.ceil(target * fraction))))
    bottom_n = max(0, target - top_n)
    top = list(pool[:top_n])
    rest = list(pool[top_n:])
    rng = random.Random(int(seed))
    bottom = rng.sample(rest, bottom_n) if bottom_n and rest else []
    chosen = set(top) | set(bottom)
    # Keep rank order so a resumed run produces the same chunk boundaries.
    selected = [name for name in pool if name in chosen]
    return {
        "selected": selected,
        "top": top,
        "bottom": bottom,
        "metadata": {
            "method": "mixed_attribution_rank",
            "target_units": target,
            "top_fraction": fraction,
            "top_units": len(top),
            "bottom_units": len(bottom),
            "pool_units": len(pool),
            "seed": int(seed),
            "top_rank_cutoff": top_n,
            "bottom_pool_size": len(rest),
        },
    }


def build_profile_checkpoint(
    *,
    signature: str,
    candidates: Iterable[str],
    effects_by_unit: dict[str, list[dict[str, Any]]],
    chunk_size: int,
    completed_chunks: int,
    stage: str = "profiling",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "version": PROFILE_CHECKPOINT_VERSION,
        "signature": str(signature),
        "stage": str(stage),
        "candidates": list(candidates),
        "chunk_size": int(chunk_size),
        "completed_chunks": int(completed_chunks),
        "completed_units": int(len(effects_by_unit)),
        "effects_by_unit": {
            str(name): [dict(row) for row in rows] for name, rows in effects_by_unit.items()
        },
        "extra": extra or {},
    }


def load_profile_checkpoint(path: str | Path) -> dict[str, Any] | None:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return None
    payload = json.loads(checkpoint.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"profile checkpoint {checkpoint} is not a JSON object")
    return payload


def save_profile_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    checkpoint = Path(path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, checkpoint)


def checkpoint_effects(
    payload: dict[str, Any] | None,
    *,
    signature: str,
    candidates: Iterable[str],
) -> dict[str, list[dict[str, Any]]]:
    """Validate a loaded checkpoint and return its completed unit effects."""
    if payload is None:
        return {}
    if str(payload.get("signature")) != str(signature):
        raise ValueError(
            "profile checkpoint signature mismatch; the candidate set or profiling "
            "inputs changed.  Use a new out-dir instead of --resume."
        )
    saved_candidates = payload.get("candidates")
    if saved_candidates is not None and list(saved_candidates) != list(candidates):
        raise ValueError(
            "profile checkpoint candidate order does not match this run; use a new out-dir"
        )
    effects = payload.get("effects_by_unit") or {}
    if not isinstance(effects, dict):
        raise ValueError("profile checkpoint effects_by_unit is not an object")
    ordered: dict[str, list[dict[str, Any]]] = {}
    for name in candidates:
        rows = effects.get(str(name))
        if isinstance(rows, list):
            ordered[str(name)] = [dict(row) for row in rows]
    return ordered


def consensus_filter(
    clusters: list[list[str]],
    per_cluster_best_jaccard: dict[str, float] | None,
    min_jaccard: float,
    *,
    min_keep: int = 0,
) -> dict[str, Any]:
    """Keep clusters whose bootstrap best-match Jaccard meets a threshold.

    ``per_cluster_best_jaccard`` is keyed by the reference cluster's string
    index, matching :func:`tardigrad.circuits.label_free.resample_stability`.
    When scores are unavailable the filter is a no-op so short CPU smokes and
    tiny runs still produce clusters.
    """
    threshold = float(min_jaccard)
    scores_by_id: dict[int, float] = {}
    raw_scores = per_cluster_best_jaccard or {}
    available = False
    for index in range(len(clusters)):
        key = str(index)
        if key in raw_scores:
            available = True
            try:
                scores_by_id[index] = float(raw_scores[key])
            except (TypeError, ValueError):
                scores_by_id[index] = 0.0
        else:
            scores_by_id[index] = 0.0

    if not available:
        keep_indices = list(range(len(clusters)))
        report = {
            "available": False,
            "threshold": threshold,
            "kept": list(keep_indices),
            "dropped": [],
            "per_cluster_best_jaccard": {},
            "recurrence": {},
            "reason": "no_resample_scores",
        }
        return {
            "clusters": [list(members) for members in clusters],
            "keep_indices": keep_indices,
            "report": report,
        }

    keep_indices = [
        index
        for index in range(len(clusters))
        if scores_by_id[index] >= threshold
    ]
    if len(keep_indices) < max(0, int(min_keep)):
        ranked = sorted(
            range(len(clusters)),
            key=lambda index: (-scores_by_id[index], index),
        )
        keep_indices = sorted(ranked[: max(0, int(min_keep))])
    kept = set(keep_indices)
    recurrence = {
        str(index): {
            "best_match_jaccard": float(scores_by_id[index]),
            "kept": bool(index in kept),
            "size": len(clusters[index]),
        }
        for index in range(len(clusters))
    }
    report = {
        "available": True,
        "threshold": threshold,
        "kept": list(keep_indices),
        "dropped": [index for index in range(len(clusters)) if index not in kept],
        "per_cluster_best_jaccard": {
            str(index): float(scores_by_id[index]) for index in range(len(clusters))
        },
        "recurrence": recurrence,
    }
    return {
        "clusters": [list(clusters[index]) for index in keep_indices],
        "keep_indices": keep_indices,
        "report": report,
    }
