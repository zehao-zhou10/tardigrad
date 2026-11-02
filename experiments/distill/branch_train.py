#!/usr/bin/env python3
"""Branch-train-merge: specialists per prompt category, then merge weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def split_jsonl_by_branches(src: Path, branches: list[dict]) -> dict[str, Path]:
    """Write branch JSONL files keyed by branch name.  Uses record ``task`` field."""
    task_to_branch: dict[str, str] = {}
    for branch in branches:
        name = str(branch["name"])
        for task in branch.get("tasks") or []:
            task_to_branch[str(task)] = name
    buckets: dict[str, list[str]] = {str(b["name"]): [] for b in branches}
    default_branch = str(branches[0]["name"]) if branches else "default"
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = str(row.get("task", ""))
        branch = task_to_branch.get(task, default_branch)
        buckets.setdefault(branch, []).append(line)
    out: dict[str, Path] = {}
    for name, lines in buckets.items():
        path = src.with_suffix(f".{name}.jsonl")
        path.write_text(("\n".join(lines) + "\n") if lines else "")
        out[name] = path
    return out


def per_branch_token_budget(total_tokens: int, branches: list[dict]) -> dict[str, int]:
    n = max(1, len(branches))
    each = max(1, total_tokens // n)
    return {str(b["name"]): each for b in branches}


def resolve_branch_checkpoints(
    out_dir: Path,
    method_name: str,
    budget_name: str,
    seed: int,
    branches: list[dict],
) -> list[Path]:
    paths = []
    for branch in branches:
        bname = str(branch["name"])
        ckpt = out_dir / method_name / budget_name / f"seed-{seed}" / "branches" / bname / "train" / "merged"
        paths.append(ckpt)
    return paths


def summarize_branch_compute(run_dir: Path) -> dict[str, Any]:
    """Sum per-branch ``compute.json`` records. The padded budget is not FLOPs."""
    flops = tokens = 0
    gpu = wall = 0.0
    found = 0
    branch_root = run_dir / "branches"
    if branch_root.is_dir():
        for path in sorted(branch_root.glob("*/train/compute.json")):
            rec = json.loads(path.read_text())
            found += 1
            flops += int(rec.get("train_flops_total") or 0)
            tokens += int(rec.get("train_tokens_non_pad") or rec.get("train_tokens_seen") or 0)
            gpu += float(rec.get("gpu_seconds") or 0.0)
            wall += float(rec.get("wall_seconds") or 0.0)
    return {
        "branches_found": found,
        "train_flops_total": flops,
        "train_tokens": tokens,
        "gpu_seconds": gpu,
        "wall_seconds": wall,
    }


def branch_train_meta(
    *,
    branches: list[dict],
    branch_budgets: dict[str, int],
    merge_meta: dict,
    reference_method: str,
) -> dict[str, Any]:
    return {
        "kind": "branch_train_merge",
        "branches": [b.get("name") for b in branches],
        "branch_token_budgets": branch_budgets,
        "reference_method": reference_method,
        "merge": merge_meta,
    }
