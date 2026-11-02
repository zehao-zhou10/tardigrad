"""Screen handlers for init axis, weight merge, and branch-train-merge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.distill.branch_train import (
    branch_train_meta,
    per_branch_token_budget,
    resolve_branch_checkpoints,
    split_jsonl_by_branches,
    summarize_branch_compute,
)
from experiments.distill.merge_weights import merge_checkpoints
from experiments.distill.student_init import resolve_student_init


def student_model_for_config(
    config: dict,
    out_dir: Path,
    *,
    dry_run: bool,
) -> tuple[str, dict, int]:
    """Return base path/id, init meta, and init budget tokens to subtract from cap."""
    data_cfg = config.get("data") or {}
    cache = Path(data_cfg.get("cache_dir", "experiments/distill/cache"))
    student_cfg = config.get("student") or {}
    base_model = str(config.get("base_model"))
    cal = out_dir / "_data" / "calibration.jsonl"
    path, meta = resolve_student_init(
        base_model=base_model,
        student_cfg=student_cfg,
        cache_dir=cache / "students",
        calibration_jsonl=cal if cal.exists() else None,
        dry_run=dry_run,
    )
    overhead = int(meta.get("init_budget_tokens") or 0)
    if not dry_run and meta.get("init") != "base":
        (out_dir / "student_init.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path, meta, overhead


def method_init_override(method: dict, default_path: str, default_meta: dict) -> tuple[str, dict]:
    if not method.get("init"):
        return default_path, default_meta
    cfg = {"init": method["init"], **(method.get("student") or {})}
    path, meta = resolve_student_init(
        base_model=default_meta.get("path", default_path),
        student_cfg=cfg,
        cache_dir=Path("experiments/distill/cache/students"),
        dry_run=False,
    )
    return path, meta


def merge_output_seeds(method: dict, seeds: list[int]) -> list[int]:
    """Seeds to materialize for a weight merge.

    Sources that all name a seed describe one checkpoint. Writing that
    checkpoint once per screen seed copies the model and collapses the CI.
    """
    sources = (method.get("merge") or {}).get("sources") or (method.get("merge") or {}).get("checkpoints") or []
    pinned = bool(sources) and all(isinstance(src, dict) and "seed" in src for src in sources)
    if pinned:
        return [int(seeds[0])] if seeds else [0]
    return [int(s) for s in seeds]


def resolve_checkpoint_spec(out_dir: Path, spec: dict) -> Path:
    method = str(spec["method"])
    budget = str(spec.get("budget", "1m"))
    seed = int(spec.get("seed", 0))
    run_dir = out_dir / method / budget / f"seed-{seed}" / "train" / "merged"
    if not run_dir.exists():
        run_dir = out_dir / method / budget / f"seed-{seed}" / "train" / "final"
    if not run_dir.exists():
        raise FileNotFoundError(f"checkpoint missing: {run_dir}")
    return run_dir


def run_weight_merge_method(
    *,
    method: dict,
    out_dir: Path,
    budget: dict,
    seed: int,
    eval_command,
    eval_cfg: dict,
    data_cfg: dict,
    split_name: str,
    run,
    dry_run: bool,
    skip_eval: bool,
    limit: int | None,
) -> None:
    merge_cfg = method.get("merge") or {}
    sources = merge_cfg.get("sources") or merge_cfg.get("checkpoints") or []
    strategy = str(merge_cfg.get("strategy", "linear"))
    weights = merge_cfg.get("weights")
    budget_name = str(budget["name"])
    run_dir = out_dir / str(method["name"]) / budget_name / f"seed-{seed}"
    merged_dir = run_dir / "merged_model"
    meta_path = run_dir / "meta.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(
            f"would weight-merge {method['name']} strategy={strategy} "
            f"sources={sources} -> {merged_dir}"
        )
        return
    ckpts = [resolve_checkpoint_spec(out_dir, s) for s in sources]
    if not (merged_dir / "config.json").exists():
        meta = merge_checkpoints(
            ckpts,
            strategy,
            merged_dir,
            weights=weights,
            reset_threshold=float(merge_cfg.get("reset_threshold", 0.1)),
            scalings=merge_cfg.get("scalings"),
        )
        (run_dir / "merge_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    eval_path = run_dir / "eval.json"
    eval_wall = 0.0
    if not skip_eval and split_name in ("selection", "test") and not eval_path.exists():
        print(f"STAGE name=weight_merge method={method['name']} strategy={strategy}", flush=True)
        cmd = eval_command(
            out=eval_path,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            split="selection",
            model=str(merged_dir),
            limit=limit,
        )
        eval_wall = run(cmd, run_dir / "eval.log", dry_run)
    meta = {
        "method": method["name"],
        "kind": "weight_merge",
        "budget": budget_name,
        "seed": seed,
        "merge_strategy": strategy,
        "sources": [str(c) for c in ckpts],
        "train_tokens": 0,
        "train_flops_total": 0,
        "optimizer_steps": 0,
        "eval_gpu_seconds": eval_wall,
        "sources_pinned": all(isinstance(src, dict) and "seed" in src for src in sources),
        "split": "selection" if split_name in ("selection", "test") else "",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def run_branch_train_merge_method(
    *,
    method: dict,
    out_dir: Path,
    budget: dict,
    seed: int,
    train_data: Path,
    student_path: str,
    train_cfg: dict,
    method_train_cmd_builder,
    eval_command,
    eval_cfg: dict,
    data_cfg: dict,
    split_name: str,
    run,
    dry_run: bool,
    skip_train: bool,
    skip_eval: bool,
    token_cap_remaining: int,
    limit: int | None,
) -> None:
    branches = list(method.get("branches") or [])
    if not branches:
        raise SystemExit(f"branch_train_merge method {method['name']} needs branches")
    budget_name = str(budget["name"])
    run_dir = out_dir / str(method["name"]) / budget_name / f"seed-{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(
            f"would branch-train-merge {method['name']} seed={seed} "
            f"branches={[b.get('name') for b in branches]} -> {run_dir / 'train' / 'merged'}"
        )
        return
    branch_files = split_jsonl_by_branches(train_data, branches)
    branch_budgets = per_branch_token_budget(token_cap_remaining, branches)
    max_steps = int(budget.get("max_steps", 0))
    per_steps = max(1, max_steps // max(1, len(branches))) if max_steps else 0

    for branch in branches:
        bname = str(branch["name"])
        bdata = branch_files[bname]
        bdir = run_dir / "branches" / bname / "train"
        b_merged = bdir / "merged"
        if not skip_train and not b_merged.exists() and not dry_run:
            btok = branch_budgets[bname]
            cmd = method_train_cmd_builder(
                student_path=student_path,
                data=bdata,
                train_dir=bdir,
                max_tokens=btok,
                max_steps=per_steps or max_steps,
            )
            run(cmd, run_dir / f"train_{bname}.log", dry_run)

    ckpts = resolve_branch_checkpoints(out_dir, str(method["name"]), budget_name, seed, branches)
    merged_dir = run_dir / "train" / "merged"
    merge_cfg = method.get("merge") or {"strategy": "ties", "weights": [1.0] * len(ckpts)}
    if not dry_run and not merged_dir.exists():
        merge_checkpoints(
            ckpts,
            str(merge_cfg.get("strategy", "ties")),
            merged_dir,
            weights=merge_cfg.get("weights"),
            reset_threshold=float(merge_cfg.get("reset_threshold", 0.1)),
        )
    eval_path = run_dir / "eval.json"
    eval_wall = 0.0
    if not skip_eval and split_name in ("selection", "test") and not eval_path.exists():
        print(f"STAGE name=branch_train_merge method={method['name']}", flush=True)
        cmd = eval_command(
            out=eval_path,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            split="selection",
            model=str(merged_dir),
            limit=limit,
        )
        eval_wall = run(cmd, run_dir / "eval.log", dry_run)
    meta = branch_train_meta(
        branches=branches,
        branch_budgets=branch_budgets,
        merge_meta={"strategy": merge_cfg.get("strategy", "ties"), "sources": [str(c) for c in ckpts]},
        reference_method=str(method.get("reference_method", "")),
    )
    from experiments.distill.readiness import file_sha256, git_hash

    measured = summarize_branch_compute(run_dir) if not dry_run else {}
    meta.update(
        {
            "method": method["name"],
            "budget": budget_name,
            "seed": seed,
            "train_tokens": measured.get("train_tokens") or sum(branch_budgets.values()),
            "train_flops_total": measured.get("train_flops_total", 0),
            "gpu_seconds": measured.get("gpu_seconds", 0),
            "wall_seconds": measured.get("wall_seconds", 0),
            "eval_gpu_seconds": eval_wall,
            "optimizer_steps": (per_steps or max_steps) * len(branches),
            "split": "selection" if split_name in ("selection", "test") else "",
            "git_hash": git_hash(),
            "data_sha256": file_sha256(train_data) if train_data.exists() else "",
        }
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
