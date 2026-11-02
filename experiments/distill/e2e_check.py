#!/usr/bin/env python3
"""Fail if an end-to-end distill smoke missed a stage."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

REQUIRED_METHODS = (
    "ground_truth",
    "teacher_sft",
    "rejection",
    "logit_kd",
    "on_policy",
    "gt_prune",
    "gt_lowrank",
    "branch_specialists",
    "merge_linear",
    "merge_ties",
    "dpo",
    "grpo",
    "reverse_kl",
    "star",
    "full_ft",
    "chain_sft",
    "kto",
    "orpo",
    "simpo",
    "skew_kl",
    "seq_kd",
    "hidden_kd",
    "difficulty",
    "curriculum",
    "rewrite",
    "textbook",
    "self_instruct",
    "short_cot",
    "long_trace",
    "multi_teacher",
    "magpie",
    "neftune",
    "ema",
    "replay",
    "lr_constant",
    "merge_arithmetic",
    "self_distill",
    "importance_map",
    "deloop_ablation",
    "steering_bakein",
    "component_ablation",
    "block_refit",
    "targeted_ft",
)


def command_durations(log_text: str) -> dict[str, float]:
    """Sum STAGE command_done lines by module."""
    totals: dict[str, float] = {}
    pattern = re.compile(r"STAGE name=command_done\b.*\bseconds=([0-9.]+)\b.*\bmodule=(\S+)")
    for line in log_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        seconds = float(match.group(1))
        module = match.group(2)
        totals[module] = totals.get(module, 0.0) + seconds
    return totals


def init_durations(log_text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    pattern = re.compile(r"STAGE name=init_done\b.*\bseconds=([0-9.]+)\b.*\binit=(\S+)")
    for line in log_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        totals[match.group(2)] = totals.get(match.group(2), 0.0) + float(match.group(1))
    return totals


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def check_run(root: Path, config: dict, log_text: str) -> list[str]:
    """Return human-readable problems. An empty list means the smoke passed."""
    problems: list[str] = []
    seeds = [int(s) for s in (config.get("seeds") or [0])]
    budget = str((config.get("budgets") or [{"name": "s2"}])[0]["name"])

    resolved = _read_json(root / "resolved.json")
    if not resolved:
        problems.append("missing resolved.json")
    else:
        git_hash = str(resolved.get("git_hash") or "")
        if len(git_hash) < 7 or git_hash == "unknown":
            problems.append(f"git hash not pinned: {git_hash!r}")
        if not (resolved.get("packages") or {}).get("torch"):
            problems.append("resolved.json has no torch package pin")
        if not resolved.get("config"):
            problems.append("resolved.json has no config")

    overlap = _read_json(root / "overlap.json")
    if not overlap:
        problems.append("missing overlap.json")
    elif "benchmarks" not in overlap:
        problems.append("overlap.json has no benchmark decontamination record")

    if not (root / "scaling.json").exists():
        problems.append("missing scaling.json")

    summary = (root / "summary.md").read_text() if (root / "summary.md").exists() else ""
    if "95% CI" not in summary:
        problems.append("summary.md has no confidence interval")
    if "Paired comparison" not in summary:
        problems.append("summary.md has no paired comparison")
    if not (root / "summary_test.md").exists():
        problems.append("missing summary_test.md")

    from experiments.distill.screen_factors import merge_output_seeds

    methods_by_name = {str(m.get("name")): m for m in (config.get("methods") or [])}
    for method in REQUIRED_METHODS:
        spec = methods_by_name.get(method) or {}
        method_seeds = merge_output_seeds(spec, seeds) if spec.get("kind") == "weight_merge" else seeds
        for seed in method_seeds:
            eval_path = root / method / budget / f"seed-{seed}" / "eval.json"
            if not eval_path.exists():
                problems.append(f"missing {eval_path.relative_to(root)}")

    gt = _read_json(root / "ground_truth" / budget / "seed-0" / "meta.json")
    if not gt:
        problems.append("missing ground_truth meta.json")
    else:
        if not gt.get("git_hash"):
            problems.append("ground_truth meta has no git_hash")
        if not gt.get("data_sha256"):
            problems.append("ground_truth meta has no data_sha256")
        if not gt.get("train_flops_total"):
            problems.append("ground_truth meta has no train FLOPs")
        if gt.get("student_init") != "base":
            problems.append(f"ground_truth init is {gt.get('student_init')}")

    branch = _read_json(root / "branch_specialists" / budget / "seed-0" / "meta.json")
    if branch is not None and not branch.get("train_flops_total"):
        problems.append("branch_specialists meta has no train FLOPs")

    for method, expect in (("gt_prune", "prune"), ("gt_lowrank", "lowrank")):
        meta = _read_json(root / method / budget / "seed-0" / "meta.json")
        if meta and meta.get("student_init") != expect:
            problems.append(f"{method} student_init is {meta.get('student_init')}, want {expect}")

    manifest = _read_json(root / "_data" / "teacher_sft-seed0.manifest.json")
    quality = (manifest or {}).get("quality") or {}
    if not manifest:
        problems.append("missing teacher_sft manifest")
    elif not quality or "pass_rate" not in quality:
        problems.append("teacher manifest has no quality pass rate")
    elif int(quality.get("n") or 0) <= 0:
        problems.append("teacher quality filter kept zero rows")

    if "disable-thinking" not in log_text and "--disable-thinking" not in log_text:
        problems.append("log never passed --disable-thinking")
    if "--resume" not in log_text:
        problems.append("log never passed --resume")
    if "STAGE name=decontaminate_done" not in log_text:
        problems.append("decontamination stage did not run")
    if "STAGE name=teacher_unloaded" not in log_text:
        problems.append("teacher was not unloaded through the router")

    lm_ok = False
    for path in root.rglob("lm_eval.json"):
        payload = _read_json(path) or {}
        if payload.get("results"):
            lm_ok = True
            break
    if not lm_ok:
        problems.append("no lm_eval.json with results")

    if not any(root.rglob("eval_test.json")):
        problems.append("no held-out test eval")

    resume = _read_json(root / "resume.json")
    if not resume or not resume.get("killed"):
        problems.append("resume.json does not record a killed run")

    compare = (config.get("recovery") or {}).get("compare") or []
    if compare:
        promo = _read_json(root / "promotion.json")
        if not promo:
            problems.append("missing promotion.json")
        elif len(promo.get("decisions") or []) != len(compare):
            problems.append("promotion.json decision count does not match recovery.compare")
        if "STAGE name=promotion_done" not in log_text:
            problems.append("promotion stage did not run")

    data_cfg = config.get("data") or {}
    for method in ("textbook", "self_instruct", "magpie"):
        spec = methods_by_name.get(method)
        if not spec:
            continue
        mode = str(spec.get("verify_mode") or data_cfg.get("verify_mode") or "auto")
        if mode == "off":
            continue
        for seed in seeds:
            path = root / "_data" / f"{method}-seed{seed}.jsonl"
            rows = _jsonl(path)
            if not rows:
                problems.append(f"{method} seed {seed} kept no verified rows")
            elif any(row.get("verified") is not True for row in rows):
                problems.append(f"{method} seed {seed} has a row that is not verified")

    return problems


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            return []
    return rows


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        raise SystemExit("usage: e2e_check.py ROOT CONFIG [LOG ...]")
    root = Path(args[0])
    config = yaml.safe_load(Path(args[1]).read_text())
    logs = []
    for item in args[2:]:
        path = Path(item)
        if path.exists():
            logs.append(path.read_text(errors="replace"))
    log_text = "\n".join(logs)
    problems = check_run(root, config, log_text)
    durations = command_durations(log_text)
    inits = init_durations(log_text)
    print("stage wall seconds (sum of finished commands):")
    for name, seconds in sorted(durations.items()):
        print(f"  {name}: {seconds:.1f}")
    for name, seconds in sorted(inits.items()):
        print(f"  init {name}: {seconds:.1f}")
    if problems:
        print(f"FAIL {len(problems)} problem(s):")
        for item in problems:
            print(f"  - {item}")
        raise SystemExit(1)
    print("e2e smoke check passed")


if __name__ == "__main__":
    main()
