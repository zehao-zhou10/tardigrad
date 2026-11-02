#!/usr/bin/env python3
"""Aggregate distillation run evaluations into a comparable table.

Each run directory is expected to contain ``eval.json`` and ``meta.json`` (the
screen writes both).  The report aggregates seeds, reports quality and cost,
and marks the quality/cost Pareto frontier.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from experiments.distill.stats import (
    align_means,
    bootstrap_ci,
    paired_bootstrap,
    per_item_means,
    seed_mean_interval,
    sign_test,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("experiments/distill/runs"))
    ap.add_argument("--out", type=Path, default=Path("experiments/distill/results/summary.csv"))
    ap.add_argument("--markdown", type=Path, default=None)
    ap.add_argument("--eval-name", default="eval.json", help="filename to aggregate (eval.json or eval_test.json)")
    ap.add_argument("--boot", type=int, default=2000)
    return ap.parse_args(argv)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stderr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(len(values))


def load_run(eval_path: Path) -> dict | None:
    try:
        payload = json.loads(eval_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    meta_path = eval_path.parent / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
    overall = payload.get("overall") or {}
    context = payload.get("context_utilization") or []
    counterfactual = payload.get("counterfactual_shift") or []
    paired = payload.get("paired_counterfactual") or {}
    return {
        "run": eval_path.parent.name,
        "path": str(eval_path),
        "method": meta.get("method", eval_path.parent.parent.name),
        "budget": meta.get("budget", eval_path.parent.name),
        "seed": meta.get("seed", ""),
        "accuracy": float(overall.get("accuracy", 0.0)),
        "n": int(overall.get("n", 0)),
        "context_delta": mean([float(row.get("delta", 0.0)) for row in context]),
        "counterfactual_delta": mean([float(row.get("delta", 0.0)) for row in counterfactual]),
        "paired_both_correct": float(paired.get("both_correct", 0)) / paired["n"] if paired.get("n") else 0.0,
        "paired_answer_changed": float(paired.get("answer_changed", 0)) / paired["n"] if paired.get("n") else 0.0,
        "refusal_rate": mean([float(row.get("refusal_rate", 0.0)) for row in payload.get("rows", [])]),
        "train_tokens": meta.get("train_tokens_non_pad", meta.get("train_tokens", meta.get("max_tokens", 0))),
        "train_flops": meta.get("train_flops_total", meta.get("train_flops", 0)),
        "eval_gpu_seconds": meta.get("eval_gpu_seconds", 0),
        "selection_score": meta.get("selection_score", float(overall.get("accuracy", 0.0))),
        "test_time_accuracy": overall.get("test_time_accuracy"),
        "test_time_method": overall.get("test_time_method") or "",
        "benchmark_macro": meta.get("benchmark_macro", 0.0),
        "benchmark_note": meta.get("benchmark_note", ""),
        "student_params": meta.get("student_params"),
        "teacher_samples": meta.get("teacher_samples", 0),
        "teacher_tokens": meta.get("teacher_tokens", 0),
        "optimizer_steps": meta.get("optimizer_steps", meta.get("max_steps", 0)),
        "wall_seconds": meta.get("wall_seconds", 0),
        "gpu_seconds": meta.get("gpu_seconds", 0),
        "records": meta.get("records", 0),
        "split": (payload.get("config") or {}).get("split") or meta.get("split", ""),
        "items": payload.get("items") or [],
        "baseline": str(meta.get("method", "")).startswith("baseline_") or meta.get("method") == "ground_truth",
    }


def _selection_value(item: dict) -> float:
    """Selection score, including a real zero. Missing falls back to accuracy."""
    score = item.get("selection_score")
    if score is None:
        return float(item["accuracy"])
    return float(score)


def aggregate_runs(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        groups.setdefault((str(run["method"]), str(run["budget"])), []).append(run)
    rows = []
    for (method, budget), items in sorted(groups.items()):
        accuracies = [item["accuracy"] for item in items]
        scores = [_selection_value(item) for item in items]
        n_items = int(items[0].get("n") or 0)
        seed_ci = seed_mean_interval(scores, n_items=n_items)
        notes = sorted({str(item.get("benchmark_note") or "") for item in items if item.get("benchmark_note")})
        warning_text = "; ".join([*(seed_ci.get("warnings") or []), *notes])
        pooled = []
        for item in items:
            for row in item.get("items") or []:
                pooled.append(1.0 if row.get("correct") else 0.0)
        item_ci = bootstrap_ci(pooled, n_boot=1000, seed=1) if pooled else {"lo": 0.0, "hi": 0.0}
        rows.append(
            {
                "method": method,
                "budget": budget,
                "seeds": len(items),
                "accuracy_mean": mean(accuracies),
                "selection_mean": seed_ci["mean"],
                "accuracy_std": seed_ci["std"],
                "ci_warnings": warning_text,
                "accuracy_se": stderr(accuracies),
                "ci_low": seed_ci["lo"],
                "ci_high": seed_ci["hi"],
                "item_ci_low": item_ci["lo"],
                "item_ci_high": item_ci["hi"],
                "context_delta_mean": mean([item["context_delta"] for item in items]),
                "counterfactual_delta_mean": mean([item["counterfactual_delta"] for item in items]),
                "paired_both_correct_mean": mean([item["paired_both_correct"] for item in items]),
                "refusal_rate_mean": mean([item["refusal_rate"] for item in items]),
                "train_tokens_mean": mean([float(item["train_tokens"] or 0) for item in items]),
                "teacher_samples_mean": mean([float(item["teacher_samples"] or 0) for item in items]),
                "teacher_tokens_mean": mean([float(item.get("teacher_tokens") or 0) for item in items]),
                "optimizer_steps_mean": mean([float(item.get("optimizer_steps") or 0) for item in items]),
                "wall_seconds_mean": mean([float(item.get("wall_seconds") or 0) for item in items]),
                "train_flops_mean": mean([float(item.get("train_flops") or 0) for item in items]),
                "eval_gpu_seconds_mean": mean([float(item.get("eval_gpu_seconds") or 0) for item in items]),
                "benchmark_macro_mean": mean([float(item.get("benchmark_macro") or 0) for item in items]),
                "test_time_mean": mean(
                    [float(item["test_time_accuracy"]) for item in items if item.get("test_time_accuracy") is not None]
                ) if any(item.get("test_time_accuracy") is not None for item in items) else None,
                "test_time_method": next((item.get("test_time_method") for item in items if item.get("test_time_method")), ""),
                "split": items[0].get("split") or "",
                "baseline": any(item.get("baseline") for item in items),
            }
        )
    return rows


def pareto(rows: list[dict]) -> list[dict]:
    """Mark points not dominated on (higher accuracy, lower training tokens)."""
    for row in rows:
        row["pareto"] = True
    for row in rows:
        for other in rows:
            if other is row:
                continue
            better_or_equal = (
                other.get("selection_mean", other["accuracy_mean"]) >= row.get("selection_mean", row["accuracy_mean"])
                and other["train_tokens_mean"] <= row["train_tokens_mean"]
            )
            strictly_better = (
                other.get("selection_mean", other["accuracy_mean"]) > row.get("selection_mean", row["accuracy_mean"])
                or other["train_tokens_mean"] < row["train_tokens_mean"]
            )
            if better_or_equal and strictly_better:
                row["pareto"] = False
                break
    return rows


def comparisons(runs: list[dict], n_boot: int = 2000) -> list[dict]:
    """Paired tests of each method against baseline_base and ground_truth.

    Item correctness is averaged across seeds first, so a shared eval item is
    not counted once per seed.
    """
    grouped: dict[str, list[dict]] = {}
    for run in runs:
        grouped.setdefault(str(run["method"]), []).append({"items": run.get("items") or []})
    means = {method: per_item_means(payloads) for method, payloads in grouped.items()}
    anchors = [name for name in ("baseline_base", "ground_truth", "baseline_teacher") if name in means]
    rows = []
    for method, left in sorted(means.items()):
        if method in anchors or method.startswith("baseline_"):
            continue
        for anchor in anchors:
            a, b = align_means(left, means[anchor])
            if len(a) < 2:
                continue
            boot = paired_bootstrap(a, b, n_boot=n_boot, seed=0)
            signed = sign_test(a, b)
            rows.append(
                {
                    "method": method,
                    "versus": anchor,
                    "n_items": len(a),
                    "delta": boot["delta"],
                    "ci_low": boot["lo"],
                    "ci_high": boot["hi"],
                    "p_bootstrap": boot["p"],
                    "p_sign": signed["p"],
                    "wins": signed["wins"],
                    "losses": signed["losses"],
                    "ties": signed["ties"],
                }
            )
    return rows


def render_markdown(rows: list[dict], paired: list[dict] | None = None) -> str:
    header = (
        "| method | budget | seeds | selection | accuracy | test-time | 95% CI | train tokens | train FLOPs | steps | eval GPU s | warnings |"
    )
    lines = [
        header,
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        seed_ci = f"[{row.get('ci_low', 0):.3f}, {row.get('ci_high', 0):.3f}]"
        tt = row.get("test_time_mean")
        tt_cell = f"{tt:.3f}" if isinstance(tt, float) else ""
        lines.append(
            f"| {row['method']} | {row['budget']} | {row['seeds']} | "
            f"{row.get('selection_mean', row['accuracy_mean']):.3f} | {row['accuracy_mean']:.3f} | {tt_cell} | {seed_ci} | "
            f"{row['train_tokens_mean']:.0f} | {row.get('train_flops_mean', 0):.3g} | "
            f"{row.get('optimizer_steps_mean', 0):.0f} | {row.get('eval_gpu_seconds_mean', 0):.1f} | "
            f"{row.get('ci_warnings', '')} |"
        )
    if paired:
        lines.append("")
        lines.append("Paired comparison (per-item mean correctness across seeds; positive delta means the method beats the anchor):")
        lines.append("")
        lines.append("| method | versus | n | delta | 95% CI | bootstrap p | sign p | wins/losses/ties |")
        lines.append("|---|---|---:|---:|---|---:|---:|---|")
        for row in paired:
            lines.append(
                f"| {row['method']} | {row['versus']} | {row['n_items']} | {row['delta']:.3f} | "
                f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] | {row['p_bootstrap']:.3f} | "
                f"{row['p_sign']:.3f} | {row['wins']}/{row['losses']}/{row['ties']} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs = []
    for eval_path in sorted(args.runs.rglob(args.eval_name)):
        if "tune" in eval_path.parts:
            continue
        run = load_run(eval_path)
        if run:
            runs.append(run)
    if not runs:
        raise SystemExit(f"no {args.eval_name} files under {args.runs}")

    csv_runs = []
    for run in runs:
        row = {key: value for key, value in run.items() if key != "items"}
        csv_runs.append(row)
    per_run_fields = list(csv_runs[0].keys())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=per_run_fields)
        writer.writeheader()
        writer.writerows(csv_runs)

    rows = pareto(aggregate_runs(runs))
    paired = comparisons(runs, n_boot=args.boot)
    text = render_markdown(rows, paired)
    print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
