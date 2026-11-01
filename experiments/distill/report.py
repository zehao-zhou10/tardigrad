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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("experiments/distill/runs"))
    ap.add_argument("--out", type=Path, default=Path("experiments/distill/results/summary.csv"))
    ap.add_argument("--markdown", type=Path, default=None)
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
        "train_tokens": meta.get("train_tokens", meta.get("max_tokens", 0)),
        "teacher_samples": meta.get("teacher_samples", 0),
        "records": meta.get("records", 0),
    }


def aggregate_runs(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        groups.setdefault((str(run["method"]), str(run["budget"])), []).append(run)
    rows = []
    for (method, budget), items in sorted(groups.items()):
        accuracies = [item["accuracy"] for item in items]
        rows.append(
            {
                "method": method,
                "budget": budget,
                "seeds": len(items),
                "accuracy_mean": mean(accuracies),
                "accuracy_se": stderr(accuracies),
                "context_delta_mean": mean([item["context_delta"] for item in items]),
                "counterfactual_delta_mean": mean([item["counterfactual_delta"] for item in items]),
                "paired_both_correct_mean": mean([item["paired_both_correct"] for item in items]),
                "refusal_rate_mean": mean([item["refusal_rate"] for item in items]),
                "train_tokens_mean": mean([item["train_tokens"] for item in items]),
                "teacher_samples_mean": mean([item["teacher_samples"] for item in items]),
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
                other["accuracy_mean"] >= row["accuracy_mean"]
                and other["train_tokens_mean"] <= row["train_tokens_mean"]
            )
            strictly_better = (
                other["accuracy_mean"] > row["accuracy_mean"]
                or other["train_tokens_mean"] < row["train_tokens_mean"]
            )
            if better_or_equal and strictly_better:
                row["pareto"] = False
                break
    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs = []
    for eval_path in sorted(args.runs.rglob("eval.json")):
        run = load_run(eval_path)
        if run:
            runs.append(run)
    if not runs:
        raise SystemExit(f"no eval.json files under {args.runs}")

    per_run_fields = list(runs[0].keys())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=per_run_fields)
        writer.writeheader()
        writer.writerows(runs)

    rows = pareto(aggregate_runs(runs))
    markdown = [
        "| method | budget | seeds | accuracy | +/- se | context delta | counterfactual delta | paired both | train tokens | teacher samples | pareto |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['method']} | {row['budget']} | {row['seeds']} | "
            f"{row['accuracy_mean']:.3f} | {row['accuracy_se']:.3f} | "
            f"{row['context_delta_mean']:.3f} | {row['counterfactual_delta_mean']:.3f} | "
            f"{row['paired_both_correct_mean']:.3f} | {row['train_tokens_mean']:.0f} | "
            f"{row['teacher_samples_mean']:.0f} | {'yes' if row['pareto'] else ''} |"
        )
    text = "\n".join(markdown)
    print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
