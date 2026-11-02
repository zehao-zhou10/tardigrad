"""Selection score, diagnostics, and per-task detectability."""

from __future__ import annotations

import math
from typing import Sequence

from experiments.distill.stats import mean, wilson_half_width

DEFAULT_BENCHMARKS = ("gsm8k", "arc_easy", "arc_challenge", "hellaswag", "ifeval")


def lm_eval_task_score(blob: dict) -> float | None:
    if not blob:
        return None
    for key in (
        "exact_match,flexible-extract",
        "exact_match,strict-match",
        "acc_norm,none",
        "acc,none",
        "prompt_level_strict_acc,none",
    ):
        if key in blob and isinstance(blob[key], (int, float)):
            return float(blob[key])
    return None


def benchmark_macro(results: dict, tasks: Sequence[str] | None = None) -> float:
    scores = []
    for task in tasks or results.keys():
        blob = results.get(task) or {}
        val = lm_eval_task_score(blob if isinstance(blob, dict) else {})
        if val is not None:
            scores.append(val)
    return mean(scores)


def selection_score(
    procedural: float,
    benchmark: float,
    *,
    procedural_weight: float = 0.35,
    benchmark_weight: float = 0.65,
) -> float:
    w = procedural_weight + benchmark_weight
    if w <= 0:
        return float(procedural)
    return (procedural_weight * procedural + benchmark_weight * benchmark) / w


def format_diagnostics(items: Sequence[dict]) -> dict:
    """Flag answers that are copied from the prompt (format shortcut)."""
    n = len(items)
    echo = echo_correct = 0
    by_task: dict[str, list[int]] = {}
    for row in items:
        task = str(row.get("task") or "")
        correct = 1 if row.get("correct") else 0
        by_task.setdefault(task, []).append(correct)
        pred = str(row.get("prediction") or "").strip()
        prompt = str(row.get("prompt") or "")
        if pred and len(pred) >= 2 and pred in prompt:
            echo += 1
            echo_correct += correct
    easy = ("copy", "reverse", "refusal", "multihop")
    hard = ("add", "sort", "rule")
    total_ok = sum(sum(v) for v in by_task.values())
    easy_ok = sum(sum(by_task.get(t, [])) for t in easy)
    return {
        "n": n,
        "echo_in_prompt_rate": echo / n if n else 0.0,
        "echo_and_correct": echo_correct,
        "accuracy_by_task": {t: mean(v) for t, v in by_task.items()},
        "easy_correct_share": easy_ok / total_ok if total_ok else 0.0,
        "hard_tasks": {t: mean(by_task[t]) for t in hard if t in by_task},
    }


def minimum_detectable_effect(n_items: int, n_seeds: int, p: float = 0.5) -> dict:
    """Approx 80% power MDE for a two-proportion / seed-mean comparison."""
    n_items = max(1, int(n_items))
    n_seeds = max(1, int(n_seeds))
    se = math.sqrt(p * (1.0 - p) / n_items)
    item_half = wilson_half_width(n_items, p=p)
    seed_half = 1.96 * se / math.sqrt(n_seeds)
    mde = 2.8 * se * math.sqrt(2.0 / n_seeds)
    warnings = []
    if n_seeds < 3:
        warnings.append("fewer than 3 seeds; seed CI and MDE are unstable")
    if n_items < 100:
        warnings.append("fewer than 100 items; item CI is wide for method ranking")
    return {
        "n_items": n_items,
        "n_seeds": n_seeds,
        "wilson_half_width_95": item_half,
        "seed_mean_half_width_95": seed_half,
        "mde_80": mde,
        "warnings": warnings,
    }


def power_report(
    *,
    procedural_n: int,
    benchmark_n: int,
    n_seeds: int,
    tasks: Sequence[str] = DEFAULT_BENCHMARKS,
) -> list[dict]:
    rows = [{"scope": "procedural", **minimum_detectable_effect(procedural_n, n_seeds)}]
    for task in tasks:
        rows.append({"scope": f"benchmark:{task}", **minimum_detectable_effect(benchmark_n, n_seeds)})
    return rows
