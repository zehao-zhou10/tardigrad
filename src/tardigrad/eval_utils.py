"""Small evaluation helpers shared by the procedural evaluator and edit jobs.

Kept separate from ``tardigrad.eval`` so the task generators stay dependency-free
and these answer-shaping / selection helpers can be imported on their own.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from tardigrad.stats import mean


def graded_answer(text: str) -> str:
    """The span the grader reads: the line after the last ``Answer:`` marker."""
    raw = text or ""
    lower = raw.lower()
    marker = "answer:"
    idx = lower.rfind(marker)
    if idx == -1:
        return raw.strip()
    span = raw[idx + len(marker) :].strip()
    for line in span.splitlines():
        if line.strip():
            return line.strip()
    return raw.strip()


def majority_vote(predictions: list[str]) -> str:
    """Most common non-empty prediction. Ties keep the earliest one."""
    cleaned = [text.strip() for text in predictions if text and text.strip()]
    if not cleaned:
        return ""
    counts = Counter(cleaned)
    best = max(counts.values())
    for text in cleaned:
        if counts[text] == best:
            return text
    return cleaned[0]


def best_of_n(predictions: list[str], correct: list[bool]) -> str:
    """First prediction the verifier accepts, else the first prediction."""
    if len(predictions) != len(correct):
        raise ValueError("predictions and verifier marks differ in length")
    for text, ok in zip(predictions, correct):
        if ok:
            return text
    return predictions[0] if predictions else ""


def test_time_accuracy(chosen: list[str], grades: list[bool]) -> float:
    if not grades:
        return 0.0
    return sum(1.0 for ok in grades if ok) / len(grades)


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
