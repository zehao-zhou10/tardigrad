"""Test-time choices. These scores stay out of the weight-only accuracy."""

from __future__ import annotations

from collections import Counter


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
