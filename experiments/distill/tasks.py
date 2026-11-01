"""Task generation for distillation experiments.

The training data and the evaluation suite are generated from the same
procedural task family but with different seeds.  That keeps the evaluation
held out while making the training distribution match deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from tardigrad.eval import DEFAULT_LENGTHS, TASK_MATCH, build_suite, score

DEFAULT_TASKS = ("copy", "reverse", "sort", "add", "rule", "multihop", "refusal")
DEFAULT_VARIANTS = ("gold", "counterfactual", "shuffled", "none")


@dataclass(frozen=True)
class DistillItem:
    prompt: str
    answers: tuple[str, ...]
    task: str
    difficulty: int
    variant: str
    expect_refusal: bool = False
    meta: dict = field(default_factory=dict)


def build_items(
    tasks: Sequence[str] = DEFAULT_TASKS,
    lengths: Sequence[int] | None = None,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    n: int = 100,
    shots: int = 3,
    seed: int = 1,
) -> list[DistillItem]:
    """Build prompts plus verified reference answers.

    ``n`` is per task, difficulty, and variant.  Use a different seed from the
    evaluation suite so the student is never trained on evaluation items.
    """
    suite = build_suite(
        tasks=tasks,
        lengths=lengths,
        variants=variants,
        n=n,
        shots=shots,
        seed=seed,
    )
    items = []
    for item in suite:
        example = item.example
        items.append(
            DistillItem(
                prompt=item.prompt,
                answers=tuple(example.answers),
                task=example.task,
                difficulty=example.difficulty,
                variant=example.variant,
                expect_refusal=example.expect_refusal,
                meta=dict(example.meta),
            )
        )
    return items


def score_response(item: DistillItem, response: str) -> bool:
    """Check a teacher/student response against the item's reference answer."""
    mode = (
        item.meta.get("match")
        or ("refusal" if item.expect_refusal else TASK_MATCH.get(item.task, "contains"))
    )
    return bool(response) and score(response, item.answers, mode)


def final_answer(item: DistillItem) -> str:
    """The shortest verified answer, used by the ground-truth baseline."""
    return item.answers[0]


def task_summary(items: Sequence[DistillItem]) -> dict:
    summary: dict[str, int] = {}
    for item in items:
        summary[item.task] = summary.get(item.task, 0) + 1
    return dict(sorted(summary.items()))


def parse_csv(value: str | None, default: Sequence[str] = DEFAULT_TASKS) -> list[str]:
    if not value:
        return list(default)
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_ints(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


__all__ = [
    "DEFAULT_LENGTHS",
    "DEFAULT_TASKS",
    "DEFAULT_VARIANTS",
    "DistillItem",
    "build_items",
    "final_answer",
    "parse_csv",
    "parse_ints",
    "score_response",
    "task_summary",
]
