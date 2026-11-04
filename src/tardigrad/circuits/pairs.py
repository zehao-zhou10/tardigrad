"""Contrastive prompt pairs for circuit patching."""

from __future__ import annotations

from dataclasses import dataclass

from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch


@dataclass(frozen=True)
class ContrastivePair:
    skill: str
    split: str
    prompt: str
    clean_answer: str
    corrupt_answer: str
    source: str  # corrupted, shuffled, or scored


def pairs_from_examples(examples: dict[str, list[SkillExample]]) -> list[ContrastivePair]:
    """Build clean-vs-corrupt pairs from the edit-track examples."""
    found: list[ContrastivePair] = []
    for skill, rows in examples.items():
        for item in rows:
            if item.checker == "ppl":
                continue
            if not str(item.answer).strip() or not str(item.corrupted).strip():
                continue
            if item.answer.strip() == item.corrupted.strip():
                continue
            found.append(
                ContrastivePair(
                    skill=str(item.skill),
                    split=str(item.split),
                    prompt=str(item.prompt),
                    clean_answer=str(item.answer),
                    corrupt_answer=str(item.corrupted),
                    source="corrupted",
                )
            )
    return found


def train_token_batches(
    pairs: list[ContrastivePair],
    batches: dict[str, list[TokenBatch]],
) -> list[TokenBatch]:
    """Keep train-split TokenBatch rows that match contrastive pairs."""
    keys = {(pair.skill, pair.prompt, pair.clean_answer) for pair in pairs if pair.split == "train"}
    chosen: list[TokenBatch] = []
    for skill, rows in batches.items():
        for row in rows:
            if row.split != "train":
                continue
            if (skill, "", "") in keys:
                chosen.append(row)
                continue
            # TokenBatch does not store prompt text; keep all train rows per skill.
            if any(pair.skill == skill and pair.split == "train" for pair in pairs):
                chosen.append(row)
    if chosen:
        return chosen
    return [row for rows in batches.values() for row in rows if row.split == "train"]
