"""Tokenize primitive SkillExamples with divergence-focused metrics."""

from __future__ import annotations

from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.divergence import divergence_score_start


def tokenize_primitive_example(tokenizer, example: SkillExample, max_length: int) -> TokenBatch:
    from dataclasses import replace

    from experiments.distill.edit_factor import tokenize_example

    batch = tokenize_example(tokenizer, example, max_length)
    if batch.metric == "ppl":
        return batch
    clean = [int(x) for x in batch.input_ids.tolist()]
    corrupt = [int(x) for x in batch.corrupted_ids.tolist()]
    start = divergence_score_start(clean, corrupt, int(batch.prompt_len))
    return replace(batch, score_start=start)


def examples_to_batches(
    tokenizer,
    examples: dict[str, list[SkillExample]],
    *,
    max_length: int,
    splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, list[TokenBatch]]:
    found: dict[str, list[TokenBatch]] = {}
    for skill, rows in examples.items():
        found[skill] = []
        for item in rows:
            if item.split not in splits:
                continue
            found[skill].append(tokenize_primitive_example(tokenizer, item, max_length))
    return found
