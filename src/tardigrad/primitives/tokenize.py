"""Tokenize primitive episodes and expand to per-step token targets."""

from __future__ import annotations

from dataclasses import replace

from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.divergence import divergence_score_start
from tardigrad.primitives.step_metrics import step_token_targets
from tardigrad.primitives.steps import steps_from_meta


def tokenize_primitive_example(
    tokenizer,
    example: SkillExample,
    max_length: int,
    *,
    focus_primitive: str | None = None,
) -> TokenBatch:
    from experiments.distill.edit_factor import tokenize_example

    batch = tokenize_example(tokenizer, example, max_length)
    if batch.metric == "ppl":
        return batch
    focus = focus_primitive or str((example.meta or {}).get("focus_primitive") or "")
    targets = step_token_targets(tokenizer, example, max_length, primitive_id=focus) if focus else []
    clean = [int(x) for x in batch.input_ids.tolist()]
    corrupt = [int(x) for x in batch.corrupted_ids.tolist()]
    if targets:
        start = int(targets[0].token_index)
    else:
        start = divergence_score_start(clean, corrupt, int(batch.prompt_len))
    step_indices = tuple(int(t.token_index) for t in targets)
    return replace(batch, score_start=start, step_token_indices=step_indices if step_indices else None)


def examples_to_batches(
    tokenizer,
    examples: dict[str, list[SkillExample]],
    *,
    max_length: int,
    splits: tuple[str, ...] | None = ("train", "val"),
    focus_primitive: str | None = None,
) -> dict[str, list[TokenBatch]]:
    found: dict[str, list[TokenBatch]] = {}
    for skill, rows in examples.items():
        found[skill] = []
        for item in rows:
            if splits is not None and item.split not in splits:
                continue
            found[skill].append(
                tokenize_primitive_example(tokenizer, item, max_length, focus_primitive=focus_primitive)
            )
    return found


def _align_batch_examples(
    items: list[SkillExample],
    rows: list[TokenBatch],
) -> list[tuple[SkillExample, TokenBatch]]:
    """Pair each batch with its source example when batches are a filtered subsequence."""
    pairs: list[tuple[SkillExample, TokenBatch]] = []
    item_idx = 0
    for batch in rows:
        while item_idx < len(items) and items[item_idx].split != batch.split:
            item_idx += 1
        if item_idx >= len(items):
            pairs.append((items[-1], batch) if items else (_missing_example(), batch))
            continue
        pairs.append((items[item_idx], batch))
        item_idx += 1
    return pairs


def _missing_example() -> SkillExample:
    return SkillExample("?", "?", "", "", "")


def expand_batches_all_step_targets(
    batches: dict[str, list[TokenBatch]],
    examples: dict[str, list[SkillExample]],
    tokenizer,
    *,
    max_length: int,
) -> dict[str, list[TokenBatch]]:
    """Expand each episode batch to all step-token positions (label-free)."""
    from tardigrad.primitives.step_metrics import all_step_token_targets

    expanded: dict[str, list[TokenBatch]] = {}
    for skill, rows in batches.items():
        expanded[skill] = []
        items = examples.get(skill, [])
        for example, batch in _align_batch_examples(items, rows):
            targets = all_step_token_targets(tokenizer, example, max_length)
            if not targets:
                expanded[skill].append(batch)
                continue
            for target in targets:
                expanded[skill].append(replace(batch, score_start=int(target.token_index)))
    return expanded


def expand_batches_for_step_targets(
    batches: dict[str, list[TokenBatch]],
    examples: dict[str, list[SkillExample]],
    tokenizer,
    *,
    focus_primitive: str,
    max_length: int,
) -> dict[str, list[TokenBatch]]:
    """One batch row per focus-primitive step token (discovery / proof target positions)."""
    expanded: dict[str, list[TokenBatch]] = {}
    for skill, rows in batches.items():
        expanded[skill] = []
        items = examples.get(skill, [])
        for item, batch in _align_batch_examples(items, rows):
            if item.skill == "?":
                expanded[skill].append(batch)
                continue
            targets = step_token_targets(tokenizer, item, max_length, primitive_id=focus_primitive)
            if not targets:
                expanded[skill].append(batch)
                continue
            for target in targets:
                expanded[skill].append(replace(batch, score_start=int(target.token_index)))
    return expanded
