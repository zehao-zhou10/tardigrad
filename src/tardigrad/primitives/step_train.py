"""Per-step next-token training batches (capability-first; structure weights only)."""

from __future__ import annotations

import torch

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.step_metrics import step_token_targets


def step_supervision_batches(
    tokenizer,
    examples: dict[str, list[SkillExample]],
    *,
    primitive_id: str,
    max_length: int,
    pools: tuple[str, ...],
) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    for skill, rows in examples.items():
        if skill == "prim_off_target":
            continue
        for item in rows:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool not in pools:
                continue
            for target in step_token_targets(tokenizer, item, max_length, primitive_id=primitive_id):
                from experiments.distill.edit_factor import _fit_pair
                from tardigrad.primitives.steps import join_targets, steps_from_meta

                steps = steps_from_meta(item.meta)
                through = join_targets(steps[: target.step_index + 1])
                full, _prompt_len = _fit_pair(tokenizer, item.prompt, through, max_length)
                if len(full) < 2:
                    continue
                labels = [-100] * len(full)
                labels[-1] = int(full[-1])
                batches.append(
                    {
                        "input_ids": torch.tensor(full, dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                    }
                )
    return batches


def shuffled_label_batches(batches: list[dict[str, torch.Tensor]], *, seed: int) -> list[dict[str, torch.Tensor]]:
    import random

    rng = random.Random(int(seed))
    out: list[dict[str, torch.Tensor]] = []
    for batch in batches:
        labels = batch["labels"].clone()
        ids = batch["input_ids"].clone()
        idx = (labels != -100).nonzero(as_tuple=False).view(-1).tolist()
        if len(idx) < 2:
            out.append(batch)
            continue
        tokens = [int(ids[i]) for i in idx]
        rng.shuffle(tokens)
        for pos, token in zip(idx, tokens, strict=False):
            ids[pos] = token
            labels[pos] = token
        out.append({"input_ids": ids, "labels": labels})
    return out
