"""Teacher-forced per-step accuracy and multi-step compounding."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.primitives.catalog import PRIMITIVE_IDS
from tardigrad.primitives.steps import StepRecord, focus_steps, join_targets, steps_from_meta


@dataclass(frozen=True)
class StepTokenTarget:
    step_index: int
    token_index: int
    gold_id: int


def _fit_through(tokenizer, prompt: str, steps: list[StepRecord], step_index: int, max_length: int) -> tuple[list[int], int]:
    from experiments.distill.edit_factor import _fit_pair

    through = join_targets(steps[: step_index + 1])
    full, prompt_len = _fit_pair(tokenizer, prompt, through, max_length)
    token_index = max(len(full) - 1, prompt_len)
    return full, token_index


def step_token_targets(tokenizer, example: SkillExample, max_length: int, *, primitive_id: str) -> list[StepTokenTarget]:
    steps = steps_from_meta(example.meta)
    indices = focus_steps(steps, primitive_id)
    found: list[StepTokenTarget] = []
    for step_index in indices:
        full, token_index = _fit_through(tokenizer, example.prompt, steps, step_index, max_length)
        if token_index >= len(full):
            continue
        gold_id = int(full[token_index])
        found.append(StepTokenTarget(step_index=step_index, token_index=token_index, gold_id=gold_id))
    return found


def all_step_token_targets(tokenizer, example: SkillExample, max_length: int) -> list[StepTokenTarget]:
    """Every tagged step in an episode (all primitives)."""
    steps = steps_from_meta(example.meta)
    found: list[StepTokenTarget] = []
    for step_index in range(len(steps)):
        full, token_index = _fit_through(tokenizer, example.prompt, steps, step_index, max_length)
        if token_index >= len(full):
            continue
        gold_id = int(full[token_index])
        found.append(StepTokenTarget(step_index=step_index, token_index=token_index, gold_id=gold_id))
    return found


def teacher_forced_step_correct(
    model: nn.Module,
    tokenizer,
    example: SkillExample,
    target: StepTokenTarget,
    ledger: PassLedger | None,
    *,
    max_length: int,
) -> bool:
    steps = steps_from_meta(example.meta)
    _ = steps[: target.step_index]
    from experiments.distill.edit_factor import _fit_pair

    through = join_targets(steps[: target.step_index + 1])
    full, prompt_len = _fit_pair(tokenizer, example.prompt, through, max_length)
    if len(full) < 2:
        return False
    input_ids = torch.tensor(full[:-1], dtype=torch.long, device=next(model.parameters()).device)
    gold = int(full[-1])
    with torch.no_grad():
        logits = model(input_ids=input_ids.unsqueeze(0)).logits[0, -1]
        if ledger is not None:
            ledger.note_forward(int(input_ids.numel()))
        pred = int(logits.argmax(dim=-1).item())
    return pred == gold == target.gold_id


def teacher_forced_step_margin(
    model: nn.Module,
    tokenizer,
    example: SkillExample,
    target: StepTokenTarget,
    ledger: PassLedger | None,
    *,
    max_length: int,
) -> float:
    from experiments.distill.edit_factor import _fit_pair
    from tardigrad.primitives.steps import join_targets, steps_from_meta

    steps = steps_from_meta(example.meta)
    through = join_targets(steps[: target.step_index + 1])
    full, _ = _fit_pair(tokenizer, example.prompt, through, max_length)
    if len(full) < 2:
        return 0.0
    device = next(model.parameters()).device
    input_ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
    gold = int(full[-1])
    with torch.no_grad():
        logits = model(input_ids=input_ids.unsqueeze(0)).logits[0, -1]
        if ledger is not None:
            ledger.note_forward(int(input_ids.numel()))
        top2 = torch.topk(logits, k=min(2, logits.numel()))
        best = int(top2.indices[0].item())
        second = float(top2.values[1].item()) if top2.values.numel() > 1 else float(top2.values[0].item())
        if best != gold:
            return float(logits[gold].item() - top2.values[0].item())
        return float(logits[gold].item() - second)


def measure_primitive_step_accuracy(
    model: nn.Module,
    tokenizer,
    examples: dict[str, list[SkillExample]],
    *,
    primitive_id: str,
    max_length: int,
    ledger: PassLedger | None = None,
    split: str | None = "val",
    pool: str | None = None,
) -> dict:
    hits: list[float] = []
    margins: list[float] = []
    by_episode: list[tuple[int, list[float]]] = []
    for skill, rows in examples.items():
        if skill.endswith("_off_target") or skill == "prim_off_target":
            continue
        for item in rows:
            item_pool = str((item.meta or {}).get("pool") or item.split)
            if pool is not None and item_pool != pool:
                continue
            if split is not None and item.split != split and pool is None:
                continue
            targets = step_token_targets(tokenizer, item, max_length, primitive_id=primitive_id)
            if not targets:
                continue
            episode_hits: list[float] = []
            for target in targets:
                ok = teacher_forced_step_correct(model, tokenizer, item, target, ledger, max_length=max_length)
                val = 1.0 if ok else 0.0
                hits.append(val)
                margins.append(
                    teacher_forced_step_margin(model, tokenizer, item, target, ledger, max_length=max_length)
                )
                episode_hits.append(val)
            by_episode.append((len(episode_hits), episode_hits))
    per_step = bootstrap_ci(hits, seed=hash(primitive_id) % 10_000)
    per_margin = bootstrap_ci(margins, seed=hash(primitive_id) % 10_000 + 1)
    compound_rows: list[dict] = []
    for n_steps in sorted({count for count, _ in by_episode if count > 0}):
        subset = [all(hits) for count, hits in by_episode if count == n_steps]
        if not subset:
            continue
        p = float(per_step["mean"])
        predicted = float(p**n_steps) if p > 0 else 0.0
        observed = float(sum(1 for item in subset if item) / len(subset))
        compound_rows.append(
            {
                "n_steps": n_steps,
                "per_step_p": p,
                "predicted_success": predicted,
                "observed_success": observed,
                "n_episodes": len(subset),
            }
        )
    return {
        "primitive_id": primitive_id,
        "per_step_accuracy": per_step,
        "per_step_margin": per_margin,
        "compounding": compound_rows,
        "n_step_tokens": len(hits),
    }


def baseline_table(
    model: nn.Module,
    tokenizer,
    *,
    max_length: int,
    n_train_per_surface: int = 2,
    n_val_per_surface: int = 2,
    seed: int = 0,
) -> list[dict]:
    from tardigrad.primitives.suites import build_primitive_suite

    rows: list[dict] = []
    for primitive_id in PRIMITIVE_IDS:
        examples = build_primitive_suite(
            primitive_id,
            n_train_per_surface=n_train_per_surface,
            n_val_per_surface=n_val_per_surface,
            seed=seed,
        )
        stats = measure_primitive_step_accuracy(
            model,
            tokenizer,
            examples,
            primitive_id=primitive_id,
            max_length=max_length,
            split="val",
        )
        p = float(stats["per_step_accuracy"]["mean"])
        compound = stats["compounding"]
        best = compound[-1] if compound else {}
        rows.append(
            {
                "primitive": primitive_id,
                "per_step_acc": p,
                "per_step_ci_lo": stats["per_step_accuracy"]["lo"],
                "per_step_ci_hi": stats["per_step_accuracy"]["hi"],
                "n_step_tokens": stats["n_step_tokens"],
                "max_n_steps": best.get("n_steps"),
                "predicted_full_success": best.get("predicted_success"),
                "observed_full_success": best.get("observed_success"),
            }
        )
    return rows
