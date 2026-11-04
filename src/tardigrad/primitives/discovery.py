"""Per-primitive circuit discovery with divergence-weighted patching."""

from __future__ import annotations

from torch import nn

from tardigrad.circuits.discovery import discover_circuit
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL


def discover_primitive_circuit(
    model: nn.Module,
    examples: dict[str, list[SkillExample]],
    batches: dict[str, list[TokenBatch]],
    ledger: PassLedger,
    cfg: dict,
    *,
    tokenizer=None,
    max_length: int | None = None,
) -> dict:
    """Run global structure search on one primitive's contrastive batches."""
    primitive_id = str(cfg.get("primitive_id") or "")
    if tokenizer is not None and max_length and primitive_id:
        from tardigrad.primitives.tokenize import expand_batches_for_step_targets

        batches = expand_batches_for_step_targets(
            batches,
            examples,
            tokenizer,
            focus_primitive=primitive_id,
            max_length=int(max_length),
        )
    from dataclasses import replace

    train_pools = {"discovery", "stage_b_train", "train"}
    target_skills = [skill for skill in examples if skill != OFF_TARGET_SKILL]
    train_batches: dict[str, list[TokenBatch]] = {}
    for skill in target_skills:
        train_batches[skill] = [
            replace(row, split="train")
            for row in batches.get(skill, [])
            if str(row.split) in train_pools or str(row.split) == "train"
        ]
    merged: dict[str, list[TokenBatch]] = {}
    for skill, rows in train_batches.items():
        merged[skill] = rows
    if OFF_TARGET_SKILL in batches:
        merged[OFF_TARGET_SKILL] = [row for row in batches[OFF_TARGET_SKILL] if row.split == "train"]
    discover_cfg = dict(cfg)
    discover_cfg.setdefault("reasoning_skills", target_skills)
    discover_cfg.setdefault("skills", list(merged.keys()))
    if cfg.get("progress") is not None:
        discover_cfg["progress"] = cfg["progress"]
    if int(cfg.get("max_train_items") or 0) > 0:
        discover_cfg["max_train_items"] = int(cfg["max_train_items"])
    payload = discover_circuit(model, merged, ledger, discover_cfg)
    payload["primitive"] = str(cfg.get("primitive_id") or "")
    payload["target_skills"] = target_skills
    return payload
