#!/usr/bin/env python3
"""Shared fluency/regression guard for fine-unit interventions.

Stage B reported format accuracy of 1.00 with an empty ``benchmarks`` block, so
nothing checked whether the model still spoke English.  An earlier equivalent
run showed a circuit-reset arm at perplexity 2,827 against 133 for its random
control - i.e. the accuracy came with a destroyed model.  Every driver that
changes weights or activations should call this and report the numbers.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from tardigrad.circuits.fine_stage_b import evaluate_lm_loss, tokenize_stage_b_rows
from tardigrad.edit.accounting import PassLedger


def _ppl(model, tokenizer, rows, device) -> float | None:
    if not rows:
        return None
    loss = float(evaluate_lm_loss(model, rows, device=device, batch_size=8))
    return float(math.exp(min(loss, 20.0)))


def guard_metrics(
    model,
    tokenizer,
    cfg: dict[str, Any],
    ledger: PassLedger | None = None,
    *,
    max_length: int | None = None,
    device=None,
) -> dict[str, Any]:
    """Perplexity plus arc/facts accuracy for the current model state."""
    from experiments.distill.label_free_stage_b import (
        _benchmark_examples,
        _score_benchmarks,
    )

    guard_cfg = dict(cfg.get("guard") or {})
    if guard_cfg.get("enabled") is False:
        return {"skipped": True}
    device = device or next(model.parameters()).device
    max_length = int(max_length or cfg.get("max_length") or 128)
    ledger = ledger or PassLedger()
    n_arc = int(guard_cfg.get("n_arc", 40))
    n_facts = int(guard_cfg.get("n_facts", 40))
    n_ppl = int(guard_cfg.get("n_ppl", 16))

    result: dict[str, Any] = {"perplexity": None, "arc": None, "facts": None}
    was = model.training
    model.eval()
    try:
        if n_ppl > 0:
            try:
                from tardigrad.edit.data import load_skill

                rows = load_skill("general_ppl", n_train=0, n_val=n_ppl, seed=0)
                rows = [row for row in rows if row.split == "val"]
                result["perplexity"] = _ppl(
                    model, tokenizer, tokenize_stage_b_rows(tokenizer, rows, max_length=max_length), device
                )
            except Exception as exc:
                result["perplexity_error"] = f"{type(exc).__name__}: {exc}"
        bundles, skipped = _benchmark_examples(
            {
                "eval": {"skills": ["arc", "facts"], "n_arc": n_arc, "n_facts": n_facts},
                "seed": int(cfg.get("seed") or 0),
            },
            forbidden=(),
        )
        if skipped:
            result["benchmark_skipped"] = skipped
        if bundles:
            scored = _score_benchmarks(
                model, tokenizer, bundles, max_new=int(guard_cfg.get("max_new", 8)), ledger=ledger
            )
            for skill, values in scored.items():
                if values:
                    result[skill] = float(sum(values) / len(values))
                    result[f"{skill}_n"] = len(values)
    finally:
        model.train(was)
    return result


def guard_delta(base: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Relative change of each guard metric against a baseline."""
    out: dict[str, Any] = {}
    for key in ("perplexity", "arc", "facts"):
        before, after = base.get(key), current.get(key)
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) and before != 0:
            out[key] = float(after - before)
            out[f"{key}_ratio"] = float(after / before)
    return out


def torch_guard_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
