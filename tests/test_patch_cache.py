"""Equivalence and benchmark for cached unit patch scoring."""

from __future__ import annotations

import time

import pytest
import torch

from tardigrad.circuits.patch_cache import (
    score_units_on_items,
    unit_patch_effect_cached,
    warm_item_patch_caches,
)
from tardigrad.circuits.patching import default_units, unit_patch_effect_naive
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tests.test_primitives import _tiny_llama


def _items() -> list[TokenBatch]:
    return [
        TokenBatch(
            skill="t",
            split="train",
            input_ids=torch.tensor([1, 2, 3, 4, 5]),
            prompt_len=2,
            corrupted_ids=torch.tensor([1, 2, 8, 9, 5]),
            corrupted_prompt_len=2,
            score_start=3,
        ),
        TokenBatch(
            skill="t",
            split="train",
            input_ids=torch.tensor([1, 3, 4, 6]),
            prompt_len=2,
            corrupted_ids=torch.tensor([1, 3, 7, 6]),
            corrupted_prompt_len=2,
            score_start=2,
        ),
    ]


def test_cached_patch_effects_match_naive():
    torch.manual_seed(0)
    model = _tiny_llama()
    ledger = PassLedger()
    units = default_units(model, {"unit_kinds": ["head", "mlp"]})[:6]
    items = _items()
    caches = warm_item_patch_caches(model, items, units, ledger, neuron_group_size=0)
    for unit in units:
        for item, cache in zip(items, caches):
            naive = unit_patch_effect_naive(model, item, unit, units, ledger, neuron_group_size=0)
            fast = unit_patch_effect_cached(model, item, unit, units, cache, ledger, neuron_group_size=0)
            assert fast == pytest.approx(naive, rel=1e-5, abs=1e-5)


def test_cached_unit_ranking_matches_naive():
    torch.manual_seed(1)
    model = _tiny_llama()
    ledger = PassLedger()
    units = default_units(model, {"unit_kinds": ["head", "mlp"]})
    items = _items()
    naive_scores: dict[str, float] = {}
    for unit in units:
        vals = [
            unit_patch_effect_naive(model, item, unit, units, ledger, neuron_group_size=0) for item in items
        ]
        naive_scores[unit.name] = sum(vals) / len(vals)
    fast_rows = score_units_on_items(
        model,
        items,
        units,
        ledger,
        neuron_group_size=0,
        skip_attribution=True,
    )
    fast_scores = {row["name"]: float(row["patch_effect"]) for row in fast_rows}
    naive_top = sorted(naive_scores, key=lambda k: abs(naive_scores[k]), reverse=True)[:5]
    fast_top = sorted(fast_scores, key=lambda k: abs(fast_scores[k]), reverse=True)[:5]
    assert naive_top == fast_top


def test_patch_scoring_cpu_benchmark():
    torch.manual_seed(2)
    model = _tiny_llama()
    ledger = PassLedger()
    units = default_units(model, {"unit_kinds": ["head", "mlp"]})[:4]
    items = _items()
    t0 = time.perf_counter()
    for unit in units:
        for item in items:
            unit_patch_effect_naive(model, item, unit, units, ledger, neuron_group_size=0)
    naive_s = time.perf_counter() - t0
    ledger2 = PassLedger()
    t1 = time.perf_counter()
    score_units_on_items(model, items, units, ledger2, neuron_group_size=0, skip_attribution=True)
    fast_s = time.perf_counter() - t1
    assert fast_s < naive_s * 0.75, f"expected speedup naive={naive_s:.3f}s fast={fast_s:.3f}s"
