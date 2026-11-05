"""Cached activation context for circuit unit scoring."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tardigrad.circuits.patching import (
    _score_start,
    capture_all_activations,
    patch_many,
    unit_patch_effect_naive,
)
from tardigrad.circuits.units import CircuitUnit
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import capture_means, mean_ablation, zero_ablation
from tardigrad.edit.localize import TokenBatch, _attribute_one, sequence_score


@dataclass
class ItemPatchCache:
    baseline: float
    clean_acts: dict[str, Tensor]
    corrupt_acts: dict[str, Tensor]
    means: dict[str, Tensor]


def warm_item_patch_caches(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    progress=None,
    progress_every: int = 1,
) -> list[ItemPatchCache]:
    """One clean + corrupt capture (and means) per train item."""
    comps = [comp for unit in units if (comp := unit.as_component()) is not None]
    caches: list[ItemPatchCache] = []
    heartbeat = max(1, int(progress_every))
    with torch.inference_mode():
        for index, item in enumerate(items):
            start = _score_start(item)
            baseline = float(sequence_score(model, item.input_ids, start, ledger).detach())
            clean_acts = capture_all_activations(model, item.input_ids, units, neuron_group_size=neuron_group_size)
            corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
            means = capture_means(model, item.input_ids, comps)
            ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
            caches.append(
                ItemPatchCache(
                    baseline=baseline,
                    clean_acts=clean_acts,
                    corrupt_acts=corrupt_acts,
                    means=means,
                )
            )
            if progress is not None and index % heartbeat == 0:
                progress("patch_cache_warm", item=index + 1, n_items=len(items), n_units=len(units))
    return caches


def unit_patch_effect_cached(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    cache: ItemPatchCache,
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> float:
    corrupt = cache.corrupt_acts.get(unit.name)
    if corrupt is None:
        return 0.0
    patches = {unit.name: corrupt}
    with torch.inference_mode():
        with patch_many(model, patches, [unit], neuron_group_size=neuron_group_size):
            patched = sequence_score(model, item.input_ids, _score_start(item), ledger)
    return cache.baseline - float(patched.detach())


def unit_attribution_cached(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    cache: ItemPatchCache,
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> float:
    comp = unit.as_component()
    if comp is not None:
        scores = _attribute_one(model, item, [comp], ledger, cache.corrupt_acts)
        return float(scores.get(comp.name, 0.0))
    return unit_patch_effect_cached(model, item, unit, units, cache, ledger, neuron_group_size=neuron_group_size)


def unit_mean_ablation_cached(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    cache: ItemPatchCache,
    ledger: PassLedger,
) -> float:
    comp = unit.as_component()
    if comp is None:
        return 0.0
    mean = cache.means.get(comp.name)
    with torch.inference_mode():
        if mean is None:
            with zero_ablation(model, comp):
                ablated = sequence_score(model, item.input_ids, _score_start(item), ledger)
        else:
            with mean_ablation(model, comp, mean):
                ablated = sequence_score(model, item.input_ids, _score_start(item), ledger)
    return cache.baseline - float(ablated.detach())


def score_units_on_items(
    model: nn.Module,
    train: list[TokenBatch],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    skip_attribution: bool = False,
    progress=None,
    progress_every: int = 5,
) -> list[dict]:
    """Score all units using per-item activation caches."""
    from tardigrad.circuits.metrics import bootstrap_ci

    caches = warm_item_patch_caches(model, train, units, ledger, neuron_group_size=neuron_group_size)
    rows: list[dict] = []
    seed = 0
    for unit_index, unit in enumerate(units):
        patch_vals: list[float] = []
        attr_vals: list[float] = []
        ablate_vals: list[float] = []
        for item, cache in zip(train, caches):
            patch_vals.append(
                unit_patch_effect_cached(model, item, unit, units, cache, ledger, neuron_group_size=neuron_group_size)
            )
            if skip_attribution:
                attr_vals.append(patch_vals[-1])
            else:
                attr_vals.append(
                    unit_attribution_cached(model, item, unit, units, cache, ledger, neuron_group_size=neuron_group_size)
                )
            ablate_vals.append(unit_mean_ablation_cached(model, item, unit, cache, ledger))
        if progress is not None and unit_index % max(1, progress_every) == 0:
            progress("discovery_unit_scores", unit=unit_index + 1, n_units=len(units), n_train=len(train))
        patch_ci = bootstrap_ci(patch_vals, seed=seed)
        attr_ci = bootstrap_ci(attr_vals, seed=seed + 11)
        ablate_ci = bootstrap_ci(ablate_vals, seed=seed + 22)
        rows.append(
            {
                "name": unit.name,
                "kind": unit.kind,
                "layer": unit.layer,
                "head": unit.head,
                "group": unit.group,
                "patch_effect": patch_ci["mean"],
                "patch_ci": patch_ci,
                "attribution": attr_ci["mean"],
                "attribution_ci": attr_ci,
                "mean_ablation": ablate_ci["mean"],
                "mean_ablation_ci": ablate_ci,
            }
        )
    return rows
