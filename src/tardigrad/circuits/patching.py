"""Activation patching and attribution approximations for circuit units."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Iterator

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import (
    Component,
    capture_activations,
    capture_means,
    mean_ablation,
    patch_activation,
    zero_ablation,
)
from tardigrad.edit.localize import TokenBatch, _attribute_one, sequence_score
from tardigrad.circuits.units import CircuitUnit, capture_unit_activations, iter_circuit_units


def _split_units(units: list[CircuitUnit]) -> tuple[list[Component], list[CircuitUnit]]:
    comps: list[Component] = []
    groups: list[CircuitUnit] = []
    for unit in units:
        comp = unit.as_component()
        if comp is None:
            groups.append(unit)
        else:
            comps.append(comp)
    return comps, groups


@contextmanager
def patch_many(
    model: nn.Module,
    patches: dict[str, Tensor],
    units: list[CircuitUnit],
    *,
    neuron_group_size: int,
) -> Iterator[None]:
    by_name = {unit.name: unit for unit in units}
    stack = ExitStack()
    comps, groups = _split_units(units)
    for comp in comps:
        tensor = patches.get(comp.name)
        if tensor is None:
            continue
        stack.enter_context(patch_activation(model, comp, tensor))
    if groups:
        from tardigrad.circuits.units import patch_units

        group_patches = [(by_name[name], patches[name]) for name in patches if name in by_name and by_name[name].kind == "mlp_group"]
        if group_patches:
            stack.enter_context(patch_units(model, group_patches, neuron_group_size=neuron_group_size))
    try:
        yield
    finally:
        stack.close()


@contextmanager
def mean_ablate_many(
    model: nn.Module,
    units: list[CircuitUnit],
    means: dict[str, Tensor],
) -> Iterator[None]:
    stack = ExitStack()
    for unit in units:
        comp = unit.as_component()
        if comp is None:
            continue
        mean = means.get(unit.name)
        if mean is None:
            continue
        stack.enter_context(mean_ablation(model, comp, mean))
    try:
        yield
    finally:
        stack.close()


def capture_all_activations(
    model: nn.Module,
    input_ids: Tensor,
    units: list[CircuitUnit],
    *,
    neuron_group_size: int,
) -> dict[str, Tensor]:
    comps, _groups = _split_units(units)
    saved = capture_unit_activations(model, input_ids, units, neuron_group_size=neuron_group_size)
    if comps:
        saved.update(capture_activations(model, input_ids, comps))
    return saved


def _score_start(item: TokenBatch) -> int:
    if item.score_start is not None:
        return int(item.score_start)
    return int(item.prompt_len)


def item_baseline_score(model: nn.Module, item: TokenBatch, ledger: PassLedger | None) -> float:
    return float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())


def corrupt_run_score(model: nn.Module, item: TokenBatch, ledger: PassLedger | None) -> float:
    """Score the clean continuation while running activations on the corrupted prompt."""
    return float(sequence_score(model, item.corrupted_ids, item.corrupted_prompt_len, ledger).detach())


def patch_recovery_fraction(
    model: nn.Module,
    item: TokenBatch,
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> dict[str, float]:
    """Recovery relative to patching every unit with corrupted activations.

    Patching all units with clean activations should land near 1.0.
    Leaving the all-corrupt patch in place should land near 0.0.
    """
    clean = item_baseline_score(model, item, ledger)
    clean_acts = capture_all_activations(model, item.input_ids, units, neuron_group_size=neuron_group_size)
    corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
    ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
    with torch.no_grad():
        start = _score_start(item)
        with patch_many(model, corrupt_acts, units, neuron_group_size=neuron_group_size):
            all_corrupt = float(sequence_score(model, item.input_ids, start, ledger).detach())
        with patch_many(model, clean_acts, units, neuron_group_size=neuron_group_size):
            all_clean = float(sequence_score(model, item.input_ids, start, ledger).detach())
    gap = clean - all_corrupt
    if abs(gap) < 1e-6:
        return {
            "clean": clean,
            "all_corrupt": all_corrupt,
            "all_clean_patch": all_clean,
            "gap": float(gap),
            "recovery_full": 1.0,
            "recovery_none": 0.0,
            "degenerate_gap": True,
        }
    return {
        "clean": clean,
        "all_corrupt": all_corrupt,
        "all_clean_patch": all_clean,
        "gap": float(gap),
        "recovery_full": float((all_clean - all_corrupt) / gap),
        "recovery_none": float((all_corrupt - all_corrupt) / gap),
    }


def unit_patch_effect_naive(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> float:
    """Uncached patch effect (reference implementation)."""
    baseline = item_baseline_score(model, item, ledger)
    clean_acts = capture_all_activations(model, item.input_ids, units, neuron_group_size=neuron_group_size)
    corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
    ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
    corrupt = corrupt_acts.get(unit.name)
    if corrupt is None:
        return 0.0
    patches = {unit.name: corrupt}
    with torch.inference_mode():
        with patch_many(model, patches, [unit], neuron_group_size=neuron_group_size):
            patched = float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())
    return baseline - patched


def unit_patch_effect(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    cache=None,
) -> float:
    if cache is not None:
        from tardigrad.circuits.patch_cache import unit_patch_effect_cached

        return unit_patch_effect_cached(model, item, unit, units, cache, ledger, neuron_group_size=neuron_group_size)
    return unit_patch_effect_naive(model, item, unit, units, ledger, neuron_group_size=neuron_group_size)


def unit_attribution(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> float:
    corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
    ledger.note_forward(int(item.corrupted_ids.numel()))
    comp = unit.as_component()
    if comp is not None:
        scores = _attribute_one(model, item, [comp], ledger, corrupt_acts)
        return float(scores.get(comp.name, 0.0))
    return unit_patch_effect(model, item, unit, units, ledger, neuron_group_size=neuron_group_size)


def unit_mean_ablation_effect(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    units: list[CircuitUnit],
    ledger: PassLedger,
) -> float:
    baseline = item_baseline_score(model, item, ledger)
    means = capture_means(model, item.input_ids, [c for c in (_u.as_component() for _u in units) if c])
    ledger.note_forward(int(item.input_ids.numel()))
    comp = unit.as_component()
    if comp is None:
        return 0.0
    mean = means.get(comp.name)
    if mean is None:
        with torch.no_grad():
            with zero_ablation(model, comp):
                ablated = float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())
        return baseline - ablated
    with torch.no_grad():
        with mean_ablation(model, comp, mean):
            ablated = float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())
    return baseline - ablated


def default_units(model: nn.Module, cfg: dict) -> list[CircuitUnit]:
    size = int(cfg.get("neuron_group_size") or 0)
    return iter_circuit_units(model, neuron_group_size=size)
