"""Activation patching and attribution approximations for circuit units."""

from __future__ import annotations

import random
import warnings
from collections import Counter
from contextlib import ExitStack, contextmanager
from typing import Any, Iterator

import torch
from torch import Tensor, nn

from tardigrad.circuits.metrics import bootstrap_ci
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


def _matched_random_unit_sets(
    cluster_names: list[str],
    units: list[CircuitUnit],
    rng: random.Random,
    n_sets: int,
    *,
    exclude: list[str] | set[str] | tuple[str, ...] | None = None,
) -> list[list[str]]:
    """Draw random unit sets matching the cluster's size and kind mix.

    ``exclude`` removes extra units from the pool (for example generic
    infrastructure units flagged before clustering).
    """
    by_name = {unit.name: unit for unit in units}
    cluster_set = set(cluster_names) | set(str(name) for name in (exclude or ()))
    kind_counts = Counter(by_name[name].kind for name in cluster_names if name in by_name)
    pool_by_kind: dict[str, list[str]] = {}
    for unit in units:
        if unit.name in cluster_set:
            continue
        pool_by_kind.setdefault(unit.kind, []).append(unit.name)
    all_pool = [unit.name for unit in units if unit.name not in cluster_set]
    sets: list[list[str]] = []
    for _ in range(max(0, int(n_sets))):
        chosen: list[str] = []
        for kind, count in sorted(kind_counts.items()):
            available = [name for name in pool_by_kind.get(kind, []) if name not in chosen]
            rng.shuffle(available)
            chosen.extend(available[:count])
        if len(chosen) < len(cluster_names):
            remaining = [name for name in all_pool if name not in set(chosen)]
            rng.shuffle(remaining)
            chosen.extend(remaining[: len(cluster_names) - len(chosen)])
        sets.append(chosen)
    return sets


def _restored_recovery(
    model: nn.Module,
    item: TokenBatch,
    units: list[CircuitUnit],
    corrupt_patches: dict[str, Tensor],
    clean_acts: dict[str, Tensor],
    restore_names: list[str],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    all_corrupt: float,
    gap: float,
) -> float:
    """Score with every unit corrupted except ``restore_names`` (patched clean)."""
    patches = dict(corrupt_patches)
    for name in restore_names:
        if name in clean_acts:
            patches[name] = clean_acts[name]
    with torch.inference_mode():
        with patch_many(model, patches, units, neuron_group_size=neuron_group_size):
            restored = float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())
    return float((restored - all_corrupt) / gap)


def baseline_units_for_model(
    model: nn.Module,
    unit_kinds: tuple[str, ...] | list[str] | None = ("head", "mlp"),
) -> list[CircuitUnit]:
    """Every patchable unit of the requested kinds, ignoring any unit sampling."""
    kinds = set(str(kind) for kind in (unit_kinds or ("head", "mlp")))
    return [unit for unit in default_units(model, {"unit_sample": 0}) if unit.kind in kinds]


def structure_sufficiency(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    cluster_names: list[str],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    baseline_units: list[CircuitUnit] | None = None,
    unit_kinds: tuple[str, ...] | list[str] | None = ("head", "mlp"),
    exclude_units: list[str] | set[str] | tuple[str, ...] | None = None,
    min_gap: float = 0.5,
    min_items: int = 0,
    n_random_sets: int = 3,
    seed: int = 0,
    caches: list | None = None,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    """Discriminative sufficiency: restore the structure out of an all-corrupt run.

    Baseline ``all_corrupt`` patches every unit in the FULL model unit list
    (``baseline_units``, all heads + MLPs) with the activations captured on the
    corrupted prompt. Using the full list matters when ``units`` is only a
    sampled subset: corrupting the sample alone leaves most of the model clean
    and makes the clean-corrupt gap collapse. ``clean`` is the unpatched
    clean-input score. Only items with a usable clean-corrupt gap
    (``|gap| >= min_gap``) are informative; the rest are counted as skipped.

    The structure's recovery is compared against size/kind matched random unit
    sets drawn from the full list and restored the same way. Recovery is
    reported raw (never clipped).

    ``units`` (the sampled discovery list) is accepted for API compatibility
    and name resolution but does not define the baseline; that is always the
    full model unit list.
    """
    baseline = (
        list(baseline_units) if baseline_units is not None else baseline_units_for_model(model, unit_kinds)
    )
    if not items:
        return {
            "n_items": 0,
            "n_used": 0,
            "n_skipped": 0,
            "n_baseline_units": len(baseline),
            "min_gap": float(min_gap),
            "sufficiency_min_items": int(min_items),
            "sufficiency_underpowered": True,
            "cluster_recovery": bootstrap_ci([], seed=seed + 11),
            "random_recovery": bootstrap_ci([], seed=seed + 12),
            "random_recovery_per_item": bootstrap_ci([], seed=seed + 13),
            "paired_gap": bootstrap_ci([], seed=seed + 14),
            "n_random_sets": 0,
            "sufficiency_beats_random": False,
            "sufficiency_degenerate": False,
            "degenerate_gap_items": 0,
            "note": "no items",
        }
    if not baseline:
        return {
            "n_items": len(items),
            "n_used": 0,
            "n_skipped": len(items),
            "n_baseline_units": 0,
            "min_gap": float(min_gap),
            "sufficiency_min_items": int(min_items),
            "sufficiency_underpowered": True,
            "cluster_recovery": bootstrap_ci([], seed=seed + 11),
            "random_recovery": bootstrap_ci([], seed=seed + 12),
            "random_recovery_per_item": bootstrap_ci([], seed=seed + 13),
            "paired_gap": bootstrap_ci([], seed=seed + 14),
            "n_random_sets": 0,
            "sufficiency_beats_random": False,
            "sufficiency_degenerate": False,
            "degenerate_gap_items": 0,
            "note": "no baseline units",
        }
    names_all = [unit.name for unit in baseline]
    name_set = set(names_all)
    cluster = [name for name in cluster_names if name in name_set]
    rng = random.Random(int(seed))
    random_sets = _matched_random_unit_sets(
        cluster,
        baseline,
        rng,
        n_random_sets,
        exclude=exclude_units,
    )
    if caches is not None:
        available = getattr(caches[0], "corrupt_acts", {}) if caches else {}
        if not name_set <= set(available):
            caches = None
    if caches is None:
        from tardigrad.circuits.patch_cache import warm_item_patch_caches

        caches = warm_item_patch_caches(
            model,
            items,
            baseline,
            ledger,
            neuron_group_size=neuron_group_size,
            progress=progress,
            progress_every=progress_every,
        )
    gap_floor = max(1e-9, abs(float(min_gap)))
    cluster_recoveries: list[float] = []
    random_recoveries: list[list[float]] = []
    clean_scores: list[float] = []
    corrupt_scores: list[float] = []
    skipped = 0
    degenerate_gaps = 0
    heartbeat = max(1, int(progress_every))
    for index, (item, cache) in enumerate(zip(items, caches)):
        clean = float(cache.baseline)
        clean_acts = cache.clean_acts
        corrupt_acts = cache.corrupt_acts
        corrupt_patches = {name: corrupt_acts[name] for name in names_all if name in corrupt_acts}
        if not corrupt_patches:
            skipped += 1
            continue
        with torch.inference_mode():
            with patch_many(model, corrupt_patches, baseline, neuron_group_size=neuron_group_size):
                all_corrupt = float(sequence_score(model, item.input_ids, _score_start(item), ledger).detach())
        gap = clean - all_corrupt
        if abs(gap) < gap_floor:
            degenerate_gaps += 1
            skipped += 1
            continue
        cluster_recoveries.append(
            _restored_recovery(
                model,
                item,
                baseline,
                corrupt_patches,
                clean_acts,
                cluster,
                ledger,
                neuron_group_size=neuron_group_size,
                all_corrupt=all_corrupt,
                gap=gap,
            )
        )
        item_random: list[float] = []
        for restore_names in random_sets:
            item_random.append(
                _restored_recovery(
                    model,
                    item,
                    baseline,
                    corrupt_patches,
                    clean_acts,
                    restore_names,
                    ledger,
                    neuron_group_size=neuron_group_size,
                    all_corrupt=all_corrupt,
                    gap=gap,
                )
            )
        random_recoveries.append(item_random)
        clean_scores.append(clean)
        corrupt_scores.append(all_corrupt)
        if progress is not None and index % heartbeat == 0:
            progress(
                "label_free_sufficiency",
                item=index + 1,
                n_items=len(items),
                n_used=len(cluster_recoveries),
                n_skipped=skipped,
            )
    random_pooled = [value for row in random_recoveries for value in row]
    random_item_mean = [sum(row) / len(row) for row in random_recoveries if row]
    paired = [
        cluster_value - random_value
        for cluster_value, random_value in zip(cluster_recoveries, random_item_mean, strict=False)
    ]
    cluster_ci = bootstrap_ci(cluster_recoveries, seed=seed + 11)
    random_ci = bootstrap_ci(random_pooled, seed=seed + 12)
    degenerate = bool(float(cluster_ci["mean"]) > 0.9 and float(random_ci["mean"]) > 0.9 and cluster_recoveries)
    underpowered = bool(int(min_items) > 0 and len(cluster_recoveries) < int(min_items))
    if degenerate:
        message = (
            "structure_sufficiency is degenerate: cluster mean "
            f"{float(cluster_ci['mean']):.3f} and random mean {float(random_ci['mean']):.3f} are both > 0.9"
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        if progress is not None:
            progress(
                "label_free_sufficiency_degenerate",
                cluster_mean=round(float(cluster_ci["mean"]), 4),
                random_mean=round(float(random_ci["mean"]), 4),
            )
    return {
        "n_items": len(items),
        "n_used": len(cluster_recoveries),
        "n_skipped": int(skipped),
        "n_baseline_units": len(baseline),
        "min_gap": float(min_gap),
        "sufficiency_min_items": int(min_items),
        "sufficiency_underpowered": underpowered,
        "cluster_recovery": cluster_ci,
        "random_recovery": random_ci,
        "random_recovery_per_item": bootstrap_ci(random_item_mean, seed=seed + 13),
        "paired_gap": bootstrap_ci(paired, seed=seed + 14),
        "n_random_sets": len(random_sets),
        "random_set_sizes": [len(names) for names in random_sets],
        "cluster_units": cluster,
        "n_cluster_units": len(cluster),
        "clean_mean": float(sum(clean_scores) / len(clean_scores)) if clean_scores else 0.0,
        "all_corrupt_mean": float(sum(corrupt_scores) / len(corrupt_scores)) if corrupt_scores else 0.0,
        "sufficiency_beats_random": bool(cluster_ci["mean"] > random_ci["hi"]),
        "sufficiency_degenerate": degenerate,
        "degenerate_gap_items": int(degenerate_gaps),
        "note": "recovery is raw (unclipped); empty restore set -> 0.0, all units -> ~1.0",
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
