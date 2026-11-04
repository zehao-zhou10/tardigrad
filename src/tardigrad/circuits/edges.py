"""Cross-layer edge and path patching with global edge selection."""

from __future__ import annotations

import random

import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch, sequence_score
from tardigrad.circuits.patching import capture_all_activations, item_baseline_score, patch_many
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.circuits.units import CircuitUnit


def candidate_edges(units: list[CircuitUnit], *, max_layer_gap: int = 99) -> list[tuple[str, str]]:
    """Directed edges from an earlier layer to a later layer (global, not per-layer greedy)."""
    names = [unit.name for unit in units if unit.kind in ("head", "mlp", "mlp_group")]
    by_name = {unit.name: unit for unit in units}
    found: list[tuple[str, str]] = []
    for left in names:
        for right in names:
            if left == right:
                continue
            src = by_name[left]
            dst = by_name[right]
            if int(dst.layer) <= int(src.layer):
                continue
            if int(dst.layer) - int(src.layer) > int(max_layer_gap):
                continue
            found.append((left, right))
    return found


def edge_patch_effect(
    model: nn.Module,
    item: TokenBatch,
    edge: tuple[str, str],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
) -> float:
    """Path-style patch: corrupt both endpoints on the clean run."""
    baseline = item_baseline_score(model, item, ledger)
    clean_acts = capture_all_activations(model, item.input_ids, units, neuron_group_size=neuron_group_size)
    corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
    ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
    left, right = edge
    lookup = {unit.name: unit for unit in units}
    patch_units_list = [lookup[name] for name in (left, right) if name in lookup]
    patches = {}
    for name in (left, right):
        if name in corrupt_acts:
            patches[name] = corrupt_acts[name]
    if len(patches) < 2:
        return 0.0
    with torch.no_grad():
        with patch_many(model, patches, patch_units_list, neuron_group_size=neuron_group_size):
            patched = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
    return baseline - patched


def edge_attribution_approx(
    left_effect: float,
    right_effect: float,
    cross_effect: float,
) -> float:
    """Cheap attribution: interaction beyond single-node effects."""
    return float(cross_effect - left_effect - right_effect)


def discover_edges_global(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    budget: int,
    seed: int,
    neuron_group_size: int,
    left_effects: dict[str, float] | None = None,
) -> tuple[CircuitStructure, list[dict]]:
    """Rank all cross-layer edges jointly, then take the top ``budget``."""
    pool = candidate_edges(units)
    rows: list[dict] = []
    for left, right in pool:
        effects: list[float] = []
        cross_vals: list[float] = []
        for item in items:
            cross = edge_patch_effect(model, item, (left, right), units, ledger, neuron_group_size=neuron_group_size)
            effects.append(cross)
            if left_effects is not None:
                l_eff = float(left_effects.get(left, 0.0))
                r_eff = float(left_effects.get(right, 0.0))
                cross_vals.append(edge_attribution_approx(l_eff, r_eff, cross))
        mean_cross = sum(effects) / max(1, len(effects))
        attr = sum(cross_vals) / max(1, len(cross_vals)) if cross_vals else mean_cross
        rows.append(
            {
                "edge": [left, right],
                "patch_effect": mean_cross,
                "attribution": attr,
            }
        )
    rows.sort(key=lambda row: abs(float(row["patch_effect"])), reverse=True)
    chosen = rows[: max(1, min(int(budget), len(rows)))]
    edges = [(str(row["edge"][0]), str(row["edge"][1])) for row in chosen]
    rng = random.Random(int(seed))
    free = [tuple(row["edge"]) for row in rows if tuple(row["edge"]) not in set(edges)]
    rng.shuffle(free)
    return (
        CircuitStructure("edge_set", edges=edges, meta={"n_candidates": len(pool)}),
        rows,
    )


def endpoint_names(structure: CircuitStructure) -> list[str]:
    names: list[str] = []
    for left, right in structure.edges:
        names.append(left)
        names.append(right)
    return sorted(set(names))
