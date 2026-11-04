"""Proof battery: necessity, sufficiency, specificity, causal swap."""

from __future__ import annotations

from torch import nn

from tardigrad.circuits.discovery import _random_control, _units_by_name
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patching import default_units, patch_recovery_fraction, unit_mean_ablation_effect
from tardigrad.circuits.replacement import matched_random_structure
from tardigrad.circuits.structures import CircuitStructure, parse_structure
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL


def _structure_names(structure: CircuitStructure) -> list[str]:
    if structure.kind == "component_set":
        return list(structure.components)
    if structure.kind == "neuron_mask":
        from tardigrad.circuits.masks import masked_unit_names

        return masked_unit_names(structure) or list(structure.mask.keys())
    if structure.kind == "low_rank_subspace":
        layers = structure.subspace.get("layers") or []
        return [f"L{layer}.MLP" for layer in layers[: max(1, structure.budget)]]
    from tardigrad.circuits.edges import endpoint_names

    return endpoint_names(structure)


def _mean_ablation_drop(
    model: nn.Module,
    items: list[TokenBatch],
    units,
    names: list[str],
    ledger: PassLedger,
) -> list[float]:
    circuit_units = _units_by_name(units, names)
    drops: list[float] = []
    for item in items:
        total = 0.0
        for unit in circuit_units:
            total += unit_mean_ablation_effect(model, item, unit, units, ledger)
        drops.append(float(total))
    return drops


def _necessity(
    model: nn.Module,
    target_items: list[TokenBatch],
    off_items: list[TokenBatch],
    units,
    names: list[str],
    random_names: list[str],
    ledger: PassLedger,
    *,
    seed: int,
) -> dict:
    target_circuit = _mean_ablation_drop(model, target_items, units, names, ledger)
    target_random = _mean_ablation_drop(model, target_items, units, random_names, ledger)
    off_circuit = _mean_ablation_drop(model, off_items, units, names, ledger)
    off_random = _mean_ablation_drop(model, off_items, units, random_names, ledger)
    return {
        "target_circuit": bootstrap_ci(target_circuit, seed=seed),
        "target_random": bootstrap_ci(target_random, seed=seed + 1),
        "off_target_circuit": bootstrap_ci(off_circuit, seed=seed + 2),
        "off_target_random": bootstrap_ci(off_random, seed=seed + 3),
        "necessity_gap": bootstrap_ci(
            [c - r for c, r in zip(target_circuit, target_random, strict=False)],
            seed=seed + 4,
        ),
        "specificity_gap": bootstrap_ci(
            [c - o for c, o in zip(target_circuit, off_circuit, strict=False)],
            seed=seed + 5,
        ),
    }


def _sufficiency(
    model: nn.Module,
    items: list[TokenBatch],
    units,
    names: list[str],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    seed: int,
) -> dict:
    recoveries: list[float] = []
    fixed = 0
    circuit_units = _units_by_name(units, names)
    for item in items:
        stats = patch_recovery_fraction(model, item, circuit_units, ledger, neuron_group_size=neuron_group_size)
        recovery = float(stats.get("recovery_full") or 0.0)
        recoveries.append(recovery)
        if recovery >= 0.5 and not stats.get("degenerate_gap"):
            fixed += 1
    return {
        "recovery": bootstrap_ci(recoveries, seed=seed),
        "fraction_fixed": float(fixed / len(items)) if items else 0.0,
        "n": len(items),
    }


def _specificity_surfaces(
    model: nn.Module,
    batches_by_skill: dict[str, list[TokenBatch]],
    names: list[str],
    units,
    ledger: PassLedger,
) -> dict:
    by_surface: dict[str, dict] = {}
    for skill, rows in batches_by_skill.items():
        if skill == OFF_TARGET_SKILL:
            continue
        surface = skill.rsplit("_", 1)[-1]
        val_rows = [row for row in rows if row.split == "val"]
        if not val_rows:
            continue
        drops = _mean_ablation_drop(model, val_rows, units, names, ledger)
        by_surface[surface] = bootstrap_ci(drops, seed=hash(skill) % 10_000)
    return by_surface


def circuit_overlap(names_a: list[str], names_b: list[str]) -> float:
    a, b = set(names_a), set(names_b)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_proof_battery(
    model: nn.Module,
    circuit_report: dict,
    batches: dict[str, list[TokenBatch]],
    ledger: PassLedger,
    *,
    seed: int = 0,
    neuron_group_size: int = 0,
    component_rows: list[dict] | None = None,
    peer_circuit_names: dict[str, list[str]] | None = None,
    causal_swap: dict | None = None,
    tokenizer=None,
    examples: dict | None = None,
    max_length: int | None = None,
    focus_primitive: str | None = None,
) -> dict:
    """Run necessity, sufficiency, specificity, and optional causal-swap proof."""
    if tokenizer is not None and examples is not None and max_length and focus_primitive:
        from tardigrad.primitives.tokenize import expand_batches_for_step_targets

        batches = expand_batches_for_step_targets(
            batches,
            examples,
            tokenizer,
            focus_primitive=str(focus_primitive),
            max_length=int(max_length),
        )
    structure = parse_structure(circuit_report)
    units = default_units(model, {"neuron_group_size": neuron_group_size, "unit_kinds": ["head", "mlp"]})
    names = _structure_names(structure)
    rows = list(component_rows or circuit_report.get("components") or [])
    if structure.kind == "component_set" and not names and rows:
        from tardigrad.circuits.discovery import select_circuit

        names = select_circuit(rows, budget=int(circuit_report.get("circuit_size") or 8), seed=seed)
    random_names = _random_control(rows, names, seed=seed + 9) if rows else names
    if not random_names and names:
        random_structure = matched_random_structure(structure, rows, seed=seed + 10)
        random_names = _structure_names(random_structure)
    target_items = []
    off_items = list(batches.get(OFF_TARGET_SKILL, []))
    for skill, rows in batches.items():
        if skill == OFF_TARGET_SKILL:
            continue
        target_items.extend(row for row in rows if row.split == "val")
    necessity = _necessity(model, target_items, off_items, units, names, random_names, ledger, seed=seed)
    sufficiency = _sufficiency(
        model,
        target_items,
        units,
        names,
        ledger,
        neuron_group_size=neuron_group_size,
        seed=seed + 20,
    )
    surfaces = _specificity_surfaces(model, batches, names, units, ledger)
    overlap = {}
    if peer_circuit_names:
        for peer_id, peer_names in peer_circuit_names.items():
            overlap[peer_id] = circuit_overlap(names, peer_names)
    return {
        "structure": structure.to_dict(),
        "circuit_names": names,
        "random_names": random_names,
        "necessity": necessity,
        "sufficiency": sufficiency,
        "specificity": {"by_surface": surfaces, "peer_overlap": overlap},
        "causal_swap": causal_swap or {},
    }
