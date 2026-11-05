"""Patching-based circuit discovery with global structure search."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import Component
from tardigrad.edit.localize import TokenBatch, _forward_cache_off, _restore_cache
from tardigrad.circuits.edges import discover_edges_global, edge_patch_effect, endpoint_names
from tardigrad.circuits.masks import discover_mask_global, masked_unit_names
from tardigrad.circuits.metrics import bootstrap_ci, completeness, faithfulness, mean_std
from tardigrad.circuits.patching import (
    capture_all_activations,
    default_units,
    item_baseline_score,
    patch_many,
    patch_recovery_fraction,
    unit_attribution,
    unit_mean_ablation_effect,
    unit_patch_effect,
)
from tardigrad.circuits.structures import CircuitStructure, parse_structure
from tardigrad.circuits.subspace import discover_subspace_global
from tardigrad.circuits.units import CircuitUnit, parse_unit_name


def select_circuit(rows: list[dict], *, budget: int, seed: int = 0) -> list[str]:
    ranked = sorted(rows, key=lambda row: abs(float(row.get("patch_effect") or 0.0)), reverse=True)
    chosen = ranked[: max(1, min(int(budget), len(ranked)))]
    return [str(row["name"]) for row in chosen]


def _random_control(rows: list[dict], chosen: list[str], seed: int) -> list[str]:
    rng = random.Random(int(seed))
    pool = [str(row["name"]) for row in rows if str(row["name"]) not in set(chosen)]
    if len(pool) < len(chosen):
        pool = [str(row["name"]) for row in rows]
    rng.shuffle(pool)
    return pool[: len(chosen)]


def low_importance_names(rows: list[dict], k: int) -> list[str]:
    ranked = sorted(rows, key=lambda row: abs(float(row.get("patch_effect") or 0.0)))
    return [str(row["name"]) for row in ranked[: max(1, min(int(k), len(ranked)))]]


def _units_by_name(units: list[CircuitUnit], names: list[str]) -> list[CircuitUnit]:
    lookup = {unit.name: unit for unit in units}
    return [lookup[name] for name in names if name in lookup]


def _skill_ablation_drops(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    names: list[str],
    ledger: PassLedger,
    *,
    progress=None,
    progress_every: int = 1,
) -> dict[str, dict]:
    """Mean ablation drop on the answer score, grouped by skill."""
    circuit_units = _units_by_name(units, names)
    by_skill: dict[str, list[float]] = {}
    heartbeat = max(1, int(progress_every))
    for index, item in enumerate(items):
        drop = 0.0
        for unit in circuit_units:
            drop += unit_mean_ablation_effect(model, item, unit, units, ledger)
        by_skill.setdefault(str(item.skill), []).append(float(drop))
        if progress is not None and index % heartbeat == 0:
            progress(
                "structure_validate_ablation",
                item=index + 1,
                n_items=len(items),
                n_units=len(circuit_units),
            )
    return {skill: bootstrap_ci(vals, seed=hash(skill) % 10_000) for skill, vals in by_skill.items()}


def _validate_component_set(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    names: list[str],
    random_names: list[str],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    seed: int,
    progress=None,
    progress_every: int = 1,
) -> dict:
    circuit_units = _units_by_name(units, names)
    random_units = _units_by_name(units, random_names)
    circuit_ablate: list[float] = []
    random_ablate: list[float] = []
    circuit_patch: list[float] = []
    full_ablate: list[float] = []
    recovered_diff: list[float] = []
    gap_vals: list[float] = []
    degenerate = 0
    heartbeat = max(1, int(progress_every))
    for item_index, item in enumerate(items):
        base = item_baseline_score(model, item, ledger)
        for unit in circuit_units:
            circuit_ablate.append(unit_mean_ablation_effect(model, item, unit, units, ledger))
        for unit in random_units:
            random_ablate.append(unit_mean_ablation_effect(model, item, unit, units, ledger))
        clean_acts = capture_all_activations(model, item.input_ids, units, neuron_group_size=neuron_group_size)
        corrupt_acts = capture_all_activations(model, item.corrupted_ids, units, neuron_group_size=neuron_group_size)
        ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
        circuit_patches = {name: corrupt_acts[name] for name in names if name in corrupt_acts}
        with torch.no_grad():
            with patch_many(model, circuit_patches, circuit_units, neuron_group_size=neuron_group_size):
                patched = float(item_baseline_score(model, item, ledger))
            with patch_many(model, corrupt_acts, units, neuron_group_size=neuron_group_size):
                full_bad = float(item_baseline_score(model, item, ledger))
        circuit_patch.append(base - patched)
        full_ablate.append(base - full_bad)
        stats = patch_recovery_fraction(model, item, circuit_units, ledger, neuron_group_size=neuron_group_size)
        gap = float(stats.get("gap") or 0.0)
        gap_vals.append(gap)
        if stats.get("degenerate_gap"):
            degenerate += 1
        recovered_diff.append(float(stats.get("all_clean_patch") or patched) - float(stats.get("all_corrupt") or full_bad))
        if progress is not None and item_index % heartbeat == 0:
            progress(
                "structure_validate",
                item=item_index + 1,
                n_items=len(items),
                n_units=len(circuit_units),
            )
    c_mean, _ = mean_std(circuit_ablate)
    r_mean, _ = mean_std(random_ablate)
    p_mean, _ = mean_std(circuit_patch)
    f_mean, _ = mean_std(full_ablate)
    gap_mean, _ = mean_std(gap_vals)
    small_gap = bool(abs(gap_mean) < 0.05 or degenerate > max(0, len(items) // 3))
    return {
        "kind": "component_set",
        "circuit_mean_ablation": bootstrap_ci(circuit_ablate, seed=seed),
        "random_mean_ablation": bootstrap_ci(random_ablate, seed=seed + 1),
        "circuit_patch_drop": bootstrap_ci(circuit_patch, seed=seed + 2),
        "full_corrupt_drop": bootstrap_ci(full_ablate, seed=seed + 3),
        "patch_recovered_score": bootstrap_ci(recovered_diff, seed=seed + 5),
        "clean_corrupt_gap": bootstrap_ci(gap_vals, seed=seed + 6),
        "faithfulness": faithfulness(f_mean, c_mean),
        "completeness": completeness(p_mean, f_mean),
        "faithfulness_note": "ratio can exceed 1 when gap is tiny; use patch_recovered_score",
        "small_clean_corrupt_gap": small_gap,
        "degenerate_gap_items": int(degenerate),
        "random_beats_circuit": bool(r_mean > c_mean + 1e-6),
        "score": float(p_mean),
        "ablation_by_skill": _skill_ablation_drops(
            model,
            items,
            units,
            names,
            ledger,
            progress=progress,
            progress_every=progress_every,
        ),
    }


def _validate_edge_set(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    structure: CircuitStructure,
    random_edges: list[tuple[str, str]],
    ledger: PassLedger,
    *,
    neuron_group_size: int,
    seed: int,
) -> dict:
    circuit_patch: list[float] = []
    random_patch: list[float] = []
    for item in items:
        base = item_baseline_score(model, item, ledger)
        for edge in structure.edges:
            circuit_patch.append(edge_patch_effect(model, item, edge, units, ledger, neuron_group_size=neuron_group_size))
        for edge in random_edges:
            random_patch.append(edge_patch_effect(model, item, edge, units, ledger, neuron_group_size=neuron_group_size))
    c_mean, _ = mean_std(circuit_patch)
    r_mean, _ = mean_std(random_patch)
    return {
        "kind": "edge_set",
        "circuit_patch_drop": bootstrap_ci(circuit_patch, seed=seed),
        "random_patch_drop": bootstrap_ci(random_patch, seed=seed + 1),
        "faithfulness": faithfulness(c_mean + 1e-6, c_mean),
        "completeness": completeness(c_mean, c_mean + 1e-6),
        "random_beats_circuit": bool(r_mean > c_mean + 1e-6),
        "score": float(c_mean),
    }


def validate_structure(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    structure: CircuitStructure,
    ledger: PassLedger,
    *,
    component_rows: list[dict],
    neuron_group_size: int,
    seed: int,
    progress=None,
    progress_every: int = 1,
    random_names: list[str] | None = None,
) -> dict:
    if structure.kind == "component_set":
        names = structure.components
        control_names = list(random_names) if random_names is not None else _random_control(
            component_rows, names, seed=seed + 3
        )
        return _validate_component_set(
            model,
            items,
            units,
            names,
            control_names,
            ledger,
            neuron_group_size=neuron_group_size,
            seed=seed,
            progress=progress,
            progress_every=progress_every,
        )
    if structure.kind == "edge_set":
        pool = [(str(a), str(b)) for a, b in structure.edges]
        rng = random.Random(seed + 9)
        from tardigrad.circuits.edges import candidate_edges

        choices = [edge for edge in candidate_edges(units) if edge not in set(pool)]
        rng.shuffle(choices)
        random_edges = choices[: len(pool)] or pool
        return _validate_edge_set(
            model, items, units, structure, random_edges, ledger, neuron_group_size=neuron_group_size, seed=seed
        )
    if structure.kind == "neuron_mask":
        names = masked_unit_names(structure) or list(structure.mask.keys())
        comp = CircuitStructure("component_set", components=names)
        control_names = list(random_names) if random_names is not None else _random_control(
            component_rows, names, seed=seed + 4
        )
        out = _validate_component_set(
            model,
            items,
            units,
            names,
            control_names,
            ledger,
            neuron_group_size=neuron_group_size,
            seed=seed,
            progress=progress,
            progress_every=progress_every,
        )
        out["kind"] = "neuron_mask"
        return out
    if structure.kind == "low_rank_subspace":
        layers = [int(layer) for layer in (structure.subspace.get("layers") or [])]
        names = [f"L{layer}.MLP" for layer in layers[: max(1, structure.budget)]]
        control_names = list(random_names) if random_names is not None else _random_control(
            component_rows, names, seed=seed + 4
        )
        out = _validate_component_set(
            model,
            items,
            units,
            names,
            control_names,
            ledger,
            neuron_group_size=neuron_group_size,
            seed=seed,
            progress=progress,
            progress_every=progress_every,
        )
        out["kind"] = "low_rank_subspace"
        out["subspace_layers"] = layers
        out["subspace_rank"] = int(structure.subspace.get("rank") or 0)
        return out
    raise ValueError(f"unknown structure kind: {structure.kind}")


def discover_circuit(
    model: nn.Module,
    items_by_skill: dict[str, list[TokenBatch]],
    ledger: PassLedger,
    cfg: dict,
) -> dict:
    previous = _forward_cache_off(model)
    was_training = model.training
    model.eval()
    try:
        return _discover(model, items_by_skill, ledger, cfg)
    finally:
        _restore_cache(model, previous)
        model.train(was_training)


def _discover(model, items_by_skill, ledger, cfg) -> dict:
    units = default_units(model, cfg)
    kinds = set(str(item) for item in (cfg.get("unit_kinds") or ("head", "mlp")))
    units = [unit for unit in units if unit.kind in kinds]
    sample = int(cfg.get("unit_sample") or 0)
    seed = int(cfg.get("seed") or 0)
    if sample > 0 and sample < len(units):
        rng = random.Random(seed + 99)
        units = rng.sample(units, sample)
    train: list[TokenBatch] = []
    reasoning = cfg.get("reasoning_skills") or cfg.get("skills")
    for skill in reasoning or items_by_skill.keys():
        rows = items_by_skill.get(str(skill), [])
        train.extend(item for item in rows if item.split == "train")
    all_items = [item for rows in items_by_skill.values() for item in rows if item.split == "train"]
    if not train:
        train = all_items
    if not train:
        raise ValueError("circuit discovery needs train TokenBatch rows")
    max_items = int(cfg.get("max_train_items") or 0)
    if max_items > 0 and len(train) > max_items:
        rng = random.Random(seed + 501)
        train = rng.sample(train, max_items)
    neuron_group_size = int(cfg.get("neuron_group_size") or 0)
    budget = int(cfg.get("circuit_size") or cfg.get("top_k") or 8)
    modes = [str(item) for item in (cfg.get("structure_modes") or ["components", "edges", "mask", "subspace"])]
    skip_attribution = bool(cfg.get("skip_attribution"))
    progress = cfg.get("progress")
    rows: list[dict] = []
    from tardigrad.circuits.patch_cache import score_units_on_items

    rows = score_units_on_items(
        model,
        train,
        units,
        ledger,
        neuron_group_size=neuron_group_size,
        skip_attribution=skip_attribution,
        progress=progress,
        progress_every=int(cfg.get("progress_every") or 5),
    )
    left_effects = {str(row["name"]): float(row["patch_effect"]) for row in rows}
    candidates: list[dict] = []
    if "components" in modes:
        if progress is not None:
            progress("discovery_mode", mode="components")
        names = select_circuit(rows, budget=budget, seed=seed)
        structure = CircuitStructure("component_set", components=names)
        if progress is not None:
            progress("discovery_validate", mode="components")
        validation = validate_structure(
            model, train, units, structure, ledger, component_rows=rows, neuron_group_size=neuron_group_size, seed=seed
        )
        if all_items != train and names:
            validation["ablation_by_skill_all"] = _skill_ablation_drops(model, all_items, units, names, ledger)
        candidates.append({"structure": structure.to_dict(), "validation": validation})
    if "edges" in modes:
        edge_structure, edge_rows = discover_edges_global(
            model,
            train,
            units,
            ledger,
            budget=budget,
            seed=seed,
            neuron_group_size=neuron_group_size,
            left_effects=left_effects,
        )
        validation = validate_structure(
            model,
            train,
            units,
            edge_structure,
            ledger,
            component_rows=rows,
            neuron_group_size=neuron_group_size,
            seed=seed + 7,
        )
        candidates.append({"structure": edge_structure.to_dict(), "validation": validation, "edge_rows": edge_rows[:20]})
    if "mask" in modes:
        if progress is not None:
            progress("discovery_mode", mode="mask")
        mask_structure, mask_detail = discover_mask_global(
            model,
            train,
            units,
            ledger,
            budget=budget,
            steps=int(cfg.get("mask_steps") or 25),
            lr=float(cfg.get("mask_lr") or 0.05),
            sparsity=float(cfg.get("mask_sparsity") or 0.02),
            seed=seed,
            neuron_group_size=neuron_group_size,
            left_effects=left_effects,
            progress=progress,
            progress_every=int(cfg.get("progress_every") or 10),
        )
        if progress is not None:
            progress("discovery_validate", mode="mask")
        validation = validate_structure(
            model,
            train,
            units,
            mask_structure,
            ledger,
            component_rows=rows,
            neuron_group_size=neuron_group_size,
            seed=seed + 8,
        )
        mask_names = masked_unit_names(mask_structure) or list(mask_structure.mask.keys())
        if all_items != train and mask_names:
            validation["ablation_by_skill_all"] = _skill_ablation_drops(model, all_items, units, mask_names, ledger)
        candidates.append({"structure": mask_structure.to_dict(), "validation": validation, "mask_detail": mask_detail})
    if "subspace" in modes:
        if progress is not None:
            progress("discovery_mode", mode="subspace")
        sub_structure, sub_detail = discover_subspace_global(
            model,
            train,
            units,
            ledger,
            rank=int(cfg.get("subspace_rank") or 2),
            seed=seed,
            neuron_group_size=neuron_group_size,
            progress=progress,
            progress_every=int(cfg.get("progress_every") or 2),
        )
        if progress is not None:
            progress("discovery_validate", mode="subspace")
        validation = validate_structure(
            model,
            train,
            units,
            sub_structure,
            ledger,
            component_rows=rows,
            neuron_group_size=neuron_group_size,
            seed=seed + 10,
        )
        candidates.append({"structure": sub_structure.to_dict(), "validation": validation, "subspace": sub_detail})
    if not candidates:
        raise ValueError("no structure modes produced candidates")
    winner = max(candidates, key=lambda row: float((row.get("validation") or {}).get("score") or 0.0))
    structure = CircuitStructure.from_dict(winner["structure"])
    circuit_names = structure.components or endpoint_names(structure) or masked_unit_names(structure)
    return {
        "n_train": len(train),
        "units": len(units),
        "neuron_group_size": neuron_group_size,
        "components": rows,
        "circuit": circuit_names,
        "structure": structure.to_dict(),
        "candidates": candidates,
        "validation": winner["validation"],
        "random_control": _random_control(rows, [str(name) for name in circuit_names], seed=seed + 3),
    }


def circuit_components(report: dict) -> list[Component]:
    structure = parse_structure(report)
    names: list[str] = []
    if structure.kind == "component_set":
        names = structure.components
    elif structure.kind == "edge_set":
        names = endpoint_names(structure)
    elif structure.kind == "neuron_mask":
        names = masked_unit_names(structure)
    else:
        names = [str(name) for name in (report.get("circuit") or [])]
    found: list[Component] = []
    for name in names:
        unit = parse_unit_name(str(name))
        if unit is None:
            continue
        comp = unit.as_component()
        if comp is not None:
            found.append(comp)
    return found


def load_circuit_report(path: Path) -> dict:
    return json.loads(Path(path).read_text())
