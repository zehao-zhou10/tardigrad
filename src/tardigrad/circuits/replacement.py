"""Re-initialize and train discovered circuits while freezing the rest."""

from __future__ import annotations

import random

import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import model_dims, snapshot_state, restore_state
from tardigrad.edit.data import assert_allowed_split
from tardigrad.edit.guard import regression_guard, tradeoff_guard
from tardigrad.edit.heal import mix_batches
from tardigrad.edit.targeted import TrainTarget, normalize_target, train_selected, trainable_numel
from tardigrad.circuits.discovery import low_importance_names, select_circuit
from tardigrad.circuits.edges import endpoint_names
from tardigrad.circuits.masks import masked_unit_names
from tardigrad.circuits.structures import CircuitStructure, parse_structure
from tardigrad.circuits.subspace import (
    SubspaceAdapter,
    install_subspace_hooks,
    random_subspace_like,
    reinit_subspace,
    subspace_trainable_numel,
    train_subspace,
)
from tardigrad.circuits.units import parse_unit_name


FORBIDDEN_SUFFIXES = ("embed_tokens.weight", "lm_head.weight")


def components_to_targets(names: list[str]) -> list[TrainTarget]:
    found: list[TrainTarget] = []
    for name in names:
        unit = parse_unit_name(str(name))
        if unit is None:
            continue
        comp = unit.as_component()
        if comp is None:
            continue
        found.append(TrainTarget(comp))
    return found


def structure_train_names(structure: CircuitStructure) -> list[str]:
    if structure.kind == "component_set":
        return list(structure.components)
    if structure.kind == "edge_set":
        return endpoint_names(structure)
    if structure.kind == "neuron_mask":
        return masked_unit_names(structure) or list(structure.mask.keys())
    return []


def matched_random_structure(structure: CircuitStructure, pool_rows: list[dict], seed: int) -> CircuitStructure:
    rng = random.Random(int(seed))
    budget = max(1, structure.budget)
    if structure.kind == "component_set":
        pool = [str(row["name"]) for row in pool_rows]
        rng.shuffle(pool)
        return CircuitStructure("component_set", components=pool[:budget])
    if structure.kind == "edge_set":
        from tardigrad.circuits.edges import candidate_edges
        from tardigrad.circuits.units import parse_unit_name as _parse

        units = []
        for row in pool_rows:
            unit = _parse(str(row["name"]))
            if unit is not None:
                units.append(unit)
        edges = candidate_edges(units)
        rng.shuffle(edges)
        return CircuitStructure("edge_set", edges=edges[:budget])
    if structure.kind == "neuron_mask":
        pool = [str(row["name"]) for row in pool_rows]
        rng.shuffle(pool)
        return CircuitStructure("neuron_mask", mask={name: 1.0 for name in pool[:budget]})
    if structure.kind == "low_rank_subspace":
        hidden = 0
        directions = structure.subspace.get("directions") or {}
        if directions:
            first = next(iter(directions.values()))
            hidden = len(first[0]) if first else 8
        return CircuitStructure(
            "low_rank_subspace",
            subspace=random_subspace_like(structure.subspace, seed=seed, hidden=hidden),
        )
    return structure


def reinitialize_targets(
    model: nn.Module,
    targets: list[TrainTarget],
    *,
    mode: str = "random",
    seed: int = 0,
    scale: float = 0.01,
) -> dict:
    from tardigrad.edit.targeted import slice_plan

    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    mode_name = str(mode or "random")
    plan = slice_plan(model, [normalize_target(item) for item in targets])
    touched: list[str] = []
    with torch.no_grad():
        for name, spec in plan.items():
            if any(name.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
                continue
            param = dict(model.named_parameters())[name]
            if mode_name == "keep":
                continue
            if spec["slices"] is None:
                if mode_name == "zero":
                    param.zero_()
                elif mode_name == "scaled":
                    param.mul_(float(scale))
                else:
                    fresh = torch.empty_like(param)
                    if param.dim() >= 2:
                        torch.nn.init.kaiming_uniform_(fresh, a=5**0.5, generator=rng)
                    else:
                        fresh.normal_(0.0, 0.02, generator=rng)
                    param.copy_(fresh)
                touched.append(name)
                continue
            slices = spec["slices"]
            axis = int(spec["axis"])
            for start, end in slices:
                if axis == 0:
                    block = param[start:end]
                else:
                    block = param[:, start:end]
                if mode_name == "zero":
                    block.zero_()
                elif mode_name == "scaled":
                    block.mul_(float(scale))
                else:
                    fresh = torch.empty_like(block)
                    if block.dim() >= 2:
                        torch.nn.init.kaiming_uniform_(fresh, a=5**0.5, generator=rng)
                    else:
                        fresh.normal_(0.0, 0.02, generator=rng)
                    block.copy_(fresh)
            touched.append(name)
    return {"mode": mode_name, "parameters": sorted(set(touched))}


def _copy_scores(score_fn):
    if score_fn is None:
        return None
    scored = score_fn()
    return {str(key): [float(value) for value in values] for key, values in scored.items()}


def _train_component_arm(
    model: nn.Module,
    base: dict,
    names: list[str],
    mixed: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    optimizer: str,
    init_mode: str,
    reinit: bool,
    seed: int,
    score_fn,
) -> dict:
    targets = components_to_targets(names)
    if not targets:
        return {"changed": False, "reason": "no component targets", "losses": []}
    restore_state(model, base)
    if reinit and str(init_mode) != "keep":
        reinitialize_targets(model, targets, mode=str(init_mode), seed=seed)
    detail = train_selected(model, mixed, targets, ledger, steps=int(steps), lr=float(lr), optimizer=str(optimizer))
    scores = None
    if score_fn is not None:
        was = model.training
        model.eval()
        try:
            scores = _copy_scores(score_fn)
        finally:
            model.train(was)
    return {"detail": detail, "scores": scores, "state": snapshot_state(model), "losses": detail["losses"]}


def _train_subspace_arm(
    model: nn.Module,
    base: dict,
    structure: CircuitStructure,
    mixed: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    optimizer: str,
    init_mode: str,
    reinit: bool,
    seed: int,
    score_fn,
    reinit_directions: bool = False,
) -> dict:
    """Train only low-rank subspace coefficients (directions fixed unless reinit_directions)."""
    subspace = dict(structure.subspace)
    if not subspace.get("directions"):
        return {"changed": False, "reason": "empty subspace", "losses": []}
    restore_state(model, base)
    before = snapshot_state(model)
    adapter = SubspaceAdapter(subspace)
    if reinit and str(init_mode) != "keep":
        reinit_subspace(
            adapter,
            mode=str(init_mode),
            seed=seed,
            reinit_directions=bool(reinit_directions),
        )
    losses = train_subspace(
        model,
        adapter,
        mixed,
        ledger,
        steps=int(steps),
        lr=float(lr),
        optimizer=str(optimizer),
    )
    after = snapshot_state(model)
    if not all(torch.equal(before[key], after[key]) for key in before):
        restore_state(model, base)
        raise RuntimeError("subspace training changed base model weights")
    scores = None
    if score_fn is not None:
        handles = install_subspace_hooks(model, adapter)
        was = model.training
        model.eval()
        try:
            scores = _copy_scores(score_fn)
        finally:
            for handle in handles:
                handle.remove()
            model.train(was)
    return {
        "detail": {
            "trainable": subspace_trainable_numel(subspace),
            "layers": list(subspace.get("layers") or []),
            "rank": int(subspace.get("rank") or 0),
        },
        "scores": scores,
        "state": snapshot_state(model),
        "losses": losses,
    }


def run_circuit_replacement(
    model: nn.Module,
    circuit_report: dict,
    skill_batches: list[dict],
    general_batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    general_frac: float = 0.5,
    seed: int = 0,
    init_mode: str = "random",
    reinit: bool = True,
    split: str = "val",
    optimizer: str = "adam",
    score_fn=None,
    guard: str = "regression",
    tradeoff_cfg: dict | None = None,
    higher_better: dict[str, bool] | None = None,
) -> dict:
    assert_allowed_split(split)
    structure = parse_structure(circuit_report)
    rows = list(circuit_report.get("components") or [])
    mixed = mix_batches(list(general_batches), list(skill_batches), float(general_frac))
    if not mixed:
        raise ValueError("circuit replacement needs training batches")
    base = snapshot_state(model)
    keys = list(model.state_dict())

    if structure.kind == "low_rank_subspace":
        random_structure = matched_random_structure(structure, rows, seed=seed + 1)
        low_sub = matched_random_structure(structure, rows, seed=seed + 2)
        try:
            selected = _train_subspace_arm(
                model,
                base,
                structure,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed,
                score_fn=score_fn,
            )
            random_arm = _train_subspace_arm(
                model,
                base,
                random_structure,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed + 3,
                score_fn=score_fn,
            )
            low_arm = _train_subspace_arm(
                model,
                base,
                low_sub,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed + 4,
                score_fn=score_fn,
            )
            restore_state(model, selected["state"])
        finally:
            if list(model.state_dict()) != keys:
                restore_state(model, base)
        result = {
            "op": "circuit_replace",
            "changed": True,
            "structure": structure.to_dict(),
            "reinit": bool(reinit),
            "init_mode": str(init_mode),
            "split": str(split),
            "steps": int(steps),
            "optimizer": str(optimizer),
            "trainable": int(selected["detail"]["trainable"]),
            "losses": selected["losses"],
            "controls": {
                "random": {"structure": random_structure.to_dict(), "losses": random_arm["losses"], "scores": random_arm["scores"]},
                "low_importance": {"structure": low_sub.to_dict(), "losses": low_arm["losses"], "scores": low_arm["scores"]},
            },
            "edited_scores": selected["scores"],
        }
    else:
        names = structure_train_names(structure)
        if not names:
            names = select_circuit(rows, budget=8, seed=seed)
        random_structure = matched_random_structure(structure, rows, seed=seed + 1)
        low_names = low_importance_names(rows, len(names))
        low_structure = CircuitStructure("component_set", components=low_names)
        try:
            selected = _train_component_arm(
                model,
                base,
                names,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed,
                score_fn=score_fn,
            )
            random_arm = _train_component_arm(
                model,
                base,
                structure_train_names(random_structure),
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed + 3,
                score_fn=score_fn,
            )
            low_arm = _train_component_arm(
                model,
                base,
                structure_train_names(low_structure),
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer=optimizer,
                init_mode=init_mode,
                reinit=reinit,
                seed=seed + 4,
                score_fn=score_fn,
            )
            restore_state(model, selected["state"])
        finally:
            if list(model.state_dict()) != keys:
                restore_state(model, base)
        result = {
            "op": "circuit_replace",
            "changed": True,
            "structure": structure.to_dict(),
            "reinit": bool(reinit),
            "init_mode": str(init_mode),
            "split": str(split),
            "circuit": names,
            "trainable": trainable_numel(model, components_to_targets(names)),
            "steps": int(steps),
            "optimizer": str(optimizer),
            "losses": selected["losses"],
            "controls": {
                "random": {
                    "structure": random_structure.to_dict(),
                    "losses": random_arm["losses"],
                    "scores": random_arm["scores"],
                },
                "low_importance": {
                    "structure": low_structure.to_dict(),
                    "losses": low_arm["losses"],
                    "scores": low_arm["scores"],
                },
            },
            "edited_scores": selected["scores"],
        }
    if score_fn is not None and result.get("edited_scores") is not None and higher_better is not None:
        restore_state(model, base)
        baseline = _copy_scores(score_fn)
        restore_state(model, selected["state"])
        regression = regression_guard(baseline, result["edited_scores"], higher_better)
        result["guard_mode"] = str(guard)
        result["regression"] = regression
        if str(guard) == "tradeoff":
            decision = tradeoff_guard(
                baseline,
                result["edited_scores"],
                result["controls"]["random"].get("scores"),
                higher_better,
                config=tradeoff_cfg,
            )
            result["tradeoff"] = decision
            result["advance"] = bool(decision["advance"])
        else:
            result["advance"] = bool(regression["advance"])
    return result
