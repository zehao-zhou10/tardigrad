"""Stage B surgical repair arms for per-primitive circuits."""

from __future__ import annotations

import random

import torch
from torch import nn

from tardigrad.circuits.replacement import (
    components_to_targets,
    matched_random_structure,
    reinitialize_targets,
    structure_train_names,
)
from tardigrad.circuits.structures import CircuitStructure, parse_structure
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import model_dims, snapshot_state, restore_state
from tardigrad.edit.guard import regression_guard, tradeoff_guard
from tardigrad.edit.heal import mix_batches
from tardigrad.edit.targeted import TrainTarget, normalize_target, slice_plan, train_selected


def zero_output_projection(model: nn.Module, targets: list[TrainTarget]) -> list[str]:
    """Zero output projections so a fresh circuit does not change the forward pass."""
    dims = model_dims(model)
    touched: list[str] = []
    plan = slice_plan(model, [normalize_target(item) for item in targets])
    with torch.no_grad():
        for name, spec in plan.items():
            if not name.endswith(".weight"):
                continue
            if "o_proj" not in name and "down_proj" not in name:
                continue
            param = dict(model.named_parameters())[name]
            slices = spec["slices"]
            axis = spec["axis"]
            if slices is None:
                if "down_proj" in name or "o_proj" in name:
                    param.zero_()
                    touched.append(name)
                continue
            axis = int(axis)
            for start, end in slices:
                if axis == 0:
                    param[start:end].zero_()
                else:
                    param[:, start:end].zero_()
            touched.append(name)
    _ = dims
    return touched


def surgical_reinitialize(
    model: nn.Module,
    targets: list[TrainTarget],
    *,
    mode: str = "random",
    seed: int = 0,
) -> dict:
    detail = reinitialize_targets(model, targets, mode=mode, seed=seed)
    detail["zeroed_outputs"] = zero_output_projection(model, targets)
    return detail


def _reasoning_control_batches(skill_batches: list[dict], *, seed: int) -> list[dict]:
    """Step-by-step style strings without resetting the circuit (data control)."""
    rng = random.Random(int(seed))
    rows: list[dict] = []
    for batch in skill_batches:
        ids = batch["input_ids"]
        labels = batch.get("labels")
        if labels is None:
            rows.append(batch)
            continue
        text_len = int((labels != -100).sum())
        if text_len < 2:
            rows.append(batch)
            continue
        # Keep prompt tokens; shuffle supervised answer tokens as a harder control.
        prompt_mask = labels == -100
        answer_idx = (~prompt_mask).nonzero(as_tuple=False).view(-1).tolist()
        if len(answer_idx) < 2:
            rows.append(batch)
            continue
        answer_tokens = [int(ids[i]) for i in answer_idx]
        rng.shuffle(answer_tokens)
        new_ids = ids.clone()
        for pos, token in zip(answer_idx, answer_tokens, strict=False):
            new_ids[pos] = token
        new_labels = labels.clone()
        rows.append({"input_ids": new_ids, "labels": new_labels})
    return rows


def _train_arm(
    model: nn.Module,
    base: dict,
    names: list[str],
    mixed: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    reinit: bool,
    surgical: bool,
    seed: int,
    score_fn,
) -> dict:
    targets = components_to_targets(names)
    restore_state(model, base)
    init_detail = {"reinit": False}
    if reinit and targets:
        if surgical:
            init_detail = surgical_reinitialize(model, targets, seed=seed)
        else:
            init_detail = reinitialize_targets(model, targets, mode="random", seed=seed)
    detail = train_selected(model, mixed, targets, ledger, steps=int(steps), lr=float(lr), optimizer="adam")
    scores = score_fn() if score_fn is not None else None
    return {
        "init": init_detail,
        "losses": detail["losses"],
        "scores": scores,
        "state": snapshot_state(model),
    }


def run_stage_b_arms(
    model: nn.Module,
    circuit_report: dict,
    skill_batches: list[dict],
    general_batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int = 20,
    lr: float = 1e-4,
    general_frac: float = 0.35,
    seed: int = 0,
    score_fn=None,
    baseline_scores: dict[str, float] | None = None,
    higher_better: dict[str, bool] | None = None,
    guard: str = "tradeoff",
    tradeoff_cfg: dict | None = None,
) -> dict:
    """Four arms: reset+train, train-only, random reset+train, shuffled-label data control."""
    structure = parse_structure(circuit_report)
    rows = list(circuit_report.get("components") or [])
    base = snapshot_state(model)
    mixed = mix_batches(list(general_batches), list(skill_batches), float(general_frac))
    data_control_batches = _reasoning_control_batches(skill_batches, seed=seed + 99)
    mixed_control = mix_batches(list(general_batches), data_control_batches, float(general_frac))
    names = structure_train_names(structure)
    if not names and rows:
        from tardigrad.circuits.discovery import select_circuit

        names = select_circuit(rows, budget=8, seed=seed)
    random_structure = matched_random_structure(structure, rows, seed=seed + 1)
    random_names = structure_train_names(random_structure)
    arms: dict[str, dict] = {}
    try:
        arms["circuit_reset_train"] = _train_arm(
            model,
            base,
            names,
            mixed,
            ledger,
            steps=steps,
            lr=lr,
            reinit=True,
            surgical=True,
            seed=seed,
            score_fn=score_fn,
        )
        restore_state(model, base)
        arms["circuit_train_only"] = _train_arm(
            model,
            base,
            names,
            mixed,
            ledger,
            steps=steps,
            lr=lr,
            reinit=False,
            surgical=False,
            seed=seed + 2,
            score_fn=score_fn,
        )
        restore_state(model, base)
        arms["random_reset_train"] = _train_arm(
            model,
            base,
            random_names,
            mixed,
            ledger,
            steps=steps,
            lr=lr,
            reinit=True,
            surgical=True,
            seed=seed + 3,
            score_fn=score_fn,
        )
        restore_state(model, base)
        arms["data_control"] = _train_arm(
            model,
            base,
            names,
            mixed_control,
            ledger,
            steps=steps,
            lr=lr,
            reinit=False,
            surgical=False,
            seed=seed + 4,
            score_fn=score_fn,
        )
    finally:
        restore_state(model, base)
    guards = {}
    if baseline_scores and higher_better:
        for arm_name, arm in arms.items():
            edited = arm.get("scores") or {}
            if not edited:
                continue
            if guard == "tradeoff":
                guards[arm_name] = tradeoff_guard(
                    baseline_scores,
                    edited,
                    higher_better,
                    tradeoff_cfg or {},
                )
            else:
                guards[arm_name] = regression_guard(baseline_scores, edited, higher_better)
    return {
        "op": "primitive_stage_b",
        "structure": structure.to_dict(),
        "arms": arms,
        "guards": guards,
        "random_structure": random_structure.to_dict(),
    }
