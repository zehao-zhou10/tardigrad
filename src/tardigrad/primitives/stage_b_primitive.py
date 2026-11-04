"""Stage B: capability-first per-step training on discovered structures only."""

from __future__ import annotations

import random

import torch
from torch import nn

from tardigrad.circuits.replacement import (
    matched_random_structure,
    reinitialize_targets,
    structure_train_names,
    _train_subspace_arm,
)
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import snapshot_state, restore_state
from tardigrad.edit.data import SkillExample
from tardigrad.edit.guard import tradeoff_guard
from tardigrad.primitives.stage_b import surgical_reinitialize
from tardigrad.circuits.structures import parse_structure
from tardigrad.circuits.replacement import components_to_targets
from tardigrad.primitives.step_train import shuffled_label_batches, step_supervision_batches


def _step_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    ids = batch["input_ids"].unsqueeze(0)
    labels = batch["labels"].unsqueeze(0)
    logits = model(input_ids=ids).logits
    return nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)


def _eval_step_loss(model: nn.Module, batches: list[dict[str, torch.Tensor]]) -> float:
    if not batches:
        return 0.0
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in batches:
            total += float(_step_loss(model, batch).item())
    model.train()
    return total / len(batches)


def _train_component_steps(
    model: nn.Module,
    base: dict,
    names: list[str],
    train_batches: list[dict],
    val_batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    reinit: bool,
    surgical: bool,
    seed: int,
    score_fn,
    early_stop_patience: int = 5,
) -> dict:
    targets = components_to_targets(names)
    restore_state(model, base)
    init_detail: dict = {"reinit": False}
    if reinit and targets:
        if surgical:
            init_detail = surgical_reinitialize(model, targets, seed=seed)
        else:
            init_detail = reinitialize_targets(model, targets, mode="random", seed=seed)
    for param in model.parameters():
        param.requires_grad = False
    trainable = []
    for name, param in model.named_parameters():
        for target in targets:
            comp = target.component
            if f"layers.{comp.layer}." in name and name.endswith(".weight"):
                if comp.kind == "mlp" and "mlp" in name:
                    param.requires_grad = True
                    trainable.append(param)
                    break
                if comp.kind == "head" and "self_attn" in name:
                    param.requires_grad = True
                    trainable.append(param)
                    break
    if not trainable:
        return {"changed": False, "reason": "no trainable params", "losses": []}
    opt = torch.optim.Adam(trainable, lr=float(lr))
    losses: list[float] = []
    best_val = float("inf")
    stale = 0
    was = model.training
    model.train()
    for step in range(int(steps)):
        batch = train_batches[step % len(train_batches)]
        opt.zero_grad(set_to_none=True)
        loss = _step_loss(model, batch)
        loss.backward()
        opt.step()
        ledger.note_backward(int(batch["input_ids"].numel()))
        losses.append(float(loss.detach()))
        if val_batches and step % 3 == 0:
            val = _eval_step_loss(model, val_batches)
            if val + 1e-6 < best_val:
                best_val = val
                stale = 0
            else:
                stale += 1
            if stale >= early_stop_patience:
                break
    model.train(was)
    scores = score_fn() if score_fn is not None else None
    return {
        "init": init_detail,
        "losses": losses,
        "scores": scores,
        "state": snapshot_state(model),
        "trainable_params": sum(p.numel() for p in trainable),
    }


def run_primitive_stage_b(
    model: nn.Module,
    circuit_report: dict,
    examples: dict[str, list[SkillExample]],
    tokenizer,
    ledger: PassLedger,
    *,
    primitive_id: str,
    max_length: int = 128,
    steps: int = 80,
    lr: float = 5e-5,
    seed: int = 0,
    score_fn=None,
    baseline_scores: dict[str, list[float]] | None = None,
    higher_better: dict[str, bool] | None = None,
    control_scores: dict[str, list[float]] | None = None,
    include_shuffled_control: bool = True,
) -> dict:
    """Arms: reset+train, train-only, random reset+train, gold data_control (+ optional shuffled sanity)."""
    structure = parse_structure(circuit_report)
    rows = list(circuit_report.get("components") or [])
    base = snapshot_state(model)
    train_batches = step_supervision_batches(
        tokenizer,
        examples,
        primitive_id=primitive_id,
        max_length=max_length,
        pools=("discovery", "stage_b_train"),
    )
    val_batches = step_supervision_batches(
        tokenizer,
        examples,
        primitive_id=primitive_id,
        max_length=max_length,
        pools=("held_out_eval",),
    )
    data_control_batches = step_supervision_batches(
        tokenizer,
        examples,
        primitive_id=primitive_id,
        max_length=max_length,
        pools=("confirmation",),
    )
    names = structure_train_names(structure)
    if not names and rows:
        from tardigrad.circuits.discovery import select_circuit

        names = select_circuit(rows, budget=8, seed=seed)
    random_structure = matched_random_structure(structure, rows, seed=seed + 1)
    random_names = structure_train_names(random_structure)
    arms: dict[str, dict] = {}
    try:
        if structure.kind == "low_rank_subspace":
            mixed = train_batches
            val_mixed = val_batches
            arms["circuit_reset_train"] = _train_subspace_arm(
                model,
                base,
                structure,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer="adam",
                init_mode="random",
                reinit=True,
                seed=seed,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["circuit_train_only"] = _train_subspace_arm(
                model,
                base,
                structure,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer="adam",
                init_mode="keep",
                reinit=False,
                seed=seed + 2,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["random_reset_train"] = _train_subspace_arm(
                model,
                base,
                random_structure,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer="adam",
                init_mode="random",
                reinit=True,
                seed=seed + 3,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["data_control"] = _train_subspace_arm(
                model,
                base,
                structure,
                data_control_batches or mixed,
                ledger,
                steps=steps,
                lr=lr,
                optimizer="adam",
                init_mode="keep",
                reinit=False,
                seed=seed + 4,
                score_fn=score_fn,
            )
            _ = val_mixed
        else:
            arms["circuit_reset_train"] = _train_component_steps(
                model,
                base,
                names,
                train_batches,
                val_batches,
                ledger,
                steps=steps,
                lr=lr,
                reinit=True,
                surgical=True,
                seed=seed,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["circuit_train_only"] = _train_component_steps(
                model,
                base,
                names,
                train_batches,
                val_batches,
                ledger,
                steps=steps,
                lr=lr,
                reinit=False,
                surgical=False,
                seed=seed + 2,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["random_reset_train"] = _train_component_steps(
                model,
                base,
                random_names,
                train_batches,
                val_batches,
                ledger,
                steps=steps,
                lr=lr,
                reinit=True,
                surgical=True,
                seed=seed + 3,
                score_fn=score_fn,
            )
            restore_state(model, base)
            arms["data_control"] = _train_component_steps(
                model,
                base,
                names,
                data_control_batches or train_batches,
                val_batches,
                ledger,
                steps=steps,
                lr=lr,
                reinit=False,
                surgical=False,
                seed=seed + 4,
                score_fn=score_fn,
            )
        if include_shuffled_control and train_batches:
            restore_state(model, base)
            shuffled = shuffled_label_batches(train_batches, seed=seed + 99)
            arms["shuffled_label_sanity"] = _train_component_steps(
                model,
                base,
                names,
                shuffled,
                val_batches,
                ledger,
                steps=min(steps, 20),
                lr=lr,
                reinit=False,
                surgical=False,
                seed=seed + 5,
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
            guards[arm_name] = tradeoff_guard(
                baseline_scores,
                edited,
                control_scores,
                higher_better,
                config={"guard": "tradeoff"},
                seed=seed,
            )
    return {
        "op": "primitive_stage_b",
        "structure": structure.to_dict(),
        "arms": {k: {key: v for key, v in val.items() if key != "state"} for k, val in arms.items()},
        "guards": guards,
        "random_structure": random_structure.to_dict(),
        "train_step_batches": len(train_batches),
        "val_step_batches": len(val_batches),
    }
