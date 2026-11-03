"""Ablate a component, then repair the following layers.

The raw cut is scored before the repair. The judgement uses the repaired
model. A control runs the same repair on the unedited weights so a gain
from the fine-tune alone is not credited to the cut. The repair uses Adam.
SGD with a grad clip of 1 does not move a full layer at learning rate 0.001.
"""

from __future__ import annotations

from contextlib import ExitStack

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import Component, capture_means, decoder_layers, mean_ablation, model_dims, snapshot_state, restore_state
from tardigrad.edit.edits import ablate_component_weights, apply_direction_ablation, region_swap, targeted_finetune


def excluded_layers(op: dict) -> tuple[int, ...]:
    """Layers left out of an ablate-and-heal cut.

    Layer 0 is excluded unless the config sets ``exclude_layers``.
    An empty list keeps every layer, including layer 0.
    """
    raw = op.get("exclude_layers")
    if raw is None:
        return (0,)
    return tuple(int(layer) for layer in raw)


def repair_layer_ids(n_layers: int, edited_layers: list[int], k: int) -> list[int]:
    """The next ``k`` layers after the deepest cut. No wrap.

    When the cut is the last layer, that layer is the repair set.
    """
    if k < 1:
        raise ValueError("repair K must be positive")
    if n_layers < 1:
        return []
    if not edited_layers:
        return list(range(min(k, n_layers)))
    start = max(int(layer) for layer in edited_layers) + 1
    chosen = list(range(start, min(n_layers, start + int(k))))
    if chosen:
        return chosen
    return [min(n_layers - 1, max(int(layer) for layer in edited_layers))]


def repair_components(model: nn.Module, edited_layers: list[int], k: int, chosen_layers: list[int] | None = None) -> list[Component]:
    layers = [int(layer) for layer in chosen_layers] if chosen_layers else repair_layer_ids(model_dims(model).n_layers, edited_layers, k)
    return [Component("layer", layer) for layer in layers]


def mix_batches(general: list[dict], skill: list[dict], general_frac: float) -> list[dict]:
    """Interleave general text and skill rows. ``general_frac`` is the general share."""
    if not general and not skill:
        return []
    if not skill or general_frac >= 1.0:
        return list(general)
    if not general or general_frac <= 0.0:
        return list(skill)
    total = max(len(general) + len(skill), 2)
    n_general = min(len(general), max(1, int(round(float(general_frac) * total))))
    n_skill = min(len(skill), max(1, total - n_general))
    mixed = [general[index % len(general)] for index in range(n_general)]
    mixed.extend(skill[index % len(skill)] for index in range(n_skill))
    return mixed


def macro_score(scores: dict[str, list[float]], higher_better: dict[str, bool]) -> float:
    """One number. Lower-better skills are negated so larger is better."""
    parts = []
    for skill, values in scores.items():
        if not values:
            continue
        mean = sum(float(item) for item in values) / len(values)
        if not higher_better.get(skill, True):
            mean = -mean
        parts.append(mean)
    if not parts:
        return 0.0
    return sum(parts) / len(parts)


def credit_edit(
    baseline: dict[str, list[float]],
    repaired: dict[str, list[float]],
    control: dict[str, list[float]],
    higher_better: dict[str, bool],
    guard: dict,
) -> bool:
    """True when the repaired model passes the guard and beats the no-cut control."""
    if not guard.get("advance", False):
        return False
    return macro_score(repaired, higher_better) > macro_score(control, higher_better) + 1e-8


class MeanHooks:
    """Mean-ablation hooks kept open across the repair and the repaired score."""

    def __init__(self) -> None:
        self.stack = ExitStack()

    def add(self, model: nn.Module, comp: Component, mean: Tensor) -> None:
        self.stack.enter_context(mean_ablation(model, comp, mean))

    def close(self) -> None:
        self.stack.close()


def average_means(model: nn.Module, components: list[Component], sequences: list[Tensor]) -> dict[str, Tensor]:
    totals: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    for ids in sequences:
        found = capture_means(model, ids, components)
        for name, value in found.items():
            totals[name] = value.clone() if name not in totals else totals[name] + value
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


def _apply_cut(
    model: nn.Module,
    mode: str,
    components: list[Component],
    *,
    means: dict[str, Tensor] | None,
    pack: dict | None,
    donor: nn.Module | None,
    writers: tuple[str, ...],
    max_layers: int,
    alpha: float,
) -> tuple[list[int], MeanHooks | None, dict]:
    hooks = None
    extra: dict = {"mode": mode}
    if mode == "zero":
        ablate_component_weights(model, components)
        return [comp.layer for comp in components], hooks, extra
    if mode == "mean":
        hooks = MeanHooks()
        recorded = means or {}
        for comp in components:
            mean = recorded.get(comp.name)
            if mean is None:
                ablate_component_weights(model, [comp])
                extra.setdefault("fallback_zero", []).append(comp.name)
                continue
            linear = _writable_linear(model, comp)
            if linear is not None and linear.bias is not None and linear.bias.numel() == mean.numel():
                with torch.no_grad():
                    linear.weight.data.zero_()
                    linear.bias.data.copy_(mean.to(device=linear.bias.device, dtype=linear.bias.dtype).view_as(linear.bias))
                extra.setdefault("baked_bias", []).append(comp.name)
                continue
            hooks.add(model, comp, mean)
        extra["hooked"] = True
        return [comp.layer for comp in components], hooks, extra
    if mode == "direction":
        if pack is None:
            raise ValueError("direction ablation needs a direction pack")
        detail = apply_direction_ablation(model, pack, max_layers=max_layers, writers=writers)
        extra.update(detail)
        return list(detail["layers"]), hooks, extra
    if mode == "region_swap":
        if donor is None:
            raise ValueError("region swap needs a donor model")
        region_swap(model, donor, components, alpha=alpha)
        extra["donor_components"] = [comp.name for comp in components]
        return [comp.layer for comp in components], hooks, extra
    raise ValueError(f"unknown cut: {mode}")


def _writable_linear(model: nn.Module, comp: Component) -> nn.Linear | None:
    layers = decoder_layers(model)
    layer = layers[comp.layer]
    if comp.kind == "mlp":
        return layer.mlp.down_proj
    if comp.kind == "head":
        return layer.self_attn.o_proj
    return None


def run_ablate_and_heal(
    model: nn.Module,
    *,
    components: list[Component],
    mode: str,
    batches: list[dict],
    ledger: PassLedger,
    score_fn,
    steps: int,
    lr: float,
    repair_k: int,
    chosen_layers: list[int] | None = None,
    means: dict[str, Tensor] | None = None,
    pack: dict | None = None,
    donor: nn.Module | None = None,
    writers: tuple[str, ...] = ("mlp",),
    max_layers: int = 2,
    alpha: float = 1.0,
) -> dict:
    """Cut, score, repair, score, then repeat the repair with no cut.

    The model is left as the repaired cut. ``score_fn`` reads the current weights.
    """
    base = snapshot_state(model)
    edited_layers, hooks, extra = _apply_cut(
        model,
        mode,
        components,
        means=means,
        pack=pack,
        donor=donor,
        writers=writers,
        max_layers=max_layers,
        alpha=alpha,
    )
    try:
        raw_scores = score_fn()
        targets = repair_components(model, edited_layers, repair_k, chosen_layers)
        repair = targeted_finetune(model, batches, targets, ledger, steps=steps, lr=lr, optimizer="adam")
        repaired_scores = score_fn()
        repaired_state = snapshot_state(model)
    finally:
        if hooks is not None:
            hooks.close()
    restore_state(model, base)
    control_targets = repair_components(model, edited_layers, repair_k, chosen_layers)
    control = targeted_finetune(model, batches, control_targets, ledger, steps=steps, lr=lr, optimizer="adam")
    control_scores = score_fn()
    restore_state(model, repaired_state)
    return {
        "op": "ablate_and_heal",
        "mode": mode,
        "components": [comp.name for comp in components],
        "edited_layers": [int(layer) for layer in edited_layers],
        "repair_layers": [comp.layer for comp in control_targets],
        "repair_steps": int(steps),
        "repair_lr": float(lr),
        "raw_scores": raw_scores,
        "edited_scores": repaired_scores,
        "control_scores": control_scores,
        "repair_losses": repair["losses"],
        "control_losses": control["losses"],
        "optimizer": "adam",
        "cut": extra,
    }
