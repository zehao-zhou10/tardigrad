"""Importance maps: ablation, activation patching, and attribution.

The map is fit on train items. A component is broken when zero-ablating it
raises the score by more than one standard error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import (
    Component,
    capture_activations,
    capture_means,
    decoder_layers,
    mean_ablation,
    model_dims,
    patch_activation,
    zero_ablation,
)


@dataclass
class TokenBatch:
    skill: str
    split: str
    input_ids: Tensor
    prompt_len: int
    corrupted_ids: Tensor
    corrupted_prompt_len: int
    metric: str = "logprob"  # logprob or ppl; both are higher-better logprob here
    score_start: int | None = None  # if set, score answer tokens from this index (CCA divergence)
    step_token_indices: tuple[int, ...] | None = None  # per-step primitive token positions


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def sequence_score(model: nn.Module, input_ids: Tensor, prompt_len: int, ledger: PassLedger | None = None) -> Tensor:
    """Mean log-probability of the tokens after ``prompt_len``. Higher is better."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(_device(model))
    logits = model(input_ids=input_ids).logits
    if ledger is not None:
        ledger.note_forward(int(input_ids.numel()))
    logp = logits[:, :-1, :].log_softmax(dim=-1)
    labels = input_ids[:, 1:]
    token = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    start = max(int(prompt_len) - 1, 0)
    chosen = token[:, start:]
    if chosen.numel() == 0:
        chosen = token[:, -1:]
    return chosen.mean()


def _mean_std(values: list[float]) -> tuple[float, float]:
    count = len(values)
    if count == 0:
        return 0.0, 0.0
    mean = sum(values) / count
    if count == 1:
        return mean, 0.0
    var = sum((item - mean) ** 2 for item in values) / (count - 1)
    return mean, math.sqrt(var)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(values):
        end = cursor
        while end + 1 < len(values) and values[order[end + 1]] == values[order[cursor]]:
            end += 1
        average = (cursor + end) / 2.0 + 1.0
        for pos in range(cursor, end + 1):
            ranks[order[pos]] = average
        cursor = end + 1
    return ranks


def spearman(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    rx = _ranks(left)
    ry = _ranks(right)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    vx = sum((item - mx) ** 2 for item in rx)
    vy = sum((item - my) ** 2 for item in ry)
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(vx * vy)


def _forward_cache_off(model: nn.Module):
    previous = getattr(model.config, "use_cache", None)
    model.config.use_cache = False
    return previous


def _restore_cache(model: nn.Module, previous) -> None:
    if previous is not None:
        model.config.use_cache = previous


def _attribute_one(
    model: nn.Module,
    item: TokenBatch,
    comps: list[Component],
    ledger: PassLedger,
    corrupt_acts: dict[str, Tensor],
) -> dict[str, float]:
    """(clean - corrupted) · d(clean score)/d(clean activation), per component.

    The gradient is taken on the clean continuation so the answer tokens
    match the score. A long corrupted prompt cannot host those labels.
    """
    dims = model_dims(model)
    layers = decoder_layers(model)
    saved: dict[str, Tensor] = {}
    handles = []

    def hold(name: str, tensor: Tensor) -> Tensor:
        if not tensor.requires_grad:
            tensor = tensor.detach().requires_grad_(True)
        tensor.retain_grad()
        saved[name] = tensor
        return tensor

    for index in {comp.layer for comp in comps}:
        layer = layers[index]

        def head_pre(module, args, index=index):
            source = hold(f"o:{index}", args[0])
            return (source, *args[1:])

        def mlp_post(module, args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            tracked = hold(f"m:{index}", hidden)
            if isinstance(output, tuple):
                return (tracked,) + tuple(output[1:])
            return tracked

        def layer_post(module, args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            tracked = hold(f"y:{index}", hidden)
            if isinstance(output, tuple):
                return (tracked,) + tuple(output[1:])
            return tracked

        if any(comp.kind == "head" and comp.layer == index for comp in comps):
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_pre))
        if any(comp.kind == "mlp" and comp.layer == index for comp in comps):
            handles.append(layer.mlp.register_forward_hook(mlp_post))
        if any(comp.kind == "layer" and comp.layer == index for comp in comps):
            handles.append(layer.register_forward_hook(layer_post))

    scores: dict[str, float] = {comp.name: 0.0 for comp in comps}
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            score = sequence_score(model, item.input_ids, item.prompt_len, ledger=None)
            ledger.note_forward(int(item.input_ids.numel()))
            score.backward()
            ledger.note_backward(int(item.input_ids.numel()))
        for comp in comps:
            other = corrupt_acts.get(comp.name)
            if comp.kind == "head":
                source = saved.get(f"o:{comp.layer}")
                grad = None if source is None else source.grad
                if grad is None or other is None:
                    continue
                start = int(comp.head) * dims.head_dim
                end = start + dims.head_dim
                width = min(grad.shape[-2], other.shape[-2])
                g = grad[..., :width, start:end].float()
                clean_slice = source.detach()[..., :width, start:end].float()
                corrupt_slice = other[..., :width, :].to(g.device).float()
                scores[comp.name] = _product(clean_slice, corrupt_slice, g)
            elif comp.kind == "mlp":
                _contrast(scores, comp.name, saved.get(f"m:{comp.layer}"), other)
            else:
                _contrast(scores, comp.name, saved.get(f"y:{comp.layer}"), other)
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
    return scores


def _contrast(scores: dict[str, float], name: str, source: Tensor | None, corrupt_act: Tensor | None) -> None:
    if source is None or source.grad is None or corrupt_act is None:
        return
    grad = source.grad.float()
    width = min(grad.shape[-2], corrupt_act.shape[-2])
    clean = source.detach()[..., :width, :].float()
    corrupt = corrupt_act[..., :width, :].to(grad.device).float()
    g = grad[..., :width, :]
    scores[name] = _product(clean, corrupt, g)


def _product(clean: Tensor, corrupt: Tensor, grad: Tensor) -> float:
    """(clean - corrupt) · grad, or clean · grad when the pair shares a prefix.

    A one-token answer sits at the last position. The forward that predicts
    it never reads that token, so the two activations match and the
    difference is zero. The gradient times the activation is the fallback.
    """
    diff = clean - corrupt
    product = diff * grad
    # The answer token can differ only at a position the score never reads.
    # Then diff is nonzero and diff · grad is still zero. Use the activation.
    if float(product.abs().sum()) < 1e-6:
        product = clean * grad
    return float(product.sum().item())


def localize_skill(
    model: nn.Module,
    items: list[TokenBatch],
    comps: list[Component],
    ledger: PassLedger,
    *,
    top_k: int,
) -> dict:
    previous = _forward_cache_off(model)
    was_training = model.training
    model.eval()
    try:
        return _localize_skill(model, items, comps, ledger, top_k=top_k)
    finally:
        _restore_cache(model, previous)
        model.train(was_training)


def _localize_skill(model, items, comps, ledger, *, top_k: int) -> dict:
    baseline = [float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach()) for item in items]
    base_mean = sum(baseline) / len(baseline)

    zero_rows: dict[str, list[float]] = {comp.name: [] for comp in comps}
    mean_rows: dict[str, list[float]] = {comp.name: [] for comp in comps}
    patch_rows: dict[str, list[float]] = {comp.name: [] for comp in comps}
    attr_rows: dict[str, list[float]] = {comp.name: [] for comp in comps}

    for index, item in enumerate(items):
        means = capture_means(model, item.input_ids, comps)
        ledger.note_forward(int(item.input_ids.numel()))
        clean_acts = capture_activations(model, item.input_ids, comps)
        ledger.note_forward(int(item.input_ids.numel()))
        corrupt_acts = capture_activations(model, item.corrupted_ids, comps)
        ledger.note_forward(int(item.corrupted_ids.numel()))
        for comp_index, comp in enumerate(comps):
            if comp_index and comp_index % 40 == 0:
                print(f"  ablation {comp_index}/{len(comps)}", flush=True)
            with torch.no_grad():
                with zero_ablation(model, comp):
                    ablated = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
                zero_rows[comp.name].append(baseline[index] - ablated)
                mean = means.get(comp.name)
                if mean is None:
                    mean_rows[comp.name].append(0.0)
                else:
                    with mean_ablation(model, comp, mean):
                        ablated_mean = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
                    mean_rows[comp.name].append(baseline[index] - ablated_mean)
                corrupt = corrupt_acts.get(comp.name)
                if corrupt is None:
                    patch_rows[comp.name].append(0.0)
                else:
                    # Write the corrupted activation over the clean run.
                    # A drop in the clean score means this component carries
                    # the correct continuation.
                    with patch_activation(model, comp, corrupt):
                        patched = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
                    patch_rows[comp.name].append(baseline[index] - patched)
        attr = _attribute_one(model, item, comps, ledger, corrupt_acts)
        for name, value in attr.items():
            attr_rows[name].append(value)
        if (index + 1) % 1 == 0:
            print(f"localize items {index + 1}/{len(items)}", flush=True)

    rows = []
    for comp in comps:
        zero_mean, zero_std = _mean_std(zero_rows[comp.name])
        mean_mean, _ = _mean_std(mean_rows[comp.name])
        patch_mean, _ = _mean_std(patch_rows[comp.name])
        attr_mean, _ = _mean_std(attr_rows[comp.name])
        count = max(1, len(zero_rows[comp.name]))
        se = zero_std / math.sqrt(count)
        broken = zero_mean < -1e-6 and (zero_std == 0.0 or abs(zero_mean) > se)
        rows.append(
            {
                "name": comp.name,
                "kind": comp.kind,
                "layer": comp.layer,
                "head": comp.head,
                "zero_effect": zero_mean,
                "mean_effect": mean_mean,
                "patch_effect": patch_mean,
                "attribution": attr_mean,
                "zero_std": zero_std,
                "broken": broken,
            }
        )

    by_attr = sorted(rows, key=lambda row: abs(float(row["attribution"])), reverse=True)
    chosen = by_attr[: max(1, min(top_k, len(by_attr)))]
    validation = {
        "k": len(chosen),
        "spearman_vs_zero": spearman([row["attribution"] for row in chosen], [row["zero_effect"] for row in chosen]),
        "spearman_vs_mean": spearman([row["attribution"] for row in chosen], [row["mean_effect"] for row in chosen]),
        "spearman_vs_patch": spearman([row["attribution"] for row in chosen], [row["patch_effect"] for row in chosen]),
        "spearman_vs_zero_all": spearman([row["attribution"] for row in rows], [row["zero_effect"] for row in rows]),
        "spearman_vs_patch_all": spearman([row["attribution"] for row in rows], [row["patch_effect"] for row in rows]),
    }
    helpful = sorted(rows, key=lambda row: float(row["zero_effect"]), reverse=True)
    broken = [row for row in rows if row["broken"]]
    broken.sort(key=lambda row: float(row["zero_effect"]))
    return {
        "n_train": len(items),
        "baseline_logprob": base_mean,
        "components": rows,
        "top_helpful": helpful[:10],
        "broken": broken[:10],
        "attribution_validation": validation,
    }


def localize(
    model: nn.Module,
    items_by_skill: dict[str, list[TokenBatch]],
    comps: list[Component],
    ledger: PassLedger,
    *,
    top_k: int = 8,
) -> dict:
    skills = {}
    for skill, items in items_by_skill.items():
        train = [item for item in items if item.split == "train"]
        if not train:
            raise ValueError(f"{skill} has no train items")
        print(f"localize skill={skill} n={len(train)} components={len(comps)}", flush=True)
        skills[skill] = localize_skill(model, train, comps, ledger, top_k=top_k)
    broken_heads = []
    for skill, payload in skills.items():
        for row in payload["components"]:
            if row["kind"] == "head" and row["broken"]:
                broken_heads.append({"skill": skill, **row})
    return {"skills": skills, "broken_heads": broken_heads}
