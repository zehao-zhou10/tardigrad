"""Permanent weight edits. Parameter counts and state-dict keys stay the same.

Direction ablation orthogonalizes a writing matrix against a unit direction
so the module can no longer write that direction. Steering bake-in is a
rank-one update that adds ``alpha * direction`` on the mean input. Neither
edit adds a bias parameter.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import Component, decoder_layers, model_dims


def _unit(direction: Tensor) -> Tensor:
    vector = direction.detach().flatten().float()
    norm = torch.linalg.vector_norm(vector)
    if float(norm) < 1e-8:
        return vector
    return vector / norm


def project_scale(weight: Tensor, direction: Tensor, alpha: float) -> Tensor:
    """Return ``(I - alpha d d^T) W``. ``weight`` is ``[out, in]``.

    Positive ``alpha`` shrinks the write along ``d``. Negative ``alpha``
    strengthens it. ``alpha=1`` matches ``project_out``.
    """
    direction_unit = _unit(direction).to(device=weight.device)
    if direction_unit.numel() != weight.shape[0]:
        raise ValueError(f"direction width {direction_unit.numel()} != out {weight.shape[0]}")
    if float(torch.linalg.vector_norm(direction_unit)) < 1e-8 or float(alpha) == 0.0:
        return weight.detach().clone()
    work = weight.detach().float()
    coeff = work.transpose(0, 1) @ direction_unit
    projected = work - float(alpha) * direction_unit.unsqueeze(1) * coeff.unsqueeze(0)
    return projected.to(dtype=weight.dtype)


def project_out(weight: Tensor, direction: Tensor) -> Tensor:
    """Return ``(I - d d^T) W``. ``weight`` is ``[out, in]``."""
    return project_scale(weight, direction, 1.0)


def orthogonalize_module(linear: nn.Linear, direction: Tensor) -> float:
    """Project the write out of ``direction``. Returns the leftover ``||d^T W||``."""
    with torch.no_grad():
        updated = project_out(linear.weight.data, direction)
        linear.weight.data.copy_(updated)
        unit = _unit(direction).to(device=linear.weight.device)
        if linear.bias is not None and unit.numel() == linear.bias.numel():
            bias = linear.bias.data.float()
            linear.bias.data.copy_((bias - unit * torch.dot(unit, bias)).to(linear.bias.dtype))
        residual = torch.linalg.vector_norm(linear.weight.data.float().transpose(0, 1) @ unit)
    return float(residual)


def bake_steering(weight: Tensor, direction: Tensor, alpha: float, mean_input: Tensor) -> Tensor:
    """Rank-one update so ``W' mean_input = W mean_input + alpha * direction``."""
    unit = _unit(direction).to(device=weight.device)
    mean = mean_input.detach().flatten().float().to(device=weight.device)
    denom = torch.dot(mean, mean).clamp(min=1e-8)
    work = weight.detach().float()
    updated = work + (float(alpha) * unit).unsqueeze(1) * (mean / denom).unsqueeze(0)
    return updated.to(dtype=weight.dtype)


def refit_linear(
    weight: Tensor,
    keys: Tensor,
    values: Tensor,
    preserve: Tensor | None = None,
    *,
    lam: float = 1.0,
    preserve_weight: float = 1.0,
    max_relative_delta: float | None = 0.1,
) -> Tensor:
    """Least-squares refit of ``W`` with a pull toward ``W`` and toward preserved keys.

    ``keys`` is ``[in, n]`` and ``values`` is ``[out, n]``. Preserved keys keep
    general-text outputs near the original map.
    """
    base = weight.detach().float()
    key = keys.detach().float().to(base.device)
    value = values.detach().float().to(base.device)
    gram = key @ key.transpose(0, 1)
    rhs = value @ key.transpose(0, 1)
    scale = gram.diagonal().mean().clamp(min=1e-6)
    eye = torch.eye(base.shape[1], dtype=base.dtype, device=base.device)
    left = gram + float(lam) * scale * eye
    right = rhs + float(lam) * scale * base
    if preserve is not None:
        hold = preserve.detach().float().to(base.device)
        hold_gram = hold @ hold.transpose(0, 1)
        left = left + float(preserve_weight) * hold_gram
        right = right + float(preserve_weight) * (base @ hold) @ hold.transpose(0, 1)
    solved = torch.linalg.solve(left.transpose(0, 1), right.transpose(0, 1)).transpose(0, 1)
    delta = solved - base
    base_norm = torch.linalg.vector_norm(base).clamp(min=1e-8)
    relative = torch.linalg.vector_norm(delta) / base_norm
    if max_relative_delta is not None and float(relative) > float(max_relative_delta):
        solved = base + delta * (float(max_relative_delta) / relative)
    return solved.to(dtype=weight.dtype)


def _param(model: nn.Module, suffix: str) -> tuple[str, nn.Parameter]:
    matches = [(name, param) for name, param in model.named_parameters() if name.endswith(suffix)]
    if len(matches) != 1:
        raise KeyError(f"{suffix}: found {len(matches)} parameters")
    return matches[0]


def ablate_component_weights(model: nn.Module, components: list[Component]) -> list[str]:
    """Zero the write of each component. The parameter count does not change."""
    dims = model_dims(model)
    changed = []
    with torch.no_grad():
        for comp in components:
            if comp.kind == "head":
                name, param = _param(model, f"layers.{comp.layer}.self_attn.o_proj.weight")
                start = int(comp.head) * dims.head_dim
                end = start + dims.head_dim
                param.data[:, start:end] = 0
                changed.append(name)
            elif comp.kind == "mlp":
                name, param = _param(model, f"layers.{comp.layer}.mlp.down_proj.weight")
                param.data.zero_()
                changed.append(name)
            else:
                for suffix in (
                    f"layers.{comp.layer}.self_attn.o_proj.weight",
                    f"layers.{comp.layer}.mlp.down_proj.weight",
                ):
                    name, param = _param(model, suffix)
                    param.data.zero_()
                    changed.append(name)
    return changed


def _mix(dest: Tensor, source: Tensor, alpha: float) -> None:
    dest.mul_(1.0 - alpha).add_(source.to(device=dest.device, dtype=dest.dtype), alpha=alpha)


def region_swap(model: nn.Module, donor: nn.Module, components: list[Component], alpha: float = 1.0) -> list[str]:
    """Replace or merge only the selected blocks. ``alpha`` 1 replaces, 0.5 averages.

    A head swaps its query rows and its output columns. Key and value slices
    stay put because grouped-query heads share them.
    """
    dims = model_dims(model)
    donor_params = dict(donor.named_parameters())
    changed: list[str] = []
    with torch.no_grad():
        for comp in components:
            if comp.kind == "head":
                start = int(comp.head) * dims.head_dim
                end = start + dims.head_dim
                q_name, q_param = _param(model, f"layers.{comp.layer}.self_attn.q_proj.weight")
                o_name, o_param = _param(model, f"layers.{comp.layer}.self_attn.o_proj.weight")
                q_src = donor_params[q_name].data
                o_src = donor_params[o_name].data
                q_param.data[start:end, :].mul_(1.0 - alpha).add_(q_src[start:end, :].to(q_param.dtype), alpha=alpha)
                o_param.data[:, start:end].mul_(1.0 - alpha).add_(o_src[:, start:end].to(o_param.dtype), alpha=alpha)
                changed.extend([q_name, o_name])
                continue
            if comp.kind == "attn":
                attn_names = (
                    f"layers.{comp.layer}.self_attn.q_proj.weight",
                    f"layers.{comp.layer}.self_attn.k_proj.weight",
                    f"layers.{comp.layer}.self_attn.v_proj.weight",
                    f"layers.{comp.layer}.self_attn.o_proj.weight",
                    f"layers.{comp.layer}.input_layernorm.weight",
                )
                for suffix in attn_names:
                    name, param = _param(model, suffix)
                    _mix(param.data, donor_params[name].data, alpha)
                    changed.append(name)
                continue
            needle = f"layers.{comp.layer}."
            post_norm = f"layers.{comp.layer}.post_attention_layernorm.weight"
            for name, param in model.named_parameters():
                if needle not in name:
                    continue
                if comp.kind == "mlp":
                    if ".mlp." not in name and not name.endswith(post_norm):
                        continue
                _mix(param.data, donor_params[name].data, alpha)
                changed.append(name)
    return changed


def collect_linear_io(
    model: nn.Module,
    linear: nn.Linear,
    sequences: list[Tensor],
    ledger: PassLedger,
) -> tuple[Tensor, Tensor]:
    """Last-token inputs and outputs. Keys are ``[in, n]`` and values are ``[out, n]``."""
    keys = []
    values = []
    saved: dict[str, Tensor] = {}

    def pre(module, args):
        saved["x"] = args[0].detach()
        return None

    def post(module, args, output):
        saved["y"] = output.detach()
        return output

    pre_handle = linear.register_forward_pre_hook(pre)
    post_handle = linear.register_forward_hook(post)
    try:
        for ids in sequences:
            batch = ids if ids.dim() == 2 else ids.unsqueeze(0)
            batch = batch.to(next(model.parameters()).device)
            with torch.no_grad():
                model(input_ids=batch)
            ledger.note_forward(int(batch.numel()))
            keys.append(saved["x"][0, -1].float().cpu())
            values.append(saved["y"][0, -1].float().cpu())
    finally:
        pre_handle.remove()
        post_handle.remove()
    return torch.stack(keys).transpose(0, 1), torch.stack(values).transpose(0, 1)


def apply_block_refit(
    model: nn.Module,
    linear: nn.Linear,
    skill_ids: list[Tensor],
    preserve_ids: list[Tensor],
    direction: Tensor,
    ledger: PassLedger,
    *,
    beta: float = 0.5,
    lam: float = 1.0,
    preserve_weight: float = 1.0,
    max_relative_delta: float = 0.1,
) -> dict:
    """Shift skill keys along ``direction`` and keep general-text keys near the original map."""
    keys, values = collect_linear_io(model, linear, skill_ids, ledger)
    preserve = None
    if preserve_ids:
        preserve, _values = collect_linear_io(model, linear, preserve_ids, ledger)
    target = values + float(beta) * _unit(direction).cpu().unsqueeze(1)
    before = torch.linalg.vector_norm(linear.weight.data.float().cpu() @ keys - target)
    updated = refit_linear(
        linear.weight.data.cpu(),
        keys,
        target,
        preserve,
        lam=lam,
        preserve_weight=preserve_weight,
        max_relative_delta=max_relative_delta,
    )
    after = torch.linalg.vector_norm(updated.float() @ keys - target)
    with torch.no_grad():
        linear.weight.data.copy_(updated.to(device=linear.weight.device, dtype=linear.weight.dtype))
    return {"err_before": float(before), "err_after": float(after), "n_keys": int(keys.shape[1])}


def _keep_mask(grad: Tensor, slices: list[tuple[int, int]], axis: int) -> Tensor:
    masked = torch.zeros_like(grad)
    for start, end in slices:
        if axis == 0:
            masked[start:end] = grad[start:end]
        else:
            masked[:, start:end] = grad[:, start:end]
    return masked


def writable_plan(model: nn.Module, components: list[Component]) -> dict[str, dict]:
    """Parameters to train, and the slices that may receive a gradient."""
    dims = model_dims(model)
    plan: dict[str, dict] = {}
    for comp in components:
        if comp.kind == "mlp":
            for name, _param_ in model.named_parameters():
                if f"layers.{comp.layer}.mlp." in name:
                    plan[name] = {"slices": None, "axis": None}
        elif comp.kind == "layer":
            for name, _param_ in model.named_parameters():
                if f"layers.{comp.layer}." in name:
                    plan[name] = {"slices": None, "axis": None}
        else:
            start = int(comp.head) * dims.head_dim
            end = start + dims.head_dim
            q_name, _q = _param(model, f"layers.{comp.layer}.self_attn.q_proj.weight")
            o_name, _o = _param(model, f"layers.{comp.layer}.self_attn.o_proj.weight")
            plan.setdefault(q_name, {"slices": [], "axis": 0})
            plan.setdefault(o_name, {"slices": [], "axis": 1})
            if plan[q_name]["slices"] is not None:
                plan[q_name]["slices"].append((start, end))
            if plan[o_name]["slices"] is not None:
                plan[o_name]["slices"].append((start, end))
    return plan


def targeted_finetune(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    components: list[Component],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    preserve_batches: list[dict[str, Tensor]] | None = None,
    preserve_coef: float = 0.0,
    scales: list[float] | None = None,
    optimizer: str = "sgd",
) -> dict:
    """Train only the selected components. Frozen values stay bitwise equal.

    Weight decay is zero so a masked gradient cannot decay the frozen slice.
    ``sgd`` is the slice path. A full-layer repair needs ``adam``: SGD with a
    global grad clip of 1 barely moves those weights at the usual learning rate.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if not batches:
        raise ValueError("targeted fine-tuning needs at least one batch")
    params = dict(model.named_parameters())
    for param in model.parameters():
        param.requires_grad = False
    handles = []
    group_lr: dict[str, float] = {}
    slice_specs: dict[str, dict] = {}
    scale_values = scales if scales is not None else [1.0] * len(components)
    for comp, scale in zip(components, scale_values):
        if float(scale) <= 0.0:
            continue
        part = writable_plan(model, [comp])
        for name, spec in part.items():
            group_lr[name] = max(group_lr.get(name, 0.0), float(lr) * float(scale))
            if spec["slices"]:
                current = slice_specs.setdefault(name, {"slices": [], "axis": spec["axis"]})
                current["slices"].extend(spec["slices"])
    trainable = []
    groups = []
    for name, group in group_lr.items():
        param = params[name]
        param.requires_grad = True
        trainable.append(param)
        groups.append({"params": [param], "lr": group})
        spec = slice_specs.get(name)
        if spec and spec["slices"]:
            slices = list(spec["slices"])
            axis = int(spec["axis"])
            handles.append(param.register_hook(lambda grad, slices=slices, axis=axis: _keep_mask(grad, slices, axis)))
    if not groups:
        raise ValueError("targeted fine-tuning selected no parameters")
    opt_name = str(optimizer)
    if opt_name == "sgd":
        opt = torch.optim.SGD(groups, weight_decay=0.0)
    elif opt_name == "adam":
        opt = torch.optim.Adam(groups, weight_decay=0.0)
    else:
        raise ValueError(f"unknown optimizer: {opt_name}")
    plan = {name: {"lr": group} for name, group in group_lr.items()}
    was_training = model.training
    model.train()
    device = next(model.parameters()).device

    def batch_loss(batch: dict[str, Tensor]) -> tuple[Tensor, int]:
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
            labels = labels.unsqueeze(0)
        output = model(input_ids=ids, labels=labels)
        tokens = int((labels != -100).sum().item())
        return output.loss, tokens

    losses = []
    try:
        for _step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            total = None
            tokens = 0
            for batch in batches:
                loss, count = batch_loss(batch)
                total = loss if total is None else total + loss
                tokens += count
            assert total is not None
            total = total / len(batches)
            if preserve_batches and preserve_coef > 0:
                extra = None
                for batch in preserve_batches:
                    loss, count = batch_loss(batch)
                    extra = loss if extra is None else extra + loss
                    tokens += count
                total = total + float(preserve_coef) * (extra / len(preserve_batches))
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ledger.note_forward(tokens)
            ledger.note_backward(tokens)
            ledger.optimizer_steps += 1
            losses.append(float(total.detach().float().cpu()))
    finally:
        for handle in handles:
            handle.remove()
        for param in model.parameters():
            param.requires_grad = True
        model.train(was_training)
    return {"losses": losses, "trainable": sorted(plan), "optimizer": opt_name}


def direction_rows(pack: dict[str, Tensor], key: str) -> dict[int, Tensor]:
    layer_ids = [int(item) for item in pack["layers"].tolist()]
    return {layer: pack[key][row] for row, layer in enumerate(layer_ids)}


def select_layers(pack: dict[str, Tensor], key: str, count: int) -> list[int]:
    layer_ids = [int(item) for item in pack["layers"].tolist()]
    norms = torch.linalg.vector_norm(pack[key], dim=-1)
    order = torch.argsort(norms, descending=True).tolist()
    chosen = []
    for row in order:
        if float(norms[row]) < 1e-4:
            continue
        chosen.append(layer_ids[row])
        if len(chosen) >= count:
            break
    return chosen


def apply_direction_ablation(
    model: nn.Module,
    pack: dict[str, Tensor],
    *,
    max_layers: int,
    writers: tuple[str, ...] = ("mlp",),
) -> dict:
    layers = select_layers(pack, "mlp", max_layers)
    mlp_rows = direction_rows(pack, "mlp")
    residual_rows = direction_rows(pack, "residual")
    decoder = decoder_layers(model)
    residuals = []
    for layer in layers:
        if "mlp" in writers:
            residuals.append(orthogonalize_module(decoder[layer].mlp.down_proj, mlp_rows[layer]))
        if "attn" in writers:
            residuals.append(orthogonalize_module(decoder[layer].self_attn.o_proj, residual_rows[layer]))
    return {"layers": layers, "writer_residuals": residuals, "writers": list(writers)}


def apply_steering_bakein(
    model: nn.Module,
    pack: dict[str, Tensor],
    sequences: list[Tensor],
    ledger: PassLedger,
    *,
    alpha: float,
    max_layers: int,
) -> dict:
    layers = select_layers(pack, "mlp", max_layers)
    mlp_rows = direction_rows(pack, "mlp")
    decoder = decoder_layers(model)
    for layer in layers:
        linear = decoder[layer].mlp.down_proj
        keys, _values = collect_linear_io(model, linear, sequences, ledger)
        mean_input = keys.mean(dim=1)
        with torch.no_grad():
            updated = bake_steering(linear.weight.data, mlp_rows[layer], alpha, mean_input.to(linear.weight.device))
            linear.weight.data.copy_(updated)
    return {"layers": layers, "alpha": float(alpha)}
