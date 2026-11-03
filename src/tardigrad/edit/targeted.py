"""Map-guided targeted training.

Train only the components named by an importance map, a behaviour-target
localization, or an SAE layer. Everything else stays frozen. A LoRA on
those same slices is the other selected-arm mode.

Two controls use the same step count. One trains the same number of
random components. The other is a LoRA on every layer, at the rank whose
parameter count is closest to the selected arm.

The screen scores the saved weights with the regression guard. Trade-off
mode is opt-in through ``edit.guard``. The judgement split is val.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import Component, decoder_layers, model_dims, parameter_count, snapshot_state, restore_state
from tardigrad.edit.data import assert_allowed_split
from tardigrad.edit.guard import regression_guard, tradeoff_guard
from tardigrad.edit.heal import mix_batches
from tardigrad.edit.proposer import parse_component_name

HEAD_PARTS = ("q", "k", "v", "o")
MLP_PARTS = ("gate", "up", "down")
LORA_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


@dataclass(frozen=True)
class TrainTarget:
    component: Component
    parts: tuple[str, ...] = ()


def normalize_target(target: TrainTarget) -> TrainTarget:
    if target.parts:
        return target
    kind = target.component.kind
    if kind == "head":
        return TrainTarget(target.component, HEAD_PARTS)
    if kind == "mlp":
        return TrainTarget(target.component, MLP_PARTS)
    return target


def _param_name(model: nn.Module, layer: int, module_path: str) -> str:
    suffix = f"layers.{int(layer)}.{module_path}.weight"
    for name in model.state_dict():
        if name.endswith(suffix):
            return name
    raise KeyError(suffix)


def _unique(slices: list[tuple[int, int]]) -> list[tuple[int, int]]:
    found: list[tuple[int, int]] = []
    for item in slices:
        if item not in found:
            found.append(item)
    return found


def _head_slices(dims, head: int) -> tuple[tuple[int, int], tuple[int, int]]:
    query = (int(head) * dims.head_dim, (int(head) + 1) * dims.head_dim)
    group = max(1, dims.n_heads // max(1, dims.n_kv_heads))
    kv_head = int(head) // group
    kv = (kv_head * dims.head_dim, (kv_head + 1) * dims.head_dim)
    return query, kv


def slice_plan(model: nn.Module, targets: list[TrainTarget]) -> dict[str, dict]:
    """Parameters and row or column slices that may receive a gradient.

    A head includes q, k, v, and o. k and v use the GQA head.
    """
    dims = model_dims(model)
    plan: dict[str, dict] = {}
    for raw in targets:
        target = normalize_target(raw)
        comp = target.component
        if comp.kind == "layer":
            prefix = f"layers.{comp.layer}."
            for name, _param in model.named_parameters():
                if prefix in name and name.endswith(".weight"):
                    plan[name] = {"slices": None, "axis": None}
            continue
        if comp.kind == "mlp":
            for part in target.parts:
                if part not in MLP_PARTS:
                    raise ValueError(f"unknown MLP part: {part}")
                name = _param_name(model, comp.layer, f"mlp.{part}_proj")
                plan[name] = {"slices": None, "axis": None}
            continue
        query, kv = _head_slices(dims, int(comp.head))
        part_spec = {
            "q": ("self_attn.q_proj", query, 0),
            "k": ("self_attn.k_proj", kv, 0),
            "v": ("self_attn.v_proj", kv, 0),
            "o": ("self_attn.o_proj", query, 1),
        }
        for part in target.parts:
            if part not in part_spec:
                raise ValueError(f"unknown head part: {part}")
            path, bounds, axis = part_spec[part]
            name = _param_name(model, comp.layer, path)
            current = plan.setdefault(name, {"slices": [], "axis": axis})
            if current["slices"] is None:
                continue
            current["slices"].append(bounds)
            current["slices"] = _unique(current["slices"])
    return plan


def trainable_numel(model: nn.Module, targets: list[TrainTarget]) -> int:
    params = dict(model.named_parameters())
    total = 0
    for name, spec in slice_plan(model, targets).items():
        weight = params[name]
        slices = spec["slices"]
        if not slices:
            total += int(weight.numel())
            continue
        span = sum(end - start for start, end in slices)
        if int(spec["axis"]) == 0:
            total += span * int(weight.shape[1])
        else:
            total += int(weight.shape[0]) * span
    return int(total)


def _keep_mask(grad: Tensor, slices: list[tuple[int, int]], axis: int) -> Tensor:
    masked = torch.zeros_like(grad)
    for start, end in slices:
        if axis == 0:
            masked[start:end] = grad[start:end]
        else:
            masked[:, start:end] = grad[:, start:end]
    return masked


def matched_random(model: nn.Module, targets: list[TrainTarget], seed: int) -> list[TrainTarget]:
    """Same kinds and the same part list. Prefer components that are not selected."""
    dims = model_dims(model)
    rng = random.Random(int(seed))
    used = {(item.component.kind, item.component.layer, item.component.head) for item in targets}
    pools: dict[str, list[Component]] = {"head": [], "mlp": [], "layer": []}
    for layer in range(dims.n_layers):
        for head in range(dims.n_heads):
            pools["head"].append(Component("head", layer, head))
        pools["mlp"].append(Component("mlp", layer))
        pools["layer"].append(Component("layer", layer))
    chosen: list[TrainTarget] = []
    for raw in targets:
        target = normalize_target(raw)
        kind = target.component.kind
        free = [comp for comp in pools[kind] if (comp.kind, comp.layer, comp.head) not in used]
        source = free or pools[kind]
        pick = rng.choice(source)
        used.add((pick.kind, pick.layer, pick.head))
        chosen.append(TrainTarget(pick, target.parts))
    return chosen


def _linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    found = []
    layers = decoder_layers(model)
    named = dict(model.named_modules())
    for index, _block in enumerate(layers):
        for path in LORA_MODULES:
            suffix = f"layers.{index}.{path}"
            for name, module in named.items():
                if name.endswith(suffix) and isinstance(module, nn.Linear):
                    found.append((name, module))
    return found


def lora_parameter_count(model: nn.Module, rank: int) -> int:
    """Trainable count of a standard LoRA on q, k, v, o, and the MLP."""
    total = 0
    width = max(1, int(rank))
    for _name, linear in _linears(model):
        out, inn = int(linear.weight.shape[0]), int(linear.weight.shape[1])
        total += width * (out + inn)
    return int(total)


def match_lora_rank(model: nn.Module, budget: int, *, max_rank: int = 32) -> int:
    """Rank whose parameter count is closest to ``budget``. Rank stays at least 1."""
    best = 1
    best_gap = abs(lora_parameter_count(model, 1) - int(budget))
    for rank in range(2, max(2, int(max_rank) + 1)):
        gap = abs(lora_parameter_count(model, rank) - int(budget))
        if gap < best_gap:
            best = rank
            best_gap = gap
    return int(best)


def _batch_loss(model: nn.Module, batch: dict) -> tuple[Tensor, int]:
    device = next(model.parameters()).device
    ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
        labels = labels.unsqueeze(0)
    output = model(input_ids=ids, labels=labels)
    tokens = int((labels != -100).sum().item())
    return output.loss, tokens


def _run_steps(model: nn.Module, batches: list[dict], optimizer, trainable: list[nn.Parameter], ledger: PassLedger, steps: int) -> list[float]:
    if steps < 1:
        raise ValueError("steps must be positive")
    if not batches:
        raise ValueError("targeted training needs a batch")
    was = model.training
    model.train()
    losses = []
    try:
        for _step in range(int(steps)):
            optimizer.zero_grad(set_to_none=True)
            total = None
            tokens = 0
            for batch in batches:
                loss, count = _batch_loss(model, batch)
                total = loss if total is None else total + loss
                tokens += count
            assert total is not None
            total = total / len(batches)
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            ledger.note_forward(tokens)
            ledger.note_backward(tokens)
            ledger.optimizer_steps += 1
            losses.append(float(total.detach().float().cpu()))
    finally:
        model.train(was)
    return losses


def _optimizer(name: str, params, lr: float) -> torch.optim.Optimizer:
    """Adam or SGD. Weight decay stays zero so a masked slice cannot decay."""
    opt_name = str(name or "adam")
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=float(lr), weight_decay=0.0)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=float(lr), weight_decay=0.0)
    raise ValueError(f"unknown optimizer: {opt_name}")


def train_selected(
    model: nn.Module,
    batches: list[dict],
    targets: list[TrainTarget],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    optimizer: str = "adam",
) -> dict:
    """Adam on the selected slices. Frozen values stay bitwise equal.

    SGD with a global grad clip of 1 barely moves a wide slice at the usual
    learning rate. Adam is the default. Pass ``sgd`` to compare.
    """
    params = dict(model.named_parameters())
    plan = slice_plan(model, targets)
    if not plan:
        raise ValueError("targeted training selected no parameters")
    for param in model.parameters():
        param.requires_grad = False
    handles = []
    trainable = []
    try:
        for name, spec in plan.items():
            param = params[name]
            param.requires_grad = True
            trainable.append(param)
            slices = spec["slices"]
            if slices:
                axis = int(spec["axis"])
                handles.append(param.register_hook(lambda grad, slices=slices, axis=axis: _keep_mask(grad, slices, axis)))
        opt = _optimizer(optimizer, trainable, lr)
        losses = _run_steps(model, batches, opt, trainable, ledger, steps)
    finally:
        for handle in handles:
            handle.remove()
        for param in model.parameters():
            param.requires_grad = True
    return {
        "losses": losses,
        "trainable": trainable_numel(model, targets),
        "parameters": sorted(plan),
        "optimizer": str(optimizer or "adam"),
    }


def _adapter_mask(adapter: dict) -> None:
    slices = adapter["slices"]
    if not slices:
        return
    with torch.no_grad():
        if int(adapter["axis"]) == 0:
            keep = torch.zeros(adapter["B"].shape[0], device=adapter["B"].device, dtype=adapter["B"].dtype)
            for start, end in slices:
                keep[start:end] = 1
            adapter["B"].mul_(keep.unsqueeze(1))
        else:
            keep = torch.zeros(adapter["A"].shape[1], device=adapter["A"].device, dtype=adapter["A"].dtype)
            for start, end in slices:
                keep[start:end] = 1
            adapter["A"].mul_(keep.unsqueeze(0))


def train_lora(
    model: nn.Module,
    batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    rank: int,
    plan: dict[str, dict] | None = None,
    merge: bool = True,
    optimizer: str = "adam",
) -> dict:
    """LoRA on the planned linears, or on every layer when ``plan`` is omitted.

    The base weight stays put until ``merge`` writes ``B @ A`` into it.
    Extra adapter parameters are not saved on the student.
    """
    named = dict(model.named_parameters())
    modules = dict(model.named_modules())
    if plan is None:
        chosen = [(name + ".weight", linear) for name, linear in _linears(model)]
    else:
        chosen = []
        for name in plan:
            module_name = name[: -len(".weight")] if name.endswith(".weight") else name
            module = modules.get(module_name)
            if isinstance(module, nn.Linear):
                chosen.append((name if name.endswith(".weight") else name + ".weight", module))
    if not chosen:
        raise ValueError("LoRA selected no linears")
    for param in model.parameters():
        param.requires_grad = False
    adapters = []
    handles = []
    trainable: list[nn.Parameter] = []
    try:
        for name, linear in chosen:
            spec = None if plan is None else plan.get(name)
            out, inn = int(linear.weight.shape[0]), int(linear.weight.shape[1])
            device = linear.weight.device
            dtype = linear.weight.dtype
            adapter = {
                "name": name,
                "A": nn.Parameter(torch.empty(int(rank), inn, device=device, dtype=dtype)),
                "B": nn.Parameter(torch.zeros(out, int(rank), device=device, dtype=dtype)),
                "slices": None if spec is None else spec.get("slices"),
                "axis": None if spec is None else spec.get("axis"),
            }
            nn.init.kaiming_uniform_(adapter["A"])
            _adapter_mask(adapter)
            adapters.append(adapter)
            trainable.extend([adapter["A"], adapter["B"]])

            def hook(module, args, output, adapter=adapter):
                hidden = args[0]
                delta = (hidden.float() @ adapter["A"].float().transpose(0, 1)) @ adapter["B"].float().transpose(0, 1)
                base = output[0] if isinstance(output, tuple) else output
                updated = (base.float() + delta).to(dtype=base.dtype)
                if isinstance(output, tuple):
                    return (updated,) + tuple(output[1:])
                return updated

            handles.append(linear.register_forward_hook(hook))
        opt = _optimizer(optimizer, trainable, lr)
        # Mask after each step so a disallowed slice cannot drift.
        losses = []
        was = model.training
        model.train()
        try:
            for _step in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                total = None
                tokens = 0
                for batch in batches:
                    loss, count = _batch_loss(model, batch)
                    total = loss if total is None else total + loss
                    tokens += count
                assert total is not None
                total = total / len(batches)
                total.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                for adapter in adapters:
                    _adapter_mask(adapter)
                ledger.note_forward(tokens)
                ledger.note_backward(tokens)
                ledger.optimizer_steps += 1
                losses.append(float(total.detach().float().cpu()))
        finally:
            model.train(was)
        if merge:
            with torch.no_grad():
                for adapter in adapters:
                    weight = named[adapter["name"]]
                    update = adapter["B"].detach() @ adapter["A"].detach()
                    weight.add_(update.to(dtype=weight.dtype))
        count = sum(int(item["A"].numel()) + int(item["B"].numel()) for item in adapters)
        return {
            "losses": losses,
            "trainable": int(count),
            "rank": int(rank),
            "merged": bool(merge),
            "optimizer": str(optimizer or "adam"),
        }
    finally:
        for handle in handles:
            handle.remove()
        for param in model.parameters():
            param.requires_grad = True


def targets_from_spec(spec: dict, rows: list[dict] | None = None) -> list[TrainTarget]:
    """Names, head rows, MLP layers, SAE layers, or importance-map rows."""
    parts = tuple(str(item) for item in (spec.get("parts") or []))
    found: list[TrainTarget] = []
    for name in spec.get("components") or []:
        comp = parse_component_name(str(name))
        if comp is None:
            raise ValueError(f"unknown component {name}")
        found.append(TrainTarget(comp, parts))
    for row in spec.get("heads") or []:
        found.append(TrainTarget(Component("head", int(row["layer"]), int(row["head"])), tuple(row.get("parts") or parts)))
    for layer in spec.get("mlps") or []:
        found.append(TrainTarget(Component("mlp", int(layer)), tuple(part for part in parts if part in MLP_PARTS)))
    for layer in spec.get("sae_layers") or []:
        found.append(TrainTarget(Component("mlp", int(layer)), MLP_PARTS))
    if found:
        return found
    for row in rows or []:
        head = row.get("head")
        found.append(TrainTarget(Component(str(row["kind"]), int(row["layer"]), None if head is None else int(head)), parts))
    return found


def judge_targeted(
    baseline: dict[str, list[float]],
    edited: dict[str, list[float]],
    higher_better: dict[str, bool],
    *,
    guard: str = "regression",
    control: dict[str, list[float]] | None = None,
    config: dict | None = None,
    split: str = "val",
) -> dict:
    """Regression guard, plus the facts trade-off when ``guard`` is tradeoff.

    ``test``, ``heldout``, and ``held_out`` are rejected. Val is the held-out split.
    """
    assert_allowed_split(split)
    mode = str(guard or "regression")
    if mode not in {"regression", "tradeoff"}:
        raise ValueError(f"unknown guard: {mode}")
    regression = regression_guard(baseline, edited, higher_better)
    result = {
        "split": str(split),
        "guard_mode": mode,
        "regression": regression,
        "advance": bool(regression["advance"]),
    }
    if mode == "tradeoff":
        decision = tradeoff_guard(baseline, edited, control, higher_better, config=config)
        result["tradeoff"] = decision
        result["advance"] = bool(decision["advance"])
    return result


def _copy_scores(score_fn) -> dict[str, list[float]] | None:
    if score_fn is None:
        return None
    scored = score_fn()
    return {str(key): [float(value) for value in values] for key, values in scored.items()}


def run_targeted_train(
    model: nn.Module,
    targets: list[TrainTarget],
    skill_batches: list[dict],
    general_batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    general_frac: float = 0.5,
    seed: int = 0,
    mode: str = "slices",
    split: str = "val",
    wall_seconds: float = 0.0,
    optimizer: str = "adam",
    score_fn=None,
) -> dict:
    """Train the selected arm and the two matched controls. The selected arm stays.

    All three arms use the same optimizer, learning rate, and step count.
    Controls are restored away, so the saved weights are the selected arm.
    ``score_fn`` scores each arm on the held-out split before that arm is restored.
    """
    assert_allowed_split(split)
    name = str(mode or "slices")
    opt_name = str(optimizer or "adam")
    if name not in {"slices", "lora"}:
        raise ValueError(f"unknown targeted mode: {name}")
    mixed = mix_batches(list(general_batches), list(skill_batches), float(general_frac))
    if not mixed:
        raise ValueError("targeted training needs skill data or general text")
    budget = trainable_numel(model, targets)
    random_targets = matched_random(model, targets, seed)
    rank = match_lora_rank(model, budget)
    base = snapshot_state(model)
    keys = list(model.state_dict())

    def hold_scores():
        if score_fn is None:
            return None
        was = model.training
        model.eval()
        try:
            return _copy_scores(score_fn)
        finally:
            model.train(was)

    try:
        if name == "lora":
            selected = train_lora(
                model,
                mixed,
                ledger,
                steps=steps,
                lr=lr,
                rank=rank,
                plan=slice_plan(model, targets),
                merge=True,
                optimizer=opt_name,
            )
        else:
            selected = train_selected(model, mixed, targets, ledger, steps=steps, lr=lr, optimizer=opt_name)
        edited_scores = hold_scores()
        selected_state = snapshot_state(model)
        restore_state(model, base)
        random_detail = train_selected(
            model, mixed, random_targets, ledger, steps=steps, lr=lr, optimizer=opt_name
        )
        random_scores = hold_scores()
        restore_state(model, base)
        lora_detail = train_lora(
            model,
            mixed,
            ledger,
            steps=steps,
            lr=lr,
            rank=rank,
            plan=None,
            merge=True,
            optimizer=opt_name,
        )
        lora_scores = hold_scores()
        restore_state(model, selected_state)
    finally:
        if list(model.state_dict()) != keys:
            restore_state(model, base)
    record = ledger.to_record(
        parameter_count(model),
        objective="targeted_train",
        wall_seconds=float(wall_seconds),
        gpu=next(model.parameters()).device.type == "cuda",
    )
    random_arm = {
        "components": [item.component.name for item in random_targets],
        "count": len(random_targets),
        "trainable": trainable_numel(model, random_targets),
        "steps": int(steps),
        "losses": random_detail["losses"],
    }
    lora_arm = {
        "rank": int(rank),
        "trainable": int(lora_detail["trainable"]),
        "steps": int(steps),
        "losses": lora_detail["losses"],
    }
    if random_scores is not None:
        random_arm["scores"] = random_scores
    if lora_scores is not None:
        lora_arm["scores"] = lora_scores
    result = {
        "op": "targeted_train",
        "changed": True,
        "mode": name,
        "optimizer": opt_name,
        "split": str(split),
        "components": [normalize_target(item).component.name for item in targets],
        "trainable": int(budget),
        "steps": int(steps),
        "losses": selected["losses"],
        "mix": {
            "n_general": len(general_batches),
            "n_skill": len(skill_batches),
            "n_mixed": len(mixed),
            "general_frac": float(general_frac),
        },
        "controls": {"random": random_arm, "lora_all": lora_arm},
        "compute": record,
    }
    if edited_scores is not None:
        result["edited_scores"] = edited_scores
    print(
        f"targeted {opt_name} loss {selected['losses'][0]:.4f}->{selected['losses'][-1]:.4f} "
        f"random {random_detail['losses'][0]:.4f}->{random_detail['losses'][-1]:.4f} "
        f"lora {lora_detail['losses'][0]:.4f}->{lora_detail['losses'][-1]:.4f}",
        flush=True,
    )
    return result
