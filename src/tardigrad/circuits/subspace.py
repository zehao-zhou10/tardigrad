"""Low-rank residual subspaces spanning multiple layers (DAS-style)."""

from __future__ import annotations

import random

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import decoder_layers, model_dims
from tardigrad.edit.localize import TokenBatch, sequence_score
from tardigrad.circuits.patching import item_baseline_score
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.circuits.units import CircuitUnit


def _layer_residual(model: nn.Module, input_ids: Tensor, layer: int) -> Tensor:
    layers = decoder_layers(model)
    saved: dict[str, Tensor] = {}

    def post(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        saved["y"] = hidden.detach()

    handle = layers[int(layer)].register_forward_hook(post)
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        ids = ids.to(next(model.parameters()).device)
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        handle.remove()
    return saved["y"]


def fit_subspace(
    model: nn.Module,
    items: list[TokenBatch],
    layers: list[int],
    *,
    rank: int,
    seed: int,
    progress=None,
    progress_every: int = 1,
) -> dict:
    """PCA on clean-minus-corrupt residual differences at selected layers."""
    torch.manual_seed(int(seed))
    dims = model_dims(model)
    rank = max(1, min(int(rank), dims.hidden))
    basis: dict[str, list[list[float]]] = {}
    for layer_idx, layer in enumerate(layers):
        if progress is not None and (layer_idx % max(1, progress_every) == 0 or layer_idx == len(layers) - 1):
            progress(
                "discovery_subspace_layer",
                layer=int(layer),
                layer_index=layer_idx + 1,
                n_layers=len(layers),
                n_items=len(items),
            )
        diffs: list[Tensor] = []
        for item in items:
            clean = _layer_residual(model, item.input_ids, layer)[0].float().cpu()
            corrupt = _layer_residual(model, item.corrupted_ids, layer)[0].float().cpu()
            width = min(clean.shape[0], corrupt.shape[0])
            diffs.append((clean[:width] - corrupt[:width]).reshape(-1, dims.hidden).mean(dim=0))
        if not diffs:
            continue
        stack = torch.stack(diffs, dim=0)
        stack = stack - stack.mean(dim=0, keepdim=True)
        if stack.shape[0] == 1:
            vec = stack[0]
            vec = vec / torch.linalg.vector_norm(vec).clamp(min=1e-6)
            basis[str(layer)] = [vec.tolist()]
            continue
        _u, _s, vh = torch.linalg.svd(stack, full_matrices=False)
        take = vh[:rank]
        basis[str(layer)] = [row.tolist() for row in take]
    return {"rank": rank, "layers": [int(layer) for layer in layers], "directions": basis}


class SubspaceAdapter(nn.Module):
    """Adds a low-rank residual correction along fitted directions."""

    def __init__(self, subspace: dict) -> None:
        super().__init__()
        self.layers = [int(layer) for layer in subspace.get("layers") or []]
        self.rank = int(subspace.get("rank") or 1)
        directions = subspace.get("directions") or {}
        self.coeff = nn.ParameterDict()
        self.directions: dict[str, Tensor] = {}
        for layer in self.layers:
            rows = directions.get(str(layer)) or []
            if not rows:
                continue
            mat = torch.tensor(rows, dtype=torch.float32)
            if mat.shape[0] > self.rank:
                mat = mat[: self.rank]
            self.directions[str(layer)] = mat
            self.coeff[str(layer)] = nn.Parameter(torch.zeros(mat.shape[0]))

    def delta(self, layer: int, hidden: Tensor) -> Tensor:
        key = str(layer)
        if key not in self.directions or key not in self.coeff:
            return torch.zeros_like(hidden)
        dirs = self.directions[key].to(device=hidden.device, dtype=hidden.dtype)
        coeff = self.coeff[key].to(device=hidden.device, dtype=hidden.dtype)
        out = torch.zeros_like(hidden)
        for index in range(dirs.shape[0]):
            direction = dirs[index]
            direction = direction / torch.linalg.vector_norm(direction).clamp(min=1e-6)
            proj = (hidden * direction).sum(dim=-1, keepdim=True)
            out = out + coeff[index] * proj * direction
        return out


def install_subspace_hooks(model: nn.Module, adapter: SubspaceAdapter) -> list:
    handles = []

    def make_hook(layer_index):
        def post(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            updated = hidden + adapter.delta(layer_index, hidden)
            if isinstance(output, tuple):
                return (updated,) + tuple(output[1:])
            return updated

        return post

    for layer in adapter.layers:
        handles.append(decoder_layers(model)[layer].register_forward_hook(make_hook(layer)))
    return handles


def discover_subspace_global(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    rank: int,
    seed: int,
    neuron_group_size: int,
    progress=None,
    progress_every: int = 1,
) -> tuple[CircuitStructure, dict]:
    layers = sorted({unit.layer for unit in units})
    if progress is not None:
        progress("discovery_subspace_fit_start", n_layers=len(layers), n_items=len(items), rank=int(rank))
    sub = fit_subspace(
        model,
        items,
        layers,
        rank=rank,
        seed=seed,
        progress=progress,
        progress_every=progress_every,
    )
    adapter = SubspaceAdapter(sub)
    handles = install_subspace_hooks(model, adapter)
    scores: list[float] = []
    try:
        for item in items:
            scores.append(item_baseline_score(model, item, ledger))
            ledger.note_forward(int(item.input_ids.numel()))
    finally:
        for handle in handles:
            handle.remove()
    structure = CircuitStructure(
        "low_rank_subspace",
        subspace=sub,
        meta={"mean_score": sum(scores) / max(1, len(scores))},
    )
    return structure, sub


def random_subspace_like(sub: dict, *, seed: int, hidden: int) -> dict:
    rng = random.Random(int(seed))
    rank = int(sub.get("rank") or 1)
    layers = list(sub.get("layers") or [])
    directions = {}
    for layer in layers:
        rows = []
        for _ in range(rank):
            vec = [rng.gauss(0, 1) for _ in range(hidden)]
            norm = sum(value * value for value in vec) ** 0.5
            rows.append([value / max(norm, 1e-6) for value in vec])
        directions[str(layer)] = rows
    return {"rank": rank, "layers": layers, "directions": directions}


def train_subspace(
    model: nn.Module,
    adapter: SubspaceAdapter,
    batches: list[dict],
    ledger: PassLedger,
    *,
    steps: int,
    lr: float,
    optimizer: str = "adam",
) -> list[float]:
    if optimizer == "adam":
        opt = torch.optim.Adam(adapter.parameters(), lr=float(lr), weight_decay=0.0)
    else:
        opt = torch.optim.SGD(adapter.parameters(), lr=float(lr), weight_decay=0.0)
    handles = install_subspace_hooks(model, adapter)
    device = next(model.parameters()).device
    was = model.training
    model.train()
    losses: list[float] = []
    try:
        for _step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            total = None
            tokens = 0
            for batch in batches:
                ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                if ids.dim() == 1:
                    ids = ids.unsqueeze(0)
                    labels = labels.unsqueeze(0)
                out = model(input_ids=ids, labels=labels)
                total = out.loss if total is None else total + out.loss
                tokens += int((labels != -100).sum().item())
            assert total is not None
            total = total / len(batches)
            total.backward()
            opt.step()
            ledger.note_forward(tokens)
            ledger.note_backward(tokens)
            ledger.optimizer_steps += 1
            losses.append(float(total.detach().cpu()))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was)
    return losses


def subspace_trainable_numel(subspace: dict) -> int:
    """Trainable scalars: one coefficient per direction per layer."""
    directions = subspace.get("directions") or {}
    total = 0
    for rows in directions.values():
        total += len(rows)
    return int(total)


def reinit_subspace(
    adapter: SubspaceAdapter,
    *,
    mode: str,
    seed: int,
    reinit_directions: bool = False,
) -> None:
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    with torch.no_grad():
        for key in adapter.coeff:
            param = adapter.coeff[key]
            if mode == "zero":
                param.zero_()
            elif mode == "scaled":
                param.mul_(0.01)
            elif mode == "keep":
                continue
            else:
                param.normal_(0.0, 0.02, generator=rng)
        if reinit_directions and mode not in ("keep",):
            for key in adapter.directions:
                mat = adapter.directions[key]
                fresh = torch.empty_like(mat)
                torch.nn.init.orthogonal_(fresh, generator=rng)
                adapter.directions[key].copy_(fresh)
