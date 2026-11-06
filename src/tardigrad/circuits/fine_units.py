"""Fine-grained circuit units: MLP neurons and directions in head/MLP outputs.

The module provides discovery-only direction fitting, activation capture,
mean-ablation and patching for sets of mixed fine units, a cheap attribution
screen, and fine-aware sufficiency/proof helpers. Unit names remain parseable
through :func:`tardigrad.circuits.units.parse_unit_name`.
"""

from __future__ import annotations

import math
import random
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
from torch import Tensor, nn

from tardigrad.circuits.label_free_resume import select_mixed_rank_candidates
from tardigrad.circuits.units import FINE_UNIT_KINDS, CircuitUnit
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import (
    _hidden,
    _replace_hidden,
    attn_out_proj,
    decoder_layers,
    mlp_down_proj,
    mlp_module,
    model_dims,
)
from tardigrad.edit.localize import TokenBatch, sequence_score


@dataclass
class DirectionBasis:
    key: str
    kind: str
    layer: int
    head: int | None
    directions: Tensor  # [rank, d_model], orthonormal rows, float32 CPU
    explained_variance: list[float] = field(default_factory=list)
    total_variance: float = 0.0
    n_samples: int = 0


def site_key(kind: str, layer: int, head: int | None = None) -> str:
    if kind == "head_direction":
        return f"L{layer}.H{head}"
    return f"L{layer}.MLP"


def _head_slice(dims, head: int) -> tuple[int, int]:
    start = int(head) * int(dims.head_dim)
    return start, start + int(dims.head_dim)


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _head_output_weight(model: nn.Module, layer: int, head: int) -> Tensor:
    """o_proj weight slice [d_model, head_dim] for one head (float32)."""
    dims = model_dims(model)
    weight = attn_out_proj(decoder_layers(model)[layer]).weight
    start, end = _head_slice(dims, head)
    return weight[:, start:end].detach().float()


def iter_fine_units(
    model: nn.Module,
    *,
    kinds: tuple[str, ...] | list[str] = FINE_UNIT_KINDS,
    direction_rank: int = 16,
) -> list[CircuitUnit]:
    dims = model_dims(model)
    wanted = set(str(kind) for kind in kinds)
    rank = max(1, int(direction_rank))
    units: list[CircuitUnit] = []
    for layer in range(dims.n_layers):
        if "mlp_neuron" in wanted:
            for neuron in range(dims.intermediate):
                units.append(CircuitUnit("mlp_neuron", layer, index=neuron))
        if "mlp_direction" in wanted:
            for direction in range(rank):
                units.append(CircuitUnit("mlp_direction", layer, index=direction))
        if "head_direction" in wanted:
            for head in range(dims.n_heads):
                for direction in range(rank):
                    units.append(
                        CircuitUnit("head_direction", layer, head=head, index=direction)
                    )
    return units


def fine_units_for_granularity(
    model: nn.Module,
    granularity: str,
    *,
    fine_unit_kinds: tuple[str, ...] | list[str] = FINE_UNIT_KINDS,
    direction_rank: int = 16,
) -> list[CircuitUnit]:
    granularity = str(granularity or "component")
    if granularity == "component":
        return []
    if granularity == "neuron":
        allowed = ("mlp_neuron",)
    elif granularity == "direction":
        allowed = ("head_direction", "mlp_direction")
    else:
        allowed = tuple(str(kind) for kind in fine_unit_kinds)
    kinds = [kind for kind in FINE_UNIT_KINDS if kind in set(allowed)]
    return iter_fine_units(model, kinds=kinds, direction_rank=direction_rank)


# ---------------------------------------------------------------- direction fit


def fit_direction_bases(
    model: nn.Module,
    items: list[TokenBatch],
    *,
    kinds: tuple[str, ...] | list[str] = ("head_direction", "mlp_direction"),
    direction_rank: int = 16,
    progress=None,
    progress_every: int = 1,
) -> dict[str, DirectionBasis]:
    """Fit centered SVD/PCA bases on DISCOVERY items only.

    Directions are defined on (i) each head's contribution to the residual
    (head output through its o_proj slice) and (ii) each MLP output. Uses a
    streaming covariance (scatter) so memory stays at ``O(sites * d_model^2)``.
    """
    wanted = set(str(kind) for kind in kinds)
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    hidden = int(dims.hidden)
    rank = max(1, int(direction_rank))
    want_heads = "head_direction" in wanted
    want_mlp = "mlp_direction" in wanted
    if not want_heads and not want_mlp:
        return {}
    stats: dict[str, dict[str, Any]] = {}
    head_weights: dict[tuple[int, int], Tensor] = {}
    for layer in range(dims.n_layers):
        if want_mlp:
            key = site_key("mlp_direction", layer)
            stats[key] = {
                "kind": "mlp_direction",
                "layer": layer,
                "head": None,
                "count": 0,
                "sum": torch.zeros(hidden, device=device, dtype=torch.float32),
                "scatter": torch.zeros((hidden, hidden), device=device, dtype=torch.float32),
            }
        if want_heads:
            for head in range(dims.n_heads):
                key = site_key("head_direction", layer, head)
                stats[key] = {
                    "kind": "head_direction",
                    "layer": layer,
                    "head": head,
                    "count": 0,
                    "sum": torch.zeros(hidden, device=device, dtype=torch.float32),
                    "scatter": torch.zeros((hidden, hidden), device=device, dtype=torch.float32),
                }
                head_weights[(layer, head)] = _head_output_weight(model, layer, head).to(device)

    handles = []
    for layer in range(dims.n_layers):
        if want_mlp:
            key = site_key("mlp_direction", layer)

            def mlp_post(module, args, output, key=key):
                values = _hidden(output).detach().float()[0]
                _accumulate(stats[key], values)
                return output

            handles.append(mlp_module(layers[layer]).register_forward_hook(mlp_post))
        if want_heads:
            def head_pre(module, args, layer=layer):
                source = args[0].detach().float()[0]
                for head in range(dims.n_heads):
                    key = site_key("head_direction", layer, head)
                    start, end = _head_slice(dims, head)
                    contribution = source[:, start:end] @ head_weights[(layer, head)].transpose(0, 1)
                    _accumulate(stats[key], contribution)
                return None

            handles.append(attn_out_proj(layers[layer]).register_forward_pre_hook(head_pre))
    heartbeat = max(1, int(progress_every))
    try:
        with torch.no_grad():
            for index, item in enumerate(items):
                ids = item.input_ids if item.input_ids.dim() == 2 else item.input_ids.unsqueeze(0)
                model(input_ids=ids.to(device))
                if progress is not None and index % heartbeat == 0:
                    progress(
                        "label_free_fit_directions",
                        item=index + 1,
                        n_items=len(items),
                        n_sites=len(stats),
                    )
    finally:
        for handle in handles:
            handle.remove()

    bases: dict[str, DirectionBasis] = {}
    for key, entry in stats.items():
        count = int(entry["count"])
        if count < 2:
            continue
        mean = entry["sum"] / count
        scatter = entry["scatter"] / count - torch.outer(mean, mean)
        scatter = 0.5 * (scatter + scatter.transpose(0, 1))
        eigenvalues, eigenvectors = torch.linalg.eigh(scatter)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order].clamp_min(0.0)
        eigenvectors = eigenvectors[:, order]
        take = min(rank, eigenvectors.shape[1])
        directions = eigenvectors[:, :take].transpose(0, 1).contiguous().float().cpu()
        total = float(eigenvalues.sum())
        explained = (
            [float(value) / total for value in eigenvalues[:take]] if total > 1e-12 else []
        )
        bases[key] = DirectionBasis(
            key=key,
            kind=str(entry["kind"]),
            layer=int(entry["layer"]),
            head=entry["head"],
            directions=directions,
            explained_variance=explained,
            total_variance=total,
            n_samples=count,
        )
    return bases


def _accumulate(stats: dict[str, Any], values: Tensor) -> None:
    if values.numel() == 0:
        return
    stats["count"] = int(stats["count"]) + int(values.shape[0])
    stats["sum"] += values.sum(dim=0)
    stats["scatter"] += values.transpose(0, 1) @ values


def direction_bases_summary(bases: dict[str, DirectionBasis]) -> dict[str, Any]:
    return {
        key: {
            "kind": basis.kind,
            "layer": basis.layer,
            "head": basis.head,
            "rank": int(basis.directions.shape[0]),
            "n_samples": int(basis.n_samples),
            "explained_variance": [round(value, 6) for value in basis.explained_variance],
            "total_variance": float(basis.total_variance),
        }
        for key, basis in sorted(bases.items())
    }


def save_direction_bases(bases: dict[str, DirectionBasis], path) -> None:
    payload = {
        key: {
            "key": basis.key,
            "kind": basis.kind,
            "layer": basis.layer,
            "head": basis.head,
            "directions": basis.directions.cpu(),
            "explained_variance": list(basis.explained_variance),
            "total_variance": basis.total_variance,
            "n_samples": basis.n_samples,
        }
        for key, basis in bases.items()
    }
    torch.save(payload, path)


# ------------------------------------------------------------- capture / patch


def _basis_for(unit: CircuitUnit, bases: dict[str, DirectionBasis]) -> DirectionBasis | None:
    return bases.get(site_key(unit.kind, unit.layer, unit.head))


def _as_positions(values: Tensor, length: int, *, device, dtype) -> Tensor:
    flat = values.to(device=device, dtype=dtype).reshape(-1)
    if flat.numel() == 1:
        return flat.expand(int(length))
    return flat[: int(length)]


def capture_fine_activations(
    model: nn.Module,
    input_ids: Tensor,
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
) -> dict[str, Tensor]:
    """Capture neuron values / direction coefficients for fine units."""
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    saved: dict[str, Tensor] = {}
    by_layer_neuron: dict[int, list[CircuitUnit]] = {}
    by_layer_mlp: dict[int, list[CircuitUnit]] = {}
    by_head: dict[tuple[int, int], list[CircuitUnit]] = {}
    for unit in units:
        if unit.kind == "mlp_neuron":
            by_layer_neuron.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "mlp_direction":
            by_layer_mlp.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "head_direction":
            by_head.setdefault((unit.layer, int(unit.head)), []).append(unit)

    handles = []

    def mlp_post(layer):
        def post(module, args, output):
            hidden = _hidden(output).detach().float()
            for unit in by_layer_mlp.get(layer, []):
                basis = _basis_for(unit, bases)
                if basis is None:
                    continue
                direction = basis.directions[int(unit.index)].to(hidden.device)
                saved[unit.name] = (hidden @ direction).cpu()
            return output

        return post

    def head_pre(layer):
        def pre(module, args):
            source = args[0].detach().float()
            for head in range(dims.n_heads):
                head_units = by_head.get((layer, head), [])
                if not head_units:
                    continue
                start, end = _head_slice(dims, head)
                weight = _head_output_weight(model, layer, head).to(device)
                contribution = source[..., start:end] @ weight.transpose(0, 1)
                for unit in head_units:
                    basis = _basis_for(unit, bases)
                    if basis is None:
                        continue
                    direction = basis.directions[int(unit.index)].to(contribution.device)
                    saved[unit.name] = (contribution @ direction).cpu()
            return None

        return pre

    def down_pre(layer):
        def pre(module, args):
            values = args[0].detach().float()
            for unit in by_layer_neuron.get(layer, []):
                saved[unit.name] = values[..., int(unit.index)].cpu()
            return None

        return pre

    for layer in sorted(set(by_layer_mlp) | set(by_layer_neuron)):
        if layer in by_layer_mlp:
            handles.append(mlp_module(layers[layer]).register_forward_hook(mlp_post(layer)))
        if layer in by_layer_neuron:
            handles.append(mlp_down_proj(layers[layer]).register_forward_pre_hook(down_pre(layer)))
    for layer in sorted({key[0] for key in by_head}):
        handles.append(attn_out_proj(layers[layer]).register_forward_pre_hook(head_pre(layer)))
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        with torch.no_grad():
            model(input_ids=ids.to(device))
    finally:
        for handle in handles:
            handle.remove()
    return saved


def fine_unit_means(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
    *,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Tensor]:
    """Mean value/coefficient of each fine unit over the discovery data."""
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    by_neuron: dict[int, list[CircuitUnit]] = {}
    by_mlp: dict[int, list[CircuitUnit]] = {}
    by_head: dict[tuple[int, int], list[CircuitUnit]] = {}
    for unit in units:
        if unit.kind == "mlp_neuron":
            by_neuron.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "mlp_direction":
            by_mlp.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "head_direction":
            by_head.setdefault((unit.layer, int(unit.head)), []).append(unit)

    totals: dict[str, Tensor] = {
        unit.name: torch.zeros((), dtype=torch.float64, device="cpu")
        for unit in units
    }
    counts: dict[str, int] = {unit.name: 0 for unit in units}

    handles = []

    def mlp_post(layer):
        def post(module, args, output):
            hidden = _hidden(output).detach().float()
            for unit in by_mlp.get(layer, []):
                basis = _basis_for(unit, bases)
                if basis is None:
                    continue
                direction = basis.directions[int(unit.index)].to(device)
                coefficients = hidden @ direction
                totals[unit.name] += coefficients.sum().cpu().double()
                counts[unit.name] += int(coefficients.numel())
            return output

        return post

    def head_pre(layer):
        def pre(module, args):
            source = args[0].detach().float()
            for head in range(dims.n_heads):
                head_units = by_head.get((layer, head), [])
                if not head_units:
                    continue
                start, end = _head_slice(dims, head)
                weight = _head_output_weight(model, layer, head).to(device)
                contribution = source[..., start:end] @ weight.transpose(0, 1)
                for unit in head_units:
                    basis = _basis_for(unit, bases)
                    if basis is None:
                        continue
                    direction = basis.directions[int(unit.index)].to(device)
                    coefficients = contribution @ direction
                    totals[unit.name] += coefficients.sum().cpu().double()
                    counts[unit.name] += int(coefficients.numel())
            return None

        return pre

    def down_pre(layer):
        def pre(module, args):
            values = args[0].detach().float()
            for unit in by_neuron.get(layer, []):
                coordinate = values[..., int(unit.index)]
                totals[unit.name] += coordinate.sum().cpu().double()
                counts[unit.name] += int(coordinate.numel())
            return None

        return pre

    for layer in sorted(set(by_neuron) | set(by_mlp)):
        if layer in by_mlp:
            handles.append(mlp_module(layers[layer]).register_forward_hook(mlp_post(layer)))
        if layer in by_neuron:
            handles.append(mlp_down_proj(layers[layer]).register_forward_pre_hook(down_pre(layer)))
    for layer in sorted({key[0] for key in by_head}):
        handles.append(attn_out_proj(layers[layer]).register_forward_pre_hook(head_pre(layer)))
    heartbeat = max(1, int(progress_every))
    try:
        with torch.no_grad():
            for index, item in enumerate(items):
                ids = item.input_ids if item.input_ids.dim() == 2 else item.input_ids.unsqueeze(0)
                model(input_ids=ids.to(device))
                if progress is not None and index % heartbeat == 0:
                    progress(
                        "label_free_fine_means",
                        item=index + 1,
                        n_items=len(items),
                        n_units=len(units),
                    )
    finally:
        for handle in handles:
            handle.remove()
    return {
        name: (total / max(1, counts[name])).reshape(()).float()
        for name, total in totals.items()
    }


@contextmanager
def patch_fine_units(
    model: nn.Module,
    patches: dict[str, Tensor],
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
) -> Iterator[None]:
    """Patch any set of mixed fine units in one forward pass."""
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    by_neuron: dict[int, list[CircuitUnit]] = {}
    by_mlp: dict[int, list[CircuitUnit]] = {}
    by_head: dict[tuple[int, int], list[CircuitUnit]] = {}
    for unit in units:
        if unit.name not in patches:
            continue
        if unit.kind == "mlp_neuron":
            by_neuron.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "mlp_direction":
            by_mlp.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "head_direction":
            by_head.setdefault((unit.layer, int(unit.head)), []).append(unit)
    handles = []

    def down_pre(layer):
        def pre(module, args):
            source = args[0]
            updated = source.clone()
            width = int(updated.shape[-2])
            for unit in by_neuron.get(layer, []):
                values = _as_positions(
                    patches[unit.name], width, device=updated.device, dtype=updated.dtype
                )
                updated[..., :width, int(unit.index)] = values
            return (updated, *args[1:])

        return pre

    def mlp_post(layer):
        def post(module, args, output):
            units = by_mlp.get(layer, [])
            if not units:
                return output
            hidden = _hidden(output)
            # Every coefficient is measured on the ORIGINAL hidden and the
            # corrections are summed before a single write. Measuring against
            # an already-patched tensor makes a two-unit site order dependent,
            # and patching a unit with its own captured value then fails to
            # reproduce the input (logit shift ~0.25).
            base = hidden.float()
            width = int(base.shape[-2])
            delta = None
            for unit in units:
                basis = _basis_for(unit, bases)
                if basis is None:
                    continue
                direction = basis.directions[int(unit.index)].to(
                    device=base.device, dtype=base.dtype
                )
                coefficient = (base * direction).sum(dim=-1)
                target = _as_positions(
                    patches[unit.name], width, device=base.device, dtype=base.dtype
                )
                term = (target - coefficient).unsqueeze(-1) * direction
                delta = term if delta is None else delta + term
            if delta is None:
                return output
            return _replace_hidden(output, (base + delta).to(hidden.dtype))

        return post

    def head_pre(layer, head):
        cache: dict[str, Tensor] = {}
        start, end = _head_slice(dims, head)
        weight = _head_output_weight(model, layer, head).to(device)

        def pre(module, args):
            cache["hidden"] = args[0]
            return None

        def post(module, args, output):
            hidden = cache.pop("hidden", None)
            if hidden is None:
                return output
            source = hidden.float()
            original = source[..., start:end] @ weight.transpose(0, 1)
            width = int(original.shape[-2])
            delta = None
            for unit in by_head.get((layer, head), []):
                basis = _basis_for(unit, bases)
                if basis is None:
                    continue
                direction = basis.directions[int(unit.index)].to(
                    device=original.device, dtype=original.dtype
                )
                coefficient = (original * direction).sum(dim=-1)
                target = _as_positions(
                    patches[unit.name], width, device=original.device, dtype=original.dtype
                )
                term = (target - coefficient).unsqueeze(-1) * direction
                delta = term if delta is None else delta + term
            contribution = original if delta is None else original + delta
            hidden_out = _hidden(output)
            patched = hidden_out + (contribution - original).to(hidden_out.dtype)
            return _replace_hidden(output, patched)

        return pre, post

    for layer in sorted(set(by_neuron) | set(by_mlp)):
        if layer in by_neuron:
            handles.append(mlp_down_proj(layers[layer]).register_forward_pre_hook(down_pre(layer)))
        if layer in by_mlp:
            handles.append(mlp_module(layers[layer]).register_forward_hook(mlp_post(layer)))
    for layer, head in sorted(by_head):
        pre, post = head_pre(layer, head)
        handles.append(attn_out_proj(layers[layer]).register_forward_pre_hook(pre))
        handles.append(attn_out_proj(layers[layer]).register_forward_hook(post))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# --------------------------------------------------------------- exact effects


def capture_mlp_inputs(
    model: nn.Module,
    input_ids: Tensor,
) -> dict[int, Tensor]:
    """Corrupt-run down_proj inputs (act_fn(gate)*up) per layer."""
    layers = decoder_layers(model)
    device = _device(model)
    saved: dict[int, Tensor] = {}
    handles = []
    for layer in range(len(layers)):
        def down_pre(module, args, layer=layer):
            saved[layer] = args[0].detach().float().cpu()
            return None

        handles.append(mlp_down_proj(layers[layer]).register_forward_pre_hook(down_pre))
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        with torch.no_grad():
            model(input_ids=ids.to(device))
    finally:
        for handle in handles:
            handle.remove()
    return saved


@contextmanager
def corrupt_component_inputs(
    model: nn.Module,
    component_units: list[CircuitUnit],
    corrupt_acts: dict[str, Tensor],
    mlp_inputs: dict[int, Tensor],
) -> Iterator[None]:
    """Corrupt components at fine hook sites so nested fine restores can act.

    Heads are corrupt at their o_proj input and MLPs at their down_proj input
    (instead of replacing the whole MLP output), which keeps neuron/direction
    restores meaningful inside an otherwise corrupt run.
    """
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    by_layer_heads: dict[int, list[CircuitUnit]] = {}
    by_layer_mlp: dict[int, list[CircuitUnit]] = {}
    for unit in component_units:
        if unit.kind == "head":
            by_layer_heads.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "mlp":
            by_layer_mlp.setdefault(unit.layer, []).append(unit)
    handles = []

    def head_pre(layer):
        def pre(module, args):
            source = args[0]
            updated = source.clone()
            width = int(updated.shape[-2])
            for unit in by_layer_heads.get(layer, []):
                patch = corrupt_acts.get(unit.name)
                if patch is None:
                    continue
                start, end = _head_slice(dims, int(unit.head))
                usable = min(width, int(patch.shape[-2]))
                updated[..., :usable, start:end] = patch[..., :usable, :].to(
                    device=updated.device, dtype=updated.dtype
                )
            return (updated, *args[1:])

        return pre

    def mlp_pre(layer):
        def pre(module, args):
            corrupt = mlp_inputs.get(layer)
            if corrupt is None:
                return None
            source = args[0]
            updated = source.clone()
            width = int(updated.shape[-2])
            usable = min(width, int(corrupt.shape[-2]))
            updated[..., :usable, :] = corrupt[..., :usable, :].to(
                device=updated.device, dtype=updated.dtype
            )
            return (updated, *args[1:])

        return pre

    for layer in sorted(set(by_layer_heads) | set(by_layer_mlp)):
        if layer in by_layer_heads:
            handles.append(
                attn_out_proj(layers[layer]).register_forward_pre_hook(head_pre(layer))
            )
        if layer in by_layer_mlp:
            handles.append(mlp_down_proj(layers[layer]).register_forward_pre_hook(mlp_pre(layer)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@dataclass
class FineItemPatchCache:
    baseline: float
    clean_acts: dict[str, Tensor]
    corrupt_acts: dict[str, Tensor]


def warm_fine_patch_caches(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
    ledger: PassLedger,
    *,
    progress=None,
    progress_every: int = 1,
) -> list[FineItemPatchCache]:
    from tardigrad.circuits.patching import _score_start, item_baseline_score

    caches: list[FineItemPatchCache] = []
    heartbeat = max(1, int(progress_every))
    with torch.inference_mode():
        for index, item in enumerate(items):
            baseline = item_baseline_score(model, item, ledger)
            clean = capture_fine_activations(model, item.input_ids, units, bases)
            corrupt = capture_fine_activations(model, item.corrupted_ids, units, bases)
            ledger.note_forward(int(item.input_ids.numel()) + int(item.corrupted_ids.numel()))
            caches.append(FineItemPatchCache(baseline=float(baseline), clean_acts=clean, corrupt_acts=corrupt))
            if progress is not None and index % heartbeat == 0:
                progress(
                    "label_free_fine_patch_cache",
                    item=index + 1,
                    n_items=len(items),
                    n_units=len(units),
                )
    return caches


def fine_unit_ablation_effect(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    mean: Tensor,
    bases: dict[str, DirectionBasis],
    ledger: PassLedger | None = None,
) -> float:
    from tardigrad.circuits.patching import _score_start

    with torch.inference_mode():
        baseline = float(
            sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
        )
        with patch_fine_units(model, {unit.name: mean}, [unit], bases):
            ablated = float(
                sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
            )
    return baseline - ablated


def fine_unit_ablation_effect_cached(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    mean: Tensor,
    bases: dict[str, DirectionBasis],
    cache: FineItemPatchCache,
    ledger: PassLedger | None = None,
) -> float:
    from tardigrad.circuits.patching import _score_start

    with torch.inference_mode():
        with patch_fine_units(model, {unit.name: mean}, [unit], bases):
            ablated = float(
                sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
            )
    return float(cache.baseline) - ablated


def fine_patch_effect(
    model: nn.Module,
    item: TokenBatch,
    unit: CircuitUnit,
    corrupt: Tensor,
    bases: dict[str, DirectionBasis],
    ledger: PassLedger | None = None,
) -> float:
    """Patch a fine unit with its corrupted-run value and score the clean input."""
    from tardigrad.circuits.patching import _score_start

    with torch.inference_mode():
        baseline = float(
            sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
        )
        with patch_fine_units(model, {unit.name: corrupt}, [unit], bases):
            patched = float(
                sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
            )
    return baseline - patched


# ------------------------------------------------------------------ screening


def _score_from_logits(logits: Tensor, input_ids: Tensor, prompt_len: int) -> Tensor:
    ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
    logp = logits[:, :-1].float().log_softmax(dim=-1)
    labels = ids[:, 1:]
    token = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    start = max(int(prompt_len) - 1, 0)
    chosen = token[:, start:]
    if chosen.numel() == 0:
        chosen = token[:, -1:]
    return chosen.mean()


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    for position, index in enumerate(order):
        ranks[index] = float(position)
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    return float(cov / denom) if denom > 1e-12 else 0.0


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_rank(xs), _rank(ys))


def _profile_magnitude(profile: dict[str, float]) -> float:
    return math.sqrt(sum(float(value) ** 2 for value in profile.values()))


def attribution_screen(
    model: nn.Module,
    items: list[TokenBatch],
    buckets: list[str],
    units: list[CircuitUnit],
    bases: dict[str, DirectionBasis],
    means: dict[str, Tensor],
    *,
    top_units: int = 400,
    min_per_kind: int = 32,
    profile_target_units: int = 0,
    profile_top_fraction: float = 0.5,
    profile_bottom_seed: int = 0,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    """Gradient x (activation - mean) damage screen over all fine units.

    The convention matches the exact mean-ablation profiles: positive means
    ablating the unit towards its mean hurts the score (damage-positive).
    One forward + backward per item; parameters are frozen and only the
    activation graph from a detached embedding leaf requires grad.
    """
    from tardigrad.circuits.patching import _score_start

    started = time.perf_counter()
    dims = model_dims(model)
    layers = decoder_layers(model)
    device = _device(model)
    bucket_keys = sorted(set(str(bucket) for bucket in buckets))
    bucket_index = {bucket: index for index, bucket in enumerate(bucket_keys)}
    counts = [0] * len(bucket_keys)

    by_neuron: dict[int, list[CircuitUnit]] = {}
    by_mlp: dict[int, list[CircuitUnit]] = {}
    by_head: dict[tuple[int, int], list[CircuitUnit]] = {}
    for unit in units:
        if unit.kind == "mlp_neuron":
            by_neuron.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "mlp_direction":
            by_mlp.setdefault(unit.layer, []).append(unit)
        elif unit.kind == "head_direction":
            by_head.setdefault((unit.layer, int(unit.head)), []).append(unit)

    neuron_sums: dict[int, Tensor] = {
        layer: torch.zeros((len(rows), len(bucket_keys)), dtype=torch.float64, device="cpu")
        for layer, rows in by_neuron.items()
    }
    mlp_sums: dict[int, Tensor] = {
        layer: torch.zeros((len(rows), len(bucket_keys)), dtype=torch.float64, device="cpu")
        for layer, rows in by_mlp.items()
    }
    head_sums: dict[tuple[int, int], Tensor] = {
        key: torch.zeros((len(rows), len(bucket_keys)), dtype=torch.float64, device="cpu")
        for key, rows in by_head.items()
    }

    parameters = list(model.parameters())
    previous_flags = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.requires_grad_(False)
    embedding = model.get_input_embeddings()
    embed_handle = embedding.register_forward_hook(
        lambda module, args, output: output.detach().requires_grad_(True)
    )
    heartbeat = max(1, int(progress_every))
    try:
        with torch.enable_grad():
            for item_index, (item, bucket) in enumerate(zip(items, buckets, strict=True)):
                saved: dict[str, Tensor] = {}
                handles = []
                for layer in by_neuron:
                    def down_pre(module, args, layer=layer):
                        saved[f"neuron:{layer}"] = args[0]
                        return None

                    handles.append(
                        mlp_down_proj(layers[layer]).register_forward_pre_hook(down_pre)
                    )
                for layer in by_mlp:
                    def mlp_post(module, args, output, layer=layer):
                        saved[f"mlp:{layer}"] = _hidden(output)
                        return output

                    handles.append(mlp_module(layers[layer]).register_forward_hook(mlp_post))
                for layer in sorted({key[0] for key in by_head}):
                    def head_out(module, args, output, layer=layer):
                        saved[f"headout:{layer}"] = _hidden(output)
                        return output

                    handles.append(
                        attn_out_proj(layers[layer]).register_forward_hook(head_out)
                    )
                    for head in sorted(key[1] for key in by_head if key[0] == layer):
                        start, end = _head_slice(dims, head)

                        def head_pre(module, args, layer=layer, head=head, start=start, end=end):
                            saved[f"headin:{layer}:{head}"] = args[0][..., start:end]
                            return None

                        handles.append(
                            attn_out_proj(layers[layer]).register_forward_pre_hook(head_pre)
                        )
                try:
                    ids = item.input_ids if item.input_ids.dim() == 2 else item.input_ids.unsqueeze(0)
                    ids = ids.to(device)
                    logits = model(input_ids=ids).logits
                    score = _score_from_logits(logits, ids, _score_start(item))
                    names = list(saved)
                    grads = torch.autograd.grad(
                        score,
                        [saved[name] for name in names],
                        allow_unused=True,
                    )
                finally:
                    for handle in handles:
                        handle.remove()
                column = bucket_index[str(bucket)]
                counts[column] += 1
                answer_start = max(int(_score_start(item)) - 1, 0)
                grad_by_name = dict(zip(names, grads, strict=True))
                for name, grad in zip(names, grads, strict=True):
                    if name.startswith("headout:"):
                        continue
                    key, _, head_text = name.partition(":")
                    if key == "neuron":
                        if grad is None:
                            continue
                        layer = int(head_text)
                        rows = by_neuron[layer]
                        indices = [int(unit.index) for unit in rows]
                        saved_act = saved[name].detach().float()
                        mean = _neuron_means(means, rows).to(grad.device, torch.float32)
                        delta = torch.zeros_like(saved_act)
                        delta[..., indices] = saved_act[..., indices] - mean.reshape(1, 1, -1)
                        effect = (grad.float() * delta)[0, answer_start:].sum(dim=0)
                        neuron_sums[layer][:, column] += effect.cpu().double()[indices]
                    elif key == "mlp":
                        if grad is None:
                            continue
                        layer = int(head_text)
                        basis_rows = by_mlp[layer]
                        basis = _basis_for(basis_rows[0], bases)
                        if basis is None:
                            continue
                        indices = [int(unit.index) for unit in basis_rows]
                        directions = basis.directions[indices].to(grad.device, torch.float32)
                        activation = saved[name].detach().float()[0] @ directions.transpose(0, 1)
                        mean = _direction_means(means, basis_rows)
                        delta = activation - mean.to(grad.device, torch.float32)
                        grad_c = grad.float()[0] @ directions.transpose(0, 1)
                        effect = (grad_c * delta)[answer_start:].sum(dim=0)
                        mlp_sums[layer][:, column] += effect.cpu().double()
                    elif key == "headin":
                        layer = int(head_text.split(":")[0])
                        head = int(head_text.split(":")[1])
                        grad_out = grad_by_name.get(f"headout:{layer}")
                        if grad_out is None:
                            continue
                        basis_rows = by_head[(layer, head)]
                        basis = _basis_for(basis_rows[0], bases)
                        if basis is None:
                            continue
                        indices = [int(unit.index) for unit in basis_rows]
                        weight = _head_output_weight(model, layer, head).to(device, torch.float32)
                        directions = basis.directions[indices].to(device, torch.float32)
                        mapping = directions @ weight  # [rank, head_dim]
                        activation = saved[name].detach().float()[0] @ mapping.transpose(0, 1)
                        mean = _direction_means(means, basis_rows)
                        delta = activation - mean.to(device, torch.float32)
                        grad_c = grad_out.float()[0] @ directions.transpose(0, 1)
                        effect = (grad_c * delta)[answer_start:].sum(dim=0)
                        head_sums[(layer, head)][:, column] += effect.cpu().double()
                if progress is not None and item_index % heartbeat == 0:
                    progress(
                        "label_free_attribution",
                        item=item_index + 1,
                        n_items=len(items),
                        n_units=len(units),
                    )
    finally:
        embed_handle.remove()
        for parameter, flag in zip(parameters, previous_flags, strict=True):
            parameter.requires_grad_(flag)

    denominators = [max(1, count) for count in counts]
    profiles: dict[str, dict[str, float]] = {}
    kinds: dict[str, str] = {}
    for layer, rows in by_neuron.items():
        matrix = (neuron_sums[layer] / torch.tensor(denominators, dtype=torch.float64)).float()
        for offset, unit in enumerate(rows):
            profiles[unit.name] = {
                bucket_keys[index]: float(matrix[offset, index])
                for index in range(len(bucket_keys))
            }
            kinds[unit.name] = unit.kind
    for layer, rows in by_mlp.items():
        matrix = (mlp_sums[layer] / torch.tensor(denominators, dtype=torch.float64)).float()
        for offset, unit in enumerate(rows):
            profiles[unit.name] = {
                bucket_keys[index]: float(matrix[offset, index])
                for index in range(len(bucket_keys))
            }
            kinds[unit.name] = unit.kind
    for key, rows in by_head.items():
        matrix = (head_sums[key] / torch.tensor(denominators, dtype=torch.float64)).float()
        for offset, unit in enumerate(rows):
            profiles[unit.name] = {
                bucket_keys[index]: float(matrix[offset, index])
                for index in range(len(bucket_keys))
            }
            kinds[unit.name] = unit.kind

    magnitudes = {name: _profile_magnitude(profile) for name, profile in profiles.items()}
    ranked = sorted(profiles, key=lambda name: (-magnitudes[name], name))
    selected: list[str] = []
    selected_set: set[str] = set()
    by_kind_ranked: dict[str, list[str]] = {}
    for name in ranked:
        by_kind_ranked.setdefault(kinds[name], []).append(name)
    for kind in sorted(by_kind_ranked):
        for name in by_kind_ranked[kind][: max(0, int(min_per_kind))]:
            if name not in selected_set:
                selected.append(name)
                selected_set.add(name)
    for name in ranked:
        if len(selected) >= max(1, int(top_units)):
            break
        if name not in selected_set:
            selected.append(name)
            selected_set.add(name)

    # Optional ultrawide mode: exact-profile a mix of top-attribution units and
    # units from lower ranks instead of only the screen_top_units head.
    mixed_selection: dict[str, Any] | None = None
    if int(profile_target_units) > 0:
        mixed_selection = select_mixed_rank_candidates(
            ranked,
            int(profile_target_units),
            top_fraction=float(profile_top_fraction),
            seed=int(profile_bottom_seed),
        )
        selected = list(mixed_selection["selected"])
        selected_set = set(selected)

    n_screened: dict[str, int] = {}
    n_candidates: dict[str, int] = {}
    for name, kind in kinds.items():
        n_screened[kind] = n_screened.get(kind, 0) + 1
    for name in selected:
        n_candidates[kinds[name]] = n_candidates.get(kinds[name], 0) + 1
    return {
        "selected": selected,
        "profiles": {name: profiles[name] for name in selected},
        "magnitudes": {name: magnitudes[name] for name in selected},
        "n_units_screened": len(units),
        "n_units_screened_by_kind": n_screened,
        "n_candidates": len(selected),
        "n_candidates_by_kind": n_candidates,
        "n_buckets": len(bucket_keys),
        "seconds": round(time.perf_counter() - started, 3),
        "top_units": int(top_units),
        "min_per_kind": int(min_per_kind),
        "profile_target_units": int(profile_target_units),
        "profile_top_fraction": float(profile_top_fraction),
        "mixed_selection": mixed_selection,
    }


def _neuron_means(means: dict[str, Tensor], rows: list[CircuitUnit]) -> Tensor:
    return torch.stack(
        [
            means.get(unit.name, torch.zeros((), dtype=torch.float32)).reshape(()).float()
            for unit in rows
        ]
    )


def _direction_means(means: dict[str, Tensor], rows: list[CircuitUnit]) -> Tensor:
    values = [means.get(unit.name, torch.zeros((), dtype=torch.float32)).reshape(()) for unit in rows]
    return torch.stack(values)


def correlation_report(
    attribution_profiles: dict[str, dict[str, float]],
    exact_profiles: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Correlate attribution and exact effects over (unit, bucket) and per unit."""
    shared_entries: list[tuple[float, float]] = []
    attribution_magnitudes: list[float] = []
    exact_magnitudes: list[float] = []
    for name, exact in exact_profiles.items():
        attribution = attribution_profiles.get(name)
        if attribution is None:
            continue
        buckets = sorted(set(exact) | set(attribution))
        attribution_magnitudes.append(_profile_magnitude(attribution))
        exact_magnitudes.append(_profile_magnitude(exact))
        for bucket in buckets:
            shared_entries.append(
                (float(attribution.get(bucket, 0.0)), float(exact.get(bucket, 0.0)))
            )
    xs = [entry[0] for entry in shared_entries]
    ys = [entry[1] for entry in shared_entries]
    return {
        "n_units": len(attribution_magnitudes),
        "n_entries": len(shared_entries),
        "entry_pearson": _pearson(xs, ys),
        "entry_spearman": _spearman(xs, ys),
        "magnitude_pearson": _pearson(attribution_magnitudes, exact_magnitudes),
        "magnitude_spearman": _spearman(attribution_magnitudes, exact_magnitudes),
    }


# ------------------------------------------------------- random fine controls


def matched_fine_random_sets(
    cluster: list[CircuitUnit],
    pool: list[CircuitUnit],
    rng: random.Random,
    n_sets: int = 1,
    *,
    layer_window: int = 4,
    exclude: set[str] | None = None,
) -> list[list[CircuitUnit]]:
    """Draw fine random sets matching kind counts (and roughly layer)."""
    excluded = set(unit.name for unit in cluster) | set(exclude or ())
    available = [unit for unit in pool if unit.name not in excluded]
    by_kind: dict[str, list[CircuitUnit]] = {}
    for unit in available:
        by_kind.setdefault(unit.kind, []).append(unit)
    cluster_by_kind: dict[str, list[CircuitUnit]] = {}
    for unit in cluster:
        cluster_by_kind.setdefault(unit.kind, []).append(unit)
    sets: list[list[CircuitUnit]] = []
    for _ in range(max(0, int(n_sets))):
        chosen: list[CircuitUnit] = []
        chosen_names: set[str] = set()
        for kind in sorted(cluster_by_kind):
            targets = cluster_by_kind[kind]
            candidates = [unit for unit in by_kind.get(kind, []) if unit.name not in chosen_names]
            rng.shuffle(candidates)
            for target in targets:
                same_layer = [
                    unit
                    for unit in candidates
                    if unit.name not in chosen_names
                    and abs(int(unit.layer) - int(target.layer)) <= int(layer_window)
                ]
                pick = same_layer[0] if same_layer else next(
                    (unit for unit in candidates if unit.name not in chosen_names),
                    None,
                )
                if pick is None:
                    continue
                chosen.append(pick)
                chosen_names.add(pick.name)
        sets.append(chosen)
    return sets


# ------------------------------------------------------------- fine sufficiency


def fine_structure_sufficiency(
    model: nn.Module,
    items: list[TokenBatch],
    component_units: list[CircuitUnit],
    cluster_units: list[CircuitUnit],
    random_sets: list[list[CircuitUnit]],
    bases: dict[str, DirectionBasis],
    component_caches: list,
    ledger: PassLedger,
    *,
    neuron_group_size: int = 0,
    min_gap: float = 0.2,
    min_items: int = 15,
    seed: int = 0,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    """All-corrupt component baseline with fine units restored from clean."""
    from tardigrad.circuits.metrics import bootstrap_ci
    from tardigrad.circuits.patching import _score_start

    if not items:
        return {
            "n_items": 0,
            "n_used": 0,
            "n_skipped": 0,
            "n_baseline_units": len(component_units),
            "min_gap": float(min_gap),
            "sufficiency_min_items": int(min_items),
            "sufficiency_underpowered": True,
            "cluster_recovery": bootstrap_ci([], seed=seed + 11),
            "random_recovery": bootstrap_ci([], seed=seed + 12),
            "random_recovery_per_item": bootstrap_ci([], seed=seed + 13),
            "paired_gap": bootstrap_ci([], seed=seed + 14),
            "n_random_sets": len(random_sets),
            "sufficiency_beats_random": False,
            "sufficiency_degenerate": False,
            "degenerate_gap_items": 0,
            "note": "no items",
        }
    gap_floor = max(1e-9, abs(float(min_gap)))
    cluster_recoveries: list[float] = []
    random_recoveries: list[list[float]] = []
    skipped = 0
    degenerate_gaps = 0
    heartbeat = max(1, int(progress_every))
    for index, (item, cache) in enumerate(zip(items, component_caches)):
        clean = float(cache.baseline)
        corrupt_patches = {
            unit.name: cache.corrupt_acts[unit.name]
            for unit in component_units
            if unit.name in cache.corrupt_acts
        }
        mlp_inputs = capture_mlp_inputs(model, item.corrupted_ids)
        ledger.note_forward(int(item.corrupted_ids.numel()))
        with torch.inference_mode():
            with corrupt_component_inputs(model, component_units, corrupt_patches, mlp_inputs):
                all_corrupt = float(
                    sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
                )
        gap = clean - all_corrupt
        if abs(gap) < gap_floor:
            degenerate_gaps += 1
            skipped += 1
            continue
        all_sets = [cluster_units, *random_sets]
        union: dict[str, CircuitUnit] = {}
        for unit_set in all_sets:
            for unit in unit_set:
                union[unit.name] = unit
        clean_acts = capture_fine_activations(
            model, item.input_ids, list(union.values()), bases
        )
        with torch.inference_mode():
            with corrupt_component_inputs(model, component_units, corrupt_patches, mlp_inputs):
                with patch_fine_units(
                    model,
                    {unit.name: clean_acts[unit.name] for unit in cluster_units if unit.name in clean_acts},
                    cluster_units,
                    bases,
                ):
                    restored = float(
                        sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
                    )
        cluster_recoveries.append(float((restored - all_corrupt) / gap))
        item_random: list[float] = []
        for unit_set in random_sets:
            patches = {
                unit.name: clean_acts[unit.name]
                for unit in unit_set
                if unit.name in clean_acts
            }
            with torch.inference_mode():
                with corrupt_component_inputs(
                    model, component_units, corrupt_patches, mlp_inputs
                ):
                    with patch_fine_units(model, patches, unit_set, bases):
                        restored_random = float(
                            sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
                        )
            item_random.append(float((restored_random - all_corrupt) / gap))
        random_recoveries.append(item_random)
        if progress is not None and index % heartbeat == 0:
            progress(
                "label_free_fine_sufficiency",
                item=index + 1,
                n_items=len(items),
                n_used=len(cluster_recoveries),
                n_skipped=skipped,
            )
    random_pooled = [value for row in random_recoveries for value in row]
    random_item_mean = [sum(row) / len(row) for row in random_recoveries if row]
    paired = [
        cluster_value - random_value
        for cluster_value, random_value in zip(cluster_recoveries, random_item_mean, strict=False)
    ]
    cluster_ci = bootstrap_ci(cluster_recoveries, seed=seed + 11)
    random_ci = bootstrap_ci(random_pooled, seed=seed + 12)
    degenerate = bool(
        float(cluster_ci["mean"]) > 0.9
        and float(random_ci["mean"]) > 0.9
        and cluster_recoveries
    )
    if degenerate:
        if progress is not None:
            progress(
                "label_free_fine_sufficiency_degenerate",
                cluster_mean=round(float(cluster_ci["mean"]), 4),
                random_mean=round(float(random_ci["mean"]), 4),
            )
    underpowered = len(cluster_recoveries) < int(min_items)
    return {
        "n_items": len(items),
        "n_used": len(cluster_recoveries),
        "n_skipped": int(skipped),
        "n_baseline_units": len(component_units),
        "min_gap": float(min_gap),
        "sufficiency_min_items": int(min_items),
        "sufficiency_underpowered": bool(underpowered),
        "cluster_recovery": cluster_ci,
        "random_recovery": random_ci,
        "random_recovery_per_item": bootstrap_ci(random_item_mean, seed=seed + 13),
        "paired_gap": bootstrap_ci(paired, seed=seed + 14),
        "n_random_sets": len(random_sets),
        "random_set_sizes": [len(unit_set) for unit_set in random_sets],
        "sufficiency_beats_random": bool(cluster_ci["mean"] > random_ci["hi"]),
        "sufficiency_degenerate": degenerate,
        "degenerate_gap_items": int(degenerate_gaps),
        "note": "fine units restored into an all-component-corrupt run",
    }


def fine_set_ablation_drops(
    model: nn.Module,
    items: list[TokenBatch],
    unit_sets: list[list[CircuitUnit]],
    means: dict[str, Tensor],
    bases: dict[str, DirectionBasis],
    ledger: PassLedger,
    *,
    progress=None,
    progress_every: int = 1,
) -> list[list[float]]:
    """Joint mean-ablation drop for each unit set (one forward per set)."""
    from tardigrad.circuits.patching import _score_start

    drops: list[list[float]] = [[] for _ in unit_sets]
    heartbeat = max(1, int(progress_every))
    for index, item in enumerate(items):
        with torch.inference_mode():
            baseline = float(
                sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
            )
            for set_index, unit_set in enumerate(unit_sets):
                patches = {
                    unit.name: means[unit.name]
                    for unit in unit_set
                    if unit.name in means
                }
                with patch_fine_units(model, patches, unit_set, bases):
                    ablated = float(
                        sequence_score(model, item.input_ids, _score_start(item), ledger).detach()
                    )
                drops[set_index].append(float(baseline - ablated))
        if progress is not None and index % heartbeat == 0:
            progress(
                "label_free_fine_set_ablation",
                item=index + 1,
                n_items=len(items),
                n_sets=len(unit_sets),
            )
    return drops


def fine_mean_ablation_drops(
    model: nn.Module,
    items: list[TokenBatch],
    unit_sets: list[list[CircuitUnit]],
    means: dict[str, Tensor],
    bases: dict[str, DirectionBasis],
    ledger: PassLedger,
    *,
    progress=None,
    progress_every: int = 1,
) -> list[list[float]]:
    """Per-item summed mean-ablation drops for each unit set."""
    drops: list[list[float]] = [[] for _ in unit_sets]
    heartbeat = max(1, int(progress_every))
    for index, item in enumerate(items):
        for set_index, unit_set in enumerate(unit_sets):
            total = 0.0
            for unit in unit_set:
                mean = means.get(unit.name)
                if mean is None:
                    continue
                total += fine_unit_ablation_effect(model, item, unit, mean, bases, ledger)
            drops[set_index].append(float(total))
        if progress is not None and index % heartbeat == 0:
            progress(
                "label_free_fine_ablation",
                item=index + 1,
                n_items=len(items),
                n_sets=len(unit_sets),
            )
    return drops
