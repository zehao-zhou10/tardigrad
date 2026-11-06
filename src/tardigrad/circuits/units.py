"""Patchable units: heads, MLP blocks, full layers, and optional MLP neuron groups."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor, nn

from tardigrad.edit.components import (
    Component,
    _hidden,
    _replace_hidden,
    decoder_layers,
    mlp_module,
    model_dims,
)


FINE_UNIT_KINDS: tuple[str, ...] = ("mlp_neuron", "head_direction", "mlp_direction")


@dataclass(frozen=True)
class CircuitUnit:
    kind: str  # head, mlp, layer, mlp_group, mlp_neuron, head_direction, mlp_direction
    layer: int
    head: int | None = None
    group: int | None = None
    index: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("head", "mlp", "layer", "mlp_group", *FINE_UNIT_KINDS):
            raise ValueError(f"unknown circuit unit kind: {self.kind}")
        if self.kind == "head" and self.head is None:
            raise ValueError("head unit needs head index")
        if self.kind == "mlp_group" and self.group is None:
            raise ValueError("mlp_group unit needs group index")
        if self.kind == "mlp_neuron" and self.index is None:
            raise ValueError("mlp_neuron unit needs a neuron index")
        if self.kind == "mlp_direction" and self.index is None:
            raise ValueError("mlp_direction unit needs a direction index")
        if self.kind == "head_direction" and (self.head is None or self.index is None):
            raise ValueError("head_direction unit needs head and direction indices")

    @property
    def name(self) -> str:
        if self.kind == "head":
            return f"L{self.layer}.H{self.head}"
        if self.kind == "mlp":
            return f"L{self.layer}.MLP"
        if self.kind == "mlp_group":
            return f"L{self.layer}.G{self.group}"
        if self.kind == "mlp_neuron":
            return f"L{self.layer}.MLP.n{self.index}"
        if self.kind == "mlp_direction":
            return f"L{self.layer}.MLP.d{self.index}"
        if self.kind == "head_direction":
            return f"L{self.layer}.H{self.head}.d{self.index}"
        return f"L{self.layer}.LAYER"

    @property
    def is_fine(self) -> bool:
        return self.kind in FINE_UNIT_KINDS

    def as_component(self) -> Component | None:
        if self.kind in ("mlp_group", *FINE_UNIT_KINDS):
            return None
        return Component(self.kind, self.layer, self.head)


def iter_circuit_units(model: nn.Module, *, neuron_group_size: int = 0) -> list[CircuitUnit]:
    dims = model_dims(model)
    found: list[CircuitUnit] = []
    group_size = max(0, int(neuron_group_size))
    n_groups = 0
    if group_size > 0:
        n_groups = (dims.intermediate + group_size - 1) // group_size
    for layer in range(dims.n_layers):
        for head in range(dims.n_heads):
            found.append(CircuitUnit("head", layer, head))
        found.append(CircuitUnit("mlp", layer))
        found.append(CircuitUnit("layer", layer))
        for group in range(n_groups):
            found.append(CircuitUnit("mlp_group", layer, group=group))
    return found


def parse_unit_name(name: str) -> CircuitUnit | None:
    text = str(name or "")
    try:
        if ".MLP.n" in text:
            layer = int(text[1:].split(".")[0])
            index = int(text.split(".MLP.n")[1])
            return CircuitUnit("mlp_neuron", layer, index=index)
        if ".MLP.d" in text:
            layer = int(text[1:].split(".")[0])
            index = int(text.split(".MLP.d")[1])
            return CircuitUnit("mlp_direction", layer, index=index)
        if ".H" in text and ".d" in text:
            layer = int(text[1:].split(".")[0])
            head = int(text.split(".H")[1].split(".d")[0])
            index = int(text.split(".d")[1])
            return CircuitUnit("head_direction", layer, head=head, index=index)
        if text.endswith(".MLP"):
            layer = int(text[1:].split(".")[0])
            return CircuitUnit("mlp", layer)
        if ".H" in text and text.startswith("L"):
            layer = int(text[1:].split(".")[0])
            head = int(text.split(".H")[1])
            return CircuitUnit("head", layer, head)
        if ".G" in text and text.startswith("L"):
            layer = int(text[1:].split(".")[0])
            group = int(text.split(".G")[1])
            return CircuitUnit("mlp_group", layer, group=group)
        if text.endswith(".LAYER"):
            layer = int(text[1:].split(".")[0])
            return CircuitUnit("layer", layer)
    except (ValueError, IndexError):
        return None
    return None


def _group_bounds(dims, group: int, group_size: int) -> tuple[int, int]:
    start = int(group) * int(group_size)
    end = min(dims.intermediate, start + int(group_size))
    return start, end


def capture_unit_activations(
    model: nn.Module,
    input_ids: Tensor,
    units: list[CircuitUnit],
    *,
    neuron_group_size: int,
) -> dict[str, Tensor]:
    from tardigrad.edit.components import capture_activations

    comps = [unit.as_component() for unit in units if unit.as_component() is not None]
    saved = capture_activations(model, input_ids, comps) if comps else {}
    dims = model_dims(model)
    layers = decoder_layers(model)
    handles = []
    group_size = max(1, int(neuron_group_size))

    def mlp_post(layer_index):
        def post(module, args, output, layer_index=layer_index):
            hidden = _hidden(output).detach().float().cpu()
            for unit in units:
                if unit.kind != "mlp_group" or unit.layer != layer_index:
                    continue
                start, end = _group_bounds(dims, int(unit.group), group_size)
                saved[unit.name] = hidden[..., start:end].clone()

        return post

    seen = {unit.layer for unit in units if unit.kind == "mlp_group"}
    for index in seen:
        handles.append(layers[index].mlp.register_forward_hook(mlp_post(index)))
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        ids = ids.to(next(model.parameters()).device)
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        for handle in handles:
            handle.remove()
    return saved


@contextmanager
def patch_units(
    model: nn.Module,
    patches: list[tuple[CircuitUnit, Tensor]],
    *,
    neuron_group_size: int,
) -> Iterator[None]:
    layers = decoder_layers(model)
    dims = model_dims(model)
    group_size = max(1, int(neuron_group_size))
    handles = []

    def make_post(unit: CircuitUnit, clean: Tensor):
        start, end = _group_bounds(dims, int(unit.group), group_size)

        def post(module, args, output):
            hidden = _hidden(output)
            patched = hidden.clone()
            width = min(patched.shape[-2], clean.shape[-2])
            patched[..., :width, start:end] = clean[..., :width, :].to(
                device=patched.device, dtype=patched.dtype
            )
            return _replace_hidden(output, patched)

        return post

    for unit, clean in patches:
        if unit.kind != "mlp_group":
            continue
        handles.append(
            mlp_module(layers[unit.layer]).register_forward_hook(make_post(unit, clean))
        )
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
