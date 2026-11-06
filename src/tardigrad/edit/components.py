"""Component ids and temporary ablation hooks for a Llama-style decoder.

Hooks never write weights. Closing a hook session restores the forward
exactly. Permanent edits live in ``edits.py``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Component:
    kind: str  # head, mlp, layer
    layer: int
    head: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("head", "mlp", "layer", "attn"):
            raise ValueError(f"unknown component kind: {self.kind}")
        if self.kind == "head" and self.head is None:
            raise ValueError("a head component needs a head index")

    @property
    def name(self) -> str:
        if self.kind == "head":
            return f"L{self.layer}.H{self.head}"
        if self.kind == "mlp":
            return f"L{self.layer}.MLP"
        if self.kind == "attn":
            return f"L{self.layer}.ATTN"
        return f"L{self.layer}.LAYER"


@dataclass(frozen=True)
class ModelDims:
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden: int
    head_dim: int
    intermediate: int


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    for attr in ("model", "gpt_neox"):
        inner = getattr(model, attr, None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers
    if hasattr(model, "layers"):
        return model.layers
    raise TypeError(f"cannot find decoder layers on {type(model).__name__}")


_MLP_ATTRS: tuple[str, ...] = ("mlp", "feed_forward")
_ATTN_ATTRS: tuple[str, ...] = ("self_attn", "attention")
_ATTN_OUT_ATTRS: tuple[str, ...] = ("o_proj", "dense")
_MLP_DOWN_ATTRS: tuple[str, ...] = ("down_proj", "dense_4h_to_h")


def _first_module(parent: nn.Module, attrs: tuple[str, ...], what: str) -> nn.Module:
    for attr in attrs:
        module = getattr(parent, attr, None)
        if module is not None:
            return module
    raise TypeError(f"cannot find {what} on {type(parent).__name__}")


def attn_module(layer: nn.Module) -> nn.Module:
    """Return the attention block (``self_attn`` or GPT-NeoX ``attention``)."""
    return _first_module(layer, _ATTN_ATTRS, "an attention block")


def mlp_module(layer: nn.Module) -> nn.Module:
    """Return the feed-forward block of one decoder layer.

    Llama-style stacks expose ``mlp``; hybrid stacks such as Falcon-H1 expose
    ``feed_forward`` with the same gate/up/down projection shape.  Keeping the
    lookup here means discovery, patching and Stage B work on both without
    architecture checks at every call site.
    """
    return _first_module(layer, _MLP_ATTRS, "an MLP block")


def attn_out_proj(layer: nn.Module) -> nn.Module:
    """Attention output projection: Llama ``o_proj`` or GPT-NeoX ``dense``."""
    return _first_module(attn_module(layer), _ATTN_OUT_ATTRS, "an attention output projection")


def mlp_down_proj(layer: nn.Module) -> nn.Module:
    """MLP output projection: Llama ``down_proj`` or GPT-NeoX ``dense_4h_to_h``."""
    return _first_module(mlp_module(layer), _MLP_DOWN_ATTRS, "an MLP output projection")


def model_dims(model: nn.Module) -> ModelDims:
    layers = decoder_layers(model)
    attn = attn_module(layers[0])
    n_heads = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_heads))
    out_proj = attn_out_proj(layers[0])
    head_dim = int(out_proj.in_features // n_heads)
    if head_dim * n_heads != int(out_proj.in_features):
        raise ValueError("attention output width is not a multiple of the head count")
    return ModelDims(
        n_layers=len(layers),
        n_heads=n_heads,
        n_kv_heads=n_kv,
        hidden=int(model.config.hidden_size),
        head_dim=head_dim,
        intermediate=int(mlp_down_proj(layers[0]).in_features),
    )


def iter_components(model: nn.Module) -> list[Component]:
    dims = model_dims(model)
    found: list[Component] = []
    for layer in range(dims.n_layers):
        for head in range(dims.n_heads):
            found.append(Component("head", layer, head))
        found.append(Component("mlp", layer))
        found.append(Component("layer", layer))
    return found


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def snapshot_state(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_state(model: nn.Module, state: dict[str, Tensor]) -> None:
    model.load_state_dict(state)


def _hidden(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def _replace_hidden(output, hidden: Tensor):
    if isinstance(output, tuple):
        return (hidden,) + tuple(output[1:])
    return hidden


class HookSession:
    def __init__(self) -> None:
        self.handles: list = []

    def add(self, handle) -> None:
        self.handles.append(handle)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self) -> "HookSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _head_slice(dims: ModelDims, head: int) -> tuple[int, int]:
    start = int(head) * dims.head_dim
    return start, start + dims.head_dim


def _install(model: nn.Module, comp: Component, fn) -> HookSession:
    session = HookSession()
    layers = decoder_layers(model)
    dims = model_dims(model)
    layer = layers[comp.layer]
    if comp.kind == "head":
        start, end = _head_slice(dims, int(comp.head))

        def pre(module, args, start=start, end=end):
            source = args[0]
            updated = source.clone()
            fn(updated, start, end)
            return (updated, *args[1:])

        session.add(attn_out_proj(layer).register_forward_pre_hook(pre))
        return session
    if comp.kind == "mlp":

        def post(module, args, output):
            return fn(output)

        session.add(mlp_module(layer).register_forward_hook(post))
        return session

    def layer_post(module, args, output):
        hidden = _hidden(output)
        incoming = args[0]
        return _replace_hidden(output, fn(incoming, hidden))

    session.add(layer.register_forward_hook(layer_post))
    return session


@contextmanager
def zero_ablation(model: nn.Module, comp: Component) -> Iterator[None]:
    """Drop one component's contribution for the duration of the block."""
    if comp.kind == "head":

        def edit(updated, start, end):
            updated[..., start:end] = 0

        session = _install(model, comp, edit)
    elif comp.kind == "mlp":

        def edit(output):
            return torch.zeros_like(output)

        session = _install(model, comp, edit)
    else:

        def edit(incoming, hidden):
            return incoming.clone()

        session = _install(model, comp, edit)
    try:
        yield
    finally:
        session.close()


@contextmanager
def mean_ablation(model: nn.Module, comp: Component, mean: Tensor) -> Iterator[None]:
    """Replace a component's contribution with a recorded mean vector."""
    if comp.kind == "head":

        def edit(updated, start, end, mean=mean):
            updated[..., start:end] = mean.to(device=updated.device, dtype=updated.dtype)

        session = _install(model, comp, edit)
    elif comp.kind == "mlp":

        def edit(output, mean=mean):
            view = mean.to(device=output.device, dtype=output.dtype).view(1, 1, -1)
            return view.expand_as(output).clone()

        session = _install(model, comp, edit)
    else:

        def edit(incoming, hidden, mean=mean):
            view = mean.to(device=incoming.device, dtype=incoming.dtype).view(1, 1, -1)
            return incoming + view

        session = _install(model, comp, edit)
    try:
        yield
    finally:
        session.close()


@contextmanager
def patch_activation(model: nn.Module, comp: Component, clean: Tensor) -> Iterator[None]:
    """Write a clean activation over the corrupted run, left-aligned."""
    if comp.kind == "head":

        def edit(updated, start, end, clean=clean):
            width = min(updated.shape[-2], clean.shape[-2])
            updated[..., :width, start:end] = clean[..., :width, :].to(device=updated.device, dtype=updated.dtype)

        session = _install(model, comp, edit)
    elif comp.kind == "mlp":

        def edit(output, clean=clean):
            patched = output.clone()
            width = min(patched.shape[-2], clean.shape[-2])
            patched[..., :width, :] = clean[..., :width, :].to(device=patched.device, dtype=patched.dtype)
            return patched

        session = _install(model, comp, edit)
    else:

        def edit(incoming, hidden, clean=clean):
            patched = hidden.clone()
            width = min(patched.shape[-2], clean.shape[-2])
            patched[..., :width, :] = clean[..., :width, :].to(device=patched.device, dtype=patched.dtype)
            return patched

        session = _install(model, comp, edit)
    try:
        yield
    finally:
        session.close()


def capture_means(model: nn.Module, input_ids: Tensor, comps: list[Component]) -> dict[str, Tensor]:
    """Mean contribution of each component on one unpadded sequence.

    Heads and MLPs contribute their module outputs. A layer contributes
    the residual update (output minus input).
    """
    dims = model_dims(model)
    layers = decoder_layers(model)
    buckets: dict[str, list[Tensor]] = {comp.name: [] for comp in comps}
    session = HookSession()

    def head_pre(layer_index):
        def pre(module, args, layer_index=layer_index):
            source = args[0]
            flat = source.detach()[0]
            for head in range(dims.n_heads):
                name = f"L{layer_index}.H{head}"
                if name not in buckets:
                    continue
                start, end = _head_slice(dims, head)
                buckets[name].append(flat[:, start:end].float().cpu())
            return None

        return pre

    def mlp_post(layer_index):
        def post(module, args, output, layer_index=layer_index):
            name = f"L{layer_index}.MLP"
            if name in buckets:
                buckets[name].append(_hidden(output).detach()[0].float().cpu())
            return output

        return post

    def layer_post(layer_index):
        def post(module, args, output, layer_index=layer_index):
            name = f"L{layer_index}.LAYER"
            if name in buckets:
                delta = (_hidden(output) - args[0]).detach()[0].float().cpu()
                buckets[name].append(delta)
            return output

        return post

    seen_layers = {comp.layer for comp in comps}
    for index in seen_layers:
        layer = layers[index]
        if any(comp.kind == "head" and comp.layer == index for comp in comps):
            session.add(attn_out_proj(layer).register_forward_pre_hook(head_pre(index)))
        if any(comp.kind == "mlp" and comp.layer == index for comp in comps):
            session.add(mlp_module(layer).register_forward_hook(mlp_post(index)))
        if any(comp.kind == "layer" and comp.layer == index for comp in comps):
            session.add(layer.register_forward_hook(layer_post(index)))
    try:
        ids = input_ids
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        ids = ids.to(next(model.parameters()).device)
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        session.close()
    means: dict[str, Tensor] = {}
    for name, parts in buckets.items():
        if not parts:
            continue
        stacked = torch.cat(parts, dim=0)
        means[name] = stacked.mean(dim=0)
    return means


def capture_activations(model: nn.Module, input_ids: Tensor, comps: list[Component]) -> dict[str, Tensor]:
    """Activation used as a patch source. Shape is [1, seq, width]."""
    dims = model_dims(model)
    layers = decoder_layers(model)
    saved: dict[str, Tensor] = {}
    session = HookSession()

    def head_pre(layer_index):
        def pre(module, args, layer_index=layer_index):
            source = args[0].detach()
            for head in range(dims.n_heads):
                name = f"L{layer_index}.H{head}"
                if not any(comp.name == name for comp in comps):
                    continue
                start, end = _head_slice(dims, head)
                saved[name] = source[..., start:end].float().cpu()
            return None

        return pre

    def mlp_post(layer_index):
        def post(module, args, output, layer_index=layer_index):
            saved[f"L{layer_index}.MLP"] = _hidden(output).detach().float().cpu()
            return output

        return post

    def layer_post(layer_index):
        def post(module, args, output, layer_index=layer_index):
            saved[f"L{layer_index}.LAYER"] = _hidden(output).detach().float().cpu()
            return output

        return post

    for index in {comp.layer for comp in comps}:
        layer = layers[index]
        if any(comp.kind == "head" and comp.layer == index for comp in comps):
            session.add(attn_out_proj(layer).register_forward_pre_hook(head_pre(index)))
        if any(comp.kind == "mlp" and comp.layer == index for comp in comps):
            session.add(mlp_module(layer).register_forward_hook(mlp_post(index)))
        if any(comp.kind == "layer" and comp.layer == index for comp in comps):
            session.add(layer.register_forward_hook(layer_post(index)))
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        ids = ids.to(next(model.parameters()).device)
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        session.close()
    return saved
