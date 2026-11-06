"""Architecture compatibility for the discovery/patching stack.

The circuit code was written against Llama-shaped layers, where the attention
output is ``self_attn.o_proj``, the feed-forward block is ``layer.mlp`` and its
output projection is ``down_proj``.  Other small open models spell the same
sites differently:

* Falcon-H1 (parallel hybrid): ``mlp`` -> ``feed_forward``; attention is still
  ``self_attn.o_proj`` and each layer also has a Mamba2 branch the pipeline
  does not model.
* GPT-NeoX / Pythia: ``model.gpt_neox.layers``, ``attention.dense``,
  ``mlp.dense_h_to_4h`` / ``mlp.dense_4h_to_h``.

These tests pin the shared lookups so a subject-model swap does not need a
fork of the pipeline.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tardigrad.circuits.fine_units import iter_fine_units
from tardigrad.circuits.units import CircuitUnit
from tardigrad.edit.components import (
    Component,
    attn_out_proj,
    capture_activations,
    decoder_layers,
    mlp_down_proj,
    mlp_module,
    model_dims,
    zero_ablation,
)

HIDDEN = 16
INTERMEDIATE = 32
N_HEADS = 4
N_LAYERS = 2
VOCAB = 32


class _GatedMlp(nn.Module):
    """Llama/Falcon-H1 MLP shape: gate/up/down."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class _NeoXMlp(nn.Module):
    """GPT-NeoX MLP shape: dense_h_to_4h / dense_4h_to_h."""

    def __init__(self) -> None:
        super().__init__()
        self.dense_h_to_4h = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.dense_4h_to_h = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(torch.nn.functional.gelu(self.dense_h_to_4h(hidden)))


class _OProjAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.o_proj(hidden)


class _DenseAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.dense(hidden)


class _Layer(nn.Module):
    def __init__(self, shape: str) -> None:
        super().__init__()
        if shape == "gpt_neox":
            self.attention = _DenseAttention()
            self.mlp = _NeoXMlp()
        elif shape == "falcon_h1":
            self.self_attn = _OProjAttention()
            self.feed_forward = _GatedMlp()
        else:
            self.self_attn = _OProjAttention()
            self.mlp = _GatedMlp()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + attn_out_proj(self)(hidden) + mlp_module(self)(hidden)


class _Inner(nn.Module):
    def __init__(self, shape: str) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([_Layer(shape) for _ in range(N_LAYERS)])

    def forward(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


class _Model(nn.Module):
    def __init__(self, shape: str) -> None:
        super().__init__()
        inner = _Inner(shape)
        if shape == "gpt_neox":
            self.gpt_neox = inner
        else:
            self.model = inner
        self.config = SimpleNamespace(
            num_attention_heads=N_HEADS,
            num_key_value_heads=N_HEADS,
            hidden_size=HIDDEN,
        )

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        inner = getattr(self, "gpt_neox", None) or self.model
        return inner(input_ids, **kwargs)


@pytest.fixture(params=("llama", "falcon_h1", "gpt_neox"))
def model(request: pytest.FixtureRequest) -> _Model:
    torch.manual_seed(0)
    return _Model(request.param)


def test_mlp_module_finds_the_feed_forward_block(model: _Model) -> None:
    for layer in decoder_layers(model):
        assert mlp_module(layer) is not None
        assert mlp_down_proj(layer).out_features == HIDDEN


def test_attention_output_projection_resolves(model: _Model) -> None:
    for layer in decoder_layers(model):
        assert attn_out_proj(layer).out_features == HIDDEN


def test_mlp_module_rejects_layers_without_a_block() -> None:
    with pytest.raises(TypeError, match="MLP block"):
        mlp_module(nn.Linear(4, 4))


def test_model_dims_reads_the_layer_widths(model: _Model) -> None:
    dims = model_dims(model)
    assert dims.n_layers == N_LAYERS
    assert dims.n_heads == N_HEADS
    assert dims.hidden == HIDDEN
    assert dims.intermediate == INTERMEDIATE
    assert dims.head_dim == HIDDEN // N_HEADS


def test_activation_capture_hooks_the_feed_forward_block(model: _Model) -> None:
    ids = torch.zeros(1, 5, dtype=torch.long)
    saved = capture_activations(model, ids, [Component("mlp", 1)])
    activation = saved["L1.MLP"]
    assert activation.shape == (1, 5, HIDDEN)
    assert torch.isfinite(activation).all()


def test_head_capture_hooks_the_attention_output(model: _Model) -> None:
    ids = torch.zeros(1, 5, dtype=torch.long)
    saved = capture_activations(model, ids, [Component("head", 0, 2)])
    assert saved["L0.H2"].shape == (1, 5, HIDDEN // N_HEADS)


def test_mlp_ablation_changes_the_output(model: _Model) -> None:
    ids = torch.zeros(1, 5, dtype=torch.long)
    with torch.no_grad():
        baseline = model(input_ids=ids)
        with zero_ablation(model, Component("mlp", 0)):
            ablated = model(input_ids=ids)
    assert not torch.allclose(baseline, ablated)


def test_fine_units_enumerate_per_layer_neurons(model: _Model) -> None:
    units = iter_fine_units(model, kinds=("mlp_neuron",), direction_rank=2)
    assert len(units) == N_LAYERS * INTERMEDIATE
    assert units[0] == CircuitUnit("mlp_neuron", 0, index=0)
