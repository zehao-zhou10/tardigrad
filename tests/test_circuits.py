"""CPU smokes for circuit discovery and replacement."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from tardigrad.circuits.structures import CircuitStructure
from tardigrad.circuits.discovery import discover_circuit, select_circuit, validate_structure
from tardigrad.circuits.patching import patch_recovery_fraction
from tardigrad.circuits.replacement import reinitialize_targets, run_circuit_replacement
from tardigrad.circuits.units import iter_circuit_units
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import Component, parameter_count, snapshot_state
from tardigrad.edit.localize import TokenBatch
from tardigrad.edit.targeted import TrainTarget


def _tiny_llama() -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _item(seed: int) -> TokenBatch:
    torch.manual_seed(seed)
    clean = torch.randint(0, 128, (10,))
    corrupt = clean.clone()
    corrupt[2:6] = (corrupt[2:6] + 11) % 128
    return TokenBatch(
        skill="toy",
        split="train",
        input_ids=clean,
        prompt_len=4,
        corrupted_ids=corrupt,
        corrupted_prompt_len=4,
    )


def test_patch_recovery_sanity():
    torch.manual_seed(0)
    model = _tiny_llama()
    units = [u for u in iter_circuit_units(model) if u.kind in ("head", "mlp")]
    item = _item(1)
    ledger = PassLedger()
    stats = patch_recovery_fraction(model, item, units, ledger, neuron_group_size=16)
    assert stats["recovery_none"] == pytest.approx(0.0, abs=1e-5)
    assert stats["recovery_full"] == pytest.approx(1.0, abs=0.15)
    assert abs(stats["gap"]) > 1e-6 or stats["recovery_full"] >= 0.0


def test_validate_structure_default_and_injected_random_names():
    torch.manual_seed(4)
    model = _tiny_llama()
    units = [unit for unit in iter_circuit_units(model) if unit.kind in ("head", "mlp")][:4]
    component_rows = [
        {"name": unit.name, "patch_effect": float(len(units) - index)}
        for index, unit in enumerate(units)
    ]
    structure = CircuitStructure("component_set", components=[units[0].name])
    ledger = PassLedger()
    default = validate_structure(
        model,
        [_item(5)],
        units,
        structure,
        ledger,
        component_rows=component_rows,
        neuron_group_size=0,
        seed=0,
    )
    assert default["kind"] == "component_set"
    injected = validate_structure(
        model,
        [_item(5)],
        units,
        structure,
        ledger,
        component_rows=component_rows,
        neuron_group_size=0,
        seed=0,
        random_names=[units[1].name],
    )
    assert injected["kind"] == "component_set"
    assert injected["score"] == pytest.approx(default["score"], rel=1e-5, abs=1e-5)


def test_discovery_ranks_components():
    torch.manual_seed(2)
    model = _tiny_llama()
    ledger = PassLedger()
    report = discover_circuit(
        model,
        {"toy": [_item(3), _item(4)]},
        ledger,
        {"circuit_size": 4, "seed": 0, "structure_modes": ["components", "edges", "mask", "subspace"], "mask_steps": 5},
    )
    assert len(report["components"]) == 10
    assert report["structure"]["kind"] in {"component_set", "edge_set", "neuron_mask", "low_rank_subspace"}
    assert len(report["candidates"]) >= 4
    assert report["validation"]["faithfulness"] == report["validation"]["faithfulness"]
    top = select_circuit(report["components"], budget=2, seed=0)
    assert len(top) == 2


def test_global_edge_and_mask_candidates():
    model = _tiny_llama()
    ledger = PassLedger()
    items = [_item(9)]
    units = [u for u in iter_circuit_units(model) if u.kind in ("head", "mlp")]
    from tardigrad.circuits.edges import discover_edges_global
    from tardigrad.circuits.masks import discover_mask_global

    edge_structure, _rows = discover_edges_global(model, items, units, ledger, budget=3, seed=1, neuron_group_size=0)
    assert edge_structure.kind == "edge_set"
    assert len(edge_structure.edges) == 3
    mask_structure, _detail = discover_mask_global(
        model, items, units, ledger, budget=3, steps=8, lr=0.1, sparsity=0.01, seed=2, neuron_group_size=0
    )
    assert mask_structure.kind == "neuron_mask"
    assert len(mask_structure.mask) == 3


def test_replacement_trains_only_selected_and_freezes_rest():
    torch.manual_seed(5)
    model = _tiny_llama()
    before = parameter_count(model)
    embed_before = model.model.embed_tokens.weight.detach().clone()
    head_before = model.lm_head.weight.detach().clone()
    targets = [TrainTarget(Component("mlp", 0))]
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if "layers.0.mlp." not in name
    }
    reinitialize_targets(model, targets, mode="random", seed=0)
    assert torch.equal(model.model.embed_tokens.weight, embed_before)
    assert torch.equal(model.lm_head.weight, head_before)
    ids = torch.randint(0, 128, (6,))
    labels = ids.clone()
    labels[:2] = -100
    batch = {"input_ids": ids, "labels": labels}
    from tardigrad.edit.targeted import train_selected

    result = train_selected(model, [batch], targets, PassLedger(), steps=20, lr=0.05, optimizer="adam")
    assert result["losses"][-1] < result["losses"][0]
    assert parameter_count(model) == before
    for name, param in model.named_parameters():
        if name in frozen:
            assert torch.equal(param, frozen[name])


def test_subspace_replacement_trains_coefficients_only():
    torch.manual_seed(8)
    model = _tiny_llama()
    before = snapshot_state(model)
    _ = discover_circuit(model, {"toy": [_item(10)]}, PassLedger(), {"circuit_size": 2, "seed": 0, "structure_modes": ["subspace"]})
    structure = CircuitStructure(
        "low_rank_subspace",
        subspace={
            "rank": 2,
            "layers": [0, 1],
            "directions": {
                "0": [[1.0] + [0.0] * 31, [0.0] * 32],
                "1": [[0.0] * 32, [1.0] + [0.0] * 31],
            },
        },
    )
    batch = {"input_ids": torch.randint(0, 128, (7,)), "labels": torch.randint(0, 128, (7,))}
    batch["labels"][:3] = -100
    from tardigrad.circuits.replacement import run_circuit_replacement

    detail = run_circuit_replacement(
        model,
        {"structure": structure.to_dict(), "components": []},
        [batch],
        [batch],
        PassLedger(),
        steps=15,
        lr=0.05,
        seed=0,
        reinit=True,
        init_mode="random",
        score_fn=None,
    )
    assert detail["changed"] is True
    assert detail["trainable"] == 4
    assert detail["losses"][-1] < detail["losses"][0]
    after = snapshot_state(model)
    for key in before:
        assert torch.equal(before[key], after[key])


def test_run_circuit_replacement_controls(tmp_path: Path):
    torch.manual_seed(6)
    model = _tiny_llama()
    ledger = PassLedger()
    report = discover_circuit(model, {"toy": [_item(7)]}, ledger, {"circuit_size": 2, "seed": 1})
    batch = {"input_ids": torch.randint(0, 128, (7,)), "labels": torch.randint(0, 128, (7,))}
    batch["labels"][:3] = -100
    detail = run_circuit_replacement(
        model,
        report,
        [batch],
        [batch],
        ledger,
        steps=12,
        lr=0.05,
        seed=0,
        reinit=True,
        init_mode="random",
        score_fn=None,
    )
    assert detail["changed"] is True
    assert detail["losses"][-1] < detail["losses"][0]
    assert "random" in detail["controls"]
    assert "low_importance" in detail["controls"]


def test_edit_factor_forwards_discovery_cfg():
    from experiments.distill.edit_factor import _circuit_discovery_cfg

    op = {
        "structure_modes": ["components", "mask"],
        "unit_sample": 160,
        "unit_kinds": ["head", "mlp"],
        "mask_steps": 15,
        "subspace_rank": 3,
        "seed": 2,
    }
    edit_cfg = {"reasoning_skills": ["procedural", "gsm8k"], "circuit_size": 10}
    cfg = _circuit_discovery_cfg(op, edit_cfg, ["procedural", "gsm8k", "facts"])
    assert cfg["structure_modes"] == ["components", "mask"]
    assert cfg["unit_sample"] == 160
    assert cfg["reasoning_skills"] == ["procedural", "gsm8k"]
    assert cfg["circuit_size"] == 10
    assert cfg["seed"] == 2
