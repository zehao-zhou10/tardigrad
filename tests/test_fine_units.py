"""CPU smokes for fine-grained circuit units (neurons and directions)."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
import yaml

from tardigrad.circuits.fine_units import (
    attribution_screen,
    capture_fine_activations,
    correlation_report,
    fine_structure_sufficiency,
    fine_unit_ablation_effect_cached,
    fine_unit_means,
    fine_units_for_granularity,
    fit_direction_bases,
    iter_fine_units,
    matched_fine_random_sets,
    patch_fine_units,
    warm_fine_patch_caches,
)
from tardigrad.circuits.label_free import discover_and_cluster
from tardigrad.circuits.label_free_data import build_label_free_splits
from tardigrad.circuits.patch_cache import warm_item_patch_caches
from tardigrad.circuits.units import CircuitUnit
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import _hidden, decoder_layers
from tardigrad.edit.localize import TokenBatch, sequence_score
from tardigrad.primitives.tokenize import expand_batches_all_step_targets
from tests.test_primitives import _fake_tokenizer, _tiny_llama


def _batch(seed: int, length: int = 8, prompt: int = 4) -> TokenBatch:
    torch.manual_seed(seed)
    ids = torch.randint(0, 128, (length,))
    corrupt = ids.clone()
    corrupt[2:5] = (corrupt[2:5] + 11) % 128
    return TokenBatch(
        skill="toy",
        split="discovery",
        input_ids=ids,
        prompt_len=prompt,
        corrupted_ids=corrupt,
        corrupted_prompt_len=prompt,
        score_start=prompt,
    )


def _capture_down_proj(model, ids, layer: int, units: list[CircuitUnit], patches=None):
    captured: list[torch.Tensor] = []
    context = (
        patch_fine_units(model, patches, units, {})
        if patches is not None
        else nullcontext()
    )
    with context:
        handle = decoder_layers(model)[layer].mlp.down_proj.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone())
        )
        try:
            with torch.no_grad():
                model(input_ids=ids.unsqueeze(0))
        finally:
            handle.remove()
    return captured[0][0]


def _capture_site_output(model, ids, layer: int, *, patches=None, units=None, bases=None, head=False):
    captured: list[torch.Tensor] = []
    layers = decoder_layers(model)
    context = (
        patch_fine_units(model, patches, units or [], bases or {})
        if patches is not None
        else nullcontext()
    )
    with context:
        module = layers[layer].self_attn.o_proj if head else layers[layer].mlp
        handle = module.register_forward_hook(
            lambda m, args, output: captured.append(_hidden(output).detach().clone())
        )
        try:
            with torch.no_grad():
                model(input_ids=ids.unsqueeze(0))
        finally:
            handle.remove()
    return captured[0][0]


def test_fit_direction_bases_orthonormal_and_discovery_only():
    torch.manual_seed(0)
    model = _tiny_llama()
    first = _batch(1)
    second = _batch(2)
    bases = fit_direction_bases(
        model, [first], kinds=("mlp_direction", "head_direction"), direction_rank=2
    )
    assert "L0.MLP" in bases and "L0.H0" in bases
    for basis in bases.values():
        directions = basis.directions
        assert directions.shape[0] <= 2
        gram = directions @ directions.transpose(0, 1)
        assert gram == pytest.approx(torch.eye(directions.shape[0]), abs=1e-5)
        assert 0.0 <= sum(basis.explained_variance) <= 1.0 + 1e-6
    only_first = bases["L0.MLP"].directions
    both = fit_direction_bases(model, [first, second], kinds=("mlp_direction",), direction_rank=2)
    assert not torch.allclose(only_first, both["L0.MLP"].directions)


def test_neuron_patch_changes_only_its_coordinate():
    torch.manual_seed(1)
    model = _tiny_llama()
    ids = _batch(3).input_ids
    unit = CircuitUnit("mlp_neuron", 0, index=5)
    baseline = _capture_down_proj(model, ids, 0, [unit])
    patched = _capture_down_proj(model, ids, 0, [unit], patches={unit.name: torch.tensor(3.0)})
    difference = (patched - baseline).abs()
    mask = torch.ones_like(difference, dtype=torch.bool)
    mask[:, 5] = False
    assert float(difference[mask].max()) < 1e-6
    assert float(difference[:, 5].max()) > 1e-3


def test_neuron_set_ablation_matches_sequential_masking():
    torch.manual_seed(2)
    model = _tiny_llama()
    ids = _batch(4).input_ids
    units = [CircuitUnit("mlp_neuron", 0, index=1), CircuitUnit("mlp_neuron", 0, index=6)]
    patches = {units[0].name: torch.tensor(2.0), units[1].name: torch.tensor(-3.0)}
    combined = _capture_down_proj(model, ids, 0, units, patches=patches)
    with patch_fine_units(model, {units[0].name: patches[units[0].name]}, [units[0]], {}):
        with patch_fine_units(model, {units[1].name: patches[units[1].name]}, [units[1]], {}):
            sequential = _capture_down_proj(model, ids, 0, units)
    assert combined == pytest.approx(sequential, rel=1e-6, abs=1e-6)


def test_direction_patch_preserves_orthogonal_complement():
    torch.manual_seed(3)
    model = _tiny_llama()
    ids = _batch(5).input_ids
    bases = fit_direction_bases(model, [_batch(5)], kinds=("mlp_direction",), direction_rank=2)
    basis = bases["L0.MLP"]
    unit = CircuitUnit("mlp_direction", 0, index=0)
    baseline = _capture_site_output(model, ids, 0)
    patched = _capture_site_output(
        model,
        ids,
        0,
        patches={unit.name: torch.tensor(4.0)},
        units=[unit],
        bases=bases,
    )
    directions = basis.directions
    direction = directions[0]
    difference = (patched - baseline).reshape(-1, directions.shape[1]).float()
    along = (difference @ direction).unsqueeze(-1) * direction
    orthogonal = difference - along
    assert float(orthogonal.abs().max()) < 1e-5
    coefficients = patched.reshape(-1, directions.shape[1]).float() @ directions.transpose(0, 1)
    assert coefficients.shape[-1] == directions.shape[0]
    assert float(coefficients[:, 0].mean()) == pytest.approx(4.0, abs=1e-3)
    other_baseline = baseline.reshape(-1, directions.shape[1]).float() @ directions[1]
    assert float((coefficients[:, 1] - other_baseline).abs().max()) < 1e-5


def test_head_direction_patch_preserves_orthogonal_complement():
    torch.manual_seed(4)
    model = _tiny_llama()
    ids = _batch(6).input_ids
    bases = fit_direction_bases(model, [_batch(6)], kinds=("head_direction",), direction_rank=2)
    unit = CircuitUnit("head_direction", 0, head=0, index=1)
    baseline = _capture_site_output(model, ids, 0, head=True)
    patched = _capture_site_output(
        model,
        ids,
        0,
        patches={unit.name: torch.tensor(-2.0)},
        units=[unit],
        bases=bases,
        head=True,
    )
    directions = bases["L0.H0"].directions
    direction = directions[1]
    difference = (patched - baseline).reshape(-1, directions.shape[1]).float()
    orthogonal = difference - (difference @ direction).unsqueeze(-1) * direction
    assert float(orthogonal.abs().max()) < 1e-5


def test_mixed_set_restore_in_one_pass_matches_sequential():
    torch.manual_seed(5)
    model = _tiny_llama()
    item = _batch(7)
    ledger = PassLedger()
    bases = fit_direction_bases(
        model,
        [item],
        kinds=("head_direction", "mlp_direction"),
        direction_rank=2,
    )
    neuron = CircuitUnit("mlp_neuron", 0, index=3)
    mlp_direction = CircuitUnit("mlp_direction", 0, index=0)
    head_direction = CircuitUnit("head_direction", 0, head=1, index=1)
    units = [neuron, mlp_direction, head_direction]
    patches = {
        neuron.name: torch.tensor(1.5),
        mlp_direction.name: torch.tensor(2.5),
        head_direction.name: torch.tensor(-1.5),
    }
    with torch.no_grad():
        with patch_fine_units(model, patches, units, bases):
            combined = float(
                sequence_score(model, item.input_ids, item.prompt_len, ledger).detach()
            )
        with patch_fine_units(model, {neuron.name: patches[neuron.name]}, [neuron], bases):
            with patch_fine_units(
                model, {mlp_direction.name: patches[mlp_direction.name]}, [mlp_direction], bases
            ):
                with patch_fine_units(
                    model, {head_direction.name: patches[head_direction.name]}, [head_direction], bases
                ):
                    sequential = float(
                        sequence_score(model, item.input_ids, item.prompt_len, ledger).detach()
                    )
    assert combined == pytest.approx(sequential, rel=1e-6, abs=1e-7)


def test_attribution_patching_matches_exact_effects():
    torch.manual_seed(6)
    model = _tiny_llama()
    items = [_batch(8), _batch(9)]
    buckets = ["step:retrieval", "step:binding"]
    bases = fit_direction_bases(
        model,
        items,
        kinds=("head_direction", "mlp_direction"),
        direction_rank=2,
    )
    units = [CircuitUnit("mlp_neuron", 0, index=index) for index in range(4)]
    units += [CircuitUnit("mlp_direction", 0, index=index) for index in range(2)]
    units += [CircuitUnit("head_direction", 0, head=0, index=index) for index in range(2)]
    means = fine_unit_means(model, items, units, bases)
    screen = attribution_screen(
        model,
        items,
        buckets,
        units,
        bases,
        means,
        top_units=len(units),
        min_per_kind=0,
    )
    candidate_units = [unit for unit in units if unit.name in screen["profiles"]]
    ledger = PassLedger()
    caches = warm_fine_patch_caches(model, items, candidate_units, bases, ledger)
    exact_profiles: dict[str, dict[str, float]] = {unit.name: {} for unit in candidate_units}
    for item_index, (item, cache) in enumerate(zip(items, caches)):
        for unit in candidate_units:
            mean = means[unit.name]
            effect = fine_unit_ablation_effect_cached(
                model, item, unit, mean, bases, cache, ledger
            )
            exact_profiles[unit.name][buckets[item_index]] = float(effect)
    report = correlation_report(screen["profiles"], exact_profiles)
    assert report["n_entries"] > 0
    assert report["entry_pearson"] > 0.1
    assert report["magnitude_pearson"] > 0.1

    # Finite-difference check of the attribution estimate for one neuron.
    neuron = units[0]
    item = items[0]
    clean = capture_fine_activations(model, item.input_ids, [neuron], bases)[neuron.name]
    mean = means[neuron.name]
    delta = mean.reshape(()) - clean.reshape(-1)
    epsilon = 1e-3
    with torch.no_grad():
        with patch_fine_units(
            model, {neuron.name: clean + epsilon * delta.reshape(1, -1)}, [neuron], bases
        ):
            shifted = float(sequence_score(model, item.input_ids, item.prompt_len).detach())
        baseline = float(sequence_score(model, item.input_ids, item.prompt_len).detach())
    # Attribution is damage-positive (score loss under ablation), matching the
    # exact mean-ablation profiles.
    finite_difference = (baseline - shifted) / epsilon
    attributed = screen["profiles"][neuron.name][buckets[0]]
    assert finite_difference == pytest.approx(attributed, rel=0.1, abs=0.05)


def test_head_direction_attribution_nonzero_and_correlates():
    torch.manual_seed(10)
    model = _tiny_llama()
    items = [_batch(11), _batch(12)]
    buckets = ["step:retrieval", "step:binding"]
    bases = fit_direction_bases(model, items, kinds=("head_direction",), direction_rank=4)
    units = [
        CircuitUnit("head_direction", 0, head=0, index=index) for index in range(4)
    ] + [CircuitUnit("head_direction", 0, head=1, index=index) for index in range(4)]
    means = fine_unit_means(model, items, units, bases)
    screen = attribution_screen(
        model,
        items,
        buckets,
        units,
        bases,
        means,
        top_units=len(units),
        min_per_kind=0,
    )
    assert set(screen["profiles"]) == {unit.name for unit in units}
    assert all(screen["magnitudes"][unit.name] > 0.0 for unit in units)
    ledger = PassLedger()
    caches = warm_fine_patch_caches(model, items, units, bases, ledger)
    exact: dict[str, dict[str, float]] = {unit.name: {} for unit in units}
    for item_index, (item, cache) in enumerate(zip(items, caches)):
        for unit in units:
            exact[unit.name][buckets[item_index]] = fine_unit_ablation_effect_cached(
                model, item, unit, means[unit.name], bases, cache, ledger
            )
    report = correlation_report({unit.name: screen["profiles"][unit.name] for unit in units}, exact)
    assert report["n_entries"] > 0
    assert report["entry_pearson"] > 0.0
    assert report["magnitude_pearson"] > 0.0


def test_random_controls_match_kind_mix():
    torch.manual_seed(7)
    model = _tiny_llama()
    pool = iter_fine_units(
        model,
        kinds=("mlp_neuron", "head_direction", "mlp_direction"),
        direction_rank=2,
    )
    cluster = [unit for unit in pool if unit.kind == "mlp_neuron"][:2]
    cluster += [unit for unit in pool if unit.kind == "mlp_direction"][:1]
    cluster += [unit for unit in pool if unit.kind == "head_direction"][:1]
    sets = matched_fine_random_sets(
        cluster, pool, random.Random(0), n_sets=3, layer_window=1, exclude=set()
    )
    cluster_kinds: dict[str, int] = {}
    for unit in cluster:
        cluster_kinds[unit.kind] = cluster_kinds.get(unit.kind, 0) + 1
    cluster_names = {unit.name for unit in cluster}
    assert len(sets) == 3
    for sample in sets:
        kinds: dict[str, int] = {}
        for unit in sample:
            kinds[unit.kind] = kinds.get(unit.kind, 0) + 1
            assert unit.name not in cluster_names
        assert kinds == cluster_kinds
    assert fine_units_for_granularity(
        model, "neuron", fine_unit_kinds=("mlp_neuron",), direction_rank=2
    )
    assert not fine_units_for_granularity(model, "component", direction_rank=2)


def test_fine_sufficiency_underpowered_flag():
    torch.manual_seed(8)
    model = _tiny_llama()
    item = _batch(10)
    ledger = PassLedger()
    from tardigrad.circuits.patching import default_units

    component_units = [
        unit for unit in default_units(model, {}) if unit.kind in ("head", "mlp")
    ][:4]
    caches = warm_item_patch_caches(
        model, [item], component_units, ledger, neuron_group_size=0
    )
    neurons = iter_fine_units(model, kinds=("mlp_neuron",), direction_rank=1)
    result = fine_structure_sufficiency(
        model,
        [item],
        component_units,
        neurons[:1],
        [neurons[1:2]],
        {},
        caches,
        ledger,
        min_gap=0.0,
        min_items=15,
        seed=0,
    )
    assert result["n_items"] == 1
    assert result["sufficiency_underpowered"] is True
    assert "n_used" in result and "n_skipped" in result


def test_fine_probe_config_parses():
    path = Path("experiments/distill/configs/label-free-structure-fine-probe.yaml")
    payload = yaml.safe_load(path.read_text())["label_free"]
    assert payload["unit_granularity"] == "mixed"
    assert payload["fine_unit_kinds"] == ["mlp_neuron", "head_direction", "mlp_direction"]
    assert payload["direction_rank"] == 16
    assert payload["screen_top_units"] == 400
    assert payload["screen_min_per_kind"] == 32
    assert payload["cluster_proof_max_units"] == 64
    assert payload["sufficiency_min_gap"] == 0.2
    assert payload["sufficiency_min_items"] == 15
    assert payload["k_range"] == [3, 12]
    assert payload["stability_resamples"] == 5
    assert payload["probe_discovery_modes"] == ["components"]


def test_fine_probe_end_to_end_tiny():
    torch.manual_seed(9)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    from experiments.distill.edit_factor import tokenize_example

    examples = build_label_free_splits(
        seed=1,
        n_discovery_per_surface=1,
        n_confirmation_per_surface=0,
        n_held_out_per_surface=1,
        reasoning_n_train=1,
        reasoning_n_val=0,
    )
    raw: dict[str, list] = {}
    for skill, items in examples.items():
        raw[skill] = []
        for item in items:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool != "discovery":
                continue
            raw[skill].append(tokenize_example(tokenizer, item, 48))
    batches = expand_batches_all_step_targets(raw, examples, tokenizer, max_length=48)
    ledger = PassLedger()
    result = discover_and_cluster(
        model,
        batches,
        examples,
        examples,
        ledger,
        {
            "circuit_size": 2,
            "structure_modes": ["components"],
            "unit_sample": 0,
            "profile_top_units": 4,
            "n_clusters": 2,
            "k_range": [2, 3],
            "cluster_n_init": 2,
            "stability_resamples": 3,
            "seed": 0,
            "max_length": 48,
            "_tokenizer": tokenizer,
            "unit_granularity": "mixed",
            "fine_unit_kinds": ["mlp_neuron", "head_direction", "mlp_direction"],
            "direction_rank": 2,
            "screen_top_units": 8,
            "screen_min_per_kind": 1,
            "cluster_proof_max_units": 4,
            "sufficiency_min_gap": 0.0,
            "sufficiency_min_items": 15,
            "progress_every": 100,
        },
    )
    assert result["unit_granularity"] == "mixed"
    assert result["attribution_screen"]["n_units_screened"] > 0
    assert result["attribution_screen"]["n_candidates"] > 0
    assert result["direction_bases"]
    assert "label_map" in result
    assert isinstance(result["cluster_quality"], dict)
    json.dumps(
        {
            "attribution_screen": result["attribution_screen"],
            "direction_bases": result["direction_bases"],
            "label_map": result["label_map"],
            "cluster_quality": result["cluster_quality"],
            "clusters": result["clusters"],
        },
        default=str,
    )
