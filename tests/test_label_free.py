"""CPU smoke for label-free structure search."""

from __future__ import annotations

import json

import pytest
import torch

from tardigrad.circuits.label_free import cluster_units, label_overlap_scores
from tardigrad.circuits.patch_cache import warm_item_patch_caches
from tardigrad.circuits.patching import default_units, structure_sufficiency
from tardigrad.circuits.label_free_data import build_label_free_splits, split_counts
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.tokenize import expand_batches_all_step_targets
from tests.test_primitives import _fake_tokenizer, _tiny_llama


def _sufficiency_items(count: int = 3) -> list[TokenBatch]:
    items: list[TokenBatch] = []
    for index in range(count):
        torch.manual_seed(10 + index)
        clean = torch.randint(0, 128, (10,))
        corrupt = clean.clone()
        corrupt[2:6] = (corrupt[2:6] + 11) % 128
        items.append(
            TokenBatch(
                skill="toy",
                split="train",
                input_ids=clean,
                prompt_len=4,
                corrupted_ids=corrupt,
                corrupted_prompt_len=4,
            )
        )
    return items


def test_structure_sufficiency_empty_and_full_sets():
    torch.manual_seed(0)
    model = _tiny_llama()
    units = [unit for unit in default_units(model, {}) if unit.kind in ("head", "mlp")]
    items = _sufficiency_items()
    ledger = PassLedger()
    caches = warm_item_patch_caches(model, items, units, ledger, neuron_group_size=0)
    kwargs = {"neuron_group_size": 0, "min_gap": 0.0, "n_random_sets": 3, "seed": 0, "caches": caches}

    empty = structure_sufficiency(model, items, units, [], ledger, **kwargs)
    full = structure_sufficiency(model, items, units, [unit.name for unit in units], ledger, **kwargs)

    assert empty["cluster_recovery"]["mean"] == pytest.approx(0.0, abs=1e-4)
    assert full["cluster_recovery"]["mean"] == pytest.approx(1.0, abs=1e-3)
    assert full["n_used"] >= 1
    assert full["n_baseline_units"] == len(units)
    assert empty["n_baseline_units"] == len(units)
    for key in (
        "cluster_recovery",
        "random_recovery",
        "random_recovery_per_item",
        "paired_gap",
        "n_used",
        "n_skipped",
        "sufficiency_beats_random",
        "sufficiency_degenerate",
    ):
        assert key in full
    assert empty["n_random_sets"] == 3
    assert full["sufficiency_degenerate"] is False


def test_structure_sufficiency_uses_full_baseline_for_sampled_units():
    torch.manual_seed(2)
    model = _tiny_llama()
    all_units = [unit for unit in default_units(model, {}) if unit.kind in ("head", "mlp")]
    sampled = all_units[:2]
    items = _sufficiency_items(count=2)
    ledger = PassLedger()
    sampled_caches = warm_item_patch_caches(model, items, sampled, ledger, neuron_group_size=0)
    stats = structure_sufficiency(
        model,
        items,
        sampled,
        [sampled[0].name],
        ledger,
        neuron_group_size=0,
        min_gap=0.0,
        n_random_sets=2,
        seed=0,
        caches=sampled_caches,
    )
    assert len(all_units) > len(sampled)
    assert stats["n_baseline_units"] == len(all_units)
    assert stats["n_items"] == len(items)
    assert stats["cluster_units"] == [sampled[0].name]
    assert stats["n_random_sets"] == 2
    assert stats["random_set_sizes"] == [1, 1]


def test_structure_sufficiency_skips_small_gaps():
    torch.manual_seed(1)
    model = _tiny_llama()
    units = [unit for unit in default_units(model, {}) if unit.kind in ("head", "mlp")][:4]
    items = _sufficiency_items(count=2)
    ledger = PassLedger()
    stats = structure_sufficiency(
        model,
        items,
        units,
        [units[0].name],
        ledger,
        neuron_group_size=0,
        min_gap=1e6,
        n_random_sets=1,
        seed=0,
    )
    assert stats["n_used"] == 0
    assert stats["n_skipped"] == len(items)
    assert stats["cluster_recovery"]["mean"] == 0.0


def test_probe_payload_new_keys_json_serializable():
    from experiments.distill.label_free_structure_search import extrapolate_gpu_hours
    from tardigrad.circuits.label_free import (
        flag_generic_units,
        resample_stability,
        select_k,
        unit_magnitude,
    )

    profiles = {
        f"u{blob}_{member}": {
            f"f{dim}": (4.0 if dim == blob else 0.0) + 0.05 * (((blob * 7 + member * 3 + dim) % 5) - 2)
            for dim in range(3)
        }
        for blob in range(3)
        for member in range(4)
    }
    effects = {
        name: [
            {"item_index": index, "bucket": f"f{index % 3}", "effect": float(prof[f"f{index % 3}"])}
            for index in range(9)
        ]
        for name, prof in profiles.items()
    }
    selection = select_k(profiles, k_range=[2, 5], seed=0)
    stability = resample_stability(effects, k=3, seed=0, n_resamples=3, n_init=3)
    generic = flag_generic_units(profiles)
    payload = {
        "cluster_quality": {"k_selection": selection, "resample_stability": stability},
        "k_selection": selection,
        "stability": stability,
        "unit_magnitudes": {name: unit_magnitude(prof) for name, prof in profiles.items()},
        "generic_units": generic["generic"],
        "generic_summary": {"names": generic["names"], "thresholds": generic["thresholds"]},
        "stage_seconds": {"discovery": 1.5, "profiling": 2.5, "clustering": 0.5, "cluster_proof": 3.0},
        "clusters": [],
    }
    payload["extrapolation"] = extrapolate_gpu_hours(
        0.01,
        probe_unit_sample=128,
        full_unit_sample=480,
        probe_mask_steps=8,
        full_mask_steps=16,
        stage_seconds=payload["stage_seconds"],
        probe_profile_top_units=100,
        full_profile_top_units=32,
        item_ratio=1.5,
    )
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["k_selection"]["chosen_k"] == 3
    assert decoded["extrapolation"]["method"] == "measured_stage_scaling"
    assert decoded["extrapolation"]["profiling_gpu_h"] > 0.0
    assert set(decoded["unit_magnitudes"]) == set(profiles)
    assert decoded["generic_summary"]["names"] == generic["names"]


def test_label_free_splits():
    ex = build_label_free_splits(
        seed=0,
        n_discovery_per_surface=1,
        n_confirmation_per_surface=1,
        n_held_out_per_surface=1,
        reasoning_n_train=2,
        reasoning_n_val=2,
    )
    counts = split_counts(ex)
    assert counts["discovery"] > 0
    assert counts["held_out_eval"] >= 15


def test_unit_ablation_profile_cache_matches_uncached():
    torch.manual_seed(2)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    from experiments.distill.edit_factor import tokenize_example
    from tardigrad.circuits.label_free import align_example_batch_pairs, unit_ablation_profile

    ex = build_label_free_splits(
        seed=3,
        n_discovery_per_surface=1,
        n_confirmation_per_surface=0,
        n_held_out_per_surface=0,
        reasoning_n_train=1,
        reasoning_n_val=0,
    )
    raw = {}
    for skill, items in ex.items():
        raw[skill] = []
        for item in items:
            if str((item.meta or {}).get("pool") or item.split) != "discovery":
                continue
            raw[skill].append(tokenize_example(tokenizer, item, 48))
    batches = expand_batches_all_step_targets(raw, ex, tokenizer, max_length=48)
    pairs = align_example_batch_pairs(ex, batches)
    ledger = PassLedger()
    units = default_units(model, {"unit_kinds": ["head"]})[:2]
    name = units[0].name
    uncached = unit_ablation_profile(
        model, name, units, pairs, ledger, tokenizer=tokenizer, max_length=48, caches=None
    )
    batch_list = [b for _, b in pairs]
    from tardigrad.circuits.patch_cache import warm_item_patch_caches

    caches = warm_item_patch_caches(model, batch_list, units, ledger, neuron_group_size=0)
    cached = unit_ablation_profile(
        model, name, units, pairs, ledger, tokenizer=tokenizer, max_length=48, caches=caches
    )
    assert uncached.keys() == cached.keys()
    for key in uncached:
        assert cached[key] == pytest.approx(uncached[key], rel=1e-4, abs=1e-4)


def test_label_free_cluster_and_tiny_discover():
    torch.manual_seed(0)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    from experiments.distill.edit_factor import tokenize_example
    from tardigrad.circuits.label_free import discover_and_cluster

    ex = build_label_free_splits(
        seed=1,
        n_discovery_per_surface=1,
        n_confirmation_per_surface=1,
        n_held_out_per_surface=1,
        reasoning_n_train=1,
        reasoning_n_val=1,
    )
    raw = {}
    for skill, items in ex.items():
        raw[skill] = []
        for item in items:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool != "discovery":
                continue
            raw[skill].append(tokenize_example(tokenizer, item, 48))
    batches = expand_batches_all_step_targets(raw, ex, tokenizer, max_length=48)
    ledger = PassLedger()
    out = discover_and_cluster(
        model,
        batches,
        ex,
        ex,
        ledger,
        {
            "circuit_size": 2,
            "structure_modes": ["components"],
            "unit_sample": 0,
            "profile_top_units": 4,
            "n_clusters": 2,
            "seed": 0,
            "max_length": 48,
            "_tokenizer": tokenizer,
        },
    )
    assert out.get("discovery")
    assert out.get("cluster_quality")
    profiles = {
        "u1": {"step:retrieval": 1.0, "step:binding": 0.1},
        "u2": {"step:retrieval": 0.9, "step:binding": 0.0},
        "u3": {"step:binding": 1.0, "step:retrieval": 0.0},
    }
    clusters = cluster_units(profiles, k=2, seed=0)
    assert len(clusters) >= 1
    overlap = label_overlap_scores(clusters[0], profiles)
    assert "retrieval" in overlap
