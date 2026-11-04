"""CPU smoke for label-free structure search."""

from __future__ import annotations

import pytest
import torch

from tardigrad.circuits.label_free import cluster_units, label_overlap_scores
from tardigrad.circuits.patching import default_units
from tardigrad.circuits.label_free_data import build_label_free_splits, split_counts
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.tokenize import expand_batches_all_step_targets
from tests.test_primitives import _fake_tokenizer, _tiny_llama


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
