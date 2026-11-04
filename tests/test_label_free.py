"""CPU smoke for label-free structure search."""

from __future__ import annotations

import torch

from tardigrad.circuits.label_free import cluster_units, label_overlap_scores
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
    profiles = {
        "u1": {"step:retrieval": 1.0, "step:binding": 0.1},
        "u2": {"step:retrieval": 0.9, "step:binding": 0.0},
        "u3": {"step:binding": 1.0, "step:retrieval": 0.0},
    }
    clusters = cluster_units(profiles, k=2, seed=0)
    assert len(clusters) >= 1
    overlap = label_overlap_scores(clusters[0], profiles)
    assert "retrieval" in overlap
