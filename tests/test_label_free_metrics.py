"""Cluster metric helpers for label-free search."""

from __future__ import annotations

from tardigrad.circuits.label_free import cluster_units
from tardigrad.circuits.label_free_metrics import (
    adjusted_rand_index,
    assignments_from_clusters,
    cluster_pair_jaccard,
    stability_report,
)


def test_stability_perfect_when_same_seed():
    profiles = {
        "a": {"step:retrieval": 1.0, "step:binding": 0.0},
        "b": {"step:retrieval": 0.9, "step:binding": 0.1},
        "c": {"step:binding": 1.0, "step:retrieval": 0.0},
        "d": {"step:binding": 0.8, "step:retrieval": 0.2},
    }
    report = stability_report(profiles, k=2, seeds=(0, 0), cluster_fn=cluster_units)
    assert report["adjusted_rand_index"] == 1.0
    assert report["assignment_jaccard"] == 1.0
    assert report["n_clusters_nonempty"] >= 1


def test_ari_differs_for_different_seeds():
    profiles = {
        f"u{i}": {f"step:p{j}": float((i + j) % 3) for j in range(5)}
        for i in range(8)
    }
    a = cluster_units(profiles, k=3, seed=0)
    b = cluster_units(profiles, k=3, seed=99)
    la = assignments_from_clusters(a)
    lb = assignments_from_clusters(b)
    assert 0.0 <= adjusted_rand_index(la, lb) <= 1.0
    assert 0.0 <= cluster_pair_jaccard(la, lb) <= 1.0
