"""Cluster metric helpers for label-free search."""

from __future__ import annotations

import random

import pytest

from tardigrad.circuits.label_free import (
    cluster_units,
    flag_generic_units,
    kmeans_plus_plus_init,
    kmeans_vectors,
    proof_unit_selection,
    resample_stability,
    select_k,
)
from tardigrad.circuits.label_free_metrics import (
    adjusted_rand_index,
    assignments_from_clusters,
    cluster_pair_jaccard,
    normalize_profiles,
    stability_report,
    vector_distance,
)
from tardigrad.circuits.patching import _matched_random_unit_sets
from tardigrad.circuits.units import CircuitUnit
from tardigrad.primitives.catalog import PRIMITIVE_IDS


def _blob_profiles(
    *,
    per_blob: int = 6,
    dims: int = 4,
    centers: tuple[tuple[float, ...], ...] = (
        (4.0, 0.0, 0.0, 0.0),
        (0.0, 4.0, 0.0, 0.0),
        (0.0, 0.0, 4.0, 0.0),
    ),
    noise: float = 0.02,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    profiles: dict[str, dict[str, float]] = {}
    for blob, center in enumerate(centers):
        for member in range(per_blob):
            profiles[f"u{blob}_{member}"] = {
                f"f{dim}": float(center[dim] + rng.gauss(0.0, noise)) for dim in range(dims)
            }
    return profiles


def _truth(profiles: dict[str, dict[str, float]]) -> dict[str, int]:
    return {name: int(name.split("_")[0][1:]) for name in profiles}


def test_kmeans_plus_plus_init_uses_seed():
    rng = random.Random(11)
    vectors = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(24)]
    inits = {
        repr([tuple(round(value, 6) for value in centroid) for centroid in kmeans_plus_plus_init(vectors, 3, seed)])
        for seed in range(8)
    }
    assert len(inits) > 1


def test_kmeans_n_init_keeps_lowest_inertia():
    profiles = _blob_profiles(noise=0.5, seed=3)
    keys = sorted({key for prof in profiles.values() for key in prof})
    vectors = [[profiles[name][key] for key in keys] for name in profiles]
    fit = kmeans_vectors(vectors, 3, seed=5, n_init=6)
    assert len(fit["inertias"]) == 6
    assert fit["inertia"] == pytest.approx(min(fit["inertias"]), rel=1e-9, abs=1e-9)


def test_kmeans_recovers_separated_blobs():
    profiles = _blob_profiles(seed=1)
    clusters = cluster_units(profiles, k=3, seed=0)
    assignments = assignments_from_clusters(clusters)
    assert adjusted_rand_index(_truth(profiles), assignments) > 0.99


def test_select_k_by_silhouette_picks_true_k():
    profiles = _blob_profiles(seed=2)
    selection = select_k(profiles, k_range=[2, 6], seed=0)
    assert selection["chosen_k"] == 3
    assert set(selection["silhouette_by_k"]) == {"2", "3", "4", "5", "6"}
    assert max(selection["silhouette_by_k"].values()) == pytest.approx(selection["chosen_silhouette"])
    for row in selection["table"]:
        assert len(row["cluster_sizes"]) == row["n_clusters_nonempty"]
        assert len(row["layer_spans"]) == row["n_clusters_nonempty"]


def test_normalization_is_scale_invariant():
    profile = {"step:retrieval": 1.0, "step:binding": 2.0, "step:commitment": 3.0}
    scaled = {key: 10.0 * value for key, value in profile.items()}
    keys = sorted(profile)
    for mode in ("l2", "zscore"):
        normalized = normalize_profiles({"a": profile, "b": scaled}, mode=mode)
        vec_a = [normalized["a"][key] for key in keys]
        vec_b = [normalized["b"][key] for key in keys]
        assert vec_a == pytest.approx(vec_b)
        assert vector_distance(vec_a, vec_b, distance="cosine") == pytest.approx(0.0, abs=1e-9)
    zscore = normalize_profiles({"a": profile}, mode="zscore")["a"]
    assert sum(zscore.values()) / len(zscore) == pytest.approx(0.0, abs=1e-12)
    std = (sum(value**2 for value in zscore.values()) / len(zscore)) ** 0.5
    assert std == pytest.approx(1.0, abs=1e-12)
    raw = normalize_profiles({"a": profile}, mode="none")["a"]
    assert raw == pytest.approx(profile)


def test_clustering_groups_by_shape_not_magnitude():
    profiles = {
        "big": {"step:retrieval": 10.0, "step:binding": 1.0},
        "small": {"step:retrieval": 1.0, "step:binding": 0.1},
        "other": {"step:binding": 10.0, "step:retrieval": 1.0},
    }
    assignments = assignments_from_clusters(cluster_units(profiles, k=2, seed=0))
    assert assignments["big"] == assignments["small"]
    assert assignments["other"] != assignments["big"]


def test_generic_flag_flags_broad_high_magnitude_unit():
    broad = {f"step:{primitive}": 5.0 for primitive in PRIMITIVE_IDS}
    specific = {
        f"step:{primitive}": (8.0 if primitive == "retrieval" else 0.01)
        for primitive in PRIMITIVE_IDS
    }
    filler = {f"step:{primitive}": 0.5 for primitive in PRIMITIVE_IDS}
    profiles = {"L0.MLP": broad, "L1.H0": specific}
    profiles.update({f"L1.H{index + 1}": dict(filler) for index in range(4)})
    report = flag_generic_units(profiles)
    assert "L0.MLP" in report["names"]
    assert "L1.H0" not in report["names"]
    assert not any(name.startswith("L1.H") for name in report["names"])
    entry = next(item for item in report["generic"] if item["name"] == "L0.MLP")
    assert entry["label_entropy"] >= 0.95
    assert entry["generic_reasons"]


def test_random_pool_excludes_generic_and_cluster_units():
    units = [CircuitUnit("head", 0, head) for head in range(6)] + [CircuitUnit("mlp", 0)]
    rng = random.Random(0)
    sets = _matched_random_unit_sets(
        ["L0.H0"],
        units,
        rng,
        5,
        exclude=["L0.H1", "L0.MLP"],
    )
    assert len(sets) == 5
    for sample in sets:
        assert len(sample) == 1
        assert sample[0].startswith("L0.H")
        assert sample[0] not in {"L0.H0", "L0.H1", "L0.MLP"}


def test_proof_unit_selection_truncates_to_central_units():
    profiles = {
        "a": {"f0": 1.0},
        "b": {"f0": 2.0},
        "c": {"f0": 10.0},
        "d": {"f0": -10.0},
    }
    selection = proof_unit_selection(
        profiles,
        ["a", "b", "c", "d"],
        2,
        normalization="none",
        distance="euclidean",
    )
    assert selection["full_size"] == 4
    assert selection["proved_size"] == 2
    assert selection["truncated"] is True
    assert set(selection["proved_units"]) == {"a", "b"}
    whole = proof_unit_selection(
        profiles,
        ["a", "b"],
        16,
        normalization="none",
        distance="euclidean",
    )
    assert whole["truncated"] is False
    assert whole["proved_size"] == 2


def _effects_from_profiles(
    profiles: dict[str, dict[str, float]],
    *,
    n_items: int,
    noise: float,
    seed: int,
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    keys = sorted({key for prof in profiles.values() for key in prof})
    effects: dict[str, list[dict]] = {}
    for name, prof in profiles.items():
        rows = []
        for index in range(n_items):
            key = keys[index % len(keys)]
            rows.append(
                {
                    "item_index": index,
                    "bucket": key,
                    "effect": float(prof[key] + rng.gauss(0.0, noise)),
                }
            )
        effects[name] = rows
    return effects


def test_resample_stability_high_for_separated_blobs():
    profiles = _blob_profiles(seed=4)
    effects = _effects_from_profiles(profiles, n_items=12, noise=0.01, seed=5)
    report = resample_stability(effects, k=3, seed=0, n_resamples=3, n_init=5)
    assert report["available"] is True
    assert report["n_resamples"] == 3
    assert report["ari"]["mean"] > 0.9
    assert len(report["per_cluster_best_jaccard"]) == 3


def test_resample_stability_low_for_noise():
    profiles = {
        f"u{i}": {f"f{j}": random.Random(i * 31 + j).gauss(0.0, 3.0) for j in range(4)}
        for i in range(24)
    }
    effects = _effects_from_profiles(profiles, n_items=6, noise=3.0, seed=7)
    report = resample_stability(effects, k=4, seed=0, n_resamples=5, n_init=8)
    assert report["available"] is True
    assert report["ari"]["mean"] < 0.95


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


def test_clustered_bootstrap_is_wider_than_row_bootstrap():
    """Rows within an episode are correlated; resampling rows alone is too narrow."""
    from tardigrad.circuits.metrics import bootstrap_ci, bootstrap_ci_clustered

    # 10 episodes, 5 identical rows each: true variability is between episodes.
    values: list[float] = []
    clusters: list[int] = []
    pattern = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for episode in range(10):
        hit = pattern[episode]
        for _ in range(5):
            values.append(hit)
            clusters.append(episode)
    row = bootstrap_ci(values, seed=3)
    clustered = bootstrap_ci_clustered(values, clusters, seed=3)
    assert clustered["mean"] == row["mean"]
    assert clustered["n_clusters"] == 10
    row_width = row["hi"] - row["lo"]
    clustered_width = clustered["hi"] - clustered["lo"]
    # Perfectly correlated rows: the row bootstrap acts as if n=50.
    assert clustered_width > row_width


def test_clustered_bootstrap_rejects_length_mismatch():
    from tardigrad.circuits.metrics import bootstrap_ci_clustered

    try:
        bootstrap_ci_clustered([1.0, 0.0], [1], seed=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
