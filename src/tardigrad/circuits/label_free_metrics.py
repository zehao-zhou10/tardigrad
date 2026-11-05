"""Cluster quality metrics for label-free unit profiles."""

from __future__ import annotations

import math
import random


def _profile_vector(profile: dict[str, float], keys: list[str]) -> list[float]:
    return [float(profile.get(key, 0.0)) for key in keys]


def _euclidean(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def assignments_from_clusters(clusters: list[list[str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for cid, members in enumerate(clusters):
        for name in members:
            out[name] = cid
    return out


def adjusted_rand_index(labels_a: dict[str, int], labels_b: dict[str, int]) -> float:
    names = set(labels_a) & set(labels_b)
    if len(names) < 2:
        return 1.0
    contingency: dict[tuple[int, int], int] = {}
    a_sizes: dict[int, int] = {}
    b_sizes: dict[int, int] = {}
    for name in names:
        i, j = labels_a[name], labels_b[name]
        contingency[(i, j)] = contingency.get((i, j), 0) + 1
        a_sizes[i] = a_sizes.get(i, 0) + 1
        b_sizes[j] = b_sizes.get(j, 0) + 1
    n = sum(contingency.values())
    index = sum(comb * (comb - 1) for comb in contingency.values()) / 2.0
    a_sum = sum(c * (c - 1) for c in a_sizes.values()) / 2.0
    b_sum = sum(c * (c - 1) for c in b_sizes.values()) / 2.0
    expected = a_sum * b_sum / max(1e-9, (n * (n - 1) / 2.0))
    max_index = 0.5 * (a_sum + b_sum)
    if abs(max_index - expected) < 1e-12:
        return 1.0 if abs(index - expected) < 1e-12 else 0.0
    return float((index - expected) / (max_index - expected))


def cluster_pair_jaccard(labels_a: dict[str, int], labels_b: dict[str, int]) -> float:
    names = set(labels_a) & set(labels_b)
    if not names:
        return 0.0
    agree = sum(1 for name in names if labels_a[name] == labels_b[name])
    return float(agree / len(names))


def cluster_best_match_jaccard(
    reference: list[list[str]],
    other: list[list[str]],
) -> dict[int, float]:
    """For each reference cluster, the best Jaccard overlap with a cluster in ``other``."""
    other_sets = [set(members) for members in other]
    scores: dict[int, float] = {}
    for idx, members in enumerate(reference):
        ref = set(members)
        best = 0.0
        for candidate in other_sets:
            union = ref | candidate
            if not union:
                continue
            best = max(best, len(ref & candidate) / len(union))
        scores[idx] = float(best)
    return scores


def mean_silhouette(
    profiles: dict[str, dict[str, float]],
    assignments: dict[str, int],
) -> float:
    keys = sorted({key for prof in profiles.values() for key in prof})
    names = [name for name in profiles if name in assignments]
    if len(names) < 2 or len(set(assignments.values())) < 2:
        return 0.0
    vectors = {name: _profile_vector(profiles[name], keys) for name in names}
    scores: list[float] = []
    for name in names:
        cid = assignments[name]
        same = [other for other in names if assignments[other] == cid and other != name]
        if not same:
            continue
        a = sum(_euclidean(vectors[name], vectors[other]) for other in same) / len(same)
        b_dist = float("inf")
        for other_cid in set(assignments.values()):
            if other_cid == cid:
                continue
            others = [other for other in names if assignments[other] == other_cid]
            if not others:
                continue
            mean_d = sum(_euclidean(vectors[name], vectors[other]) for other in others) / len(others)
            b_dist = min(b_dist, mean_d)
        if not math.isfinite(b_dist):
            continue
        denom = max(a, b_dist)
        scores.append((b_dist - a) / denom if denom > 1e-12 else 0.0)
    return float(sum(scores) / len(scores)) if scores else 0.0


def cluster_separation_ratio(
    profiles: dict[str, dict[str, float]],
    assignments: dict[str, int],
) -> float:
    keys = sorted({key for prof in profiles.values() for key in prof})
    names = [name for name in profiles if name in assignments]
    clusters = sorted(set(assignments.values()))
    if len(clusters) < 2:
        return 0.0
    centroids: dict[int, list[float]] = {}
    for cid in clusters:
        members = [name for name in names if assignments[name] == cid]
        if not members:
            continue
        vecs = [_profile_vector(profiles[name], keys) for name in members]
        centroids[cid] = [sum(row[i] for row in vecs) / len(vecs) for i in range(len(keys))]
    between: list[float] = []
    for i, ci in enumerate(clusters):
        for cj in clusters[i + 1 :]:
            if ci in centroids and cj in centroids:
                between.append(_euclidean(centroids[ci], centroids[cj]))
    within: list[float] = []
    for name in names:
        cid = assignments[name]
        if cid not in centroids:
            continue
        within.append(_euclidean(_profile_vector(profiles[name], keys), centroids[cid]))
    if not between or not within:
        return 0.0
    return float(sum(between) / len(between) / max(1e-9, sum(within) / len(within)))


def stability_report(
    profiles: dict[str, dict[str, float]],
    *,
    k: int,
    seeds: tuple[int, ...],
    cluster_fn,
) -> dict:
    """cluster_fn(profiles, k, seed) -> list[list[str]]."""
    if not profiles:
        return {"n_clusters": 0, "seeds": list(seeds)}
    runs = [cluster_fn(profiles, k=k, seed=s) for s in seeds]
    active = [r for r in runs if r]
    n_chosen = len(active[0]) if active else 0
    assigns = [assignments_from_clusters(r) for r in active]
    primary = assigns[0]
    silhouette = mean_silhouette(profiles, primary)
    separation = cluster_separation_ratio(profiles, primary)
    out: dict = {
        "n_clusters_requested": k,
        "n_clusters_nonempty": n_chosen,
        "method": "kmeans_profile_ablation",
        "silhouette_mean": silhouette,
        "separation_ratio": separation,
        "seeds": list(seeds),
    }
    if len(assigns) >= 2:
        out["adjusted_rand_index"] = adjusted_rand_index(assigns[0], assigns[1])
        out["assignment_jaccard"] = cluster_pair_jaccard(assigns[0], assigns[1])
    return out
