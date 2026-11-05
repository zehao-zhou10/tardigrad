"""Label-free structure discovery, clustering, and held-out confirmation."""

from __future__ import annotations

import random
import time
from typing import Any

from torch import nn

from tardigrad.circuits.discovery import discover_circuit, validate_structure, _units_by_name
from tardigrad.circuits.label_free_metrics import (
    adjusted_rand_index,
    assignments_from_clusters,
    cluster_best_match_jaccard,
    cluster_pair_jaccard,
    mean_silhouette,
    stability_report,
)
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patch_cache import warm_item_patch_caches, unit_mean_ablation_cached
from tardigrad.circuits.patching import baseline_units_for_model, default_units, structure_sufficiency
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS
from tardigrad.primitives.steps import steps_from_meta


def unit_ablation_effects(
    model: nn.Module,
    unit_name: str,
    units: list,
    pairs: list[tuple[SkillExample, TokenBatch]],
    ledger: PassLedger,
    *,
    tokenizer,
    max_length: int,
    caches: list | None = None,
) -> list[dict[str, Any]]:
    """Per-item mean-ablation drops for one unit, kept for item bootstrap resampling."""
    lookup = {u.name: u for u in units}
    unit = lookup.get(unit_name)
    if unit is None:
        return []
    if caches is None:
        batch_list = [batch for _, batch in pairs]
        caches = warm_item_patch_caches(model, batch_list, units, ledger, neuron_group_size=0)
    effects: list[dict[str, Any]] = []
    for index, ((example, item), cache) in enumerate(zip(pairs, caches)):
        key = _example_bucket(example, item, tokenizer=tokenizer, max_length=max_length)
        drop = unit_mean_ablation_cached(model, item, unit, cache, ledger)
        effects.append({"item_index": int(index), "bucket": key, "effect": float(drop)})
    return effects


def unit_ablation_profile(
    model: nn.Module,
    unit_name: str,
    units: list,
    pairs: list[tuple[SkillExample, TokenBatch]],
    ledger: PassLedger,
    *,
    tokenizer,
    max_length: int,
    caches: list | None = None,
) -> dict[str, float]:
    effects = unit_ablation_effects(
        model,
        unit_name,
        units,
        pairs,
        ledger,
        tokenizer=tokenizer,
        max_length=max_length,
        caches=caches,
    )
    return build_profiles({unit_name: effects}).get(unit_name, {})


def build_profiles(
    effects_by_unit: dict[str, list[dict[str, Any]]],
    *,
    item_indices: list[int] | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate per-item unit effects into bucket-mean profile vectors.

    ``item_indices`` (with replacement) lets callers bootstrap step items and
    rebuild profile vectors from the very same effects used for clustering.
    """
    profiles: dict[str, dict[str, float]] = {}
    for name, effects in effects_by_unit.items():
        if item_indices is None:
            selected = list(effects)
        else:
            selected = [effects[i] for i in item_indices if 0 <= i < len(effects)]
        buckets: dict[str, list[float]] = {}
        for row in selected:
            buckets.setdefault(str(row["bucket"]), []).append(float(row["effect"]))
        profiles[name] = {
            key: float(sum(values) / len(values)) for key, values in buckets.items() if values
        }
    return profiles


def _example_bucket(example: SkillExample, item: TokenBatch, *, tokenizer, max_length: int) -> str:
    steps = steps_from_meta(example.meta)
    if steps and item.score_start is not None:
        from tardigrad.primitives.step_metrics import _fit_through

        for idx, step in enumerate(steps):
            _full, token_index = _fit_through(tokenizer, example.prompt, steps, idx, max_length)
            if token_index == int(item.score_start):
                return f"step:{step.primitive}"
        prim = str((example.meta or {}).get("primitive") or "episode")
        return f"episode:{prim}"
    if str(example.skill).startswith("reasoning_"):
        skill = str((example.meta or {}).get("reasoning_skill") or example.skill.replace("reasoning_", "", 1))
        return f"reasoning:{skill}"
    if example.skill == OFF_TARGET_SKILL or (example.meta or {}).get("off_target"):
        return "off_target"
    return f"episode:{example.skill}"


def align_example_batch_pairs(
    examples: dict[str, list[SkillExample]],
    batches: dict[str, list[TokenBatch]],
) -> list[tuple[SkillExample, TokenBatch]]:
    from tardigrad.primitives.tokenize import _align_batch_examples

    pairs: list[tuple[SkillExample, TokenBatch]] = []
    for skill, rows in batches.items():
        items = examples.get(skill, [])
        for example, batch in _align_batch_examples(items, rows):
            pairs.append((example, batch))
    return pairs


def _profile_vector(profile: dict[str, float], keys: list[str]) -> list[float]:
    return [float(profile.get(key, 0.0)) for key in keys]


def _sq_distance(a: list[float], b: list[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def kmeans_plus_plus_init(vectors: list[list[float]], k: int, seed: int) -> list[list[float]]:
    """Seed-dependent k-means++ initialisation (no dependency beyond stdlib)."""
    rng = random.Random(int(seed))
    n = len(vectors)
    if n == 0 or int(k) <= 0:
        return []
    first = rng.randrange(n)
    centroids = [list(vectors[first])]
    distances = [_sq_distance(vec, centroids[0]) for vec in vectors]
    for _ in range(1, min(int(k), n)):
        total = sum(distances)
        if total <= 1e-12:
            index = rng.randrange(n)
        else:
            target = rng.random() * total
            accumulated = 0.0
            index = n - 1
            for i, distance in enumerate(distances):
                accumulated += distance
                if accumulated >= target:
                    index = i
                    break
        centroids.append(list(vectors[index]))
        distances = [
            min(distance, _sq_distance(vec, centroids[-1]))
            for distance, vec in zip(distances, vectors)
        ]
    while len(centroids) < int(k):
        centroids.append(list(vectors[rng.randrange(n)]))
    return centroids


def _assign_vectors(
    vectors: list[list[float]],
    centroids: list[list[float]],
) -> tuple[list[int], float]:
    assignment: list[int] = []
    inertia = 0.0
    for vec in vectors:
        best = 0
        best_distance = _sq_distance(vec, centroids[0])
        for cid in range(1, len(centroids)):
            distance = _sq_distance(vec, centroids[cid])
            if distance < best_distance:
                best = cid
                best_distance = distance
        assignment.append(best)
        inertia += best_distance
    return assignment, float(inertia)


def _update_centroids(
    vectors: list[list[float]],
    assignment: list[int],
    centroids: list[list[float]],
    k: int,
    rng: random.Random,
) -> list[list[float]]:
    dim = len(vectors[0]) if vectors else 0
    sums = [[0.0] * dim for _ in range(k)]
    counts = [0] * k
    for vec, cid in zip(vectors, assignment):
        counts[cid] += 1
        row = sums[cid]
        for i in range(dim):
            row[i] += vec[i]
    updated: list[list[float]] = []
    for cid in range(k):
        if counts[cid] == 0:
            farthest = max(
                range(len(vectors)),
                key=lambda i: _sq_distance(vectors[i], centroids[assignment[i]]),
            )
            updated.append(list(vectors[farthest]))
            continue
        updated.append([value / counts[cid] for value in sums[cid]])
    return updated


def _kmeans_once(
    vectors: list[list[float]],
    k: int,
    init_seed: int,
    *,
    max_iter: int = 50,
) -> tuple[list[int], float, list[list[float]]]:
    centroids = kmeans_plus_plus_init(vectors, k, init_seed)
    rng = random.Random(int(init_seed))
    assignment: list[int] = []
    inertia = 0.0
    previous: list[int] | None = None
    for _ in range(max(1, int(max_iter))):
        assignment, inertia = _assign_vectors(vectors, centroids)
        if previous is not None and assignment == previous:
            break
        previous = assignment
        centroids = _update_centroids(vectors, assignment, centroids, k, rng)
    return assignment, float(inertia), centroids


def kmeans_vectors(
    vectors: list[list[float]],
    k: int,
    *,
    seed: int = 0,
    n_init: int = 8,
    max_iter: int = 50,
) -> dict[str, Any]:
    """Seeded k-means++ with ``n_init`` restarts, keeping the lowest inertia."""
    n = len(vectors)
    if n == 0:
        return {"assignment": [], "inertia": 0.0, "inertias": [], "n_init": 0, "k": 0}
    k_eff = max(1, min(int(k), n))
    restarts = max(1, int(n_init))
    best_assignment: list[int] = [min(i, k_eff - 1) for i in range(n)]
    best_inertia = float("inf")
    inertias: list[float] = []
    for run in range(restarts):
        init_seed = int(seed) * 100_003 + run * 7_919
        assignment, inertia, _centroids = _kmeans_once(vectors, k_eff, init_seed, max_iter=max_iter)
        inertias.append(float(inertia))
        if inertia < best_inertia - 1e-12:
            best_inertia = float(inertia)
            best_assignment = assignment
    return {
        "assignment": best_assignment,
        "inertia": best_inertia,
        "inertias": inertias,
        "n_init": restarts,
        "k": k_eff,
    }


def cluster_units(
    profiles: dict[str, dict[str, float]],
    *,
    k: int,
    seed: int,
    n_init: int = 8,
) -> list[list[str]]:
    """Seeded k-means++ clustering of unit ablation profiles.

    Output order is canonical (largest cluster first, then by first member) so
    downstream per-cluster reports are stable across runs with the same seed.
    """
    k = int(k)
    if not profiles or k <= 0:
        return []
    keys = sorted({key for prof in profiles.values() for key in prof})
    names = list(profiles.keys())
    if len(names) <= k:
        return [[name] for name in names]
    vectors = [_profile_vector(profiles[name], keys) for name in names]
    fit = kmeans_vectors(vectors, k, seed=seed, n_init=n_init)
    groups: dict[int, list[str]] = {}
    for name, cid in zip(names, fit["assignment"]):
        groups.setdefault(int(cid), []).append(name)
    clusters = list(groups.values())
    clusters.sort(key=lambda group: (-len(group), sorted(group)[0]))
    return [
        sorted(group, key=lambda name: (-abs(float(profiles[name].get(keys[0], 0.0))), name))
        for group in clusters
    ]


def select_k(
    profiles: dict[str, dict[str, float]],
    *,
    k_range: list[int] | tuple[int, ...] | None,
    seed: int,
    n_init: int = 8,
    progress=None,
) -> dict[str, Any]:
    """Pick k by mean silhouette over ``k_range`` (None falls back to n_clusters)."""
    n_units = len(profiles)
    out: dict[str, Any] = {
        "method": "silhouette_profile_ablation",
        "n_units": int(n_units),
        "k_range": None,
        "silhouette_by_k": {},
        "table": [],
        "chosen_k": 0,
    }
    if n_units == 0:
        out["method"] = "empty"
        return out
    if k_range is None:
        out["method"] = "fallback_n_clusters"
        return out
    low = max(2, int(k_range[0]))
    high = min(int(k_range[1]), n_units - 1)
    out["k_range"] = [low, int(k_range[1])]
    out["effective_k_range"] = [low, high] if high >= low else [low, low]
    if high < low:
        chosen = max(1, min(n_units, max(2, low)))
        out["chosen_k"] = int(chosen)
        out["fallback"] = True
        out["table"] = [{"k": int(chosen), "silhouette": 0.0, "fallback": True}]
        out["silhouette_by_k"] = {str(int(chosen)): 0.0}
        return out
    best: dict[str, Any] | None = None
    for k in range(low, high + 1):
        clusters = cluster_units(profiles, k=k, seed=seed + 7 * k, n_init=n_init)
        assignments = assignments_from_clusters(clusters)
        silhouette = float(mean_silhouette(profiles, assignments))
        entry = {
            "k": int(k),
            "silhouette": silhouette,
            "n_clusters_nonempty": len(clusters),
            "cluster_sizes": sorted((len(members) for members in clusters), reverse=True),
        }
        out["table"].append(entry)
        out["silhouette_by_k"][str(k)] = silhouette
        if best is None or (silhouette, -k) > (best["silhouette"], -best["k"]):
            best = entry
        if progress is not None:
            progress("k_selection", k=k, silhouette=round(silhouette, 4), n_units=n_units)
    assert best is not None
    out["chosen_k"] = int(best["k"])
    out["chosen_silhouette"] = float(best["silhouette"])
    tied = sum(1 for entry in out["table"] if abs(entry["silhouette"] - best["silhouette"]) < 1e-12)
    out["silhouette_tied"] = bool(tied > 1)
    return out


def resample_stability(
    effects_by_unit: dict[str, list[dict[str, Any]]],
    *,
    k: int,
    seed: int,
    n_resamples: int = 5,
    n_init: int = 8,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    """Bootstrap step items, rebuild profiles, and recluster to measure stability."""
    if not effects_by_unit:
        return {"available": False, "n_resamples": 0, "reason": "no_profiles"}
    n_items = max((len(effects) for effects in effects_by_unit.values()), default=0)
    if n_items < 2:
        return {"available": False, "n_resamples": 0, "n_items": int(n_items), "reason": "too_few_items"}
    reference_profiles = build_profiles(effects_by_unit)
    reference_clusters = cluster_units(reference_profiles, k=k, seed=seed, n_init=n_init)
    reference = assignments_from_clusters(reference_clusters)
    resamples = max(3, int(n_resamples))
    rng = random.Random(int(seed) + 5_000)
    runs: list[dict[str, Any]] = []
    per_cluster: dict[int, list[float]] = {idx: [] for idx in range(len(reference_clusters))}
    heartbeat = max(1, int(progress_every))
    for index in range(resamples):
        sampled = [rng.randrange(n_items) for _ in range(n_items)]
        resampled_profiles = build_profiles(effects_by_unit, item_indices=sampled)
        clusters = cluster_units(resampled_profiles, k=k, seed=seed + 101 * (index + 1), n_init=n_init)
        assignments = assignments_from_clusters(clusters)
        ari = float(adjusted_rand_index(reference, assignments))
        jaccard = float(cluster_pair_jaccard(reference, assignments))
        best_match = cluster_best_match_jaccard(reference_clusters, clusters)
        for cid, value in best_match.items():
            per_cluster.setdefault(cid, []).append(float(value))
        runs.append(
            {
                "resample": int(index),
                "seed": int(seed + 101 * (index + 1)),
                "n_items": int(n_items),
                "n_unique_items": len(set(sampled)),
                "ari": ari,
                "assignment_jaccard": jaccard,
                "cluster_best_jaccard": {str(cid): float(value) for cid, value in best_match.items()},
                "n_clusters_nonempty": len(clusters),
            }
        )
        if progress is not None and index % heartbeat == 0:
            progress(
                "stability_resample",
                resample=index + 1,
                n_resamples=resamples,
                ari=round(ari, 4),
                jaccard=round(jaccard, 4),
            )
    aris = [run["ari"] for run in runs]
    jaccards = [run["assignment_jaccard"] for run in runs]
    ari_ci = bootstrap_ci(aris, seed=seed + 21)
    jaccard_ci = bootstrap_ci(jaccards, seed=seed + 22)
    return {
        "available": True,
        "method": "bootstrap_items_kmeans",
        "n_resamples": int(resamples),
        "n_items": int(n_items),
        "k": int(k),
        "ari": {
            **ari_ci,
            "min": float(min(aris)),
            "max": float(max(aris)),
            "values": aris,
        },
        "assignment_jaccard": {
            **jaccard_ci,
            "min": float(min(jaccards)),
            "max": float(max(jaccards)),
            "values": jaccards,
        },
        "per_cluster_best_jaccard": {
            str(cid): float(sum(values) / len(values))
            for cid, values in per_cluster.items()
            if values
        },
        "runs": runs,
    }


def label_overlap_scores(
    cluster_units: list[str],
    profiles: dict[str, dict[str, float]],
) -> dict[str, float]:
    """How much cluster ablation mass aligns with each human primitive label bucket."""
    totals = {pid: 0.0 for pid in PRIMITIVE_IDS}
    total = 0.0
    for name in cluster_units:
        prof = profiles.get(name, {})
        for key, val in prof.items():
            if not key.startswith("step:"):
                continue
            prim = key.split(":", 1)[-1]
            if prim in totals:
                totals[prim] += abs(float(val))
                total += abs(float(val))
    if total <= 0:
        return {pid: 0.0 for pid in PRIMITIVE_IDS}
    return {pid: float(totals[pid] / total) for pid in PRIMITIVE_IDS}


def _mean_ablation_drop_cached(
    model: nn.Module,
    items: list[TokenBatch],
    caches: list,
    units: list,
    names: list[str],
    ledger: PassLedger,
    *,
    progress=None,
    stage: str = "label_free_ablation",
    progress_every: int = 1,
) -> list[float]:
    circuit_units = _units_by_name(units, names)
    drops: list[float] = []
    heartbeat = max(1, int(progress_every))
    for index, (item, cache) in enumerate(zip(items, caches)):
        total = 0.0
        for unit in circuit_units:
            total += unit_mean_ablation_cached(model, item, unit, cache, ledger)
        drops.append(float(total))
        if progress is not None and index % heartbeat == 0:
            progress(stage, item=index + 1, n_items=len(items), n_units=len(circuit_units))
    return drops


def confirm_cluster_vs_random(
    model: nn.Module,
    items: list[TokenBatch],
    units: list,
    cluster_names: list[str],
    random_names: list[str],
    ledger: PassLedger,
    *,
    caches: list | None = None,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    if caches is None:
        caches = warm_item_patch_caches(model, items, units, ledger, neuron_group_size=0)
    circuit_drops = _mean_ablation_drop_cached(
        model,
        items,
        caches,
        units,
        cluster_names,
        ledger,
        progress=progress,
        stage="label_free_vs_random",
        progress_every=progress_every,
    )
    random_drops = _mean_ablation_drop_cached(
        model,
        items,
        caches,
        units,
        random_names,
        ledger,
        progress=progress,
        stage="label_free_vs_random",
        progress_every=progress_every,
    )
    c_ci = bootstrap_ci(circuit_drops, seed=0)
    r_ci = bootstrap_ci(random_drops, seed=1)
    return {
        "cluster_ablation": c_ci,
        "random_ablation": r_ci,
        "cluster_beats_random": float(c_ci["mean"]) > float(r_ci["hi"]),
    }


def cluster_held_out_proof(
    model: nn.Module,
    held_pairs: list[tuple[SkillExample, TokenBatch]],
    units: list,
    cluster_names: list[str],
    random_names: list[str],
    ledger: PassLedger,
    *,
    tokenizer,
    max_length: int,
    dominant_step_label: str | None,
    seed: int,
    sufficiency_min_gap: float = 0.5,
    sufficiency_random_sets: int = 3,
    caches: list | None = None,
    baseline_units: list | None = None,
    progress=None,
    progress_every: int = 1,
) -> dict[str, Any]:
    if not held_pairs:
        return {"n_held_out_items": 0}
    held_items = [batch for _, batch in held_pairs]
    baseline = list(baseline_units) if baseline_units else list(units)
    if caches is None:
        caches = warm_item_patch_caches(
            model,
            held_items,
            baseline,
            ledger,
            neuron_group_size=0,
            progress=progress,
            progress_every=progress_every,
        )
    cache_by_id = {id(batch): cache for (_, batch), cache in zip(held_pairs, caches)}
    own_items: list[TokenBatch] = []
    other_step_items: list[TokenBatch] = []
    for example, batch in held_pairs:
        bucket = _example_bucket(example, batch, tokenizer=tokenizer, max_length=max_length)
        if not bucket.startswith("step:"):
            continue
        prim = bucket.split(":", 1)[-1]
        if dominant_step_label and prim == dominant_step_label:
            own_items.append(batch)
        else:
            other_step_items.append(batch)
    target_items = own_items or held_items
    off_items = other_step_items or held_items
    all_step_items = own_items + other_step_items

    def _caches_for(items: list[TokenBatch]) -> list:
        return [cache_by_id[id(b)] for b in items]

    target_circuit = _mean_ablation_drop_cached(
        model,
        target_items,
        _caches_for(target_items),
        units,
        cluster_names,
        ledger,
        progress=progress,
        stage="label_free_necessity",
        progress_every=progress_every,
    )
    target_random = _mean_ablation_drop_cached(
        model,
        target_items,
        _caches_for(target_items),
        units,
        random_names,
        ledger,
        progress=progress,
        stage="label_free_necessity",
        progress_every=progress_every,
    )
    off_circuit = _mean_ablation_drop_cached(
        model,
        off_items,
        _caches_for(off_items),
        units,
        cluster_names,
        ledger,
        progress=progress,
        stage="label_free_necessity",
        progress_every=progress_every,
    )
    off_random = _mean_ablation_drop_cached(
        model,
        off_items,
        _caches_for(off_items),
        units,
        random_names,
        ledger,
        progress=progress,
        stage="label_free_necessity",
        progress_every=progress_every,
    )
    necessity = {
        "target_circuit": bootstrap_ci(target_circuit, seed=seed),
        "target_random": bootstrap_ci(target_random, seed=seed + 1),
        "off_target_circuit": bootstrap_ci(off_circuit, seed=seed + 2),
        "off_target_random": bootstrap_ci(off_random, seed=seed + 3),
        "necessity_gap": bootstrap_ci(
            [c - r for c, r in zip(target_circuit, target_random, strict=False)],
            seed=seed + 4,
        ),
        "specificity_gap": bootstrap_ci(
            [c - o for c, o in zip(target_circuit, off_circuit, strict=False)],
            seed=seed + 5,
        ),
    }
    necessity["necessity_beats_random"] = float(necessity["target_circuit"]["mean"]) > float(
        necessity["target_random"]["hi"]
    )
    sufficiency = structure_sufficiency(
        model,
        target_items,
        units,
        cluster_names,
        ledger,
        neuron_group_size=0,
        baseline_units=baseline,
        min_gap=float(sufficiency_min_gap),
        n_random_sets=int(sufficiency_random_sets),
        seed=seed + 6,
        caches=_caches_for(target_items),
        progress=progress,
        progress_every=progress_every,
    )
    sufficiency["n_target_items"] = len(target_items)
    sufficiency_all_steps = structure_sufficiency(
        model,
        all_step_items,
        units,
        cluster_names,
        ledger,
        neuron_group_size=0,
        baseline_units=baseline,
        min_gap=float(sufficiency_min_gap),
        n_random_sets=int(sufficiency_random_sets),
        seed=seed + 16,
        caches=_caches_for(all_step_items),
        progress=progress,
        progress_every=progress_every,
    )
    sufficiency_all_steps["n_all_step_items"] = len(all_step_items)
    specificity: dict[str, Any] = {}
    if own_items and other_step_items:
        own_drops = _mean_ablation_drop_cached(
            model,
            own_items,
            _caches_for(own_items),
            units,
            cluster_names,
            ledger,
            progress=progress,
            stage="label_free_specificity",
            progress_every=progress_every,
        )
        other_drops = _mean_ablation_drop_cached(
            model,
            other_step_items,
            _caches_for(other_step_items),
            units,
            cluster_names,
            ledger,
            progress=progress,
            stage="label_free_specificity",
            progress_every=progress_every,
        )
        specificity = {
            "own_step_ablation": bootstrap_ci(own_drops, seed=seed + 7),
            "other_step_ablation": bootstrap_ci(other_drops, seed=seed + 8),
            "own_vs_other_gap": bootstrap_ci(
                [o - t for o, t in zip(own_drops, other_drops, strict=False)],
                seed=seed + 9,
            ),
        }
    return {
        "n_held_out_items": len(held_items),
        "n_own_step_items": len(own_items),
        "n_other_step_items": len(other_step_items),
        "dominant_step_label": dominant_step_label,
        "necessity": necessity,
        "sufficiency": sufficiency,
        "sufficiency_all_steps": sufficiency_all_steps,
        "n_all_step_items": len(all_step_items),
        "specificity": specificity,
    }


def discover_and_cluster(
    model: nn.Module,
    batches: dict[str, list[TokenBatch]],
    examples: dict[str, list[SkillExample]],
    batch_examples: dict[str, list[SkillExample]],
    ledger: PassLedger,
    cfg: dict,
) -> dict[str, Any]:
    started = time.perf_counter()
    discover_cfg = dict(cfg)
    discover_cfg.setdefault("structure_modes", ["components", "mask", "subspace"])
    discover_cfg.setdefault("unit_kinds", ["head", "mlp"])
    train_batches: dict[str, list[TokenBatch]] = {}
    train_pools = {"discovery", "train", "stage_b_train"}
    for skill, rows in batches.items():
        mapped: list[TokenBatch] = []
        for row in rows:
            if str(row.split) in train_pools:
                from dataclasses import replace

                mapped.append(replace(row, split="train"))
        if mapped:
            train_batches[skill] = mapped
    discover_cfg["reasoning_skills"] = list(train_batches.keys())
    if cfg.get("progress") is not None:
        discover_cfg["progress"] = cfg["progress"]
    if int(cfg.get("max_train_items") or 0) > 0:
        discover_cfg["max_train_items"] = int(cfg["max_train_items"])
    if int(cfg.get("progress_every") or 0) > 0:
        discover_cfg["progress_every"] = int(cfg["progress_every"])
    report = discover_circuit(model, train_batches, ledger, discover_cfg)
    discovery_seconds = time.perf_counter() - started
    units = default_units(model, discover_cfg)
    progress_fn = cfg.get("progress")
    kinds = set(str(x) for x in (discover_cfg.get("unit_kinds") or ("head", "mlp")))
    units = [u for u in units if u.kind in kinds]
    sample = int(discover_cfg.get("unit_sample") or 0)
    if sample > 0 and sample < len(units):
        rng = random.Random(int(discover_cfg.get("seed") or 0) + 99)
        units = rng.sample(units, sample)
    baseline_units = baseline_units_for_model(model, list(kinds))
    from dataclasses import replace

    train_items = [row for rows in train_batches.values() for row in rows]
    train_pairs = [
        (ex, replace(batch, split="train"))
        for ex, batch in align_example_batch_pairs(examples, batches)
        if str(batch.split) in train_pools
    ]
    component_rows = list(report.get("components") or [])
    top_n = int(cfg.get("profile_top_units") or 40)
    ranked = sorted(component_rows, key=lambda r: abs(float(r.get("patch_effect") or 0.0)), reverse=True)[:top_n]
    max_length = int(cfg.get("max_length") or 128)
    tokenizer = cfg.get("_tokenizer")
    progress_every = max(1, int(cfg.get("progress_every") or 1))
    profiling_started = time.perf_counter()
    effects_by_unit: dict[str, list[dict[str, Any]]] = {}
    profile_caches = None
    if train_pairs and tokenizer is not None:
        batch_list = [batch for _, batch in train_pairs]
        profile_caches = warm_item_patch_caches(
            model,
            batch_list,
            units,
            ledger,
            neuron_group_size=0,
            progress=progress_fn,
            progress_every=progress_every,
        )
    for unit_idx, r in enumerate(ranked):
        if tokenizer is None:
            continue
        if progress_fn is not None:
            progress_fn("label_free_profile", unit=unit_idx + 1, n_units=len(ranked))
        name = str(r["name"])
        effects_by_unit[name] = unit_ablation_effects(
            model,
            name,
            units,
            train_pairs,
            ledger,
            tokenizer=tokenizer,
            max_length=max_length,
            caches=profile_caches,
        )
    profiles = build_profiles(effects_by_unit)
    profiling_seconds = time.perf_counter() - profiling_started

    clustering_started = time.perf_counter()
    seed = int(cfg.get("seed") or 0)
    n_init = max(1, int(cfg.get("cluster_n_init") or 8))
    k_range = cfg.get("k_range", [3, 12])
    k_selection = select_k(
        profiles,
        k_range=k_range,
        seed=seed,
        n_init=n_init,
        progress=progress_fn,
    )
    if int(k_selection.get("chosen_k") or 0) > 0:
        k = int(k_selection["chosen_k"])
    else:
        k = max(1, min(int(cfg.get("n_clusters") or 5), max(1, len(profiles))))
        k_selection["chosen_k"] = int(k)
        k_selection["method"] = "fallback_n_clusters"
    stability_seeds = tuple(cfg.get("cluster_stability_seeds") or (seed, seed + 17))
    cluster_quality = stability_report(
        profiles,
        k=k,
        seeds=(int(stability_seeds[0]), int(stability_seeds[1])),
        cluster_fn=lambda prof, k, seed: cluster_units(prof, k=k, seed=seed, n_init=n_init),
    )
    resample = resample_stability(
        effects_by_unit,
        k=k,
        seed=seed,
        n_resamples=int(cfg.get("stability_resamples") or 5),
        n_init=n_init,
        progress=progress_fn,
        progress_every=progress_every,
    )
    cluster_quality["k_selection"] = k_selection
    cluster_quality["chosen_k"] = int(k)
    cluster_quality["n_units"] = len(profiles)
    cluster_quality["n_baseline_units"] = len(baseline_units)
    cluster_quality["n_items"] = max((len(v) for v in effects_by_unit.values()), default=0)
    cluster_quality["resample_stability"] = resample
    clusters_raw = cluster_units(profiles, k=k, seed=seed, n_init=n_init)
    cluster_quality["cluster_sizes"] = [len(members) for members in clusters_raw]
    clustering_seconds = time.perf_counter() - clustering_started

    proof_started = time.perf_counter()
    budget = int(cfg.get("circuit_size") or 8)
    held_pairs = [
        (ex, batch)
        for ex, batch in align_example_batch_pairs(examples, batches)
        if str(batch.split) == "held_out_eval"
    ]
    held_items = [batch for _, batch in held_pairs]
    held_caches = (
        warm_item_patch_caches(
            model,
            held_items,
            baseline_units,
            ledger,
            neuron_group_size=0,
            progress=progress_fn,
            progress_every=progress_every,
        )
        if held_items
        else None
    )
    discovery_structure = (report.get("structure") or {}) if isinstance(report, dict) else {}
    cluster_reports: list[dict] = []
    for idx, members in enumerate(clusters_raw):
        chosen = members[:budget]
        if not chosen:
            continue
        if progress_fn is not None:
            progress_fn("label_free_cluster", cluster=idx + 1, n_clusters=len(clusters_raw), size=len(chosen))
        rng = random.Random(seed + idx + 50)
        pool = [str(r["name"]) for r in component_rows if str(r["name"]) not in set(chosen)]
        rng.shuffle(pool)
        random_names = pool[: len(chosen)] or chosen
        structure = CircuitStructure("component_set", components=chosen)
        layers = []
        for name in chosen:
            if str(name).startswith("L"):
                layers.append(int(str(name)[1:].split(".")[0]))
        overlap = label_overlap_scores(chosen, profiles)
        dominant = max(overlap, key=lambda pid: overlap[pid]) if overlap else None
        if dominant is not None and float(overlap[dominant]) <= 0.0:
            dominant = None
        validation = validate_structure(
            model,
            train_items,
            units,
            structure,
            ledger,
            component_rows=component_rows,
            neuron_group_size=int(cfg.get("neuron_group_size") or 0),
            seed=seed + idx,
            progress=progress_fn,
            progress_every=progress_every,
        )
        held_proof = (
            cluster_held_out_proof(
                model,
                held_pairs,
                units,
                chosen,
                random_names,
                ledger,
                tokenizer=tokenizer,
                max_length=max_length,
                dominant_step_label=dominant,
                seed=seed + idx * 10,
                sufficiency_min_gap=float(cfg.get("sufficiency_min_gap", 0.5)),
                sufficiency_random_sets=int(cfg.get("sufficiency_random_sets") or 3),
                caches=held_caches,
                baseline_units=baseline_units,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if held_pairs and tokenizer is not None
            else {"n_held_out_items": 0}
        )
        held_summary = (
            confirm_cluster_vs_random(
                model,
                held_items,
                units,
                chosen,
                random_names,
                ledger,
                caches=held_caches,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if held_items
            else {}
        )
        cluster_reports.append(
            {
                "cluster_id": idx,
                "units": chosen,
                "size": len(chosen),
                "layer_span": [min(layers), max(layers)] if layers else None,
                "label_overlap": overlap,
                "post_hoc_dominant_label": dominant,
                "validation": validation,
                "held_out_proof": held_proof,
                "held_out_vs_random": held_summary,
                "profile_keys": sorted({k for n in chosen for k in profiles.get(n, {})}),
            }
        )
    cluster_proof_seconds = time.perf_counter() - proof_started
    stage_seconds = {
        "discovery": round(discovery_seconds, 3),
        "profiling": round(profiling_seconds, 3),
        "clustering": round(clustering_seconds, 3),
        "cluster_proof": round(cluster_proof_seconds, 3),
        "total": round(time.perf_counter() - started, 3),
    }
    return {
        "discovery": report,
        "structure_summary": _structure_summary(discovery_structure),
        "unit_profiles": profiles,
        "cluster_quality": cluster_quality,
        "k_selection": k_selection,
        "stability": resample,
        "clusters": cluster_reports,
        "stage_seconds": stage_seconds,
        "n_train_batches": len(train_items),
        "n_held_out_batches": len(held_items),
        "held_out_eval_items": len(held_items),
    }


def _structure_summary(structure: dict) -> dict:
    kind = structure.get("kind")
    if kind == "component_set":
        comps = structure.get("components") or []
        layers = []
        for name in comps:
            if str(name).startswith("L"):
                layers.append(int(str(name)[1:].split(".")[0]))
        return {
            "kind": kind,
            "size": len(comps),
            "layer_span": [min(layers), max(layers)] if layers else None,
            "components": comps[:20],
        }
    if kind == "neuron_mask":
        mask = structure.get("mask") or {}
        return {"kind": kind, "size": len(mask)}
    if kind == "low_rank_subspace":
        sub = structure.get("subspace") or {}
        layers = sub.get("layers") or []
        return {
            "kind": kind,
            "rank": sub.get("rank"),
            "n_layers": len(layers),
            "layer_span": [min(layers), max(layers)] if layers else None,
        }
    return {"kind": kind}
