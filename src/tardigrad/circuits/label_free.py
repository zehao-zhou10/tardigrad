"""Label-free structure discovery, clustering, and held-out confirmation."""

from __future__ import annotations

import math
import random
import time
from typing import Any

from torch import nn

from tardigrad.circuits.discovery import discover_circuit, validate_structure, _units_by_name
from tardigrad.circuits.fine_units import (
    attribution_screen,
    correlation_report,
    direction_bases_summary,
    fine_set_ablation_drops,
    fine_structure_sufficiency,
    fine_unit_ablation_effect_cached,
    fine_unit_means,
    fine_units_for_granularity,
    fit_direction_bases,
    matched_fine_random_sets,
    save_direction_bases,
    warm_fine_patch_caches,
)
from tardigrad.circuits.label_free_resume import (
    build_profile_checkpoint,
    checkpoint_effects,
    consensus_filter,
    load_profile_checkpoint,
    profile_checkpoint_path,
    profile_signature,
    save_profile_checkpoint,
)
from tardigrad.circuits.label_free_metrics import (
    adjusted_rand_index,
    assignments_from_clusters,
    cluster_best_match_jaccard,
    cluster_pair_jaccard,
    l2_norm,
    l2_normalize,
    mean_silhouette,
    normalize_profiles,
    stability_report,
    vector_distance,
)
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patch_cache import warm_item_patch_caches, unit_mean_ablation_cached
from tardigrad.circuits.patching import (
    _matched_random_unit_sets,
    baseline_units_for_model,
    default_units,
    structure_sufficiency,
)
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.circuits.units import parse_unit_name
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


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    quantile = min(1.0, max(0.0, float(quantile)))
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def unit_magnitude(profile: dict[str, float]) -> dict[str, float]:
    """Raw (un-normalized) magnitude of a unit's ablation profile."""
    values = [float(value) for value in profile.values()]
    return {
        "l2_norm": float(l2_norm(values)) if values else 0.0,
        "mean_abs_effect": float(sum(abs(value) for value in values) / len(values)) if values else 0.0,
    }


def unit_label_metrics(profile: dict[str, float]) -> dict[str, Any]:
    """On-label vs off-label damage stats from the step buckets of a profile."""
    damage: dict[str, float] = {primitive: 0.0 for primitive in PRIMITIVE_IDS}
    total = 0.0
    for key, value in profile.items():
        if not str(key).startswith("step:"):
            continue
        primitive = str(key).split(":", 1)[-1]
        if primitive not in damage:
            continue
        mass = abs(float(value))
        damage[primitive] += mass
        total += mass
    if total <= 1e-12:
        return {
            "dominant_label": None,
            "max_label_share": 0.0,
            "label_entropy": 0.0,
            "broadness": 0.0,
            "label_damage": damage,
        }
    dominant = max(damage, key=lambda primitive: (damage[primitive], primitive))
    max_label_share = damage[dominant] / total
    entropy = -sum(
        (mass / total) * math.log(mass / total) for mass in damage.values() if mass > 0.0
    )
    max_entropy = math.log(len(PRIMITIVE_IDS)) if len(PRIMITIVE_IDS) > 1 else 1.0
    label_entropy = entropy / max_entropy if max_entropy > 1e-12 else 0.0
    off_label = [mass for primitive, mass in damage.items() if primitive != dominant]
    mean_off = sum(off_label) / len(off_label) if off_label else 0.0
    broadness = mean_off / damage[dominant] if damage[dominant] > 1e-12 else 0.0
    return {
        "dominant_label": dominant,
        "max_label_share": float(max_label_share),
        "label_entropy": float(min(1.0, max(0.0, label_entropy))),
        "broadness": float(broadness),
        "label_damage": damage,
    }


def flag_generic_units(
    profiles: dict[str, dict[str, float]],
    *,
    entropy_threshold: float = 0.95,
    magnitude_quantile: float = 0.90,
    broadness_threshold: float = 0.6,
    broadness_magnitude_quantile: float = 0.75,
) -> dict[str, Any]:
    """Flag generic infrastructure units (broad damage at large magnitude)."""
    entries: list[dict[str, Any]] = []
    magnitudes: list[float] = []
    for name in sorted(profiles):
        profile = profiles[name]
        magnitude = unit_magnitude(profile)
        metrics = unit_label_metrics(profile)
        unit = parse_unit_name(name)
        entries.append(
            {
                "name": name,
                "kind": unit.kind if unit is not None else None,
                "l2_norm": float(magnitude["l2_norm"]),
                "mean_abs_effect": float(magnitude["mean_abs_effect"]),
                "dominant_label": metrics["dominant_label"],
                "max_label_share": float(metrics["max_label_share"]),
                "label_entropy": float(metrics["label_entropy"]),
                "broadness": float(metrics["broadness"]),
                "label_damage": {key: float(value) for key, value in metrics["label_damage"].items()},
            }
        )
        magnitudes.append(float(magnitude["l2_norm"]))
    entropy_cut = _percentile(magnitudes, magnitude_quantile)
    broadness_cut = _percentile(magnitudes, broadness_magnitude_quantile)
    generic: list[dict[str, Any]] = []
    for entry in entries:
        reasons: list[str] = []
        if entry["label_entropy"] >= float(entropy_threshold) and entry["l2_norm"] >= entropy_cut:
            reasons.append("entropy")
        if entry["broadness"] >= float(broadness_threshold) and entry["l2_norm"] >= broadness_cut:
            reasons.append("broadness")
        entry["generic"] = bool(reasons)
        entry["generic_reasons"] = reasons
        if reasons:
            generic.append(entry)
    return {
        "units": entries,
        "generic": generic,
        "names": [str(entry["name"]) for entry in generic],
        "thresholds": {
            "entropy_threshold": float(entropy_threshold),
            "magnitude_quantile": float(magnitude_quantile),
            "broadness_threshold": float(broadness_threshold),
            "broadness_magnitude_quantile": float(broadness_magnitude_quantile),
        },
        "magnitude_percentiles": {
            "entropy_quantile": float(entropy_cut),
            "broadness_quantile": float(broadness_cut),
        },
    }


def _layer_span(names: list[str]) -> list[int] | None:
    layers: list[int] = []
    for name in names:
        unit = parse_unit_name(str(name))
        if unit is not None:
            layers.append(int(unit.layer))
            continue
        text = str(name)
        if text.startswith("L"):
            try:
                layers.append(int(text[1:].split(".")[0]))
            except (ValueError, IndexError):
                continue
    return [min(layers), max(layers)] if layers else None


def _kind_mix(names: list[str]) -> dict[str, int]:
    mix: dict[str, int] = {}
    for name in names:
        unit = parse_unit_name(str(name))
        kind = unit.kind if unit is not None else "unknown"
        mix[kind] = mix.get(kind, 0) + 1
    return mix


def select_central_units(
    profiles: dict[str, dict[str, float]],
    members: list[str],
    limit: int,
    *,
    normalization: str = "l2",
    distance: str = "cosine",
) -> list[str]:
    """Return the ``limit`` cluster members closest to the cluster centroid."""
    limit = max(1, int(limit))
    present = [member for member in members if member in profiles]
    if not present:
        return []
    normalized = normalize_profiles({member: profiles[member] for member in present}, mode=normalization)
    keys = sorted({key for member in present for key in normalized[member]})
    if not keys:
        return sorted(present)[:limit]
    vectors = {member: _profile_vector(normalized[member], keys) for member in present}
    centroid = [sum(vectors[member][i] for member in present) / len(present) for i in range(len(keys))]
    if distance == "cosine":
        centroid = l2_normalize(centroid)
    ranked = sorted(
        present,
        key=lambda member: (vector_distance(vectors[member], centroid, distance=distance), member),
    )
    return ranked[:limit]


def proof_unit_selection(
    profiles: dict[str, dict[str, float]],
    members: list[str],
    max_units: int,
    *,
    normalization: str = "l2",
    distance: str = "cosine",
) -> dict[str, Any]:
    """Prove the whole cluster when small, else its most central units."""
    max_units = max(1, int(max_units))
    proved = select_central_units(
        profiles,
        members,
        max_units,
        normalization=normalization,
        distance=distance,
    )
    return {
        "proved_units": proved,
        "full_size": len(members),
        "proved_size": len(proved),
        "truncated": bool(len(proved) < len(members)),
    }


def _sq_distance(a: list[float], b: list[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    norm_a = l2_norm(a)
    norm_b = l2_norm(b)
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b)) / (norm_a * norm_b)


def _point_distance(a: list[float], b: list[float], *, distance: str) -> float:
    if distance == "cosine":
        return float(1.0 - _cosine_similarity(a, b))
    return _sq_distance(a, b)


def kmeans_plus_plus_init(
    vectors: list[list[float]],
    k: int,
    seed: int,
    *,
    distance: str = "euclidean",
) -> list[list[float]]:
    """Seed-dependent k-means++ initialisation (no dependency beyond stdlib)."""
    distance = str(distance or "euclidean")
    if distance not in ("euclidean", "cosine"):
        raise ValueError(f"unknown cluster distance: {distance!r}")
    rng = random.Random(int(seed))
    n = len(vectors)
    if n == 0 or int(k) <= 0:
        return []
    first = rng.randrange(n)
    centroids = [l2_normalize(vectors[first]) if distance == "cosine" else list(vectors[first])]
    distances = [_point_distance(vec, centroids[0], distance=distance) for vec in vectors]
    for _ in range(1, min(int(k), n)):
        total = sum(distances)
        if total <= 1e-12:
            index = rng.randrange(n)
        else:
            target = rng.random() * total
            accumulated = 0.0
            index = n - 1
            for i, dist in enumerate(distances):
                accumulated += dist
                if accumulated >= target:
                    index = i
                    break
        centroids.append(l2_normalize(vectors[index]) if distance == "cosine" else list(vectors[index]))
        distances = [
            min(dist, _point_distance(vec, centroids[-1], distance=distance))
            for dist, vec in zip(distances, vectors)
        ]
    while len(centroids) < int(k):
        index = rng.randrange(n)
        centroids.append(l2_normalize(vectors[index]) if distance == "cosine" else list(vectors[index]))
    return centroids


def _assign_vectors(
    vectors: list[list[float]],
    centroids: list[list[float]],
    *,
    distance: str = "euclidean",
) -> tuple[list[int], float]:
    assignment: list[int] = []
    inertia = 0.0
    for vec in vectors:
        best = 0
        best_distance = _point_distance(vec, centroids[0], distance=distance)
        for cid in range(1, len(centroids)):
            dist = _point_distance(vec, centroids[cid], distance=distance)
            if dist < best_distance:
                best = cid
                best_distance = dist
        assignment.append(best)
        inertia += best_distance
    return assignment, float(inertia)


def _update_centroids(
    vectors: list[list[float]],
    assignment: list[int],
    centroids: list[list[float]],
    k: int,
    rng: random.Random,
    *,
    distance: str = "euclidean",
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
                key=lambda i: _point_distance(vectors[i], centroids[assignment[i]], distance=distance),
            )
            updated.append(
                l2_normalize(vectors[farthest]) if distance == "cosine" else list(vectors[farthest])
            )
            continue
        centroid = [value / counts[cid] for value in sums[cid]]
        updated.append(l2_normalize(centroid) if distance == "cosine" else centroid)
    return updated


def _kmeans_once(
    vectors: list[list[float]],
    k: int,
    init_seed: int,
    *,
    distance: str = "euclidean",
    max_iter: int = 50,
) -> tuple[list[int], float, list[list[float]]]:
    centroids = kmeans_plus_plus_init(vectors, k, init_seed, distance=distance)
    rng = random.Random(int(init_seed))
    assignment: list[int] = []
    inertia = 0.0
    previous: list[int] | None = None
    for _ in range(max(1, int(max_iter))):
        assignment, inertia = _assign_vectors(vectors, centroids, distance=distance)
        if previous is not None and assignment == previous:
            break
        previous = assignment
        centroids = _update_centroids(vectors, assignment, centroids, k, rng, distance=distance)
    return assignment, float(inertia), centroids


def kmeans_vectors(
    vectors: list[list[float]],
    k: int,
    *,
    seed: int = 0,
    n_init: int = 8,
    max_iter: int = 50,
    distance: str = "euclidean",
) -> dict[str, Any]:
    """Seeded k-means++ with ``n_init`` restarts, keeping the lowest inertia.

    With ``distance="cosine"`` this is spherical k-means: vectors and centroids
    are L2-normalised, assignment uses cosine distance and inertia is the summed
    cosine distance.
    """
    distance = str(distance or "euclidean")
    if distance not in ("euclidean", "cosine"):
        raise ValueError(f"unknown cluster distance: {distance!r}")
    n = len(vectors)
    if n == 0:
        return {"assignment": [], "inertia": 0.0, "inertias": [], "n_init": 0, "k": 0}
    if distance == "cosine":
        vectors = [l2_normalize(vec) for vec in vectors]
    k_eff = max(1, min(int(k), n))
    restarts = max(1, int(n_init))
    best_assignment: list[int] = [min(i, k_eff - 1) for i in range(n)]
    best_inertia = float("inf")
    inertias: list[float] = []
    for run in range(restarts):
        init_seed = int(seed) * 100_003 + run * 7_919
        assignment, inertia, _centroids = _kmeans_once(
            vectors,
            k_eff,
            init_seed,
            distance=distance,
            max_iter=max_iter,
        )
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
        "distance": distance,
    }


def cluster_units(
    profiles: dict[str, dict[str, float]],
    *,
    k: int,
    seed: int,
    n_init: int = 8,
    normalization: str = "l2",
    distance: str = "cosine",
) -> list[list[str]]:
    """Seeded k-means++ clustering of shape-normalized unit ablation profiles.

    Output order is canonical (largest cluster first, then by first member) so
    downstream per-cluster reports are stable across runs with the same seed.
    """
    k = int(k)
    if not profiles or k <= 0:
        return []
    normalized = normalize_profiles(profiles, mode=normalization)
    keys = sorted({key for prof in normalized.values() for key in prof})
    names = list(profiles.keys())
    if len(names) <= k:
        return [[name] for name in names]
    vectors = [_profile_vector(normalized[name], keys) for name in names]
    fit = kmeans_vectors(vectors, k, seed=seed, n_init=n_init, distance=distance)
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
    normalization: str = "l2",
    distance: str = "cosine",
    progress=None,
) -> dict[str, Any]:
    """Pick k by mean silhouette over ``k_range`` (None falls back to n_clusters)."""
    n_units = len(profiles)
    out: dict[str, Any] = {
        "method": "silhouette_profile_ablation",
        "n_units": int(n_units),
        "profile_normalization": normalization,
        "cluster_distance": distance,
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
    requested_low = int(k_range[0])
    requested_high = int(k_range[1])
    low = max(2, requested_low)
    high = min(requested_high, n_units - 1)
    out["requested_k_range"] = [requested_low, requested_high]
    out["k_range"] = [low, requested_high]
    out["effective_k_range"] = [low, high] if high >= low else [low, low]
    out["upper_capped_by_units"] = bool(high < requested_high)
    if high < low:
        # Only shrink below the requested lower bound when the unit count cannot
        # support it: k-means needs at most n_units - 1 non-trivial clusters.
        chosen = max(1, min(n_units, max(2, low)))
        out["chosen_k"] = int(chosen)
        out["fallback"] = True
        out["capped_below_lower_bound"] = True
        out["cap_reason"] = (
            "too_few_units" if (n_units - 1) < low else "invalid_k_range"
        )
        out["table"] = [{"k": int(chosen), "silhouette": 0.0, "fallback": True}]
        out["silhouette_by_k"] = {str(int(chosen)): 0.0}
        return out
    out["capped_below_lower_bound"] = False
    out["cap_reason"] = None
    best: dict[str, Any] | None = None
    scored_profiles = normalize_profiles(profiles, mode=normalization)
    for k in range(low, high + 1):
        clusters = cluster_units(
            profiles,
            k=k,
            seed=seed + 7 * k,
            n_init=n_init,
            normalization=normalization,
            distance=distance,
        )
        assignments = assignments_from_clusters(clusters)
        silhouette = float(mean_silhouette(scored_profiles, assignments, distance=distance))
        entry = {
            "k": int(k),
            "silhouette": silhouette,
            "n_clusters_nonempty": len(clusters),
            "cluster_sizes": [len(members) for members in clusters],
            "layer_spans": [_layer_span(members) for members in clusters],
            "kind_mixes": [_kind_mix(members) for members in clusters],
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
    out["silhouette_curve"] = [
        {"k": int(entry["k"]), "silhouette": float(entry["silhouette"])}
        for entry in out["table"]
    ]
    return out


def resample_stability(
    effects_by_unit: dict[str, list[dict[str, Any]]],
    *,
    k: int,
    seed: int,
    n_resamples: int = 5,
    n_init: int = 8,
    normalization: str = "l2",
    distance: str = "cosine",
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
    reference_clusters = cluster_units(
        reference_profiles,
        k=k,
        seed=seed,
        n_init=n_init,
        normalization=normalization,
        distance=distance,
    )
    reference = assignments_from_clusters(reference_clusters)
    resamples = max(3, int(n_resamples))
    rng = random.Random(int(seed) + 5_000)
    runs: list[dict[str, Any]] = []
    per_cluster: dict[int, list[float]] = {idx: [] for idx in range(len(reference_clusters))}
    heartbeat = max(1, int(progress_every))
    for index in range(resamples):
        sampled = [rng.randrange(n_items) for _ in range(n_items)]
        resampled_profiles = build_profiles(effects_by_unit, item_indices=sampled)
        clusters = cluster_units(
            resampled_profiles,
            k=k,
            seed=seed + 101 * (index + 1),
            n_init=n_init,
            normalization=normalization,
            distance=distance,
        )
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
        "profile_normalization": normalization,
        "cluster_distance": distance,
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
    sufficiency_min_items: int = 15,
    sufficiency_random_sets: int = 3,
    caches: list | None = None,
    baseline_units: list | None = None,
    exclude_units: list[str] | None = None,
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
        exclude_units=exclude_units,
        min_gap=float(sufficiency_min_gap),
        min_items=int(sufficiency_min_items),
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
        exclude_units=exclude_units,
        min_gap=float(sufficiency_min_gap),
        min_items=int(sufficiency_min_items),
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


def discover_fine_and_cluster(
    model: nn.Module,
    batches: dict[str, list[TokenBatch]],
    examples: dict[str, list[SkillExample]],
    ledger: PassLedger,
    cfg: dict,
    granularity: str,
) -> dict[str, Any]:
    """Label-free discovery/clustering over fine units (neurons/directions)."""
    started = time.perf_counter()
    discover_cfg = dict(cfg)
    discover_cfg.setdefault("structure_modes", ["components", "mask", "subspace"])
    discover_cfg.setdefault("unit_kinds", ["head", "mlp"])
    train_pools = {"discovery", "train", "stage_b_train"}
    train_batches: dict[str, list[TokenBatch]] = {}
    from dataclasses import replace

    for skill, rows in batches.items():
        mapped = [replace(row, split="train") for row in rows if str(row.split) in train_pools]
        if mapped:
            train_batches[skill] = mapped
    discover_cfg["reasoning_skills"] = list(train_batches.keys())
    progress_fn = cfg.get("progress")
    progress_every = max(1, int(cfg.get("progress_every") or 1))
    if progress_fn is not None:
        discover_cfg["progress"] = progress_fn
        discover_cfg["progress_every"] = progress_every
    structure_modes = list(discover_cfg.get("structure_modes") or [])
    skip_component_discovery = bool(cfg.get("skip_component_discovery")) or not structure_modes
    if skip_component_discovery:
        report = {
            "structure": {
                "kind": "skipped",
                "reason": "component_discovery_disabled",
                "structure_modes": structure_modes,
            },
            "components": [],
            "skipped": True,
        }
        discovery_seconds = time.perf_counter() - started
        if progress_fn is not None:
            progress_fn("label_free_component_discovery_skipped", reason="structure_modes_empty")
    else:
        report = discover_circuit(model, train_batches, ledger, discover_cfg)
        discovery_seconds = time.perf_counter() - started
    kinds = set(str(x) for x in (discover_cfg.get("unit_kinds") or ("head", "mlp")))
    baseline_units = baseline_units_for_model(model, list(kinds))
    train_items = [row for rows in train_batches.values() for row in rows]
    train_pairs = [
        (ex, replace(batch, split="train"))
        for ex, batch in align_example_batch_pairs(examples, batches)
        if str(batch.split) in train_pools
    ]
    train_batches_only = [batch for _, batch in train_pairs]
    max_length = int(cfg.get("max_length") or 128)
    tokenizer = cfg.get("_tokenizer")
    seed = int(cfg.get("seed") or 0)
    n_init = max(1, int(cfg.get("cluster_n_init") or 8))
    normalization = str(cfg.get("profile_normalization") or "l2")
    cluster_distance = str(cfg.get("cluster_distance") or "cosine")
    proof_limit = int(cfg.get("cluster_proof_max_units") or 64)
    min_items = int(cfg.get("sufficiency_min_items") or 15)
    min_gap = float(cfg.get("sufficiency_min_gap", 0.2))
    direction_rank = max(1, min(32, int(cfg.get("direction_rank") or 16)))
    fine_unit_kinds = tuple(cfg.get("fine_unit_kinds") or ())
    if not fine_unit_kinds:
        fine_unit_kinds = (
            ("mlp_neuron", "head_direction", "mlp_direction")
            if granularity == "mixed"
            else ("mlp_neuron",)
            if granularity == "neuron"
            else ("head_direction", "mlp_direction")
        )

    directions_started = time.perf_counter()
    direction_kinds = [kind for kind in fine_unit_kinds if kind.endswith("_direction")]
    bases = (
        fit_direction_bases(
            model,
            train_batches_only,
            kinds=direction_kinds,
            direction_rank=direction_rank,
            progress=progress_fn,
            progress_every=progress_every,
        )
        if direction_kinds and train_batches_only
        else {}
    )
    direction_seconds = time.perf_counter() - directions_started
    out_dir = cfg.get("_out_dir")
    if out_dir and bases:
        from pathlib import Path

        save_direction_bases(bases, Path(str(out_dir)) / "direction_bases.pt")

    fine_pool = fine_units_for_granularity(
        model,
        granularity,
        fine_unit_kinds=fine_unit_kinds,
        direction_rank=direction_rank,
    )
    means = fine_unit_means(
        model,
        train_batches_only,
        fine_pool,
        bases,
        progress=progress_fn,
        progress_every=progress_every,
    )
    buckets = [
        _example_bucket(ex, batch, tokenizer=tokenizer, max_length=max_length)
        for ex, batch in train_pairs
    ]
    screen_started = time.perf_counter()
    screen = attribution_screen(
        model,
        train_batches_only,
        buckets,
        fine_pool,
        bases,
        means,
        top_units=int(cfg.get("screen_top_units") or 400),
        min_per_kind=int(cfg.get("screen_min_per_kind") or 32),
        profile_target_units=int(cfg.get("profile_target_units") or 0),
        profile_top_fraction=float(cfg.get("profile_top_fraction", 0.5)),
        profile_bottom_seed=int(cfg.get("profile_bottom_seed") or seed),
        progress=progress_fn,
        progress_every=progress_every,
    )
    screening_seconds = time.perf_counter() - screen_started
    pool_by_name = {unit.name: unit for unit in fine_pool}
    candidates = [pool_by_name[name] for name in screen["selected"] if name in pool_by_name]

    profiling_started = time.perf_counter()
    profile_chunk_size = max(0, int(cfg.get("profile_chunk_size") or 0))
    candidate_names = [unit.name for unit in candidates]
    checkpoint_path = (
        profile_checkpoint_path(out_dir) if out_dir and profile_chunk_size > 0 else None
    )
    checkpoint_signature = (
        profile_signature(
            candidate_names,
            n_items=len(train_batches_only),
            max_length=max_length,
            direction_rank=direction_rank,
            seed=seed,
            granularity=granularity,
            extra={
                "profile_target_units": int(cfg.get("profile_target_units") or 0),
                "profile_top_fraction": float(cfg.get("profile_top_fraction", 0.5)),
                "profile_bottom_seed": int(cfg.get("profile_bottom_seed") or seed),
            },
        )
        if checkpoint_path is not None
        else None
    )
    effects_by_unit: dict[str, list[dict[str, Any]]] = {}
    completed_chunks = 0
    if checkpoint_path is not None and bool(cfg.get("resume")):
        loaded_checkpoint = load_profile_checkpoint(checkpoint_path)
        effects_by_unit = checkpoint_effects(
            loaded_checkpoint,
            signature=checkpoint_signature or "",
            candidates=candidate_names,
        )
        completed_chunks = int((loaded_checkpoint or {}).get("completed_chunks") or 0)
        if progress_fn is not None:
            progress_fn(
                "label_free_fine_profile_resume",
                completed_units=len(effects_by_unit),
                n_units=len(candidates),
                completed_chunks=completed_chunks,
            )

    def _write_profile_checkpoint(stage: str) -> None:
        if checkpoint_path is None or checkpoint_signature is None:
            return
        save_profile_checkpoint(
            checkpoint_path,
            build_profile_checkpoint(
                signature=checkpoint_signature,
                candidates=candidate_names,
                effects_by_unit=effects_by_unit,
                chunk_size=profile_chunk_size,
                completed_chunks=completed_chunks,
                stage=stage,
                extra={
                    "out_dir": str(out_dir),
                    "n_items": len(train_batches_only),
                    "profile_target_units": int(cfg.get("profile_target_units") or 0),
                },
            ),
        )

    def _profile_unit(unit, unit_index: int, caches: list) -> None:
        if progress_fn is not None:
            progress_fn(
                "label_free_fine_profile",
                unit=unit_index + 1,
                n_units=len(candidates),
                kind=unit.kind,
                completed_units=len(effects_by_unit),
            )
        mean = means.get(unit.name)
        if mean is None:
            return
        rows: list[dict[str, Any]] = []
        for item_index, (cache, bucket) in enumerate(zip(caches, buckets)):
            drop = fine_unit_ablation_effect_cached(
                model,
                train_batches_only[item_index],
                unit,
                mean,
                bases,
                cache,
                ledger,
            )
            rows.append({"item_index": item_index, "bucket": bucket, "effect": float(drop)})
        effects_by_unit[unit.name] = rows

    if profile_chunk_size > 0 and candidates:
        for start in range(0, len(candidates), profile_chunk_size):
            chunk = candidates[start : start + profile_chunk_size]
            pending = [unit for unit in chunk if unit.name not in effects_by_unit]
            if not pending:
                completed_chunks = max(completed_chunks, start // profile_chunk_size + 1)
                continue
            chunk_caches = warm_fine_patch_caches(
                model,
                train_batches_only,
                pending,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            for offset, unit in enumerate(pending):
                _profile_unit(unit, start + offset, chunk_caches)
            completed_chunks = start // profile_chunk_size + 1
            _write_profile_checkpoint("profiling")
            if progress_fn is not None:
                progress_fn(
                    "label_free_fine_profile_chunk",
                    chunk=completed_chunks,
                    n_chunks=(len(candidates) + profile_chunk_size - 1) // profile_chunk_size,
                    completed_units=len(effects_by_unit),
                    n_units=len(candidates),
                )
    else:
        profile_caches = (
            warm_fine_patch_caches(
                model,
                train_batches_only,
                candidates,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if candidates
            else []
        )
        for unit_index, unit in enumerate(candidates):
            _profile_unit(unit, unit_index, profile_caches)
    if checkpoint_path is not None:
        _write_profile_checkpoint("profiles_complete")
    profiles = build_profiles(effects_by_unit)
    profiling_seconds = time.perf_counter() - profiling_started
    attribution_correlation = correlation_report(screen["profiles"], profiles)

    clustering_started = time.perf_counter()
    unit_magnitudes: dict[str, dict[str, Any]] = {}
    for name, profile in profiles.items():
        unit = parse_unit_name(name)
        unit_magnitudes[name] = {
            "kind": unit.kind if unit is not None else None,
            **unit_magnitude(profile),
        }
    generic_report = flag_generic_units(
        profiles,
        entropy_threshold=float(cfg.get("generic_entropy_threshold", 0.95)),
        magnitude_quantile=float(cfg.get("generic_magnitude_quantile", 0.90)),
        broadness_threshold=float(cfg.get("generic_broadness_threshold", 0.6)),
        broadness_magnitude_quantile=float(cfg.get("generic_broadness_magnitude_quantile", 0.75)),
    )
    generic_names = list(generic_report["names"])
    generic_set = set(generic_names)
    cluster_profiles = {name: profile for name, profile in profiles.items() if name not in generic_set}
    cluster_effects = {name: effects_by_unit[name] for name in cluster_profiles if name in effects_by_unit}
    k_selection = select_k(
        cluster_profiles,
        k_range=cfg.get("k_range", [3, 12]),
        seed=seed,
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
        progress=progress_fn,
    )
    if int(k_selection.get("chosen_k") or 0) > 0:
        k = int(k_selection["chosen_k"])
    else:
        k = max(1, min(int(cfg.get("n_clusters") or 5), max(1, len(cluster_profiles))))
        k_selection["chosen_k"] = int(k)
        k_selection["method"] = "fallback_n_clusters"
    stability_seeds = tuple(cfg.get("cluster_stability_seeds") or (seed, seed + 17))
    cluster_quality = stability_report(
        cluster_profiles,
        k=k,
        seeds=(int(stability_seeds[0]), int(stability_seeds[1])),
        cluster_fn=lambda prof, k, seed: cluster_units(
            prof,
            k=k,
            seed=seed,
            n_init=n_init,
            normalization=normalization,
            distance=cluster_distance,
        ),
        normalization=normalization,
        distance=cluster_distance,
    )
    resample = resample_stability(
        cluster_effects,
        k=k,
        seed=seed,
        n_resamples=int(cfg.get("stability_resamples") or 5),
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
        progress=progress_fn,
        progress_every=progress_every,
    )
    cluster_quality.update(
        {
            "k_selection": k_selection,
            "chosen_k": int(k),
            "profile_normalization": normalization,
            "cluster_distance": cluster_distance,
            "n_profiled_units": len(profiles),
            "n_generic_units": len(generic_names),
            "generic_names": generic_names,
            "n_units": len(cluster_profiles),
            "n_baseline_units": len(baseline_units),
            "n_items": len(train_batches_only),
            "resample_stability": resample,
            "unit_granularity": granularity,
            "n_fine_units": len(fine_pool),
        }
    )
    clusters_raw = cluster_units(
        cluster_profiles,
        k=k,
        seed=seed,
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
    )
    consensus_threshold = float(cfg.get("consensus_min_jaccard") or 0.0)
    consensus = None
    cluster_source_ids = list(range(len(clusters_raw)))
    if consensus_threshold > 0.0 and clusters_raw:
        consensus = consensus_filter(
            clusters_raw,
            resample.get("per_cluster_best_jaccard") if isinstance(resample, dict) else None,
            consensus_threshold,
        )
        clusters_raw = consensus["clusters"]
        cluster_source_ids = list(consensus["keep_indices"])
        cluster_quality["consensus"] = consensus["report"]
        if progress_fn is not None:
            progress_fn(
                "label_free_cluster_consensus",
                threshold=consensus_threshold,
                kept=len(consensus["keep_indices"]),
                dropped=len(consensus["report"]["dropped"]),
                available=consensus["report"]["available"],
            )
    cluster_quality["cluster_sizes"] = [len(members) for members in clusters_raw]
    cluster_quality["cluster_layer_spans"] = [_layer_span(members) for members in clusters_raw]
    cluster_quality["cluster_kind_mixes"] = [_kind_mix(members) for members in clusters_raw]
    clustering_seconds = time.perf_counter() - clustering_started

    partial_writer = cfg.get("_partial_writer")
    generic_summary = {
        "n_profiled_units": len(profiles),
        "n_generic_units": len(generic_names),
        "names": generic_names,
        "thresholds": generic_report["thresholds"],
        "magnitude_percentiles": generic_report["magnitude_percentiles"],
    }
    attribution_summary = {
        **{key: value for key, value in screen.items() if key != "profiles"},
        "correlation": attribution_correlation,
    }
    discovery_structure = (report.get("structure") or {}) if isinstance(report, dict) else {}
    partial_label_map: dict[str, Any] = {}
    partial_clusters: list[dict] = []

    def _emit_partial(stage_name: str, *, cluster_proof_seconds: float = 0.0) -> None:
        if partial_writer is None:
            return
        stage_payload = {
            "discovery": round(discovery_seconds, 3),
            "direction_fit": round(direction_seconds, 3),
            "attribution_screen": round(screening_seconds, 3),
            "profiling": round(profiling_seconds, 3),
            "clustering": round(clustering_seconds, 3),
            "cluster_proof": round(cluster_proof_seconds, 3),
            "partial": round(time.perf_counter() - started, 3),
        }
        try:
            partial_writer(
                {
                    "unit_granularity": granularity,
                    "profile_normalization": normalization,
                    "cluster_distance": cluster_distance,
                    "cluster_quality": cluster_quality,
                    "k_selection": k_selection,
                    "stability": resample,
                    "unit_magnitudes": unit_magnitudes,
                    "generic_units": generic_report["generic"],
                    "generic_summary": generic_summary,
                    "attribution_screen": attribution_summary,
                    "direction_bases": direction_bases_summary(bases),
                    "discovery": report,
                    "structure_summary": _structure_summary(discovery_structure),
                    "discovery_skipped": bool(skip_component_discovery),
                    "label_map": dict(partial_label_map),
                    "clusters": list(partial_clusters),
                    "n_clusters": len(clusters_raw),
                    "stage_seconds": stage_payload,
                },
                stage_name,
            )
        except Exception as exc:  # partial reporting must never kill the probe
            if progress_fn is not None:
                progress_fn(
                    "label_free_partial_write_failed",
                    stage=stage_name,
                    error=f"{type(exc).__name__}: {exc}",
                )

    _emit_partial("profiled_and_clustered")

    proof_started = time.perf_counter()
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
    held_cache_by_id = {
        id(batch): cache for (_, batch), cache in zip(held_pairs, held_caches or [])
    }
    held_bucket_by_id: dict[int, str] = {}
    for example, batch in held_pairs:
        held_bucket_by_id[id(batch)] = _example_bucket(
            example, batch, tokenizer=tokenizer, max_length=max_length
        )
    cluster_reports: list[dict] = []
    label_map: dict[str, Any] = {}
    for idx, members in enumerate(clusters_raw):
        proof = proof_unit_selection(
            profiles,
            members,
            proof_limit,
            normalization=normalization,
            distance=cluster_distance,
        )
        proved = proof["proved_units"]
        proved_units = [pool_by_name[name] for name in proved if name in pool_by_name]
        if not proved_units:
            continue
        if progress_fn is not None:
            progress_fn(
                "label_free_cluster",
                cluster=idx + 1,
                n_clusters=len(clusters_raw),
                size=proof["proved_size"],
                full_size=proof["full_size"],
                truncated=proof["truncated"],
            )
        rng = random.Random(seed + idx + 50)
        random_sets = matched_fine_random_sets(
            proved_units,
            fine_pool,
            rng,
            int(cfg.get("sufficiency_random_sets") or 3),
            exclude=generic_set,
        )
        random_units = random_sets[0] if random_sets else []
        if not random_units:
            random_units = list(proved_units)
            random_sets = [random_units]
        overlap = label_overlap_scores(proved, profiles)
        dominant = max(overlap, key=lambda pid: overlap[pid]) if overlap else None
        if dominant is not None and float(overlap[dominant]) <= 0.0:
            dominant = None
        label_map[str(idx)] = dominant
        own_items = [
            batch
            for batch in held_items
            if held_bucket_by_id.get(id(batch), "").startswith("step:")
            and dominant is not None
            and held_bucket_by_id[id(batch)].split(":", 1)[-1] == dominant
        ]
        other_step_items = [
            batch
            for batch in held_items
            if held_bucket_by_id.get(id(batch), "").startswith("step:")
            and (dominant is None or held_bucket_by_id[id(batch)].split(":", 1)[-1] != dominant)
        ]
        all_step_items = own_items + other_step_items
        target_items = own_items or held_items
        off_items = other_step_items or held_items
        target_drops = (
            fine_set_ablation_drops(
                model,
                target_items,
                [proved_units, random_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if target_items
            else [[], []]
        )
        off_drops = (
            fine_set_ablation_drops(
                model,
                off_items,
                [proved_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if off_items
            else [[]]
        )
        held_drops = (
            fine_set_ablation_drops(
                model,
                held_items,
                [proved_units, random_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if held_items
            else [[], []]
        )
        train_drops = (
            fine_set_ablation_drops(
                model,
                train_items,
                [proved_units, random_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if train_items
            else [[], []]
        )
        necessity = {
            "target_circuit": bootstrap_ci(target_drops[0], seed=seed),
            "target_random": bootstrap_ci(target_drops[1], seed=seed + 1),
            "off_target_circuit": bootstrap_ci(off_drops[0], seed=seed + 2),
            "necessity_gap": bootstrap_ci(
                [c - r for c, r in zip(target_drops[0], target_drops[1], strict=False)],
                seed=seed + 4,
            ),
            "specificity_gap": bootstrap_ci(
                [c - o for c, o in zip(target_drops[0], off_drops[0], strict=False)],
                seed=seed + 5,
            ),
        }
        necessity["necessity_beats_random"] = float(necessity["target_circuit"]["mean"]) > float(
            necessity["target_random"]["hi"]
        )
        held_cluster_ci = bootstrap_ci(held_drops[0], seed=0)
        held_random_ci = bootstrap_ci(held_drops[1], seed=1)
        held_summary = {
            "cluster_ablation": held_cluster_ci,
            "random_ablation": held_random_ci,
            "cluster_beats_random": float(held_cluster_ci["mean"]) > float(held_random_ci["hi"]),
        }
        train_cluster_ci = bootstrap_ci(train_drops[0], seed=seed + 30)
        train_random_ci = bootstrap_ci(train_drops[1], seed=seed + 31)
        validation = {
            "method": "fine_mean_ablation_train",
            "circuit_mean_ablation": train_cluster_ci,
            "random_mean_ablation": train_random_ci,
            "random_beats_circuit": float(train_random_ci["mean"])
            > float(train_cluster_ci["mean"]) + 1e-6,
            "score": float(train_cluster_ci["mean"]),
        }
        sufficiency = (
            fine_structure_sufficiency(
                model,
                target_items,
                baseline_units,
                proved_units,
                random_sets,
                bases,
                [held_cache_by_id[id(batch)] for batch in target_items],
                ledger,
                neuron_group_size=0,
                min_gap=min_gap,
                min_items=min_items,
                seed=seed + 6,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if target_items and held_caches
            else {}
        )
        sufficiency["n_target_items"] = len(target_items)
        sufficiency_all_steps = (
            fine_structure_sufficiency(
                model,
                all_step_items,
                baseline_units,
                proved_units,
                random_sets,
                bases,
                [held_cache_by_id[id(batch)] for batch in all_step_items],
                ledger,
                neuron_group_size=0,
                min_gap=min_gap,
                min_items=min_items,
                seed=seed + 16,
                progress=progress_fn,
                progress_every=progress_every,
            )
            if all_step_items and held_caches
            else {}
        )
        sufficiency_all_steps["n_all_step_items"] = len(all_step_items)
        specificity: dict[str, Any] = {}
        if own_items and other_step_items:
            own_drops = fine_set_ablation_drops(
                model,
                own_items,
                [proved_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            other_drops = fine_set_ablation_drops(
                model,
                other_step_items,
                [proved_units],
                means,
                bases,
                ledger,
                progress=progress_fn,
                progress_every=progress_every,
            )
            specificity = {
                "own_step_ablation": bootstrap_ci(own_drops[0], seed=seed + 7),
                "other_step_ablation": bootstrap_ci(other_drops[0], seed=seed + 8),
                "own_vs_other_gap": bootstrap_ci(
                    [o - t for o, t in zip(own_drops[0], other_drops[0], strict=False)],
                    seed=seed + 9,
                ),
            }
        source_cluster_id = (
            int(cluster_source_ids[idx]) if idx < len(cluster_source_ids) else int(idx)
        )
        consensus_score = (
            float(
                (consensus["report"].get("per_cluster_best_jaccard") or {}).get(
                    str(source_cluster_id), 0.0
                )
            )
            if consensus is not None and consensus["report"].get("available")
            else None
        )
        member_magnitudes = [unit_magnitudes[name] for name in members if name in unit_magnitudes]
        magnitude_summary = (
            {
                "mean_l2_norm": sum(row["l2_norm"] for row in member_magnitudes) / len(member_magnitudes),
                "min_l2_norm": min(row["l2_norm"] for row in member_magnitudes),
                "max_l2_norm": max(row["l2_norm"] for row in member_magnitudes),
                "mean_abs_effect": sum(row["mean_abs_effect"] for row in member_magnitudes)
                / len(member_magnitudes),
            }
            if member_magnitudes
            else {"mean_l2_norm": 0.0, "min_l2_norm": 0.0, "max_l2_norm": 0.0, "mean_abs_effect": 0.0}
        )
        cluster_reports.append(
            {
                "cluster_id": idx,
                "source_cluster_id": source_cluster_id,
                "consensus_jaccard": consensus_score,
                "consensus_kept": True if consensus is not None else None,
                "units": proved,
                "members": list(members),
                "full_size": proof["full_size"],
                "proved_size": proof["proved_size"],
                "proved_units": proved,
                "truncated": proof["truncated"],
                "size": proof["proved_size"],
                "layer_span": _layer_span(members),
                "proved_layer_span": _layer_span(proved),
                "kind_mix": _kind_mix(members),
                "proved_kind_mix": _kind_mix(proved),
                "magnitude_summary": magnitude_summary,
                "label_overlap": overlap,
                "post_hoc_dominant_label": dominant,
                "validation": validation,
                "held_out_proof": {
                    "n_held_out_items": len(held_items),
                    "n_own_step_items": len(own_items),
                    "n_other_step_items": len(other_step_items),
                    "n_all_step_items": len(all_step_items),
                    "dominant_step_label": dominant,
                    "necessity": necessity,
                    "sufficiency": sufficiency,
                    "sufficiency_all_steps": sufficiency_all_steps,
                    "specificity": specificity,
                },
                "held_out_vs_random": held_summary,
                "profile_keys": sorted({key for name in proved for key in profiles.get(name, {})}),
            }
        )
        partial_label_map[str(idx)] = dominant
        partial_clusters.append(cluster_reports[-1])
        _emit_partial(
            "cluster_proof",
            cluster_proof_seconds=time.perf_counter() - proof_started,
        )
    cluster_proof_seconds = time.perf_counter() - proof_started
    stage_seconds = {
        "discovery": round(discovery_seconds, 3),
        "direction_fit": round(direction_seconds, 3),
        "attribution_screen": round(screening_seconds, 3),
        "profiling": round(profiling_seconds, 3),
        "clustering": round(clustering_seconds, 3),
        "cluster_proof": round(cluster_proof_seconds, 3),
        "total": round(time.perf_counter() - started, 3),
    }
    return {
        "discovery": report,
        "discovery_skipped": bool(skip_component_discovery),
        "structure_summary": _structure_summary(discovery_structure),
        "unit_profiles": profiles,
        "unit_magnitudes": unit_magnitudes,
        "generic_units": generic_report["generic"],
        "generic_summary": {
            "n_profiled_units": len(profiles),
            "n_generic_units": len(generic_names),
            "names": generic_names,
            "thresholds": generic_report["thresholds"],
            "magnitude_percentiles": generic_report["magnitude_percentiles"],
        },
        "attribution_screen": {
            **{key: value for key, value in screen.items() if key != "profiles"},
            "correlation": attribution_correlation,
        },
        "direction_bases": direction_bases_summary(bases),
        "unit_granularity": granularity,
        "profile_normalization": normalization,
        "cluster_distance": cluster_distance,
        "label_map": label_map,
        "cluster_quality": cluster_quality,
        "k_selection": k_selection,
        "stability": resample,
        "clusters": cluster_reports,
        "stage_seconds": stage_seconds,
        "n_train_batches": len(train_items),
        "n_held_out_batches": len(held_items),
        "held_out_eval_items": len(held_items),
    }


def discover_and_cluster(
    model: nn.Module,
    batches: dict[str, list[TokenBatch]],
    examples: dict[str, list[SkillExample]],
    batch_examples: dict[str, list[SkillExample]],
    ledger: PassLedger,
    cfg: dict,
) -> dict[str, Any]:
    granularity = str(cfg.get("unit_granularity") or "component")
    if granularity != "component":
        return discover_fine_and_cluster(model, batches, examples, ledger, cfg, granularity)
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
    normalization = str(cfg.get("profile_normalization") or "l2")
    cluster_distance = str(cfg.get("cluster_distance") or "cosine")
    unit_magnitudes: dict[str, dict[str, Any]] = {}
    for name, profile in profiles.items():
        unit = parse_unit_name(name)
        unit_magnitudes[name] = {
            "kind": unit.kind if unit is not None else None,
            **unit_magnitude(profile),
        }
    generic_report = flag_generic_units(
        profiles,
        entropy_threshold=float(cfg.get("generic_entropy_threshold", 0.95)),
        magnitude_quantile=float(cfg.get("generic_magnitude_quantile", 0.90)),
        broadness_threshold=float(cfg.get("generic_broadness_threshold", 0.6)),
        broadness_magnitude_quantile=float(cfg.get("generic_broadness_magnitude_quantile", 0.75)),
    )
    generic_names = list(generic_report["names"])
    generic_set = set(generic_names)
    cluster_profiles = {
        name: profile for name, profile in profiles.items() if name not in generic_set
    }
    cluster_effects = {
        name: effects_by_unit[name] for name in cluster_profiles if name in effects_by_unit
    }
    k_range = cfg.get("k_range", [3, 12])
    k_selection = select_k(
        cluster_profiles,
        k_range=k_range,
        seed=seed,
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
        progress=progress_fn,
    )
    if int(k_selection.get("chosen_k") or 0) > 0:
        k = int(k_selection["chosen_k"])
    else:
        k = max(1, min(int(cfg.get("n_clusters") or 5), max(1, len(cluster_profiles))))
        k_selection["chosen_k"] = int(k)
        k_selection["method"] = "fallback_n_clusters"
    stability_seeds = tuple(cfg.get("cluster_stability_seeds") or (seed, seed + 17))
    cluster_quality = stability_report(
        cluster_profiles,
        k=k,
        seeds=(int(stability_seeds[0]), int(stability_seeds[1])),
        cluster_fn=lambda prof, k, seed: cluster_units(
            prof,
            k=k,
            seed=seed,
            n_init=n_init,
            normalization=normalization,
            distance=cluster_distance,
        ),
        normalization=normalization,
        distance=cluster_distance,
    )
    resample = resample_stability(
        cluster_effects,
        k=k,
        seed=seed,
        n_resamples=int(cfg.get("stability_resamples") or 5),
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
        progress=progress_fn,
        progress_every=progress_every,
    )
    cluster_quality["k_selection"] = k_selection
    cluster_quality["chosen_k"] = int(k)
    cluster_quality["profile_normalization"] = normalization
    cluster_quality["cluster_distance"] = cluster_distance
    cluster_quality["n_profiled_units"] = len(profiles)
    cluster_quality["n_generic_units"] = len(generic_names)
    cluster_quality["generic_names"] = generic_names
    cluster_quality["n_units"] = len(cluster_profiles)
    cluster_quality["n_baseline_units"] = len(baseline_units)
    cluster_quality["n_items"] = max((len(v) for v in effects_by_unit.values()), default=0)
    cluster_quality["resample_stability"] = resample
    clusters_raw = cluster_units(
        cluster_profiles,
        k=k,
        seed=seed,
        n_init=n_init,
        normalization=normalization,
        distance=cluster_distance,
    )
    cluster_quality["cluster_sizes"] = [len(members) for members in clusters_raw]
    cluster_quality["cluster_layer_spans"] = [_layer_span(members) for members in clusters_raw]
    clustering_seconds = time.perf_counter() - clustering_started

    proof_started = time.perf_counter()
    proof_limit = int(cfg.get("cluster_proof_max_units") or 16)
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
    validation_pool = [unit for unit in units if unit.name not in generic_set]
    discovery_structure = (report.get("structure") or {}) if isinstance(report, dict) else {}
    cluster_reports: list[dict] = []
    label_map: dict[str, Any] = {}
    for idx, members in enumerate(clusters_raw):
        proof = proof_unit_selection(
            profiles,
            members,
            proof_limit,
            normalization=normalization,
            distance=cluster_distance,
        )
        proved = proof["proved_units"]
        if not proved:
            continue
        if progress_fn is not None:
            progress_fn(
                "label_free_cluster",
                cluster=idx + 1,
                n_clusters=len(clusters_raw),
                size=proof["proved_size"],
                full_size=proof["full_size"],
                truncated=proof["truncated"],
            )
        rng = random.Random(seed + idx + 50)
        matched = _matched_random_unit_sets(
            proved,
            validation_pool,
            rng,
            1,
            exclude=generic_names,
        )
        random_names = matched[0] if matched else []
        if not random_names:
            random_names = list(proved)
        structure = CircuitStructure("component_set", components=proved)
        overlap = label_overlap_scores(proved, profiles)
        dominant = max(overlap, key=lambda pid: overlap[pid]) if overlap else None
        if dominant is not None and float(overlap[dominant]) <= 0.0:
            dominant = None
        label_map[str(idx)] = dominant
        member_magnitudes = [unit_magnitudes[name] for name in members if name in unit_magnitudes]
        if member_magnitudes:
            magnitude_summary = {
                "mean_l2_norm": sum(row["l2_norm"] for row in member_magnitudes) / len(member_magnitudes),
                "min_l2_norm": min(row["l2_norm"] for row in member_magnitudes),
                "max_l2_norm": max(row["l2_norm"] for row in member_magnitudes),
                "mean_abs_effect": sum(row["mean_abs_effect"] for row in member_magnitudes)
                / len(member_magnitudes),
            }
        else:
            magnitude_summary = {
                "mean_l2_norm": 0.0,
                "min_l2_norm": 0.0,
                "max_l2_norm": 0.0,
                "mean_abs_effect": 0.0,
            }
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
            random_names=random_names,
        )
        held_proof = (
            cluster_held_out_proof(
                model,
                held_pairs,
                units,
                proved,
                random_names,
                ledger,
                tokenizer=tokenizer,
                max_length=max_length,
                dominant_step_label=dominant,
                seed=seed + idx * 10,
                sufficiency_min_gap=float(cfg.get("sufficiency_min_gap", 0.5)),
                sufficiency_min_items=int(cfg.get("sufficiency_min_items") or 15),
                sufficiency_random_sets=int(cfg.get("sufficiency_random_sets") or 3),
                caches=held_caches,
                baseline_units=baseline_units,
                exclude_units=generic_names,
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
                proved,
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
                "units": proved,
                "members": list(members),
                "full_size": proof["full_size"],
                "proved_size": proof["proved_size"],
                "proved_units": proved,
                "truncated": proof["truncated"],
                "size": proof["proved_size"],
                "layer_span": _layer_span(members),
                "proved_layer_span": _layer_span(proved),
                "magnitude_summary": magnitude_summary,
                "label_overlap": overlap,
                "post_hoc_dominant_label": dominant,
                "validation": validation,
                "held_out_proof": held_proof,
                "held_out_vs_random": held_summary,
                "profile_keys": sorted({k for n in proved for k in profiles.get(n, {})}),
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
        "unit_magnitudes": unit_magnitudes,
        "generic_units": generic_report["generic"],
        "generic_summary": {
            "n_profiled_units": len(profiles),
            "n_generic_units": len(generic_names),
            "names": generic_names,
            "thresholds": generic_report["thresholds"],
            "magnitude_percentiles": generic_report["magnitude_percentiles"],
        },
        "profile_normalization": normalization,
        "cluster_distance": cluster_distance,
        "label_map": label_map,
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
