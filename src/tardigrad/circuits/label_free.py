"""Label-free structure discovery, clustering, and held-out confirmation."""

from __future__ import annotations

import random
from typing import Any

from torch import nn

from tardigrad.circuits.discovery import discover_circuit, validate_structure, _units_by_name
from tardigrad.circuits.label_free_metrics import stability_report
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patch_cache import warm_item_patch_caches, unit_mean_ablation_cached
from tardigrad.circuits.patching import default_units, patch_recovery_fraction
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS
from tardigrad.primitives.steps import steps_from_meta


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
    lookup = {u.name: u for u in units}
    unit = lookup.get(unit_name)
    if unit is None:
        return {}
    buckets: dict[str, list[float]] = {}
    if caches is None:
        batch_list = [batch for _, batch in pairs]
        caches = warm_item_patch_caches(model, batch_list, units, ledger, neuron_group_size=0)
    for (example, item), cache in zip(pairs, caches):
        key = _example_bucket(example, item, tokenizer=tokenizer, max_length=max_length)
        drop = unit_mean_ablation_cached(model, item, unit, cache, ledger)
        buckets.setdefault(key, []).append(float(drop))
    return {key: float(sum(vals) / max(1, len(vals))) for key, vals in buckets.items()}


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


def cluster_units(
    profiles: dict[str, dict[str, float]],
    *,
    k: int,
    seed: int,
) -> list[list[str]]:
    """Simple k-means on unit ablation profiles."""
    if not profiles:
        return []
    keys = sorted({key for prof in profiles.values() for key in prof})
    names = list(profiles.keys())
    if len(names) <= k:
        return [[name] for name in names]
    rng = random.Random(int(seed))
    vectors = [_profile_vector(profiles[name], keys) for name in names]
    centroids = vectors[:k]
    if len(centroids) < k:
        centroids = vectors + [vectors[rng.randrange(len(vectors))] for _ in range(k - len(vectors))]
    assignment = [0] * len(names)
    for _ in range(12):
        for idx, vec in enumerate(vectors):
            dists = [sum((vec[i] - centroids[c][i]) ** 2 for i in range(len(keys))) for c in range(k)]
            assignment[idx] = int(min(range(k), key=lambda c: dists[c]))
        new_centroids: list[list[float]] = []
        for cluster in range(k):
            members = [vectors[i] for i, a in enumerate(assignment) if a == cluster]
            if not members:
                new_centroids.append(vectors[rng.randrange(len(vectors))])
                continue
            new_centroids.append(
                [float(sum(row[i] for row in members) / len(members)) for i in range(len(keys))]
            )
        centroids = new_centroids
    clusters: list[list[str]] = [[] for _ in range(k)]
    for name, cluster in zip(names, assignment):
        clusters[cluster].append(name)
    return [sorted(group, key=lambda n: abs(profiles[n].get(keys[0], 0.0)), reverse=True) for group in clusters if group]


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
) -> list[float]:
    circuit_units = _units_by_name(units, names)
    drops: list[float] = []
    for item, cache in zip(items, caches):
        total = 0.0
        for unit in circuit_units:
            total += unit_mean_ablation_cached(model, item, unit, cache, ledger)
        drops.append(float(total))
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
) -> dict[str, Any]:
    if caches is None:
        caches = warm_item_patch_caches(model, items, units, ledger, neuron_group_size=0)
    circuit_drops = _mean_ablation_drop_cached(model, items, caches, units, cluster_names, ledger)
    random_drops = _mean_ablation_drop_cached(model, items, caches, units, random_names, ledger)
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
) -> dict[str, Any]:
    if not held_pairs:
        return {"n_held_out_items": 0}
    held_items = [batch for _, batch in held_pairs]
    caches = warm_item_patch_caches(model, held_items, units, ledger, neuron_group_size=0)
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

    def _caches_for(items: list[TokenBatch]) -> list:
        return [cache_by_id[id(b)] for b in items]

    target_circuit = _mean_ablation_drop_cached(
        model, target_items, _caches_for(target_items), units, cluster_names, ledger
    )
    target_random = _mean_ablation_drop_cached(
        model, target_items, _caches_for(target_items), units, random_names, ledger
    )
    off_circuit = _mean_ablation_drop_cached(
        model, off_items, _caches_for(off_items), units, cluster_names, ledger
    )
    off_random = _mean_ablation_drop_cached(
        model, off_items, _caches_for(off_items), units, random_names, ledger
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
    circuit_units = _units_by_name(units, cluster_names)
    recoveries: list[float] = []
    for item in target_items:
        stats = patch_recovery_fraction(model, item, circuit_units, ledger, neuron_group_size=0)
        recoveries.append(float(stats.get("recovery_full") or 0.0))
    sufficiency = {"recovery": bootstrap_ci(recoveries, seed=seed + 6), "n": len(target_items)}
    specificity: dict[str, Any] = {}
    if own_items and other_step_items:
        own_drops = _mean_ablation_drop_cached(
            model, own_items, _caches_for(own_items), units, cluster_names, ledger
        )
        other_drops = _mean_ablation_drop_cached(
            model, other_step_items, _caches_for(other_step_items), units, cluster_names, ledger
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
    units = default_units(model, discover_cfg)
    progress_fn = cfg.get("progress")
    kinds = set(str(x) for x in (discover_cfg.get("unit_kinds") or ("head", "mlp")))
    units = [u for u in units if u.kind in kinds]
    sample = int(discover_cfg.get("unit_sample") or 0)
    if sample > 0 and sample < len(units):
        rng = random.Random(int(discover_cfg.get("seed") or 0) + 99)
        units = rng.sample(units, sample)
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
    profiles: dict[str, dict[str, float]] = {}
    profile_caches = None
    if train_pairs and tokenizer is not None:
        batch_list = [batch for _, batch in train_pairs]
        profile_caches = warm_item_patch_caches(model, batch_list, units, ledger, neuron_group_size=0)
    for unit_idx, r in enumerate(ranked):
        if tokenizer is None:
            continue
        if progress_fn is not None:
            progress_fn("label_free_profile", unit=unit_idx + 1, n_units=len(ranked))
        profiles[str(r["name"])] = unit_ablation_profile(
            model,
            str(r["name"]),
            units,
            train_pairs,
            ledger,
            tokenizer=tokenizer,
            max_length=max_length,
            caches=profile_caches,
        )
    k = int(cfg.get("n_clusters") or 5)
    seed = int(cfg.get("seed") or 0)
    stability_seeds = tuple(cfg.get("cluster_stability_seeds") or (seed, seed + 17))
    cluster_quality = stability_report(
        profiles,
        k=k,
        seeds=(int(stability_seeds[0]), int(stability_seeds[1])),
        cluster_fn=cluster_units,
    )
    clusters_raw = cluster_units(profiles, k=k, seed=seed)
    budget = int(cfg.get("circuit_size") or 8)
    held_pairs = [
        (ex, batch)
        for ex, batch in align_example_batch_pairs(examples, batches)
        if str(batch.split) == "held_out_eval"
    ]
    held_items = [batch for _, batch in held_pairs]
    held_caches = (
        warm_item_patch_caches(model, held_items, units, ledger, neuron_group_size=0) if held_items else None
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
    return {
        "discovery": report,
        "structure_summary": _structure_summary(discovery_structure),
        "unit_profiles": profiles,
        "cluster_quality": cluster_quality,
        "clusters": cluster_reports,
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
