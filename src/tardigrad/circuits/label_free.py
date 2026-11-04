"""Label-free structure discovery, clustering, and held-out confirmation."""

from __future__ import annotations

import random
from typing import Any

from torch import nn

from tardigrad.circuits.discovery import discover_circuit, validate_structure
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.circuits.patching import default_units, unit_mean_ablation_effect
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
) -> dict[str, float]:
    lookup = {u.name: u for u in units}
    unit = lookup.get(unit_name)
    if unit is None:
        return {}
    buckets: dict[str, list[float]] = {}
    for example, item in pairs:
        key = _example_bucket(example, item, tokenizer=tokenizer, max_length=max_length)
        drop = unit_mean_ablation_effect(model, item, unit, units, ledger)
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


def confirm_cluster_vs_random(
    model: nn.Module,
    items: list[TokenBatch],
    units: list,
    cluster_names: list[str],
    random_names: list[str],
    ledger: PassLedger,
) -> dict[str, Any]:
    lookup = {u.name: u for u in units}
    circuit = [lookup[n] for n in cluster_names if n in lookup]
    random_u = [lookup[n] for n in random_names if n in lookup]
    circuit_drops: list[float] = []
    random_drops: list[float] = []
    for item in items:
        base_drop = 0.0
        rand_drop = 0.0
        for unit in circuit:
            base_drop += unit_mean_ablation_effect(model, item, unit, units, ledger)
        for unit in random_u:
            rand_drop += unit_mean_ablation_effect(model, item, unit, units, ledger)
        circuit_drops.append(float(base_drop))
        random_drops.append(float(rand_drop))
    c_ci = bootstrap_ci(circuit_drops, seed=0)
    r_ci = bootstrap_ci(random_drops, seed=1)
    return {
        "cluster_ablation": c_ci,
        "random_ablation": r_ci,
        "cluster_beats_random": float(c_ci["mean"]) > float(r_ci["hi"]),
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
    profiles = {}
    for r in ranked:
        if tokenizer is None:
            continue
        profiles[str(r["name"])] = unit_ablation_profile(
            model,
            str(r["name"]),
            units,
            train_pairs,
            ledger,
            tokenizer=tokenizer,
            max_length=max_length,
        )
    k = int(cfg.get("n_clusters") or 5)
    seed = int(cfg.get("seed") or 0)
    clusters_raw = cluster_units(profiles, k=k, seed=seed)
    budget = int(cfg.get("circuit_size") or 8)
    held_items = []
    for skill, rows in batches.items():
        for row in rows:
            if str(row.split) in ("held_out_eval", "confirmation"):
                held_items.append(row)
    cluster_reports: list[dict] = []
    for idx, members in enumerate(clusters_raw):
        chosen = members[:budget]
        if not chosen:
            continue
        rng = random.Random(seed + idx + 50)
        pool = [str(r["name"]) for r in component_rows if str(r["name"]) not in set(chosen)]
        rng.shuffle(pool)
        random_names = pool[: len(chosen)] or chosen
        structure = CircuitStructure("component_set", components=chosen)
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
        held = confirm_cluster_vs_random(model, held_items, units, chosen, random_names, ledger) if held_items else {}
        layers = []
        for name in chosen:
            if str(name).startswith("L"):
                layers.append(int(str(name)[1:].split(".")[0]))
        cluster_reports.append(
            {
                "cluster_id": idx,
                "units": chosen,
                "size": len(chosen),
                "layer_span": [min(layers), max(layers)] if layers else None,
                "label_overlap": label_overlap_scores(chosen, profiles),
                "validation": validation,
                "held_out_vs_random": held,
                "profile_keys": sorted({k for n in chosen for k in profiles.get(n, {})}),
            }
        )
    return {
        "discovery": report,
        "unit_profiles": profiles,
        "clusters": cluster_reports,
        "n_train_batches": len(train_items),
        "n_held_out_batches": len(held_items),
    }
