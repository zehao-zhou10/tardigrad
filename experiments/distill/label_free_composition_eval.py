#!/usr/bin/env python3
"""Does the format cluster reach other steps? The composition test.

The published metric scores each step with a gold prefix, so a format error can
never propagate, and every label-free episode is single-primitive, so no format
step ever precedes another kind of step. Both facts make the "building block"
hypothesis untestable - ``downstream_of_format`` came back empty.

This driver uses composed episodes (``tardigrad.primitives.composition``) where
the chain is ``retrieval -> format -> format -> retrieval -> commitment``. Every
episode therefore contains a non-format step *before* any format step
(``pre_format``, the within-episode control) and non-format steps *after* the
format steps (``post_format``).

For each scored step it compares the intact model with the cluster
mean-ablated, and reports the drop per bucket:

* a building block predicts a clear drop on ``post_format``,
* a local formatter predicts a drop only on ``format`` and ~0 on both others.

Guard metrics are recorded before and after ablation so a fluency regression
cannot masquerade as a compositional effect.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import load_direction_bases, units_from_names
from tardigrad.circuits.fine_units import (
    fine_unit_means,
    fine_units_for_granularity,
    matched_fine_random_sets,
    patch_fine_units,
)
from tardigrad.circuits.metrics import bootstrap_ci, bootstrap_ci_clustered
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.composition import (
    build_composed_examples,
    neutral_episode,
    step_buckets,
)
from tardigrad.primitives.steps import join_targets, steps_from_meta

from experiments.distill.eval_guard import guard_metrics
from experiments.distill.label_free_cluster_recheck import _load_model, _write_json


def _targets(tokenizer, example, max_length: int) -> list[tuple[list[int], int]]:
    from experiments.distill.edit_factor import _fit_pair

    steps = steps_from_meta(example.meta)
    out: list[tuple[list[int], int]] = []
    for index in range(len(steps)):
        full, _ = _fit_pair(tokenizer, example.prompt, join_targets(steps[: index + 1]), int(max_length))
        if len(full) >= 2:
            out.append((full[:-1], int(full[-1])))
    return out


def run_composition_eval(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "composition.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    artifact = json.loads(Path(artifact_path).read_text())
    cluster = list(artifact.get("clusters") or [])[cluster_id]
    unit_source = str(cfg.get("unit_source") or "proved_units")
    limit = int(cfg.get("cluster_proof_max_units") or 0)
    names = list(cluster.get(unit_source) or cluster.get("units") or [])
    if limit > 0:
        names = names[:limit]
    units = units_from_names([str(name) for name in names])

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("composition_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("composition_model_load_done")

    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    max_length = int(cfg.get("max_length") or 128)
    data_cfg = dict(cfg.get("composition") or {})
    seed = int(data_cfg.get("seed") or cfg.get("seed") or 0)
    n_discovery = int(data_cfg.get("n_discovery_per_surface") or 8)
    n_held = int(data_cfg.get("n_held_out_per_surface") or 10)

    from tardigrad.edit.localize import TokenBatch  # noqa: F401  (typing only)
    from tardigrad.primitives.tokenize import (  # noqa: F401
        expand_batches_all_step_targets,
    )

    discovery_examples, held_examples = build_composed_examples(
        seed=seed, n_discovery_per_surface=n_discovery, n_held_out_per_surface=n_held
    )
    import random as _random
    from tardigrad.primitives.composition import COMPOSED_SURFACES as _SURFACES

    _rng = _random.Random(seed + 900)
    neutral_examples = [
        neutral_episode(_rng, "held_out_eval", surface)
        for surface in _SURFACES
        for _ in range(max(1, n_held))
    ]
    if not held_examples:
        raise ValueError("no composed held-out episodes")
    if not discovery_examples:
        raise ValueError("composed discovery episodes are needed for the mean anchor")
    emit("composition_data_ready", discovery=len(discovery_examples), held_out=len(held_examples))

    # Mean anchor from composed DISCOVERY episodes, i.e. the same distribution.
    from experiments.distill.edit_factor import tokenize_example

    discovery_batches = [
        tokenize_example(tokenizer, example, max_length) for example in discovery_examples
    ]
    means = fine_unit_means(model, discovery_batches, units, bases)
    patches = {unit.name: means[unit.name] for unit in units if unit.name in means}
    # Matched-random control: same count, kinds and layer window, so the two
    # arms differ only in *which* units are removed. This is the control the
    # neutral episodes cannot provide - they sit at ceiling accuracy.
    import random as _rng_mod

    # Rank must match the loaded bases, not a config default: a fixture with
    # rank-2 bases otherwise yields direction indices that do not exist.
    basis_rank = max(
        (int(basis.directions.shape[0]) for basis in bases.values()), default=16
    )
    pool = fine_units_for_granularity(
        model, "mixed",
        fine_unit_kinds=("mlp_neuron", "head_direction", "mlp_direction"),
        direction_rank=basis_rank,
    )
    random_sets = matched_fine_random_sets(
        units, pool, _rng_mod.Random(int(cfg.get("control_seed") or 5)), 1
    )
    random_units = random_sets[0] if random_sets else []
    random_means = (
        fine_unit_means(model, discovery_batches, random_units, bases) if random_units else {}
    )
    random_patches = {
        unit.name: random_means[unit.name] for unit in random_units if unit.name in random_means
    }
    emit("composition_means_done", n_units=len(patches), n_random=len(random_patches))

    ledger = PassLedger()
    records: list[dict[str, Any]] = []
    was = model.training
    model.eval()
    try:
        for example in held_examples:
            steps = steps_from_meta(example.meta)
            buckets = step_buckets(steps)
            for index, (prefix, gold) in enumerate(_targets(tokenizer, example, max_length)):
                if index >= len(buckets):
                    continue
                ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    intact = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                with torch.inference_mode(), patch_fine_units(model, patches, units, bases):
                    ablated = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                random_ablated = None
                if random_patches:
                    with torch.inference_mode(), patch_fine_units(
                        model, random_patches, random_units, bases
                    ):
                        random_ablated = int(
                            model(input_ids=ids).logits[0, -1].argmax(dim=-1).item()
                        )
                ledger.note_forward(int(ids.numel()) * 2)
                records.append(
                    {
                        "episode": id(example),
                        "primitive": str(steps[index].primitive),
                        "bucket": buckets[index],
                        "intact": float(intact == gold),
                        "ablated": float(ablated == gold),
                        "random_ablated": (
                            float(random_ablated == gold) if random_ablated is not None else None
                        ),
                    }
                )
    finally:
        model.train(was)
    emit("composition_scored", n_steps=len(records))

    # Position-matched control: same step positions, no format steps anywhere.
    neutral_records: list[dict[str, Any]] = []
    was2 = model.training
    model.eval()
    try:
        for example in neutral_examples:
            steps = steps_from_meta(example.meta)
            for index, (prefix, gold) in enumerate(_targets(tokenizer, example, max_length)):
                if index < 3:
                    continue  # positions 3-4 match the post_format bucket
                ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    intact_n = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                with torch.inference_mode(), patch_fine_units(model, patches, units, bases):
                    ablated_n = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                neutral_records.append(
                    {"episode": id(example), "primitive": steps[index].primitive, "bucket": "neutral_matched",
                     "intact": float(intact_n == gold), "ablated": float(ablated_n == gold)}
                )
    finally:
        model.train(was2)

    def summarise(rows: list[dict[str, Any]], *, seed_value: int) -> dict[str, Any]:
        intact = [row["intact"] for row in rows]
        ablated = [row["ablated"] for row in rows]
        deltas = [a - b for a, b in zip(intact, ablated)]
        clusters = [row.get("episode") for row in rows]
        if all(c is not None for c in clusters) and len(set(clusters)) < len(rows):
            return {
                "n": len(rows),
                "n_clusters": len(set(clusters)),
                "intact": bootstrap_ci_clustered(intact, clusters, seed=seed_value),
                "ablated": bootstrap_ci_clustered(ablated, clusters, seed=seed_value + 1),
                "drop": bootstrap_ci_clustered(deltas, clusters, seed=seed_value + 2),
            }
        return {
            "n": len(rows),
            "intact": bootstrap_ci(intact, seed=seed_value),
            "ablated": bootstrap_ci(ablated, seed=seed_value + 1),
            "drop": bootstrap_ci(deltas, seed=seed_value + 2),
        }

    all_records = records + neutral_records
    by_bucket = {
        bucket: summarise([row for row in all_records if row["bucket"] == bucket], seed_value=11)
        for bucket in ("format", "post_format", "pre_format", "neutral_matched")
    }
    by_primitive: dict[str, Any] = {}
    for primitive in sorted({row["primitive"] for row in records}):
        by_primitive[primitive] = summarise(
            [row for row in records if row["primitive"] == primitive],
            seed_value=hash(primitive) % 9973,
        )

    guard_base = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    model.eval()
    try:
        with patch_fine_units(model, patches, units, bases):
            guard_ablated = guard_metrics(
                model, tokenizer, cfg, ledger, max_length=max_length, device=device
            )
    finally:
        model.train(was)

    # Random-set drops on the same rows, for the same buckets.
    by_bucket_random: dict[str, Any] = {}
    for bucket in ("format", "post_format", "pre_format"):
        rows = [
            row for row in records
            if row["bucket"] == bucket and row.get("random_ablated") is not None
        ]
        if not rows:
            continue
        by_bucket_random[bucket] = {
            "n": len(rows),
            "random_ablated": bootstrap_ci([row["random_ablated"] for row in rows], seed=41),
            "cluster_drop": bootstrap_ci(
                [row["intact"] - row["ablated"] for row in rows], seed=42
            ),
            "random_drop": bootstrap_ci(
                [row["intact"] - row["random_ablated"] for row in rows], seed=43
            ),
        }

    post = float(by_bucket["post_format"]["drop"]["mean"])
    neutral = float(by_bucket["neutral_matched"]["drop"]["mean"])
    random_post = float(
        ((by_bucket_random.get("post_format") or {}).get("random_drop") or {}).get("mean") or 0.0
    )
    compositional = bool(post > 0.05 and post > random_post + 0.05)

    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "config": cfg,
        "n_units": len(units),
        "by_bucket": by_bucket,
        "by_primitive": by_primitive,
        "guard": {"baseline": guard_base, "cluster_ablated": guard_ablated},
        "post_format_drop": post,
        "pre_format_drop": float(by_bucket["pre_format"]["drop"]["mean"]),
        "neutral_matched_drop": neutral,
        "random_matched_drop": random_post,
        "by_bucket_random": by_bucket_random,
        "compositional": compositional,
    }
    _write_json(path, payload)
    emit("composition_done", post_drop=round(post, 4), neutral_drop=round(neutral, 4),
         compositional=compositional)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cluster-id", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    progress_path = args.out_dir / "progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **fields}
        print(json.dumps(row), flush=True)
        with progress_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    payload = run_composition_eval(
        cfg,
        artifact_path=args.artifact,
        out_dir=args.out_dir,
        cluster_id=int(args.cluster_id),
        progress=progress,
    )
    print(json.dumps({"post_format_drop": payload["post_format_drop"],
                      "pre_format_drop": payload["pre_format_drop"],
                      "compositional": payload["compositional"]}, indent=2))


if __name__ == "__main__":
    main()
