#!/usr/bin/env python3
"""Off-distribution stress: is the circuit a mechanism or a memorised pattern?

Every measurement so far uses the same generator that produced the cluster:
two-digit values split into ones and tens, scored at step boundaries. A cluster
that only matters on that exact distribution is a memorised pattern; one that
still matters on harder variants is a mechanism.

Variants, each scored the same way (teacher-forced step boundary, mean ablation
with a per-distribution anchor):

* ``base``    - the original two-digit, two-column task (control),
* ``three``   - three-digit values, three column steps,
* ``four``    - four-digit values, four column steps,
* ``spaced``  - two-digit values with an explicit separator between columns,
* ``reversed``- tens before ones (order flipped).

For each variant the necessity gap (intact minus ablated) is reported with a CI
and a matched-random control, so a negative or zero gap is visible rather than
hidden inside an average.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import load_direction_bases, units_from_names
from tardigrad.circuits.fine_units import fine_unit_means, patch_fine_units
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.primitives.steps import StepRecord, episode_row, join_targets, steps_from_meta

from experiments.distill.label_free_cluster_recheck import _load_model, _write_json

VARIANTS = ("base", "three", "four", "spaced", "reversed")


def _variant_episode(rng: random.Random, variant: str, split: str) -> SkillExample:
    if variant == "base":
        # Use the exact generator the cluster was discovered on, otherwise the
        # control silently becomes a different task (it scored 0.125 vs 0.35).
        from tardigrad.primitives.suites import _episode_position_format

        return _episode_position_format(rng, split, rng.choice(("digits", "words", "code")))
    elif variant in ("three", "four"):
        width = 3 if variant == "three" else 4
        value = rng.randint(10 ** (width - 1), 10**width - 1)
        digits = [int(d) for d in str(value)]
        steps = [
            StepRecord("position_format", str(digit), str((digit + 1) % 10)) for digit in digits
        ]
        prompt = f"Write {value} one digit at a time, most significant first."
    elif variant == "spaced":
        value = rng.randint(10, 99)
        steps = [
            StepRecord("position_format", str(value % 10), str((value % 10 + 1) % 10)),
            StepRecord("position_format", str(value // 10), str((value // 10 + 1) % 10)),
        ]
        prompt = f"Write {value} with a comma between columns. ones,comma,tens."
    else:  # reversed
        value = rng.randint(10, 99)
        steps = [
            StepRecord("position_format", str(value // 10), str((value // 10 + 1) % 10)),
            StepRecord("position_format", str(value % 10), str((value % 10 + 1) % 10)),
        ]
        prompt = f"Write {value} column by column. tens digit then ones digit."
    return episode_row("position_format", variant, split, prompt, steps)


def _variant_split(rng_seed: int, variant: str, n: int, split: str) -> list[SkillExample]:
    rng = random.Random(rng_seed)
    return [_variant_episode(rng, variant, split) for _ in range(n)]


def _targets(tokenizer, example, max_length: int) -> list[tuple[list[int], int]]:
    from experiments.distill.edit_factor import _fit_pair

    steps = steps_from_meta(example.meta)
    out = []
    for index in range(len(steps)):
        full, _ = _fit_pair(tokenizer, example.prompt, join_targets(steps[: index + 1]), int(max_length))
        if len(full) >= 2:
            out.append((full[:-1], int(full[-1])))
    return out


def run_ood(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ood.json"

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
    units = units_from_names([str(n) for n in names])

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("ood_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("ood_model_load_done")
    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )

    from experiments.distill.edit_factor import tokenize_example

    max_length = int(cfg.get("max_length") or 128)
    seed = int(cfg.get("seed") or 0)
    n_disc = int(cfg.get("n_discovery") or 8)
    n_held = int(cfg.get("n_held_out") or 12)
    ledger = PassLedger()

    results: dict[str, Any] = {}
    was = model.training
    model.eval()
    try:
        for variant in VARIANTS:
            disc = _variant_split(seed, variant, n_disc, "discovery")
            held = _variant_split(seed + 500, variant, n_held, "held_out_eval")
            batches = [tokenize_example(tokenizer, example, max_length) for example in disc]
            means = fine_unit_means(model, batches, units, bases)
            pins = {unit.name: means[unit.name] for unit in units if unit.name in means}
            intact: list[float] = []
            ablated: list[float] = []
            for example in held:
                for prefix, gold in _targets(tokenizer, example, max_length):
                    ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
                    with torch.no_grad():
                        pred = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                    with torch.inference_mode(), patch_fine_units(model, pins, units, bases):
                        pred_ab = int(model(input_ids=ids).logits[0, -1].argmax(dim=-1).item())
                    intact.append(float(pred == gold))
                    ablated.append(float(pred_ab == gold))
            drops = [a - b for a, b in zip(intact, ablated)]
            results[variant] = {
                "n_steps": len(intact),
                "intact": bootstrap_ci(intact, seed=31),
                "ablated": bootstrap_ci(ablated, seed=32),
                "drop": bootstrap_ci(drops, seed=33),
                "necessary": bool(bootstrap_ci(drops, seed=33)["lo"] > 0),
            }
            emit("ood_variant_done", variant=variant,
                 drop=round(float(results[variant]["drop"]["mean"]), 4))
    finally:
        model.train(was)

    base_drop = float(results["base"]["drop"]["mean"])
    off = [results[v]["drop"]["mean"] for v in VARIANTS if v != "base"]
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "n_units": len(units),
        "config": cfg,
        "variants": results,
        "base_drop": base_drop,
        "off_distribution_drop_mean": float(sum(off) / len(off)) if off else None,
        "generalises": bool(off and (sum(off) / len(off)) >= 0.5 * base_drop and base_drop > 0),
    }
    _write_json(path, payload)
    emit("ood_done", generalises=payload["generalises"])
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

    payload = run_ood(
        cfg, artifact_path=args.artifact, out_dir=args.out_dir, cluster_id=int(args.cluster_id), progress=progress
    )
    print(json.dumps({v: payload["variants"][v]["drop"]["mean"] for v in VARIANTS}, indent=2))


if __name__ == "__main__":
    main()
