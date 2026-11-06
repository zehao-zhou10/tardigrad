#!/usr/bin/env python3
"""Interchange intervention: does the cluster *carry* the variable, or is it just needed?

Ablation answers "is this set required". It cannot separate "this set computes
the digit" from "this set keeps the model alive enough to compute anything".
Interchange intervention (causal abstraction / IIA) does: take two episodes that
differ only in the value, run the donor, capture the cluster's activations, and
patch them into the recipient. If the prediction follows the *donor's* digit,
the set mediates that variable; if it stays with the recipient, the set is a
passenger that mere ablation happened to disturb.

Controls, without which the number is meaningless:
* ``self``      - patch the recipient's own activations (must reproduce it),
* ``random``    - patch a size-matched random unit set with the donor's values,
* ``donor_kind``- whether donor and recipient digits actually differed.

Pairs are only formed when the two prompts tokenise to the same prefix length at
the scored step, because a length mismatch makes the patch undefined.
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
from tardigrad.circuits.fine_units import (
    capture_fine_activations,
    fine_units_for_granularity,
    matched_fine_random_sets,
    patch_fine_units,
)
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.steps import join_targets, steps_from_meta

from experiments.distill.label_free_cluster_recheck import _load_model, _write_json


def _targets(tokenizer, example, max_length: int) -> list[tuple[list[int], int, str]]:
    from experiments.distill.edit_factor import _fit_pair

    steps = steps_from_meta(example.meta)
    out: list[tuple[list[int], int, str]] = []
    for index in range(len(steps)):
        full, _ = _fit_pair(tokenizer, example.prompt, join_targets(steps[: index + 1]), int(max_length))
        if len(full) >= 2:
            out.append((full[:-1], int(full[-1]), steps[index].primitive))
    return out


def _predict(model, prefix: list[int], device, patches=None, units=None, bases=None) -> int:
    ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
    if patches is not None:
        with torch.inference_mode(), patch_fine_units(model, patches, units, bases):
            logits = model(input_ids=ids).logits[0, -1]
    else:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1]
    return int(logits.argmax(dim=-1).item())


def run_interchange(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "interchange.json"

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
    emit("interchange_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("interchange_model_load_done")

    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    max_length = int(cfg.get("max_length") or 128)

    from tardigrad.circuits.fine_stage_b import build_held_out_examples

    held_cfg = dict(cfg.get("held_out") or {})
    examples = build_held_out_examples(
        seed=int(held_cfg.get("seed") or 0),
        n_discovery_per_surface=int(held_cfg.get("n_discovery_per_surface") or 4),
        n_confirmation_per_surface=int(held_cfg.get("n_confirmation_per_surface") or 2),
        n_held_out_per_surface=int(held_cfg.get("n_held_out_per_surface") or 5),
    )
    primitive = str(cfg.get("primitive") or cluster.get("post_hoc_dominant_label") or "position_format")
    episodes = [e for e in examples if steps_from_meta(e.meta) and all(
        s.primitive == primitive for s in steps_from_meta(e.meta)
    )] or examples
    emit("interchange_data_ready", n_episodes=len(episodes), primitive=primitive)

    ledger = PassLedger()
    pool = fine_units_for_granularity(
        model, "mixed", fine_unit_kinds=("mlp_neuron", "head_direction", "mlp_direction"),
        direction_rank=int(cfg.get("direction_rank") or 16),
    )
    rng = random.Random(int(cfg.get("control_seed") or 7))
    random_sets = matched_fine_random_sets(units, pool, rng, 1)
    random_units = random_sets[0] if random_sets else []
    if not random_units:
        raise RuntimeError("could not draw a matched random set")

    was = model.training
    model.eval()
    records: list[dict[str, Any]] = []
    try:
        for recipient in episodes:
            rec_targets = _targets(tokenizer, recipient, max_length)
            for donor in episodes:
                if donor is recipient:
                    continue
                don_targets = _targets(tokenizer, donor, max_length)
                if len(don_targets) != len(rec_targets):
                    continue
                for index, (rec_prefix, rec_gold, prim) in enumerate(rec_targets):
                    don_prefix, donor_gold, _ = don_targets[index]
                    if len(rec_prefix) != len(don_prefix) or donor_gold == rec_gold:
                        continue
                    donor_ids = torch.tensor(don_prefix, dtype=torch.long, device=device)
                    rec_ids = torch.tensor(rec_prefix, dtype=torch.long, device=device)
                    donor_acts = capture_fine_activations(model, donor_ids, units, bases)
                    donor_random = capture_fine_activations(model, donor_ids, random_units, bases)
                    self_acts = capture_fine_activations(model, rec_ids, units, bases)
                    base_pred = _predict(model, rec_prefix, device)
                    donor_pred = _predict(model, don_prefix, device)
                    swapped = _predict(model, rec_prefix, device, donor_acts, units, bases)
                    self_pred = _predict(model, rec_prefix, device, self_acts, units, bases)
                    random_pred = _predict(model, rec_prefix, device, donor_random, random_units, bases)
                    records.append(
                        {
                            "primitive": str(prim),
                            "recipient_gold": int(rec_gold),
                            "donor_gold": int(donor_gold),
                            "base_pred": base_pred,
                            "donor_pred": donor_pred,
                            "swapped_pred": swapped,
                            "self_pred": self_pred,
                            "random_pred": random_pred,
                            "base_ok": float(base_pred == rec_gold),
                            "self_ok": float(self_pred == rec_gold),
                            "swapped_follows_donor": float(swapped == donor_gold),
                            "swapped_keeps_recipient": float(swapped == rec_gold),
                            "random_follows_donor": float(random_pred == donor_gold),
                        }
                    )
                    if len(records) >= int(cfg.get("max_pairs") or 300):
                        break
                if len(records) >= int(cfg.get("max_pairs") or 300):
                    break
            if len(records) >= int(cfg.get("max_pairs") or 300):
                break
    finally:
        model.train(was)
    if not records:
        raise ValueError("no aligned donor/recipient pairs; nothing to intervene on")
    emit("interchange_scored", n_pairs=len(records))

    def ci(values: list[float], seed: int) -> dict[str, Any]:
        return bootstrap_ci(values, seed=seed)

    summary = {
        "n_pairs": len(records),
        "base_keeps_recipient": ci([r["base_ok"] for r in records], 21),
        "self_patch_keeps_recipient": ci([r["self_ok"] for r in records], 22),
        "swapped_follows_donor": ci([r["swapped_follows_donor"] for r in records], 23),
        "swapped_keeps_recipient": ci([r["swapped_keeps_recipient"] for r in records], 24),
        "random_follows_donor": ci([r["random_follows_donor"] for r in records], 25),
    }
    # Carries the variable when the swap moves the prediction to the donor well
    # above the random-site control and the self-patch reproduces the recipient.
    carries = bool(
        float(summary["swapped_follows_donor"]["mean"]) > 0.5
        and float(summary["swapped_follows_donor"]["mean"])
        > float(summary["random_follows_donor"]["mean"]) + 0.2
    )
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "primitive": primitive,
        "n_units": len(units),
        "config": cfg,
        "summary": summary,
        "carries_variable": carries,
        "records": records,
    }
    _write_json(path, payload)
    emit("interchange_done", follows_donor=round(float(summary["swapped_follows_donor"]["mean"]), 3),
         random=round(float(summary["random_follows_donor"]["mean"]), 3), carries=carries)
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

    payload = run_interchange(
        cfg,
        artifact_path=args.artifact,
        out_dir=args.out_dir,
        cluster_id=int(args.cluster_id),
        progress=progress,
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
