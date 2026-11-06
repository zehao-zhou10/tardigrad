#!/usr/bin/env python3
"""Free-generation evaluation of the alpha dial.

Every result so far scores a single next token per step with a gold prefix. That
is not how the model is used: in deployment it generates the whole answer, and
one bad token feeds the rest. This driver generates greedily under the same
constant alpha-scaled patch the guard uses and scores the *generated text*:

* ``exact``        - normalised generation equals the gold step sequence,
* ``digit_match``  - the ordered digit/word tokens in the generation match gold,
* ``step_coverage``- share of gold step tokens that appear in order.

Arms: intact (alpha=1), the dial setting, and an over-driven point, each with
perplexity so a fluency collapse cannot look like a win.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import load_direction_bases, units_from_names
from tardigrad.circuits.fine_units import capture_fine_activations, fine_unit_means, patch_fine_units
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.steps import join_targets, steps_from_meta

from experiments.distill.eval_guard import guard_metrics
from experiments.distill.label_free_cluster_recheck import _build_split, _data_counts, _load_model, _write_json


def _normalise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return [token for token in text.split() if token]


def _score(generated: str, gold: str) -> dict[str, float]:
    gen_tokens = _normalise(generated)
    gold_tokens = _normalise(gold)
    exact = 1.0 if gen_tokens == gold_tokens else 0.0
    gold_digits = [t for t in gold_tokens if t.isdigit() or t == "stop"]
    gen_digits = [t for t in gen_tokens if t.isdigit() or t == "stop"]
    digit_match = 1.0 if gold_digits and gen_digits[: len(gold_digits)] == gold_digits else 0.0
    if gold_tokens:
        hits = 0
        cursor = 0
        for token in gen_tokens:
            if cursor < len(gold_tokens) and token == gold_tokens[cursor]:
                hits += 1
                cursor += 1
        coverage = hits / len(gold_tokens)
    else:
        coverage = 0.0
    return {"exact": exact, "digit_match": digit_match, "step_coverage": coverage}


def run_freegen(
    cfg: dict,
    *,
    artifact_path: Path,
    out_dir: Path,
    cluster_id: int,
    split_override: dict[str, list] | None = None,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "freegen.json"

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
    emit("freegen_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("freegen_model_load_done")

    bases = load_direction_bases(
        Path(str(cfg.get("direction_bases") or (Path(artifact_path).parent / "direction_bases.pt")))
    )
    max_length = int(cfg.get("max_length") or 128)
    max_new = int(cfg.get("max_new_tokens") or 16)

    if split_override:
        discovery_pairs = list(split_override.get("discovery_pairs") or [])
        held_pairs = list(split_override.get("held_pairs") or [])
    else:
        data_cfg = dict(cfg.get("data") or {})
        held_cfg = dict(cfg.get("held_out") or {})
        base_seed = int(cfg.get("seed") or 0)
        _, discovery_pairs = _build_split(
            tokenizer,
            seed=int(data_cfg.get("seed_offset") or (base_seed + 1)),
            counts=_data_counts(cfg, "data"),
            max_length=max_length,
            pools=("discovery",),
        )
        _, held_pairs = _build_split(
            tokenizer,
            seed=int(held_cfg.get("seed_offset") or (base_seed + 1)),
            counts=_data_counts(cfg, "held_out"),
            max_length=max_length,
            pools=("held_out_eval",),
        )

    from tardigrad.circuits.label_free import _example_bucket

    dominant = str(cluster.get("post_hoc_dominant_label") or "")
    picked = []
    for example, batch in held_pairs:
        bucket = _example_bucket(example, batch, tokenizer=tokenizer, max_length=max_length)
        if dominant and bucket.startswith("step:") and bucket.split(":", 1)[-1] == dominant:
            picked.append((example, batch))
    if not picked:
        picked = list(held_pairs)
    limit_items = int(cfg.get("max_items") or 0)
    if limit_items > 0:
        picked = picked[:limit_items]
    if not picked:
        raise ValueError("no held-out episodes for free generation")
    emit("freegen_data_ready", n_episodes=len(picked))

    discovery_items = [batch for _, batch in discovery_pairs]
    means = fine_unit_means(model, discovery_items, units, bases)
    clean_totals: dict[str, torch.Tensor] = {}
    for item in discovery_items:
        acts = capture_fine_activations(model, item.input_ids, units, bases)
        for name, value in acts.items():
            clean_totals[name] = clean_totals.get(name, torch.zeros((), device=value.device)) + value.float().mean()
    clean_mean = {name: total / max(1, len(discovery_items)) for name, total in clean_totals.items()}
    emit("freegen_anchors_ready", n_units=len(means))

    alphas = [float(a) for a in (cfg.get("alphas") or [1.0, 1.25, 1.5])]
    was = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        for alpha in alphas:
            patches = {}
            for name, anchor in means.items():
                if name not in clean_mean:
                    continue
                anchor_value = anchor.to(dtype=torch.float32)
                patches[name] = (
                    anchor_value + alpha * (clean_mean[name].float() - anchor_value)
                ).to(dtype=dtype)
            scores: list[dict[str, float]] = []
            samples: list[dict[str, str]] = []
            for example, _ in picked:
                encoded = tokenizer(example.prompt, add_special_tokens=False)["input_ids"]
                if not encoded:
                    encoded = [int(tokenizer.eos_token_id or 0)]
                prompt_ids = torch.tensor([encoded], dtype=torch.long, device=device)
                context = patch_fine_units(model, patches, units, bases) if patches else None
                if context is None:
                    with torch.no_grad():
                        generated = model.generate(
                            prompt_ids, max_new_tokens=max_new, do_sample=False,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        )
                else:
                    with torch.no_grad(), context:
                        generated = model.generate(
                            prompt_ids, max_new_tokens=max_new, do_sample=False,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        )
                text = tokenizer.decode(generated[0][prompt_ids.shape[1]:], skip_special_tokens=True)
                gold = join_targets(steps_from_meta(example.meta))
                scores.append(_score(text, gold))
                if len(samples) < 3:
                    samples.append({"prompt": example.prompt, "gold": gold, "generated": text})
            row = {
                "alpha": alpha,
                "n": len(scores),
                "exact": bootstrap_ci([s["exact"] for s in scores], seed=301),
                "digit_match": bootstrap_ci([s["digit_match"] for s in scores], seed=302),
                "step_coverage": bootstrap_ci([s["step_coverage"] for s in scores], seed=303),
                "samples": samples,
            }
            model.eval()
            with torch.no_grad(), patch_fine_units(model, patches, units, bases):
                row["guard"] = guard_metrics(
                    model, tokenizer, cfg, LedgerProxy(), max_length=max_length, device=device
                )
            rows.append(row)
            emit("freegen_alpha_done", alpha=alpha,
                 exact=round(float(row["exact"]["mean"]), 3),
                 digit=round(float(row["digit_match"]["mean"]), 3))
    finally:
        model.train(was)

    best = max(rows, key=lambda r: float(r["digit_match"]["mean"]))
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artifact": str(artifact_path),
        "cluster_id": int(cluster_id),
        "model": model_name,
        "n_units": len(units),
        "max_new_tokens": max_new,
        "alphas": alphas,
        "rows": rows,
        "best_alpha": best["alpha"],
        "best_digit_match": float(best["digit_match"]["mean"]),
        "config": cfg,
    }
    _write_json(path, payload)
    emit("freegen_done", best_alpha=best["alpha"])
    return payload


class LedgerProxy:
    """Minimal ledger stand-in: the guard only needs note_forward counts."""

    def __init__(self) -> None:
        self._ledger = PassLedger()

    def note_forward(self, tokens: int) -> None:
        self._ledger.note_forward(int(tokens))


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

    payload = run_freegen(
        cfg, artifact_path=args.artifact, out_dir=args.out_dir,
        cluster_id=int(args.cluster_id), progress=progress,
    )
    print(json.dumps({"best_alpha": payload["best_alpha"],
                      "best_digit_match": payload["best_digit_match"]}, indent=2))


if __name__ == "__main__":
    main()
