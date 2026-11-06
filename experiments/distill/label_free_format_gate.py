#!/usr/bin/env python3
"""What a format grammar buys: free argmax vs format-constrained argmax.

The model reaches only ~0.35 step accuracy on ``position_format`` items, and the
step target is a single token - a digit or the literal ``STOP``.  A deployment
harness can restrict that token class without knowing the answer, exactly as a
grammar or schema-constrained decoder would.  This driver measures the gain:

* ``free``        - plain argmax over the vocabulary,
* ``format``      - argmax restricted to the format token class (single digits
  and ``STOP``, derived from the tokenizer, never from the gold answer),
* ``gated``       - defer to the constrained token only when the free top-1
  leaves the format class ("the model broke format here, let the grammar
  finish the token").  This is the deployable rule; its value over ``free`` is
  the honest measure of selective offload.

Perplexity is recorded for the unconstrained model only: the constrained arm is
an inference-time mask and does not change weights.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.steps import join_targets, steps_from_meta

from experiments.distill.eval_guard import guard_metrics
from experiments.distill.label_free_cluster_recheck import (
    _build_split,
    _data_counts,
    _load_model,
    _write_json,
)


def _format_token_ids(tokenizer, stop_text: str = "STOP") -> set[int]:
    """Token ids a format grammar could allow: single digits and STOP.

    Every token of every variant is included.  Taking only the first id of
    ``STOP`` missed 27% of the format-step golds on the first run: the word is
    split, and the boundary token is its *last* piece.
    """
    allowed: set[int] = set()
    for digit in range(10):
        for text in (str(digit), f" {digit}"):
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            allowed.update(int(token) for token in ids)
    for text in (stop_text, f" {stop_text}", stop_text.lower(), f" {stop_text.lower()}"):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        allowed.update(int(token) for token in ids)
    return allowed


def _step_targets(tokenizer, example, max_length: int) -> list[tuple[list[int], int]]:
    from experiments.distill.edit_factor import _fit_pair

    steps = steps_from_meta(example.meta)
    out: list[tuple[list[int], int]] = []
    for index in range(len(steps)):
        full, _ = _fit_pair(tokenizer, example.prompt, join_targets(steps[: index + 1]), int(max_length))
        if len(full) >= 2:
            out.append((full[:-1], int(full[-1])))
    return out


def run_format_gate(
    cfg: dict,
    *,
    out_dir: Path,
    split_override: dict[str, list] | None = None,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "format_gate.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    emit("gate_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("gate_model_load_done")

    allowed = _format_token_ids(tokenizer)
    max_length = int(cfg.get("max_length") or 128)
    held_cfg = dict(cfg.get("held_out") or {})
    held_seed = int(held_cfg.get("seed_offset") or (int(cfg.get("seed") or 0) + 1))
    if split_override:
        held_pairs = list(split_override.get("held_pairs") or [])
    else:
        _, held_pairs = _build_split(
            tokenizer, seed=held_seed, counts=_data_counts(cfg, "held_out"),
            max_length=max_length, pools=("held_out_eval",),
        )
    limit = int(cfg.get("max_examples") or 0)
    if limit > 0:
        held_pairs = held_pairs[:limit]
    if not held_pairs:
        raise ValueError("no held-out episodes for the format gate")
    emit("gate_data_ready", n=len(held_pairs), n_allowed=len(allowed))

    ledger = PassLedger()
    records: list[dict[str, Any]] = []
    for example, _ in held_pairs:
        steps = steps_from_meta(example.meta)
        for index, (prefix, gold) in enumerate(_step_targets(tokenizer, example, max_length)):
            ids = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                logits = model(input_ids=ids).logits[0, -1]
                ledger.note_forward(int(ids.numel()))
                free = int(logits.argmax(dim=-1).item())
                mask = torch.full_like(logits, float("-inf"))
                for token_id in allowed:
                    if 0 <= token_id < logits.numel():
                        mask[token_id] = logits[token_id]
                constrained = int(mask.argmax(dim=-1).item())
            primitive = (
                steps[index].primitive if 0 <= index < len(steps) else "unknown"
            )
            records.append(
                {
                    "primitive": str(primitive),
                    "free": float(free == gold),
                    "format": float(constrained == gold),
                    "gated": float(constrained == gold) if free not in allowed else float(free == gold),
                    "deferred": float(free not in allowed),
                    "free_in_class": float(free in allowed),
                    "gold_in_class": float(gold in allowed),
                }
            )
    if not records:
        raise ValueError("no step targets scored")

    def summarise(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rows)}
        for arm in ("free", "format", "gated"):
            out[arm] = bootstrap_ci([row[arm] for row in rows], seed=seed)
        out["gain"] = float(out["format"]["mean"]) - float(out["free"]["mean"])
        out["gated_gain"] = float(out["gated"]["mean"]) - float(out["free"]["mean"])
        out["deferral_rate"] = float(sum(row["deferred"] for row in rows) / len(rows))
        out["free_in_class"] = float(sum(row["free_in_class"] for row in rows) / len(rows))
        out["gold_in_class"] = float(sum(row["gold_in_class"] for row in rows) / len(rows))
        return out

    by_primitive: dict[str, Any] = {}
    for primitive in sorted({row["primitive"] for row in records}):
        subset = [row for row in records if row["primitive"] == primitive]
        by_primitive[primitive] = summarise(subset, seed=hash(primitive) % 9973)

    guard = guard_metrics(model, tokenizer, cfg, ledger, max_length=max_length, device=device)
    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": cfg,
        "model": model_name,
        "n_format_tokens": len(allowed),
        "overall": summarise(records, seed=5),
        "by_primitive": by_primitive,
        "guard": guard,
    }
    _write_json(path, payload)
    emit("gate_done", gain=payload["overall"]["gain"])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    progress_path = args.out_dir / "progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, **fields: Any) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **fields}
        print(json.dumps(row), flush=True)
        with progress_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    payload = run_format_gate(cfg, out_dir=args.out_dir, progress=progress)
    print(json.dumps(payload["overall"], indent=2))


if __name__ == "__main__":
    main()
