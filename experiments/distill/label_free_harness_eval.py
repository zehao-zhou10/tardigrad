#!/usr/bin/env python3
"""Value of a format-fixing harness, measured instead of assumed.

The step metric is teacher forced: every step is scored with a *gold* prefix, so
a broken format token never propagates into later steps and the harness's value
is invisible.  Deployment is the opposite - the model generates the prefix, and
one bad format token feeds every following step.

This driver measures the difference directly, without generation:

* ``gold``        - prefix is the gold steps (the published metric),
* ``drift_format``- earlier steps of the cluster's primitive are replaced by
  their corrupted variants, everything else stays gold,
* ``drift_all``   - every earlier step is corrupted.

``harness_gain`` = accuracy(gold) - accuracy(drift_format) on the steps that
follow a format step.  It bounds what a harness that guarantees format tokens
(grammar / constrained decoding / scaffold) can recover, and it says nothing
about whether the model can reason.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from tardigrad.circuits.fine_stage_b import build_held_out_examples
from tardigrad.circuits.metrics import bootstrap_ci
from tardigrad.edit.accounting import PassLedger
from tardigrad.primitives.steps import steps_from_meta

from experiments.distill.label_free_cluster_recheck import _load_model


def _encode_pair(tokenizer, prompt: str, answer: str, max_length: int) -> tuple[list[int], int]:
    from experiments.distill.edit_factor import _fit_pair

    return _fit_pair(tokenizer, prompt, answer, int(max_length))


def _predict(model, tokenizer, prompt: str, answer: str, max_length: int, ledger) -> tuple[int, int]:
    full, _ = _encode_pair(tokenizer, prompt, answer, max_length)
    if len(full) < 2:
        return -1, -1
    device = next(model.parameters()).device
    input_ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
    gold = int(full[-1])
    with torch.no_grad():
        logits = model(input_ids=input_ids.unsqueeze(0)).logits[0, -1]
        if ledger is not None:
            ledger.note_forward(int(input_ids.numel()))
        pred = int(logits.argmax(dim=-1).item())
    return pred, gold


def _answer_text(steps, index: int, *, corrupt_upto: int, format_primitive: str, mode: str) -> str:
    parts: list[str] = []
    for position in range(index + 1):
        step = steps[position]
        use_corrupt = position < corrupt_upto and (
            mode == "all" or (mode == "format" and step.primitive == format_primitive)
        )
        parts.append(step.corrupt if use_corrupt else step.target)
    return " ".join(part.strip() for part in parts if part.strip())


def run_harness_eval(
    cfg: dict,
    *,
    out_dir: Path,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "harness_eval.json"

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    device = torch.device(str(cfg.get("device") or "cuda"))
    dtype = getattr(torch, str(cfg.get("dtype") or "bfloat16"), torch.bfloat16)
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    format_primitive = str(cfg.get("format_primitive") or "position_format")
    max_length = int(cfg.get("max_length") or 128)

    emit("harness_model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    emit("harness_model_load_done")

    held_cfg = dict(cfg.get("held_out") or {})
    examples = build_held_out_examples(
        seed=int(held_cfg.get("seed") or 0),
        n_discovery_per_surface=int(held_cfg.get("n_discovery_per_surface") or 4),
        n_confirmation_per_surface=int(held_cfg.get("n_confirmation_per_surface") or 2),
        n_held_out_per_surface=int(held_cfg.get("n_held_out_per_surface") or 5),
    )
    limit = int(cfg.get("max_examples") or 0)
    if limit > 0:
        examples = examples[:limit]
    emit("harness_data_ready", n_examples=len(examples))

    ledger = PassLedger()
    arms = ("gold", "drift_format", "drift_all")
    records: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        steps = steps_from_meta(example.meta)
        if len(steps) < 2:
            continue
        for step_index in range(1, len(steps)):
            row: dict[str, Any] = {
                "example": index,
                "step_index": step_index,
                "primitive": steps[step_index].primitive,
                "prefix_primitives": [s.primitive for s in steps[:step_index]],
            }
            for arm in arms:
                if arm == "gold":
                    answer = _answer_text(
                        steps, step_index, corrupt_upto=0, format_primitive=format_primitive, mode="all"
                    )
                elif arm == "drift_format":
                    answer = _answer_text(
                        steps,
                        step_index,
                        corrupt_upto=step_index,
                        format_primitive=format_primitive,
                        mode="format",
                    )
                else:
                    answer = _answer_text(
                        steps, step_index, corrupt_upto=step_index, format_primitive=format_primitive, mode="all"
                    )
                pred, gold = _predict(model, tokenizer, example.prompt, answer, max_length, ledger)
                row[arm] = float(pred == gold) if gold >= 0 else None
            records.append(row)
        if progress is not None and index % 10 == 0:
            emit("harness_progress", example=index + 1, n_examples=len(examples))

    summary: dict[str, Any] = {"n_steps": len(records), "by_primitive": {}}
    by_primitive: dict[str, dict[str, list[float]]] = {}
    for row in records:
        bucket = by_primitive.setdefault(row["primitive"], {arm: [] for arm in arms})
        for arm in arms:
            if row.get(arm) is not None:
                bucket[arm].append(float(row[arm]))
    for primitive, values in sorted(by_primitive.items()):
        entry: dict[str, Any] = {}
        for arm in arms:
            entry[arm] = bootstrap_ci(values[arm], seed=hash(primitive) % 9973 + len(arm))
        gold_mean = float(entry["gold"]["mean"])
        entry["harness_gain_format"] = gold_mean - float(entry["drift_format"]["mean"])
        entry["harness_gain_all"] = gold_mean - float(entry["drift_all"]["mean"])
        summary["by_primitive"][primitive] = entry

    overall: dict[str, Any] = {}
    for arm in arms:
        values = [float(row[arm]) for row in records if row.get(arm) is not None]
        overall[arm] = bootstrap_ci(values, seed=7 + len(arm))
    overall["harness_gain_format"] = float(overall["gold"]["mean"]) - float(
        overall["drift_format"]["mean"]
    )
    overall["harness_gain_all"] = float(overall["gold"]["mean"]) - float(
        overall["drift_all"]["mean"]
    )
    summary["overall"] = overall

    # Steps that follow a format step are where a harness pays off; steps whose
    # prefix never contained one cannot benefit and act as a control.
    downstream = [
        row
        for row in records
        if format_primitive in (row.get("prefix_primitives") or [])
        and row.get("primitive") != format_primitive
    ]
    control = [
        row
        for row in records
        if format_primitive not in (row.get("prefix_primitives") or [])
        and row.get("primitive") != format_primitive
    ]
    for name, rows in (("downstream_of_format", downstream), ("no_format_in_prefix", control)):
        entry = {"n": len(rows)}
        for arm in arms:
            values = [float(row[arm]) for row in rows if row.get(arm) is not None]
            entry[arm] = bootstrap_ci(values, seed=31 + len(arm))
        entry["harness_gain_format"] = float(entry["gold"]["mean"]) - float(
            entry["drift_format"]["mean"]
        )
        summary[name] = entry

    payload = {
        "ok": True,
        "status": "complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": cfg,
        "model": model_name,
        "format_primitive": format_primitive,
        "n_examples": len(examples),
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    emit("harness_done", n_steps=len(records))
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

    payload = run_harness_eval(cfg, out_dir=args.out_dir, progress=progress)
    print(json.dumps(payload["summary"].get("overall"), indent=2))


if __name__ == "__main__":
    main()
