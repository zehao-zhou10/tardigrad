#!/usr/bin/env python3
"""GPU calibration: retrieval primitive discovery -> proof -> Stage B."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml


def _load_model(name: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, trust_remote_code=True)
    model.to(device)
    model.eval()
    return model, tokenizer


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
        return {"kind": kind, "rank": sub.get("rank"), "n_layers": len(layers), "layer_span": [min(layers), max(layers)] if layers else None}
    return {"kind": kind}


def _score_fn_builder(model, tokenizer, examples, edit_by_skill, ledger, max_length, max_new, primitive_id):
    from experiments.distill.edit_factor import score_examples
    from tardigrad.primitives.catalog import PRIMITIVE_IDS
    from tardigrad.primitives.step_metrics import measure_primitive_step_accuracy

    edit_flat = [row for rows in edit_by_skill.values() for row in rows if row.split == "val"]

    def score():
        out: dict[str, list[float]] = {}
        focus = measure_primitive_step_accuracy(
            model,
            tokenizer,
            examples,
            primitive_id=primitive_id,
            max_length=max_length,
            ledger=ledger,
            split=None,
            pool="held_out_eval",
        )
        out[f"prim_{primitive_id}"] = [float(focus["per_step_accuracy"]["mean"])]
        out[f"prim_{primitive_id}_margin"] = [float(focus["per_step_margin"]["mean"])]
        for other in PRIMITIVE_IDS:
            if other == primitive_id:
                continue
            off = measure_primitive_step_accuracy(
                model,
                tokenizer,
                examples,
                primitive_id=other,
                max_length=max_length,
                ledger=ledger,
                split=None,
                pool="held_out_eval",
            )
            out[f"prim_{other}_off"] = [float(off["per_step_accuracy"]["mean"])]
        skill_scores = score_examples(model, tokenizer, edit_flat, ledger, max_new, use_chat_template=False)
        for skill, val in skill_scores.items():
            if isinstance(val, (int, float)):
                out[str(skill)] = [float(val)]
        return out

    return score


def extrapolate_retrieval_gpu_hours(
    probe_discovery_h: float,
    *,
    probe_unit_sample: int,
    full_unit_sample: int,
    probe_mask_steps: int,
    full_mask_steps: int,
    stage_b_seeds: int = 2,
) -> dict:
    full_units = full_unit_sample if full_unit_sample > 0 else 480
    unit_ratio = full_units / max(1, probe_unit_sample)
    mask_ratio = full_mask_steps / max(1, probe_mask_steps)
    discovery = probe_discovery_h * unit_ratio * (0.75 + 0.25 * mask_ratio)
    proof = discovery * 0.22
    stage_b = discovery * 0.18 * int(stage_b_seeds)
    total = discovery + proof + stage_b
    return {
        "discovery_gpu_h": discovery,
        "proof_gpu_h": proof,
        "stage_b_gpu_h": stage_b,
        "total_gpu_h": total,
    }


def _write_probe_json(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _run_phase(cfg: dict, out_dir: Path, *, probe: bool, progress) -> dict:
    from tardigrad.edit.accounting import PassLedger
    from tardigrad.edit.data import load_skills
    from tardigrad.primitives.discovery import discover_primitive_circuit
    from tardigrad.primitives.proof import run_proof_battery
    from tardigrad.primitives.retrieval_data import build_retrieval_calibration_splits, split_counts
    from tardigrad.primitives.stage_b_primitive import run_primitive_stage_b
    from tardigrad.primitives.step_metrics import measure_primitive_step_accuracy

    cal = dict(cfg.get("calibration") or {})
    device = torch.device(str(cal.get("device") or "cuda"))
    dtype_name = str(cal.get("dtype") or "bfloat16")
    dtype = getattr(torch, dtype_name)
    model_name = str(cal.get("model") or "HuggingFaceTB/SmolLM2-135M")
    max_length = int(cal.get("max_length") or 128)
    seed = int(cal.get("seed") or 0)
    seeds_stage_b = int(cal.get("stage_b_seeds") or 1)
    if os.environ.get("TARDIGRAD_STAGE_B_SEEDS"):
        seeds_stage_b = int(os.environ["TARDIGRAD_STAGE_B_SEEDS"])

    progress.line("data_build_start")
    t_data = time.perf_counter()
    data_cfg = dict(cal.get("data") or {})
    examples = build_retrieval_calibration_splits(
        seed=seed,
        n_discovery=int(data_cfg.get("n_discovery") or 50),
        n_confirmation_words=int(data_cfg.get("n_confirmation_words") or 25),
        n_confirmation_code=int(data_cfg.get("n_confirmation_code") or 25),
        n_stage_b_train=int(data_cfg.get("n_stage_b_train") or 60),
        n_held_out=int(data_cfg.get("n_held_out") or 30),
        n_off_target=int(data_cfg.get("n_off_target") or 20),
    )
    counts = split_counts(examples)
    progress.line("data_build_done", seconds=round(time.perf_counter() - t_data, 3), **counts)
    (out_dir / "split_counts.json").write_text(json.dumps(counts, indent=2) + "\n")

    progress.line("model_load_start", model=model_name)
    model, tokenizer = _load_model(model_name, device, dtype)
    progress.line("model_load_done")
    ledger = PassLedger()
    t0 = time.perf_counter()

    progress.line("baseline_start")
    baseline = measure_primitive_step_accuracy(
        model,
        tokenizer,
        examples,
        primitive_id="retrieval",
        max_length=max_length,
        ledger=ledger,
        split=None,
        pool="held_out_eval",
    )
    progress.line("baseline_done", n_step_tokens=baseline.get("n_step_tokens"))

    edit_by_skill = {}
    if not probe:
        edit_by_skill = load_skills(
            ["procedural", "gsm8k", "arc", "facts", "general_ppl"],
            n_train=8,
            n_val=8,
            seed=seed,
        )
        from experiments.distill.edit_factor import score_examples

        edit_flat = [row for rows in edit_by_skill.values() for row in rows if row.split == "val"]
        base_skill = score_examples(model, tokenizer, edit_flat, ledger, 16, use_chat_template=False)
        baseline_scores = {k: [float(v)] if isinstance(v, (int, float)) else [0.0] for k, v in base_skill.items()}
        baseline_scores["prim_retrieval"] = [float(baseline["per_step_accuracy"]["mean"])]
        higher = {k: k not in ("general_ppl", "run_on") for k in baseline_scores}
        higher["general_ppl"] = False
    else:
        baseline_scores = {}
        higher = {}

    batches = {}
    for skill, items in examples.items():
        batches[skill] = []
        for item in items:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool not in ("discovery", "stage_b_train"):
                continue
            from tardigrad.primitives.tokenize import tokenize_primitive_example

            batches[skill].append(
                tokenize_primitive_example(tokenizer, item, max_length, focus_primitive="retrieval")
            )

    discover_cfg = {
        "primitive_id": "retrieval",
        "circuit_size": int(cal.get("circuit_size") or 10),
        "structure_modes": list(cal.get("structure_modes") or ["components", "mask", "subspace"]),
        "mask_steps": int(cal.get("mask_steps") or 20),
        "subspace_rank": int(cal.get("subspace_rank") or 3),
        "unit_kinds": ["head", "mlp"],
        "unit_sample": int(cal.get("unit_sample") or 0),
        "seed": seed,
        "progress": progress.line,
        "progress_every": int(cal.get("progress_every") or 5),
    }
    if probe:
        discover_cfg["unit_sample"] = int(cal.get("probe_unit_sample") or 120)
        discover_cfg["mask_steps"] = int(cal.get("probe_mask_steps") or 12)
        discover_cfg["max_train_items"] = int(cal.get("probe_max_train_items") or 64)
        discover_cfg["structure_modes"] = list(
            cal.get("probe_structure_modes") or ["components", "mask", "subspace"]
        )

    progress.line("discovery_start", probe=probe, unit_sample=discover_cfg.get("unit_sample"))
    discovery = discover_primitive_circuit(
        model,
        examples,
        batches,
        ledger,
        discover_cfg,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    progress.line("discovery_done")
    gpu_probe = (time.perf_counter() - t0) / 3600.0
    if probe:
        extrap = extrapolate_retrieval_gpu_hours(
            gpu_probe,
            probe_unit_sample=int(discover_cfg.get("unit_sample") or 120),
            full_unit_sample=int(cal.get("unit_sample") or 0),
            probe_mask_steps=int(cal.get("probe_mask_steps") or 12),
            full_mask_steps=int(cal.get("mask_steps") or 24),
            stage_b_seeds=int(cal.get("stage_b_seeds") or 2),
        )
        seeds = 2 if extrap["total_gpu_h"] <= 4.0 else 1
        payload = {
            "ok": True,
            "probe_gpu_hours": gpu_probe,
            "discovery_keys": list(discovery.keys()),
            "structure_summary": _structure_summary(discovery.get("structure") or {}),
            "validation_score": (discovery.get("validation") or {}).get("score"),
            "split_counts": counts,
            "baseline": baseline,
            "extrapolation": extrap,
            "recommended_stage_b_seeds": seeds,
            "within_4_gpu_h": extrap["total_gpu_h"] <= 4.0,
        }
        _write_probe_json(out_dir, payload)
        return payload

    progress.line("proof_start")
    proof = run_proof_battery(
        model,
        discovery,
        batches,
        ledger,
        seed=seed,
        tokenizer=tokenizer,
        examples=examples,
        max_length=max_length,
        focus_primitive="retrieval",
    )
    progress.line("proof_done")
    winner = discovery.get("structure") or {}
    stage_results = []
    control_scores = None
    for s in range(seeds_stage_b):
        progress.line("stage_b_start", seed_index=s, n_seeds=seeds_stage_b)
        score_fn = _score_fn_builder(
            model, tokenizer, examples, edit_by_skill, ledger, max_length, 16, "retrieval"
        )
        stage = run_primitive_stage_b(
            model,
            discovery,
            examples,
            tokenizer,
            ledger,
            primitive_id="retrieval",
            max_length=max_length,
            steps=int(cal.get("stage_b_steps") or 80),
            lr=float(cal.get("stage_b_lr") or 5e-5),
            seed=seed + s * 17,
            score_fn=score_fn,
            baseline_scores=baseline_scores,
            higher_better=higher,
            control_scores=control_scores,
        )
        stage_results.append(stage)
        progress.line("stage_b_done", seed_index=s)
        if control_scores is None:
            rand = stage["arms"].get("random_reset_train", {}).get("scores")
            if rand:
                control_scores = rand

    gpu_h = (time.perf_counter() - t0) / 3600.0
    report = {
        "model": model_name,
        "split_counts": counts,
        "baseline_retrieval": baseline,
        "discovery": {
            "structure": winner,
            "structure_summary": _structure_summary(winner),
            "validation": discovery.get("validation"),
            "candidates": [
                {
                    "structure": c.get("structure"),
                    "validation": {
                        k: v
                        for k, v in (c.get("validation") or {}).items()
                        if k
                        in (
                            "faithfulness",
                            "completeness",
                            "patch_recovered_score",
                            "clean_corrupt_gap",
                            "small_clean_corrupt_gap",
                            "necessity_gap",
                        )
                    },
                }
                for c in (discovery.get("candidates") or [])[:3]
            ],
        },
        "proof": proof,
        "stage_b": stage_results,
        "gpu_hours": gpu_h,
        "stage_b_seeds": seeds_stage_b,
    }
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    os.environ["TARDIGRAD_FORCE_EDIT"] = "1"
    cfg = yaml.safe_load(args.config.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from tardigrad.run_progress import ProgressLog

    stall = float(os.environ.get("TARDIGRAD_STALL_SECONDS") or 900)
    progress = ProgressLog(args.out_dir / "progress.jsonl", stall_seconds=stall)
    try:
        if args.probe_only:
            out = _run_phase(cfg, args.out_dir, probe=True, progress=progress)
            print(json.dumps(out, indent=2, default=str))
            return
        out = _run_phase(cfg, args.out_dir, probe=False, progress=progress)
        print(json.dumps({"gpu_hours": out.get("gpu_hours"), "structure": out.get("discovery", {}).get("structure_summary")}, indent=2))
    except Exception as exc:
        if args.probe_only:
            err = {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            _write_probe_json(args.out_dir, err)
        print(traceback.format_exc(), file=sys.stderr)
        sys.exit(1)
    finally:
        progress.close()


if __name__ == "__main__":
    main()
