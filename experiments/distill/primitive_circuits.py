#!/usr/bin/env python3
"""CPU smoke: per-primitive circuit discovery, proof battery, and Stage B arms."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _tokenizer():
    class Tok:
        eos_token_id = 1
        pad_token_id = 1

        def __call__(self, text, add_special_tokens=False, truncation=True, max_length=128):
            words = text.split()
            if not words:
                ids = [2]
            else:
                ids = [2 + (hash(word) % 120) for word in words]
            if truncation:
                ids = ids[:max_length]
            return {"input_ids": ids}

    return Tok()


def run_smoke(config: dict, out_dir: Path) -> dict:
    from tardigrad.edit.accounting import PassLedger
    from tardigrad.primitives.catalog import PRIMITIVE_IDS
    from tardigrad.primitives.discovery import discover_primitive_circuit
    from tardigrad.primitives.gpu_estimates import estimate_gpu_hours
    from tardigrad.primitives.proof import run_proof_battery
    from tardigrad.primitives.report import write_primitive_proof_report
    from tardigrad.primitives.stage_b import run_stage_b_arms
    from tardigrad.primitives.suites import build_primitive_suite, suite_summary
    from tardigrad.primitives.tokenize import examples_to_batches, tokenize_primitive_example

    smoke_cfg = dict(config.get("primitives") or {})
    primitive_ids = list(smoke_cfg.get("ids") or PRIMITIVE_IDS)
    n_train = int(smoke_cfg.get("n_train_per_surface") or 1)
    n_val = int(smoke_cfg.get("n_val_per_surface") or 1)
    max_length = int(smoke_cfg.get("max_length") or 64)
    circuit_size = int(smoke_cfg.get("circuit_size") or 3)
    mask_steps = int(smoke_cfg.get("mask_steps") or 3)
    stage_steps = int(smoke_cfg.get("stage_b_steps") or 4)
    seed = int(smoke_cfg.get("seed") or 0)

    model = _tiny_model()
    tokenizer = _tokenizer()
    device = torch.device(str(smoke_cfg.get("device") or "cpu"))
    model.to(device)
    ledger = PassLedger()

    from tardigrad.primitives.step_metrics import baseline_table, measure_primitive_step_accuracy

    step_table = baseline_table(
        model,
        tokenizer,
        max_length=max_length,
        n_train_per_surface=n_train,
        n_val_per_surface=n_val,
        seed=seed,
    )
    step_by_primitive: dict[str, dict] = {}

    started = time.perf_counter()
    reports: dict[str, dict] = {}
    peer_names: dict[str, list[str]] = {}
    suite_sizes: dict[str, dict] = {}

    for primitive_id in primitive_ids:
        examples = build_primitive_suite(
            primitive_id,
            n_train_per_surface=n_train,
            n_val_per_surface=n_val,
            seed=seed,
        )
        suite_sizes[primitive_id] = suite_summary(examples)
        batches = examples_to_batches(
            tokenizer, examples, max_length=max_length, focus_primitive=primitive_id
        )
        step_by_primitive[primitive_id] = measure_primitive_step_accuracy(
            model,
            tokenizer,
            examples,
            primitive_id=primitive_id,
            max_length=max_length,
            split="val",
        )
        discover_cfg = {
            "primitive_id": primitive_id,
            "circuit_size": circuit_size,
            "structure_modes": list(smoke_cfg.get("structure_modes") or ["components", "mask", "subspace"]),
            "mask_steps": mask_steps,
            "subspace_rank": int(smoke_cfg.get("subspace_rank") or 2),
            "unit_kinds": ["head", "mlp"],
            "seed": seed,
        }
        discovery = discover_primitive_circuit(
            model,
            examples,
            batches,
            ledger,
            discover_cfg,
            tokenizer=tokenizer,
            max_length=max_length,
        )
        from tardigrad.circuits.structures import parse_structure
        from tardigrad.primitives.proof import _structure_names

        structure = parse_structure(discovery)
        peer_names[primitive_id] = _structure_names(structure)
        peers = {k: v for k, v in peer_names.items() if k != primitive_id}
        proof = run_proof_battery(
            model,
            discovery,
            batches,
            ledger,
            seed=seed,
            peer_circuit_names=peers,
            tokenizer=tokenizer,
            examples=examples,
            max_length=max_length,
            focus_primitive=primitive_id,
        )
        skill_batches = [
            {
                "input_ids": row.input_ids.to(device),
                "labels": _labels_from_batch(row, max_length),
            }
            for skill, rows in batches.items()
            if skill != "prim_off_target"
            for row in rows
            if row.split == "train"
        ][:6]
        general_batches = skill_batches[:2]
        stage_b = run_stage_b_arms(
            model,
            discovery,
            skill_batches,
            general_batches,
            ledger,
            steps=stage_steps,
            lr=0.05,
            seed=seed,
            score_fn=None,
        )
        proof["causal_swap"] = {
            "stage_b_arms": list(stage_b.get("arms", {}).keys()),
            "note": "causal swap scored via Stage B reset+train vs train-only arms",
        }
        payload = {
            "primitive_id": primitive_id,
            "suite": suite_sizes[primitive_id],
            "step_accuracy": {
                "table": step_table,
                "by_primitive": step_by_primitive,
                "focus": step_by_primitive.get(primitive_id),
            },
            "discovery": discovery,
            "proof": proof,
            "stage_b": stage_b,
        }
        prim_dir = out_dir / primitive_id
        write_primitive_proof_report(prim_dir, payload)
        reports[primitive_id] = {"proof_dir": str(prim_dir), "structure": discovery.get("structure")}

    wall = time.perf_counter() - started
    summary = {
        "primitives": primitive_ids,
        "suite_sizes": suite_sizes,
        "step_accuracy_table": step_table,
        "step_accuracy_by_primitive": step_by_primitive,
        "reports": reports,
        "compute": ledger.to_record(model.num_parameters(), objective="primitive_smoke", wall_seconds=wall, gpu=False),
        "gpu_estimates": estimate_gpu_hours(n_seeds_stage_b=int(smoke_cfg.get("stage_b_seeds") or 2)),
        "wall_seconds": wall,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _labels_from_batch(batch, max_length: int):
    ids = batch.input_ids.tolist()
    start = int(batch.score_start or batch.prompt_len)
    labels = [-100] * len(ids)
    for index in range(start, len(ids)):
        labels[index] = ids[index]
    return torch.tensor(labels[:max_length], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    summary = run_smoke(config, args.out_dir)
    print(json.dumps({"primitives": summary["primitives"], "wall_seconds": summary["wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
