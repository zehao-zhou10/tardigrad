#!/usr/bin/env python3
"""Label-free Stage B for a discovered fine-unit cluster.

The driver never uses the cluster's post-hoc primitive label for training:
every tagged step type is optimised with ordinary next-token LM loss.  Arms
are (a) circuit reset+train, (b) kind-matched random reset+train, (c) circuit
train-only, (d) random train-only (data control), plus cheap base and
reset-without-training evaluations.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml

from tardigrad.circuits.fine_stage_b import (  # noqa: E402
    STAGE_B_TRAIN_POOL,
    STAGE_B_VAL_POOL,
    build_fine_target_set,
    build_held_out_examples,
    build_stage_b_examples,
    draw_matched_random_units,
    filter_pool,
    load_direction_bases,
    paired_bootstrap,
    parity_check,
    tokenize_stage_b_rows,
    train_fine_target_set,
    units_from_names,
)
from tardigrad.circuits.metrics import bootstrap_ci, bootstrap_ci_clustered
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import restore_state, snapshot_state
from tardigrad.primitives.step_metrics import (
    all_step_token_targets,
    teacher_forced_step_correct,
)
from tardigrad.primitives.steps import steps_from_meta


ARMS = (
    "circuit_reset_train",
    "random_reset_train",
    "circuit_train_only",
    "data_control",
)
# --------------------------------------------------------------------- config


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict:
    payload = yaml.safe_load(Path(path).read_text()) or {}
    base_path = payload.pop("base_config", None)
    if base_path:
        candidate = Path(str(base_path))
        if not candidate.is_absolute():
            candidate = Path(path).parent / candidate
        payload = _deep_merge(load_config(candidate), payload)
    return payload


SMOKE_OVERRIDES = {
    "model": "tiny",
    "device": "cpu",
    "train_dtype": "float32",
    "max_length": 48,
    "seeds": [0],
    "train": {
        "steps": 4,
        "lr": 0.0003,
        "batch_size": 2,
        "eval_every": 2,
        "early_stop_patience": 1,
        "weight_decay": 0.0,
    },
    "data": {
        "n_train_per_surface": 2,
        "n_val_per_surface": 1,
        "n_off_target_train": 0,
        "n_off_target_val": 0,
        "reasoning_n_train": 0,
        "reasoning_n_val": 0,
    },
    "held_out": {
        "n_discovery_per_surface": 1,
        "n_confirmation_per_surface": 0,
        "n_held_out_per_surface": 1,
    },
    "reasoning_eval": {"n_val": 0},
    "eval": {
        "skills": [],
        "max_held_out_items": 4,
        "max_reasoning_items": 4,
        "n_facts": 0,
        "n_arc": 0,
        "n_ifeval": 0,
        "n_ppl": 0,
        "max_new": 2,
    },
    "recheck": {"enabled": False},
    "synthetic_probe": True,
    "cluster_id": 0,
}


def _synthetic_probe_and_bases(model, cfg: dict):
    """Self-contained tiny probe for CPU smokes (matches the model's shapes)."""
    from tardigrad.circuits.fine_units import DirectionBasis, site_key
    from tardigrad.circuits.units import CircuitUnit
    from tardigrad.edit.components import model_dims

    dims = model_dims(model)
    rank = max(1, min(int(cfg.get("direction_rank") or 2), int(dims.hidden)))
    generator = torch.Generator(device="cpu").manual_seed(int(cfg.get("seed") or 0))
    bases = {}
    for layer in range(dims.n_layers):
        for kind in ("mlp_direction", "head_direction"):
            sites = (
                [site_key(kind, layer)]
                if kind == "mlp_direction"
                else [site_key(kind, layer, head) for head in range(dims.n_heads)]
            )
            for key in sites:
                matrix = torch.randn(int(dims.hidden), rank, generator=generator)
                q, _ = torch.linalg.qr(matrix)
                basis = DirectionBasis(
                    key=key,
                    kind=kind,
                    layer=int(layer),
                    head=0 if kind == "head_direction" else None,
                    directions=q.transpose(0, 1).contiguous(),
                    n_samples=2,
                )
                bases[key] = basis
    units = []
    for layer in range(dims.n_layers):
        units.append(CircuitUnit("mlp_neuron", layer, index=(layer * 3 + 1) % dims.intermediate))
        units.append(CircuitUnit("mlp_direction", layer, index=0))
        units.append(CircuitUnit("head_direction", layer, head=0, index=0))
    kinds = {}
    for unit in units:
        kinds[unit.kind] = kinds.get(unit.kind, 0) + 1
    probe = {
        "clusters": [
            {
                "cluster_id": 0,
                "proved_units": [unit.name for unit in units],
                "proved_kind_mix": kinds,
                "proved_layer_span": [0, dims.n_layers - 1],
                "post_hoc_dominant_label": "position_format",
            }
        ],
        "generic_summary": {"names": []},
        "synthetic": True,
    }
    return probe, bases


# ---------------------------------------------------------------- tiny model


class HashTokenizer:
    """Deterministic whitespace tokenizer for CPU smokes with tiny models."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 1
        self.pad_token_id = 1

    def _id(self, word: str) -> int:
        # Stable across processes (unlike Python's salted ``hash``).
        value = sum((index + 1) * ord(char) for index, char in enumerate(str(word)))
        return 2 + (value % max(1, self.vocab_size - 2))

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=128):
        words = str(text).split()
        ids = [self._id(word) for word in words] or [self.eos_token_id]
        if truncation:
            ids = ids[: int(max_length)]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(token)) for token in ids)


def _tiny_model_and_tokenizer():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    model.eval()
    return model, HashTokenizer(vocab_size=128)


def _load_model(cfg: dict, device: torch.device):
    name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    if name in ("tiny", "tiny-llama", "random"):
        return _tiny_model_and_tokenizer()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = getattr(torch, str(cfg.get("train_dtype") or cfg.get("dtype") or "float32"))
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, trust_remote_code=True
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)


# -------------------------------------------------------------------- metrics


def _example_step_pairs(
    model,
    tokenizer,
    examples: list,
    *,
    max_length: int,
    ledger: PassLedger,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for example_index, example in enumerate(examples):
        steps = steps_from_meta(example.meta)
        episode_hits: list[float] = []
        for target in all_step_token_targets(tokenizer, example, int(max_length)):
            correct = teacher_forced_step_correct(
                model,
                tokenizer,
                example,
                target,
                ledger,
                max_length=int(max_length),
            )
            primitive = (
                steps[target.step_index].primitive
                if 0 <= int(target.step_index) < len(steps)
                else "unknown"
            )
            value = 1.0 if correct else 0.0
            records.append(
                {
                    "example": int(example_index),
                    "primitive": str(primitive),
                    "correct": value,
                }
            )
            episode_hits.append(value)
        if episode_hits:
            records.append(
                {
                    "example": int(example_index),
                    "episode": True,
                    "correct": float(all(hit > 0 for hit in episode_hits)),
                }
            )
    return records


def _step_metrics(records: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    step_rows = [row for row in records if not row.get("episode")]
    episode_rows = [row for row in records if row.get("episode")]
    step_values = [float(row["correct"]) for row in step_rows]
    episode_values = [float(row["correct"]) for row in episode_rows]
    by_type: dict[str, list[float]] = {}
    for row in step_rows:
        by_type.setdefault(str(row["primitive"]), []).append(float(row["correct"]))
    step_clusters = [int(row.get("example", index)) for index, row in enumerate(step_rows)]
    by_type_clusters: dict[str, list[int]] = {}
    for index, row in enumerate(step_rows):
        by_type_clusters.setdefault(str(row["primitive"]), []).append(int(row.get("example", index)))
    return {
        "step": step_values,
        "episode": episode_values,
        "by_type": by_type,
        "summary": {
            "step_accuracy": bootstrap_ci_clustered(
                step_values, step_clusters, seed=seed
            ),
            "episode_accuracy": bootstrap_ci(episode_values, seed=seed + 1),
            "step_accuracy_by_type": {
                kind: bootstrap_ci_clustered(
                    values, by_type_clusters.get(kind, []), seed=seed + 2 + index
                )
                for index, (kind, values) in enumerate(sorted(by_type.items()))
            },
            "n_step_tokens": len(step_values),
            "n_episodes": len(episode_values),
        },
    }


def _benchmark_examples(cfg: dict, *, forbidden: Iterable[str]) -> tuple[dict[str, list], dict[str, str]]:
    from tardigrad.edit.data import load_skill

    eval_cfg = dict(cfg.get("eval") or {})
    requested = list(eval_cfg.get("skills") or [])
    counts = {
        "facts": int(eval_cfg.get("n_facts") or 0),
        "arc": int(eval_cfg.get("n_arc") or 0),
        "ifeval": int(eval_cfg.get("n_ifeval") or 0),
        "general_ppl": int(eval_cfg.get("n_ppl") or 0),
    }
    skill_map = {"general_ppl": "general_ppl", "ppl": "general_ppl"}
    bundles: dict[str, list] = {}
    skipped: dict[str, str] = {}
    forbidden = list(forbidden)
    for skill in requested:
        canonical = skill_map.get(skill, skill)
        n = counts.get(canonical, int(eval_cfg.get("n_per_skill") or 0))
        if n <= 0:
            skipped[canonical] = "n=0"
            continue
        try:
            rows = load_skill(
                canonical,
                n_train=0,
                n_val=int(n),
                seed=int(cfg.get("seed") or 0),
                forbidden=forbidden if canonical == "facts" else None,
            )
            rows = [row for row in rows if row.split == "val"][: int(n)]
            if rows:
                bundles[canonical] = rows
            else:
                skipped[canonical] = "no val rows"
        except Exception as exc:  # datasets/network are optional for Stage B
            skipped[canonical] = f"{type(exc).__name__}: {exc}"
    return bundles, skipped


def _score_benchmarks(
    model,
    tokenizer,
    bundles: dict[str, list],
    *,
    max_new: int,
    ledger: PassLedger,
) -> dict[str, list[float]]:
    from experiments.distill.edit_factor import score_examples

    grouped: dict[str, list[float]] = {}
    for skill, rows in bundles.items():
        try:
            with torch.no_grad():
                scored = score_examples(
                    model,
                    tokenizer,
                    rows,
                    ledger,
                    int(max_new),
                )
        except Exception:
            continue
        if skill in scored:
            grouped[skill] = [float(value) for value in scored[skill]]
        elif scored:
            # Checkers choose their own skill key; keep the bundle label.
            values = next(iter(scored.values()))
            grouped[skill] = [float(value) for value in values]
    return grouped


def evaluate_model(
    model,
    tokenizer,
    *,
    held_out_examples: list,
    reasoning_examples: list,
    benchmark_bundles: dict[str, list],
    cfg: dict,
    ledger: PassLedger,
    seed: int,
    full: bool = True,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    max_length = int(cfg.get("max_length") or 128)
    eval_cfg = dict(cfg.get("eval") or {})
    max_held = int(eval_cfg.get("max_held_out_items") or 0)
    max_reasoning = int(eval_cfg.get("max_reasoning_items") or 0)
    held = held_out_examples[:max_held] if max_held > 0 else held_out_examples
    reasoning = (
        reasoning_examples[:max_reasoning]
        if max_reasoning > 0
        else reasoning_examples
    )
    was = model.training
    model.eval()
    try:
        held_records = _example_step_pairs(
            model, tokenizer, held, max_length=max_length, ledger=ledger
        )
        reasoning_records = _example_step_pairs(
            model, tokenizer, reasoning, max_length=max_length, ledger=ledger
        )
    finally:
        model.train(was)
    held_metrics = _step_metrics(held_records, seed=seed)
    reasoning_metrics = _step_metrics(reasoning_records, seed=seed + 100)
    values: dict[str, list[float]] = {
        "held_out_step": held_metrics["step"],
        "held_out_episode": held_metrics["episode"],
        "reasoning_step": reasoning_metrics["step"],
        "reasoning_episode": reasoning_metrics["episode"],
    }
    for kind, rows in held_metrics["by_type"].items():
        values[f"step:{kind}"] = rows
    summary: dict[str, Any] = {
        "held_out_reasoning": {
            "step_accuracy": held_metrics["summary"]["step_accuracy"],
            "episode_accuracy": held_metrics["summary"]["episode_accuracy"],
            "step_accuracy_by_type": held_metrics["summary"]["step_accuracy_by_type"],
            "n_step_tokens": held_metrics["summary"]["n_step_tokens"],
            "n_episodes": held_metrics["summary"]["n_episodes"],
        },
        "reasoning_eval": {
            "step_accuracy": reasoning_metrics["summary"]["step_accuracy"],
            "episode_accuracy": reasoning_metrics["summary"]["episode_accuracy"],
            "step_accuracy_by_type": reasoning_metrics["summary"]["step_accuracy_by_type"],
            "n_step_tokens": reasoning_metrics["summary"]["n_step_tokens"],
            "n_episodes": reasoning_metrics["summary"]["n_episodes"],
        },
    }
    if full and reasoning_examples:
        try:
            from experiments.distill.edit_factor import score_examples

            with torch.no_grad():
                grouped = score_examples(
                    model,
                    tokenizer,
                    reasoning,
                    ledger,
                    int(eval_cfg.get("max_new") or 8),
                )
            flat: list[float] = []
            for skill in sorted(grouped):
                flat.extend(float(value) for value in grouped[skill])
            if flat:
                values["reasoning_accuracy"] = flat
                summary["reasoning_eval"]["accuracy"] = bootstrap_ci(
                    flat, seed=seed + 150
                )
        except Exception as exc:
            summary["reasoning_eval"]["accuracy"] = {
                "mean": 0.0,
                "std": 0.0,
                "lo": 0.0,
                "hi": 0.0,
                "n": 0,
                "skipped": True,
                "reason": f"{type(exc).__name__}: {exc}",
            }
    if full and benchmark_bundles:
        benchmark_values = _score_benchmarks(
            model,
            tokenizer,
            benchmark_bundles,
            max_new=int(eval_cfg.get("max_new") or 8),
            ledger=ledger,
        )
        for skill, rows in benchmark_values.items():
            values[str(skill)] = rows
            summary.setdefault("benchmarks", {})[str(skill)] = bootstrap_ci(
                rows, seed=seed + 200 + len(summary.get("benchmarks") or {})
            )
    return summary, values


# ------------------------------------------------------------- recheck proof


def _recheck_cluster(
    model,
    tokenizer,
    *,
    cluster_units,
    random_units,
    bases,
    train_examples: list,
    held_examples: list,
    cfg: dict,
    ledger: PassLedger,
    progress=None,
) -> dict[str, Any]:
    recheck_cfg = dict(cfg.get("recheck") or {})
    if not bool(recheck_cfg.get("enabled", False)):
        return {"skipped": True, "reason": "disabled"}
    try:
        from tardigrad.circuits.fine_units import (
            fine_set_ablation_drops,
            fine_structure_sufficiency,
            fine_unit_means,
        )
        from tardigrad.circuits.patch_cache import warm_item_patch_caches
        from tardigrad.circuits.patching import baseline_units_for_model
        from experiments.distill.edit_factor import tokenize_example

        max_train = int(recheck_cfg.get("max_train_items") or 32)
        max_items = int(recheck_cfg.get("max_items") or 20)
        train_items = [
            tokenize_example(tokenizer, example, int(cfg.get("max_length") or 128))
            for example in train_examples[:max_train]
        ]
        target_items = [
            tokenize_example(tokenizer, example, int(cfg.get("max_length") or 128))
            for example in held_examples[:max_items]
        ]
        if not train_items or not target_items:
            return {"skipped": True, "reason": "no items"}
        union_units = list(cluster_units)
        seen = {unit.name for unit in union_units}
        for unit in random_units:
            if unit.name not in seen:
                union_units.append(unit)
                seen.add(unit.name)
        means = fine_unit_means(model, train_items, union_units, bases)
        component_units = baseline_units_for_model(model, ["head", "mlp"])
        caches = warm_item_patch_caches(
            model,
            target_items,
            component_units,
            ledger,
            neuron_group_size=0,
        )
        drops = fine_set_ablation_drops(
            model,
            target_items,
            [cluster_units, random_units],
            means,
            bases,
            ledger,
        )
        necessity = {
            "target_circuit": bootstrap_ci(drops[0], seed=11),
            "target_random": bootstrap_ci(drops[1], seed=12),
            "necessity_gap": bootstrap_ci(
                [a - b for a, b in zip(drops[0], drops[1], strict=False)], seed=13
            ),
        }
        sufficiency = fine_structure_sufficiency(
            model,
            target_items,
            component_units,
            cluster_units,
            [random_units],
            bases,
            caches,
            ledger,
            neuron_group_size=0,
            min_gap=float(recheck_cfg.get("min_gap") or 0.2),
            min_items=int(recheck_cfg.get("min_items") or 15),
            seed=17,
            progress=progress,
        )
        return {
            "skipped": False,
            "n_target_items": len(target_items),
            "n_train_items": len(train_items),
            "necessity": necessity,
            "sufficiency": sufficiency,
        }
    except Exception as exc:
        return {
            "skipped": True,
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# ------------------------------------------------------------------ driver


def _seed_list(cfg: dict) -> list[int]:
    seeds = cfg.get("seeds")
    if seeds is None:
        return [int(cfg.get("seed") or 0)]
    return [int(seed) for seed in seeds]


def _probe_examples(
    examples: list,
    cfg: dict,
    *,
    n: int,
    focus: str = "",
) -> list:
    """Small deterministic held-out probe set used for per-eval-step metrics.

    Prefers episodes that contain the cluster's focus primitive and keeps the
    cheapest (fewest steps) so the probe does not dominate training time.
    """
    if n <= 0 or not examples:
        return []

    def steps(example) -> list:
        return steps_from_meta(getattr(example, "meta", None) or {})

    if focus:
        matched = [e for e in examples if any(s.primitive == focus for s in steps(e))]
    else:
        matched = []
    pool = matched or list(examples)
    ordered = sorted(pool, key=lambda e: (len(steps(e)), str(getattr(e, "prompt", ""))))
    return ordered[: max(1, int(n))]


def _make_probe_fn(tokenizer, examples: list, *, max_length: int, seed: int):
    """Build the ``probe_fn`` handed to ``train_fine_target_set``."""
    if not examples:
        return None

    def probe(model) -> dict[str, Any]:
        was_training = model.training
        model.eval()
        try:
            records = _example_step_pairs(
                model,
                tokenizer,
                examples,
                max_length=int(max_length),
                ledger=None,
            )
            summary = _step_metrics(records, seed=int(seed))["summary"]
        finally:
            model.train(was_training)
        out: dict[str, Any] = {
            "step_accuracy": round(float(summary["step_accuracy"]["mean"]), 6),
            "episode_accuracy": round(float(summary["episode_accuracy"]["mean"]), 6),
            "n_step_tokens": int(summary["n_step_tokens"]),
            "n_episodes": int(summary["n_episodes"]),
        }
        for kind, ci in (summary.get("step_accuracy_by_type") or {}).items():
            out[f"by_type:{kind}"] = round(float(ci["mean"]), 6)
        return out

    return probe


def _run_training(
    model,
    target_set,
    train_rows,
    val_rows,
    cfg: dict,
    *,
    seed: int,
    progress,
    reset: bool,
    reset_seed: int,
    probe_fn=None,
) -> dict[str, Any]:
    if reset:
        target_set.reset(model, seed=reset_seed)
    train_cfg = dict(cfg.get("train") or {})
    detail = train_fine_target_set(
        model,
        target_set,
        train_rows,
        steps=int(train_cfg.get("steps") or 400),
        lr=float(train_cfg.get("lr") or 3e-4),
        batch_size=int(train_cfg.get("batch_size") or 8),
        seed=int(train_cfg.get("seed_offset") or 0) + int(seed),
        eval_every=int(train_cfg.get("eval_every") or 25),
        val_rows=val_rows,
        early_stop_patience=train_cfg.get("early_stop_patience", 8),
        weight_decay=float(train_cfg.get("weight_decay") or 0.0),
        progress=progress,
        probe_fn=probe_fn,
    )
    detail["reset"] = bool(reset)
    detail["reset_seed"] = int(reset_seed) if reset else None
    return detail


def run_stage_b(
    cfg: dict,
    out_dir: Path,
    *,
    smoke: bool = False,
    progress=None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        cfg = _deep_merge(cfg, SMOKE_OVERRIDES)
    device = torch.device(str(cfg.get("device") or "cuda"))
    seeds = _seed_list(cfg)

    def emit(stage: str, **fields: Any) -> None:
        if progress is not None:
            progress(stage, **fields)

    model, tokenizer = _load_model(cfg, device)
    probe_dir = Path(str(cfg.get("probe_dir") or ""))
    probe_path = probe_dir / "probe.json"
    model_name = str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M")
    synthetic = bool(cfg.get("synthetic_probe")) or (
        model_name in ("tiny", "tiny-llama", "random") and not probe_path.exists()
    )
    if synthetic:
        probe, bases = _synthetic_probe_and_bases(model, cfg)
        emit("stage_b_synthetic_probe", units=len(probe["clusters"][0]["proved_units"]))
    else:
        probe = json.loads(probe_path.read_text())
        bases_path = Path(str(cfg.get("direction_bases") or (probe_dir / "direction_bases.pt")))
        bases = load_direction_bases(bases_path)
    cluster_id = int(cfg.get("cluster_id") or 0)
    clusters = list(probe.get("clusters") or [])
    if cluster_id < 0 or cluster_id >= len(clusters):
        raise IndexError(f"cluster_id {cluster_id} outside probe clusters ({len(clusters)})")
    cluster = clusters[cluster_id]
    unit_source = str(cfg.get("unit_source") or "proved_units")
    unit_names = list(cluster.get(unit_source) or cluster.get("units") or [])
    if not unit_names:
        raise ValueError(f"cluster {cluster_id} has no {unit_source}")
    cluster_units = units_from_names(unit_names)
    generic_names = list((probe.get("generic_summary") or {}).get("names") or [])

    held_cfg = dict(cfg.get("held_out") or {})
    held_examples = build_held_out_examples(
        seed=int(held_cfg.get("seed") or 0),
        n_discovery_per_surface=int(held_cfg.get("n_discovery_per_surface") or 4),
        n_confirmation_per_surface=int(held_cfg.get("n_confirmation_per_surface") or 2),
        n_held_out_per_surface=int(held_cfg.get("n_held_out_per_surface") or 5),
    )
    forbidden = {str(example.prompt) for example in held_examples}
    data_cfg = dict(cfg.get("data") or {})
    stage_b_examples = build_stage_b_examples(
        seed=int(cfg.get("seed") or 0) + int(data_cfg.get("seed_offset") or 10_000),
        n_train_per_surface=int(data_cfg.get("n_train_per_surface") or 14),
        n_val_per_surface=int(data_cfg.get("n_val_per_surface") or 2),
        forbidden_prompts=forbidden,
        n_off_target_train=int(data_cfg.get("n_off_target_train") or 0),
        n_off_target_val=int(data_cfg.get("n_off_target_val") or 0),
        reasoning_n_train=int(data_cfg.get("reasoning_n_train") or 0),
        reasoning_n_val=int(data_cfg.get("reasoning_n_val") or 0),
    )
    train_examples = filter_pool(stage_b_examples, STAGE_B_TRAIN_POOL)
    val_examples = filter_pool(stage_b_examples, STAGE_B_VAL_POOL)
    if not train_examples:
        raise ValueError("stage_b_train pool is empty")
    overlap = {str(example.prompt) for example in stage_b_examples} & forbidden
    if overlap:
        raise AssertionError(f"stage_b_train overlaps held_out_eval: {sorted(overlap)[:3]}")

    max_length = int(cfg.get("max_length") or 128)
    ledger = PassLedger()
    train_rows = tokenize_stage_b_rows(
        tokenizer,
        train_examples[: int(data_cfg.get("max_train_items") or len(train_examples))],
        max_length=max_length,
    )
    val_rows = tokenize_stage_b_rows(
        tokenizer,
        val_examples[: int(data_cfg.get("max_val_items") or len(val_examples))],
        max_length=max_length,
    )
    reasoning_examples: list = []
    reasoning_cfg = dict(cfg.get("reasoning_eval") or {})
    if int(reasoning_cfg.get("n_val") or 0) > 0:
        try:
            from tardigrad.edit.data import load_skills

            loaded = load_skills(
                list(reasoning_cfg.get("skills") or ["procedural", "gsm8k", "arc"]),
                n_train=0,
                n_val=int(reasoning_cfg.get("n_val") or 0),
                seed=int(reasoning_cfg.get("seed") or 0),
            )
            reasoning_examples = [
                item for rows in loaded.values() for item in rows if item.split == "val"
            ]
        except Exception as exc:
            emit("reasoning_eval_skipped", error=f"{type(exc).__name__}: {exc}")

    benchmark_bundles: dict[str, list] = {}
    benchmark_skipped: dict[str, str] = {}
    if not smoke:
        benchmark_bundles, benchmark_skipped = _benchmark_examples(
            cfg, forbidden=forbidden
        )

    probe_cfg = dict(cfg.get("probe") or {})
    probe_examples = _probe_examples(
        held_examples,
        cfg,
        n=int(probe_cfg.get("n_examples") or 0),
        focus=str(probe_cfg.get("focus_primitive") or ""),
    )
    probe_fn = _make_probe_fn(
        tokenizer,
        probe_examples,
        max_length=max_length,
        seed=int(cfg.get("seed") or 0),
    )
    if probe_examples:
        emit("stage_b_probe_ready", n_examples=len(probe_examples))

    cluster_target = build_fine_target_set(model, cluster_units, bases)
    model_info = {
        "model": str(cfg.get("model") or "HuggingFaceTB/SmolLM2-135M"),
        "device": str(device),
        "dtype": str(cfg.get("train_dtype") or cfg.get("dtype") or "float32"),
        "n_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    base_state = snapshot_state(model)
    payload: dict[str, Any] = {
        "ok": True,
        "partial": True,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": cfg,
        "model": model_info,
        "probe_dir": str(probe_dir),
        "cluster_id": cluster_id,
        "unit_source": unit_source,
        "cluster": {
            "post_hoc_dominant_label": cluster.get("post_hoc_dominant_label"),
            "units": unit_names,
            "proved_kind_mix": cluster.get("proved_kind_mix"),
            "proved_layer_span": cluster.get("proved_layer_span"),
            "param_count": int(cluster_target.param_count),
        },
        "bases": sorted(bases),
        "data": {
            "n_train_examples": len(train_examples),
            "n_val_examples": len(val_examples),
            "n_train_rows": len(train_rows),
            "n_val_rows": len(val_rows),
            "held_out_examples": len(held_examples),
            "reasoning_examples": len(reasoning_examples),
            "benchmark_examples": {key: len(rows) for key, rows in benchmark_bundles.items()},
            "benchmark_skipped": benchmark_skipped,
            "stage_b_train_pool": STAGE_B_TRAIN_POOL,
            "overlap_with_held_out": 0,
        },
        "arm_definitions": {
            "circuit_reset_train": "reset cluster units, train only those slices",
            "random_reset_train": "reset kind-matched random units, train only those slices",
            "circuit_train_only": "train cluster units from their current weights (no reset)",
            "data_control": (
                "kind-matched random units trained without reset, same data/steps "
                "(implemented here). The older run_stage_b_arms data_control instead "
                "used shuffled-label batches on the circuit units."
            ),
            "circuit_reset_no_train": "reset cluster units, evaluate only",
            "random_reset_no_train": "reset random units, evaluate only",
        },
        "seed_runs": [],
        "random_units": {},
        "recheck": {},
        "base": None,
        "paired": {},
        "summary": {},
        "timings": {},
        "gpu_hours": 0.0,
    }
    started = time.perf_counter()
    stage_b_path = out_dir / "stage_b.json"
    _write_json(stage_b_path, payload)

    # Base and reset-without-training evaluations are seed independent for the
    # base and seed-specific for resets.
    emit("stage_b_base_eval_start")
    base_summary, base_values = evaluate_model(
        model,
        tokenizer,
        held_out_examples=held_examples,
        reasoning_examples=reasoning_examples,
        benchmark_bundles=benchmark_bundles,
        cfg=cfg,
        ledger=ledger,
        seed=0,
    )
    payload["base"] = {
        "metrics": base_summary,
        "values": base_values,
        "param_count": 0,
        "arm": "base",
    }
    emit("stage_b_base_eval_done")
    _write_json(stage_b_path, payload)

    reset_eval_seeds = {int(seed) for seed in (cfg.get("eval") or {}).get("reset_eval_seeds", [0])}
    for seed in seeds:
        rng = random.Random(int(cfg.get("seed") or 0) + 991 * (seed + 1))
        random_units = draw_matched_random_units(
            model,
            cluster_units,
            bases,
            seed=rng.randrange(0, 2**31 - 1),
            exclude=generic_names,
            direction_rank=max(
                [int(basis.directions.shape[0]) for basis in bases.values()] or [16]
            ),
            layer_window=int(cfg.get("random_layer_window") or 4),
        )
        if not random_units:
            raise RuntimeError("could not draw a kind-matched random unit set")
        random_target = build_fine_target_set(model, random_units, bases)
        parity = parity_check(model, cluster_target, random_target)
        payload.setdefault("random_units", {})[str(seed)] = {
            "units": [unit.name for unit in random_units],
            "kind_mix": random_target.kind_mix,
            "param_count": int(random_target.param_count),
            "parity": parity,
        }

        def evaluate_current(label: str, *, full: bool) -> dict[str, Any]:
            summary, values = evaluate_model(
                model,
                tokenizer,
                held_out_examples=held_examples,
                reasoning_examples=reasoning_examples,
                benchmark_bundles=benchmark_bundles if full else {},
                cfg=cfg,
                ledger=ledger,
                seed=int(seed),
                full=full,
            )
            from experiments.distill.eval_guard import guard_metrics

            entry = {"arm": label, "seed": int(seed), "metrics": summary, "values": values}
            if full:
                # Accuracy alone already misled us once: a reset arm hit 1.00
                # with perplexity 2,827. Every full evaluation carries the guard.
                entry["guard"] = guard_metrics(
                    model, tokenizer, cfg, ledger, max_length=max_length, device=device
                )
            return entry

        # (a) circuit reset + train
        restore_state(model, base_state)
        run_started = time.perf_counter()
        detail_a = _run_training(
            model,
            cluster_target,
            train_rows,
            val_rows,
            cfg,
            seed=seed,
            progress=emit,
            reset=True,
            reset_seed=int(seed),
            probe_fn=probe_fn,
        )
        metrics_a = evaluate_current("circuit_reset_train", full=True)
        metrics_a["training"] = detail_a
        metrics_a["seconds"] = round(time.perf_counter() - run_started, 3)
        payload["seed_runs"].append({"arm": "circuit_reset_train", **metrics_a})
        _write_json(stage_b_path, payload)
        emit("stage_b_arm_done", arm="circuit_reset_train", seed=seed)

        # Cheap rerun of the discovery proof on this very arm-(a) state
        # (seed 0 only; flags skipped if disabled or if the probe is unavailable).
        if seed == seeds[0] and not smoke:
            recheck = _recheck_cluster(
                model,
                tokenizer,
                cluster_units=cluster_units,
                random_units=random_units,
                bases=bases,
                train_examples=train_examples,
                held_examples=held_examples,
                cfg=cfg,
                ledger=ledger,
                progress=emit,
            )
            payload.setdefault("recheck", {})[str(seed)] = recheck
            _write_json(stage_b_path, payload)
            emit("stage_b_recheck_done", seed=seed, skipped=recheck.get("skipped"))

        # reset-without-training (cheap eval only on selected seeds)
        if seed in reset_eval_seeds:
            restore_state(model, base_state)
            cluster_target.reset(model, seed=int(seed))
            metrics_reset = evaluate_current(
                "circuit_reset_no_train", full=seed == min(reset_eval_seeds)
            )
            metrics_reset["param_count"] = int(cluster_target.param_count)
            payload["seed_runs"].append(
                {"arm": "circuit_reset_no_train", **metrics_reset}
            )
            _write_json(stage_b_path, payload)
            emit("stage_b_reset_no_train_done", arm="circuit_reset_no_train", seed=seed)

        # (b) random reset + train
        restore_state(model, base_state)
        run_started = time.perf_counter()
        detail_b = _run_training(
            model,
            random_target,
            train_rows,
            val_rows,
            cfg,
            seed=seed,
            progress=emit,
            reset=True,
            reset_seed=int(seed),
            probe_fn=probe_fn,
        )
        metrics_b = evaluate_current("random_reset_train", full=True)
        metrics_b["training"] = detail_b
        metrics_b["seconds"] = round(time.perf_counter() - run_started, 3)
        payload["seed_runs"].append({"arm": "random_reset_train", **metrics_b})
        _write_json(stage_b_path, payload)
        emit("stage_b_arm_done", arm="random_reset_train", seed=seed)

        if seed in reset_eval_seeds:
            restore_state(model, base_state)
            random_target.reset(model, seed=int(seed))
            metrics_reset = evaluate_current(
                "random_reset_no_train", full=False
            )
            metrics_reset["param_count"] = int(random_target.param_count)
            payload["seed_runs"].append(
                {"arm": "random_reset_no_train", **metrics_reset}
            )
            _write_json(stage_b_path, payload)
            emit("stage_b_reset_no_train_done", arm="random_reset_no_train", seed=seed)

        # (c) circuit train only
        restore_state(model, base_state)
        run_started = time.perf_counter()
        detail_c = _run_training(
            model,
            cluster_target,
            train_rows,
            val_rows,
            cfg,
            seed=seed,
            progress=emit,
            reset=False,
            reset_seed=int(seed),
            probe_fn=probe_fn,
        )
        metrics_c = evaluate_current("circuit_train_only", full=True)
        metrics_c["training"] = detail_c
        metrics_c["seconds"] = round(time.perf_counter() - run_started, 3)
        payload["seed_runs"].append({"arm": "circuit_train_only", **metrics_c})
        _write_json(stage_b_path, payload)
        emit("stage_b_arm_done", arm="circuit_train_only", seed=seed)

        # (d) data control: matched random units, no reset
        restore_state(model, base_state)
        run_started = time.perf_counter()
        detail_d = _run_training(
            model,
            random_target,
            train_rows,
            val_rows,
            cfg,
            seed=seed,
            progress=emit,
            reset=False,
            reset_seed=int(seed),
            probe_fn=probe_fn,
        )
        metrics_d = evaluate_current("data_control", full=True)
        metrics_d["training"] = detail_d
        metrics_d["seconds"] = round(time.perf_counter() - run_started, 3)
        payload["seed_runs"].append({"arm": "data_control", **metrics_d})
        _write_json(stage_b_path, payload)
        emit("stage_b_arm_done", arm="data_control", seed=seed)

        # Optional budget sweep (seed 0 only): how cheaply can the same slices
        # reach the task, and at which budget does fluency still hold?  Every
        # full-budget arm saturates, so the informative axis is budget.
        budgets = [int(value) for value in ((cfg.get("train") or {}).get("step_budgets") or [])]
        if budgets and seed == seeds[0]:
            for budget in sorted({b for b in budgets if b > 0}):
                for arm_name, target_set, do_reset in (
                    ("budget_circuit", cluster_target, True),
                    ("budget_random", random_target, True),
                ):
                    restore_state(model, base_state)
                    budget_cfg = copy.deepcopy(cfg)
                    budget_cfg.setdefault("train", {})["steps"] = int(budget)
                    budget_cfg["train"]["early_stop_patience"] = 0
                    budget_started = time.perf_counter()
                    detail = _run_training(
                        model,
                        target_set,
                        train_rows,
                        val_rows,
                        budget_cfg,
                        seed=int(seed),
                        progress=emit,
                        reset=do_reset,
                        reset_seed=int(seed),
                        probe_fn=probe_fn,
                    )
                    metrics = evaluate_current(arm_name, full=True)
                    metrics["budget"] = int(budget)
                    metrics["training"] = detail
                    metrics["seconds"] = round(time.perf_counter() - budget_started, 3)
                    payload.setdefault("budget_runs", []).append(metrics)
                    _write_json(stage_b_path, payload)
                    emit("stage_b_budget_done", arm=arm_name, budget=budget)

    restore_state(model, base_state)
    elapsed = time.perf_counter() - started
    payload["timings"] = {
        "seconds": round(elapsed, 3),
        "gpu_hours": round(elapsed / 3600.0, 4),
        "per_seed_run_seconds": {
            f"{run['arm']}:{run['seed']}": run.get("seconds")
            for run in payload["seed_runs"]
            if run.get("seconds") is not None
        },
    }
    payload["gpu_hours"] = round(elapsed / 3600.0, 4)
    payload.update(_summarise_runs(payload, seeds))
    payload["partial"] = False
    payload["status"] = "done"
    payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_json(stage_b_path, payload)
    return payload


# --------------------------------------------------------------- aggregation


def _run_lookup(payload: dict) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {}
    for run in payload.get("seed_runs") or []:
        found[(str(run["arm"]), int(run["seed"]))] = run
    return found


def _paired_for(
    a: dict,
    b: dict,
    *,
    seed: int,
) -> dict[str, Any]:
    a_values = a.get("values") or {}
    b_values = b.get("values") or {}
    out: dict[str, Any] = {}
    for metric in sorted(set(a_values) | set(b_values)):
        if metric not in a_values or metric not in b_values:
            out[metric] = {"skipped": True, "reason": "missing_metric"}
            continue
        out[metric] = paired_bootstrap(
            a_values[metric], b_values[metric], seed=seed
        )
    return out


def _summarise_runs(payload: dict, seeds: list[int]) -> dict[str, Any]:
    runs = _run_lookup(payload)
    base = payload.get("base") or {}
    base_values = base.get("values") or {}
    paired: dict[str, dict[str, Any]] = {}
    comparisons = {
        "circuit_reset_train-random_reset_train": ("circuit_reset_train", "random_reset_train"),
        "circuit_reset_train-circuit_train_only": ("circuit_reset_train", "circuit_train_only"),
        "circuit_reset_train-data_control": ("circuit_reset_train", "data_control"),
    }
    for label, (left, right) in comparisons.items():
        paired[label] = {}
        for seed in seeds:
            a = runs.get((left, seed))
            b = runs.get((right, seed))
            if a is None or b is None:
                paired[label][str(seed)] = {"skipped": True, "reason": "missing_run"}
            else:
                paired[label][str(seed)] = _paired_for(a, b, seed=seed + 300)
    # each arm - base
    for arm in ARMS:
        label = f"{arm}-base"
        paired[label] = {}
        for seed in seeds:
            a = runs.get((arm, seed))
            if a is None:
                paired[label][str(seed)] = {"skipped": True, "reason": "missing_run"}
                continue
            pseudo = {"values": base_values}
            paired[label][str(seed)] = _paired_for(a, pseudo, seed=seed + 400)

    def positive(label: str, metric: str) -> dict[str, Any]:
        rows = []
        for seed in seeds:
            entry = (paired.get(label) or {}).get(str(seed)) or {}
            metric_entry = entry.get(metric) or {}
            rows.append(bool(metric_entry.get("paired_positive", False)))
        return {
            "per_seed": {str(seed): rows[index] for index, seed in enumerate(seeds)},
            "all_seeds": bool(rows) and all(rows),
            "any_seed": bool(rows) and any(rows),
        }

    primary_seed = int(seeds[0]) if seeds else None

    def metric_available(label: str, metric: str) -> bool:
        for seed in seeds:
            entry = (paired.get(label) or {}).get(str(seed)) or {}
            if metric in entry and not entry[metric].get("skipped"):
                return True
        return False

    def combined(label: str) -> dict[str, Any]:
        primitive = positive(label, "held_out_step")
        reasoning_metric = "held_out_step"
        for candidate in ("reasoning_accuracy", "reasoning_step", "held_out_step"):
            if metric_available(label, candidate):
                reasoning_metric = candidate
                break
        reasoning = positive(label, reasoning_metric)
        primary = (
            bool(primitive["per_seed"].get(str(primary_seed), False))
            and bool(reasoning["per_seed"].get(str(primary_seed), False))
            if primary_seed is not None
            else False
        )
        return {
            "primitive_step_accuracy": primitive,
            "held_out_reasoning": reasoning,
            "held_out_reasoning_metric": reasoning_metric,
            "primary_seed_both": primary,
            "both_all_seeds": bool(
                primitive["all_seeds"] and reasoning["all_seeds"]
            ),
        }

    random_reset_detail = combined("circuit_reset_train-random_reset_train")
    train_only_detail = combined("circuit_reset_train-circuit_train_only")
    data_control_detail = combined("circuit_reset_train-data_control")
    summary = {
        "primary_seed": primary_seed,
        # Top-level booleans: paired CI lower bound > 0 on BOTH the primitive
        # step accuracy and the held-out reasoning metric, primary seed.
        "a_beats_random_reset": bool(random_reset_detail["primary_seed_both"]),
        "a_beats_train_only": bool(train_only_detail["primary_seed_both"]),
        "a_beats_random_reset_detail": random_reset_detail,
        "a_beats_train_only_detail": train_only_detail,
        "a_beats_data_control": data_control_detail,
        "seeds": list(seeds),
        "arms": list(ARMS),
    }
    table: dict[str, dict[str, Any]] = {}
    for (arm, seed), run in runs.items():
        training = run.get("training") or {}
        param_count = run.get("param_count")
        if param_count is None:
            param_count = training.get("param_count")
        if param_count is None and arm.startswith("circuit"):
            param_count = (payload.get("cluster") or {}).get("param_count")
        table.setdefault(arm, {})[str(seed)] = {
            "metrics": run.get("metrics"),
            "training": run.get("training"),
            "seconds": run.get("seconds"),
            "param_count": param_count,
        }
    return {"paired": paired, "summary": summary, "arms": table}


# ---------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.environ["TARDIGRAD_FORCE_EDIT"] = "1"
    os.environ.setdefault("FORCE_RERUN", "1")
    cfg = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from tardigrad.run_progress import ProgressLog

    stall = float(os.environ.get("TARDIGRAD_STALL_SECONDS") or 900)
    progress = ProgressLog(args.out_dir / "progress.jsonl", stall_seconds=stall)
    try:
        payload = run_stage_b(
            cfg,
            args.out_dir,
            smoke=args.smoke,
            progress=progress.line,
        )
        print(json.dumps(payload, indent=2, default=str))
    except Exception:
        print(traceback.format_exc(), file=sys.stderr)
        failure = {
            "ok": False,
            "partial": True,
            "status": "failed",
            "error": traceback.format_exc(),
        }
        (args.out_dir / "stage_b.json").write_text(
            json.dumps(failure, indent=2) + "\n"
        )
        sys.exit(1)
    finally:
        progress.close()


if __name__ == "__main__":
    main()
