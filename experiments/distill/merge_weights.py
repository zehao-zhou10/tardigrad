#!/usr/bin/env python3
"""Merge HF causal-LM checkpoints (linear, TIES, task arithmetic)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def load_state(path: Path) -> dict:
    import torch
    from safetensors.torch import load_file

    st = path / "model.safetensors"
    if st.exists():
        return {k: v.cpu() for k, v in load_file(str(st)).items()}
    bin_path = path / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"no weights in {path}")


def save_merged(model_dir: Path, state: dict, tokenizer_path: Path, out: Path) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    model.load_state_dict(state, strict=False)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tok.save_pretrained(out)


def linear_merge(states: list[dict], weights: Sequence[float]) -> dict:
    import torch

    if len(states) != len(weights):
        raise ValueError("weights length must match checkpoints")
    total_w = sum(float(w) for w in weights) or 1.0
    keys = states[0].keys()
    out = {}
    for key in keys:
        acc = None
        for sd, w in zip(states, weights):
            t = sd[key].float() * (float(w) / total_w)
            acc = t if acc is None else acc + t
        out[key] = acc.to(states[0][key].dtype)
    return out


def ties_merge(states: list[dict], weights: Sequence[float], reset_threshold: float = 0.1) -> dict:
    """Trim-then-merge (TIES-style): drop small deltas from the first checkpoint, then average."""
    import torch

    base = states[0]
    deltas = []
    for sd in states[1:]:
        delta = {k: (sd[k].float() - base[k].float()) for k in base}
        for k, v in delta.items():
            mask = v.abs() >= reset_threshold
            delta[k] = v * mask
        deltas.append(delta)
    merged = {k: base[k].float().clone() for k in base}
    # Convex mix: result = base + sum_i (w_i / sum_w) * trimmed(other_i - base).
    # The base weight stays in the denominator. Dropping it adds each delta in full.
    total = sum(float(w) for w in weights) or 1.0
    ws = [float(w) for w in list(weights)[1:]] or [1.0]
    for delta, w in zip(deltas, ws):
        for k in merged:
            merged[k] = merged[k] + delta[k] * (float(w) / total)
    return {k: v.to(base[k].dtype) for k, v in merged.items()}


def task_arithmetic_merge(base: dict, finetuned: list[dict], scalings: Sequence[float]) -> dict:
    import torch

    out = {k: base[k].float().clone() for k in base}
    for sd, alpha in zip(finetuned, scalings):
        for k in out:
            out[k] = out[k] + alpha * (sd[k].float() - base[k].float())
    return {k: v.to(base[k].dtype) for k, v in out.items()}


def merge_checkpoints(
    checkpoint_dirs: Sequence[Path],
    strategy: str,
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
    reset_threshold: float = 0.1,
    task_arithmetic_base: Path | None = None,
    scalings: Sequence[float] | None = None,
) -> dict:
    if not checkpoint_dirs:
        raise ValueError("need at least one checkpoint")
    states = [load_state(p) for p in checkpoint_dirs]
    weights = weights or [1.0 / len(states)] * len(states)
    strategy = strategy.lower()
    if strategy == "linear":
        merged = linear_merge(states, weights)
    elif strategy == "ties":
        merged = ties_merge(states, weights, reset_threshold=reset_threshold)
    elif strategy == "task_arithmetic":
        base_path = Path(checkpoint_dirs[0] if task_arithmetic_base is None else task_arithmetic_base)
        base_state = load_state(base_path)
        # The base checkpoint is the origin. It is not also a task vector.
        fts = [state for path, state in zip(checkpoint_dirs, states) if Path(path) != base_path]
        if not fts:
            fts = states[1:] or states
        alphas = list(scalings if scalings is not None else (list(weights)[1:] or [0.5]))
        if len(alphas) < len(fts):
            alphas = alphas + [alphas[-1]] * (len(fts) - len(alphas))
        merged = task_arithmetic_merge(base_state, fts, alphas[: len(fts)])
    else:
        raise ValueError(f"unknown merge strategy: {strategy}")

    save_merged(checkpoint_dirs[0], merged, checkpoint_dirs[0], out_dir)
    return {
        "strategy": strategy,
        "sources": [str(p) for p in checkpoint_dirs],
        "weights": list(weights),
        "out": str(out_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--strategy", choices=["linear", "ties", "task_arithmetic"], default="linear")
    ap.add_argument("--weights", default="")
    ap.add_argument("--reset-threshold", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    weights = [float(x) for x in args.weights.split(",") if x.strip()] or None
    meta = merge_checkpoints(
        args.checkpoints,
        args.strategy,
        args.out,
        weights=weights,
        reset_threshold=args.reset_threshold,
    )
    (args.out / "merge_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
