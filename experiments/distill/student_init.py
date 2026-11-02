#!/usr/bin/env python3
"""Resolve student checkpoints for the ``init`` axis (base / prune / lowrank)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any


DEFAULT_SOURCE = "HuggingFaceTB/SmolLM2-360M"
DEFAULT_TARGET_NAME = "HuggingFaceTB/SmolLM2-135M"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", choices=["base", "prune", "lowrank"], default="base")
    ap.add_argument("--base-model", default=DEFAULT_TARGET_NAME)
    ap.add_argument("--source-model", default=DEFAULT_SOURCE)
    ap.add_argument("--target-params", type=int, default=135_000_000)
    ap.add_argument("--calibration-jsonl", type=Path, default=None)
    ap.add_argument("--calibration-limit", type=int, default=32)
    ap.add_argument("--lowrank-rank", type=int, default=64)
    ap.add_argument("--cache-dir", type=Path, default=Path("experiments/distill/cache/students"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trust-remote-code", action="store_true")
    return ap.parse_args(argv)


def config_fingerprint(student_cfg: dict, base_model: str) -> str:
    payload = {
        "init": student_cfg.get("init", "base"),
        "base_model": base_model,
        "source_model": student_cfg.get("source_model", DEFAULT_SOURCE),
        "target_params": int(student_cfg.get("target_params", 135_000_000)),
        "lowrank_rank": int(student_cfg.get("lowrank_rank", 64)),
        "calibration_limit": int(student_cfg.get("calibration_limit", 32)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def load_calibration_texts(path: Path | None, limit: int) -> list[str]:
    texts: list[str] = []
    if path and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(str(row.get("prompt", "")) + "\n" + str(row.get("response", "")))
            if len(texts) >= limit:
                break
    if not texts:
        texts = ["Copy: a b c\na b c", "Add: 2 + 2\n4", "Reverse: abc\ncba"]
    return texts[:limit]


def score_layers(model, tokenizer, texts: list[str], max_length: int = 128) -> list[float]:
    import torch

    model.eval()
    n_layers = int(getattr(model.config, "num_hidden_layers", 0))
    scores = [0.0] * n_layers
    device = next(model.parameters()).device
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            for i, h in enumerate(out.hidden_states[1:]):
                if i < n_layers:
                    scores[i] += float(h.abs().mean().item())
    return scores


def importance_indices(scores, keep: int) -> list[int]:
    """Indices of the largest scores, returned in ascending order for slicing."""
    ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    return sorted(ranked[: max(1, min(keep, len(scores)))])


def slice_tensor(t, target_dim: int, dim: int = 0):
    import torch

    if t.shape[dim] <= target_dim:
        return t
    sl = [slice(None)] * t.dim()
    sl[dim] = slice(0, target_dim)
    return t[tuple(sl)]


def fit_tensor_to(src, dst):
    import torch

    if src.shape == dst.shape:
        return src
    out = dst.clone()
    slices = tuple(slice(0, min(int(s), int(d))) for s, d in zip(src.shape, dst.shape))
    out[slices] = src[slices]
    return out


def copy_block_weights(src_sd: dict, dst_sd: dict, src_prefix: str, dst_prefix: str, target_hidden: int) -> None:
    for key, val in src_sd.items():
        if not key.startswith(src_prefix):
            continue
        dst_key = dst_prefix + key[len(src_prefix) :]
        if dst_key not in dst_sd:
            continue
        dst_sd[dst_key].copy_(fit_tensor_to(val, dst_sd[dst_key]))


def build_pruned_model(source_name: str, target_name: str, texts: list[str], trust_remote_code: bool):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    target_cfg = AutoConfig.from_pretrained(target_name, trust_remote_code=trust_remote_code)
    source = AutoModelForCausalLM.from_pretrained(
        source_name,
        torch_dtype=torch.float32,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(source_name, trust_remote_code=trust_remote_code)
    scores = score_layers(source, tokenizer, texts)
    n_keep = int(target_cfg.num_hidden_layers)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep = sorted(ranked[:n_keep])

    target = AutoModelForCausalLM.from_config(target_cfg, trust_remote_code=trust_remote_code)
    src_sd = source.state_dict()
    dst_sd = target.state_dict()
    th = int(target_cfg.hidden_size)
    sh = int(source.config.hidden_size)

    if "model.embed_tokens.weight" in src_sd and "model.embed_tokens.weight" in dst_sd:
        dst_sd["model.embed_tokens.weight"].copy_(
            fit_tensor_to(src_sd["model.embed_tokens.weight"], dst_sd["model.embed_tokens.weight"])
        )
    if "lm_head.weight" in src_sd and "lm_head.weight" in dst_sd:
        dst_sd["lm_head.weight"].copy_(fit_tensor_to(src_sd["lm_head.weight"], dst_sd["lm_head.weight"]))

    for ti, si in enumerate(keep):
        copy_block_weights(src_sd, dst_sd, f"model.layers.{si}.", f"model.layers.{ti}.", th)

    target.load_state_dict(dst_sd, strict=False)
    meta = {
        "init": "prune",
        "source_model": source_name,
        "target_config": target_name,
        "layers_kept": keep,
        "source_hidden": sh,
        "target_hidden": th,
        "calibration_samples": len(texts),
    }
    return target, tokenizer, meta


def apply_lowrank_to_mlp(state_dict: dict, prefix: str, rank: int, target_hidden: int) -> dict:
    import torch

    out = dict(state_dict)
    for in_key in list(state_dict.keys()):
        if not in_key.startswith(prefix) or "mlp" not in in_key or not in_key.endswith(".weight"):
            continue
        if "gate" in in_key or "up" in in_key or "down" in in_key or "fc" in in_key or "c_fc" in in_key or "c_proj" in in_key:
            w = slice_tensor(state_dict[in_key], target_hidden, dim=0)
            w = slice_tensor(w, target_hidden, dim=1)
            if min(w.shape) <= rank:
                out[in_key] = w
                continue
            u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
            r = min(rank, s.shape[0])
            approx = (u[:, :r] * s[:r]) @ vh[:r, :]
            out[in_key] = approx.to(w.dtype)
    return out


def build_lowrank_model(source_name: str, target_name: str, texts: list[str], rank: int, trust_remote_code: bool):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    target_cfg = AutoConfig.from_pretrained(target_name, trust_remote_code=trust_remote_code)
    source = AutoModelForCausalLM.from_pretrained(
        source_name,
        torch_dtype=torch.float32,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(source_name, trust_remote_code=trust_remote_code)
    _ = score_layers(source, tokenizer, texts)  # calibration pass for accounting
    target = AutoModelForCausalLM.from_config(target_cfg, trust_remote_code=trust_remote_code)
    th = int(target_cfg.hidden_size)
    sd = apply_lowrank_to_mlp(source.state_dict(), "model.layers.", rank, th)
    # Width-align all tensors onto target config.
    aligned = {}
    for key, val in target.state_dict().items():
        if key not in sd:
            aligned[key] = val
            continue
        src = sd[key]
        if src.shape == val.shape:
            aligned[key] = src
        else:
            aligned[key] = fit_tensor_to(src, val)
    target.load_state_dict(aligned, strict=False)
    meta = {
        "init": "lowrank",
        "source_model": source_name,
        "target_config": target_name,
        "lowrank_rank": rank,
        "calibration_samples": len(texts),
    }
    return target, tokenizer, meta


def estimate_init_budget_tokens(texts: list[str], source_params: int, passes: int = 2) -> int:
    """Rough token budget charged against the screen cap for init work."""
    text_tokens = sum(max(1, len(t.split())) for t in texts)
    # Charge calibration forwards plus a fixed fraction of a short recovery train.
    return int(text_tokens * passes + source_params / 500_000)


def resolve_student_init(
    *,
    base_model: str,
    student_cfg: dict | None,
    cache_dir: Path,
    calibration_jsonl: Path | None = None,
    dry_run: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Return (hf_path_or_id, meta).  ``meta['path']`` set when a local checkpoint is built."""
    student_cfg = dict(student_cfg or {})
    init_mode = str(student_cfg.get("init", "base")).lower()
    if init_mode == "base":
        return base_model, {"init": "base", "path": base_model, "student_params": None, "init_budget_tokens": 0}

    source_model = str(student_cfg.get("source_model", DEFAULT_SOURCE))
    target_name = str(student_cfg.get("target_config", base_model))
    cal_limit = int(student_cfg.get("calibration_limit", 32))
    rank = int(student_cfg.get("lowrank_rank", 64))
    fp = config_fingerprint(student_cfg, base_model)
    out_dir = cache_dir / f"{init_mode}-{fp}"
    meta_path = out_dir / "init_meta.json"

    if meta_path.exists() and (out_dir / "config.json").exists():
        meta = json.loads(meta_path.read_text())
        return str(out_dir), meta

    if dry_run:
        return str(out_dir), {
            "init": init_mode,
            "path": str(out_dir),
            "student_params": int(student_cfg.get("target_params", 135_000_000)),
            "init_budget_tokens": estimate_init_budget_tokens(["dry-run"], 360_000_000),
            "dry_run": True,
        }

    texts = load_calibration_texts(calibration_jsonl, cal_limit)
    t0 = time.perf_counter()
    trust = bool(student_cfg.get("trust_remote_code", False))
    if init_mode == "prune":
        model, tokenizer, meta = build_pruned_model(source_model, target_name, texts, trust)
    elif init_mode == "lowrank":
        model, tokenizer, meta = build_lowrank_model(source_model, target_name, texts, rank, trust)
    else:
        raise SystemExit(f"unknown init mode: {init_mode}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    params = count_parameters(model)
    wall = time.perf_counter() - t0

    try:
        from transformers import AutoModelForCausalLM

        src_n = count_parameters(AutoModelForCausalLM.from_pretrained(source_model, trust_remote_code=trust))
    except Exception:
        src_n = 360_000_000

    meta.update(
        {
            "path": str(out_dir),
            "student_params": params,
            "source_params": src_n,
            "init_wall_seconds": wall,
            "init_budget_tokens": estimate_init_budget_tokens(texts, src_n, passes=2 if init_mode == "prune" else 3),
            "target_params_requested": int(student_cfg.get("target_params", 135_000_000)),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return str(out_dir), meta


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    student_cfg = {
        "init": args.init,
        "source_model": args.source_model,
        "target_params": args.target_params,
        "lowrank_rank": args.lowrank_rank,
        "calibration_limit": args.calibration_limit,
        "trust_remote_code": args.trust_remote_code,
    }
    path, meta = resolve_student_init(
        base_model=args.base_model,
        student_cfg=student_cfg,
        cache_dir=args.cache_dir,
        calibration_jsonl=args.calibration_jsonl,
        dry_run=False,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "init_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"path": path, **meta}, indent=2))


if __name__ == "__main__":
    main()
