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
        # Bumps the cache when width alignment changes. The old cache kept a
        # leading slice and left low-rank MLP rows at random init.
        "align": "channel-v2",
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


def score_layers(model, tokenizer, texts: list[str], max_length: int = 128):
    """Layer scores and per-channel mean absolute residual."""
    import torch

    model.eval()
    n_layers = int(getattr(model.config, "num_hidden_layers", 0))
    scores = [0.0] * n_layers
    channels = None
    device = next(model.parameters()).device
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            for i, h in enumerate(out.hidden_states[1:]):
                if i < n_layers:
                    scores[i] += float(h.abs().mean().item())
                mag = h.detach().abs().mean(dim=(0, 1)).float().cpu()
                channels = mag if channels is None else channels + mag
    channel_scores = [] if channels is None else [float(x) for x in channels.tolist()]
    return scores, channel_scores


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


def architecture_of(cfg) -> dict[str, int]:
    hidden = int(cfg.hidden_size)
    heads = int(getattr(cfg, "num_attention_heads", 0) or 0)
    kv = int(getattr(cfg, "num_key_value_heads", heads) or heads)
    intermediate = int(getattr(cfg, "intermediate_size", hidden * 4))
    head_dim = hidden // heads if heads else hidden
    return {
        "hidden": hidden,
        "heads": heads,
        "kv": kv,
        "intermediate": intermediate,
        "head_dim": head_dim,
        "layers": int(cfg.num_hidden_layers),
        "q": heads * head_dim,
        "kv_dim": kv * head_dim,
    }


def head_block_indices(head_scores, keep_heads: int, head_dim: int) -> list[int]:
    """Row indices for the highest-scoring whole attention heads."""
    chosen = importance_indices(list(head_scores), keep_heads)
    out: list[int] = []
    for head in chosen:
        start = int(head) * head_dim
        out.extend(range(start, start + head_dim))
    return out


def score_projection_groups(state: dict, prefix: str, n_layers: int, n_groups: int, group_dim: int) -> list[float]:
    acc = [0.0] * n_groups
    seen = 0
    for layer in range(n_layers):
        key = f"model.layers.{layer}.{prefix}"
        weight = state.get(key)
        if weight is None:
            continue
        seen += 1
        for group in range(n_groups):
            block = weight[group * group_dim : (group + 1) * group_dim]
            acc[group] += float(block.detach().abs().mean())
    if seen:
        acc = [value / seen for value in acc]
    return acc


def score_rows(state: dict, suffix: str, n_layers: int) -> list[float]:
    acc = None
    seen = 0
    for layer in range(n_layers):
        key = f"model.layers.{layer}.{suffix}"
        weight = state.get(key)
        if weight is None:
            continue
        seen += 1
        mag = weight.detach().abs().mean(dim=1).float().cpu()
        acc = mag if acc is None else acc + mag
    if acc is None or not seen:
        return []
    return [float(x) / seen for x in acc.tolist()]


def dim_kind(key: str, dim: int, size: int, spec: dict[str, int]) -> str | None:
    """Which source axis this dimension is, when the size still matches the source."""
    if size <= 0:
        return None
    if "embed_tokens" in key or key.endswith("lm_head.weight"):
        return "hidden" if dim == 1 and size == spec["hidden"] else None
    if key.endswith("norm.weight") or "layernorm" in key or key.endswith("norm.bias"):
        return "hidden" if size == spec["hidden"] else None
    if "q_proj" in key:
        if dim == 0 and size == spec["q"]:
            return "q"
        if dim == 1 and size == spec["hidden"]:
            return "hidden"
    if "k_proj" in key or "v_proj" in key:
        if dim == 0 and size == spec["kv_dim"]:
            return "kv"
        if dim == 1 and size == spec["hidden"]:
            return "hidden"
    if "o_proj" in key:
        if dim == 0 and size == spec["hidden"]:
            return "hidden"
        if dim == 1 and size == spec["q"]:
            return "q"
    if "gate_proj" in key or "up_proj" in key:
        if dim == 0 and size == spec["intermediate"]:
            return "intermediate"
        if dim == 1 and size == spec["hidden"]:
            return "hidden"
    if "down_proj" in key:
        if dim == 0 and size == spec["hidden"]:
            return "hidden"
        if dim == 1 and size == spec["intermediate"]:
            return "intermediate"
    return None


def align_weight(src, dst_shape, key: str, spec: dict[str, int], indices: dict[str, list[int]]):
    """Copy ``src`` into ``dst_shape`` along important channels. No leftover random rows."""
    import torch

    size_key = {"hidden": "hidden", "intermediate": "intermediate", "q": "q", "kv": "kv_dim"}
    tensor = src.detach()
    for dim, dst_len in enumerate(dst_shape):
        kind = dim_kind(key, dim, int(tensor.shape[dim]), spec)
        idx = indices.get(kind or "")
        if idx and kind and int(tensor.shape[dim]) == int(spec.get(size_key[kind], -1)):
            tensor = tensor.index_select(dim, torch.tensor(idx, dtype=torch.long))
        if int(tensor.shape[dim]) > int(dst_len):
            tensor = slice_tensor(tensor, int(dst_len), dim)
        if int(tensor.shape[dim]) < int(dst_len):
            pad_shape = list(tensor.shape)
            pad_shape[dim] = int(dst_len) - int(tensor.shape[dim])
            pad = torch.zeros(pad_shape, dtype=tensor.dtype)
            tensor = torch.cat([tensor, pad], dim=dim)
    return tensor


def lowrank_factor(weight, rank: int):
    """SVD truncate a 2D weight. Other tensors pass through."""
    import torch

    if weight.ndim != 2 or min(int(weight.shape[0]), int(weight.shape[1])) <= int(rank):
        return weight
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    r = min(int(rank), int(s.shape[0]))
    approx = (u[:, :r] * s[:r]) @ vh[:r, :]
    return approx.to(weight.dtype)


def retarget_layer_key(key: str, layer_map: dict[int, int]) -> str | None:
    parts = key.split(".")
    if len(parts) > 3 and parts[0] == "model" and parts[1] == "layers":
        src_layer = int(parts[2])
        if src_layer not in layer_map:
            return None
        parts[2] = str(layer_map[src_layer])
        return ".".join(parts)
    return key


def fill_target_state(src_sd: dict, dst_sd: dict, spec: dict[str, int], indices: dict[str, list[int]], layer_map: dict[int, int]) -> dict:
    """Build a target state from source weights. Every target tensor is written."""
    filled = {}
    src_by_dst: dict[str, object] = {}
    for key, value in src_sd.items():
        dst_key = retarget_layer_key(key, layer_map)
        if dst_key is not None:
            src_by_dst[dst_key] = value
    for key, dst in dst_sd.items():
        src = src_by_dst.get(key)
        if src is None:
            filled[key] = dst.detach().clone()
            continue
        filled[key] = align_weight(src, tuple(dst.shape), key, spec, indices).to(dtype=dst.dtype)
    return filled


def selection_indices(src_sd: dict, src_spec: dict[str, int], dst_spec: dict[str, int], channel_scores: list[float]) -> dict[str, list[int]]:
    hidden_scores = channel_scores or [0.0] * src_spec["hidden"]
    if len(hidden_scores) != src_spec["hidden"]:
        hidden_scores = list(range(src_spec["hidden"]))
    inter_scores = score_rows(src_sd, "mlp.gate_proj.weight", src_spec["layers"])
    if len(inter_scores) != src_spec["intermediate"]:
        inter_scores = list(range(src_spec["intermediate"]))
    head_scores = score_projection_groups(
        src_sd, "self_attn.q_proj.weight", src_spec["layers"], src_spec["heads"], src_spec["head_dim"]
    )
    kv_scores = score_projection_groups(
        src_sd, "self_attn.k_proj.weight", src_spec["layers"], src_spec["kv"], src_spec["head_dim"]
    )
    return {
        "hidden": importance_indices(hidden_scores, dst_spec["hidden"]),
        "intermediate": importance_indices(inter_scores, dst_spec["intermediate"]),
        "q": head_block_indices(head_scores or list(range(src_spec["heads"])), dst_spec["heads"], src_spec["head_dim"]),
        "kv": head_block_indices(kv_scores or list(range(src_spec["kv"])), dst_spec["kv"], src_spec["head_dim"]),
    }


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
    scores, channel_scores = score_layers(source, tokenizer, texts)
    n_keep = int(target_cfg.num_hidden_layers)
    keep = importance_indices(scores, n_keep)
    layer_map = {int(src_i): dst_i for dst_i, src_i in enumerate(keep)}

    target = AutoModelForCausalLM.from_config(target_cfg, trust_remote_code=trust_remote_code)
    src_spec = architecture_of(source.config)
    dst_spec = architecture_of(target_cfg)
    src_sd = source.state_dict()
    indices = selection_indices(src_sd, src_spec, dst_spec, channel_scores)
    filled = fill_target_state(src_sd, target.state_dict(), src_spec, indices, layer_map)
    target.load_state_dict(filled, strict=False)
    meta = {
        "init": "prune",
        "source_model": source_name,
        "target_config": target_name,
        "layers_kept": keep,
        "hidden_kept": indices["hidden"],
        "source_hidden": src_spec["hidden"],
        "target_hidden": dst_spec["hidden"],
        "calibration_samples": len(texts),
        "align": "channel-v2",
    }
    return target, tokenizer, meta


def apply_lowrank_to_mlp(state: dict, rank: int) -> dict:
    """Factor MLP projections that are already the target shape."""
    out = dict(state)
    for key, weight in state.items():
        if "mlp" not in key or not key.endswith(".weight"):
            continue
        if any(name in key for name in ("gate_proj", "up_proj", "down_proj", "fc", "c_fc", "c_proj")):
            out[key] = lowrank_factor(weight, rank)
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
    layer_scores, channel_scores = score_layers(source, tokenizer, texts)
    target = AutoModelForCausalLM.from_config(target_cfg, trust_remote_code=trust_remote_code)
    src_spec = architecture_of(source.config)
    dst_spec = architecture_of(target_cfg)
    src_sd = source.state_dict()
    indices = selection_indices(src_sd, src_spec, dst_spec, channel_scores)
    keep = importance_indices(layer_scores, dst_spec["layers"])
    layer_map = {int(src_i): dst_i for dst_i, src_i in enumerate(keep)}
    aligned = fill_target_state(src_sd, target.state_dict(), src_spec, indices, layer_map)
    aligned = apply_lowrank_to_mlp(aligned, rank)
    target.load_state_dict(aligned, strict=False)
    meta = {
        "init": "lowrank",
        "source_model": source_name,
        "target_config": target_name,
        "lowrank_rank": rank,
        "layers_kept": keep,
        "calibration_samples": len(texts),
        "align": "channel-v2",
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
