#!/usr/bin/env python3
"""Compare ways to score 135M checkpoints while Qwen is unloaded.

Each mode times the same job: ``checkpoints`` copies of one student,
``prompts`` greedy generations each. Peak memory is the nvidia-smi reading
minus the reading at start. One model at batch 256 was the fastest plan
that still left room for the router.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M"


def choose_eval_plan(rows: list[dict], memory_budget_mb: int) -> dict:
    """Pick the highest items/s plan that stayed inside the extra-VRAM budget."""
    ok = [
        row for row in rows
        if int(row.get("peak_extra_mb", 10**9)) <= int(memory_budget_mb)
        and float(row.get("items_per_s") or 0) > 0
        and not row.get("error")
    ]
    if not ok:
        raise ValueError("no plan stayed inside the memory budget")
    return max(ok, key=lambda row: (float(row["items_per_s"]), -int(row["peak_extra_mb"])))


def gpu_used_mb() -> int:
    import subprocess

    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def _prompts(n: int) -> list[str]:
    base = (
        "Copy the next line exactly.\n"
        "alpha beta gamma delta\n"
        "alpha beta gamma delta\n"
        "Now copy this line exactly:\n"
    )
    return [f"{base}token-{i} token-{i + 1} token-{i + 2}\n" for i in range(n)]


def _generate(model, tokenizer, prompts: list[str], batch_size: int, max_new: int, device: str) -> int:
    import torch

    count = 0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        count += int(generated.shape[0])
    return count


def _load(device: str, offload: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = {"torch_dtype": torch.bfloat16}
    if offload:
        kwargs["device_map"] = "auto"
        # 80 MiB cannot hold the 270 MB weights, so some layers stay in CPU RAM.
        kwargs["max_memory"] = {0: "80MiB", "cpu": "16GiB"}
    else:
        kwargs["device_map"] = None
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kwargs)
    if not offload:
        model = model.to(device)
    model.eval()
    return model, tokenizer


def _first_device(model, fallback: str) -> str:
    mapping = getattr(model, "hf_device_map", None)
    if isinstance(mapping, dict):
        for dev in mapping.values():
            if dev in ("cpu", "disk", "meta"):
                continue
            return f"cuda:{dev}" if isinstance(dev, int) else str(dev)
        return "cpu"
    try:
        return str(model.device)
    except Exception:
        return fallback


def _one_checkpoint(prompts: list[str], batch_size: int, max_new: int, device: str, offload: bool) -> int:
    model, tokenizer = _load(device, offload)
    n = _generate(model, tokenizer, prompts, batch_size, max_new, _first_device(model, device))
    del model
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def _worker(payload: tuple) -> int:
    prompts, batch_size, max_new, offload = payload
    return _one_checkpoint(prompts, batch_size, max_new, "cuda", offload)


def _resident(n_models: int, prompts: list[str], batch_size: int, max_new: int, start_mb: int) -> int:
    loaded = []
    for i in range(n_models):
        extra = gpu_used_mb() - start_mb
        if extra > 2800:
            raise RuntimeError(f"stopped after {i} models; extra VRAM {extra} MiB")
        loaded.append(_load("cuda", False))
    total = 0
    for model, tokenizer in loaded:
        total += _generate(model, tokenizer, prompts, batch_size, max_new, "cuda")
    del loaded
    import torch

    torch.cuda.empty_cache()
    return total


def run_mode(mode: str, *, checkpoints: int, n_prompts: int, batch_size: int, max_new: int, workers: int) -> dict:
    import threading

    prompts = _prompts(n_prompts)
    start_mb = gpu_used_mb()
    peak_box = [start_mb]
    stop = threading.Event()

    def _sample() -> None:
        while not stop.is_set():
            try:
                peak_box[0] = max(peak_box[0], gpu_used_mb())
            except Exception:
                pass
            stop.wait(0.25)

    sampler = threading.Thread(target=_sample, daemon=True)
    sampler.start()
    t0 = time.perf_counter()
    error = ""
    items = 0
    try:
        if mode == "sequential":
            for _ in range(checkpoints):
                items += _one_checkpoint(prompts, batch_size, max_new, "cuda", False)
        elif mode == "offload":
            for _ in range(checkpoints):
                items += _one_checkpoint(prompts, batch_size, max_new, "cuda", True)
        elif mode == "cpu":
            for _ in range(checkpoints):
                items += _one_checkpoint(prompts, batch_size, max_new, "cpu", False)
        elif mode == "resident":
            items = _resident(checkpoints, prompts, batch_size, max_new, start_mb)
        elif mode == "concurrent":
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers) as pool:
                counts = pool.map(_worker, [(prompts, batch_size, max_new, False)] * checkpoints)
            items = sum(counts)
        elif mode == "vllm":
            items, _peak_v = _vllm(checkpoints, prompts, batch_size, max_new)
        else:
            raise SystemExit(f"unknown mode {mode}")
    except Exception as exc:  # recorded, not hidden
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.perf_counter() - t0
    stop.set()
    sampler.join(timeout=1)
    peak = peak_box[0]
    return {
        "mode": mode,
        "batch_size": batch_size,
        "workers": workers if mode == "concurrent" else 1,
        "checkpoints": checkpoints,
        "prompts": n_prompts,
        "items": items,
        "seconds": round(seconds, 3),
        "items_per_s": round(items / seconds, 3) if seconds and items else 0.0,
        "start_mb": start_mb,
        "peak_mb": peak,
        "peak_extra_mb": max(0, peak - start_mb),
        "error": error,
    }


def _vllm(checkpoints: int, prompts: list[str], batch_size: int, max_new: int) -> tuple[int, int]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise SystemExit(f"vLLM is not installed ({exc})") from exc
    from experiments.distill.harness import clamp_gpu_memory_utilization

    # 0.08 of a 24 GB card is about 2.0 GB, inside the free headroom beside Qwen.
    util = clamp_gpu_memory_utilization(0.08)
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        gpu_memory_utilization=util,
        max_model_len=256,
        max_num_seqs=max(64, len(prompts) * checkpoints),
        enforce_eager=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_new)
    peak = gpu_used_mb()
    outs = llm.generate(prompts * checkpoints, params)
    peak = max(peak, gpu_used_mb())
    del llm
    return len(outs), peak


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["sequential", "concurrent", "resident", "offload", "cpu", "vllm", "all"])
    ap.add_argument("--checkpoints", type=int, default=4)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args(argv)


def _emit(row: dict, out: Path | None) -> None:
    text = json.dumps(row)
    print("THROUGHPUT " + text, flush=True)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")


# Qwen is unloaded. One model at batch 256 beat smaller batches.
# Two processes were slower. Four processes stayed under 6 GB and were still slower.
SCREEN_PLAN = [
    ("sequential", 32, 1),
    ("sequential", 64, 1),
    ("sequential", 128, 1),
    ("sequential", 256, 1),
    ("concurrent", 64, 2),
]


def _warmup() -> None:
    """Load once so later modes do not pay the cold CUDA and disk-cache start."""
    model, tokenizer = _load("cuda", False)
    _generate(model, tokenizer, _prompts(1), 1, 4, "cuda")
    del model
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "all":
        print("WARMUP", flush=True)
        _warmup()
        print("WARMUP done", flush=True)
        plan = SCREEN_PLAN
        for mode, batch, workers in plan:
            row = run_mode(
                mode,
                checkpoints=args.checkpoints,
                n_prompts=args.prompts,
                batch_size=batch,
                max_new=args.max_new,
                workers=workers,
            )
            _emit(row, args.out)
        return
    row = run_mode(
        args.mode,
        checkpoints=args.checkpoints,
        n_prompts=args.prompts,
        batch_size=args.batch_size,
        max_new=args.max_new,
        workers=args.workers,
    )
    _emit(row, args.out)
    if row["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
