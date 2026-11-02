#!/usr/bin/env python3
"""Run a small lm-evaluation-harness suite on a local checkpoint.

Tasks (default): GSM8K, ARC-Easy, ARC-Challenge, HellaSwag, IFEval.
``--limit`` caps examples per task for smoke runs.  Results are written as
JSON next to the run.

Example::

    python -m experiments.distill.harness \\
        --model experiments/distill/runs/screen/method/5m/seed-0/train/merged \\
        --limit 8 \\
        --out experiments/distill/runs/screen/method/5m/seed-0/lm_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_TASKS = ("gsm8k", "ifeval", "arc_easy", "arc_challenge")
# vLLM's utilization is a fraction of the whole GPU, not of free memory.
# 0.15 of a 24 GB card is about 3.7 GB, which fits beside the Qwen server.
MAX_GPU_MEMORY_UTILIZATION = 0.15


def clamp_gpu_memory_utilization(requested: float, cap: float = MAX_GPU_MEMORY_UTILIZATION) -> float:
    value = float(requested)
    if not (0 < value <= cap):
        return cap
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF checkpoint directory (merged or full)")
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--limit", type=float, default=None, help="examples per task (int) or fraction")
    ap.add_argument("--offset", type=int, default=0, help="skip this many examples so test does not reuse selection")
    ap.add_argument("--batch-size", default="8")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trust-remote-code", action="store_true")
    return ap.parse_args(argv)


def _limit(value: float | None):
    if value is None:
        return None
    if float(value).is_integer() and value >= 1:
        return int(value)
    return float(value)


def run_tasks(args: argparse.Namespace) -> dict:
    try:
        from lm_eval import simple_evaluate
    except ImportError as exc:
        raise SystemExit(
            "lm-eval is not installed.  Rebuild the distill image "
            "(docker/Dockerfile.distill includes lm-eval) or pip install 'lm-eval'."
        ) from exc

    tasks = [part.strip() for part in args.tasks.split(",") if part.strip()]
    device = args.device
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    backend = str(getattr(args, "backend", "hf") or "hf")
    util = clamp_gpu_memory_utilization(getattr(args, "gpu_memory_utilization", 0.12))
    model_args = f"pretrained={args.model},dtype={args.dtype}"
    if args.trust_remote_code:
        model_args += ",trust_remote_code=True"
    if backend == "vllm":
        try:
            import vllm  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "vLLM is not installed in this image. Re-run with --backend hf, "
                "or rebuild the distill image with vLLM."
            ) from exc
        model_args += f",gpu_memory_utilization={util}"

    payload: dict = {
        "model": args.model,
        "tasks": tasks,
        "limit": args.limit,
        "device": device,
        "backend": backend,
        "batch_size": args.batch_size,
        "gpu_memory_utilization": util if backend == "vllm" else None,
        "results": {},
        "errors": {},
    }
    n_lim = _limit(args.limit)

    def _kwargs(task_list: list[str]) -> dict:
        kwargs = dict(
            model=backend,
            model_args=model_args,
            tasks=task_list,
            batch_size=args.batch_size,
            device=device,
        )
        if args.offset and isinstance(n_lim, int):
            kwargs["samples"] = {
                task: list(range(int(args.offset), int(args.offset) + n_lim)) for task in task_list
            }
        else:
            kwargs["limit"] = n_lim
        return kwargs

    # One load for the whole suite. A failure falls back to one task at a time
    # so a single broken task does not drop the rest.
    pending = list(tasks)
    try:
        raw = simple_evaluate(**_kwargs(tasks))
        pending = []
        for task in tasks:
            blob = (raw or {}).get("results", {}).get(task)
            if blob:
                payload["results"][task] = blob
            else:
                pending.append(task)
    except Exception as exc:
        payload["errors"]["_combined"] = str(exc)
    for task in pending:
        try:
            raw = simple_evaluate(**_kwargs([task]))
            payload["results"][task] = (raw or {}).get("results", {}).get(task, {})
        except Exception as task_exc:
            payload["errors"][task] = str(task_exc)
    from experiments.distill.metrics import benchmark_macro

    payload["macro_score"] = benchmark_macro(payload["results"], tasks)
    payload["offset"] = args.offset
    return payload


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_tasks(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    ok = sorted(payload["results"])
    bad = sorted(payload["errors"])
    print(f"lm-eval wrote {args.out} tasks_ok={ok} errors={bad}")
    if bad and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
