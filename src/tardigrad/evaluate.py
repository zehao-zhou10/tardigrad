#!/usr/bin/env python3
"""Evaluate a local HF checkpoint or an OpenAI-compatible endpoint.

The suite is the same procedural/context suite used elsewhere in the repo, so
edited checkpoints are directly comparable with the base model.

Examples
--------
Local checkpoint::

    python -m tardigrad.evaluate \
        --model runs/edited/merged \
        --out runs/edited/eval.json

Served model::

    python -m tardigrad.evaluate \
        --base-url http://172.22.0.1:8081/v1 \
        --model "my-model" \
        --out runs/served/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tardigrad.eval_utils import format_diagnostics
from tardigrad.eval import (  # noqa: E402
    DEFAULT_EVAL_N,
    DEFAULT_LENGTHS,
    aggregate,
    build_eval_split,
    build_suite,
    context_utilization,
    counterfactual_shift,
    evaluate_items,
    paired_counterfactual,
    prompt_hash,
    wilson_interval,
)


def command(
    *,
    out: Path,
    eval_cfg: dict,
    data_cfg: dict,
    split: str,
    model: str | None = None,
    base_url: str | None = None,
    served_model: str | None = None,
    api: str = "chat",
    chat_template: bool = False,
    disable_thinking: bool = False,
    limit: int = 0,
) -> list[str]:
    """Build the CLI for a procedural evaluation of a checkpoint or endpoint."""
    tasks = eval_cfg.get("tasks") or data_cfg.get("tasks") or []
    variants = eval_cfg.get("variants") or ["gold", "shuffled", "none", "counterfactual"]
    default_n = 300 if split in ("selection", "test") else 20
    cmd = [
        sys.executable, "-m", "tardigrad.evaluate",
        "--out", str(out),
        "--tasks", ",".join(tasks),
        "--variants", ",".join(variants),
        "--n", str(eval_cfg.get("n", default_n)),
        "--shots", str(eval_cfg.get("shots", 3)),
        "--max-tokens", str(eval_cfg.get("max_tokens", 32)),
        "--split", split,
    ]
    if eval_cfg.get("lengths"):
        cmd += ["--lengths", ",".join(str(x) for x in eval_cfg["lengths"])]
    if base_url:
        cmd += ["--base-url", str(base_url), "--model", str(served_model or ""), "--api", api]
    else:
        cmd += ["--model", str(model)]
    if chat_template:
        cmd.append("--chat-template")
    if disable_thinking:
        cmd.append("--disable-thinking")
    if limit:
        cmd += ["--limit", str(limit)]
    batch = int(eval_cfg.get("batch_size", 1) or 1)
    if batch > 1 and not base_url:
        cmd += ["--batch-size", str(batch)]
    test_time = eval_cfg.get("test_time")
    if test_time and not base_url:
        cmd += ["--test-time", str(test_time), "--test-time-n", str(int(eval_cfg.get("test_time_n", 4)))]
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF checkpoint path, or served model id")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint; omit for local HF model")
    ap.add_argument("--api", choices=["completion", "chat"], default="completion")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", type=Path, default=Path("experiments/distill/results/eval.json"))
    ap.add_argument("--tasks", default="copy,reverse,sort,add,rule,multihop,refusal")
    ap.add_argument("--variants", default="gold,shuffled,none,counterfactual")
    ap.add_argument("--lengths", default=None)
    ap.add_argument("--n", type=int, default=None, help="items per task when --split is set; else per cell (default 20)")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="legacy pool seed; ignored when --split is set")
    ap.add_argument("--split", choices=["selection", "test"], default=None,
                    help="fixed disjoint pool: selection (dev) or test. Default n is 300 per task")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=1, help="local HF generation batch; 1 matches the old loop")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--chat-template", action="store_true", help="wrap local prompts as a user message")
    ap.add_argument("--disable-thinking", action="store_true",
                    help="ask an OpenAI-compatible chat server to skip reasoning (Qwen3-style)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--test-time", choices=["majority", "best_of_n"], default=None,
                    help="extra samples scored in their own column; greedy accuracy is unchanged")
    ap.add_argument("--test-time-n", type=int, default=4)
    ap.add_argument("--test-time-temperature", type=float, default=0.7)
    return ap.parse_args(argv)


def parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [part.strip() for part in value.split(",") if part.strip()]


def endpoint_completer(args: argparse.Namespace):
    base_url = args.base_url.rstrip("/")
    model = args.model
    if not model:
        req = urllib.request.Request(f"{base_url}/models")
        if args.api_key:
            req.add_header("Authorization", f"Bearer {args.api_key}")
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.load(response)
        entries = payload.get("data") or payload.get("models") or []
        if not entries:
            raise SystemExit("endpoint returned no models; pass --model")
        first = entries[0]
        model = first if isinstance(first, str) else first.get("id")
    url = f"{base_url}/{'chat/completions' if args.api == 'chat' else 'completions'}"

    def complete(prompt: str) -> str:
        if args.api == "chat":
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
            }
            if args.disable_thinking:
                # Qwen3 / llama.cpp: otherwise the token budget is spent in
                # reasoning_content and content stays empty, so the score is 0.
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
            }
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["Authorization"] = f"Bearer {args.api_key}"
        last_error: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as response:
                    body = json.load(response)
                choice = body["choices"][0]
                if args.api == "chat":
                    message = choice.get("message") or {}
                    text = (message.get("content") or "").strip()
                    if not text and args.disable_thinking:
                        text = (message.get("reasoning_content") or "").strip()
                    return text
                return (choice.get("text") or "").strip()
            except urllib.error.HTTPError as exc:
                last_error = RuntimeError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}")
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                last_error = exc
            time.sleep(0.75 * (2**attempt))
        raise RuntimeError(str(last_error) if last_error else "request failed")

    return complete


def local_completer(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=args.trust_remote_code
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding keeps the new tokens aligned at the right edge of a batch.
    tokenizer.padding_side = "left"
    batch_size = max(1, int(getattr(args, "batch_size", 1) or 1))

    def render(prompt: str) -> str:
        if args.chat_template and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def complete_batch(prompts: list[str]) -> list[str]:
        texts = [render(prompt) for prompt in prompts]
        outputs: list[str] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            encoded = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = int(encoded["input_ids"].shape[1])
            for row in generated:
                new_tokens = row[prompt_width:]
                outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
        return outputs

    def complete_samples(prompts: list[str], n: int, temperature: float) -> list[list[str]]:
        """N sampled strings per prompt. Used only for the test-time column."""
        import torch

        sampled: list[list[str]] = []
        for start in range(0, len(prompts), batch_size):
            chunk = [render(prompt) for prompt in prompts[start : start + batch_size]]
            encoded = tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048
            ).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    num_return_sequences=n,
                    pad_token_id=tokenizer.pad_token_id,
                )
            width = int(encoded["input_ids"].shape[1])
            flat = [
                tokenizer.decode(row[width:], skip_special_tokens=True).strip()
                for row in generated
            ]
            for offset in range(len(chunk)):
                sampled.append(flat[offset * n : (offset + 1) * n])
        return sampled

    def complete(prompt: str) -> str:
        return complete_batch([prompt])[0]

    complete.batch = complete_batch  # type: ignore[attr-defined]
    complete.samples = complete_samples  # type: ignore[attr-defined]
    return complete


def example_fields(item) -> tuple:
    """Match fields for either an eval ``Item`` or a distill item."""
    example = getattr(item, "example", None)
    if example is not None:
        return example.meta or {}, bool(example.expect_refusal), example.task, list(example.answers)
    return (
        getattr(item, "meta", None) or {},
        bool(getattr(item, "expect_refusal", False)),
        item.task,
        list(item.answers),
    )


def evaluate_local_items(items, complete, batch_size: int):
    """Score items, generating in batches when the completer supports it."""
    batch = getattr(complete, "batch", None)
    if batch is None or batch_size <= 1:
        return evaluate_items(items, complete)
    predictions = batch([item.prompt for item in items])
    cursor = iter(predictions)

    def one(prompt: str) -> str:
        return next(cursor)

    return evaluate_items(items, one)


def rescore_answer_span(results) -> None:
    """When a reply has an Answer: line, grade that line."""
    from tardigrad.eval import TASK_MATCH, score

    from tardigrad.eval_utils import graded_answer

    for result in results:
        span = graded_answer(result.prediction or "")
        if span == (result.prediction or "").strip():
            continue
        mode = (result.meta or {}).get("match") or (
            "refusal" if result.expect_refusal else TASK_MATCH.get(result.task, "contains")
        )
        result.correct = bool(span) and bool(score(span, result.answers, mode))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tasks = parse_csv(args.tasks, ["copy", "reverse", "sort", "add", "rule", "multihop", "refusal"])
    variants = parse_csv(args.variants, ["gold", "shuffled", "none", "counterfactual"])
    lengths = [int(x) for x in parse_csv(args.lengths, [])] if args.lengths else None
    if args.split:
        n_per_task = args.n if args.n is not None else DEFAULT_EVAL_N
        items = build_eval_split(
            args.split,
            tasks=tasks,
            n_per_task=n_per_task,
            shots=args.shots,
            lengths=lengths,
            variants=variants,
        )
    else:
        n_per_task = args.n if args.n is not None else 20
        items = build_suite(
            tasks=tasks,
            lengths=lengths,
            variants=variants,
            n=n_per_task,
            shots=args.shots,
            seed=args.seed,
        )
    if args.limit:
        items = items[: args.limit]

    complete = endpoint_completer(args) if args.base_url else local_completer(args)
    if args.base_url:
        results = evaluate_items(items, complete)
    else:
        results = evaluate_local_items(items, complete, int(args.batch_size or 1))
    rescore_answer_span(results)
    test_time_accuracy = None
    test_time_method = None
    if getattr(args, "test_time", None) and not args.base_url and hasattr(complete, "samples"):
        from tardigrad.eval import TASK_MATCH, score

        from tardigrad.eval_utils import best_of_n, majority_vote

        groups = complete.samples(
            [item.prompt for item in items],
            max(1, int(args.test_time_n)),
            float(args.test_time_temperature),
        )
        picked_correct = []
        for item, preds in zip(items, groups):
            meta, expect_refusal, task, answers = example_fields(item)
            mode = (meta.get("match") if meta else None) or (
                "refusal" if expect_refusal else TASK_MATCH.get(task, "contains")
            )
            from tardigrad.eval_utils import graded_answer

            grades = [bool(score(graded_answer(text), answers, mode)) for text in preds]
            if args.test_time == "majority":
                pick = majority_vote(preds)
                picked_correct.append(bool(score(graded_answer(pick), answers, mode)))
            else:
                pick = best_of_n(preds, grades)
                picked_correct.append(bool(score(graded_answer(pick), answers, mode)))
        test_time_accuracy = sum(picked_correct) / len(picked_correct) if picked_correct else 0.0
        test_time_method = args.test_time

    rows = aggregate(results)
    overall_correct = sum(result.correct for result in results)
    overall_n = len(results)
    low, high = wilson_interval(overall_correct, overall_n)

    summary = {
        "config": {
            "model": args.model,
            "base_url": args.base_url,
            "api": args.api,
            "tasks": tasks,
            "variants": variants,
            "n": n_per_task,
            "shots": args.shots,
            "seed": None if args.split else args.seed,
            "split": args.split,
            "limit": args.limit,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        },
        "overall": {
            "n": overall_n,
            "correct": overall_correct,
            "accuracy": overall_correct / overall_n if overall_n else 0.0,
            "ci_low": low,
            "ci_high": high,
            "test_time_accuracy": test_time_accuracy,
            "test_time_method": test_time_method,
        },
        "rows": rows,
        "context_utilization": context_utilization(rows),
        "counterfactual_shift": counterfactual_shift(rows),
        "paired_counterfactual": paired_counterfactual(results),
        "errors": sum(bool(result.error) for result in results),
        "items": [
            {
                "id": prompt_hash(result.prompt),
                "task": result.task,
                "difficulty": result.difficulty,
                "variant": result.variant,
                "correct": bool(result.correct),
                "prediction": result.prediction,
                "prompt": result.prompt,
            }
            for result in results
        ],
        "diagnostics": format_diagnostics(
            [
                {
                    "task": r.task,
                    "correct": r.correct,
                    "prediction": r.prediction,
                    "prompt": r.prompt,
                }
                for r in results
            ]
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")

    header = f"{'task':<10} {'len':>3} {'variant':<15} {'n':>4} {'acc':>6} {'95% CI':>14} {'refuse':>7}"
    print(header)
    print("-" * len(header))
    for row in rows:
        ci = f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
        print(
            f"{row['task']:<10} {row['difficulty']:>3} {row['variant']:<15} "
            f"{row['n']:>4} {row['accuracy']:>6.2f} {ci:>14} {row['refusal_rate']:>7.2f}"
        )
    print(f"\noverall: {summary['overall']['accuracy']:.3f} "
          f"[{low:.3f}, {high:.3f}] n={overall_n} errors={summary['errors']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
