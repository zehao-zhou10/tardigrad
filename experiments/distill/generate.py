#!/usr/bin/env python3
"""Generate targets for distillation.

Supports factored, mostly independent choices for combinatorial experiments:

- source: "answer" | "teacher"
- scoring-method: "verifier" | "none"
- selection: "first" | "best" | "all" | "random"
- samples-per-prompt: N

See configs for examples of combinations.

Examples
--------
Ground-truth baseline::

    python -m experiments.distill.generate \
        --source answer --out experiments/distill/data/gt.jsonl

Teacher traces with rejection sampling (verifier + best)::

    python -m experiments.distill.generate \
        --source teacher \
        --base-url http://172.22.0.1:8080/v1 \
        --model "Qwen 3.8 27B UD-Q3_K_XL" \
        --samples-per-prompt 4 --scoring-method verifier --selection best \
        --out experiments/distill/data/qwen-rejection.jsonl

The cache key includes the prompt, teacher, sample index, and sampling
parameters.  Re-running with the same settings does not call the teacher again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from experiments.distill.tasks import (
    DEFAULT_TASKS,
    DEFAULT_VARIANTS,
    DistillItem,
    build_items,
    parse_csv,
    parse_ints,
    score_response,
    task_summary,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["teacher", "answer"], default="teacher")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("experiments/distill/cache"))
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--lengths", default=None)
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    ap.add_argument("--n", type=int, default=100, help="items per task/difficulty/variant")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--samples-per-prompt", type=int, default=1)
    ap.add_argument("--keep", choices=["first", "best", "all"], default="first", help="deprecated: use --selection")
    ap.add_argument("--scoring-method", choices=["verifier", "none"], default="verifier", help="how to determine valid responses")
    ap.add_argument("--selection", choices=["first", "best", "all", "random"], default=None, help="selection strategy among valid responses")
    ap.add_argument("--no-filter", action="store_true", help="deprecated alias for --scoring-method none")
    ap.add_argument("--prompts-only", action="store_true", help="write prompts and exit (no teacher calls)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N prompts (0 = all)")

    ap.add_argument("--base-url", default=os.environ.get("DISTILL_TEACHER_BASE_URL", ""))
    ap.add_argument("--model", default=os.environ.get("DISTILL_TEACHER_MODEL", ""))
    ap.add_argument("--api", choices=["chat", "completion"], default="chat")
    ap.add_argument("--api-key", default=os.environ.get("DISTILL_TEACHER_API_KEY", ""))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Qwen3 chat templates: set chat_template_kwargs.enable_thinking=false",
    )
    ap.add_argument("--max-response-chars", type=int, default=256)
    ap.add_argument("--max-response-words", type=int, default=48)
    return ap.parse_args(argv)


class Teacher:
    def __init__(self, args: argparse.Namespace):
        self.base_url = args.base_url.rstrip("/")
        self.model = args.model
        self.api = args.api
        self.api_key = args.api_key
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_tokens = args.max_tokens
        self.timeout = args.timeout
        self.disable_thinking = bool(args.disable_thinking)
        if not self.base_url:
            raise SystemExit("--base-url is required for --source teacher")
        if not self.model:
            raise SystemExit("--model is required for --source teacher")

    def complete(self, prompt: str) -> str:
        if self.api == "chat":
            url = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            }
            if getattr(self, "disable_thinking", False):
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            url = f"{self.base_url}/completions"
            payload = {
                "model": self.model,
                "prompt": prompt,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            }

        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    body = json.load(response)
                choice = body["choices"][0]
                if self.api == "chat":
                    return (choice.get("message", {}).get("content") or "").strip()
                return (choice.get("text") or "").strip()
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                last_error = exc
            time.sleep(0.75 * (2**attempt))
        raise RuntimeError(str(last_error) if last_error else "teacher request failed")


def cache_key(args: argparse.Namespace, item: DistillItem, sample: int) -> str:
    payload = {
        "source": args.source,
        "teacher": args.model,
        "api": args.api,
        "prompt": item.prompt,
        "sample": sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cached_response(cache_dir: Path, key: str) -> str | None:
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())["response"]
    except (KeyError, json.JSONDecodeError, OSError):
        return None


def store_cache(cache_dir: Path, key: str, response: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(json.dumps({"response": response}, ensure_ascii=False))


def choose_samples(samples: list[tuple[int, str, bool]], keep: str) -> list[tuple[int, str, bool]]:
    """Legacy helper kept for tests and backward compat.
    New code uses the factored scoring + selection logic in main().
    """
    correct = [sample for sample in samples if sample[2]]
    if not correct:
        return []
    if keep == "all":
        return correct
    if keep == "best":
        return [min(correct, key=lambda sample: len(sample[1]))]
    return [correct[0]]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tasks = parse_csv(args.tasks)
    variants = parse_csv(args.variants, DEFAULT_VARIANTS)
    lengths = parse_ints(args.lengths)
    items = build_items(
        tasks=tasks,
        lengths=lengths,
        variants=variants,
        n=args.n,
        shots=args.shots,
        seed=args.seed,
    )
    if args.limit:
        items = items[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args) if args.source == "teacher" and not args.prompts_only else None

    # Resolve selection strategy (support old --keep for backward compat)
    selection = args.selection or args.keep or "first"
    scoring = args.scoring_method
    if args.no_filter:
        scoring = "none"

    records: list[dict] = []
    for i, item in enumerate(items, 1):
        if args.prompts_only:
            records.append(
                {
                    "prompt": item.prompt,
                    "task": item.task,
                    "difficulty": item.difficulty,
                    "variant": item.variant,
                    "answers": list(item.answers),
                }
            )
            continue

        if args.source == "answer":
            # Always one gold answer for "answer" source; ignore num_samples for now
            response = item.answers[0]
            samples = [(0, response, True)]
        else:
            assert teacher is not None
            samples = []
            for sample_idx in range(args.samples_per_prompt):
                key = cache_key(args, item, sample_idx)
                response = cached_response(args.cache_dir, key)
                if response is None:
                    response = teacher.complete(item.prompt)
                    store_cache(args.cache_dir, key, response)
                is_correct = score_response(item, response)
                samples.append((sample_idx, response, is_correct))

        # Determine valid responses based on scoring
        if scoring == "none":
            valids = samples[:]  # all are valid
        else:
            valids = [s for s in samples if s[2]]

        if not valids:
            continue

        # Apply selection strategy on valids
        if selection == "first":
            selected = valids[:1]
        elif selection == "best":
            selected = [min(valids, key=lambda s: len(s[1]))]
        elif selection == "all":
            selected = valids
        elif selection == "random":
            import random
            rng = random.Random(args.seed + i)  # deterministic per item
            selected = [rng.choice(valids)]
        else:
            selected = valids[:1]

        for sample, response, correct in selected:
            records.append(
                {
                    "prompt": item.prompt,
                    "response": response,
                    "task": item.task,
                    "difficulty": item.difficulty,
                    "variant": item.variant,
                    "answers": list(item.answers),
                    "correct": correct,
                    "source": args.source,
                    "teacher": args.model if args.source == "teacher" else "ground_truth",
                    "sample": sample,
                }
            )

        if i % 10 == 0 or i == len(items):
            print(f"{i}/{len(items)} prompts -> {len(records)} records", file=sys.stderr)

    from experiments.distill.readiness import filter_quality, prompt_diversity

    max_chars = int(getattr(args, "max_response_chars", 256) or 256)
    max_words = int(getattr(args, "max_response_words", 48) or 48)
    records, quality = filter_quality(records, max_chars=max_chars, max_words=max_words)
    diversity = prompt_diversity(records)

    with args.out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "source": args.source,
        "teacher": args.model if args.source == "teacher" else "ground_truth",
        "base_url": args.base_url if args.source == "teacher" else None,
        "api": args.api,
        "tasks": tasks,
        "lengths": lengths,
        "variants": variants,
        "n": args.n,
        "shots": args.shots,
        "seed": args.seed,
        "samples_per_prompt": args.samples_per_prompt,
        "scoring_method": scoring,
        "selection": selection,
        "keep": args.keep,  # for backward compat
        "filter_correct": scoring == "verifier",
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "prompts": len(items),
        "records": len(records),
        "quality": quality,
        "diversity": diversity,
        "task_counts": task_summary(items),
        "out": str(args.out),
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(records)} records to {args.out}", file=sys.stderr)
    print(f"wrote {manifest_path}", file=sys.stderr)


def compute_teacher_logprobs(teacher, prompts, tokenizer=None, top_k=0, temperature=1.0):
    """Utility for precomputing teacher logprobs (for KD caching).
    For same-tokenizer HF teacher: returns full logprobs.
    For API (sparse top-k): limited, returns top logprobs if supported.
    Cross-tokenizer: guard and note limitation (targets may not align with student vocab).
    """
    # Placeholder; real use in train for same-tok or precomp cache.
    # In practice, for screen KD use same-tok local teacher loaded in train.py
    print("NOTE: compute_teacher_logprobs stub for precomp. Use local same-tok HF teacher for logit_kd.")
    return {}


if __name__ == "__main__":
    main()
