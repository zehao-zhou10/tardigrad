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
    ap.add_argument(
        "--selection",
        choices=["first", "best", "all", "random", "pairs"],
        default=None,
        help="selection strategy among valid responses; pairs keeps a graded chosen/rejected pair",
    )
    ap.add_argument("--student-model", default=None, help="local HF model used to sample incorrect rejected responses")
    ap.add_argument(
        "--data-op",
        choices=["none", "rewrite", "textbook", "self_instruct", "difficulty", "curriculum", "star", "magpie"],
        default="none",
        help="data recipe; graded rows are kept only when the grader accepts them",
    )
    ap.add_argument("--difficulty-keep", choices=["learnable", "hard", "easy"], default="learnable")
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
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        help="turn thinking on for this teacher job only",
    )
    ap.add_argument("--trace", choices=["none", "short", "long"], default="none")
    ap.add_argument("--trace-max-chars", type=int, default=1200)
    ap.add_argument(
        "--trace-max-tokens",
        type=int,
        default=0,
        help="drop a long trace with more words than this; 0 uses --max-tokens",
    )
    ap.add_argument("--teachers", default="", help="comma-separated teacher ids; the first is the mix anchor")
    ap.add_argument("--teacher-policy", choices=["mix", "correct", "closest"], default="mix")
    ap.add_argument("--mix-ratio", type=float, default=0.5)
    ap.add_argument("--magpie-n", type=int, default=0, help="how many empty-turn queries to ask for")
    ap.add_argument(
        "--verify-mode",
        choices=["auto", "program", "self_consistency", "judge", "off"],
        default="auto",
        help="independent check for textbook, self-instruct, and magpie rows",
    )
    ap.add_argument("--verify-k", type=int, default=3, help="teacher samples for self-consistency")
    ap.add_argument("--forbidden-file", type=Path, default=None)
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
        # Thinking stays off unless this job passes --enable-thinking.
        self.thinking_on = bool(getattr(args, "enable_thinking", False))
        self.disable_thinking = bool(args.disable_thinking) and not self.thinking_on
        if not self.base_url:
            raise SystemExit("--base-url is required for --source teacher")
        if not self.model:
            raise SystemExit("--model is required for --source teacher")

    def _thinking_payload(self, payload: dict) -> dict:
        if self.thinking_on:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        elif self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def complete(self, prompt: str) -> str:
        if self.api == "chat":
            url = f"{self.base_url}/chat/completions"
            payload = self._thinking_payload(
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": self.max_tokens,
                }
            )
        else:
            url = f"{self.base_url}/completions"
            payload = self._thinking_payload(
                {
                    "model": self.model,
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": self.max_tokens,
                }
            )

        return self._post_text(url, payload, chat=self.api == "chat")

    def complete_prefill(self, prompt: str) -> str:
        """Completion on a raw prefix. Magpie uses this for an empty user turn."""
        url = f"{self.base_url}/completions"
        payload = self._thinking_payload(
            {
                "model": self.model,
                "prompt": prompt,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
            }
        )
        # The prefix is the empty user turn. Do not send a thinking flag.
        payload.pop("chat_template_kwargs", None)
        return self._post_text(url, payload, chat=False)

    def _post_text(self, url: str, payload: dict, chat: bool) -> str:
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
                if chat:
                    return _chat_message_text(choice, keep_reasoning=self.thinking_on)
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


def _chat_message_text(choice: dict, keep_reasoning: bool) -> str:
    """Join thinking text and the answer when this job asked for a long trace."""
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    if not keep_reasoning:
        return content
    reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    if reasoning and content:
        if content.lower().startswith("answer:"):
            return f"{reasoning}\n{content}"
        return f"{reasoning}\nAnswer: {content}"
    return content or reasoning


def cache_key(args: argparse.Namespace, item: DistillItem, sample: int, prompt: str | None = None) -> str:
    payload = {
        "source": args.source,
        "teacher": args.model,
        "api": args.api,
        "prompt": prompt if prompt is not None else item.prompt,
        "sample": sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "trace": getattr(args, "trace", "none"),
        "thinking": bool(getattr(args, "enable_thinking", False)),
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
    if args.data_op == "star":
        if not args.student_model:
            raise SystemExit("--data-op star needs --student-model")
        from experiments.distill.train_extra import star_keep

        graded = []
        for item in items:
            for text in _student_samples(args.student_model, item.prompt, args.samples_per_prompt, max(args.temperature, 0.7)):
                graded.append(
                    {
                        "prompt": item.prompt,
                        "response": text,
                        "correct": score_response(item, text),
                        "source": "student",
                        "task": item.task,
                        "answers": list(item.answers),
                        "difficulty": item.difficulty,
                        "variant": item.variant,
                    }
                )
        records.extend(star_keep(graded))
        items = []
    elif args.data_op in ("rewrite", "textbook", "self_instruct", "difficulty"):
        records.extend(_data_op_records(args, items, teacher))
        items = []
    elif args.data_op == "magpie":
        records.extend(_magpie_records(args, teacher))
        items = []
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
            samples = _teacher_samples(args, teacher, item)

        # Determine valid responses based on scoring
        if scoring == "none":
            valids = samples[:]  # all are valid
        else:
            valids = [s for s in samples if s[2]]

        if selection == "pairs":
            graded = [
                {
                    "prompt": item.prompt,
                    "response": response,
                    "correct": correct,
                    "source": args.source,
                    "task": item.task,
                    "answers": list(item.answers),
                    "difficulty": item.difficulty,
                }
                for _sample, response, correct in samples
            ]
            graded.append(
                {
                    "prompt": item.prompt,
                    "response": item.answers[0],
                    "correct": True,
                    "source": "answer",
                    "task": item.task,
                    "answers": list(item.answers),
                    "difficulty": item.difficulty,
                }
            )
            if args.student_model:
                # Teacher temperature may be 0. Rejected samples still need variation.
                student_temp = args.temperature if args.temperature and args.temperature > 0 else 0.8
                for text in _student_samples(args.student_model, item.prompt, args.samples_per_prompt, student_temp):
                    graded.append(
                        {
                            "prompt": item.prompt,
                            "response": text,
                            "correct": score_response(item, text),
                            "source": "student",
                            "task": item.task,
                            "answers": list(item.answers),
                            "difficulty": item.difficulty,
                        }
                    )
            from experiments.distill.preferences import build_preference_pairs

            for pair in build_preference_pairs(graded):
                pair["response"] = pair["chosen"]
                pair["correct"] = True
                pair["source"] = args.source
                records.append(pair)
            continue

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

    from experiments.distill.data_ops import curriculum_order
    from experiments.distill.readiness import filter_quality, prompt_diversity

    if args.data_op == "curriculum":
        records = curriculum_order(records)

    max_chars = int(getattr(args, "max_response_chars", 256) or 256)
    max_words = int(getattr(args, "max_response_words", 48) or 48)
    records, quality = filter_quality(records, max_chars=max_chars, max_words=max_words)
    if args.data_op == "star" and not records:
        raise SystemExit("star kept no correct student samples; not falling back to gold")
    if selection == "pairs" and not records:
        raise SystemExit("preference pairs were empty; no prompt had both a correct and an incorrect sample")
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
        "trace": getattr(args, "trace", "none"),
        "thinking": bool(getattr(args, "enable_thinking", False)),
        "teacher_policy": getattr(args, "teacher_policy", "mix"),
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


_STUDENT_CACHE: dict = {}


def _teacher_names(args) -> list[str]:
    names = [part.strip() for part in str(getattr(args, "teachers", "") or "").split(",") if part.strip()]
    if names:
        return names
    return [str(args.model)]


def _sent_prompt(args, item: DistillItem) -> str:
    if getattr(args, "trace", "none") == "short":
        from experiments.distill.augment import short_cot_prompt

        return short_cot_prompt(item.prompt)
    return item.prompt


def _grade_generated(args, item: DistillItem, response: str) -> bool:
    if getattr(args, "trace", "none") == "none":
        return score_response(item, response)
    from experiments.distill.augment import graded_answer

    return score_response(item, graded_answer(response))


def _keep_trace(args, response: str, correct: bool) -> str | None:
    """Long traces stay only when the final answer is correct and under the cap."""
    if getattr(args, "trace", "none") != "long":
        return response
    from experiments.distill.augment import trace_within_cap, trim_trace

    cap = int(getattr(args, "trace_max_chars", 1200) or 0)
    budget = int(getattr(args, "trace_max_tokens", 0) or 0)
    if budget <= 0:
        budget = int(getattr(args, "max_tokens", 0) or 0)
    if not correct or not trace_within_cap(response, cap, budget):
        return None
    return trim_trace(response, cap)


def _local_is_cached(args, item: DistillItem, names: list[str], prompt: str) -> bool:
    for sample_idx in range(args.samples_per_prompt):
        for name in names:
            key = cache_key(args, item, sample_idx, prompt=f"{name}\n{prompt}")
            if cached_response(args.cache_dir, key) is None:
                return False
    return True


def _cached_complete(args, teacher, item: DistillItem, sample_idx: int, model_name: str, prompt: str) -> str:
    from experiments.distill.augment import is_router_teacher

    key = cache_key(args, item, sample_idx, prompt=f"{model_name}\n{prompt}")
    response = cached_response(args.cache_dir, key)
    if response is not None:
        return response
    if is_router_teacher(model_name):
        previous = teacher.model
        teacher.model = model_name
        try:
            response = teacher.complete(prompt)
        finally:
            teacher.model = previous
    else:
        response = _local_complete(model_name, prompt, float(args.temperature or 0.0), int(args.max_tokens))
    store_cache(args.cache_dir, key, response)
    return response


def _finish_sample(args, sample_idx: int, response: str, correct: bool) -> tuple[int, str, bool] | None:
    kept = _keep_trace(args, response, correct)
    if kept is None:
        return None
    graded = True if args.trace == "long" else correct
    return (sample_idx, kept, graded)


def _teacher_samples(args, teacher, item: DistillItem) -> list[tuple[int, str, bool]]:
    from experiments.distill.augment import is_router_teacher, select_teacher_answer

    prompt = _sent_prompt(args, item)
    names = _teacher_names(args)
    if len(names) == 1:
        samples = []
        for sample_idx in range(args.samples_per_prompt):
            response = _cached_complete(args, teacher, item, sample_idx, names[0], prompt)
            correct = _grade_generated(args, item, response)
            row = _finish_sample(args, sample_idx, response, correct)
            if row is not None:
                samples.append(row)
        return samples

    router = [name for name in names if is_router_teacher(name)]
    local = [name for name in names if not is_router_teacher(name)]
    by_sample: dict[int, list[dict]] = {i: [] for i in range(args.samples_per_prompt)}
    for sample_idx in by_sample:
        for name in router:
            text = _cached_complete(args, teacher, item, sample_idx, name, prompt)
            by_sample[sample_idx].append(
                {"teacher": name, "response": text, "correct": _grade_generated(args, item, text)}
            )

    def _fill_local() -> None:
        for sample_idx in by_sample:
            for name in local:
                text = _cached_complete(args, teacher, item, sample_idx, name, prompt)
                by_sample[sample_idx].append(
                    {"teacher": name, "response": text, "correct": _grade_generated(args, item, text)}
                )

    if local:
        # A warm cache must not unload Qwen. Later teacher jobs still need it.
        if _local_is_cached(args, item, local, prompt):
            _fill_local()
        else:
            _with_router_freed(args, _fill_local)
    samples = []
    for sample_idx, candidates in by_sample.items():
        chosen = select_teacher_answer(
            candidates,
            str(getattr(args, "teacher_policy", "mix")),
            float(getattr(args, "mix_ratio", 0.5)),
            item.answers[0] if item.answers else "",
            index=sample_idx,
        )
        if chosen is None:
            continue
        row = _finish_sample(args, sample_idx, str(chosen["response"]), bool(chosen.get("correct")))
        if row is not None:
            samples.append(row)
    return samples


def _with_router_freed(args, fn):
    """Unload Qwen while a local teacher runs, then load it again for later jobs.

    The screen window still unloads Qwen when teacher generation ends.
    """
    from experiments.distill.teacher_vram import load_model, model_status, router_root, unload_model

    root = ""
    model_id = str(getattr(args, "model", "") or "")
    base = str(getattr(args, "base_url", "") or "")
    was_loaded = False
    if base and model_id and "/" not in model_id:
        root = router_root(base)
        try:
            was_loaded = model_status(root, model_id) == "loaded"
        except Exception:
            was_loaded = False
        if was_loaded:
            unload_model(root, model_id)
    try:
        return fn()
    finally:
        _release_local_teachers()
        if was_loaded and root:
            load_model(root, model_id)


def _release_local_teachers() -> None:
    _STUDENT_CACHE.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _local_complete(model_name: str, prompt: str, temperature: float, max_new: int) -> str:
    """One full reply from a local HF teacher. The reply is not cut to the first line."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cached = _STUDENT_CACHE.get(model_name)
    if cached is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        cached = (model, tokenizer, device)
        _STUDENT_CACHE[model_name] = cached
    model, tokenizer, device = cached
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        rendered = prompt
    encoded = tokenizer(rendered, return_tensors="pt").to(device)
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max(1, int(max_new)),
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
        )
    width = int(encoded["input_ids"].shape[1])
    return tokenizer.decode(generated[0][width:], skip_special_tokens=True).strip()


def _magpie_records(args, teacher) -> list[dict]:
    """Ask for user queries from an empty user turn, then answer the ones we keep."""
    from experiments.distill.augment import (
        MAGPIE_USER_PREFIX,
        dedupe_queries,
        drop_contaminated,
        extract_magpie_query,
        read_forbidden_file,
    )

    if teacher is None:
        raise SystemExit("--data-op magpie needs --source teacher")
    count = int(getattr(args, "magpie_n", 0) or 0) or int(args.n or 0) or 8
    queries = []
    for index in range(count):
        key = cache_key(
            args,
            DistillItem(prompt="magpie", answers=(), task="magpie", difficulty=0, variant="gold"),
            index,
            prompt=f"magpie\n{MAGPIE_USER_PREFIX}\n{index}",
        )
        text = cached_response(args.cache_dir, key)
        if text is None:
            text = teacher.complete_prefill(MAGPIE_USER_PREFIX)
            store_cache(args.cache_dir, key, text)
        query = extract_magpie_query(text)
        if query:
            queries.append(query)
    queries = dedupe_queries(queries)
    forbidden = read_forbidden_file(getattr(args, "forbidden_file", None))
    queries = drop_contaminated(queries, forbidden, n=8)
    records = []
    for query in queries:
        answer = teacher.complete(query)
        if not answer.strip():
            continue
        records.append(
            {
                "prompt": query,
                "response": answer,
                "task": "magpie",
                "difficulty": 0,
                "variant": "gold",
                "answers": [answer],
                "correct": True,
                "source": "teacher",
                "teacher": args.model,
                "data_op": "magpie",
            }
        )
    return _verify_generated(args, records, teacher)


def answer_line(text: str) -> str:
    """First non-empty line. These prompts ask for one output line.

    The base model often writes the answer, then another ``Input:`` block.
    The grader scores the answer line. Later lines are not a second answer.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _student_samples(model_name: str, prompt: str, n: int, temperature: float) -> list[str]:
    """Sample a local student. Keep the first output line of each sample."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cached = _STUDENT_CACHE.get(model_name)
    if cached is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        cached = (model, tokenizer, device)
        _STUDENT_CACHE[model_name] = cached
    model, tokenizer, device = cached
    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    texts = []
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=32,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            num_return_sequences=max(1, n),
            pad_token_id=tokenizer.pad_token_id,
        )
    prompt_width = int(encoded["input_ids"].shape[1])
    for row in generated:
        texts.append(answer_line(tokenizer.decode(row[prompt_width:], skip_special_tokens=True)))
    return [text for text in texts if text]


def _data_op_records(args, items, teacher) -> list[dict]:
    """Teacher recipes. A row is kept only when the grader accepts the answer."""
    from experiments.distill.data_ops import (
        difficulty_filter,
        parse_qa_block,
        rewrite_prompt,
        self_instruct_prompt,
        textbook_prompt,
    )

    if teacher is None:
        raise SystemExit(f"--data-op {args.data_op} needs --source teacher")
    records = []
    if args.data_op == "difficulty":
        for item in items:
            teacher_text = teacher.complete(item.prompt)
            student_text = ""
            if args.student_model:
                sampled = _student_samples(args.student_model, item.prompt, 1, args.temperature)
                student_text = sampled[0] if sampled else ""
            row = {
                "prompt": item.prompt,
                "response": teacher_text,
                "task": item.task,
                "difficulty": item.difficulty,
                "variant": item.variant,
                "answers": list(item.answers),
                "source": "teacher",
                "teacher": args.model,
                "teacher_correct": score_response(item, teacher_text),
                "student_correct": score_response(item, student_text) if student_text else False,
                "correct": score_response(item, teacher_text),
                "data_op": "difficulty",
            }
            records.append(row)
        return difficulty_filter(records, keep=args.difficulty_keep)
    if args.data_op == "textbook":
        task = items[0].task if items else "add"
        text = teacher.complete(textbook_prompt(task, n=max(1, len(items))))
        for row in parse_qa_block(text):
            row.update({"task": task, "source": "teacher", "answers": [row["response"]], "correct": True, "data_op": "textbook"})
            records.append(row)
        return _verify_generated(args, records, teacher)
    for item in items:
        if args.data_op == "rewrite":
            prompt = rewrite_prompt(item.prompt, item.answers[0])
        else:
            prompt = self_instruct_prompt(item.prompt, item.answers[0])
        text = teacher.complete(prompt)
        parsed = parse_qa_block(text)
        if args.data_op == "self_instruct":
            # A new exercise must parse. Do not keep the example prompt
            # when the raw reply merely mentions the example answer.
            candidates = [
                row
                for row in parsed
                if row["prompt"].strip() and row["prompt"].strip() != item.prompt.strip()
            ]
        else:
            candidates = parsed or [{"prompt": item.prompt, "response": text}]
        for row in candidates:
            answer = row["response"]
            # Rewrites must still satisfy the original grader. Expanded prompts
            # must carry an answer the block itself states; the original item
            # grader is used when the prompt was not replaced.
            if row["prompt"] == item.prompt:
                ok = score_response(item, answer)
                answers = list(item.answers)
                prompt_out = item.prompt
            else:
                ok = bool(answer.strip())
                answers = [answer]
                prompt_out = row["prompt"]
            if not ok:
                continue
            records.append(
                {
                    "prompt": prompt_out,
                    "response": answer,
                    "task": item.task,
                    "difficulty": item.difficulty,
                    "variant": item.variant,
                    "answers": answers,
                    "correct": True,
                    "source": "teacher",
                    "teacher": args.model,
                    "data_op": args.data_op,
                }
            )
    if args.data_op == "self_instruct":
        return _verify_generated(args, records, teacher)
    return records


def _verify_generated(args, records: list[dict], teacher) -> list[dict]:
    """Drop textbook, self-instruct, and Magpie rows an independent check rejects."""
    from experiments.distill.verify import filter_verified

    mode = str(getattr(args, "verify_mode", "auto") or "auto")
    k = int(getattr(args, "verify_k", 3) or 3)
    temperature = float(getattr(args, "temperature", 0.0) or 0.0)
    return filter_verified(records, mode, teacher, k=k, temperature=temperature)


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
