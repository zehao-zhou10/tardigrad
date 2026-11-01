#!/usr/bin/env python3
"""Evaluate a served model on procedurally generated reasoning tasks.

This is deliberately not MMLU. MMLU asks whether the model has stored a fact;
at 100M parameters the answer is mostly no, and that tells you nothing about
whether it can use the context in front of it. The tasks here put the rule or
the facts in the prompt, use nonce entities, and report:

    task x difficulty x context variant -> accuracy

so the useful signals are visible:

* gold context vs no context: does the model read the prompt?
* counterfactual vs gold: does the answer follow a changed fact?
* accuracy vs length: where does the horizon cliff start?
* refusal rate: does it say "unknown" when the context lacks the answer?

Examples
--------
Against a local llama.cpp server:

    scripts/eval_model.py --base-url http://127.0.0.1:8081/v1 \
        --model "TardiGrad 100M" --tasks multihop,refusal --n 20

Against a custom JSONL suite (one object per line):

    scripts/eval_model.py --base-url ... --model ... --data eval/suite.jsonl

JSONL fields: ``prompt`` (or ``input``), ``answers`` (list), ``task``,
``difficulty``, ``variant``, ``expect_refusal``, ``match``
(``exact``/``contains``/``number``/``refusal``).

No third-party dependencies: it talks to any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tardigrad.eval import (  # noqa: E402
    DEFAULT_LENGTHS,
    TASK_INSTRUCTIONS,
    Example,
    Item,
    aggregate,
    build_suite,
    context_utilization,
    counterfactual_shift,
    evaluate_items,
    paired_counterfactual,
)


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def resolve_model(base_url: str, model: str | None, api_key: str | None) -> str:
    if model:
        return model
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=30) as response:
        payload = json.load(response)
    models = payload.get("data") or payload.get("models") or []
    if not models:
        raise SystemExit("server returned no models; pass --model")
    first = models[0]
    if isinstance(first, str):
        return first
    return first.get("id") or first.get("model") or first.get("name")


def make_completer(
    base_url: str,
    model: str,
    api: str,
    api_key: str | None,
    max_tokens: int,
    temperature: float,
    stop: list[str],
    timeout: float,
):
    url = base_url.rstrip("/") + ("/completions" if api == "completion" else "/chat/completions")

    def complete(prompt: str) -> str:
        if api == "completion":
            payload = {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stop": stop,
            }
        else:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }

        last_error: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    body = json.load(response)
                choice = body["choices"][0]
                if api == "completion":
                    return (choice.get("text") or "").strip()
                return (choice.get("message", {}).get("content") or "").strip()
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                last_error = exc
            time.sleep(0.5 * (2**attempt))
        raise RuntimeError(str(last_error) if last_error else "request failed")

    return complete


def load_jsonl(path: Path) -> list[Item]:
    items: list[Item] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: {exc}") from exc
            answers = obj.get("answers") or ([obj["answer"]] if "answer" in obj else [])
            if isinstance(answers, str):
                answers = [answers]
            if not answers:
                raise SystemExit(f"{path}:{line_no}: missing answers")
            task = obj.get("task", "custom")
            example = Example(
                task=task,
                difficulty=int(obj.get("difficulty", 1)),
                variant=obj.get("variant", "plain"),
                input=obj.get("input", ""),
                answers=tuple(str(a) for a in answers),
                expect_refusal=bool(obj.get("expect_refusal", False)),
                meta={"match": obj.get("match", "")},
            )
            prompt = obj.get("prompt")
            if not prompt:
                instruction = TASK_INSTRUCTIONS.get(task, "Follow the examples.")
                prompt = f"{instruction}\n\nInput: {example.input}\nOutput:"
            items.append(Item(example, prompt))
    return items


def print_table(rows: list[dict]) -> None:
    header = f"{'task':<10} {'len':>3} {'variant':<15} {'n':>4} {'acc':>6} {'95% CI':>14} {'refuse':>7}"
    print(header)
    print("-" * len(header))
    for row in rows:
        ci = f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
        print(
            f"{row['task']:<10} {row['difficulty']:>3} {row['variant']:<15} "
            f"{row['n']:>4} {row['accuracy']:>6.2f} {ci:>14} {row['refusal_rate']:>7.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default=None, help="model id; default: first from /v1/models")
    ap.add_argument("--api", default="completion", choices=["completion", "chat"])
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--tasks", default="copy,reverse,sort,add,rule,multihop,refusal")
    ap.add_argument("--variants", default="gold,shuffled,none,counterfactual")
    ap.add_argument("--lengths", default=None, help="comma-separated difficulties; default per task")
    ap.add_argument("--n", type=int, default=20, help="examples per task/length/variant cell")
    ap.add_argument("--shots", type=int, default=3, help="few-shot examples in the prompt")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stop", default="\n", help="comma-separated stop strings")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=None, help="custom JSONL suite")
    ap.add_argument("--out", type=Path, default=Path("out/eval/results.json"))
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    ap.add_argument("--list-tasks", action="store_true")
    args = ap.parse_args()

    if args.list_tasks:
        for task, lengths in DEFAULT_LENGTHS.items():
            print(f"{task:<10} default lengths {list(lengths)}")
        return

    if args.data:
        items = load_jsonl(args.data)
    else:
        tasks = parse_csv(args.tasks)
        lengths = [int(x) for x in parse_csv(args.lengths)] if args.lengths else None
        items = build_suite(
            tasks=tasks,
            lengths=lengths,
            variants=parse_csv(args.variants),
            n=args.n,
            shots=args.shots,
            seed=args.seed,
        )

    print(f"{len(items)} items")
    if args.dry_run:
        print("\n--- first prompt ---\n")
        print(items[0].prompt)
        print("\n--- expected ---")
        print(items[0].example.answers)
        return

    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    model = resolve_model(base_url, args.model, args.api_key)
    print(f"model: {model}  api: {args.api}  url: {base_url}")

    complete = make_completer(
        base_url=base_url,
        model=model,
        api=args.api,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=parse_csv(args.stop),
        timeout=args.timeout,
    )

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, total // 10) == 0:
            print(f"  {done}/{total}", file=sys.stderr)

    results = evaluate_items(items, complete, progress=progress)
    rows = aggregate(results)
    utilization = context_utilization(rows)
    counterfactual = counterfactual_shift(rows)
    paired = paired_counterfactual(results)

    print()
    print_table(rows)

    if utilization:
        print("\ncontext utilization (gold - none):")
        for row in utilization:
            print(
                f"  {row['difficulty']} hop(s): "
                f"{row['gold_accuracy']:.2f} - {row['none_accuracy']:.2f} "
                f"= {row['delta']:+.2f}"
            )

    if counterfactual:
        print("\ncounterfactual (cf - gold):")
        for row in counterfactual:
            print(
                f"  {row['difficulty']} hop(s): "
                f"{row['counterfactual_accuracy']:.2f} - {row['gold_accuracy']:.2f} "
                f"= {row['delta']:+.2f}"
            )

    if paired["n"]:
        n = paired["n"]
        print(
            f"\npaired counterfactual: n={n}  "
            f"both {paired['both_correct']/n:.2f}  "
            f"gold-only {paired['gold_only']/n:.2f}  "
            f"cf-only {paired['counterfactual_only']/n:.2f}  "
            f"neither {paired['neither']/n:.2f}  "
            f"answer-changed {paired['answer_changed']/n:.2f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "config": {
                    "base_url": base_url,
                    "model": model,
                    "api": args.api,
                    "tasks": None if args.data else parse_csv(args.tasks),
                    "variants": None if args.data else parse_csv(args.variants),
                    "lengths": args.lengths,
                    "n": args.n,
                    "shots": args.shots,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "data": str(args.data) if args.data else None,
                },
                "aggregates": rows,
                "context_utilization": utilization,
                "counterfactual_shift": counterfactual,
                "paired_counterfactual": paired,
                "results": [r.__dict__ for r in results],
            },
            indent=2,
        )
    )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
