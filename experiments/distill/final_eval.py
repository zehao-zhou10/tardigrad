#!/usr/bin/env python3
"""One-time finalist comparison against SmolLM2.

Run this with ``scripts/final_eval.sh``. A distill screen must not call it.
The screen sets ``TARDIGRAD_DISTILL_SCREEN=1``, and this entry point exits
when that variable is set.

The harness is Hugging Face lighteval, pinned to 0.11.0, in a side virtualenv.
The distill image is unchanged. Every model uses the same tasks, the same
few-shot counts, and the chat template. That is the SmolLM2-135M-Instruct
protocol. The base-model card did not use the chat template.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Sequence

from experiments.distill.readiness import word_ngrams
from experiments.distill.stats import paired_bootstrap, seed_mean_interval, sign_test

SCREEN_ENV = "TARDIGRAD_DISTILL_SCREEN"
HARNESS = "lighteval"
HARNESS_VERSION = "0.11.0"
NGRAM = 13
TASKS_PATH = Path(__file__).with_name("smollm_tasks.py")
TEXT_KEYS = (
    "prompt",
    "response",
    "text",
    "question",
    "chosen",
    "rejected",
    "output",
    "completion",
    "answer",
    "query",
    "instruction",
)

# Card percentages converted to fractions. Instruct numbers use the chat
# template. Base numbers do not. They are a setup check, not the result.
CARD_INSTRUCT = {
    "hellaswag": 0.409,
    "arc_average": 0.373,
    "piqa": 0.663,
    "mmlu": 0.293,
    "gsm8k": 0.014,
    "ifeval": 0.299,
}
CARD_BASE = {
    "hellaswag": 0.421,
    "arc_average": 0.439,
    "piqa": 0.684,
    "mmlu": 0.315,
    "commonsense_qa": 0.339,
    "winogrande": 0.513,
    "openbookqa": 0.346,
    "gsm8k": 0.014,
}

GAPS = [
    "MT-Bench is omitted. It needs an LLM judge.",
    "BBH, TriviaQA, and MMLU-Pro are on the SmolLM task list and are not in this suite. The card MMLU number is cloze, which this suite runs.",
    "lighteval 0.11 has no metric named loglikelihood_acc_norm_nospace. acc_norm is character-length normalization that ignores one leading space.",
    "lighteval 0.11 drops few-shot truncation. The old fourth task-string field and the truncate_fewshots config field are both gone. GSM8K keeps all 5 shots. Those shots fit in 2048 tokens.",
    "With the chat template on, generation stops at EOS. Task stop strings are not applied. Current lighteval does this when the instruct flag is on.",
    "The SmolLM2-135M base card did not use the chat template. Compare models to each other. Use the base card only as a setup check.",
    "PIQA uses lighteval/piqa and Winogrande uses the winogrande parquet mirror. The original dataset scripts do not load on datasets 5.",
    "HellaSwag uses the hellaswag parquet repo. The pinned Rowan revision is not on the Hub.",
    "HellaSwag, PIQA, Winogrande, OpenBookQA, and CommonsenseQA use the validation split. That is the split in the SmolLM task file.",
    "The instruct card does not publish Winogrande, OpenBookQA, or CommonsenseQA.",
    "ARC-Easy and ARC-Challenge are separate rows. arc_average is their unweighted mean, which is the card's ARC number.",
    "The IFEval headline is the mean of prompt-level and instruction-level strict accuracy.",
    "lighteval 0.11 hashes prompt text with xxhash. xxhash 3 requires bytes. The runner encodes the text before that hash. The hash is not a score.",
]

TASK_SPECS: list[dict] = [
    {
        "id": "mmlu",
        "lighteval": "custom|mmlu|0",
        "fewshot": 0,
        "split": "test",
        "metric": "acc_norm",
        "full_n": 14042,
        "prompt": "cloze; choices are hidden; continuation has a leading space",
        "choices": 4,
    },
    {
        "id": "arc_easy",
        "lighteval": "custom|arc:easy|0",
        "fewshot": 0,
        "split": "test",
        "metric": "acc_norm",
        "full_n": 2376,
        "prompt": "Question: {question}\\nAnswer: plus a leading space on each choice",
        "choices": 4,
    },
    {
        "id": "arc_challenge",
        "lighteval": "custom|arc:challenge|0",
        "fewshot": 0,
        "split": "test",
        "metric": "acc_norm",
        "full_n": 1172,
        "prompt": "Question: {question}\\nAnswer: plus a leading space on each choice",
        "choices": 4,
    },
    {
        "id": "hellaswag",
        "lighteval": "custom|hellaswag|0",
        "fewshot": 0,
        "split": "validation",
        "metric": "acc_norm",
        "full_n": 10042,
        "prompt": "activity label plus context; WikiHow [title] markers removed",
        "choices": 4,
    },
    {
        "id": "piqa",
        "lighteval": "custom|piqa|0",
        "fewshot": 0,
        "split": "validation",
        "metric": "acc_norm",
        "full_n": 1838,
        "prompt": "Question: {goal}\\nAnswer: plus a leading space on each solution",
        "choices": 2,
    },
    {
        "id": "winogrande",
        "lighteval": "custom|winogrande|0",
        "fewshot": 0,
        "split": "validation",
        "metric": "acc_norm",
        "full_n": 1267,
        "prompt": "sentence before the blank; each option fills the blank",
        "choices": 2,
    },
    {
        "id": "openbookqa",
        "lighteval": "custom|openbook_qa|0",
        "fewshot": 0,
        "split": "validation",
        "metric": "acc_norm",
        "full_n": 500,
        "prompt": "question stem only; choices have a leading space",
        "choices": 4,
    },
    {
        "id": "commonsense_qa",
        "lighteval": "custom|commonsense_qa|0",
        "fewshot": 0,
        "split": "validation",
        "metric": "acc_norm",
        "full_n": 1221,
        "prompt": "the question text; choices have a leading space",
        "choices": 5,
    },
    {
        "id": "gsm8k",
        "lighteval": "custom|gsm8k|5",
        "fewshot": 5,
        "split": "test",
        "metric": "qem",
        "full_n": 1319,
        "prompt": "Question: {question}\\nAnswer:; 5 shots from train; stop Question:; 256 new tokens",
        "choices": 1,
        "generation_size": 256,
    },
    {
        "id": "ifeval",
        "lighteval": "extended|ifeval|0",
        "fewshot": 0,
        "split": "train",
        "metric": "ifeval_strict_avg",
        "full_n": 541,
        "prompt": "the instruction prompt; strict prompt and instruction accuracy",
        "choices": 1,
        "generation_size": 1280,
    },
]

SPEC_BY_ID = {spec["id"]: spec for spec in TASK_SPECS}
MC_TASKS = {
    "mmlu",
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
    "openbookqa",
    "commonsense_qa",
}


def assert_not_invoked_by_screen() -> None:
    """Exit when a distill screen started this process."""
    if os.environ.get(SCREEN_ENV) == "1":
        raise SystemExit(
            "This is a one-time finalist evaluation. A distill screen must not call it."
        )


def hellaswag_preprocess(text: str) -> str:
    """Drop WikiHow title markers. This matches the SmolLM HellaSwag prompt."""
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_query(activity_label: str, ctx_a: str, ctx_b: str) -> str:
    ctx = f"{ctx_a} {ctx_b.capitalize()} "
    return hellaswag_preprocess(f"{activity_label}: {ctx}")


def hellaswag_choices(endings: Sequence[str]) -> list[str]:
    return [" " + hellaswag_preprocess(ending) for ending in endings]


def arc_query(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def piqa_query(goal: str) -> str:
    return f"Question: {goal}\nAnswer:"


def openbook_query(question_stem: str) -> str:
    return question_stem


def commonsense_query(question: str) -> str:
    return question


def mmlu_cloze_instruction(subject: str) -> str:
    topic = subject.replace("_", " ")
    return f"The following are questions about {topic}.\n"


def mmlu_cloze_query(subject: str, question: str) -> str:
    """Cloze MMLU. The choices stay out of the query."""
    return f"{mmlu_cloze_instruction(subject)}Question: {question}\nAnswer:"


def gsm8k_query(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def winogrande_parts(sentence: str, option1: str, option2: str, answer) -> tuple[str, list[str], int]:
    query, end = sentence.split("_", 1)
    end = end.strip()
    choices = [f"{option1} {end}", f"{option2} {end}"]
    if answer is None or answer == "":
        gold = -1
    else:
        gold = int(answer) - 1
    return query, choices, gold


def group_label(label: str) -> str:
    """Fold ``name/seed-N`` into one group. Other labels stay alone."""
    marker = "/seed-"
    if marker in label:
        return label.split(marker, 1)[0]
    return label


def binomial_se(p: float, n: int) -> float:
    if n <= 0:
        return 0.0
    p = min(1.0, max(0.0, float(p)))
    return math.sqrt(p * (1.0 - p) / n)


def sanity(task_id: str, score: float | None, n: int | None) -> str:
    """Flag a smoke score that cannot be a real 135M result."""
    if score is None or n is None:
        return "missing"
    if task_id == "gsm8k":
        if 0.0 <= score <= 0.5:
            return "ok"
        return "gsm8k score is above 0.5; check the metric"
    if task_id == "ifeval":
        if 0.0 <= score <= 0.95:
            return "ok"
        return "ifeval score is above 0.95; check the metric"
    if task_id in MC_TASKS and n >= 15 and (score <= 0.0 or score >= 1.0):
        return "multiple-choice score is 0 or 1; check the prompt or the metric"
    if not 0.0 <= score <= 1.0:
        return "score is outside 0 to 1"
    return "ok"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def item_score(task_id: str, metric: dict) -> float | None:
    if task_id == "ifeval":
        prompt = metric.get("prompt_level_strict_acc")
        inst = metric.get("inst_level_strict_acc")
        if prompt is None or inst is None:
            return None
        if isinstance(inst, list):
            inst_mean = _mean([float(x) for x in inst]) if inst else 0.0
        else:
            inst_mean = float(inst)
        return 0.5 * (float(prompt) + inst_mean)
    name = SPEC_BY_ID[task_id]["metric"]
    if name not in metric:
        return None
    value = metric[name]
    if isinstance(value, list):
        return None
    return float(value)


def corpus_from_aggregated(task_id: str, metrics: dict) -> tuple[float | None, float | None]:
    if task_id == "ifeval":
        prompt = metrics.get("prompt_level_strict_acc")
        inst = metrics.get("inst_level_strict_acc")
        if prompt is None or inst is None or isinstance(inst, list):
            return None, None
        return 0.5 * (float(prompt) + float(inst)), None
    name = SPEC_BY_ID[task_id]["metric"]
    if name not in metrics or isinstance(metrics[name], list):
        return None, None
    stderr = metrics.get(f"{name}_stderr")
    stderr_f = None if stderr is None else float(stderr)
    if stderr_f is not None and math.isnan(stderr_f):
        stderr_f = None
    return float(metrics[name]), stderr_f


def spec_for_task_name(task_name: str) -> str | None:
    if task_name in SPEC_BY_ID:
        return task_name
    for spec in TASK_SPECS:
        if spec["lighteval"] == task_name:
            return spec["id"]
    parts = task_name.split("|")
    token = parts[1] if len(parts) >= 2 else task_name
    for spec in sorted(TASK_SPECS, key=lambda row: len(row["lighteval"]), reverse=True):
        key = spec["lighteval"].split("|")[1]
        if key == token:
            return spec["id"]
    return None


def estimate_runtime(measured: dict[str, dict], n_models: int = 2, load_seconds: float = 0.0) -> dict:
    """Scale limited model time to the full split.

    ``measured[task]`` has ``seconds`` and ``n``. ``n_models`` copies of a
    135M checkpoint cost ``n_models`` times one checkpoint, plus one load each.
    """
    rows = []
    total = 0.0
    for spec in TASK_SPECS:
        row = measured.get(spec["id"]) or {}
        seconds = row.get("seconds")
        n = row.get("n") or 0
        if seconds is None or n <= 0:
            rows.append({"id": spec["id"], "full_n": spec["full_n"], "seconds": None})
            continue
        est = float(seconds) * (spec["full_n"] / n)
        total += est
        rows.append(
            {
                "id": spec["id"],
                "smoke_n": n,
                "smoke_seconds": seconds,
                "full_n": spec["full_n"],
                "seconds": est,
            }
        )
    one = total + max(0.0, load_seconds)
    copies = max(1, int(n_models))
    return {
        "seconds_one_model": one,
        "hours_one_model": one / 3600.0,
        "n_models": copies,
        "seconds_n_models": one * copies,
        "hours_n_models": one * copies / 3600.0,
        "load_seconds": load_seconds,
        "tasks": rows,
        "note": (
            "Each figure scales measured model time by full_n / smoke_n and adds one load. "
            "A second 135M checkpoint costs the same again. Dataset download time is not included."
        ),
    }


def collect_train_docs(paths: Sequence[Path]) -> list[dict]:
    """Read jsonl text fields. Skip checkpoint trees and the final-eval output."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            continue
        if path.is_dir():
            files.extend(sorted(path.rglob("*.jsonl")))
        elif path.suffix == ".jsonl":
            files.append(path)
    docs = []
    for file in files:
        parts = set(file.parts)
        if "runs" in parts or "final_eval" in parts:
            continue
        with file.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                bits = [str(obj[key]) for key in TEXT_KEYS if obj.get(key)]
                text = " ".join(bits).strip()
                if not text:
                    continue
                docs.append({"source": f"{file}:{line_no}", "text": text})
    return docs


def ngram_overlap(train_docs: Sequence[dict], bench_items: Sequence[dict], n: int = NGRAM, list_limit: int = 100) -> dict:
    """Flag train rows that share an n-gram with a benchmark item."""
    gram_to_items: dict[str, list[str]] = {}
    for item in bench_items:
        for gram in word_ngrams(item.get("text") or "", n):
            gram_to_items.setdefault(gram, []).append(str(item.get("id")))
    flagged = []
    train_hits = 0
    bench_hits: set[str] = set()
    for doc in train_docs:
        hit_items: set[str] = set()
        hit_grams = 0
        for gram in word_ngrams(doc.get("text") or "", n):
            owners = gram_to_items.get(gram)
            if not owners:
                continue
            hit_grams += 1
            hit_items.update(owners)
        if not hit_items:
            continue
        train_hits += 1
        bench_hits.update(hit_items)
        if len(flagged) < list_limit:
            flagged.append(
                {
                    "source": doc.get("source"),
                    "n_hit_grams": hit_grams,
                    "benchmark_ids": sorted(hit_items)[:20],
                }
            )
    per_task: dict[str, int] = {}
    for item in bench_items:
        if str(item.get("id")) in bench_hits:
            task = str(item.get("task") or "unknown")
            per_task[task] = per_task.get(task, 0) + 1
    return {
        "method": f"{n}-gram word overlap",
        "ngram": n,
        "n_train": len(train_docs),
        "n_benchmark": len(bench_items),
        "n_train_flagged": train_hits,
        "n_benchmark_flagged": len(bench_hits),
        "flagged_per_task": per_task,
        "flagged": flagged,
        "list_truncated": train_hits > len(flagged),
    }


def benchmark_row_text(task_id: str, row: dict) -> str:
    """Join the fields a leaked training row could copy."""
    if task_id == "mmlu":
        choices = " ".join(row.get("choices") or [])
        return f"{row.get('question') or ''} {choices}"
    if task_id in {"arc_easy", "arc_challenge"}:
        choices = " ".join((row.get("choices") or {}).get("text") or [])
        return f"{row.get('question') or ''} {choices}"
    if task_id == "hellaswag":
        endings = " ".join(row.get("endings") or [])
        return f"{row.get('ctx') or ''} {endings}"
    if task_id == "piqa":
        return f"{row.get('goal') or ''} {row.get('sol1') or ''} {row.get('sol2') or ''}"
    if task_id == "winogrande":
        return f"{row.get('sentence') or ''} {row.get('option1') or ''} {row.get('option2') or ''}"
    if task_id == "openbookqa":
        choices = " ".join((row.get("choices") or {}).get("text") or [])
        return f"{row.get('question_stem') or ''} {choices}"
    if task_id == "commonsense_qa":
        choices = " ".join((row.get("choices") or {}).get("text") or [])
        return f"{row.get('question') or ''} {choices}"
    if task_id == "gsm8k":
        return f"{row.get('question') or ''} {row.get('answer') or ''}"
    if task_id == "ifeval":
        return str(row.get("prompt") or "")
    return " ".join(str(value) for value in row.values() if isinstance(value, str))


def aggregate_groups(models: dict) -> dict:
    """Mean and spread for labels that share a ``/seed-`` prefix."""
    groups: dict[str, list[tuple[str, dict]]] = {}
    for label, payload in models.items():
        groups.setdefault(group_label(label), []).append((label, payload))
    out = {}
    for name, members in groups.items():
        if len(members) < 2:
            continue
        task_ids: set[str] = set()
        for _, payload in members:
            task_ids.update((payload.get("tasks") or {}))
        tasks = {}
        for task_id in sorted(task_ids):
            scores = []
            n_items = 0
            for _, payload in members:
                task = (payload.get("tasks") or {}).get(task_id) or {}
                if task.get("score") is None:
                    continue
                scores.append(float(task["score"]))
                n_items = max(n_items, int(task.get("n") or 0))
            stats = seed_mean_interval(scores, n_items=n_items)
            tasks[task_id] = {
                "mean": stats["mean"],
                "std": stats["std"],
                "lo": stats["lo"],
                "hi": stats["hi"],
                "n_seeds": stats["n"],
                "warnings": stats["warnings"],
            }
        out[name] = {"members": [label for label, _ in members], "tasks": tasks}
    return out


def _items_by_id(items: Sequence[dict]) -> dict[str, float]:
    out = {}
    for item in items:
        item_id = str(item.get("id") or "")
        if item_id and item.get("score") is not None:
            out[item_id] = float(item["score"])
    return out


def mean_items(payloads: Sequence[dict]) -> list[dict]:
    buckets: dict[str, list[float]] = {}
    for payload in payloads:
        for item in payload.get("items") or []:
            item_id = str(item.get("id") or "")
            if not item_id or item.get("score") is None:
                continue
            buckets.setdefault(item_id, []).append(float(item["score"]))
    return [{"id": item_id, "score": _mean(scores)} for item_id, scores in buckets.items()]


def paired_task(left_items: Sequence[dict], right_items: Sequence[dict], n_boot: int = 2000) -> dict:
    left = _items_by_id(left_items)
    right = _items_by_id(right_items)
    keys = sorted(set(left) & set(right))
    if len(keys) < 2:
        return {"n": len(keys), "delta": None}
    a = [left[key] for key in keys]
    b = [right[key] for key in keys]
    boot = paired_bootstrap(a, b, n_boot=n_boot, seed=0)
    return {
        "n": len(keys),
        "delta": boot["delta"],
        "lo": boot["lo"],
        "hi": boot["hi"],
        "p": boot["p"],
        "sign": sign_test(a, b),
    }


def _reference_task(models: dict, groups: dict, reference: str, task_id: str) -> dict | None:
    if reference in models and task_id in (models[reference].get("tasks") or {}):
        return models[reference]["tasks"][task_id]
    group = groups.get(reference)
    if group and task_id in group["tasks"]:
        task = dict(group["tasks"][task_id])
        task["score"] = task.get("mean")
        return task
    return None


def _candidate_items(models: dict, label: str, task_id: str) -> list[dict]:
    if label in models:
        return list((models[label].get("tasks") or {}).get(task_id, {}).get("items") or [])
    members = []
    for name, payload in models.items():
        if group_label(name) == label:
            members.append((payload.get("tasks") or {}).get(task_id) or {})
    return mean_items(members)


def build_comparisons(models: dict, groups: dict, reference: str | None, n_boot: int = 2000) -> list[dict]:
    if not reference:
        return []
    ref_payload_items = {}
    if reference in models:
        for task_id, task in (models[reference].get("tasks") or {}).items():
            ref_payload_items[task_id] = task.get("items") or []
    rows = []
    labels = [label for label in models if label != reference]
    labels.extend(name for name in groups if name != reference)
    seen = set()
    for label in labels:
        if label in seen:
            continue
        seen.add(label)
        for spec in TASK_SPECS:
            task_id = spec["id"]
            ref = _reference_task(models, groups, reference, task_id)
            cand = None
            if label in models:
                cand = (models[label].get("tasks") or {}).get(task_id)
            elif label in groups:
                cand = (groups[label].get("tasks") or {}).get(task_id)
                if cand is not None:
                    cand = {**cand, "score": cand.get("mean")}
            if not ref or not cand or ref.get("score") is None or cand.get("score") is None:
                continue
            paired = paired_task(
                _candidate_items(models, label, task_id),
                ref_payload_items.get(task_id) or [],
                n_boot=n_boot,
            )
            delta = paired.get("delta")
            if delta is None:
                delta = float(cand["score"]) - float(ref["score"])
            hi = paired.get("hi")
            if delta < 0 and hi is not None and hi < 0:
                kind = "clear"
            elif delta < 0:
                kind = "uncertain"
            else:
                kind = "none"
            rows.append(
                {
                    "label": label,
                    "task": task_id,
                    "score": cand["score"],
                    "reference_score": ref["score"],
                    "delta": delta,
                    "lo": paired.get("lo"),
                    "hi": hi,
                    "p": paired.get("p"),
                    "n": paired.get("n"),
                    "regression": kind,
                }
            )
    return rows


def _arc_average(tasks: dict) -> dict | None:
    easy = tasks.get("arc_easy")
    hard = tasks.get("arc_challenge")
    if not easy or not hard or easy.get("score") is None or hard.get("score") is None:
        return None
    score = 0.5 * (float(easy["score"]) + float(hard["score"]))
    se_parts = [easy.get("binomial_se"), hard.get("binomial_se")]
    se = None
    if all(part is not None for part in se_parts):
        se = 0.5 * math.sqrt(float(se_parts[0]) ** 2 + float(se_parts[1]) ** 2)
    return {
        "score": score,
        "n": (easy.get("n") or 0) + (hard.get("n") or 0),
        "binomial_se": se,
        "metric": "acc_norm",
        "derived": True,
    }


def enrich_models(models: dict) -> None:
    for payload in models.values():
        tasks = payload.setdefault("tasks", {})
        for task_id, task in list(tasks.items()):
            score = task.get("score")
            n = task.get("n")
            if score is not None and task.get("binomial_se") is None and n:
                task["binomial_se"] = binomial_se(float(score), int(n))
            task["sanity"] = sanity(task_id, score, n)
            task["card_instruct"] = CARD_INSTRUCT.get(task_id)
            task["card_base"] = CARD_BASE.get(task_id)
        average = _arc_average(tasks)
        if average:
            average["sanity"] = sanity("arc_easy", average["score"], average["n"])
            average["card_instruct"] = CARD_INSTRUCT.get("arc_average")
            average["card_base"] = CARD_BASE.get("arc_average")
            tasks["arc_average"] = average


def build_report(models: dict, meta: dict, decontamination: dict, reference: str | None, n_boot: int = 2000) -> dict:
    enrich_models(models)
    groups = aggregate_groups(models)
    comparisons = build_comparisons(models, groups, reference, n_boot=n_boot)
    regressions = [row for row in comparisons if row["regression"] != "none"]
    return {
        "meta": meta,
        "tasks": TASK_SPECS,
        "card_instruct": CARD_INSTRUCT,
        "card_base": CARD_BASE,
        "gaps": GAPS,
        "models": models,
        "groups": groups,
        "reference": reference,
        "comparisons": comparisons,
        "regressions": regressions,
        "decontamination": decontamination,
        "estimate": meta.get("estimate"),
    }


def _pct(value) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.1f}"


def _pm(score, se) -> str:
    if score is None:
        return "n/a"
    if se is None:
        return _pct(score)
    return f"{_pct(score)} ± {_pct(se)}"


def render_markdown(report: dict) -> str:
    meta = report["meta"]
    lines = [
        "# Final evaluation",
        "",
        "This is a one-time finalist evaluation. Screen and stage configs must not call it.",
        "",
        f"Harness: {meta.get('harness')} {meta.get('harness_version')}. Installed: {meta.get('installed_version')}.",
        f"Chat template: {meta.get('chat_template')}.",
        f"Limit: {meta.get('limit') if meta.get('limit') is not None else 'full split'}.",
        "",
        "The instruct card used this protocol. The base card did not use the chat template.",
        "Base card numbers are a setup check.",
        "",
        "## Tasks",
        "",
        "| Task | Few-shot | Split | Metric | Full n | Prompt |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for spec in report["tasks"]:
        lines.append(
            "| {id} | {few} | {split} | {metric} | {n} | {prompt} |".format(
                id=spec["id"],
                few=spec["fewshot"],
                split=spec["split"],
                metric=spec["metric"],
                n=spec["full_n"],
                prompt=spec["prompt"],
            )
        )
    lines.extend(
        [
            "",
            "## Scores",
            "",
            "| Task | Few-shot | Split | Metric | Model | Score | Card instruct | Card base | Sanity |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    order = [spec["id"] for spec in TASK_SPECS] + ["arc_average"]
    specs = {spec["id"]: spec for spec in TASK_SPECS}
    for model, payload in report["models"].items():
        tasks = payload.get("tasks") or {}
        for task_id in order:
            task = tasks.get(task_id)
            if not task:
                continue
            spec = specs.get(task_id) or {}
            se = task.get("stderr") if task.get("stderr") is not None else task.get("binomial_se")
            lines.append(
                "| {task} | {shots} | {split} | {metric} | {model} | {score} | {card_i} | {card_b} | {sanity} |".format(
                    task=task_id,
                    shots=spec.get("fewshot", "n/a"),
                    split=spec.get("split", "derived"),
                    metric=task.get("metric") or spec.get("metric"),
                    model=model,
                    score=_pm(task.get("score"), se),
                    card_i=_pct(task.get("card_instruct")),
                    card_b=_pct(task.get("card_base")),
                    sanity=task.get("sanity") or "",
                )
            )
    lines.extend(["", "## Seed groups", ""])
    if not report["groups"]:
        lines.append("No label has more than one seed.")
    for name, group in report["groups"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append("Members: " + ", ".join(group["members"]) + ".")
        lines.append("")
        lines.append("| Task | Mean | Spread | Interval |")
        lines.append("| --- | --- | --- | --- |")
        for task_id, task in group["tasks"].items():
            lines.append(
                f"| {task_id} | {_pct(task['mean'])} | {_pct(task['std'])} | {_pct(task['lo'])} to {_pct(task['hi'])} |"
            )
        lines.append("")
    lines.extend(["## Regressions", ""])
    if not report["regressions"]:
        lines.append("No compared task is below the reference.")
    else:
        lines.append("| Model | Task | Delta | 95% interval | Kind |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in report["regressions"]:
            span = "n/a"
            if row.get("lo") is not None and row.get("hi") is not None:
                span = f"{_pct(row['lo'])} to {_pct(row['hi'])}"
            lines.append(
                f"| {row['label']} | {row['task']} | {_pct(row['delta'])} | {span} | {row['regression']} |"
            )
    lines.extend(["", "## Decontamination", ""])
    decontam = report["decontamination"]
    lines.append(f"Method: {decontam.get('method', '13-gram word overlap')}.")
    lines.append(f"Status: {decontam.get('status', 'ok')}.")
    lines.append(
        "Train rows flagged: {train}. Benchmark items flagged: {bench}.".format(
            train=decontam.get("n_train_flagged", 0),
            bench=decontam.get("n_benchmark_flagged", 0),
        )
    )
    if decontam.get("flagged_per_task"):
        for task, count in sorted(decontam["flagged_per_task"].items()):
            lines.append(f"- {task}: {count}")
    lines.extend(["", "## Full-run estimate", ""])
    estimate = report.get("estimate") or {}
    if estimate.get("hours_one_model") is None:
        lines.append("No measured task time, so there is no estimate.")
    else:
        lines.append(
            "One 135M model: {hours:.2f} h. {n} models of that size: {all_h:.2f} h.".format(
                hours=estimate["hours_one_model"],
                n=estimate.get("n_models", 2),
                all_h=estimate["hours_n_models"],
            )
        )
        lines.append(estimate.get("note") or "")
    lines.extend(["", "## Gaps", ""])
    for gap in report["gaps"]:
        lines.append(f"- {gap}")
    lines.append("")
    return "\n".join(lines)


def _json_default(value):
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(value)


def write_report(out_dir: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=_json_default) + "\n")
    (out_dir / "report.md").write_text(render_markdown(report))


def parse_model(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise SystemExit(f"--model needs label=path, got {value}")
    label, path = value.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise SystemExit(f"--model needs label=path, got {value}")
    return label, path


def selected_specs(task_ids: Sequence[str] | None) -> list[dict]:
    if not task_ids:
        return list(TASK_SPECS)
    wanted = set(task_ids)
    unknown = wanted - set(SPEC_BY_ID)
    if unknown:
        raise SystemExit("unknown tasks: " + ", ".join(sorted(unknown)))
    return [spec for spec in TASK_SPECS if spec["id"] in wanted]


def plan_meta(args: argparse.Namespace, models: list[tuple[str, str]]) -> dict:
    return {
        "harness": HARNESS,
        "harness_version": HARNESS_VERSION,
        "installed_version": None,
        "chat_template": args.chat_template,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "dtype": args.dtype,
        "models": [{"label": label, "model": path} for label, path in models],
        "git_hash": os.environ.get("TARDIGRAD_GIT_HASH"),
        "note": "This is a one-time finalist evaluation. A distill screen must not call it.",
        "protocol": (
            "Same few-shot counts and the chat template for every model. "
            "That matches the SmolLM2-135M-Instruct card. "
            "The base card did not use the chat template."
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="output directory name under experiments/distill/final_eval/")
    parser.add_argument("--model", action="append", default=[], help="label=hf-id-or-path; repeat for each checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="max items per task; omit for the full split")
    parser.add_argument("--tasks", default="", help="comma-separated task ids; default is the full suite")
    parser.add_argument("--chat-template", choices=["on", "off", "auto"], default="on")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--reference", default="instruct", help="label used as the paired reference")
    parser.add_argument("--out-root", type=Path, default=Path("experiments/distill/final_eval"))
    parser.add_argument("--data", action="append", default=[], help="jsonl file or directory to scan")
    parser.add_argument("--skip-decontam", action="store_true")
    parser.add_argument("--estimate-models", type=int, default=2, help="how many 135M runs the time estimate covers")
    parser.add_argument("--dry-run", action="store_true", help="write the plan and do not load a model")
    return parser.parse_args(argv)


TIMERS: dict = {"load": 0.0, "tasks": {}}
_PATCHED = False


def _timer_add(task_name: str, seconds: float, n_docs: int) -> None:
    spec_id = spec_for_task_name(task_name) or task_name
    bucket = TIMERS["tasks"].setdefault(spec_id, {"seconds": 0.0, "n": 0})
    bucket["seconds"] += seconds
    bucket["n"] += n_docs


def install_xxhash_str() -> None:
    """Encode str before xxhash. xxhash 3 rejects the str prompts lighteval 0.11 hashes."""
    import xxhash

    original = xxhash.xxh64

    def xxh64(data=None, *args, **kwargs):
        if isinstance(data, str):
            data = data.encode("utf-8")
        if data is None:
            return original(*args, **kwargs)
        return original(data, *args, **kwargs)

    xxhash.xxh64 = xxh64


def install_timers() -> None:
    """Record per-task model time. Dataset download stays outside the timer."""
    global _PATCHED
    if _PATCHED:
        return
    from lighteval.models.transformers.transformers_model import TransformersModel

    orig_init = TransformersModel.__init__
    orig_ll = TransformersModel.loglikelihood
    orig_gen = TransformersModel.greedy_until

    def wrapped_init(self, config):
        started = time.perf_counter()
        orig_init(self, config)
        TIMERS["load"] += time.perf_counter() - started

    def _by_task(docs):
        groups: dict[str, list] = {}
        order = []
        for index, doc in enumerate(docs):
            name = getattr(doc, "task_name", "") or "_unknown"
            if name not in groups:
                order.append(name)
            groups.setdefault(name, []).append((index, doc))
        return groups, order

    def wrapped_ll(self, docs):
        groups, order = _by_task(docs)
        results = [None] * len(docs)
        for name in order:
            pairs = groups[name]
            started = time.perf_counter()
            outputs = orig_ll(self, [doc for _, doc in pairs])
            _timer_add(name, time.perf_counter() - started, len(pairs))
            if len(outputs) != len(pairs):
                raise RuntimeError(f"loglikelihood returned {len(outputs)} rows for {len(pairs)} docs")
            for (index, _), output in zip(pairs, outputs):
                results[index] = output
        return results

    def wrapped_gen(self, docs):
        groups, order = _by_task(docs)
        results = [None] * len(docs)
        for name in order:
            pairs = groups[name]
            started = time.perf_counter()
            outputs = orig_gen(self, [doc for _, doc in pairs])
            _timer_add(name, time.perf_counter() - started, len(pairs))
            if len(outputs) != len(pairs):
                raise RuntimeError(f"greedy_until returned {len(outputs)} rows for {len(pairs)} docs")
            for (index, _), output in zip(pairs, outputs):
                results[index] = output
        return results

    TransformersModel.__init__ = wrapped_init  # type: ignore[method-assign]
    TransformersModel.loglikelihood = wrapped_ll  # type: ignore[method-assign]
    TransformersModel.greedy_until = wrapped_gen  # type: ignore[method-assign]
    _PATCHED = True


def _doc_id(doc, index: int) -> str:
    doc_id = str(getattr(doc, "id", "") or "")
    if doc_id:
        return doc_id
    query = str(getattr(doc, "query", "") or "")
    if query:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
    return str(index)


def _release_model(model) -> None:
    """Free the process group after lighteval. evaluate() already calls cleanup."""
    del model
    try:
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state(reset_partial_state=True)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_model(pipe, wall_seconds: float) -> dict:
    tracker = pipe.evaluation_tracker
    aggregated = dict(tracker.metrics_logger.metric_aggregated)
    details = tracker.details_logger.details
    tasks: dict[str, dict] = {}
    for task_name, rows in details.items():
        spec_id = spec_for_task_name(str(task_name))
        if spec_id is None:
            continue
        metrics = aggregated.get(task_name) or aggregated.get(spec_id) or {}
        items = []
        for index, detail in enumerate(rows):
            score = item_score(spec_id, detail.metric or {})
            if score is None:
                continue
            items.append({"id": _doc_id(detail.doc, index), "index": index, "score": score})
        score, stderr = corpus_from_aggregated(spec_id, metrics)
        if score is None and items:
            score = _mean([item["score"] for item in items])
        spec = SPEC_BY_ID[spec_id]
        tasks[spec_id] = {
            "score": score,
            "stderr": stderr,
            "n": len(items),
            "metric": spec["metric"],
            "items": items,
            "lighteval_task": str(task_name),
            "raw_metrics": {key: value for key, value in metrics.items() if not isinstance(value, list)},
        }
    for spec_id, bucket in TIMERS["tasks"].items():
        if spec_id in tasks:
            tasks[spec_id]["seconds"] = bucket["seconds"]
    return {
        "tasks": tasks,
        "wall_seconds": wall_seconds,
        "load_seconds": TIMERS["load"],
        "chat_template": bool(getattr(pipe.model, "use_chat_template", False)),
    }


def run_model(label: str, model_name: str, args: argparse.Namespace, specs: Sequence[dict], out_dir: Path) -> dict:
    import lighteval
    from lighteval.logging.evaluation_tracker import EvaluationTracker
    from lighteval.models.transformers.transformers_model import TransformersModelConfig
    from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

    installed = getattr(lighteval, "__version__", "")
    if installed != HARNESS_VERSION:
        raise SystemExit(
            f"lighteval {installed} is loaded. This eval is pinned to {HARNESS_VERSION}."
        )
    install_xxhash_str()
    install_timers()
    TIMERS["load"] = 0.0
    TIMERS["tasks"] = {}
    override = {"on": True, "off": False, "auto": None}[args.chat_template]
    config = TransformersModelConfig(
        model_name=model_name,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        override_chat_template=override,
    )
    params = PipelineParameters(
        launcher_type=ParallelismManager.NONE,
        custom_tasks_directory=str(TASKS_PATH),
        max_samples=args.limit,
        bootstrap_iters=args.bootstrap,
        dataset_loading_processes=1,
    )
    tracker = EvaluationTracker(
        output_dir=str(out_dir / "raw" / label),
        save_details=False,
        push_to_hub=False,
        public=False,
    )
    started = time.perf_counter()
    pipe = Pipeline(
        tasks=",".join(spec["lighteval"] for spec in specs),
        pipeline_parameters=params,
        evaluation_tracker=tracker,
        model_config=config,
    )
    pipe.evaluate()
    wall = time.perf_counter() - started
    payload = _extract_model(pipe, wall)
    payload["model"] = model_name
    _release_model(pipe.model)
    return payload


def load_benchmark_items(specs: Sequence[dict], limit: int | None) -> list[dict]:
    """Load eval-split text for the overlap scan. Import datasets only here."""
    from datasets import load_dataset

    # Local import keeps the unit tests free of the datasets package.
    repo = {
        "mmlu": ("cais/mmlu", "all", "test", "c30699e8356da336a370243923dbaf21066bb9fe"),
        "arc_easy": ("ai2_arc", "ARC-Easy", "test", "210d026faf9955653af8916fad021475a3f00453"),
        "arc_challenge": ("ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453"),
        "hellaswag": ("hellaswag", "default", "validation", None),
        "piqa": ("lighteval/piqa", "plain_text", "validation", None),
        "winogrande": ("winogrande", "winogrande_xl", "validation", None),
        "openbookqa": ("allenai/openbookqa", "main", "validation", "388097ea7776314e93a529163e0fea805b8a6454"),
        "commonsense_qa": ("tau/commonsense_qa", "default", "validation", "94630fe30dad47192a8546eb75f094926d47e155"),
        "gsm8k": ("openai/gsm8k", "main", "test", "e53f048856ff4f594e959d75785d2c2d37b678ee"),
        "ifeval": ("google/IFEval", "default", "train", None),
    }
    items = []
    for spec in specs:
        path, name, split, revision = repo[spec["id"]]
        kwargs = {"path": path, "name": name, "split": split}
        if revision:
            kwargs["revision"] = revision
        dataset = load_dataset(**kwargs)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))
        for index, row in enumerate(dataset):
            items.append(
                {
                    "task": spec["id"],
                    "id": f"{spec['id']}:{index}",
                    "text": benchmark_row_text(spec["id"], row),
                }
            )
    return items


def run_decontamination(args: argparse.Namespace, specs: Sequence[dict]) -> dict:
    if args.skip_decontam:
        return {
            "status": "skipped",
            "method": f"{NGRAM}-gram word overlap",
            "ngram": NGRAM,
            "n_train": 0,
            "n_benchmark": 0,
            "n_train_flagged": 0,
            "n_benchmark_flagged": 0,
            "flagged": [],
            "note": "The smoke run skips the scan. The same function runs on a full evaluation.",
        }
    paths = [Path(value) for value in args.data]
    if not paths:
        for rel in ("experiments/distill/data", "experiments/distill/cache"):
            path = Path(rel)
            if path.exists():
                paths.append(path)
    train_docs = collect_train_docs(paths)
    if not train_docs:
        return {
            "status": "no training files",
            "method": f"{NGRAM}-gram word overlap",
            "ngram": NGRAM,
            "paths": [str(path) for path in paths],
            "n_train": 0,
            "n_benchmark": 0,
            "n_train_flagged": 0,
            "n_benchmark_flagged": 0,
            "flagged": [],
        }
    bench = load_benchmark_items(specs, limit=None)
    report = ngram_overlap(train_docs, bench, n=NGRAM)
    report["status"] = "ok"
    report["paths"] = [str(path) for path in paths]
    return report


def measured_from_models(models: dict) -> tuple[dict, float]:
    measured = {}
    load = 0.0
    for payload in models.values():
        load = max(load, float(payload.get("load_seconds") or 0.0))
        for task_id, task in (payload.get("tasks") or {}).items():
            if task.get("seconds") is None or not task.get("n"):
                continue
            # Keep the first measured copy. Same-size models share the rate.
            measured.setdefault(task_id, {"seconds": task["seconds"], "n": task["n"]})
    return measured, load


def main(argv: list[str] | None = None) -> None:
    assert_not_invoked_by_screen()
    args = parse_args(argv)
    models = [parse_model(value) for value in args.model]
    if not models and not args.dry_run:
        raise SystemExit("pass at least one --model label=path")
    task_ids = [part.strip() for part in args.tasks.split(",") if part.strip()]
    specs = selected_specs(task_ids or None)
    out_dir = args.out_root / args.run
    meta = plan_meta(args, models)
    if args.dry_run:
        report = build_report({}, meta, {"status": "not run", "method": f"{NGRAM}-gram word overlap"}, None)
        write_report(out_dir, report)
        print(f"wrote {out_dir / 'report.md'}")
        return
    ran = {}
    for label, model_name in models:
        print(f"STAGE name=final_eval model={label}", flush=True)
        ran[label] = run_model(label, model_name, args, specs, out_dir)
    import lighteval

    meta["installed_version"] = getattr(lighteval, "__version__", None)
    try:
        import emoji

        meta["emoji_version"] = getattr(emoji, "__version__", None)
    except ImportError:
        meta["emoji_version"] = None
    meta["chat_template_applied"] = {label: payload.get("chat_template") for label, payload in ran.items()}
    measured, load = measured_from_models(ran)
    meta["estimate"] = estimate_runtime(measured, n_models=args.estimate_models, load_seconds=load)
    decontam = run_decontamination(args, specs)
    reference = args.reference if args.reference in ran or any(group_label(label) == args.reference for label, _ in models) else None
    if reference is None and len(ran) >= 2:
        reference = next(iter(ran))
    report = build_report(ran, meta, decontam, reference, n_boot=max(200, args.bootstrap))
    write_report(out_dir, report)
    print(render_markdown(report))
    bad = []
    for label, payload in ran.items():
        for task_id, task in payload["tasks"].items():
            if task.get("sanity") not in (None, "ok"):
                bad.append(f"{label} {task_id}: {task['sanity']}")
    if bad:
        raise SystemExit("sanity check failed: " + "; ".join(bad))


if __name__ == "__main__":
    main()
