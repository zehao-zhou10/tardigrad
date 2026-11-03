"""Closed-book recall items and multiple-choice log-prob scores.

The pool is an original recall set, not an official benchmark test split.
Train, search, and validation are disjoint slices of that pool. Validation
is the held-out recall set. Decontamination uses the same exact-match and
8-gram rules as the distill screen.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import torch

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample, assert_allowed_split
from tardigrad.edit.localize import sequence_score

LETTERS = ("A", "B", "C", "D")
TRAIN_CAP = 64
SEARCH_CAP = 32
# Validation keeps the rest. A pool of 352 leaves 256 held-out items.


def region_bounds(n: int) -> dict[str, tuple[int, int]]:
    """Index ranges for train, search, and validation. They do not overlap."""
    count = max(0, int(n))
    train = min(TRAIN_CAP, count // 5)
    remain = count - train
    search = min(SEARCH_CAP, remain // 6)
    return {
        "train": (0, train),
        "search": (train, train + search),
        "val": (train + search, count),
    }


def item_text(question: str, choices: Sequence[str]) -> str:
    return question.strip() + "\n" + " ".join(str(choice) for choice in choices)


def render_prompt(question: str, choices: Sequence[str]) -> str:
    lines = [question.strip()]
    for letter, choice in zip(LETTERS, choices):
        lines.append(f"{letter}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


def shuffle_choices(gold: str, distractors: Sequence[str], index: int, seed: int) -> tuple[list[str], int]:
    choices = [gold, *[str(item) for item in distractors]]
    if len(choices) != 4:
        raise ValueError(f"a facts item needs 4 choices, got {len(choices)}")
    order = [0, 1, 2, 3]
    random.Random(int(seed) * 10007 + int(index)).shuffle(order)
    shuffled = [choices[slot] for slot in order]
    return shuffled, order.index(0)


def read_pool(path: Path | None = None) -> list[dict]:
    from tardigrad.edit.facts_pool import POOL

    del path
    rows = []
    for index, record in enumerate(POOL):
        question, answer, *distractors = record
        rows.append(
            {
                "index": index,
                "question": str(question).strip(),
                "answer": str(answer).strip(),
                "distractors": [str(item).strip() for item in distractors],
            }
        )
    return rows


def _records(records: Sequence[dict] | None) -> list[dict]:
    if records is not None:
        rows = []
        for index, record in enumerate(records):
            rows.append(
                {
                    "index": int(record.get("index", index)),
                    "question": str(record["question"]).strip(),
                    "answer": str(record["answer"]).strip(),
                    "distractors": [str(item).strip() for item in record["distractors"]],
                }
            )
        return rows
    return read_pool()


def _drop(records: list[dict], forbidden: Sequence[str], ngram: int) -> tuple[list[dict], int]:
    if not records or not forbidden:
        return list(records), 0
    from experiments.distill.readiness import contaminated_indexes

    texts = [item_text(row["question"], [row["answer"], *row["distractors"]]) for row in records]
    bad = contaminated_indexes(texts, list(forbidden), n=int(ngram))
    kept = [row for index, row in enumerate(records) if index not in bad]
    return kept, len(bad)


def _rotate(records: list[dict], seed: int, n: int) -> list[dict]:
    if n < 1 or not records:
        return []
    shift = int(seed) % len(records) if seed else 0
    ordered = records[shift:] + records[:shift]
    return ordered[: min(int(n), len(ordered))]


def _example(row: dict, split: str, seed: int) -> SkillExample:
    choices, gold_at = shuffle_choices(row["answer"], row["distractors"], int(row["index"]), seed)
    letter = LETTERS[gold_at]
    wrong = next(item for index, item in enumerate(choices) if index != gold_at)
    prompt = render_prompt(row["question"], choices)
    return SkillExample(
        skill="facts",
        split=split,
        prompt=prompt,
        answer=choices[gold_at],
        corrupted=wrong,
        task="facts",
        match="choice",
        checker="facts",
        meta={
            "question": row["question"],
            "choices": choices,
            "gold": gold_at,
            "letter": letter,
            "pool_index": int(row["index"]),
        },
    )


def load_facts(
    *,
    n_train: int,
    n_val: int,
    n_search: int = 0,
    seed: int = 0,
    forbidden: Sequence[str] | None = None,
    ngram: int = 8,
    records: Sequence[dict] | None = None,
    benchmark_cache: Path | None = None,
) -> list[SkillExample]:
    """Load disjoint train, search, and validation recall items.

    ``benchmark_cache`` is read when it exists. A missing cache does not
    download benchmark splits.
    """
    for split in ("train", "search", "val"):
        assert_allowed_split(split)
    pool = _records(records)
    bounds = region_bounds(len(pool))
    external = [str(text) for text in (forbidden or []) if str(text).strip()]
    bench_note: dict = {
        "benchmarks_unavailable": True,
        "reason": "no cache path",
        "n": 0,
    }
    if benchmark_cache is not None:
        from experiments.distill.readiness import load_benchmark_prompts

        prompts, bench_note = load_benchmark_prompts(Path(benchmark_cache), download=False)
        external.extend(prompts)
    slices = {name: pool[start:stop] for name, (start, stop) in bounds.items()}
    dropped_external = 0
    cleaned: dict[str, list[dict]] = {}
    for name, rows in slices.items():
        kept, dropped = _drop(rows, external, ngram)
        cleaned[name] = kept
        dropped_external += dropped
    dropped_cross = 0
    train_text = [item_text(row["question"], [row["answer"], *row["distractors"]]) for row in cleaned["train"]]
    search_kept, dropped = _drop(cleaned["search"], train_text, ngram)
    dropped_cross += dropped
    cleaned["search"] = search_kept
    search_text = [item_text(row["question"], [row["answer"], *row["distractors"]]) for row in cleaned["search"]]
    val_kept, dropped = _drop(cleaned["val"], [*train_text, *search_text], ngram)
    dropped_cross += dropped
    cleaned["val"] = val_kept
    chosen = {
        "train": _rotate(cleaned["train"], seed, n_train),
        "val": _rotate(cleaned["val"], seed, n_val),
        "search": _rotate(cleaned["search"], seed, n_search),
    }
    rows: list[SkillExample] = []
    for split in ("train", "val", "search"):
        rows.extend(_example(row, split, seed) for row in chosen[split])
    load_facts.stats = {
        "source": "closed-book recall subset",
        "official_test_split": False,
        "pool": len(pool),
        "ngram": int(ngram),
        "dropped_external": dropped_external,
        "dropped_cross_split": dropped_cross,
        "n_train": len(chosen["train"]),
        "n_val": len(chosen["val"]),
        "n_search": len(chosen["search"]),
        "region_val": bounds["val"][1] - bounds["val"][0],
        "benchmarks": bench_note,
    }
    return rows


load_facts.stats = {}


def _pair_ids(tokenizer, prompt: str, answer: str, max_length: int) -> tuple[list[int], int]:
    answer_ids = list(
        tokenizer(
            " " + answer.strip(),
            add_special_tokens=False,
            truncation=True,
            max_length=max(1, max_length // 2),
        )["input_ids"]
    )
    room = max(1, max_length - len(answer_ids))
    prompt_ids = list(
        tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=room)["input_ids"]
    )
    if not prompt_ids:
        prompt_ids = [int(tokenizer.eos_token_id or 0)]
    full = (prompt_ids + answer_ids)[:max_length]
    if len(full) < 2:
        full = (full + [int(tokenizer.eos_token_id or 0)])[:max_length]
    prompt_len = min(len(prompt_ids), max(1, len(full) - 1))
    return full, prompt_len


def choice_logprobs(model, tokenizer, prompt: str, choices: Sequence[str], ledger: PassLedger | None, max_length: int) -> list[float]:
    """Length-normalized log-prob of each choice. One forward per choice."""
    scores = []
    for choice in choices:
        ids, prompt_len = _pair_ids(tokenizer, prompt, str(choice), max_length)
        tensor = torch.tensor(ids, dtype=torch.long)
        scores.append(float(sequence_score(model, tensor, prompt_len, ledger).detach()))
    return scores


def score_facts_item(model, tokenizer, example: SkillExample, ledger: PassLedger, max_length: int = 256) -> float:
    """1 when the gold choice has the highest mean log-prob, else 0."""
    meta = example.meta or {}
    choices = [str(choice) for choice in meta.get("choices") or []]
    if len(choices) < 2:
        raise ValueError("facts scoring needs choices")
    gold = int(meta.get("gold", 0))
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            scores = choice_logprobs(model, tokenizer, example.prompt, choices, ledger, max_length)
    finally:
        model.train(training)
    winner = max(range(len(scores)), key=lambda index: (scores[index], -index))
    return float(winner == gold)


def item_flips(baseline: Sequence[float], edited: Sequence[float], threshold: float = 0.5) -> dict:
    """Count right-to-wrong and wrong-to-right items. Accuracy is the mean score."""
    if len(baseline) != len(edited):
        raise ValueError(f"facts score lists differ in length: {len(baseline)} vs {len(edited)}")
    right_to_wrong = []
    wrong_to_right = []
    for index, (before, after) in enumerate(zip(baseline, edited)):
        was_right = float(before) >= float(threshold)
        is_right = float(after) >= float(threshold)
        if was_right and not is_right:
            right_to_wrong.append(index)
        elif is_right and not was_right:
            wrong_to_right.append(index)
    n = len(baseline)
    base = sum(float(item) for item in baseline) / n if n else 0.0
    new = sum(float(item) for item in edited) / n if n else 0.0
    return {
        "n": n,
        "baseline_accuracy": base,
        "edited_accuracy": new,
        "drop": base - new,
        "right_to_wrong": len(right_to_wrong),
        "right_to_wrong_items": right_to_wrong,
        "wrong_to_right": len(wrong_to_right),
        "wrong_to_right_items": wrong_to_right,
    }
