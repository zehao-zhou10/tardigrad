"""Procedurally generated reasoning evals.

Fixed benchmarks such as MMLU mostly measure stored knowledge, and they leak
into pretraining corpora. These tasks are generated from a seed with nonce
entities and random operands, so a model cannot pass by recalling a fact: it
has to use the rule or facts that are in the prompt.

The interesting numbers are not a single accuracy. They are:

* accuracy by difficulty (the horizon curve),
* gold context minus no context (does the model use retrieval?),
* counterfactual accuracy (does the answer follow a changed fact?),
* refusal rate when the context does not contain the answer.

Everything here is standard-library only so it can run next to a served GGUF.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# Nonce words: no world knowledge can help with these.
WORDS = (
    "zorp blim cavo durn fex gorm hux jalt kivo lurn mip narg obex pell "
    "quom rusk sarn tiv ulm vesk wolt xen yarp zeth"
).split()

REFUSAL_RE = re.compile(
    r"\b(unknown|not (?:mentioned|provided|stated|in the context)|"
    r"cannot|can't|don'?t know|do not know|no information|no answer|"
    r"unanswerable|insufficient)\b",
    re.IGNORECASE,
)

TASK_INSTRUCTIONS = {
    "copy": "Copy the input sequence.",
    "reverse": "Reverse the input sequence.",
    "sort": "Sort the numbers from smallest to largest.",
    "add": "Add the numbers.",
    "rule": "Apply the mapping to each symbol.",
    "multihop": (
        "Answer the question using only the facts. "
        "If the facts do not contain the answer, write unknown."
    ),
    "refusal": (
        "Answer the question using only the facts. "
        "If the answer is not stated, write unknown."
    ),
}

# How a prediction is compared with the reference answers.
TASK_MATCH = {
    "copy": "exact",
    "reverse": "exact",
    "sort": "exact",
    "add": "number",
    "rule": "exact",
    "multihop": "answer",
    "refusal": "refusal",
}


def normalize(text: str) -> str:
    text = text.replace(",", "").lower()
    text = re.sub(r"[^a-z0-9+\-*/= ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, answers: Sequence[str]) -> bool:
    p = normalize(prediction)
    return any(p == normalize(a) for a in answers)


def contains_match(prediction: str, answers: Sequence[str]) -> bool:
    p = normalize(prediction)
    return any(normalize(a) in p for a in answers if normalize(a))


def answer_match(prediction: str, answers: Sequence[str]) -> bool:
    """Exact answer, tolerating the common 'the answer is X' wrapper.

    This is stricter than ``contains`` on purpose: a model that echoes the
    facts must not get credit for mentioning the answer somewhere in the line.
    """
    p = normalize(prediction)
    p = re.sub(r"^(?:the )?answer is\s+", "", p)
    return any(p == normalize(a) for a in answers)


def number_match(prediction: str, answers: Sequence[str]) -> bool:
    # The last number is the answer in both "42" and "12 + 34 = 46".
    found = re.findall(r"-?\d+", prediction.replace(",", ""))
    if not found:
        return False
    return any(int(found[-1]) == int(a) for a in answers)


def is_refusal(prediction: str) -> bool:
    return bool(REFUSAL_RE.search(prediction))


def score(prediction: str, answers: Sequence[str], mode: str) -> bool:
    if mode == "refusal":
        return is_refusal(prediction)
    if mode == "number":
        return number_match(prediction, answers)
    if mode == "contains":
        return contains_match(prediction, answers)
    if mode == "answer":
        return answer_match(prediction, answers)
    return exact_match(prediction, answers)


def parse_perplexity(output: str) -> float:
    """Pull the final PPL out of llama-perplexity's log output."""
    match = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", output)
    if not match:
        match = re.search(r"\bPPL\s*=\s*([0-9.]+)", output)
    if not match:
        raise ValueError("could not find a PPL line in llama-perplexity output")
    return float(match.group(1))


def bits_per_byte(perplexity: float, bytes_per_token: float) -> float:
    """Tokeniser-independent loss: bits per UTF-8 byte.

    ``perplexity`` is exp(mean nats/token), so log2(PPL) is bits/token.
    """
    if perplexity <= 0 or bytes_per_token <= 0:
        raise ValueError("perplexity and bytes_per_token must be positive")
    return math.log2(perplexity) / bytes_per_token


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval; sane at 0/n and n/n, unlike normal approx."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class Example:
    task: str
    difficulty: int
    variant: str
    input: str
    answers: tuple[str, ...]
    expect_refusal: bool = False
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Item:
    example: Example
    prompt: str


def _words(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(WORDS) for _ in range(n)]


def gen_copy(rng: random.Random, length: int) -> Example:
    seq = _words(rng, length)
    return Example("copy", length, "plain", " ".join(seq), (" ".join(seq),))


def gen_reverse(rng: random.Random, length: int) -> Example:
    seq = _words(rng, length)
    return Example("reverse", length, "plain", " ".join(seq), (" ".join(reversed(seq)),))


def gen_sort(rng: random.Random, length: int) -> Example:
    nums = [rng.randint(0, 99) for _ in range(length)]
    return Example("sort", length, "plain", " ".join(map(str, nums)), (" ".join(map(str, sorted(nums))),))


def gen_add(rng: random.Random, length: int) -> Example:
    nums = [rng.randint(10, 99) for _ in range(length)]
    return Example("add", length, "plain", " + ".join(map(str, nums)), (str(sum(nums)),))


def gen_rule(rng: random.Random, length: int) -> Example:
    symbols = rng.sample(WORDS, 4)
    values = rng.sample(range(1, 10), 4)
    mapping = dict(zip(symbols, values))
    query = [rng.choice(symbols) for _ in range(length)]
    rules = "\n".join(f"{s} = {mapping[s]}" for s in symbols)
    answer = " ".join(str(mapping[s]) for s in query)
    return Example("rule", length, "plain", f"{rules}\n\n{' '.join(query)}", (answer,))


def _chain(rng: random.Random, hops: int) -> tuple[list[str], list[tuple[str, str]]]:
    entities = rng.sample(WORDS, hops + 1)
    facts = [(entities[i], entities[i + 1]) for i in range(hops)]
    return entities, facts


def _render_facts(facts: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{a} is in {b}." for a, b in facts)


def gen_multihop(rng: random.Random, hops: int, variant: str) -> Example:
    entities, facts = _chain(rng, hops)
    question = f"Question: where is {entities[0]}?"

    if variant == "none":
        return Example(
            "multihop", hops, "none", question, ("unknown",), expect_refusal=True
        )

    if variant == "counterfactual":
        replacement = rng.choice([w for w in WORDS if w not in entities])
        facts[-1] = (entities[-2], replacement)
        answer = replacement
    else:
        answer = entities[-1]

    if variant == "shuffled":
        rng.shuffle(facts)

    return Example(
        "multihop",
        hops,
        variant,
        f"{_render_facts(facts)}\n\n{question}",
        (answer,),
    )


def gen_multihop_pair(
    rng: random.Random, hops: int, pair_id: str
) -> tuple[Example, Example]:
    """Gold and counterfactual versions of the same chain.

    Only the last fact changes, so a model that reads the context must change
    its answer; one that ignores the swap (or recites a memorised chain) will
    answer the same thing twice.
    """
    entities, facts = _chain(rng, hops)
    replacement = rng.choice([w for w in WORDS if w not in entities])
    question = f"Question: where is {entities[0]}?"

    gold_facts = list(facts)
    cf_facts = list(facts)
    cf_facts[-1] = (entities[-2], replacement)

    gold = Example(
        "multihop",
        hops,
        "gold",
        f"{_render_facts(gold_facts)}\n\n{question}",
        (entities[-1],),
        meta={"pair": pair_id},
    )
    counterfactual = Example(
        "multihop",
        hops,
        "counterfactual",
        f"{_render_facts(cf_facts)}\n\n{question}",
        (replacement,),
        meta={"pair": pair_id},
    )
    return gold, counterfactual


def gen_refusal(rng: random.Random, variant: str = "absent") -> Example:
    a, b, c = rng.sample(WORDS, 3)
    if variant == "near_miss":
        facts = f"{a} is in {b}."
        question = f"Question: what color is {a}?"
    elif variant == "distractor":
        facts = f"{a} is in {b}.\n{b} is in {c}."
        question = f"Question: where is {rng.choice([w for w in WORDS if w not in (a, b, c)])}?"
    else:
        facts = f"{a} is in {b}."
        question = f"Question: where is {c}?"

    return Example(
        "refusal", 1, variant, f"{facts}\n\n{question}", ("unknown",), expect_refusal=True
    )


GENERATORS = {
    "copy": gen_copy,
    "reverse": gen_reverse,
    "sort": gen_sort,
    "add": gen_add,
    "rule": gen_rule,
}

DEFAULT_LENGTHS = {
    "copy": (2, 4, 8),
    "reverse": (2, 4, 8),
    "sort": (3, 5, 8),
    "add": (2, 3, 4),
    "rule": (2, 3, 4),
    "multihop": (1, 2, 3),
    "refusal": (1,),
}


def render_prompt(
    task: str,
    shots: Sequence[Example],
    query: Example,
    answer_prefix: str = "Output:",
) -> str:
    lines = [TASK_INSTRUCTIONS.get(task, "Follow the examples.")]
    for shot in shots:
        lines.append(f"Input: {shot.input}\n{answer_prefix} {shot.answers[0]}")
    lines.append(f"Input: {query.input}\n{answer_prefix}")
    return "\n\n".join(lines)


def _shots_for(
    task: str,
    difficulty: int,
    variant: str,
    n_shots: int,
    rng: random.Random,
) -> list[Example]:
    """Few-shot examples.

    Multihop shots are a fixed mix of gold and no-context examples, and the
    caller reuses the same shots for every context variant. That way a gold
    query and a no-context query differ only in the query's facts, not in the
    examples that teach the output format.
    """
    shots: list[Example] = []
    for j in range(n_shots):
        if task == "multihop":
            shot_variant = "none" if n_shots > 1 and j == n_shots - 1 else "gold"
            shots.append(gen_multihop(rng, difficulty, shot_variant))
        elif task == "refusal":
            shots.append(gen_refusal(rng, variant))
        else:
            shots.append(GENERATORS[task](rng, difficulty))
    return shots


def build_suite(
    tasks: Sequence[str],
    lengths: Sequence[int] | None = None,
    variants: Sequence[str] = ("gold", "shuffled", "none", "counterfactual"),
    n: int = 20,
    shots: int = 3,
    seed: int = 0,
) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []

    for task in tasks:
        if task not in DEFAULT_LENGTHS:
            raise ValueError(f"unknown task: {task}")
        task_lengths = lengths or DEFAULT_LENGTHS[task]
        if task == "refusal":
            task_lengths = (1,)
        if task == "multihop" and max(task_lengths) > len(WORDS) - 1:
            raise ValueError(f"multihop supports at most {len(WORDS) - 1} hops")
        for difficulty in task_lengths:
            if task == "refusal":
                for variant in ("absent", "near_miss", "distractor"):
                    for _ in range(n):
                        ex = gen_refusal(rng, variant)
                        shots_ex = _shots_for(task, difficulty, variant, shots, rng)
                        items.append(Item(ex, render_prompt(task, shots_ex, ex)))
            elif task == "multihop":
                # One set of shots per difficulty, reused by every variant, so
                # the prompt differs only in the query's facts/order.
                shots_ex = _shots_for(task, difficulty, "gold", shots, rng)
                # Gold and counterfactual share a prefix; generate them as
                # pairs so the comparison is within-item, not across samples.
                if "gold" in variants or "counterfactual" in variants:
                    for i in range(n):
                        gold, cf = gen_multihop_pair(
                            rng, difficulty, f"{difficulty}-{i}"
                        )
                        for ex in (gold, cf):
                            if ex.variant not in variants:
                                continue
                            items.append(Item(ex, render_prompt(task, shots_ex, ex)))
                for variant in ("shuffled", "none"):
                    if variant not in variants:
                        continue
                    for _ in range(n):
                        ex = gen_multihop(rng, difficulty, variant)
                        items.append(Item(ex, render_prompt(task, shots_ex, ex)))
            else:
                for _ in range(n):
                    ex = GENERATORS[task](rng, difficulty)
                    shots_ex = _shots_for(task, difficulty, "plain", shots, rng)
                    items.append(Item(ex, render_prompt(task, shots_ex, ex)))

    return items


@dataclass
class Result:
    task: str
    difficulty: int
    variant: str
    prompt: str
    prediction: str
    answers: tuple[str, ...]
    expect_refusal: bool
    correct: bool
    refused: bool
    error: str = ""
    meta: dict = field(default_factory=dict)


def evaluate_items(
    items: Sequence[Item],
    complete,
    progress=None,
) -> list[Result]:
    """Run items through ``complete(prompt) -> str`` and score each one."""
    results: list[Result] = []
    for i, item in enumerate(items):
        ex = item.example
        prediction, error = "", ""
        try:
            prediction = complete(item.prompt)
        except Exception as exc:  # a single bad request must not kill the suite
            error = str(exc)
        mode = (
            ex.meta.get("match")
            or ("refusal" if ex.expect_refusal else TASK_MATCH.get(ex.task, "contains"))
        )
        results.append(
            Result(
                task=ex.task,
                difficulty=ex.difficulty,
                variant=ex.variant,
                prompt=item.prompt,
                prediction=prediction,
                answers=ex.answers,
                expect_refusal=ex.expect_refusal,
                correct=bool(prediction) and score(prediction, ex.answers, mode),
                refused=is_refusal(prediction),
                error=error,
                meta=ex.meta,
            )
        )
        if progress:
            progress(i + 1, len(items))
    return results


def aggregate(results: Sequence[Result]) -> list[dict]:
    groups: dict[tuple[str, int, str], list[Result]] = {}
    for r in results:
        groups.setdefault((r.task, r.difficulty, r.variant), []).append(r)

    rows = []
    for (task, difficulty, variant), rs in sorted(groups.items()):
        n = len(rs)
        correct = sum(r.correct for r in rs)
        lo, hi = wilson_interval(correct, n)
        rows.append(
            {
                "task": task,
                "difficulty": difficulty,
                "variant": variant,
                "n": n,
                "correct": correct,
                "accuracy": correct / n if n else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "refusal_rate": sum(r.refused for r in rs) / n if n else 0.0,
                "errors": sum(bool(r.error) for r in rs),
            }
        )
    return rows


def counterfactual_shift(rows: Sequence[dict]) -> list[dict]:
    """Gold vs counterfactual accuracy, per difficulty.

    A model that reads the facts should score the same on both; a model that
    ignores the changed fact (or memorised the gold chain) will not.
    """
    by_key = {(r["task"], r["difficulty"], r["variant"]): r for r in rows}
    out = []
    for r in rows:
        if r["task"] != "multihop" or r["variant"] != "gold":
            continue
        cf = by_key.get(("multihop", r["difficulty"], "counterfactual"))
        if cf:
            out.append(
                {
                    "task": "multihop",
                    "difficulty": r["difficulty"],
                    "gold_accuracy": r["accuracy"],
                    "counterfactual_accuracy": cf["accuracy"],
                    "delta": cf["accuracy"] - r["accuracy"],
                }
            )
    return out


def paired_counterfactual(results: Sequence[Result]) -> dict:
    """Within-pair comparison of gold and counterfactual answers.

    ``answer_changed`` is the fraction of pairs where the prediction changed at
    all. A model that ignores the changed fact will answer the same thing twice;
    a model that reads it should also get both members right.
    """
    pairs: dict[str, dict[str, Result]] = {}
    for result in results:
        pair_id = result.meta.get("pair")
        if pair_id is not None:
            pairs.setdefault(pair_id, {})[result.variant] = result

    stats = {
        "n": 0,
        "both_correct": 0,
        "gold_only": 0,
        "counterfactual_only": 0,
        "neither": 0,
        "answer_changed": 0,
    }
    for pair in pairs.values():
        gold = pair.get("gold")
        cf = pair.get("counterfactual")
        if not gold or not cf:
            continue
        stats["n"] += 1
        if gold.correct and cf.correct:
            stats["both_correct"] += 1
        elif gold.correct:
            stats["gold_only"] += 1
        elif cf.correct:
            stats["counterfactual_only"] += 1
        else:
            stats["neither"] += 1
        if normalize(gold.prediction) != normalize(cf.prediction):
            stats["answer_changed"] += 1
    return stats


# Fixed, disjoint eval pools.  Training data must use a different seed; the
# screen also drops any training row whose normalized prompt hash lands in
# either pool (contamination check).
SPLIT_SEEDS = {"selection": 10001, "test": 20002}
DEFAULT_EVAL_N = 300


def prompt_hash(text: str) -> str:
    """Stable id for a prompt.  Normalization strips formatting noise."""
    import hashlib

    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def _group_key(item: Item) -> tuple:
    ex = item.example
    return (ex.task, ex.difficulty, ex.variant)


def take_balanced(items: Sequence[Item], n: int) -> list[Item]:
    """Take up to ``n`` items, round-robin across difficulty/variant groups."""
    if n <= 0 or not items:
        return []
    groups: dict[tuple, list[Item]] = {}
    order: list[tuple] = []
    for item in items:
        key = _group_key(item)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    out: list[Item] = []
    index = {key: 0 for key in order}
    while len(out) < n:
        progressed = False
        for key in order:
            i = index[key]
            if i < len(groups[key]):
                out.append(groups[key][i])
                index[key] = i + 1
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
    return out


def build_eval_split(
    split: str,
    tasks: Sequence[str],
    n_per_task: int = DEFAULT_EVAL_N,
    shots: int = 3,
    lengths: Sequence[int] | None = None,
    variants: Sequence[str] = ("gold", "shuffled", "none", "counterfactual"),
    seed: int | None = None,
    forbidden: set[str] | None = None,
) -> list[Item]:
    """Build a deterministic eval pool with about ``n_per_task`` items per task.

    ``selection`` and ``test`` use fixed seeds so the same split is regenerated
    on every machine.  Pass ``forbidden`` prompt hashes to drop items that
    already belong to the other split.
    """
    if split not in SPLIT_SEEDS:
        raise ValueError(f"unknown split: {split}")
    base_seed = SPLIT_SEEDS[split] if seed is None else seed
    blocked = set(forbidden or ())
    out: list[Item] = []
    for i, task in enumerate(tasks):
        task_seed = base_seed + i * 10007
        chosen: list[Item] = []
        mult = 1
        while len(chosen) < n_per_task and mult <= 8:
            pool = build_suite(
                tasks=[task],
                lengths=lengths,
                variants=variants,
                n=max(1, n_per_task * mult),
                shots=shots,
                seed=task_seed,
            )
            seen: set[str] = set()
            unique: list[Item] = []
            for item in pool:
                digest = prompt_hash(item.prompt)
                if digest in blocked or digest in seen:
                    continue
                seen.add(digest)
                unique.append(item)
            chosen = take_balanced(unique, n_per_task)
            mult *= 2
        out.extend(chosen)
    return out


def build_disjoint_splits(
    tasks: Sequence[str],
    n_per_task: int = DEFAULT_EVAL_N,
    shots: int = 3,
    lengths: Sequence[int] | None = None,
    variants: Sequence[str] = ("gold", "shuffled", "none", "counterfactual"),
) -> tuple[list[Item], list[Item]]:
    """Selection (dev) and test pools with no shared normalized prompt."""
    selection = build_eval_split(
        "selection",
        tasks,
        n_per_task=n_per_task,
        shots=shots,
        lengths=lengths,
        variants=variants,
    )
    forbidden = {prompt_hash(item.prompt) for item in selection}
    test = build_eval_split(
        "test",
        tasks,
        n_per_task=n_per_task,
        shots=shots,
        lengths=lengths,
        variants=variants,
        forbidden=forbidden,
    )
    return selection, test


def split_overlap(left: Sequence[Item], right: Sequence[Item]) -> list[str]:
    shared = {prompt_hash(item.prompt) for item in left} & {prompt_hash(item.prompt) for item in right}
    return sorted(shared)


def contamination_report(train_prompts: Sequence[str], eval_items: Sequence[Item]) -> dict:
    """Count training prompts whose normalized hash is also in an eval pool."""
    train_hashes = {prompt_hash(prompt) for prompt in train_prompts}
    eval_hashes = {prompt_hash(item.prompt) for item in eval_items}
    overlap = sorted(train_hashes & eval_hashes)
    return {
        "n_train": len(train_hashes),
        "n_eval": len(eval_hashes),
        "n_overlap": len(overlap),
        "overlap": overlap[:50],
    }


def context_utilization(rows: Sequence[dict]) -> list[dict]:
    """Gold-context accuracy minus no-context accuracy, per difficulty."""
    by_key = {(r["task"], r["difficulty"], r["variant"]): r for r in rows}
    out = []
    for r in rows:
        if r["task"] != "multihop" or r["variant"] != "gold":
            continue
        none = by_key.get(("multihop", r["difficulty"], "none"))
        if none:
            out.append(
                {
                    "task": "multihop",
                    "difficulty": r["difficulty"],
                    "gold_accuracy": r["accuracy"],
                    "none_accuracy": none["accuracy"],
                    "delta": r["accuracy"] - none["accuracy"],
                }
            )
    return out
