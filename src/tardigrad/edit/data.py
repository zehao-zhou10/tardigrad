"""Train and validation items for the edit track.

Procedural items use seeds 9100 and 9200. Those seeds are not the selection
or test pools in ``tardigrad.eval``. GSM8K uses the official train split,
cut into train and validation. ARC uses train and validation, never test.
IFEval here is a small format proxy, not the official test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TRAIN_SEED = 9100
VAL_SEED = 9200
SEARCH_SEED = 9300

# Groups for the opt-in trade-off guard. The default guard does not use them.
# Procedural is the multi-step bundle already in this track.
REASONING_SKILLS = ("procedural", "gsm8k", "arc")
FACTS_SKILLS = ("facts",)
PPL_SKILLS = ("general_ppl",)

GENERAL_TEXT = (
    "The river was low in August and the stones showed in the middle.",
    "A small wrench fits the bolt on the gate if you turn it slowly.",
    "The market opens at dawn and closes when the light leaves the square.",
    "She kept the spare key in a tin on the top shelf of the shed.",
    "Wind from the west pushed the clouds over the ridge before noon.",
    "The notebook has a blue cover and a ribbon to mark the last page.",
    "Two bicycles leaned against the fence beside the bakery.",
    "The clock in the hall loses a minute every week.",
    "He rinsed the cups and set them upside down on a clean towel.",
    "A narrow path runs from the road to the old stone bridge.",
    "The lamp uses a short bulb and a cloth shade.",
    "Children counted the steps from the door to the maple tree.",
    "The soup needs salt, carrots, and a little pepper.",
    "Maps of the harbor show the channel with a dotted line.",
    "The workshop smells of pine after the boards are cut.",
    "A red bucket sits under the tap in the garden.",
    "The train stops at the third platform and waits for one minute.",
    "She wrote the date on the first line and the name on the second.",
    "Frost stayed on the grass until the sun cleared the hill.",
    "The drawer sticks unless you lift the handle as you pull.",
    "A gray cat slept on the warm step outside the kitchen.",
    "The recipe asks for flour, milk, and one egg.",
    "He folded the letter and put it in the top drawer.",
    "The lake is calm in the morning and choppy after lunch.",
    "Boots by the door are still wet from the walk.",
    "The window faces east and the room is bright early.",
    "A wooden spoon is better for the pot than a metal one.",
    "The library keeps old newspapers in boxes on the lower floor.",
    "They planted beans along the fence and peas by the wall.",
    "The bell rings once at noon and twice at closing.",
    "A paper map is easier to mark than the one on the phone.",
    "The chair by the window has a loose leg.",
)

# Search rows only. Train and validation sentences stay where they are.
SEARCH_TEXT = (
    "A green bowl holds the spare buttons from the coat.",
    "The path to the well is muddy after three days of rain.",
    "He left the hammer on the bench beside the nails.",
    "The ferry leaves the dock when the bell sounds.",
    "Dust on the shelf shows which books were not opened.",
    "The cider press sits under the apple trees.",
    "She tied the gate with a short piece of rope.",
    "The attic trunk smells of cedar and old wool.",
)

SEARCH_IFEVAL = (
    {
        "prompt": "Reply with exactly these two words and nothing else: red circle",
        "answer": "red circle",
        "bad": "It is a red circle.",
        "check": "exact",
    },
    {
        "prompt": "End your reply with the word STOP.",
        "answer": "Done STOP",
        "bad": "Done.",
        "check": "suffix",
        "suffix": "STOP",
    },
    {
        "prompt": "Answer in exactly two words.",
        "answer": "north wind",
        "bad": "the wind is from the north",
        "check": "words",
        "n_words": 2,
    },
    {
        "prompt": "Start your reply with YES.",
        "answer": "YES the box is shut",
        "bad": "The box is shut",
        "check": "prefix",
        "prefix": "YES",
    },
)


IFEVAL_PROXY = (
    {
        "prompt": "Reply with exactly these two words and nothing else: blue square",
        "answer": "blue square",
        "bad": "The color is blue and the shape is a square.",
        "check": "exact",
    },
    {
        "prompt": "End your reply with the word END.",
        "answer": "Noted END",
        "bad": "Noted.",
        "check": "suffix",
        "suffix": "END",
    },
    {
        "prompt": "Use lowercase letters only.",
        "answer": "the gate is open",
        "bad": "The Gate is open",
        "check": "lower",
    },
    {
        "prompt": "Answer in exactly three words.",
        "answer": "left then right",
        "bad": "turn left and then turn right",
        "check": "words",
        "n_words": 3,
    },
    {
        "prompt": "Do not use the letter e.",
        "answer": "A small dog ran.",
        "bad": "The small dog went outside.",
        "check": "forbid",
        "letter": "e",
    },
    {
        "prompt": "Start your reply with OK.",
        "answer": "OK the task is done",
        "bad": "The task is done",
        "check": "prefix",
        "prefix": "OK",
    },
    {
        "prompt": "Include the word quartz somewhere in the reply.",
        "answer": "The sample contains quartz.",
        "bad": "The sample contains stone.",
        "check": "contains",
        "word": "quartz",
    },
    {
        "prompt": "Reply with a single digit.",
        "answer": "4",
        "bad": "The digit is 4.",
        "check": "exact",
    },
)


@dataclass(frozen=True)
class SkillExample:
    skill: str
    split: str
    prompt: str
    answer: str
    corrupted: str
    task: str = ""
    match: str = "exact"
    checker: str = "exact"
    meta: dict | None = None


def assert_allowed_split(name: str) -> None:
    if str(name).lower() in {"test", "heldout", "held_out"}:
        raise ValueError(f"the edit track does not read the {name} split")


def corrupt_answer(answer: str) -> str:
    text = answer.strip()
    compact = text.replace(",", "")
    if compact.lstrip("-").isdigit():
        return str(int(compact) + 1)
    parts = text.split()
    if len(parts) >= 2:
        return " ".join(reversed(parts))
    return f"{text} no"


def parse_gsm_answer(text: str) -> str:
    if "####" in text:
        text = text.split("####")[-1]
    digits = "".join(ch for ch in text if ch.isdigit() or ch == "-")
    return digits or text.strip()


def passes_ifeval(text: str, spec: dict) -> bool:
    check = spec["check"]
    if check == "exact":
        return text.strip() == spec["answer"]
    if check == "suffix":
        return text.strip().endswith(spec["suffix"])
    if check == "prefix":
        return text.strip().startswith(spec["prefix"])
    if check == "lower":
        return text == text.lower() and bool(text.strip())
    if check == "words":
        return len(text.split()) == int(spec["n_words"])
    if check == "forbid":
        return spec["letter"].lower() not in text.lower()
    if check == "contains":
        return spec["word"].lower() in text.lower()
    raise ValueError(f"unknown ifeval check: {check}")


def _procedural(split: str, n: int, seed: int) -> list[SkillExample]:
    from tardigrad.eval import SPLIT_SEEDS, TASK_MATCH, build_suite

    assert_allowed_split(split)
    if split == "train":
        base = TRAIN_SEED
    elif split == "search":
        base = SEARCH_SEED
    else:
        base = VAL_SEED
    if base in SPLIT_SEEDS.values():
        raise RuntimeError("edit seeds overlap an eval pool")
    # build_suite's n is per length. One short length keeps the pool small.
    pool = build_suite(
        tasks=["copy", "reverse", "add", "multihop", "refusal"],
        lengths=[2],
        variants=["gold"],
        n=max(n, 1),
        shots=1,
        seed=base + seed,
    )
    # Round-robin so one task does not fill the budget.
    by_task: dict[str, list] = {}
    for item in pool:
        by_task.setdefault(item.example.task, []).append(item)
    chosen = []
    while len(chosen) < n and any(by_task.values()):
        for task in list(by_task):
            if not by_task[task]:
                continue
            chosen.append(by_task[task].pop(0))
            if len(chosen) >= n:
                break
    rows = []
    for item in chosen:
        example = item.example
        answer = example.answers[0]
        rows.append(
            SkillExample(
                skill="procedural",
                split=split,
                prompt=item.prompt,
                answer=answer,
                corrupted=corrupt_answer(answer),
                task=example.task,
                match=TASK_MATCH.get(example.task, "exact"),
                checker="procedural",
            )
        )
    return rows


def _general(split: str, n: int) -> list[SkillExample]:
    assert_allowed_split(split)
    midpoint = len(GENERAL_TEXT) // 2
    if split == "train":
        pool = GENERAL_TEXT[:midpoint]
    elif split == "search":
        pool = SEARCH_TEXT
    else:
        pool = GENERAL_TEXT[midpoint:]
    rows = []
    for text in pool[:n]:
        words = text.split()
        shuffled = " ".join(reversed(words))
        rows.append(
            SkillExample(
                skill="general_ppl",
                split=split,
                prompt=text,
                answer="",
                corrupted=shuffled,
                task="ppl",
                match="ppl",
                checker="ppl",
            )
        )
    return rows


def _ifeval(split: str, n: int) -> list[SkillExample]:
    assert_allowed_split(split)
    midpoint = len(IFEVAL_PROXY) // 2
    if split == "train":
        pool = IFEVAL_PROXY[:midpoint]
    elif split == "search":
        pool = SEARCH_IFEVAL
    else:
        pool = IFEVAL_PROXY[midpoint:]
    # The proxy is short. Reuse it if a screen asks for more than the pool.
    rows = []
    while len(rows) < n:
        for spec in pool:
            rows.append(
                SkillExample(
                    skill="ifeval",
                    split=split,
                    prompt=spec["prompt"],
                    answer=spec["answer"],
                    corrupted=spec["bad"],
                    task="ifeval",
                    match="exact",
                    checker="ifeval",
                    meta=dict(spec),
                )
            )
            if len(rows) >= n:
                break
        if not pool:
            break
    return rows


def _load_hf(path: str, name: str | None, split: str):
    assert_allowed_split(split)
    from datasets import load_dataset

    if name is None:
        return load_dataset(path, split=split)
    return load_dataset(path, name, split=split)


def _gsm8k(split: str, n: int, seed: int) -> list[SkillExample]:
    assert_allowed_split(split)
    dataset = _load_hf("gsm8k", "main", "train")
    count = len(dataset)
    cut = max(1, int(count * 0.8))
    if split == "val":
        indexes = list(range(cut, count))
    else:
        # Search stays on the official train split, after a gap the train rows do not use.
        indexes = list(range(0, cut))
    if seed and indexes:
        shift = seed % len(indexes)
        indexes = indexes[shift:] + indexes[:shift]
    if split == "search":
        gap = 256
        indexes = indexes[gap:] if len(indexes) > gap else indexes[len(indexes) // 2 :]
    rows = []
    for index in indexes:
        record = dataset[index]
        answer = parse_gsm_answer(str(record["answer"]))
        if not answer:
            continue
        question = str(record["question"]).strip()
        rows.append(
            SkillExample(
                skill="gsm8k",
                split=split,
                prompt=f"{question}\nAnswer:",
                answer=answer,
                corrupted=corrupt_answer(answer),
                task="gsm8k",
                match="number",
                checker="number",
            )
        )
        if len(rows) >= n:
            break
    return rows


def _arc_rows(records, split: str, n: int, skill: str, start: int = 0) -> list[SkillExample]:
    rows = []
    index = 0
    for record in records:
        if index < start:
            index += 1
            continue
        index += 1
        labels = list(record["choices"]["label"])
        texts = list(record["choices"]["text"])
        key = str(record["answerKey"]).strip()
        if key not in labels:
            continue
        lines = [str(record["question"]).strip()]
        for label, text in zip(labels, texts):
            lines.append(f"{label}. {text}")
        lines.append("Answer:")
        wrong = next(label for label in labels if label != key)
        rows.append(
            SkillExample(
                skill=skill,
                split=split,
                prompt="\n".join(lines),
                answer=key,
                corrupted=wrong,
                task=skill,
                match="letter",
                checker="letter",
            )
        )
        if len(rows) >= n:
            break
    return rows


def _arc(split: str, n: int) -> list[SkillExample]:
    assert_allowed_split(split)
    if split == "val":
        hf_split = "validation"
        start = 0
    else:
        hf_split = "train"
        start = 64 if split == "search" else 0
    rows: list[SkillExample] = []
    for subset in ("ARC-Easy", "ARC-Challenge"):
        try:
            data = _load_hf("allenai/ai2_arc", subset, hf_split)
        except Exception:
            continue
        need = max(1, n // 2)
        rows.extend(_arc_rows(data, split, need, "arc", start=start))
    return rows[:n]


def _with_search(rows: list[SkillExample], n_search: int, build) -> list[SkillExample]:
    if n_search < 1:
        return rows
    return rows + build()


def load_skill(
    skill: str,
    *,
    n_train: int,
    n_val: int,
    seed: int = 0,
    n_search: int = 0,
    forbidden: list[str] | None = None,
    ngram: int = 8,
    benchmark_cache: str | Path | None = None,
) -> list[SkillExample]:
    if skill == "facts":
        from tardigrad.edit.facts import load_facts

        return load_facts(
            n_train=n_train,
            n_val=n_val,
            n_search=n_search,
            seed=seed,
            forbidden=forbidden,
            ngram=ngram,
            benchmark_cache=None if benchmark_cache is None else Path(benchmark_cache),
        )
    if skill == "procedural":
        rows = _procedural("train", n_train, seed) + _procedural("val", n_val, seed)
        return _with_search(rows, n_search, lambda: _procedural("search", n_search, seed))
    if skill == "general_ppl":
        rows = _general("train", n_train) + _general("val", n_val)
        return _with_search(rows, n_search, lambda: _general("search", n_search))
    if skill == "ifeval":
        rows = _ifeval("train", n_train) + _ifeval("val", n_val)
        return _with_search(rows, n_search, lambda: _ifeval("search", n_search))
    if skill == "gsm8k":
        rows = _gsm8k("train", n_train, seed) + _gsm8k("val", n_val, seed)
        return _with_search(rows, n_search, lambda: _gsm8k("search", n_search, seed))
    if skill == "arc":
        rows = _arc("train", n_train) + _arc("val", n_val)
        return _with_search(rows, n_search, lambda: _arc("search", n_search))
    raise ValueError(f"unknown skill: {skill}")


def load_skills(skills: list[str], *, n_train: int, n_val: int, seed: int = 0, n_search: int = 0) -> dict[str, list[SkillExample]]:
    return {
        skill: load_skill(skill, n_train=n_train, n_val=n_val, seed=seed, n_search=n_search)
        for skill in skills
    }
