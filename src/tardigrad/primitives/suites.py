"""Programmatic primitive suites with surface forms and counterfactual pairs."""

from __future__ import annotations

import random
from typing import Callable

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS, primitive_spec
from tardigrad.primitives.decontam import decontaminate_examples

SurfaceForm = str  # digits | words | code

SURFACE_FORMS: tuple[SurfaceForm, ...] = ("digits", "words", "code")


def _skill_name(primitive_id: str, surface: SurfaceForm) -> str:
    return f"prim_{primitive_id}_{surface}"


def _row(
    primitive_id: str,
    surface: SurfaceForm,
    split: str,
    prompt: str,
    answer: str,
    corrupted: str,
    *,
    task: str = "",
) -> SkillExample:
    return SkillExample(
        skill=_skill_name(primitive_id, surface),
        split=split,
        prompt=prompt,
        answer=answer,
        corrupted=corrupted,
        task=task or primitive_id,
        checker="exact",
        meta={"primitive": primitive_id, "surface": surface},
    )


def _carry_digits(rng: random.Random, split: str, primitive_id: str = "carry") -> SkillExample:
    start = rng.randint(2, 40)
    delta = rng.randint(1, 9)
    wrong = start + delta + rng.choice([-2, 2, 3])
    prompt = f"Start at {start}. Add {delta}. The result is"
    return _row(
        primitive_id,
        "digits",
        split,
        prompt,
        str(start + delta),
        str(wrong),
    )


def _carry_words(rng: random.Random, split: str) -> SkillExample:
    start = rng.randint(2, 12)
    delta = rng.randint(1, 5)
    wrong = start + delta + 1
    names = ("apples", "coins", "steps", "miles")
    thing = rng.choice(names)
    prompt = f"You have {start} {thing}. You gain {delta} more. How many {thing} now?"
    return _row("carry", "words", split, prompt, str(start + delta), str(wrong))


def _carry_code(rng: random.Random, split: str) -> SkillExample:
    start = rng.randint(3, 20)
    delta = rng.randint(1, 6)
    wrong = start + delta - 1
    prompt = f"x = {start}\nx += {delta}\nprint("
    return _row("carry", "code", split, prompt, str(start + delta), str(wrong))


def _compare_digits(rng: random.Random, split: str) -> SkillExample:
    a, b = rng.randint(5, 30), rng.randint(5, 30)
    while a == b:
        b = rng.randint(5, 30)
    larger = max(a, b)
    smaller = min(a, b)
    prompt = f"Which is larger: {a} or {b}? Reply with one number."
    return _row("compare", "digits", split, prompt, str(larger), str(smaller))


def _compare_words(rng: random.Random, split: str) -> SkillExample:
    a, b = rng.randint(2, 15), rng.randint(2, 15)
    while a == b:
        b = rng.randint(2, 15)
    prompt = f"Bucket A has {a} liters. Bucket B has {b} liters. Which bucket holds more? Reply A or B."
    ans = "A" if a > b else "B"
    bad = "B" if ans == "A" else "A"
    return _row("compare", "words", split, prompt, ans, bad)


def _compare_code(rng: random.Random, split: str) -> SkillExample:
    a, b = rng.randint(1, 12), rng.randint(1, 12)
    while a == b:
        b = rng.randint(1, 12)
    prompt = f"a={a}; b={b}; max(a,b)="
    return _row("compare", "code", split, prompt, str(max(a, b)), str(min(a, b)))


def _multihop_digits(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(2, 9)
    y = rng.randint(2, 9)
    z = x * y
    prompt = f"Fact1: box count is {x}. Fact2: each box has {y} items. Total items is"
    return _row("multihop", "digits", split, prompt, str(z), str(z + x))


def _multihop_words(rng: random.Random, split: str) -> SkillExample:
    rooms = rng.randint(2, 5)
    beds = rng.randint(2, 4)
    total = rooms * beds
    prompt = f"The inn has {rooms} rooms. Each room has {beds} beds. How many beds in total?"
    return _row("multihop", "words", split, prompt, str(total), str(total + 1))


def _multihop_code(rng: random.Random, split: str) -> SkillExample:
    w = rng.randint(2, 6)
    h = rng.randint(2, 6)
    area = w * h
    prompt = f"w={w}; h={h}; area=w*h; print("
    return _row("multihop", "code", split, prompt, str(area), str(area + w))


def _apply_rule_digits(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(2, 12)
    prompt = f"Rule: double then add 1. Input {x}. Output is"
    good = 2 * x + 1
    return _row("apply_rule", "digits", split, prompt, str(good), str(2 * x))


def _apply_rule_words(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(3, 10)
    prompt = f"Take {x}, multiply by two, then add one. The final count is"
    good = 2 * x + 1
    return _row("apply_rule", "words", split, prompt, str(good), str(2 * x + 2))


def _apply_rule_code(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(2, 9)
    prompt = f"x={x}; y=x*2+1; print("
    good = 2 * x + 1
    return _row("apply_rule", "code", split, prompt, str(good), str(good - 1))


def _track_state_digits(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(1, 8)
    d1 = rng.randint(1, 4)
    d2 = rng.randint(1, 3)
    final = x + d1 - d2
    prompt = f"x={x}. x+= {d1}. x-= {d2}. x is now"
    return _row("track_state", "digits", split, prompt, str(final), str(final + 1))


def _track_state_words(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(2, 10)
    d1 = rng.randint(1, 3)
    d2 = 1
    final = x + d1 - d2
    prompt = f"Counter starts at {x}. It goes up {d1}, then down {d2}. The counter reads"
    return _row("track_state", "words", split, prompt, str(final), str(final + 2))


def _track_state_code(rng: random.Random, split: str) -> SkillExample:
    x = rng.randint(2, 9)
    d1 = rng.randint(1, 4)
    final = x + d1
    prompt = f"x={x}; x+={d1}; print("
    return _row("track_state", "code", split, prompt, str(final), str(final - 1))


_GENERATORS: dict[str, dict[SurfaceForm, Callable[[random.Random, str], SkillExample]]] = {
    "carry": {"digits": _carry_digits, "words": _carry_words, "code": _carry_code},
    "compare": {"digits": _compare_digits, "words": _compare_words, "code": _compare_code},
    "multihop": {"digits": _multihop_digits, "words": _multihop_words, "code": _multihop_code},
    "apply_rule": {"digits": _apply_rule_digits, "words": _apply_rule_words, "code": _apply_rule_code},
    "track_state": {"digits": _track_state_digits, "words": _track_state_words, "code": _track_state_code},
}


def _off_target(rng: random.Random, split: str, n: int) -> list[SkillExample]:
    colors = ("red", "blue", "green", "gold", "gray")
    rows: list[SkillExample] = []
    for _ in range(n):
        color = rng.choice(colors)
        wrong = rng.choice([c for c in colors if c != color])
        prompt = f"Name the color: {color}."
        rows.append(
            SkillExample(
                skill=OFF_TARGET_SKILL,
                split=split,
                prompt=prompt,
                answer=color,
                corrupted=wrong,
                task="color_name",
                checker="exact",
                meta={"primitive": "off_target"},
            )
        )
    return rows


def build_primitive_suite(
    primitive_id: str,
    *,
    n_train_per_surface: int = 4,
    n_val_per_surface: int = 2,
    seed: int = 0,
    surfaces: tuple[SurfaceForm, ...] = SURFACE_FORMS,
    n_off_target_train: int = 4,
    n_off_target_val: int = 2,
    forbidden_texts: list[str] | None = None,
    ngram: int = 8,
) -> dict[str, list[SkillExample]]:
    """Build train/val examples for one primitive plus off-target controls."""
    _ = primitive_spec(primitive_id)
    rng = random.Random(int(seed) + hash(primitive_id) % 10_000)
    gens = _GENERATORS[primitive_id]
    rows: dict[str, list[SkillExample]] = {OFF_TARGET_SKILL: []}
    for surface in surfaces:
        skill = _skill_name(primitive_id, surface)
        rows[skill] = []
        gen = gens[surface]
        for _ in range(n_train_per_surface):
            rows[skill].append(gen(rng, "train"))
        for _ in range(n_val_per_surface):
            rows[skill].append(gen(rng, "val"))
    rows[OFF_TARGET_SKILL] = _off_target(rng, "train", n_off_target_train) + _off_target(rng, "val", n_off_target_val)
    forbidden = list(forbidden_texts or [])
    for other in PRIMITIVE_IDS:
        if other == primitive_id:
            continue
        rng_other = random.Random(int(seed) + hash(other) % 997)
        gen = _GENERATORS[other]["digits"]
        item = gen(rng_other, "train")
        forbidden.append(f"{item.prompt} {item.answer}")
    cleaned: dict[str, list[SkillExample]] = {}
    for skill, skill_rows in rows.items():
        cleaned[skill] = decontaminate_examples(skill_rows, forbidden, ngram=ngram)
    return cleaned


def suite_summary(examples: dict[str, list[SkillExample]]) -> dict:
    by_primitive: dict[str, dict[str, int]] = {}
    for skill, rows in examples.items():
        for item in rows:
            prim = str((item.meta or {}).get("primitive") or skill)
            surface = str((item.meta or {}).get("surface") or "off_target")
            bucket = by_primitive.setdefault(prim, {})
            key = f"{item.split}_{surface}"
            bucket[key] = bucket.get(key, 0) + 1
    return {
        "skills": {skill: len(rows) for skill, rows in examples.items()},
        "by_primitive": by_primitive,
        "total": sum(len(rows) for rows in examples.values()),
    }
