"""Step-tagged primitive suites (digits, words, code surfaces)."""

from __future__ import annotations

import random

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS, primitive_spec
from tardigrad.primitives.decontam import decontaminate_examples
from tardigrad.primitives.steps import StepRecord, episode_row, off_target_episode

SurfaceForm = str
SURFACE_FORMS: tuple[SurfaceForm, ...] = ("digits", "words", "code")


def _episode_retrieval(rng: random.Random, split: str, surface: SurfaceForm) -> SkillExample:
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    if a == b:
        b = 2 + (b % 7)
    if surface == "digits":
        prompt = f"Store A={a} B={b}. Q: A? Q: B? Q: A again?"
        steps = [
            StepRecord("retrieval", str(a), str(b)),
            StepRecord("retrieval", str(b), str(a)),
            StepRecord("retrieval", str(a), str(b)),
        ]
    elif surface == "words":
        prompt = f"Ledger: north={a} south={b}. Repeat north. Then south. Then north."
        steps = [
            StepRecord("retrieval", str(a), str(b)),
            StepRecord("retrieval", str(b), str(a)),
            StepRecord("retrieval", str(a), str(b)),
        ]
    else:
        prompt = f"a={a}; b={b}; print(a); print(b); print(a); //"
        steps = [
            StepRecord("retrieval", str(a), str(b)),
            StepRecord("retrieval", str(b), str(a)),
            StepRecord("retrieval", str(a), str(b)),
        ]
    return episode_row("retrieval", surface, split, prompt, steps)


def _episode_binding(rng: random.Random, split: str, surface: SurfaceForm) -> SkillExample:
    x, y = rng.randint(1, 8), rng.randint(1, 8)
    carry = x + y
    bad_carry = carry + 1
    if surface == "digits":
        prompt = f"x={x} y={y}. bind x+y to carry. carry is"
        steps = [
            StepRecord("binding", str(x), str(y)),
            StepRecord("binding", str(y), str(x)),
            StepRecord("binding", str(carry), str(bad_carry)),
        ]
    elif surface == "words":
        prompt = f"Jar A holds {x}. Jar B holds {y}. Pending sum is"
        steps = [StepRecord("binding", str(carry), str(bad_carry))]
    else:
        prompt = f"x={x}; y={y}; carry=x+y; print("
        steps = [StepRecord("binding", str(carry), str(bad_carry))]
    return episode_row("binding", surface, split, prompt, steps)


def _episode_local_compute(rng: random.Random, split: str, surface: SurfaceForm) -> SkillExample:
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    larger = max(a, b)
    smaller = min(a, b)
    total = a + b
    if surface == "digits":
        prompt = f"{a} plus {b} equals"
        steps = [StepRecord("local_compute", str(total), str(total + 1))]
        row = episode_row("local_compute", surface, split, prompt, steps)
    elif surface == "words":
        prompt = f"Which is larger {a} or {b}? Answer one number."
        steps = [StepRecord("local_compute", str(larger), str(smaller))]
        row = episode_row("local_compute", surface, split, prompt, steps)
    else:
        prompt = f"a={a}; b={b}; print(a+b); //"
        steps = [StepRecord("local_compute", str(total), str(total - 1))]
        row = episode_row("local_compute", surface, split, prompt, steps)
    return row


def _episode_position_format(rng: random.Random, split: str, surface: SurfaceForm) -> SkillExample:
    value = rng.randint(10, 99)
    ones = value % 10
    tens = value // 10
    bad_ones = (ones + 1) % 10
    if surface == "digits":
        prompt = f"Write {value} column by column. ones digit then tens digit."
        steps = [
            StepRecord("position_format", str(ones), str(bad_ones)),
            StepRecord("position_format", str(tens), str((tens + 1) % 10)),
            StepRecord("position_format", "STOP", "GO"),
        ]
    elif surface == "words":
        prompt = f"Spell the number {value} in two chunks: last digit then first digit."
        steps = [
            StepRecord("position_format", str(ones), str(bad_ones)),
            StepRecord("position_format", str(tens), str(tens + 1)),
        ]
    else:
        prompt = f"n={value}; print(n%10); print(n//10); print('STOP'); //"
        steps = [
            StepRecord("position_format", str(ones), str(bad_ones)),
            StepRecord("position_format", str(tens), str(tens + 1)),
            StepRecord("position_format", "STOP", "GO"),
        ]
    return episode_row("position_format", surface, split, prompt, steps)


def _episode_commitment(rng: random.Random, split: str, surface: SurfaceForm) -> SkillExample:
    prefix = rng.randint(2, 9)
    drift = str(prefix + 1)
    if surface == "digits":
        prompt = f"Locked prefix {prefix}. Continue with the same first digit."
        steps = [
            StepRecord("commitment", str(prefix), drift),
            StepRecord("commitment", str(prefix), drift),
        ]
    elif surface == "words":
        prompt = f"You wrote {prefix}. Repeat the same value twice without changing it."
        steps = [
            StepRecord("commitment", str(prefix), drift),
            StepRecord("commitment", str(prefix), drift),
        ]
    else:
        prompt = f"x={prefix}; print(x); print(x); //"
        steps = [
            StepRecord("commitment", str(prefix), drift),
            StepRecord("commitment", str(prefix), drift),
        ]
    return episode_row("commitment", surface, split, prompt, steps)


_GENERATORS = {
    "retrieval": _episode_retrieval,
    "binding": _episode_binding,
    "local_compute": _episode_local_compute,
    "position_format": _episode_position_format,
    "commitment": _episode_commitment,
}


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
    _ = primitive_spec(primitive_id)
    rng = random.Random(int(seed) + hash(primitive_id) % 10_000)
    gen = _GENERATORS[primitive_id]
    rows: dict[str, list[SkillExample]] = {OFF_TARGET_SKILL: []}
    for surface in surfaces:
        skill = f"prim_{primitive_id}_{surface}"
        rows[skill] = []
        for _ in range(n_train_per_surface):
            rows[skill].append(gen(rng, "train", surface))
        for _ in range(n_val_per_surface):
            rows[skill].append(gen(rng, "val", surface))
    rows[OFF_TARGET_SKILL] = [
        off_target_episode(rng, "train") for _ in range(n_off_target_train)
    ] + [off_target_episode(rng, "val") for _ in range(n_off_target_val)]
    forbidden = list(forbidden_texts or [])
    for other in PRIMITIVE_IDS:
        if other == primitive_id:
            continue
        rng_other = random.Random(int(seed) + hash(other) % 997)
        item = _GENERATORS[other](rng_other, "train", surfaces[0])
        forbidden.append(f"{item.prompt} {item.answer}")
    cleaned: dict[str, list[SkillExample]] = {}
    for skill, skill_rows in rows.items():
        cleaned[skill] = decontaminate_examples(skill_rows, forbidden, ngram=ngram)
    return cleaned


def suite_summary(examples: dict[str, list[SkillExample]]) -> dict:
    by_primitive: dict[str, dict[str, int]] = {}
    step_counts: dict[str, int] = {}
    for skill, rows in examples.items():
        for item in rows:
            prim = str((item.meta or {}).get("primitive") or skill)
            surface = str((item.meta or {}).get("surface") or "off_target")
            bucket = by_primitive.setdefault(prim, {})
            key = f"{item.split}_{surface}"
            bucket[key] = bucket.get(key, 0) + 1
            for step in (item.meta or {}).get("steps") or []:
                name = str(step.get("primitive") or prim)
                step_counts[name] = step_counts.get(name, 0) + 1
    return {
        "skills": {skill: len(rows) for skill, rows in examples.items()},
        "by_primitive": by_primitive,
        "step_tags": step_counts,
        "total": sum(len(rows) for rows in examples.values()),
    }
