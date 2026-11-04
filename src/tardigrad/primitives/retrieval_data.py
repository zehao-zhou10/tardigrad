"""Scaled retrieval suites with non-overlapping calibration splits."""

from __future__ import annotations

import random

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS, primitive_spec
from tardigrad.primitives.calibration_decontam import decontaminate_skill_rows
from tardigrad.primitives.steps import StepRecord, episode_row, off_target_episode

CALIBRATION_SPLITS = ("discovery", "confirmation", "stage_b_train", "held_out_eval")


def _retrieval_episode(
    rng: random.Random,
    pool: str,
    surface: str,
    *,
    value_lo: int,
    value_hi: int,
) -> SkillExample:
    a, b = rng.randint(value_lo, value_hi), rng.randint(value_lo, value_hi)
    if surface == "digits":
        prompt = f"Store A={a} B={b}. Q: A? Q: B? Q: A again?"
        steps = [
            StepRecord("retrieval", str(a), str(b)),
            StepRecord("retrieval", str(b), str(a)),
            StepRecord("retrieval", str(a), str(b)),
        ]
    elif surface == "words":
        prompt = f"Ledger north={a} south={b}. Repeat north. Then south. Then north."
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
    row = episode_row("retrieval", surface, pool, prompt, steps)
    return SkillExample(
        skill=row.skill,
        split=pool,
        prompt=row.prompt,
        answer=row.answer,
        corrupted=row.corrupted,
        task=row.task,
        match=row.match,
        checker=row.checker,
        meta={**(row.meta or {}), "pool": pool, "value_range": [value_lo, value_hi]},
    )


def build_retrieval_calibration_splits(
    *,
    seed: int = 0,
    n_discovery: int = 50,
    n_confirmation_words: int = 25,
    n_confirmation_code: int = 25,
    n_stage_b_train: int = 60,
    n_held_out: int = 30,
    n_off_target: int = 20,
) -> dict[str, list[SkillExample]]:
    """~10–20× smoke scale; discovery=digits only, confirmation=words+code other ranges."""
    rng = random.Random(int(seed))
    rows: dict[str, list[SkillExample]] = {OFF_TARGET_SKILL: []}
    for _ in range(n_discovery):
        rows.setdefault("prim_retrieval_digits", []).append(
            _retrieval_episode(rng, "discovery", "digits", value_lo=2, value_hi=45)
        )
    for _ in range(n_confirmation_words):
        rows.setdefault("prim_retrieval_words", []).append(
            _retrieval_episode(rng, "confirmation", "words", value_lo=50, value_hi=120)
        )
    for _ in range(n_confirmation_code):
        rows.setdefault("prim_retrieval_code", []).append(
            _retrieval_episode(rng, "confirmation", "code", value_lo=121, value_hi=200)
        )
    for _ in range(n_stage_b_train):
        surface = rng.choice(("digits", "words", "code"))
        lo, hi = (2, 45) if surface == "digits" else (50, 120) if surface == "words" else (121, 200)
        rows.setdefault(f"prim_retrieval_{surface}", []).append(
            _retrieval_episode(rng, "stage_b_train", surface, value_lo=lo, value_hi=hi)
        )
    for _ in range(n_held_out):
        surface = rng.choice(("digits", "words", "code"))
        lo, hi = (201, 280) if surface == "digits" else (281, 360) if surface == "words" else (361, 440)
        rows.setdefault(f"prim_retrieval_{surface}", []).append(
            _retrieval_episode(rng, "held_out_eval", surface, value_lo=lo, value_hi=hi)
        )
    for _ in range(n_off_target):
        rows[OFF_TARGET_SKILL].append(off_target_episode(rng, "stage_b_train" if _ % 2 == 0 else "held_out_eval"))
    cleaned: dict[str, list[SkillExample]] = {}
    for skill, items in rows.items():
        forbidden: list[str] = []
        for other_skill, other_items in rows.items():
            if other_skill == skill:
                continue
            for item in other_items:
                if item.split == "held_out_eval":
                    forbidden.append(f"{item.prompt} {item.answer}")
        for other in PRIMITIVE_IDS:
            if other == "retrieval":
                continue
            rng_other = random.Random(int(seed) + hash(other) % 997)
            from tardigrad.primitives.suites import _GENERATORS

            item = _GENERATORS[other](rng_other, "train", "digits")
            forbidden.append(f"{item.prompt} {item.answer}")
        cleaned[skill] = decontaminate_skill_rows(items, forbidden, ngram=8)
    return cleaned


def split_counts(examples: dict[str, list[SkillExample]]) -> dict[str, int]:
    counts: dict[str, int] = {name: 0 for name in CALIBRATION_SPLITS}
    counts["off_target"] = 0
    for skill, rows in examples.items():
        for item in rows:
            if skill == OFF_TARGET_SKILL:
                counts["off_target"] += 1
                continue
            pool = str((item.meta or {}).get("pool") or item.split)
            counts[pool] = counts.get(pool, 0) + 1
    counts["total_episodes"] = sum(len(v) for v in examples.values())
    return counts
