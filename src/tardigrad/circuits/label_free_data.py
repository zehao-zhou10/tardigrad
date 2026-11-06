"""Generic reasoning episodes and eval items for label-free structure search."""

from __future__ import annotations

import random

from tardigrad.edit.data import SkillExample, load_skills
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS
from tardigrad.primitives.calibration_decontam import decontaminate_skill_rows
from tardigrad.primitives.suites import SURFACE_FORMS, _GENERATORS

CALIBRATION_SPLITS = ("discovery", "confirmation", "held_out_eval")


def build_label_free_splits(
    *,
    seed: int = 0,
    n_discovery_per_surface: int = 8,
    n_confirmation_per_surface: int = 4,
    n_held_out_per_surface: int = 4,
    reasoning_n_train: int = 12,
    reasoning_n_val: int = 8,
) -> dict[str, list[SkillExample]]:
    """Discovery / confirmation / held-out episode pools plus reasoning eval rows."""
    rng = random.Random(int(seed))
    rows: dict[str, list[SkillExample]] = {OFF_TARGET_SKILL: []}
    for primitive_id in PRIMITIVE_IDS:
        gen = _GENERATORS[primitive_id]
        for surface in SURFACE_FORMS:
            skill = f"prim_{primitive_id}_{surface}"
            rows.setdefault(skill, [])
            for _ in range(n_discovery_per_surface):
                item = gen(rng, "discovery", surface)
                rows[skill].append(
                    SkillExample(
                        skill=item.skill,
                        split="discovery",
                        prompt=item.prompt,
                        answer=item.answer,
                        corrupted=item.corrupted,
                        task=item.task,
                        match=item.match,
                        checker=item.checker,
                        meta={**(item.meta or {}), "pool": "discovery"},
                    )
                )
            for _ in range(n_confirmation_per_surface):
                item = gen(rng, "confirmation", surface)
                rows[skill].append(
                    SkillExample(
                        skill=item.skill,
                        split="confirmation",
                        prompt=item.prompt,
                        answer=item.answer,
                        corrupted=item.corrupted,
                        task=item.task,
                        match=item.match,
                        checker=item.checker,
                        meta={**(item.meta or {}), "pool": "confirmation"},
                    )
                )
            for _ in range(n_held_out_per_surface):
                item = gen(rng, "held_out_eval", surface)
                rows[skill].append(
                    SkillExample(
                        skill=item.skill,
                        split="held_out_eval",
                        prompt=item.prompt,
                        answer=item.answer,
                        corrupted=item.corrupted,
                        task=item.task,
                        match=item.match,
                        checker=item.checker,
                        meta={**(item.meta or {}), "pool": "held_out_eval"},
                    )
                )
    for _ in range(n_discovery_per_surface):
        rows[OFF_TARGET_SKILL].append(
            SkillExample(
                skill=OFF_TARGET_SKILL,
                split="discovery",
                prompt=f"Off-target trivia {rng.randint(100, 999)}?",
                answer=str(rng.randint(1, 9)),
                corrupted=str(rng.randint(10, 99)),
                task="qa",
                match="exact",
                checker="exact",
                meta={"pool": "discovery", "off_target": True},
            )
        )
    reasoning = load_skills(
        ["procedural", "gsm8k", "arc"],
        n_train=reasoning_n_train,
        n_val=reasoning_n_val,
        seed=seed,
    )
    for skill, items in reasoning.items():
        key = f"reasoning_{skill}"
        rows[key] = []
        for item in items:
            pool = "discovery" if item.split == "train" else "confirmation" if item.split == "val" else item.split
            rows[key].append(
                SkillExample(
                    skill=key,
                    split=str(pool),
                    prompt=item.prompt,
                    answer=item.answer,
                    corrupted=item.corrupted,
                    task=item.task,
                    match=item.match,
                    checker=item.checker,
                    meta={**(item.meta or {}), "pool": pool, "reasoning_skill": skill},
                )
            )
    forbidden: list[str] = []
    for skill, items in rows.items():
        for item in items:
            if item.split == "held_out_eval":
                forbidden.append(f"{item.prompt} {item.answer}")

    # Exact-prompt disjointness. The n-gram scrub below cannot see short
    # synthetic prompts, and some generators draw from a handful of values:
    # commitment/words produced only 8 distinct prompts, so 7 of 10 "held-out"
    # items were prompts the model had already seen in discovery. Held-out rows
    # are deduplicated by prompt, and any row whose prompt survives in another
    # pool is dropped from that pool.
    held_prompts = {
        item.prompt
        for items in rows.values()
        for item in items
        if item.split == "held_out_eval"
    }
    pruned: dict[str, list[SkillExample]] = {}
    seen_held: set[str] = set()
    for skill, items in rows.items():
        kept: list[SkillExample] = []
        for item in items:
            if item.split == "held_out_eval":
                if item.prompt in seen_held:
                    continue
                seen_held.add(item.prompt)
                kept.append(item)
            elif item.prompt in held_prompts:
                continue  # would leak a held-out prompt into discovery
            else:
                kept.append(item)
        pruned[skill] = kept

    cleaned: dict[str, list[SkillExample]] = {}
    for skill, items in pruned.items():
        cleaned[skill] = decontaminate_skill_rows(items, forbidden, ngram=8)
    return cleaned


def split_counts(examples: dict[str, list[SkillExample]]) -> dict[str, int]:
    counts: dict[str, int] = {name: 0 for name in CALIBRATION_SPLITS}
    counts["reasoning"] = 0
    counts["off_target"] = 0
    for skill, rows in examples.items():
        for item in rows:
            if skill == OFF_TARGET_SKILL or (item.meta or {}).get("off_target"):
                counts["off_target"] += 1
                continue
            if skill.startswith("reasoning_"):
                counts["reasoning"] += 1
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool in counts:
                counts[pool] = counts.get(pool, 0) + 1
    counts["total_episodes"] = sum(len(v) for v in examples.values())
    return counts
