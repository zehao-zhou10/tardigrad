"""Multi-step episodes with per-step primitive tags (next-token operations)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.catalog import OFF_TARGET_SKILL


@dataclass(frozen=True)
class StepRecord:
    primitive: str
    target: str
    corrupt: str


def steps_from_meta(meta: dict | None) -> list[StepRecord]:
    if not meta:
        return []
    found: list[StepRecord] = []
    for row in meta.get("steps") or []:
        found.append(
            StepRecord(
                primitive=str(row.get("primitive") or ""),
                target=str(row.get("target") or ""),
                corrupt=str(row.get("corrupt") or row.get("target") or ""),
            )
        )
    return found


def join_targets(steps: list[StepRecord], *, corrupt: bool = False) -> str:
    parts = [(s.corrupt if corrupt else s.target) for s in steps]
    return " ".join(part.strip() for part in parts if part.strip())


def focus_steps(steps: list[StepRecord], primitive_id: str) -> list[int]:
    return [index for index, step in enumerate(steps) if step.primitive == primitive_id]


def episode_row(
    primitive_id: str,
    surface: str,
    split: str,
    prompt: str,
    steps: list[StepRecord],
    *,
    task: str = "",
) -> SkillExample:
    return SkillExample(
        skill=f"prim_{primitive_id}_{surface}",
        split=split,
        prompt=prompt,
        answer=join_targets(steps, corrupt=False),
        corrupted=join_targets(steps, corrupt=True),
        task=task or primitive_id,
        checker="exact",
        meta={
            "primitive": primitive_id,
            "surface": surface,
            "focus_primitive": primitive_id,
            "steps": [
                {"primitive": s.primitive, "target": s.target, "corrupt": s.corrupt} for s in steps
            ],
        },
    )


def off_target_episode(rng, split: str) -> SkillExample:
    colors = ("red", "blue", "green")
    color = rng.choice(colors)
    wrong = rng.choice([c for c in colors if c != color])
    steps = [StepRecord("commitment", color, wrong)]
    return SkillExample(
        skill=OFF_TARGET_SKILL,
        split=split,
        prompt=f"Name the color: {color}.",
        answer=color,
        corrupted=wrong,
        task="color_name",
        checker="exact",
        meta={
            "primitive": "off_target",
            "steps": [{"primitive": "commitment", "target": color, "corrupt": wrong}],
        },
    )
