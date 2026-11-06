"""Composed multi-primitive episodes: does a format circuit reach other steps?

Every episode in the label-free pipeline is single-primitive, so a format step
never precedes a different kind of step and a format error can never propagate.
That makes the "building block" premise untestable: `downstream_of_format` is
empty by construction.

This module builds episodes that chain primitives, with the format steps in the
middle and the same non-format step appearing both before and after them:

    retrieval -> position_format -> position_format -> retrieval -> commitment

Gold text stays deterministic and the prompts stay unambiguous, so the standard
teacher-forced step metric applies unchanged. A step lands in one of three
buckets: ``format`` (the primitive itself), ``post_format`` (a non-format step
with at least one format step before it) or ``pre_format`` (a non-format step
with none before it, the within-episode control).

Nothing here is imported by the existing discovery path, so the established
splits and configs are untouched.
"""

from __future__ import annotations

import random

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.steps import StepRecord, episode_row

COMPOSED_SURFACES: tuple[str, ...] = ("digits", "words", "code")
FORMAT_PRIMITIVE = "position_format"


def _composed_steps(value: int, surface: str) -> list[StepRecord]:
    ones = value % 10
    tens = value // 10
    if surface == "digits":
        return [
            StepRecord("retrieval", str(value), str(value + 1)),
            StepRecord(FORMAT_PRIMITIVE, str(ones), str((ones + 1) % 10)),
            StepRecord(FORMAT_PRIMITIVE, str(tens), str((tens + 1) % 10)),
            StepRecord("retrieval", str(value), str(value + 1)),
            StepRecord("commitment", str(value), str(value + 1)),
        ]
    if surface == "words":
        return [
            StepRecord("retrieval", str(value), str(value + 1)),
            StepRecord(FORMAT_PRIMITIVE, str(ones), str((ones + 1) % 10)),
            StepRecord(FORMAT_PRIMITIVE, str(tens), str((tens + 1) % 10)),
            StepRecord("retrieval", str(value), str(value + 1)),
            StepRecord("commitment", str(value), str(value + 1)),
        ]
    return [
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord(FORMAT_PRIMITIVE, str(ones), str((ones + 1) % 10)),
        StepRecord(FORMAT_PRIMITIVE, str(tens), str((tens + 1) % 10)),
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord("commitment", str(value), str(value + 1)),
    ]


def neutral_episode(rng: random.Random, split: str, surface: str) -> SkillExample:
    """Same shape and length as a composed episode, but with no format steps.

    The ``post_format`` bucket sits at steps 3-4, while ``pre_format`` is step 0,
    so comparing those two confounds adjacency with position. This variant puts
    the same kinds of step at the same positions with the format steps replaced
    by retrievals, giving a position-matched control.
    """
    value = rng.randint(10, 99)
    steps = [
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord("retrieval", str(value), str(value + 1)),
        StepRecord("commitment", str(value), str(value + 1)),
    ]
    # The neutral control must not reuse the format prompt: asking the model to
    # "write A column by column" and then scoring plain retrievals is an
    # incoherent task, which is why it scored a flat 1.000.
    prompt = (
        f"Store A={value}. Then repeat A four times, then answer with A."
        if surface != "code"
        else f"x={value}; print(x); print(x); print(x); print(x); print(x);"
    )
    return episode_row("composed", surface, split, prompt, steps)


def composed_episode(rng: random.Random, split: str, surface: str) -> SkillExample:
    value = rng.randint(10, 99)
    steps = _composed_steps(value, surface)
    example = episode_row("composed", surface, split, _prompt_for(value, surface), steps)
    # episode_row tags the skill with the primitive; keep the episode label but
    # retag the steps so the caller can find each primitive individually.
    meta = dict(example.meta or {})
    meta["primitive"] = "composed"
    meta["focus_primitive"] = "composed"
    return SkillExample(
        skill=f"composed_{surface}",
        split=example.split,
        prompt=example.prompt,
        answer=example.answer,
        corrupted=example.corrupted,
        task="composed",
        checker=example.checker,
        meta=meta,
    )


def _prompt_for(value: int, surface: str) -> str:
    if surface == "digits":
        return (
            f"Store A={value}. Write A column by column, ones digit then tens digit. "
            f"Then repeat A twice."
        )
    if surface == "words":
        return (
            f"Store A={value}. Spell A as last digit then first digit. "
            f"Then answer A? and repeat it."
        )
    return f"x={value}; print(x%10); print(x//10); print(x); print(x);"


def build_composed_examples(
    *,
    seed: int = 0,
    n_discovery_per_surface: int = 8,
    n_held_out_per_surface: int = 10,
) -> tuple[list[SkillExample], list[SkillExample]]:
    """Composed episodes as ``(discovery, held_out)``.

    Both lists are returned because the mean-ablation anchor has to come from
    the same distribution as the scored episodes; generating discovery rows and
    discarding them leaves the anchor empty.
    """
    rng = random.Random(int(seed))
    discovery: list[SkillExample] = []
    held_out: list[SkillExample] = []
    for surface in COMPOSED_SURFACES:
        for _ in range(max(0, int(n_discovery_per_surface))):
            discovery.append(composed_episode(rng, "discovery", surface))
        for _ in range(max(0, int(n_held_out_per_surface))):
            held_out.append(composed_episode(rng, "held_out_eval", surface))
    return discovery, held_out


def build_composed_split(
    *,
    seed: int = 0,
    n_discovery_per_surface: int = 8,
    n_held_out_per_surface: int = 10,
) -> list[SkillExample]:
    """Held-out composed episodes only (the RNG still consumes discovery first)."""
    _, held_out = build_composed_examples(
        seed=seed,
        n_discovery_per_surface=n_discovery_per_surface,
        n_held_out_per_surface=n_held_out_per_surface,
    )
    return held_out


def step_buckets(steps: list[StepRecord]) -> list[str]:
    """Bucket label for each step position: format / post_format / pre_format."""
    buckets: list[str] = []
    seen_format = False
    for step in steps:
        if step.primitive == FORMAT_PRIMITIVE:
            buckets.append("format")
            seen_format = True
        else:
            buckets.append("post_format" if seen_format else "pre_format")
    return buckets
