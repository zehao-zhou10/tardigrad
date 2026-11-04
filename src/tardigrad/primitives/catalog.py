"""Catalog of reasoning primitives for circuit discovery."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrimitiveSpec:
    id: str
    title: str
    description: str


PRIMITIVE_SPECS: tuple[PrimitiveSpec, ...] = (
    PrimitiveSpec(
        "carry",
        "Carry / hold value",
        "Keep an intermediate numeric value across steps (add/subtract chain).",
    ),
    PrimitiveSpec(
        "compare",
        "Compare quantities",
        "Decide which of two values is larger or smaller.",
    ),
    PrimitiveSpec(
        "multihop",
        "Multi-hop chain",
        "Combine two stated facts to reach a derived answer.",
    ),
    PrimitiveSpec(
        "apply_rule",
        "Apply a rule",
        "Apply a fixed operation (double, increment, parity) to a value.",
    ),
    PrimitiveSpec(
        "track_state",
        "Track state",
        "Update a named variable through several assignment steps.",
    ),
)

PRIMITIVE_IDS: tuple[str, ...] = tuple(spec.id for spec in PRIMITIVE_SPECS)
OFF_TARGET_SKILL = "prim_off_target"


def primitive_spec(primitive_id: str) -> PrimitiveSpec:
    for spec in PRIMITIVE_SPECS:
        if spec.id == primitive_id:
            return spec
    raise KeyError(f"unknown primitive: {primitive_id}")
