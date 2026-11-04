"""Per-step next-token reasoning primitives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrimitiveSpec:
    id: str
    title: str
    description: str


PRIMITIVE_SPECS: tuple[PrimitiveSpec, ...] = (
    PrimitiveSpec(
        "retrieval",
        "Retrieval",
        "Fetch the correct earlier token or value when queried again.",
    ),
    PrimitiveSpec(
        "binding",
        "Binding / state",
        "Track which value belongs to which variable, carry, or pending state.",
    ),
    PrimitiveSpec(
        "local_compute",
        "Local computation",
        "Combine retrieved values (add, compare, apply a rule) in one step.",
    ),
    PrimitiveSpec(
        "position_format",
        "Position / format",
        "Track column, step index, or output format; know when to stop.",
    ),
    PrimitiveSpec(
        "commitment",
        "Commitment / consistency",
        "Stick with tokens already written; avoid drift or run-on.",
    ),
)

PRIMITIVE_IDS: tuple[str, ...] = tuple(spec.id for spec in PRIMITIVE_SPECS)
OFF_TARGET_SKILL = "prim_off_target"


def primitive_spec(primitive_id: str) -> PrimitiveSpec:
    for spec in PRIMITIVE_SPECS:
        if spec.id == primitive_id:
            return spec
    raise KeyError(f"unknown primitive: {primitive_id}")
