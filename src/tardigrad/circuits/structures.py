"""Serializable circuit structures that can span the full model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


STRUCTURE_KINDS = ("component_set", "edge_set", "neuron_mask", "low_rank_subspace")


@dataclass
class CircuitStructure:
    """One discovered circuit, not limited to a single layer."""

    kind: str
    components: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    mask: dict[str, float] = field(default_factory=dict)
    subspace: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in STRUCTURE_KINDS:
            raise ValueError(f"unknown structure kind: {self.kind}")

    @property
    def budget(self) -> int:
        if self.kind == "component_set":
            return len(self.components)
        if self.kind == "edge_set":
            return len(self.edges)
        if self.kind == "neuron_mask":
            return sum(1 for value in self.mask.values() if float(value) > 0.5)
        if self.kind == "low_rank_subspace":
            return int(self.subspace.get("rank") or 0) * len(self.subspace.get("layers") or [])
        return 0

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "components": list(self.components),
            "edges": [[left, right] for left, right in self.edges],
            "mask": {str(key): float(value) for key, value in self.mask.items()},
            "subspace": dict(self.subspace),
            "meta": dict(self.meta),
            "budget": self.budget,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CircuitStructure":
        edges_raw = payload.get("edges") or []
        edges = [(str(left), str(right)) for left, right in edges_raw]
        return cls(
            kind=str(payload.get("kind") or "component_set"),
            components=[str(name) for name in (payload.get("components") or [])],
            edges=edges,
            mask={str(key): float(value) for key, value in (payload.get("mask") or {}).items()},
            subspace=dict(payload.get("subspace") or {}),
            meta=dict(payload.get("meta") or {}),
        )


def parse_structure(report: dict) -> CircuitStructure:
    if "structure" in report and isinstance(report["structure"], dict):
        return CircuitStructure.from_dict(report["structure"])
    names = [str(name) for name in (report.get("circuit") or [])]
    return CircuitStructure("component_set", components=names)


def structure_json(structure: CircuitStructure) -> str:
    return json.dumps(structure.to_dict(), indent=2)
