"""Write circuit discovery outputs."""

from __future__ import annotations

import json
from pathlib import Path


def write_circuit_report(out_dir: Path, payload: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "circuit.json"
    md_path = out_dir / "circuit.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Circuit report",
        "",
        f"Train items: {payload.get('n_train', 0)}",
        f"Units scanned: {payload.get('units', 0)}",
        f"Structure kind: {(payload.get('structure') or {}).get('kind', 'component_set')}",
        "",
        "## Selected structure",
        "",
    ]
    structure = payload.get("structure") or {}
    kind = structure.get("kind") or "component_set"
    if kind == "edge_set":
        for edge in structure.get("edges") or []:
            lines.append(f"- edge {edge[0]} -> {edge[1]}")
    elif kind == "neuron_mask":
        for name, weight in (structure.get("mask") or {}).items():
            lines.append(f"- mask {name}: {float(weight):.4f}")
    elif kind == "low_rank_subspace":
        sub = structure.get("subspace") or {}
        lines.append(f"- rank {sub.get('rank')} layers {sub.get('layers')}")
    else:
        for name in payload.get("circuit") or structure.get("components") or []:
            lines.append(f"- {name}")
    validation = payload.get("validation") or {}
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"Faithfulness: {validation.get('faithfulness', 0.0):.4f}",
            f"Completeness: {validation.get('completeness', 0.0):.4f}",
            f"Random beats circuit: {validation.get('random_beats_circuit')}",
            "",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path
