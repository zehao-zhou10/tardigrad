"""JSON and SVG reports for one importance map."""

from __future__ import annotations

import json
from pathlib import Path


def _color(value: float, limit: float) -> str:
    if limit <= 0:
        return "#dddddd"
    clipped = max(-1.0, min(1.0, value / limit))
    if clipped >= 0:
        red = 255
        green = int(255 * (1.0 - clipped))
        blue = int(255 * (1.0 - clipped))
    else:
        red = int(255 * (1.0 + clipped))
        green = int(255 * (1.0 + clipped))
        blue = 255
    return f"#{red:02x}{green:02x}{blue:02x}"


def write_heatmap(skill: str, rows: list[dict], path: Path, n_heads: int) -> None:
    """One row per layer. Columns are heads, then the MLP, then the layer."""
    by_name = {row["name"]: row for row in rows}
    layers = sorted({int(row["layer"]) for row in rows})
    effects = [abs(float(row["zero_effect"])) for row in rows]
    effects.sort()
    limit = effects[int(0.95 * (len(effects) - 1))] if effects else 1.0
    limit = max(limit, 1e-6)
    cell = 14
    label = 36
    width = label + (n_heads + 2) * cell + 8
    height = 28 + len(layers) * cell + 8
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<text x="4" y="14" font-size="11">{skill} zero-ablation effect</text>',
    ]
    headers = [f"H{head}" for head in range(n_heads)] + ["MLP", "LAYER"]
    for col, header in enumerate(headers):
        x = label + col * cell
        parts.append(f'<text x="{x}" y="26" font-size="8">{header}</text>')
    for row_index, layer in enumerate(layers):
        y = 30 + row_index * cell
        parts.append(f'<text x="2" y="{y + 10}" font-size="8">L{layer}</text>')
        names = [f"L{layer}.H{head}" for head in range(n_heads)]
        names.append(f"L{layer}.MLP")
        names.append(f"L{layer}.LAYER")
        for col, name in enumerate(names):
            value = float(by_name.get(name, {}).get("zero_effect", 0.0))
            x = label + col * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" '
                f'fill="{_color(value, limit)}"><title>{name} {value:.4f}</title></rect>'
            )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")


def write_importance(report: dict, directory: Path, n_heads: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "importance.json").write_text(json.dumps(report, indent=2) + "\n")
    for skill, payload in (report.get("skills") or {}).items():
        write_heatmap(skill, payload.get("components") or [], directory / f"{skill}.svg", n_heads)


def write_tradeoff(directory: Path, decision: dict) -> None:
    """Write the trade-off numbers for one edit."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tradeoff.json").write_text(json.dumps(decision, indent=2) + "\n")
