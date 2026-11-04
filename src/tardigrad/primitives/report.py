"""Write per-primitive proof reports."""

from __future__ import annotations

import json
from pathlib import Path


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if k != "state"}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_primitive_proof_report(out_dir: Path, payload: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "proof.json"
    md_path = out_dir / "proof.md"
    json_path.write_text(json.dumps(_json_safe(payload), indent=2) + "\n")
    prim = payload.get("primitive_id") or "unknown"
    lines = [
        f"# Primitive proof: {prim}",
        "",
        f"Structure: {(payload.get('discovery') or {}).get('structure', {}).get('kind', 'n/a')}",
        "",
        "## Necessity",
        "",
    ]
    nec = (payload.get("proof") or {}).get("necessity") or {}
    gap = nec.get("necessity_gap") or {}
    lines.append(f"Target circuit vs random ablation gap mean: {gap.get('mean', 0.0):.4f} CI [{gap.get('lo')}, {gap.get('hi')}]")
    lines.extend(["", "## Sufficiency", ""])
    suf = (payload.get("proof") or {}).get("sufficiency") or {}
    rec = suf.get("recovery") or {}
    lines.append(
        f"Patch recovery mean: {rec.get('mean', 0.0):.4f}; fraction fixed: {suf.get('fraction_fixed', 0.0):.3f}"
    )
    lines.extend(["", "## Specificity", ""])
    spec = (payload.get("proof") or {}).get("specificity") or {}
    for surface, stats in (spec.get("by_surface") or {}).items():
        lines.append(f"- {surface}: ablation mean {stats.get('mean', 0.0):.4f}")
    overlap = spec.get("peer_overlap") or {}
    if overlap:
        lines.append("")
        lines.append("Peer overlap (Jaccard):")
        for peer, value in overlap.items():
            lines.append(f"- {peer}: {value:.3f}")
    stage_b = payload.get("stage_b") or {}
    step_acc = payload.get("step_accuracy") or {}
    if step_acc:
        lines.extend(["", "## Base per-step accuracy (teacher-forced, val)", ""])
        lines.append("| primitive | per-step acc | 95% CI | N step tokens | N steps | predicted full | observed full |")
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
        for row in step_acc.get("table") or []:
            ci = f"[{row.get('per_step_ci_lo', 0):.3f}, {row.get('per_step_ci_hi', 0):.3f}]"
            lines.append(
                f"| {row.get('primitive')} | {row.get('per_step_acc', 0):.3f} | {ci} | "
                f"{row.get('n_step_tokens', 0)} | {row.get('max_n_steps', '-')} | "
                f"{row.get('predicted_full_success', 0):.3f} | {row.get('observed_full_success', 0):.3f} |"
            )
        lines.extend(["", "### Compounding detail", ""])
        for prim, detail in (step_acc.get("by_primitive") or {}).items():
            lines.append(f"**{prim}**")
            for row in detail.get("compounding") or []:
                lines.append(
                    f"- n={row.get('n_steps')}: predicted={row.get('predicted_success', 0):.3f} "
                    f"observed={row.get('observed_success', 0):.3f} (episodes={row.get('n_episodes')})"
                )
            lines.append("")
    if stage_b:
        lines.extend(["", "## Stage B arms", ""])
        for arm_name in (stage_b.get("arms") or {}):
            losses = stage_b["arms"][arm_name].get("losses") or []
            final = losses[-1] if losses else None
            lines.append(f"- {arm_name}: final loss {final}")
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path
