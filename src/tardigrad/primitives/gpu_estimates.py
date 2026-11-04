"""GPU-hour estimates for per-primitive discovery and Stage B."""

from __future__ import annotations

from tardigrad.primitives.catalog import PRIMITIVE_IDS


def estimate_gpu_hours(
    *,
    n_primitives: int | None = None,
    n_seeds_stage_b: int = 2,
    probe_gpu_hours: float = 0.738,
    probe_unit_sample: int = 160,
    full_units: int = 480,
    probe_items_per_skill: int = 4,
    full_items_per_skill: int = 12,
    mask_step_ratio: float = 2.0,
) -> dict:
    """Extrapolate from the circuit-discovery probe on SmolLM2-135M base."""
    n_primitives = int(n_primitives or len(PRIMITIVE_IDS))
    unit_ratio = full_units / max(1, probe_unit_sample)
    item_ratio = full_items_per_skill / max(1, probe_items_per_skill)
    discover_scale = unit_ratio * item_ratio
    per_primitive_discover = probe_gpu_hours * discover_scale * (0.85 + 0.15 * mask_step_ratio / 2.0)
    discovery_total = per_primitive_discover * n_primitives
    # Stage B: ~15% of discovery wall per primitive per seed (mask backwards dominated discovery).
    per_primitive_stage_b = per_primitive_discover * 0.18
    stage_b_total = per_primitive_stage_b * n_primitives * int(n_seeds_stage_b)
    return {
        "assumptions": {
            "probe_gpu_hours": probe_gpu_hours,
            "probe_unit_sample": probe_unit_sample,
            "full_units": full_units,
            "items_per_skill": full_items_per_skill,
            "mask_step_ratio": mask_step_ratio,
            "n_primitives": n_primitives,
            "n_seeds_stage_b": n_seeds_stage_b,
        },
        "per_primitive_discovery_gpu_h": round(per_primitive_discover, 2),
        "discovery_total_gpu_h": round(discovery_total, 2),
        "per_primitive_stage_b_gpu_h": round(per_primitive_stage_b, 2),
        "stage_b_total_gpu_h": round(stage_b_total, 2),
        "grand_total_gpu_h": round(discovery_total + stage_b_total, 2),
    }
