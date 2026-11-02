"""Staged screens: one-factor, chains, and a small interaction grid.

Chains are declarative. Compute for a chain is the sum of its steps.
"""

from __future__ import annotations

import copy


def one_factor_methods(baseline: dict, factors: dict) -> list[dict]:
    """Stage 1. The baseline plus one change at a time."""
    methods = []
    base = copy.deepcopy(baseline)
    base.setdefault("name", "baseline")
    methods.append(base)
    for factor, values in factors.items():
        for value in values:
            if value == base.get(factor):
                continue
            variant = copy.deepcopy(base)
            variant[factor] = value
            variant["name"] = f"{base['name']}__{factor}_{_slug(value)}"
            variant["_changed"] = factor
            methods.append(variant)
    return methods


def expand_chains(chains: list[dict]) -> list[dict]:
    """Stage 2. Each chain lists steps. The runner trains them in order."""
    expanded = []
    for chain in chains:
        steps = list(chain.get("steps") or [])
        if len(steps) < 2:
            raise ValueError(f"chain {chain.get('name')} needs at least two steps")
        expanded.append(
            {
                "name": chain["name"],
                "kind": "chain",
                "steps": steps,
                "objective": "chain",
                "source": steps[0].get("source", "answer"),
            }
        )
    return expanded


def interaction_grid(baseline: dict, factor_a: str, values_a: list, factor_b: str, values_b: list) -> list[dict]:
    """Stage 3. Only the cross of two factors, on top of the baseline values."""
    methods = []
    for left in values_a:
        for right in values_b:
            variant = copy.deepcopy(baseline)
            variant[factor_a] = left
            variant[factor_b] = right
            variant["name"] = f"ix__{_slug(left)}__{_slug(right)}"
            variant["_factors"] = [factor_a, factor_b]
            methods.append(variant)
    return methods


def promote_init(init_mean: float, init_lo: float, init_hi: float, base_mean: float, base_lo: float, base_hi: float) -> bool:
    """True when the init beats the base or its interval meets the base interval.

    A worse init whose interval is disjoint from the base stays out of pipelines.
    """
    if init_mean > base_mean:
        return True
    overlaps = init_lo <= base_hi and base_lo <= init_hi
    return bool(overlaps)


def recovery_schedule(base_steps: int, multipliers: tuple[int, ...] = (2, 4)) -> list[dict]:
    """Prune and low-rank at extra steps, and base SFT at the same step count.

    The base row uses the recovery length so the comparison counts those steps.
    """
    if base_steps < 1:
        raise ValueError("base_steps must be positive")
    rows = []
    for mult in multipliers:
        steps = int(base_steps) * int(mult)
        for init in ("base", "prune", "lowrank"):
            rows.append(
                {
                    "name": f"recovery_{init}_x{mult}",
                    "init": init,
                    "objective": "sft",
                    "source": "answer",
                    "max_steps": steps,
                    "multiplier": int(mult),
                    "matched_to": "recovery_steps",
                }
            )
    return rows


def sum_compute(parts: list[dict]) -> dict:
    """Add FLOPs and token counts across chain steps. Eval seconds stay separate."""
    total = {
        "train_flops_total": 0,
        "train_tokens_non_pad": 0,
        "optimizer_steps": 0,
        "wall_seconds": 0.0,
        "gpu_seconds": 0.0,
        "eval_gpu_seconds": 0.0,
        "steps": len(parts),
    }
    for part in parts:
        total["train_flops_total"] += int(part.get("train_flops_total") or 0)
        total["train_tokens_non_pad"] += int(part.get("train_tokens_non_pad") or part.get("train_tokens") or 0)
        total["optimizer_steps"] += int(part.get("optimizer_steps") or 0)
        total["wall_seconds"] += float(part.get("wall_seconds") or 0.0)
        total["gpu_seconds"] += float(part.get("gpu_seconds") or 0.0)
        total["eval_gpu_seconds"] += float(part.get("eval_gpu_seconds") or 0.0)
    return total


def _slug(value) -> str:
    text = str(value).replace(" ", "_").replace("/", "_")
    return text[:40]
