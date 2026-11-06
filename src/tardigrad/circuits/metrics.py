"""Bootstrap confidence intervals and faithfulness metrics."""

from __future__ import annotations

import math
import random


def mean_std(values: list[float]) -> tuple[float, float]:
    count = len(values)
    if count == 0:
        return 0.0, 0.0
    mean = sum(values) / count
    if count == 1:
        return mean, 0.0
    var = sum((item - mean) ** 2 for item in values) / (count - 1)
    return mean, math.sqrt(var)


def bootstrap_ci(values: list[float], *, seed: int = 0, samples: int = 400, alpha: float = 0.05) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = random.Random(int(seed))
    n = len(values)
    draws: list[float] = []
    for _ in range(max(1, int(samples))):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        draws.append(sum(sample) / n)
    draws.sort()
    lo_index = max(0, int((alpha / 2) * len(draws)))
    hi_index = min(len(draws) - 1, int((1 - alpha / 2) * len(draws)) - 1)
    mean, std = mean_std(values)
    return {
        "mean": float(mean),
        "std": float(std),
        "lo": float(draws[lo_index]),
        "hi": float(draws[hi_index]),
        "n": int(n),
    }


def bootstrap_ci_clustered(
    values: list[float],
    clusters: list,
    *,
    seed: int = 0,
    samples: int = 400,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap that resamples *clusters*, not rows.

    Step-level rows are not independent: several scored tokens belong to one
    episode, so a row bootstrap narrows the interval artificially (pseudo
    replication). Resampling episodes and aggregating all their rows keeps the
    unit of analysis honest.
    """
    if len(values) != len(clusters):
        raise ValueError("values and clusters must be the same length")
    if not values:
        return {"mean": 0.0, "std": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    grouped: dict[object, list[float]] = {}
    for value, cluster in zip(values, clusters):
        grouped.setdefault(cluster, []).append(float(value))
    keys = list(grouped)
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(samples))):
        picked = [keys[rng.randrange(len(keys))] for _ in keys]
        pool = [value for key in picked for value in grouped[key]]
        if pool:
            draws.append(sum(pool) / len(pool))
    if not draws:
        return {"mean": 0.0, "std": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    draws.sort()
    lo_index = max(0, int((alpha / 2) * len(draws)))
    hi_index = min(len(draws) - 1, int((1 - alpha / 2) * len(draws)) - 1)
    mean, std = mean_std(values)
    return {
        "mean": float(mean),
        "std": float(std),
        "lo": float(draws[lo_index]),
        "hi": float(draws[hi_index]),
        "n": int(len(values)),
        "n_clusters": int(len(grouped)),
    }


def faithfulness(completeness_drop: float, circuit_drop: float) -> float:
    """Share of the full-model drop explained by ablating the circuit."""
    if abs(completeness_drop) < 1e-8:
        return 0.0
    return float(circuit_drop / completeness_drop)


def completeness(recovered: float, total_gap: float) -> float:
    """Share of the corrupt-to-clean gap recovered by patching the circuit."""
    if abs(total_gap) < 1e-8:
        return 0.0
    return float(recovered / total_gap)
