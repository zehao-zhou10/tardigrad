"""Seed/item uncertainty and matched-compute helpers.

Stdlib only, so the screen can report a 95% CI and a paired "A beats B"
test without torch.
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sample_std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (n - 1))


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for the mean.

    Returns mean, sample std, and the central ``1 - alpha`` interval.
    A constant sample collapses to a point interval.
    """
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "lo": 0.0, "hi": 0.0, "n": 0, "n_boot": n_boot}
    mu = mean(xs)
    std = sample_std(xs)
    if n == 1 or std == 0.0:
        return {"mean": mu, "std": std, "lo": mu, "hi": mu, "n": n, "n_boot": n_boot}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        draw = [xs[rng.randrange(n)] for _ in range(n)]
        boots.append(mean(draw))
    boots.sort()
    lo_i = int(math.floor((alpha / 2) * (n_boot - 1)))
    hi_i = int(math.ceil((1 - alpha / 2) * (n_boot - 1)))
    hi_i = min(n_boot - 1, hi_i)
    return {
        "mean": mu,
        "std": std,
        "lo": boots[lo_i],
        "hi": boots[hi_i],
        "n": n,
        "n_boot": n_boot,
    }


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Paired bootstrap of mean(a - b).

    ``p`` is a two-sided bootstrap p-value: twice the fraction of resampled
    mean differences that fall on the opposite side of 0 from the estimate
    (including exact zeros in both tails).
    """
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    ci = bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)
    n = len(diffs)
    if n == 0:
        return {**ci, "delta": 0.0, "p": 1.0}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        draw = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(mean(draw))
    n_le = sum(m <= 0.0 for m in boots)
    n_ge = sum(m >= 0.0 for m in boots)
    p = min(1.0, 2.0 * min(n_le, n_ge) / n_boot)
    return {**ci, "delta": ci["mean"], "p": p}


def sign_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided sign test on paired scores.  Ties are discarded."""
    wins = losses = ties = 0
    for x, y in zip(a, b):
        if x > y:
            wins += 1
        elif x < y:
            losses += 1
        else:
            ties += 1
    n = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n": n,
        "p": _sign_test_p(wins, losses),
    }


def _sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # P(X <= k) for X ~ Binomial(n, 0.5), then two-sided.
    log_two = n * math.log(2.0)
    total = 0.0
    for i in range(k + 1):
        logp = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_two
        total += math.exp(logp)
    return min(1.0, 2.0 * total)


def apply_compute_cap(
    budget: dict,
    token_cap: int | None = None,
    step_cap: int | None = None,
) -> dict:
    """Clamp a screen budget to a matched token (or step) cap.

    A cap never raises a budget that is already smaller.  A missing or zero
    budget is set to the cap so every method is compared at the same ceiling.
    """
    out = dict(budget)
    if token_cap is not None and int(token_cap) > 0:
        cap = int(token_cap)
        current = int(out.get("max_tokens") or 0)
        out["max_tokens"] = cap if current <= 0 else min(current, cap)
        out["token_cap"] = cap
    if step_cap is not None and int(step_cap) > 0:
        cap = int(step_cap)
        current = int(out.get("max_steps") or 0)
        out["max_steps"] = cap if current <= 0 else min(current, cap)
        out["step_cap"] = cap
    return out


def per_item_means(payloads: Sequence[dict]) -> dict[str, float]:
    """Mean correctness per item id across seeds (same eval items)."""
    total: dict[str, float] = {}
    count: dict[str, int] = {}
    for payload in payloads:
        for item in payload.get("items") or []:
            item_id = str(item.get("id") or "")
            if not item_id:
                continue
            total[item_id] = total.get(item_id, 0.0) + (1.0 if item.get("correct") else 0.0)
            count[item_id] = count.get(item_id, 0) + 1
    return {item_id: total[item_id] / count[item_id] for item_id in total}


def align_means(left: dict[str, float], right: dict[str, float]) -> tuple[list[float], list[float]]:
    keys = sorted(set(left) & set(right))
    return [left[k] for k in keys], [right[k] for k in keys]
