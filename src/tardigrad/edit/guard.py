"""Across-the-board guard. An edit advances only when no skill regresses beyond its CI.

Accuracy skills are higher-better. Perplexity is lower-better. The interval
is a paired bootstrap of the per-item difference, from ``experiments.distill.stats``.
"""

from __future__ import annotations

from experiments.distill.stats import bootstrap_ci


def regression_guard(
    baseline: dict[str, list[float]],
    edited: dict[str, list[float]],
    higher_better: dict[str, bool],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    skills = {}
    advance = True
    for skill, old in baseline.items():
        new = edited[skill]
        if len(old) != len(new):
            raise ValueError(f"{skill} score lists differ in length: {len(old)} vs {len(new)}")
        if higher_better.get(skill, True):
            deltas = [float(after) - float(before) for before, after in zip(old, new)]
        else:
            deltas = [float(before) - float(after) for before, after in zip(old, new)]
        interval = bootstrap_ci(deltas, n_boot=n_boot, alpha=0.05, seed=seed)
        # A tie has a point interval at 0 and does not count as a regression.
        regresses = float(interval["hi"]) < -1e-8
        if regresses:
            advance = False
        skills[skill] = {
            "delta": float(interval["mean"]),
            "lo": float(interval["lo"]),
            "hi": float(interval["hi"]),
            "n": len(deltas),
            "higher_better": bool(higher_better.get(skill, True)),
            "regresses": regresses,
            "baseline_mean": sum(old) / len(old) if old else 0.0,
            "edited_mean": sum(new) / len(new) if new else 0.0,
        }
    return {"advance": advance, "skills": skills}


def tradeoff_guard(
    baseline: dict[str, list[float]],
    edited: dict[str, list[float]],
    control: dict[str, list[float]] | None,
    higher_better: dict[str, bool],
    *,
    config: dict | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Opt-in trade-off. The default path remains ``regression_guard``."""
    from tardigrad.edit.tradeoff import decide

    return decide(
        baseline,
        edited,
        control,
        higher_better,
        config=config,
        n_boot=n_boot,
        seed=seed,
    )
