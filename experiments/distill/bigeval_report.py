#!/usr/bin/env python3
"""Summarize a screen-bigeval-deloop-regionswap run for the lab report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.distill.stats import bootstrap_ci, mean


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pooled_reasoning(rows: list[dict]) -> dict:
    deltas: list[float] = []
    for row in rows:
        trade = row.get("tradeoff") or {}
        reasoning = trade.get("reasoning") or {}
        per = reasoning.get("per_skill") or {}
        for skill, stats in per.items():
            base = float(stats.get("baseline") or 0.0)
            edited = float(stats.get("edited") or 0.0)
            n = int(stats.get("n") or 0)
            deltas.extend([edited - base] * max(n, 1))
    if not deltas:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    lo, hi = bootstrap_ci(deltas, seed=0)
    return {"delta": mean(deltas), "lo": lo, "hi": hi, "n": len(deltas)}


def gpu_hours(run_dir: Path) -> float:
    total = 0.0
    for path in run_dir.rglob("compute.json"):
        try:
            total += float(json.loads(path.read_text()).get("gpu_seconds") or 0.0)
        except (json.JSONDecodeError, OSError):
            continue
    return total / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir
    out: dict = {"run_dir": str(run_dir), "methods": {}, "gpu_hours": gpu_hours(run_dir)}
    for method_dir in sorted(run_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name.startswith("_"):
            continue
        method = method_dir.name
        seeds: dict = {}
        pooled_rows: list[dict] = []
        for seed_dir in sorted(method_dir.glob("matched/seed-*")):
            seed = int(seed_dir.name.split("-")[-1])
            meta_path = seed_dir / "meta.json"
            trade_path = seed_dir / "tradeoff.json"
            guard_path = seed_dir / "guard.json"
            if not meta_path.exists():
                continue
            meta = load_json(meta_path)
            trade = load_json(trade_path) if trade_path.exists() else {}
            guard = load_json(guard_path) if guard_path.exists() else {}
            seeds[str(seed)] = {
                "advanced": meta.get("advanced"),
                "detail": meta.get("detail"),
                "guard_skills": guard.get("skills"),
                "tradeoff": trade,
            }
            pooled_rows.append({"tradeoff": trade})
        out["methods"][method] = {"seeds": seeds, "pooled_reasoning": pooled_reasoning(pooled_rows)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
