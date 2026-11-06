#!/usr/bin/env python3
"""Summarize a screen-bigeval run: per-seed and pooled deltas with CIs vs base and vs control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.distill.stats import bootstrap_ci, mean


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def ci_band(row: dict) -> dict:
    return {
        "delta": float(row.get("delta", row.get("mean", 0.0))),
        "lo": float(row.get("lo", 0.0)),
        "hi": float(row.get("hi", 0.0)),
        "n": int(row.get("n", 0)),
    }


def pool_reasoning_skills(trades: list[dict]) -> dict:
    """Pool gsm8k+arc+procedural item-level deltas across tradeoff rows."""
    deltas: list[float] = []
    for trade in trades:
        per = (trade.get("reasoning") or {}).get("per_skill") or {}
        for stats in per.values():
            d = float(stats.get("edited", 0.0)) - float(stats.get("baseline", 0.0))
            deltas.extend([d] * int(stats.get("n") or 0))
    if not deltas:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    ci = bootstrap_ci(deltas, seed=0)
    return {
        "delta": ci["mean"],
        "lo": ci["lo"],
        "hi": ci["hi"],
        "n": ci["n"],
    }


def summarize_seed(trade: dict, guard: dict, meta: dict) -> dict:
    reasoning = trade.get("reasoning") or {}
    facts = trade.get("facts") or {}
    control = trade.get("control") or {}
    paired = control.get("paired_edit_minus_control") or {}
    ppl = trade.get("perplexity") or {}
    return {
        "advanced": trade.get("advance"),
        "failed_checks": trade.get("failed") or [],
        "components": (meta.get("detail") or {}).get("components"),
        "reasoning_vs_base": ci_band(reasoning),
        "reasoning_per_skill": reasoning.get("per_skill") or {},
        "paired_edit_minus_control_reasoning": ci_band(paired) if paired else None,
        "control_reasoning_gain": control.get("control_reasoning_gain"),
        "beats_control_reasoning": control.get("beats_reasoning"),
        "facts": {
            "baseline": facts.get("baseline_accuracy"),
            "edited": facts.get("edited_accuracy"),
            "drop": facts.get("drop"),
            "n": facts.get("n"),
            "within_budget": facts.get("within_budget"),
            "budget": facts.get("budget"),
        },
        "control_facts_drop": control.get("control_facts_drop"),
        "beats_control_facts": control.get("facts_loss_ok"),
        "perplexity": {
            "baseline": ppl.get("baseline"),
            "edited": ppl.get("edited"),
            "increase": ppl.get("increase"),
            "ok": ppl.get("ok"),
        },
        "guard_checks": trade.get("checks") or {},
        "summary": trade.get("summary"),
        "ifeval": (guard.get("skills") or {}).get("ifeval"),
        "general_ppl_guard": (guard.get("skills") or {}).get("general_ppl"),
    }


def gpu_hours(run_dir: Path) -> float:
    total = 0.0
    for path in run_dir.rglob("compute.json"):
        try:
            total += float(json.loads(path.read_text()).get("gpu_seconds") or 0.0)
        except (json.JSONDecodeError, OSError):
            continue
    return round(total / 3600.0, 2)


def build_report(run_dir: Path) -> dict:
    out: dict = {
        "run_dir": str(run_dir),
        "gpu_hours": gpu_hours(run_dir),
        "job_exit": (run_dir / "job.exit").read_text().strip() if (run_dir / "job.exit").exists() else None,
        "base_pretrained": {},
        "methods": {},
    }
    for seed_dir in sorted((run_dir / "base_pretrained").glob("matched/seed-*")) if (run_dir / "base_pretrained").exists() else []:
        seed = seed_dir.name.split("-")[-1]
        path = seed_dir / "scores.json"
        if path.exists():
            out["base_pretrained"][seed] = load_json(path)
    for method_dir in sorted(run_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name in {"baseline", "_edit_cache", "base_pretrained"}:
            continue
        method = method_dir.name
        seed_rows: dict[str, dict] = {}
        trades: list[dict] = []
        for seed_dir in sorted(method_dir.glob("matched/seed-*")):
            seed = seed_dir.name.split("-")[-1]
            trade_path = seed_dir / "tradeoff.json"
            if not trade_path.exists():
                continue
            trade = load_json(trade_path)
            guard = load_json(seed_dir / "guard.json") if (seed_dir / "guard.json").exists() else {}
            meta = load_json(seed_dir / "meta.json")
            seed_rows[seed] = summarize_seed(trade, guard, meta)
            trades.append(trade)
        out["methods"][method] = {
            "seeds": seed_rows,
            "pooled_reasoning_vs_base": pool_reasoning_skills(trades),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--write", type=Path, default=None, help="also write JSON report here")
    args = parser.parse_args()
    report = build_report(args.run_dir)
    text = json.dumps(report, indent=2)
    print(text)
    out_path = args.write or (args.run_dir / "bigeval_report.json")
    out_path.write_text(text + "\n")


if __name__ == "__main__":
    main()
