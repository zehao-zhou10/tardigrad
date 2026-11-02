"""Recovery promotion. A later stage may use an init only after this file says so."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.distill.stages import promote_init
from tardigrad.eval import wilson_interval


def pooled_interval(eval_paths: list[Path]) -> tuple[float, float, float] | None:
    """Mean accuracy and Wilson interval from selection eval files."""
    correct = 0
    n = 0
    for path in eval_paths:
        if "tune" in path.parts or "test" in path.parts:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        overall = payload.get("overall") or {}
        if "correct" not in overall or "n" not in overall:
            continue
        correct += int(overall["correct"])
        n += int(overall["n"])
    if n <= 0:
        return None
    low, high = wilson_interval(correct, n)
    return correct / n, low, high


def method_interval(root: Path, method: str, budget: str) -> tuple[float, float, float] | None:
    folder = root / method / budget
    if not folder.exists():
        return None
    paths = sorted(folder.glob("seed-*/eval.json"))
    return pooled_interval(paths)


def student_init_name(root: Path, method: str, budget: str) -> str:
    for path in sorted((root / method / budget).glob("seed-*/meta.json")):
        if "tune" in path.parts:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        name = str(payload.get("student_init") or "")
        if name:
            return name
    return ""


def decide_promotions(root: Path, config: dict, budget: str) -> dict:
    """Compare each recovery pair and list the init kinds that may continue."""
    recovery = config.get("recovery") or {}
    decisions = []
    promoted_inits: list[str] = []
    for pair in recovery.get("compare") or []:
        init_method = str(pair["init"])
        base_method = str(pair["base"])
        init_stats = method_interval(root, init_method, budget)
        base_stats = method_interval(root, base_method, budget)
        init_kind = student_init_name(root, init_method, budget) or str(pair.get("init_kind") or "")
        if init_stats is None or base_stats is None:
            decisions.append(
                {
                    "init": init_method,
                    "base": base_method,
                    "init_kind": init_kind,
                    "promoted": False,
                    "reason": "missing eval",
                }
            )
            continue
        ok = promote_init(*init_stats, *base_stats)
        if ok and init_kind and init_kind not in promoted_inits and init_kind != "base":
            promoted_inits.append(init_kind)
        decisions.append(
            {
                "init": init_method,
                "base": base_method,
                "init_kind": init_kind,
                "promoted": bool(ok),
                "init_accuracy": init_stats[0],
                "init_ci": [init_stats[1], init_stats[2]],
                "base_accuracy": base_stats[0],
                "base_ci": [base_stats[1], base_stats[2]],
            }
        )
    return {
        "rule": str(recovery.get("rule") or "within_ci_or_better"),
        "budget": budget,
        "decisions": decisions,
        "promoted_inits": promoted_inits,
    }


def write_promotion(root: Path, config: dict, budget: str) -> dict | None:
    """Write ``promotion.json`` when the config lists recovery comparisons."""
    if not (config.get("recovery") or {}).get("compare"):
        return None
    payload = decide_promotions(root, config, budget)
    path = root / "promotion.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def allowed_inits(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {"base"} | {str(name) for name in (payload.get("promoted_inits") or [])}


def gate_promoted_inits(config: dict, methods: list[dict]) -> None:
    """Refuse a non-base init that the promotion file does not list.

    Configs without ``promotion.require`` are unchanged.
    """
    promo = config.get("promotion") or {}
    if not promo.get("require"):
        return
    path = Path(str(promo.get("file") or ""))
    if not path.exists():
        raise SystemExit(f"promotion file is missing: {path}")
    allowed = allowed_inits(path)

    def _check(owner: str, init: object) -> None:
        name = str(init or "")
        if name and name not in allowed:
            raise SystemExit(f"{owner} uses init {name}, which is not in {path}")

    for method in methods:
        _check(str(method.get("name") or "method"), method.get("init"))
        for step in method.get("steps") or []:
            _check(str(method.get("name") or "chain"), step.get("init"))
