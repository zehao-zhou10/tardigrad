"""Opt-in trade-off between reasoning gain and facts loss.

The default edit guard stays ``regression_guard``. This mode accepts an
edit only when the reasoning interval is above zero, the facts drop stays
inside a budget, the gain covers the facts loss at the exchange rate,
perplexity stays inside a tolerance, no other skill interval lies fully
below zero, and the edit beats a same-size random edit.
"""

from __future__ import annotations

import torch
from torch import nn

from experiments.distill.stats import bootstrap_ci, mean
from tardigrad.edit.data import FACTS_SKILLS, PPL_SKILLS, REASONING_SKILLS
from tardigrad.edit.facts import item_flips

DEFAULT_FACTS_BUDGET = 0.02
DEFAULT_EXCHANGE_RATE = 1.0
DEFAULT_PPL_TOLERANCE = 1.0
DEFAULT_CONTROL_SLACK = 0.0


def guard_mode(config: dict | None) -> str:
    name = str((config or {}).get("guard") or "regression")
    if name not in {"regression", "tradeoff"}:
        raise ValueError(f"unknown guard: {name}")
    return name


def _names(config: dict | None, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if config and key in config and config[key] is not None:
        return tuple(str(item) for item in config[key])
    return tuple(default)


def skill_groups(config: dict | None = None) -> dict[str, tuple[str, ...]]:
    return {
        "reasoning": _names(config, "reasoning_skills", REASONING_SKILLS),
        "facts": _names(config, "facts_skills", FACTS_SKILLS),
        "perplexity": _names(config, "ppl_skills", PPL_SKILLS),
    }


def _deltas(
    baseline: dict[str, list[float]],
    other: dict[str, list[float]],
    skills: tuple[str, ...],
    higher_better: dict[str, bool],
) -> list[float]:
    values = []
    for skill in skills:
        if skill not in baseline and skill not in other:
            continue
        if skill not in baseline or skill not in other:
            raise ValueError(f"{skill} is missing from one score list")
        old = baseline[skill]
        new = other[skill]
        if len(old) != len(new):
            raise ValueError(f"{skill} score lists differ in length: {len(old)} vs {len(new)}")
        sign = 1.0 if higher_better.get(skill, True) else -1.0
        values.extend(sign * (float(after) - float(before)) for before, after in zip(old, new))
    return values


def _skill_means(baseline: dict[str, list[float]], edited: dict[str, list[float]], skills: tuple[str, ...]) -> dict:
    rows = {}
    for skill in skills:
        if skill not in baseline or skill not in edited:
            continue
        old = [float(item) for item in baseline[skill]]
        new = [float(item) for item in edited[skill]]
        rows[skill] = {
            "baseline": mean(old),
            "edited": mean(new),
            "delta": mean(new) - mean(old),
            "n": len(old),
        }
    return rows


def delta_signature(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> list[dict]:
    """Relative L2 change for each floating tensor the edit wrote."""
    rows = []
    for key, old in before.items():
        new = after[key]
        if not torch.is_tensor(old) or not old.is_floating_point():
            continue
        if old.shape != new.shape:
            raise ValueError(f"{key} changed shape")
        old_f = old.detach().float().cpu()
        new_f = new.detach().float().cpu()
        base = torch.linalg.vector_norm(old_f)
        if float(base) < 1e-8:
            continue
        change = torch.linalg.vector_norm(new_f - old_f)
        relative = float(change / base)
        if relative <= 1e-6:
            continue
        rows.append({"name": key, "relative": relative})
    return rows


def apply_matched_random_edit(
    model: nn.Module,
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    seed: int,
) -> dict:
    """Replace the edit with random noise of the same relative size.

    The model starts from ``before``. Each changed tensor gets a random
    direction with the same relative L2 norm as the edit.
    """
    from tardigrad.edit.components import restore_state

    signature = delta_signature(before, after)
    restore_state(model, before)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    seen: set[int] = set()
    applied = []
    achieved = []
    with torch.no_grad():
        for row in signature:
            name = row["name"]
            tensor = params.get(name)
            if tensor is None:
                tensor = buffers.get(name)
            if tensor is None:
                raise KeyError(f"random edit cannot find {name}")
            identity = int(tensor.data_ptr())
            if identity in seen:
                continue
            seen.add(identity)
            old = before[name].detach().float().to(tensor.device)
            noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
            norm = torch.linalg.vector_norm(noise).clamp(min=1e-8)
            base = torch.linalg.vector_norm(old).clamp(min=1e-8)
            delta = noise.to(tensor.device) / norm * (float(row["relative"]) * base)
            updated = old + delta
            tensor.copy_(updated.to(dtype=tensor.dtype))
            got = torch.linalg.vector_norm(tensor.detach().float() - old) / base
            applied.append(name)
            achieved.append(float(got))
    relatives = [float(row["relative"]) for row in signature]
    return {
        "n_tensors": len(applied),
        "mean_relative": mean(relatives),
        "max_relative": max(relatives) if relatives else 0.0,
        "mean_achieved_relative": mean(achieved),
        "names": applied[:20],
        "empty": not applied,
        "seed": int(seed),
    }


def decide(
    baseline: dict[str, list[float]],
    edited: dict[str, list[float]],
    control: dict[str, list[float]] | None,
    higher_better: dict[str, bool],
    *,
    config: dict | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Return the trade-off decision and the numbers behind it."""
    from tardigrad.edit.guard import regression_guard

    groups = skill_groups(config)
    cfg = config or {}
    budget = float(cfg.get("facts_budget", DEFAULT_FACTS_BUDGET))
    rate = float(cfg.get("exchange_rate", DEFAULT_EXCHANGE_RATE))
    ppl_tolerance = float(cfg.get("ppl_tolerance", DEFAULT_PPL_TOLERANCE))
    slack = float(cfg.get("control_facts_slack", DEFAULT_CONTROL_SLACK))
    guard = regression_guard(baseline, edited, higher_better, n_boot=n_boot, seed=seed)
    reasoning_delta = _deltas(baseline, edited, groups["reasoning"], higher_better)
    reasoning = bootstrap_ci(reasoning_delta, n_boot=n_boot, alpha=0.05, seed=seed)
    reasoning_ok = int(reasoning["n"]) > 0 and float(reasoning["lo"]) > 1e-12
    facts_base, facts_edit = _concat(baseline, groups["facts"]), _concat(edited, groups["facts"])
    if not facts_base or not facts_edit:
        flips = {
            "n": 0,
            "baseline_accuracy": 0.0,
            "edited_accuracy": 0.0,
            "drop": 0.0,
            "right_to_wrong": 0,
            "right_to_wrong_items": [],
            "wrong_to_right": 0,
            "wrong_to_right_items": [],
        }
        facts_ok = False
    else:
        flips = item_flips(facts_base, facts_edit)
        facts_ok = float(flips["drop"]) <= budget + 1e-12
    loss = max(0.0, float(flips["drop"]))
    gain = float(reasoning["mean"])
    exchange_ok = gain > rate * loss + 1e-12
    ppl_names = [skill for skill in groups["perplexity"] if skill in baseline and skill in edited]
    if ppl_names:
        skill = ppl_names[0]
        base_ppl = mean([float(item) for item in baseline[skill]])
        edit_ppl = mean([float(item) for item in edited[skill]])
        increase = edit_ppl - base_ppl
        ppl_ok = increase <= ppl_tolerance + 1e-12
        perplexity = {
            "skill": skill,
            "present": True,
            "baseline": base_ppl,
            "edited": edit_ppl,
            "increase": increase,
            "tolerance": ppl_tolerance,
            "ok": ppl_ok,
        }
    else:
        ppl_ok = True
        perplexity = {"present": False, "tolerance": ppl_tolerance, "ok": True, "increase": 0.0}
    covered = set(groups["reasoning"]) | set(groups["facts"]) | set(groups["perplexity"])
    other = {}
    other_ok = True
    for skill, row in guard["skills"].items():
        if skill in covered:
            continue
        regresses = bool(row["regresses"])
        other[skill] = {
            "delta": row["delta"],
            "lo": row["lo"],
            "hi": row["hi"],
            "regresses": regresses,
        }
        if regresses:
            other_ok = False
    control_report = _control_report(
        baseline,
        edited,
        control,
        higher_better,
        groups,
        reasoning_delta,
        slack,
        n_boot,
        seed,
    )
    checks = {
        "reasoning_ci": reasoning_ok,
        "facts_budget": facts_ok,
        "exchange": exchange_ok,
        "perplexity": ppl_ok,
        "other_skills": other_ok,
        "control_reasoning": bool(control_report["beats_reasoning"]),
        "control_facts": bool(control_report["facts_loss_ok"]),
    }
    advance = all(checks.values())
    failed = [name for name, ok in checks.items() if not ok]
    facts_report = {
        **flips,
        "budget": budget,
        "loss": loss,
        "within_budget": facts_ok,
        "per_skill": _skill_means(baseline, edited, groups["facts"]),
    }
    summary = _summary(advance, reasoning, facts_report, perplexity, control_report, rate)
    return {
        "mode": "tradeoff",
        "advance": advance,
        "checks": checks,
        "reasoning": {
            "skills": list(groups["reasoning"]),
            "delta": gain,
            "lo": float(reasoning["lo"]),
            "hi": float(reasoning["hi"]),
            "n": int(reasoning["n"]),
            "ci_above_zero": reasoning_ok,
            "per_skill": _skill_means(baseline, edited, groups["reasoning"]),
        },
        "facts": facts_report,
        "exchange": {
            "rate": rate,
            "gain": gain,
            "loss": loss,
            "ok": exchange_ok,
        },
        "perplexity": perplexity,
        "other_skills": other,
        "control": control_report,
        "failed": failed,
        "summary": summary,
    }


def _concat(scores: dict[str, list[float]], skills: tuple[str, ...]) -> list[float]:
    values = []
    for skill in skills:
        if skill in scores:
            values.extend(float(item) for item in scores[skill])
    return values


def _control_report(
    baseline: dict[str, list[float]],
    edited: dict[str, list[float]],
    control: dict[str, list[float]] | None,
    higher_better: dict[str, bool],
    groups: dict[str, tuple[str, ...]],
    edit_delta: list[float],
    slack: float,
    n_boot: int,
    seed: int,
) -> dict:
    if not control:
        return {
            "present": False,
            "beats_reasoning": False,
            "facts_loss_ok": False,
            "slack": slack,
        }
    control_delta = _deltas(baseline, control, groups["reasoning"], higher_better)
    edit_gain = mean(edit_delta)
    control_gain = mean(control_delta)
    beats = edit_gain > control_gain + 1e-8
    edit_facts = item_flips(_concat(baseline, groups["facts"]), _concat(edited, groups["facts"])) if _concat(baseline, groups["facts"]) else None
    control_facts = item_flips(_concat(baseline, groups["facts"]), _concat(control, groups["facts"])) if _concat(baseline, groups["facts"]) and _concat(control, groups["facts"]) else None
    if edit_facts is None or control_facts is None:
        facts_ok = False
        edit_drop = None
        control_drop = None
    else:
        edit_drop = float(edit_facts["drop"])
        control_drop = float(control_facts["drop"])
        facts_ok = edit_drop <= control_drop + float(slack) + 1e-12
    paired = bootstrap_ci(
        [float(left) - float(right) for left, right in zip(edit_delta, control_delta)] if len(edit_delta) == len(control_delta) else [],
        n_boot=n_boot,
        alpha=0.05,
        seed=seed + 1,
    )
    return {
        "present": True,
        "reasoning_gain": edit_gain,
        "control_reasoning_gain": control_gain,
        "beats_reasoning": beats,
        "facts_drop": edit_drop,
        "control_facts_drop": control_drop,
        "control_right_to_wrong": None if control_facts is None else control_facts["right_to_wrong"],
        "control_right_to_wrong_items": [] if control_facts is None else control_facts["right_to_wrong_items"],
        "facts_loss_ok": facts_ok,
        "slack": float(slack),
        "paired_edit_minus_control": {
            "delta": float(paired["mean"]),
            "lo": float(paired["lo"]),
            "hi": float(paired["hi"]),
        },
    }


def _summary(advance: bool, reasoning: dict, facts: dict, perplexity: dict, control: dict, rate: float) -> str:
    ppl = perplexity.get("increase")
    ppl_text = "n/a" if not perplexity.get("present") else f"{float(ppl):+.3f}"
    ctrl_gain = control.get("control_reasoning_gain")
    ctrl_drop = control.get("control_facts_drop")
    ctrl_gain_text = "n/a" if ctrl_gain is None else f"{float(ctrl_gain):+.3f}"
    ctrl_drop_text = "n/a" if ctrl_drop is None else f"{float(ctrl_drop):+.3f}"
    return (
        f"advance={advance} reasoning {float(reasoning['mean']):+.3f} "
        f"CI [{float(reasoning['lo']):+.3f}, {float(reasoning['hi']):+.3f}] "
        f"facts {float(facts['baseline_accuracy']):.3f}->{float(facts['edited_accuracy']):.3f} "
        f"drop {float(facts['drop']):+.3f} right_to_wrong {int(facts['right_to_wrong'])} "
        f"exchange {float(rate):.3f} ppl {ppl_text} "
        f"control_reasoning {ctrl_gain_text} control_facts_drop {ctrl_drop_text}"
    )


def estimate_tradeoff_gpu_hours() -> dict[str, float | int | str | bool]:
    """Planning estimate for trade-off mode on the stage-1 edit screen.

    Facts are scored and not localized. Each of the eight weight edits also
    scores one random edit of the same size. This is a plan, not a measurement.
    """
    from tardigrad.edit.accounting import estimate_edit_gpu_hours

    base = estimate_edit_gpu_hours()
    seeds = 3
    methods = 8
    facts_items = 256
    choices = 4
    forward_ms = 20.0
    other_score_s = 8.0
    facts_score_s = facts_items * choices * forward_ms / 1000.0
    baseline_s = seeds * facts_score_s
    edit_facts_s = seeds * methods * facts_score_s
    control_s = seeds * methods * (other_score_s + facts_score_s)
    extra_s = baseline_s + edit_facts_s + control_s
    hours = round(float(base["hours"]) + extra_s / 3600.0, 2)
    low = round(hours * 0.6, 2)
    high = round(hours * 1.6, 2)
    return {
        "hours": hours,
        "low_hours": low,
        "high_hours": high,
        "base_hours": base["hours"],
        "extra_hours": round(extra_s / 3600.0, 2),
        "facts_hours": round((baseline_s + edit_facts_s) / 3600.0, 2),
        "control_hours": round(control_s / 3600.0, 2),
        "facts_score_seconds": round(facts_score_s, 2),
        "facts_items": facts_items,
        "choices": choices,
        "seeds": seeds,
        "methods": methods,
        "localize_facts": False,
        "forward_ms": forward_ms,
        "summary": f"{hours:.2f} GPU hours (range {low:.2f}-{high:.2f})",
    }


