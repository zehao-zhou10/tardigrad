#!/usr/bin/env python3
"""Run a multi-fidelity distillation screen.

The config lists a base model, a teacher, a set of distillation methods, and a
set of student token budgets.  Each (method, budget, seed) becomes one run:

    runs/<screen>/<method>/<budget>/seed-<seed>/

The same generated data is reused across budgets for a given method/seed, so a
5M-token screen does not regenerate the teacher corpus for the 20M run.

Example::

    python -m experiments.distill.screen \
        --config experiments/distill/configs/screen.yaml

Use ``--dry-run`` first to inspect the commands.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from experiments.distill.readiness import (
    apply_quality_file,
    choose_tune,
    file_sha256,
    filter_overlap_file,
    git_hash,
    load_benchmark_prompts,
    should_resume,
    summarize_scaling,
    tune_grid,
    write_resolved,
)
from experiments.distill.stats import apply_compute_cap
from experiments.distill.screen_factors import (
    merge_output_seeds,
    run_branch_train_merge_method,
    run_weight_merge_method,
    student_model_for_config,
)
from tardigrad.eval import build_disjoint_splits, contamination_report, prompt_hash

# Generation factors that can be gridded (for cartesian/OFAT/pairwise)
GENERATION_FACTORS = [
    "source",
    "scoring",
    "selection",
    "samples_per_prompt",
    "temperature",
    "top_p",
    "max_tokens",  # generate max_tokens
    "objective",  # training objective factor
]

# Default values for normalization/pruning
DEFAULTS = {
    "source": "teacher",
    "scoring": "verifier",
    "selection": "first",
    "samples_per_prompt": 1,
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 256,
    "objective": "sft",
}


def normalize_combo(combo: dict) -> dict:
    """Normalize a factor combo for comparison and pruning."""
    c = {k: combo.get(k, DEFAULTS.get(k)) for k in GENERATION_FACTORS}
    # Coerce types
    if "samples_per_prompt" in c:
        c["samples_per_prompt"] = int(c["samples_per_prompt"])
    for k in ["temperature", "top_p"]:
        if k in c and c[k] is not None:
            c[k] = float(c[k])
    if c.get("source") == "answer":
        c["samples_per_prompt"] = 1
        c["scoring"] = "verifier"
        c["selection"] = "first"
    if c.get("samples_per_prompt", 1) <= 1:
        c["selection"] = "first"
    if c.get("scoring") == "none":
        c["selection"] = "first"
    return c


def is_valid_combo(combo: dict) -> bool:
    """Prune invalid/redundant combinations based on interactions."""
    c = normalize_combo(combo)
    if c["source"] == "answer":
        if c["samples_per_prompt"] != 1 or c["scoring"] != "verifier" or c["selection"] != "first":
            return False
    if c["samples_per_prompt"] <= 1 and c["selection"] != "first":
        if c.get("_design") != "ofat":
            return False
    if c["scoring"] == "none" and c["selection"] != "first":
        if c.get("_design") != "ofat":
            return False
    # objective interactions
    obj = c.get("objective", "sft")
    if obj == "on_policy":
        # on-policy uses student-generated samples; off-policy generation filters like selection/scoring often not directly applicable or overridden
        pass
    if obj == "logit_kd" and c.get("source") == "answer":
        return False  # KD needs teacher distributions
    if obj in ("dpo", "kto", "orpo", "simpo") and c.get("scoring") == "none":
        return False  # Preference losses need a correct response and an incorrect one.
    return True


def prune_and_dedupe(combos: list[dict], design: str = "full") -> list[dict]:
    """Prune invalids and deduplicate combos that would produce identical generate commands."""
    seen = set()
    pruned = []
    for orig in combos:
        c = normalize_combo(orig)
        if not is_valid_combo(c):
            continue
        # Key for dedup after norm
        key = (
            c["source"],
            c["samples_per_prompt"],
            c["scoring"],
            c.get("selection", "first"),
            c.get("temperature"),
            c.get("top_p"),
            c.get("max_tokens"),
            c.get("objective", "sft"),
        )
        if key not in seen:
            seen.add(key)
            pruned.append(c)
    return pruned


def expand_full_grid(grid: dict) -> list[dict]:
    """Cartesian product expansion."""
    if not grid:
        return []
    factors = list(grid.keys())
    values = [grid[f] for f in factors]
    combos = []
    for prod in itertools.product(*values):
        combo = dict(zip(factors, prod))
        combo = normalize_combo(combo)
        combo["_design"] = "full"
        combos.append(combo)
    return combos


def expand_ofat(baseline: dict, grid: dict) -> list[dict]:
    """One factor at a time from baseline."""
    import copy
    if not grid or not baseline:
        return [baseline] if baseline else []
    variants = []
    base = normalize_combo(baseline)
    variants.append(base)  # include baseline
    for factor, vals in grid.items():
        for v in vals:
            if v == base.get(factor):
                continue
            var = copy.deepcopy(base)
            var[factor] = v
            var = normalize_combo(var)
            var["_changed"] = factor
            var["_design"] = "ofat"
            variants.append(var)
    return variants


def expand_pairwise(grid: dict) -> list[dict]:
    """Simple pairwise covering: all singles + combinations of pairs of factors.
    Not a minimal covering array, but covers every pair of (factor, value) at least once
    when taking the full set of 2-way combos for small grids. Clean stdlib only.
    """
    if not grid:
        return []
    factors = list(grid.keys())
    # Start with all single-factor settings (all values for each factor)
    combos = []
    for f in factors:
        for v in grid[f]:
            c = {f: v}
            combos.append(normalize_combo(c))
    # Add 2-way for every pair of factors
    for f1, f2 in itertools.combinations(factors, 2):
        for v1 in grid[f1]:
            for v2 in grid[f2]:
                c = {f1: v1, f2: v2}
                combos.append(normalize_combo(c))
    # Also include full baseline-ish if needed, but dedupe will handle
    return combos


def auto_name_method(combo: dict, index: int = None) -> str:
    """Auto-generate a short name from the combo. Includes key factors for uniqueness."""
    parts = []
    for f in ["source", "scoring", "selection", "samples_per_prompt", "temperature"]:
        if f in combo and combo[f] is not None:
            val = combo[f]
            if f == "samples_per_prompt":
                parts.append(f"s{val}")
            elif f == "temperature":
                parts.append(f"t{val}")
            else:
                parts.append(f"{f[0]}{val}" if len(str(val)) < 8 else str(val)[:6])
    name = "_".join(parts) or f"method_{index or 0}"
    # Sanitize
    name = name.replace(" ", "_").replace("-", "_")
    return name


def expand_methods(config: dict, design: str, args_seeds: list | None = None) -> list[dict]:
    """Return list of method dicts, possibly expanded.
    For 'explicit' returns the methods list as-is.
    """
    if int(config.get("stage") or 0) == 1:
        from experiments.distill.stages import one_factor_methods

        methods = one_factor_methods(config.get("baseline") or {}, config.get("factors") or {})
        methods.extend(config.get("methods") or [])
        return methods
    if int(config.get("stage") or 0) == 2:
        from experiments.distill.stages import expand_chains

        return expand_chains(config.get("chains") or [])
    if int(config.get("stage") or 0) == 3:
        from experiments.distill.stages import interaction_grid

        spec = config.get("interaction") or {}
        return interaction_grid(
            config.get("baseline") or {},
            spec["factor_a"],
            list(spec.get("values_a") or []),
            spec["factor_b"],
            list(spec.get("values_b") or []),
        )

    methods = list(config.get("methods") or [])
    if design == "explicit":
        return methods

    grid = config.get("grid") or {}
    baseline = config.get("baseline") or {}

    if design == "full":
        raw_combos = expand_full_grid(grid)
    elif design == "ofat":
        raw_combos = expand_ofat(baseline, grid)
    elif design == "pairwise":
        raw_combos = expand_pairwise(grid)
    else:
        raw_combos = []

    # Normalize, prune, dedupe
    raw_combos = [normalize_combo(c) for c in raw_combos]
    combos = prune_and_dedupe(raw_combos, design)

    expanded = []
    seen_names = set()
    for i, c in enumerate(combos):
        m = {
            "source": c.get("source", "teacher"),
            "samples_per_prompt": c.get("samples_per_prompt", 1),
            "scoring": c.get("scoring", "verifier"),
            "selection": c.get("selection", "first"),
            # pass through other factors for cmd building
            "temperature": c.get("temperature"),
            "top_p": c.get("top_p"),
            "max_tokens": c.get("max_tokens"),
            "objective": c.get("objective", "sft"),
        }
        # Auto name if not provided
        name = c.get("name") or auto_name_method(c, i)
        # Ensure unique
        orig = name
        k = 1
        while name in seen_names:
            name = f"{orig}_{k}"
            k += 1
        seen_names.add(name)
        m["name"] = name

        # Carry design info for meta/debug
        m["_design"] = design
        if "baseline" in baseline:
            m["_baseline"] = baseline
        expanded.append(m)

    return expanded


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--only", default=None, help="comma-separated method names")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds, overrides config")
    ap.add_argument("--limit", type=int, default=0, help="limit prompts/records for a smoke run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-data", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--design", choices=["explicit", "full", "ofat", "pairwise"], default="explicit",
                    help="explicit: use methods list; full: cartesian from grid; ofat: one-factor-at-a-time from baseline; pairwise: covering pairs")
    ap.add_argument("--top-k", type=int, default=None, help="test-split eval for the top-k selection methods")
    ap.add_argument("--token-cap", type=int, default=None, help="matched training-token cap applied to every budget")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-lm-eval", action="store_true")
    ap.add_argument("--skip-test", action="store_true", help="do not run the held-out test split")
    return ap.parse_args(argv)


def _command_module(cmd: list[str]) -> str:
    for i, part in enumerate(cmd):
        if part == "-m" and i + 1 < len(cmd):
            return cmd[i + 1].rsplit(".", 1)[-1]
    return "other"


def run(cmd: list[str], log_path: Path, dry_run: bool) -> float:
    printable = " ".join(shlex.quote(part) for part in cmd)
    module = _command_module(cmd)
    print(printable)
    print(f"STAGE name=command_start t={time.time():.3f} module={module}", flush=True)
    if dry_run:
        return 0.0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {printable}\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=Path.cwd())
    elapsed = time.perf_counter() - t0
    print(
        f"STAGE name=command_done t={time.time():.3f} seconds={elapsed:.3f} module={module}",
        flush=True,
    )
    return elapsed


def config_value(config: dict, section: str, key: str, default=None):
    value = (config.get(section) or {}).get(key, default)
    return value


def method_list(config: dict, only: str | None) -> list[dict]:
    methods = list(config.get("methods") or [])
    if not methods:
        raise SystemExit("config has no methods")
    if only:
        wanted = {part.strip() for part in only.split(",") if part.strip()}
        methods = [method for method in methods if method["name"] in wanted]
        missing = wanted - {method["name"] for method in methods}
        if missing:
            raise SystemExit(f"unknown methods: {', '.join(sorted(missing))}")
    return methods


def test_meta_from_selection(meta: dict) -> dict:
    """Copy train meta onto the test split without the selection-set score."""
    out = dict(meta)
    out["split"] = "test"
    out.pop("selection_score", None)
    out.pop("benchmark_macro", None)
    return out


def _rank_methods(out_dir: Path) -> list[str]:
    """Rank trained methods by mean selection score (benchmarks + procedural)."""
    scores: dict[str, list[float]] = {}
    for eval_path in out_dir.rglob("eval.json"):
        if "_baselines" in eval_path.parts or "test" in eval_path.parts or "tune" in eval_path.parts:
            continue
        meta_path = eval_path.parent / "meta.json"
        method = eval_path.parent.parent.name
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                method = meta.get("method", method)
            except (OSError, json.JSONDecodeError):
                pass
        if str(method).startswith("baseline_"):
            continue
        try:
            payload = json.loads(eval_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("selection_score") is not None:
            acc = float(meta["selection_score"])
        else:
            acc = float((payload.get("overall") or {}).get("accuracy", 0.0))
        scores.setdefault(str(method), []).append(acc)
    return sorted(scores, key=lambda name: sum(scores[name]) / len(scores[name]), reverse=True)


def budget_list(config: dict) -> list[dict]:
    budgets = list(config.get("budgets") or [])
    if not budgets:
        raise SystemExit("config has no budgets")
    return budgets


def filter_contaminated(src: Path, dst: Path, forbidden: set[str]) -> dict:
    """Drop training rows whose normalized prompt hash is in an eval split."""
    kept: list[str] = []
    dropped = 0
    if not src.exists():
        return {"kept": 0, "dropped": 0, "missing": True}
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        digest = prompt_hash(str(record.get("prompt", "")))
        if digest in forbidden:
            dropped += 1
            continue
        kept.append(line)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(("\n".join(kept) + "\n") if kept else "")
    return {"kept": len(kept), "dropped": dropped, "missing": False}


def teacher_token_estimate(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("source") != "teacher" and record.get("teacher") in (None, "", "ground_truth"):
            continue
        response = str(record.get("response") or "")
        total += max(1, len(response.split()))
    return total


def read_compute(train_dir: Path) -> dict:
    path = train_dir / "compute.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _harness_command(model, lm_cfg: dict, out: Path, *, limit, offset: int) -> list[str]:
    tasks = lm_cfg.get("tasks") or ["gsm8k", "ifeval", "arc_easy", "arc_challenge"]
    cmd = [
        sys.executable, "-m", "experiments.distill.harness",
        "--model", str(model),
        "--tasks", ",".join(tasks),
        "--out", str(out),
        "--offset", str(int(offset)),
        "--batch-size", str(lm_cfg.get("batch_size", 8)),
        "--backend", str(lm_cfg.get("backend", "hf")),
        "--gpu-memory-utilization", str(lm_cfg.get("gpu_memory_utilization", 0.12)),
    ]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    return cmd


def eval_command(
    *,
    out: Path,
    eval_cfg: dict,
    data_cfg: dict,
    split: str,
    model: str | None = None,
    base_url: str | None = None,
    served_model: str | None = None,
    api: str = "chat",
    chat_template: bool = False,
    disable_thinking: bool = False,
    limit: int = 0,
) -> list[str]:
    tasks = eval_cfg.get("tasks") or data_cfg.get("tasks") or []
    variants = eval_cfg.get("variants") or ["gold", "shuffled", "none", "counterfactual"]
    default_n = 300 if split in ("selection", "test") else 20
    cmd = [
        sys.executable, "-m", "experiments.distill.evaluate",
        "--out", str(out),
        "--tasks", ",".join(tasks),
        "--variants", ",".join(variants),
        "--n", str(eval_cfg.get("n", default_n)),
        "--shots", str(eval_cfg.get("shots", 3)),
        "--max-tokens", str(eval_cfg.get("max_tokens", 32)),
        "--split", split,
    ]
    if eval_cfg.get("lengths"):
        cmd += ["--lengths", ",".join(str(x) for x in eval_cfg["lengths"])]
    if base_url:
        cmd += ["--base-url", str(base_url), "--model", str(served_model or ""), "--api", api]
    else:
        cmd += ["--model", str(model)]
    if chat_template:
        cmd.append("--chat-template")
    if disable_thinking:
        cmd.append("--disable-thinking")
    if limit:
        cmd += ["--limit", str(limit)]
    batch = int(eval_cfg.get("batch_size", 1) or 1)
    if batch > 1 and not base_url:
        cmd += ["--batch-size", str(batch)]
    test_time = eval_cfg.get("test_time")
    if test_time and not base_url:
        cmd += ["--test-time", str(test_time), "--test-time-n", str(int(eval_cfg.get("test_time_n", 4)))]
    return cmd


def generated_data_ready(path: Path) -> bool:
    """A zero-byte file is not a finished corpus. Generate it again."""
    return path.exists() and path.stat().st_size > 0


def method_needs_teacher(method: dict) -> bool:
    """True when this method's data step calls the served teacher."""
    kind = str(method.get("kind", "distill")).lower()
    if kind == "chain":
        return any(method_needs_teacher(step) for step in (method.get("steps") or []))
    if kind == "weight_merge":
        return False
    if kind == "edit":
        return False
    if str(method.get("data_op") or "none") in ("rewrite", "textbook", "self_instruct", "difficulty", "magpie"):
        return True
    teachers = method.get("teachers") or []
    if teachers:
        return any("/" not in str(name) for name in teachers)
    return str(method.get("source", "teacher")) == "teacher"


def build_generate_command(
    method: dict,
    data_path: Path,
    seed: int,
    teacher_cfg: dict,
    data_cfg: dict,
    quality_cfg: dict,
    common_generate: list[str],
    base_model: str,
) -> list[str]:
    source = method.get("source", "teacher")
    samples = int(method.get("samples_per_prompt", 1))
    keep = method.get("keep", method.get("selection", "first"))
    scoring = method.get("scoring", method.get("scoring_method", "verifier"))
    selection = method.get("selection", keep)
    temp = method.get("temperature", teacher_cfg.get("temperature", 0.7))
    top_p = method.get("top_p", teacher_cfg.get("top_p", 0.95))
    gen_max_tokens = method.get("max_tokens", teacher_cfg.get("max_tokens", 256))
    cmd = [
        sys.executable, "-m", "experiments.distill.generate",
        "--source", source,
        "--out", str(data_path),
        "--seed", str(seed),
        "--samples-per-prompt", str(samples),
        "--scoring-method", str(scoring),
        "--selection", str(selection),
        *common_generate,
    ]
    # --keep only accepts the old strategies. pairs is a --selection value.
    if keep in ("first", "best", "all"):
        cmd += ["--keep", str(keep)]
    data_op = str(method.get("data_op") or "none")
    if data_op != "none":
        cmd += ["--data-op", data_op]
    if method.get("difficulty_keep"):
        cmd += ["--difficulty-keep", str(method["difficulty_keep"])]
    student_model = method.get("student_model")
    if student_model:
        cmd += ["--student-model", str(student_model)]
    elif selection == "pairs" or data_op == "star":
        cmd += ["--student-model", str(base_model)]
    trace = str(method.get("trace") or "none")
    if trace != "none":
        cmd += ["--trace", trace]
    if method.get("trace_max_chars") is not None:
        cmd += ["--trace-max-chars", str(method["trace_max_chars"])]
    if method.get("trace_max_tokens") is not None:
        cmd += ["--trace-max-tokens", str(method["trace_max_tokens"])]
    teachers = method.get("teachers") or []
    if teachers:
        cmd += ["--teachers", ",".join(str(name) for name in teachers)]
    if method.get("teacher_policy"):
        cmd += ["--teacher-policy", str(method["teacher_policy"])]
    if method.get("mix_ratio") is not None:
        cmd += ["--mix-ratio", str(method["mix_ratio"])]
    if method.get("magpie_n"):
        cmd += ["--magpie-n", str(method["magpie_n"])]
    if data_op in ("textbook", "self_instruct", "magpie"):
        verify_mode = method.get("verify_mode") or data_cfg.get("verify_mode") or "auto"
        cmd += ["--verify-mode", str(verify_mode)]
        verify_k = method.get("verify_k", data_cfg.get("verify_k"))
        if verify_k:
            cmd += ["--verify-k", str(verify_k)]
    if data_cfg.get("forbidden_file"):
        cmd += ["--forbidden-file", str(data_cfg["forbidden_file"])]
    long_trace = trace == "long" or bool(method.get("enable_thinking"))
    if source == "teacher" or data_op in ("rewrite", "textbook", "self_instruct", "difficulty", "magpie"):
        cmd += [
            "--base-url", str(teacher_cfg.get("base_url", "")),
            "--model", str(teacher_cfg.get("model", "")),
            "--api", str(teacher_cfg.get("api", "chat")),
            "--temperature", str(temp),
            "--top-p", str(top_p),
            "--max-tokens", str(gen_max_tokens),
        ]
        if teacher_cfg.get("api_key"):
            cmd += ["--api-key", str(teacher_cfg["api_key"])]
        # Long traces are the only teacher job that turns thinking on.
        # Other jobs keep the teacher config, which defaults to off.
        if long_trace:
            cmd.append("--enable-thinking")
        elif teacher_cfg.get("disable_thinking", True):
            cmd.append("--disable-thinking")
        if trace == "long":
            chars = int(method.get("trace_max_chars") or 1200)
            words = int(method.get("trace_max_words") or max(48, chars // 4))
        elif trace == "short" or data_op == "magpie":
            chars = int(method.get("trace_max_chars") or quality_cfg.get("max_response_chars", 512))
            words = int(method.get("trace_max_words") or quality_cfg.get("max_response_words", 96))
        else:
            chars = int(quality_cfg.get("max_response_chars", 256))
            words = int(quality_cfg.get("max_response_words", 48))
        cmd += ["--max-response-chars", str(chars), "--max-response-words", str(words)]
    if method.get("no_filter"):
        cmd.append("--no-filter")
    return cmd


def quality_limits(method: dict, quality_cfg: dict) -> tuple[int, int]:
    """Character and word caps for the second quality pass.

    Long traces and Magpie rows use the method cap. Other rows keep the
    screen default, which is 256 characters and 48 words.
    """
    chars = int((quality_cfg or {}).get("max_response_chars", 256))
    words = int((quality_cfg or {}).get("max_response_words", 48))
    if method.get("trace_max_chars") is not None:
        chars = int(method["trace_max_chars"])
    if method.get("trace_max_words") is not None:
        words = int(method["trace_max_words"])
    return chars, words


def extra_train_flags(method: dict, train_cfg: dict) -> list[str]:
    """NEFTune, EMA, checkpoint averaging, and replay flags for one method."""
    cmd: list[str] = []
    for flag, key in (
        ("--neftune-alpha", "neftune_alpha"),
        ("--ema-decay", "ema_decay"),
        ("--average-last-k", "average_last_k"),
        ("--replay-ratio", "replay_ratio"),
    ):
        val = method.get(key, train_cfg.get(key))
        if val is None:
            continue
        try:
            number = float(val)
        except (TypeError, ValueError):
            continue
        if number == 0:
            continue
        cmd += [flag, str(val)]
    ratio = method.get("replay_ratio", train_cfg.get("replay_ratio", 0)) or 0
    try:
        replay = float(ratio) > 0
    except (TypeError, ValueError):
        replay = False
    if replay:
        source = method.get("replay_source", train_cfg.get("replay_source", "pretrain"))
        cmd += ["--replay-source", str(source or "pretrain")]
        path = method.get("replay_path", train_cfg.get("replay_path"))
        if path:
            cmd += ["--replay-path", str(path)]
        forbidden = method.get("replay_forbidden", train_cfg.get("replay_forbidden"))
        if forbidden:
            cmd += ["--replay-forbidden", str(forbidden)]
    k = method.get("average_last_k", train_cfg.get("average_last_k", 0)) or 0
    try:
        keep = int(k)
    except (TypeError, ValueError):
        keep = 0
    if keep > 1:
        limit = max(keep, int(train_cfg.get("save_total_limit", 2) or 2))
        cmd += ["--save-total-limit", str(limit)]
    return cmd


def run_chain_method(
    *,
    method: dict,
    out_dir: Path,
    seeds: list[int],
    budgets: list[dict],
    student_path: str,
    train_cfg: dict,
    teacher_cfg: dict,
    data_cfg: dict,
    quality_cfg: dict,
    common_generate: list[str],
    base_model: str,
    eval_command,
    eval_cfg: dict,
    split_name: str,
    run,
    dry_run: bool,
    skip_train: bool,
    skip_eval: bool,
    limit: int,
    forbidden_texts: list[str],
    ngram_n: int,
    screen_edit: dict | None = None,
) -> None:
    """Train each declared step on the previous step's merged weights. Sum the FLOPs."""
    from experiments.distill.readiness import file_sha256, filter_overlap_file, should_resume
    from experiments.distill.stages import sum_compute

    method_name = str(method["name"])
    steps = list(method.get("steps") or [])
    for seed in seeds:
        current_student = student_path
        part_computes = []
        for index, step in enumerate(steps):
            if str(step.get("kind", "")).lower() == "edit":
                budget = budgets[0]
                run_dir = out_dir / method_name / str(budget["name"]) / f"seed-{seed}" / f"step-{index}"
                if dry_run:
                    print(
                        f"would weight-edit {method_name} step {index} "
                        f"op={(step.get('edit') or {}).get('op')} on {current_student}"
                    )
                    part_computes.append({})
                    continue
                from experiments.distill.edit_factor import run_edit_on_checkpoint

                edit_cfg = dict(screen_edit or {})
                edit_cfg.update(step.get("edit") or {})
                promoted, part = run_edit_on_checkpoint(
                    model_path=current_student,
                    out_dir=run_dir,
                    edit_cfg=edit_cfg,
                    seed=seed,
                    eval_cfg=eval_cfg,
                    data_cfg=data_cfg,
                    limit=limit,
                    skip_eval=skip_eval,
                    method_name=f"{method_name}__{index}",
                    budget_name=str(budget["name"]),
                )
                current_student = promoted
                part_computes.append(part)
                continue
            step_method = dict(step)
            step_method["name"] = f"{method_name}__{index}"
            step_method.setdefault("source", "answer")
            if index > 0 and step_method.get("data_op") == "star":
                step_method["student_model"] = current_student
            data_path = out_dir / "_data" / f"{step_method['name']}-seed{seed}.jsonl"
            if not generated_data_ready(data_path) and not dry_run:
                cmd = build_generate_command(
                    step_method, data_path, seed, teacher_cfg, data_cfg, quality_cfg, common_generate, base_model
                )
                run(cmd, data_path.with_suffix(".log"), dry_run)
            train_data = data_path
            if train_data.exists() and forbidden_texts and not dry_run:
                overlap_path = data_path.with_suffix(".overlap.jsonl")
                filter_overlap_file(train_data, overlap_path, forbidden_texts, n=ngram_n)
                if overlap_path.exists():
                    train_data = overlap_path
            for budget in budgets:
                run_dir = out_dir / method_name / str(budget["name"]) / f"seed-{seed}" / f"step-{index}"
                train_dir = run_dir / "train"
                full_ft = bool(step_method.get("full_finetune", train_cfg.get("full_finetune")))
                finished = "final" if full_ft else "merged"
                model_path = train_dir / finished
                max_steps = int(step_method.get("max_steps") or budget.get("max_steps") or 0)
                max_tokens = int(step_method.get("max_tokens") or budget.get("max_tokens") or 0)
                if not skip_train and not model_path.exists():
                    cmd = [
                        sys.executable, "-m", "experiments.distill.train",
                        "--base-model", str(current_student),
                        "--data", str(train_data),
                        "--output-dir", str(train_dir),
                        "--max-tokens", str(max_tokens),
                        "--max-steps", str(max_steps),
                        "--batch-size", str(train_cfg.get("batch_size", 2)),
                        "--grad-accum", str(train_cfg.get("grad_accum", 1)),
                        "--lr", str(step_method.get("lr", train_cfg.get("lr", 1e-4))),
                        "--lr-scheduler", str(step_method.get("lr_scheduler", train_cfg.get("lr_scheduler", "cosine"))),
                        "--max-seq-length", str(train_cfg.get("max_seq_length", 512)),
                        "--logging-steps", str(train_cfg.get("logging_steps", 1)),
                        "--save-steps", str(train_cfg.get("save_steps", 50)),
                        "--seed", str(seed),
                        "--objective", str(step_method.get("objective", "sft")),
                    ]
                    if should_resume(train_dir, model_path):
                        cmd.append("--resume")
                    if train_cfg.get("gradient_checkpointing"):
                        cmd.append("--gradient-checkpointing")
                    if full_ft:
                        cmd.append("--full-finetune")
                    else:
                        cmd.append("--merge-lora")
                    kd_teacher = step_method.get("kd_teacher_model") or train_cfg.get("kd_teacher_model")
                    if kd_teacher:
                        cmd += ["--kd-teacher-model", str(kd_teacher)]
                    earlier = step_method.get("self_distill_checkpoint") or train_cfg.get("self_distill_checkpoint")
                    if earlier:
                        cmd += ["--self-distill-checkpoint", str(earlier)]
                    if step_method.get("grpo_generations"):
                        cmd += ["--grpo-generations", str(step_method["grpo_generations"])]
                    cmd += extra_train_flags(step_method, train_cfg)
                    run(cmd, run_dir / "train.log", dry_run)
                part_computes.append(read_compute(train_dir))
                if model_path.exists():
                    current_student = str(model_path)
        budget = budgets[0]
        run_dir = out_dir / method_name / str(budget["name"]) / f"seed-{seed}"
        eval_path = run_dir / "eval.json"
        if not skip_eval and not eval_path.exists() and not dry_run:
            cmd = eval_command(
                out=eval_path,
                eval_cfg=eval_cfg,
                data_cfg=data_cfg,
                split="selection" if split_name in ("selection", "test") else "selection",
                model=current_student,
                limit=limit,
            )
            run(cmd, run_dir / "eval.log", dry_run)
        totals = sum_compute(part_computes)
        if not dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "meta.json").write_text(json.dumps({
                "method": method_name,
                "kind": "chain",
                "budget": str(budget["name"]),
                "seed": seed,
                "objective": "chain",
                "steps": [step.get("objective", "sft") for step in steps],
                "train_flops_total": totals["train_flops_total"],
                "train_tokens": totals["train_tokens_non_pad"],
                "optimizer_steps": totals["optimizer_steps"],
                "wall_seconds": totals["wall_seconds"],
                "gpu_seconds": totals["gpu_seconds"],
                "eval_gpu_seconds": totals["eval_gpu_seconds"],
                "student_path": current_student,
                "train_dir": str(run_dir / "step-0" / "train"),
                "data_sha256": file_sha256(out_dir / "_data" / f"{method_name}__0-seed{seed}.jsonl")
                if (out_dir / "_data" / f"{method_name}__0-seed{seed}.jsonl").exists() else "",
                "git_hash": git_hash(),
            }, indent=2) + "\n")


def generate_jobs(methods: list[dict], seeds: list[int]) -> list[tuple[dict, int]]:
    """Flatten methods, including chain steps, into (method, seed) generate jobs."""
    jobs = []
    for method in methods:
        kind = str(method.get("kind", "distill")).lower()
        if kind == "weight_merge" or kind == "edit":
            continue
        if kind == "chain":
            for index, step in enumerate(method.get("steps") or []):
                if str(step.get("kind", "")).lower() == "edit":
                    continue
                step_method = dict(step)
                step_method["name"] = f"{method['name']}__{index}"
                step_method.setdefault("source", method.get("source", "answer"))
                for seed in seeds:
                    jobs.append((step_method, seed))
            continue
        for seed in seeds:
            jobs.append((method, seed))
    return jobs


def _read_accuracy(path: Path) -> float:
    if not path.exists():
        return 0.0
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return 0.0
    overall = payload.get("overall") or {}
    if "accuracy" in overall:
        return float(overall["accuracy"])
    return float(payload.get("accuracy") or 0.0)


def data_manifest(path: Path) -> dict:
    manifest = path.with_suffix(".manifest.json")
    if not manifest.exists():
        return {}
    try:
        return json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def main(argv: list[str] | None = None) -> None:
    # This runner is a distill screen. It must not start the one-time finalist benchmark.
    os.environ["TARDIGRAD_DISTILL_SCREEN"] = "1"
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    name = str(config.get("name") or args.config.stem)
    out_dir = args.out_dir or Path("experiments/distill/runs") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        write_resolved(out_dir, config, extra={"screen": name})

    seeds = list(config.get("seeds") or [0])
    if args.seeds:
        seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    if len(seeds) < 3 and not config.get("allow_few_seeds"):
        print(f"WARNING: screen uses {len(seeds)} seed(s). Use at least 3, and 5+ when methods are close.")

    data_cfg = config.get("data") or {}
    train_cfg = config.get("train") or {}
    eval_cfg = config.get("eval") or {}
    teacher_cfg = config.get("teacher") or {}
    base_model = config.get("base_model")
    if not base_model:
        raise SystemExit("config needs base_model")

    student_path, student_init_meta, init_overhead = student_model_for_config(
        config, out_dir, dry_run=args.dry_run
    )

    compute_cfg = config.get("compute") or {}
    token_cap = args.token_cap if args.token_cap is not None else compute_cfg.get("train_token_cap")
    if token_cap is not None and int(token_cap) > 0 and init_overhead:
        token_cap = max(1, int(token_cap) - int(init_overhead))
    step_cap = compute_cfg.get("step_cap")
    top_k = args.top_k if args.top_k is not None else int(compute_cfg.get("top_k", 1))
    budgets = [apply_compute_cap(b, token_cap=token_cap, step_cap=step_cap) for b in budget_list(config)]

    eval_tasks = eval_cfg.get("tasks") or data_cfg.get("tasks") or ["copy", "add"]
    eval_variants = eval_cfg.get("variants") or ["gold", "shuffled", "none", "counterfactual"]
    eval_n = int(eval_cfg.get("n", 300))
    eval_shots = int(eval_cfg.get("shots", 3))
    eval_lengths = eval_cfg.get("lengths")
    split_name = str(eval_cfg.get("split", "selection"))
    selection_items, test_items = ([], [])
    forbidden: set[str] = set()
    if split_name in ("selection", "test"):
        selection_items, test_items = build_disjoint_splits(
            tasks=eval_tasks,
            n_per_task=eval_n,
            shots=eval_shots,
            lengths=eval_lengths,
            variants=eval_variants,
        )
        forbidden = {prompt_hash(item.prompt) for item in selection_items + test_items}
        if not args.dry_run:
            (out_dir / "splits.json").write_text(json.dumps({
                "selection_n": len(selection_items),
                "test_n": len(test_items),
                "overlap": len({prompt_hash(i.prompt) for i in selection_items} & {prompt_hash(i.prompt) for i in test_items}),
                "n_per_task": eval_n,
                "tasks": list(eval_tasks),
                "shots": eval_shots,
            }, indent=2) + "\n")

    de_cfg = config.get("decontaminate") or {}
    bench_prompts, bench_note = load_benchmark_prompts(
        Path(data_cfg.get("cache_dir", "experiments/distill/cache")) / "benchmarks.jsonl",
        download=bool(de_cfg.get("download_benchmarks", False)) and not args.dry_run,
        limit=int(de_cfg.get("benchmark_limit", 200)),
        tasks=list(de_cfg.get("tasks") or ["gsm8k", "ifeval", "arc_easy", "arc_challenge"]),
    )
    if bench_note.get("benchmarks_unavailable"):
        print(f"benchmark decontamination unavailable: {bench_note.get('reason', bench_note)}")
    overlap_rows: list[dict] = []
    scaling_rows: list[dict] = []
    forbidden_texts = [item.prompt for item in (selection_items + test_items)]
    forbidden_texts.extend(bench_prompts)
    if de_cfg.get("extra_prompts"):
        forbidden_texts.extend(str(prompt) for prompt in de_cfg["extra_prompts"])
    forbidden_path = out_dir / "_data" / "forbidden.txt"
    if not args.dry_run:
        forbidden_path.parent.mkdir(parents=True, exist_ok=True)
        forbidden_path.write_text("\n".join(forbidden_texts) + ("\n" if forbidden_texts else ""))
    data_cfg["forbidden_file"] = str(forbidden_path)
    train_cfg["replay_forbidden"] = str(forbidden_path)

    common_generate = [
        "--tasks", ",".join(data_cfg.get("tasks") or []),
        "--variants", ",".join(data_cfg.get("variants") or []),
        "--n", str(data_cfg.get("n", 100)),
        "--shots", str(data_cfg.get("shots", 3)),
        "--cache-dir", str(Path(data_cfg.get("cache_dir", "experiments/distill/cache"))),
    ]
    if data_cfg.get("lengths"):
        common_generate += ["--lengths", ",".join(str(x) for x in data_cfg["lengths"])]
    if args.limit:
        common_generate += ["--limit", str(args.limit)]

    design = args.design
    methods = expand_methods(config, design)
    from experiments.distill.promotion import gate_promoted_inits

    gate_promoted_inits(config, methods)
    if args.only:
        wanted = {part.strip() for part in args.only.split(",") if part.strip()}
        methods = [m for m in methods if m.get("name") in wanted]

    # Load Qwen only while teacher rows are generated, then unload it.
    # Training runs with that VRAM free. The router process is not restarted.
    free_teacher = bool(config.get("free_teacher_vram", True))
    quality_cfg = config.get("quality") or {}
    teacher_jobs = []
    for job_method, job_seed in generate_jobs(methods, seeds):
        if not method_needs_teacher(job_method):
            continue
        job_path = out_dir / "_data" / f"{job_method['name']}-seed{job_seed}.jsonl"
        if args.force_data or not generated_data_ready(job_path):
            teacher_jobs.append((job_method, job_seed, job_path))
    if free_teacher and not args.dry_run and not args.skip_generate:
        from experiments.distill.teacher_vram import teacher_window, unload_model, router_root

        teacher_root = router_root(str(teacher_cfg.get("base_url", "")))
        teacher_name = str(teacher_cfg.get("model") or "")
        if teacher_jobs:
            print(
                f"STAGE name=teacher_load t={time.time():.3f} jobs={len(teacher_jobs)}",
                flush=True,
            )
            try:
                with teacher_window(teacher_root, teacher_name, enabled=True):
                    for job_method, job_seed, job_path in teacher_jobs:
                        cmd = build_generate_command(
                            job_method,
                            job_path,
                            job_seed,
                            teacher_cfg,
                            data_cfg,
                            quality_cfg,
                            common_generate,
                            base_model,
                        )
                        run(cmd, out_dir / "_data" / f"{job_method['name']}-seed{job_seed}.log", False)
            finally:
                print(f"STAGE name=teacher_unloaded t={time.time():.3f}", flush=True)
        elif teacher_name:
            unload_model(teacher_root, teacher_name)
            print(f"STAGE name=teacher_unloaded t={time.time():.3f} reason=not_needed", flush=True)

    for method in methods:
        method_name = str(method["name"])
        kind = str(method.get("kind", "distill")).lower()
        active_student = str(method.get("student_path") or student_path)
        if method.get("init"):
            from experiments.distill.student_init import resolve_student_init

            init_t0 = time.perf_counter()
            active_student, init_meta = resolve_student_init(
                base_model=base_model,
                student_cfg={"init": method["init"], **(method.get("student") or {})},
                cache_dir=Path(data_cfg.get("cache_dir", "experiments/distill/cache")) / "students",
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                print(
                    f"STAGE name=init_done t={time.time():.3f} "
                    f"seconds={time.perf_counter() - init_t0:.3f} "
                    f"init={method['init']} method={method_name}",
                    flush=True,
                )
        else:
            init_meta = student_init_meta

        if kind == "weight_merge":
            for budget in budgets:
                for seed in merge_output_seeds(method, seeds):
                    run_weight_merge_method(
                        method=method,
                        out_dir=out_dir,
                        budget=budget,
                        seed=seed,
                        eval_command=eval_command,
                        eval_cfg=eval_cfg,
                        data_cfg=data_cfg,
                        split_name=split_name,
                        run=run,
                        dry_run=args.dry_run,
                        skip_eval=args.skip_eval,
                        limit=args.limit,
                    )
            continue

        if kind == "chain":
            run_chain_method(
                method=method,
                out_dir=out_dir,
                seeds=seeds,
                budgets=budgets,
                student_path=active_student,
                train_cfg=train_cfg,
                teacher_cfg=teacher_cfg,
                data_cfg=data_cfg,
                quality_cfg=config.get("quality") or {},
                common_generate=common_generate,
                base_model=base_model,
                eval_command=eval_command,
                eval_cfg=eval_cfg,
                split_name=split_name,
                run=run,
                dry_run=args.dry_run,
                skip_train=args.skip_train,
                skip_eval=args.skip_eval,
                limit=args.limit,
                forbidden_texts=forbidden_texts,
                ngram_n=int((config.get("decontaminate") or {}).get("ngram", 8)),
                screen_edit=config.get("edit") or {},
            )
            continue

        if kind == "edit":
            from experiments.distill.edit_factor import run_edit_method

            run_edit_method(
                method=method,
                config=config,
                out_dir=out_dir,
                budgets=budgets,
                seeds=seeds,
                student_path=active_student,
                eval_cfg=eval_cfg,
                data_cfg=data_cfg,
                split_name=split_name,
                dry_run=args.dry_run,
                skip_eval=args.skip_eval,
                limit=args.limit,
            )
            continue

        source = method.get("source", "teacher")
        samples = int(method.get("samples_per_prompt", 1))
        keep = method.get("keep", method.get("selection", "first"))
        scoring = method.get("scoring", method.get("scoring_method", "verifier"))
        selection = method.get("selection", keep)
        # Allow per-method overrides for grid factors
        temp = method.get("temperature", teacher_cfg.get("temperature", 0.7))
        top_p = method.get("top_p", teacher_cfg.get("top_p", 0.95))
        gen_max_tokens = method.get("max_tokens", teacher_cfg.get("max_tokens", 256))
        for seed in seeds:
            data_path = out_dir / "_data" / f"{method_name}-seed{seed}.jsonl"
            if not args.skip_generate and (args.force_data or not generated_data_ready(data_path)):
                cmd = build_generate_command(
                    method,
                    data_path,
                    seed,
                    teacher_cfg,
                    data_cfg,
                    config.get("quality") or {},
                    common_generate,
                    base_model,
                )
                run(cmd, out_dir / "_data" / f"{method_name}-seed{seed}.log", args.dry_run)

            manifest = data_manifest(data_path)
            clean_path = data_path.with_suffix(".clean.jsonl")
            dropped = {"kept": 0, "dropped": 0}
            if data_path.exists() and not args.dry_run and forbidden:
                dropped = filter_contaminated(data_path, clean_path, forbidden)
                if dropped["dropped"]:
                    print(f"contamination: dropped {dropped['dropped']} training rows from {data_path.name}")
            train_data = clean_path if clean_path.exists() else data_path
            ngram_n = int(de_cfg.get("ngram", 8))
            forbidden_texts = [item.prompt for item in (selection_items + test_items)]
            forbidden_texts.extend(bench_prompts)
            if de_cfg.get("extra_prompts"):
                forbidden_texts.extend(str(p) for p in de_cfg["extra_prompts"])
            overlap_path = data_path.with_suffix(".overlap.jsonl")
            overlap = {"dropped": 0, "exact_overlap": 0, "ngram_overlap": 0, "kept": 0, "ngram": ngram_n}
            if train_data.exists() and not args.dry_run and forbidden_texts:
                overlap = filter_overlap_file(train_data, overlap_path, forbidden_texts, n=ngram_n)
                overlap_rows.append({"method": method_name, "seed": seed, **overlap})
                print(
                    f"STAGE name=decontaminate_done t={time.time():.3f} method={method_name} "
                    f"seed={seed} dropped={overlap.get('dropped', 0)} "
                    f"exact={overlap.get('exact_overlap', 0)} ngram={overlap.get('ngram_overlap', 0)} "
                    f"ngram_full={overlap.get('ngram_overlap_full', 0)}",
                    flush=True,
                )
                if overlap.get("dropped"):
                    print(
                        f"ngram/exact overlap: dropped {overlap['dropped']} "
                        f"(exact={overlap.get('exact_overlap', 0)} ngram={overlap.get('ngram_overlap', 0)}) "
                        f"from {train_data.name}"
                    )
                    train_data = overlap_path
            quality_cfg = config.get("quality") or {}
            q_chars, q_words = quality_limits(method, quality_cfg)
            quality_stats: dict = {}
            if train_data.exists() and not args.dry_run:
                quality_path = data_path.with_suffix(".quality.jsonl")
                quality_stats = apply_quality_file(train_data, quality_path, max_chars=q_chars, max_words=q_words)
                if quality_stats.get("dropped"):
                    print(
                        f"quality: kept {quality_stats.get('n_kept', 0)}/{quality_stats.get('n', 0)} "
                        f"pass_rate={quality_stats.get('pass_rate', 0):.3f} from {train_data.name}"
                    )
                    train_data = quality_path
            teacher_tokens = teacher_token_estimate(data_path)
            tune_choice: dict = {"lr": None, "max_steps": None, "train_dir": None}

            def use_full_ft() -> bool:
                if "full_finetune" in method:
                    return bool(method["full_finetune"])
                return bool(train_cfg.get("full_finetune"))

            def build_train_cmd(*, student_path: str, data: Path, train_dir: Path, max_tokens: int, max_steps: int, lr: float | None = None):
                use_lr = lr if lr is not None else tune_choice["lr"]
                if use_lr is None:
                    use_lr = method.get("lr", train_cfg.get("lr", 2e-4))
                finished_name = "final" if use_full_ft() else "merged"
                cmd = [
                    sys.executable, "-m", "experiments.distill.train",
                    "--base-model", str(student_path),
                    "--data", str(data),
                    "--output-dir", str(train_dir),
                    "--max-tokens", str(max_tokens),
                    "--max-steps", str(max_steps),
                    "--batch-size", str(train_cfg.get("batch_size", 4)),
                    "--grad-accum", str(train_cfg.get("grad_accum", 4)),
                    "--lr", str(use_lr),
                    "--max-seq-length", str(train_cfg.get("max_seq_length", 1024)),
                    "--logging-steps", str(train_cfg.get("logging_steps", 10)),
                    "--save-steps", str(train_cfg.get("save_steps", 100)),
                    "--seed", str(seed),
                    "--objective", str(method.get("objective", "sft")),
                    "--teacher-gen-tokens", str(teacher_tokens),
                ]
                if should_resume(train_dir, train_dir / finished_name):
                    cmd.append("--resume")
                if train_cfg.get("limit"):
                    cmd += ["--limit", str(train_cfg["limit"])]
                if train_cfg.get("gradient_checkpointing"):
                    cmd.append("--gradient-checkpointing")
                if use_full_ft():
                    cmd.append("--full-finetune")
                else:
                    cmd.append("--merge-lora")
                cmd += ["--lr-scheduler", str(method.get("lr_scheduler", train_cfg.get("lr_scheduler", "cosine")))]
                for flag, key in (
                    ("--dpo-beta", "dpo_beta"),
                    ("--simpo-beta", "simpo_beta"),
                    ("--simpo-gamma", "simpo_gamma"),
                    ("--orpo-beta", "orpo_beta"),
                    ("--skew", "skew"),
                    ("--grpo-generations", "grpo_generations"),
                    ("--grpo-max-tokens", "grpo_max_tokens"),
                ):
                    val = method.get(key, train_cfg.get(key))
                    if val is not None:
                        cmd += [flag, str(val)]
                kd_teacher = method.get("kd_teacher_model") or train_cfg.get("kd_teacher_model")
                if kd_teacher:
                    cmd += ["--kd-teacher-model", str(kd_teacher)]
                earlier = method.get("self_distill_checkpoint") or train_cfg.get("self_distill_checkpoint")
                if earlier:
                    cmd += ["--self-distill-checkpoint", str(earlier)]
                for flag, key in (
                    ("--kd-alpha", "kd_alpha"),
                    ("--kd-temperature", "kd_temperature"),
                    ("--on-policy-lambda", "on_policy_lambda"),
                    ("--on-policy-beta", "on_policy_beta"),
                ):
                    val = method.get(key, train_cfg.get(key))
                    if val is not None:
                        cmd += [flag, str(val)]
                cmd += extra_train_flags(method, train_cfg)
                return cmd

            tune_cfg = config.get("tune") or {}
            if method.get("skip_tune"):
                tune_cfg = {}
            if tune_cfg:
                tokens_per_step = (
                    int(train_cfg.get("batch_size", 4))
                    * int(train_cfg.get("grad_accum", 4))
                    * int(train_cfg.get("max_seq_length", 1024))
                )
                cap_value = int(token_cap) if token_cap else None
                grid = tune_grid(
                    list(tune_cfg.get("lrs") or []),
                    list(tune_cfg.get("steps") or []),
                    cap_value,
                    tokens_per_step,
                )
                tune_results: list[dict] = []
                tune_root = out_dir / method_name / "tune" / f"seed-{seed}"
                finished_name = "final" if use_full_ft() else "merged"
                for cand in grid:
                    tag = f"lr-{cand['lr']}-s{cand['max_steps']}"
                    cand_dir = tune_root / tag
                    cand_train = cand_dir / "train"
                    cand_model = cand_train / finished_name
                    cand_eval = cand_dir / "eval.json"
                    if not args.skip_train and (args.dry_run or not cand_model.exists()):
                        cmd = build_train_cmd(
                            student_path=active_student,
                            data=train_data,
                            train_dir=cand_train,
                            max_tokens=int(cand["max_tokens"]),
                            max_steps=int(cand["max_steps"]),
                            lr=float(cand["lr"]),
                        )
                        run(cmd, cand_dir / "train.log", args.dry_run)
                    score = None
                    if not args.dry_run and not args.skip_eval and cand_model.exists() and split_name in ("selection", "test"):
                        if not cand_eval.exists():
                            run(
                                eval_command(
                                    out=cand_eval,
                                    eval_cfg=eval_cfg,
                                    data_cfg=data_cfg,
                                    split="selection",
                                    model=str(cand_model),
                                    limit=args.limit,
                                ),
                                cand_dir / "eval.log",
                                False,
                            )
                        score = _read_accuracy(cand_eval)
                    row = dict(cand)
                    row["train_dir"] = str(cand_train)
                    if score is not None:
                        row["score"] = score
                    tune_results.append(row)
                winner = choose_tune(tune_results) if not args.dry_run else None
                if winner:
                    tune_choice["lr"] = winner["lr"]
                    tune_choice["max_steps"] = int(winner["max_steps"])
                    tune_choice["train_dir"] = winner["train_dir"]
                    print(
                        f"tune {method_name} seed {seed}: lr={winner['lr']} "
                        f"steps={winner['max_steps']} score={winner['score']}"
                    )
                if not args.dry_run:
                    tune_root.mkdir(parents=True, exist_ok=True)
                    (tune_root / "choice.json").write_text(json.dumps({
                        "grid": tune_results,
                        "choice": winner,
                        "token_cap": token_cap,
                        "tokens_per_step": tokens_per_step,
                    }, indent=2) + "\n")

            if kind == "branch_train_merge":
                cap_left = int(budgets[0].get("max_tokens") or 0) if budgets else 0
                for budget in budgets:
                    run_branch_train_merge_method(
                        method=method,
                        out_dir=out_dir,
                        budget=budget,
                        seed=seed,
                        train_data=train_data,
                        student_path=active_student,
                        train_cfg=train_cfg,
                        method_train_cmd_builder=build_train_cmd,
                        eval_command=eval_command,
                        eval_cfg=eval_cfg,
                        data_cfg=data_cfg,
                        split_name=split_name,
                        run=run,
                        dry_run=args.dry_run,
                        skip_train=args.skip_train,
                        skip_eval=args.skip_eval,
                        token_cap_remaining=int(budget.get("max_tokens") or cap_left),
                        limit=args.limit,
                    )
                    eval_path = out_dir / method_name / str(budget["name"]) / f"seed-{seed}" / "eval.json"
                    if eval_path.exists() and not args.dry_run:
                        scaling_rows.append({
                            "method": method_name,
                            "budget": str(budget["name"]),
                            "max_steps": int(budget.get("max_steps") or 0),
                            "seed": seed,
                            "accuracy": _read_accuracy(eval_path),
                        })
                continue

            for budget in budgets:
                budget_name = str(budget["name"])
                run_dir = out_dir / method_name / budget_name / f"seed-{seed}"
                train_dir = run_dir / "train"
                eval_path = run_dir / "eval.json"
                meta_path = run_dir / "meta.json"
                run_dir.mkdir(parents=True, exist_ok=True)

                max_tokens = int(method.get("max_tokens") or budget.get("max_tokens", 0))
                max_steps = int(method.get("max_steps") or budget.get("max_steps", 0))
                finished_name = "final" if use_full_ft() else "merged"
                model_path = train_dir / finished_name
                reused_tune = False
                if (
                    tune_choice.get("train_dir")
                    and int(tune_choice.get("max_steps") or -1) == max_steps
                    and not model_path.exists()
                ):
                    reused = Path(str(tune_choice["train_dir"])) / finished_name
                    if reused.exists() and not args.dry_run:
                        official = run_dir / "train"
                        target = Path(str(tune_choice["train_dir"])).resolve()
                        if not official.exists():
                            official.symlink_to(target, target_is_directory=True)
                        if (official / finished_name).exists():
                            train_dir = official
                            model_path = official / finished_name
                            reused_tune = True
                resumed = should_resume(train_dir, model_path)
                if not args.skip_train and not model_path.exists():
                    cmd = build_train_cmd(
                        student_path=active_student,
                        data=train_data,
                        train_dir=train_dir,
                        max_tokens=max_tokens,
                        max_steps=max_steps,
                    )
                    train_wall = run(cmd, run_dir / "train.log", args.dry_run)
                else:
                    train_wall = 0.0

                eval_wall = 0.0
                if not args.skip_eval and split_name in ("selection", "test") and not eval_path.exists():
                    cmd = eval_command(
                        out=eval_path,
                        eval_cfg=eval_cfg,
                        data_cfg=data_cfg,
                        split="selection",
                        model=str(model_path),
                        limit=args.limit,
                    )
                    eval_wall = run(cmd, run_dir / "eval.log", args.dry_run)
                elif not args.skip_eval and not eval_path.exists():
                    cmd = [
                        sys.executable, "-m", "experiments.distill.evaluate",
                        "--model", str(model_path),
                        "--out", str(eval_path),
                        "--tasks", ",".join(eval_cfg.get("tasks") or data_cfg.get("tasks") or []),
                        "--variants", ",".join(eval_cfg.get("variants") or ["gold", "shuffled", "none", "counterfactual"]),
                        "--n", str(eval_cfg.get("n", 20)),
                        "--shots", str(eval_cfg.get("shots", 3)),
                        "--seed", str(eval_cfg.get("seed", 0)),
                        "--max-tokens", str(eval_cfg.get("max_tokens", 32)),
                    ]
                    if args.limit:
                        cmd += ["--limit", str(args.limit)]
                    eval_wall = run(cmd, run_dir / "eval.log", args.dry_run)

                compute = read_compute(train_dir)
                meta = {
                    "screen": name,
                    "method": method_name,
                    "source": source,
                    "scoring": scoring,
                    "selection": selection,
                    "samples_per_prompt": samples,
                    "objective": method.get("objective", "sft"),
                    "budget": budget_name,
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "max_steps": max_steps,
                    "token_cap": token_cap,
                    "base_model": base_model,
                    "student_init": init_meta.get("init", "base"),
                    "student_path": active_student,
                    "student_params": init_meta.get("student_params"),
                    "init_budget_tokens": init_meta.get("init_budget_tokens", 0),
                    "init_wall_seconds": init_meta.get("init_wall_seconds", 0),
                    "teacher": teacher_cfg.get("model"),
                    "records": manifest.get("records", dropped.get("kept") or 0),
                    "contaminated_dropped": dropped.get("dropped", 0),
                    "teacher_samples": manifest.get("prompts", 0) * samples if source == "teacher" else 0,
                    "teacher_tokens": teacher_tokens,
                    "train_tokens": compute.get("train_tokens_non_pad", compute.get("train_tokens_seen", max_tokens)),
                    "train_flops_total": compute.get("train_flops_total", 0),
                    "student_params": (init_meta or {}).get("student_params") or compute.get("student_params"),
                    "optimizer_steps": compute.get("optimizer_steps", max_steps),
                    "wall_seconds": compute.get("wall_seconds", train_wall),
                    "gpu_seconds": compute.get("gpu_seconds", train_wall if not args.dry_run else 0),
                    "eval_gpu_seconds": eval_wall,
                    "split": "selection" if split_name in ("selection", "test") else "",
                    "data": str(train_data),
                    "data_sha256": file_sha256(train_data) if train_data.exists() else "",
                    "git_hash": git_hash(),
                    "overlap_dropped": overlap.get("dropped", 0),
                    "overlap_exact": overlap.get("exact_overlap", 0),
                    "overlap_ngram": overlap.get("ngram_overlap", 0),
                    "quality": quality_stats,
                    "tune_lr": tune_choice.get("lr"),
                    "resumed": resumed,
                    "reused_tune": reused_tune,
                    "train_dir": str(train_dir),
                    "eval": str(eval_path),
                }
                if not args.dry_run:
                    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
                    if eval_path.exists():
                        scaling_rows.append({
                            "method": method_name,
                            "budget": budget_name,
                            "max_steps": max_steps,
                            "seed": seed,
                            "accuracy": _read_accuracy(eval_path),
                        })

    # Baselines are eval-only (except ground-truth SFT, which is a real method
    # when present).  They share the selection split with every trained run.
    baseline_cfg = config.get("baselines") or {}
    include_base = bool(baseline_cfg.get("include_base", True)) and not args.skip_baselines
    include_teacher = bool(baseline_cfg.get("include_teacher", True)) and not args.skip_baselines
    if not args.skip_eval and split_name in ("selection", "test") and (include_base or include_teacher):
        if include_base:
            base_name = str(baseline_cfg.get("base_model") or "HuggingFaceTB/SmolLM2-135M-Instruct")
            base_dir = out_dir / "_baselines" / "base"
            base_dir.mkdir(parents=True, exist_ok=True)
            base_eval = base_dir / "eval.json"
            if args.dry_run or not base_eval.exists():
                cmd = eval_command(
                    out=base_eval,
                    eval_cfg=eval_cfg,
                    data_cfg=data_cfg,
                    split="selection",
                    model=base_name,
                    chat_template=bool(baseline_cfg.get("chat_template", False)),
                    limit=args.limit,
                )
                try:
                    wall = run(cmd, base_dir / "eval.log", args.dry_run)
                except subprocess.CalledProcessError as exc:
                    print(f"baseline base eval failed: {exc}")
                    wall = 0.0
            else:
                wall = 0.0
            if not args.dry_run:
                (base_dir / "meta.json").write_text(json.dumps({
                    "method": "baseline_base",
                    "budget": "none",
                    "seed": 0,
                    "train_tokens": 0,
                    "optimizer_steps": 0,
                    "teacher_tokens": 0,
                    "wall_seconds": wall,
                    "gpu_seconds": wall,
                    "eval_gpu_seconds": wall,
                    "split": "selection",
                    "base_model": base_name,
                    "note": "untrained SmolLM2-135M-Instruct, same prompts as the students",
                }, indent=2) + "\n")
        if include_teacher and teacher_cfg.get("base_url"):
            teacher_dir = out_dir / "_baselines" / "teacher"
            teacher_dir.mkdir(parents=True, exist_ok=True)
            teacher_eval = teacher_dir / "eval.json"
            if args.dry_run or not teacher_eval.exists():
                cmd = eval_command(
                    out=teacher_eval,
                    eval_cfg=eval_cfg,
                    data_cfg=data_cfg,
                    split="selection",
                    base_url=str(teacher_cfg.get("base_url")),
                    served_model=str(teacher_cfg.get("model", "")),
                    api=str(teacher_cfg.get("api", "chat")),
                    disable_thinking=True,
                    limit=args.limit,
                )
                try:
                    if free_teacher and not args.dry_run:
                        from experiments.distill.teacher_vram import teacher_window

                        print(f"STAGE name=teacher_load t={time.time():.3f} reason=baseline", flush=True)
                        with teacher_window(str(teacher_cfg.get("base_url")), str(teacher_cfg.get("model")), enabled=True):
                            wall = run(cmd, teacher_dir / "eval.log", args.dry_run)
                        print(f"STAGE name=teacher_unloaded t={time.time():.3f} reason=baseline", flush=True)
                    else:
                        wall = run(cmd, teacher_dir / "eval.log", args.dry_run)
                except subprocess.CalledProcessError as exc:
                    print(f"baseline teacher eval failed: {exc}")
                    wall = 0.0
            else:
                wall = 0.0
            if not args.dry_run:
                (teacher_dir / "meta.json").write_text(json.dumps({
                    "method": "baseline_teacher",
                    "budget": "none",
                    "seed": 0,
                    "train_tokens": 0,
                    "optimizer_steps": 0,
                    "teacher_tokens": 0,
                    "wall_seconds": wall,
                    "gpu_seconds": 0,
                    "eval_gpu_seconds": wall,
                    "split": "selection",
                    "teacher": teacher_cfg.get("model"),
                    "note": "served teacher upper bound on the same items",
                }, indent=2) + "\n")

    if selection_items and not args.dry_run:
        train_prompts = []
        for path in (out_dir / "_data").glob("*.jsonl"):
            if path.name.endswith(".clean.jsonl"):
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    train_prompts.append(json.loads(line).get("prompt", ""))
        report = contamination_report(train_prompts, selection_items + test_items)
        (out_dir / "contamination.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"contamination overlap={report['n_overlap']} train={report['n_train']} eval={report['n_eval']}")

    if not args.dry_run:
        scaling = summarize_scaling(scaling_rows)
        (out_dir / "scaling.json").write_text(json.dumps(scaling, indent=2) + "\n")
        for flagged, row in scaling.items():
            if row.get("compared") and not row.get("ok"):
                print(f"FLAG scaling {flagged}: {row.get('reason')} gain={row.get('gain')}")
        (out_dir / "overlap.json").write_text(json.dumps({
            "benchmarks": bench_note,
            "ngram": int(de_cfg.get("ngram", 8)),
            "rows": overlap_rows,
        }, indent=2) + "\n")
        print(f"wrote {out_dir / 'scaling.json'} and {out_dir / 'overlap.json'}")
        if (config.get("recovery") or {}).get("compare") and budgets:
            from experiments.distill.promotion import write_promotion

            decision = write_promotion(out_dir, config, str(budgets[0]["name"]))
            promoted = (decision or {}).get("promoted_inits") or []
            print(f"STAGE name=promotion_done inits={','.join(promoted) or 'none'}", flush=True)

    _apply_benchmarks_and_power(config, out_dir, args, seeds, eval_cfg, data_cfg, run)

    if not args.no_report and not args.dry_run:
        run(
            [
                sys.executable, "-m", "experiments.distill.report",
                "--runs", str(out_dir),
                "--out", str(out_dir / "summary.csv"),
                "--markdown", str(out_dir / "summary.md"),
                "--eval-name", "eval.json",
            ],
            out_dir / "report.log",
            args.dry_run,
        )

    # Held-out test split: top-k methods (by selection accuracy) plus baselines.
    if not args.skip_test and not args.skip_eval and not args.dry_run and split_name in ("selection", "test"):
        ranked = _rank_methods(out_dir)
        winners = ranked[: max(0, top_k)]
        print(f"test split for top-{top_k}: {winners}")
        for method_name in winners:
            for eval_path in (out_dir / method_name).rglob("eval.json"):
                if "tune" in eval_path.parts or "test" in eval_path.parts:
                    continue
                run_dir = eval_path.parent
                meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
                model_path = Path(meta.get("train_dir", run_dir / "train")) / "merged"
                if not model_path.exists():
                    model_path = Path(meta.get("train_dir", run_dir / "train")) / "final"
                if not model_path.exists():
                    model_path = run_dir / "merged_model"
                if not model_path.exists():
                    continue
                sibling = run_dir / "test"
                sibling.mkdir(exist_ok=True)
                test_path = sibling / "eval_test.json"
                cmd = eval_command(
                    out=test_path,
                    eval_cfg=eval_cfg,
                    data_cfg=data_cfg,
                    split="test",
                    model=str(model_path),
                    limit=args.limit,
                )
                run(cmd, sibling / "eval_test.log", args.dry_run)
                if (run_dir / "meta.json").exists():
                    test_meta = test_meta_from_selection(json.loads((run_dir / "meta.json").read_text()))
                    (sibling / "meta.json").write_text(json.dumps(test_meta, indent=2) + "\n")
                lm_cfg = config.get("lm_eval") or {}
                if lm_cfg.get("enabled") and not args.skip_lm_eval and model_path.exists():
                    if lm_cfg.get("test_offset") is not None:
                        test_off = int(lm_cfg["test_offset"])
                    else:
                        test_off = int(lm_cfg.get("stage2_limit", lm_cfg.get("limit") or 0))
                    bench_out = sibling / "lm_eval_test.json"
                    test_limit = lm_cfg.get("test_limit", lm_cfg.get("stage2_limit", lm_cfg.get("limit")))
                    cmd = _harness_command(
                        model_path,
                        lm_cfg,
                        bench_out,
                        limit=test_limit,
                        offset=test_off,
                    )
                    try:
                        run(cmd, sibling / "lm_eval_test.log", False)
                    except subprocess.CalledProcessError as exc:
                        print(f"test lm-eval failed: {exc}")
        for label, model, url, served in (
            ("base", str(baseline_cfg.get("base_model") or "HuggingFaceTB/SmolLM2-135M-Instruct"), None, None),
            ("teacher", None, teacher_cfg.get("base_url"), teacher_cfg.get("model")),
        ):
            if label == "base" and not include_base:
                continue
            if label == "teacher" and (not include_teacher or not url):
                continue
            dest = out_dir / "_baselines" / label / "test"
            dest.mkdir(parents=True, exist_ok=True)
            test_path = dest / "eval_test.json"
            cmd = eval_command(
                out=test_path,
                eval_cfg=eval_cfg,
                data_cfg=data_cfg,
                split="test",
                model=model,
                base_url=str(url) if url else None,
                served_model=str(served or ""),
                api=str(teacher_cfg.get("api", "chat")),
                chat_template=bool(baseline_cfg.get("chat_template", False)) if label == "base" else False,
                disable_thinking=label == "teacher",
                limit=args.limit,
            )
            try:
                if label == "teacher" and free_teacher:
                    from experiments.distill.teacher_vram import teacher_window

                    print(f"STAGE name=teacher_load t={time.time():.3f} reason=test_baseline", flush=True)
                    with teacher_window(str(teacher_cfg.get("base_url")), str(teacher_cfg.get("model")), enabled=True):
                        run(cmd, dest / "eval_test.log", False)
                    print(f"STAGE name=teacher_unloaded t={time.time():.3f} reason=test_baseline", flush=True)
                else:
                    run(cmd, dest / "eval_test.log", False)
            except subprocess.CalledProcessError as exc:
                print(f"test baseline {label} failed: {exc}")
                continue
            (dest / "meta.json").write_text(json.dumps({
                "method": f"baseline_{label}",
                "budget": "none",
                "seed": 0,
                "train_tokens": 0,
                "optimizer_steps": 0,
                "teacher_tokens": 0,
                "split": "test",
            }, indent=2) + "\n")
        if not args.no_report:
            run(
                [
                    sys.executable, "-m", "experiments.distill.report",
                    "--runs", str(out_dir),
                    "--out", str(out_dir / "summary_test.csv"),
                    "--markdown", str(out_dir / "summary_test.md"),
                    "--eval-name", "eval_test.json",
                ],
                out_dir / "report_test.log",
                False,
            )

def _selection_checkpoints(out_dir: Path) -> list[Path]:
    return sorted(
        p for name in ("merged", "merged_model") for p in out_dir.rglob(name)
        if p.is_dir()
        and "test" not in p.parts
        and "_baselines" not in p.parts
        and "tune" not in p.parts
        and "branches" not in p.parts
    )


def _record_benchmark(seed_dir: Path, bench_path: Path, *, stage: int, n_items: int, n_seeds: int, pw: float, bw: float) -> None:
    from experiments.distill.metrics import minimum_detectable_effect, selection_score

    meta_path = seed_dir / "meta.json"
    eval_path = seed_dir / "eval.json"
    if not meta_path.exists() or not eval_path.exists() or not bench_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    procedural = float((json.loads(eval_path.read_text()).get("overall") or {}).get("accuracy", 0.0))
    bench = float(json.loads(bench_path.read_text()).get("macro_score") or 0.0)
    mde = minimum_detectable_effect(int(n_items), int(n_seeds))
    meta["benchmark_macro"] = bench
    meta["selection_score"] = selection_score(procedural, bench, procedural_weight=pw, benchmark_weight=bw)
    meta["benchmark_stage"] = int(stage)
    meta["benchmark_n"] = int(n_items)
    meta["benchmark_mde_80"] = mde["mde_80"]
    meta["benchmark_note"] = f"stage{stage} n={n_items} mde80={mde['mde_80']:.3f}"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def _apply_benchmarks_and_power(config, out_dir, args, seeds, eval_cfg, data_cfg, run) -> None:
    lm_cfg = config.get("lm_eval") or {}
    sel_cfg = config.get("selection") or {}
    from experiments.distill.metrics import items_for_mde, minimum_detectable_effect, power_report, rank_methods_for_stage2

    tasks = lm_cfg.get("tasks") or ["gsm8k", "ifeval", "arc_easy", "arc_challenge"]
    proc_n = int(eval_cfg.get("n", 80)) * max(1, len(eval_cfg.get("tasks") or data_cfg.get("tasks") or []))
    stage1_n = int(lm_cfg.get("stage1_limit", lm_cfg.get("limit") or sel_cfg.get("benchmark_limit") or 32))
    stage2_raw = lm_cfg.get("stage2_limit")
    stage2_n = int(stage2_raw) if stage2_raw else 0
    bench_n = stage2_n or stage1_n
    mde_n = items_for_mde(0.1, n_seeds=max(1, len(seeds)))
    if not args.dry_run:
        report = power_report(
            procedural_n=proc_n,
            benchmark_n=bench_n,
            n_seeds=len(seeds),
            tasks=tasks,
        )
        (out_dir / "power.json").write_text(json.dumps({
            "rows": report,
            "items_for_mde_0.1": mde_n,
            "stage1_limit": stage1_n,
            "stage2_limit": stage2_n or None,
            "stage2_mde_80": minimum_detectable_effect(stage2_n, len(seeds))["mde_80"] if stage2_n else None,
        }, indent=2) + "\n")
        print(f"wrote {out_dir / 'power.json'}")

    if not (lm_cfg.get("enabled") and not args.skip_lm_eval and not args.dry_run):
        return
    checkpoints = _selection_checkpoints(out_dir)
    if lm_cfg.get("once", False):
        checkpoints = checkpoints[:1]
    offset = int(lm_cfg.get("offset", 0))
    pw = float(sel_cfg.get("procedural_weight", 0.35))
    bw = float(sel_cfg.get("benchmark_weight", 0.65))
    # Stage 1: every checkpoint, medium slice. Stage 2 (optional): full slice on the top methods.
    for ckpt in checkpoints:
        seed_dir = ckpt.parent.parent if ckpt.parent.name == "train" else ckpt.parent
        out = seed_dir / "lm_eval.json"
        cmd = _harness_command(ckpt, lm_cfg, out, limit=stage1_n, offset=offset)
        try:
            run(cmd, out.with_suffix(".log"), False)
        except subprocess.CalledProcessError as exc:
            print(f"lm-eval stage 1 failed for {ckpt}: {exc}")
            continue
        _record_benchmark(seed_dir, out, stage=1, n_items=stage1_n, n_seeds=len(seeds), pw=pw, bw=bw)

    if not stage2_n or lm_cfg.get("once", False):
        return
    from collections import defaultdict

    buckets: dict[str, list[float]] = defaultdict(list)
    for ckpt in checkpoints:
        seed_dir = ckpt.parent.parent if ckpt.parent.name == "train" else ckpt.parent
        meta_path = seed_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("selection_score") is None:
            continue
        method = str(meta.get("method") or ckpt.relative_to(out_dir).parts[0])
        buckets[method].append(float(meta["selection_score"]))
    means = {method: sum(vals) / len(vals) for method, vals in buckets.items() if vals}
    chosen = set(rank_methods_for_stage2(means, int(lm_cfg.get("stage2_top_k", 4))))
    print(f"benchmark stage 2 for {sorted(chosen)}")
    for ckpt in checkpoints:
        seed_dir = ckpt.parent.parent if ckpt.parent.name == "train" else ckpt.parent
        meta_path = seed_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        method = str(meta.get("method") or ckpt.relative_to(out_dir).parts[0])
        if method not in chosen:
            continue
        out = seed_dir / "lm_eval_stage2.json"
        cmd = _harness_command(ckpt, lm_cfg, out, limit=stage2_n, offset=offset)
        try:
            run(cmd, seed_dir / "lm_eval_stage2.log", False)
        except subprocess.CalledProcessError as exc:
            print(f"lm-eval stage 2 failed for {ckpt}: {exc}")
            continue
        _record_benchmark(seed_dir, out, stage=2, n_items=stage2_n, n_seeds=len(seeds), pw=pw, bw=bw)


if __name__ == "__main__":
    main()
