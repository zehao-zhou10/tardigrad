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
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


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
    return ap.parse_args(argv)


def run(cmd: list[str], log_path: Path, dry_run: bool) -> None:
    printable = " ".join(shlex.quote(part) for part in cmd)
    print(printable)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {printable}\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=Path.cwd())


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


def budget_list(config: dict) -> list[dict]:
    budgets = list(config.get("budgets") or [])
    if not budgets:
        raise SystemExit("config has no budgets")
    return budgets


def data_manifest(path: Path) -> dict:
    manifest = path.with_suffix(".manifest.json")
    if not manifest.exists():
        return {}
    try:
        return json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    name = str(config.get("name") or args.config.stem)
    out_dir = args.out_dir or Path("experiments/distill/runs") / name
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(config.get("seeds") or [0])
    if args.seeds:
        seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]

    data_cfg = config.get("data") or {}
    train_cfg = config.get("train") or {}
    eval_cfg = config.get("eval") or {}
    teacher_cfg = config.get("teacher") or {}
    base_model = config.get("base_model")
    if not base_model:
        raise SystemExit("config needs base_model")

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

    for method in method_list(config, args.only):
        method_name = str(method["name"])
        source = method.get("source", "teacher")
        samples = int(method.get("samples_per_prompt", 1))
        keep = method.get("keep", "first")
        for seed in seeds:
            data_path = out_dir / "_data" / f"{method_name}-seed{seed}.jsonl"
            if not args.skip_generate and (args.force_data or not data_path.exists()):
                cmd = [
                    sys.executable, "-m", "experiments.distill.generate",
                    "--source", source,
                    "--out", str(data_path),
                    "--seed", str(seed),
                    "--samples-per-prompt", str(samples),
                    "--keep", str(keep),
                    *common_generate,
                ]
                if source == "teacher":
                    cmd += [
                        "--base-url", str(teacher_cfg.get("base_url", "")),
                        "--model", str(teacher_cfg.get("model", "")),
                        "--api", str(teacher_cfg.get("api", "chat")),
                        "--temperature", str(teacher_cfg.get("temperature", 0.7)),
                        "--top-p", str(teacher_cfg.get("top_p", 0.95)),
                        "--max-tokens", str(teacher_cfg.get("max_tokens", 256)),
                    ]
                    if teacher_cfg.get("api_key"):
                        cmd += ["--api-key", str(teacher_cfg["api_key"])]
                if method.get("no_filter"):
                    cmd.append("--no-filter")
                run(cmd, out_dir / "_data" / f"{method_name}-seed{seed}.log", args.dry_run)

            manifest = data_manifest(data_path)
            for budget in budget_list(config):
                budget_name = str(budget["name"])
                run_dir = out_dir / method_name / budget_name / f"seed-{seed}"
                train_dir = run_dir / "train"
                eval_path = run_dir / "eval.json"
                meta_path = run_dir / "meta.json"
                run_dir.mkdir(parents=True, exist_ok=True)

                max_tokens = int(budget.get("max_tokens", 0))
                max_steps = int(budget.get("max_steps", 0))
                model_path = train_dir / ("final" if train_cfg.get("full_finetune") else "merged")
                if not args.skip_train and not model_path.exists():
                    cmd = [
                        sys.executable, "-m", "experiments.distill.train",
                        "--base-model", str(base_model),
                        "--data", str(data_path),
                        "--output-dir", str(train_dir),
                        "--max-tokens", str(max_tokens),
                        "--max-steps", str(max_steps),
                        "--batch-size", str(train_cfg.get("batch_size", 4)),
                        "--grad-accum", str(train_cfg.get("grad_accum", 4)),
                        "--lr", str(train_cfg.get("lr", 2e-4)),
                        "--max-seq-length", str(train_cfg.get("max_seq_length", 1024)),
                        "--logging-steps", str(train_cfg.get("logging_steps", 10)),
                        "--save-steps", str(train_cfg.get("save_steps", 100)),
                        "--seed", str(seed),
                    ]
                    if train_cfg.get("limit"):
                        cmd += ["--limit", str(train_cfg["limit"])]
                    if train_cfg.get("gradient_checkpointing"):
                        cmd.append("--gradient-checkpointing")
                    if train_cfg.get("full_finetune"):
                        cmd.append("--full-finetune")
                    else:
                        cmd.append("--merge-lora")
                    run(cmd, run_dir / "train.log", args.dry_run)

                if not args.skip_eval:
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
                    run(cmd, run_dir / "eval.log", args.dry_run)

                meta = {
                    "screen": name,
                    "method": method_name,
                    "source": source,
                    "budget": budget_name,
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "max_steps": max_steps,
                    "base_model": base_model,
                    "teacher": teacher_cfg.get("model"),
                    "records": manifest.get("records", 0),
                    "teacher_samples": manifest.get("prompts", 0) * samples if source == "teacher" else 0,
                    "data": str(data_path),
                    "train_dir": str(train_dir),
                    "eval": str(eval_path),
                }
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if not args.no_report and not args.dry_run:
        run(
            [
                sys.executable, "-m", "experiments.distill.report",
                "--runs", str(out_dir),
                "--out", str(out_dir / "summary.csv"),
                "--markdown", str(out_dir / "summary.md"),
            ],
            out_dir / "report.log",
            args.dry_run,
        )


if __name__ == "__main__":
    main()
