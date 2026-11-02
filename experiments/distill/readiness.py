"""Readiness checks for distillation screens.

Teacher grading, prompt decontamination, a shared tune grid, run identity,
resume detection, and a 1x-vs-2x scaling flag. Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Sequence


def grade_record(record: dict, max_chars: int = 256, max_words: int = 48) -> dict:
    """Grade one teacher or gold row for correctness and length."""
    response = str(record.get("response") or "")
    correct = bool(record.get("correct", True))
    n_chars = len(response)
    n_words = len(response.split())
    short = n_chars <= max_chars and n_words <= max_words and bool(response.strip())
    return {
        "correct": correct,
        "short": short,
        "keep": correct and short,
        "n_chars": n_chars,
        "n_words": n_words,
    }


def grade_records(records: Sequence[dict], max_chars: int = 256, max_words: int = 48) -> dict:
    grades = [grade_record(r, max_chars=max_chars, max_words=max_words) for r in records]
    n = len(grades)
    n_correct = sum(g["correct"] for g in grades)
    n_short = sum(g["short"] for g in grades)
    n_keep = sum(g["keep"] for g in grades)
    return {
        "n": n,
        "n_correct": n_correct,
        "n_short": n_short,
        "n_kept": n_keep,
        "correct_rate": n_correct / n if n else 0.0,
        "length_pass_rate": n_short / n if n else 0.0,
        "pass_rate": n_keep / n if n else 0.0,
        "max_chars": max_chars,
        "max_words": max_words,
    }


def filter_quality(records: Sequence[dict], max_chars: int = 256, max_words: int = 48) -> tuple[list[dict], dict]:
    kept = []
    for record in records:
        if grade_record(record, max_chars=max_chars, max_words=max_words)["keep"]:
            kept.append(record)
    stats = grade_records(records, max_chars=max_chars, max_words=max_words)
    stats["dropped"] = len(records) - len(kept)
    return kept, stats


def word_ngrams(text: str, n: int = 8) -> set[str]:
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def prompt_query(text: str) -> str:
    """Last Input block. Shared few-shot lines are not the overlap key."""
    lower = text.lower()
    idx = lower.rfind("\ninput:")
    if idx == -1 and lower.startswith("input:"):
        idx = 0
    if idx == -1:
        return text.strip()
    tail = text[idx:].lstrip()
    out = tail.lower().rfind("\noutput:")
    if out != -1:
        tail = tail[:out]
    return tail.strip()


def overlap_stats(train_texts: Sequence[str], forbidden_texts: Sequence[str], n: int = 8) -> dict:
    """Exact matches use the full prompt. N-gram hits use the last question.

    ``ngram_overlap_full`` counts template overlap and is not a drop signal.
    """
    forbidden_exact = {_norm(t) for t in forbidden_texts if t.strip()}
    forbidden_query = {_norm(prompt_query(t)) for t in forbidden_texts if t.strip()}
    forbidden_ng = set()
    forbidden_ng_full = set()
    for text in forbidden_texts:
        forbidden_ng |= word_ngrams(prompt_query(text), n)
        forbidden_ng_full |= word_ngrams(text, n)
    exact_hits = 0
    query_exact = 0
    ngram_hits = 0
    ngram_full = 0
    for text in train_texts:
        if _norm(text) in forbidden_exact:
            exact_hits += 1
        if _norm(prompt_query(text)) in forbidden_query:
            query_exact += 1
        grams = word_ngrams(prompt_query(text), n)
        if grams and grams & forbidden_ng:
            ngram_hits += 1
        full = word_ngrams(text, n)
        if full and full & forbidden_ng_full:
            ngram_full += 1
    total = len(train_texts)
    return {
        "n_train": total,
        "n_forbidden": len(forbidden_texts),
        "ngram": n,
        "exact_overlap": exact_hits,
        "query_exact_overlap": query_exact,
        "ngram_overlap": ngram_hits,
        "ngram_overlap_full": ngram_full,
        "exact_rate": exact_hits / total if total else 0.0,
        "ngram_rate": ngram_hits / total if total else 0.0,
        "ngram_full_rate": ngram_full / total if total else 0.0,
    }


def contaminated_indexes(train_texts: Sequence[str], forbidden_texts: Sequence[str], n: int = 8) -> set[int]:
    """Drop a row on full-prompt exact match, query exact match, or query n-gram."""
    forbidden_exact = {_norm(t) for t in forbidden_texts if t.strip()}
    forbidden_query = {_norm(prompt_query(t)) for t in forbidden_texts if t.strip()}
    forbidden_ng: set[str] = set()
    for text in forbidden_texts:
        forbidden_ng |= word_ngrams(prompt_query(text), n)
    bad: set[int] = set()
    for i, text in enumerate(train_texts):
        if _norm(text) in forbidden_exact or _norm(prompt_query(text)) in forbidden_query:
            bad.add(i)
            continue
        grams = word_ngrams(prompt_query(text), n)
        if grams and grams & forbidden_ng:
            bad.add(i)
    return bad


def prompt_diversity(records: Sequence[dict]) -> dict:
    prompts = [str(r.get("prompt") or "") for r in records]
    tasks: dict[str, int] = {}
    for record in records:
        task = str(record.get("task") or "unknown")
        tasks[task] = tasks.get(task, 0) + 1
    unique = len({_norm(p) for p in prompts if p})
    n = len(records)
    return {
        "n": n,
        "n_unique_prompts": unique,
        "unique_rate": unique / n if n else 0.0,
        "n_tasks": len(tasks),
        "task_counts": tasks,
        "broad": len(tasks) >= 2 and (unique / n if n else 0) >= 0.5,
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tune_grid(lrs: Sequence[float], steps: Sequence[int], token_cap: int | None, tokens_per_step: int) -> list[dict]:
    """Equal candidate list for every method. Caps never raise a step budget."""
    rows = []
    for lr in lrs:
        for n_steps in steps:
            tokens = int(n_steps) * max(1, int(tokens_per_step))
            if token_cap and tokens > int(token_cap):
                continue
            rows.append({"lr": float(lr), "max_steps": int(n_steps), "max_tokens": tokens})
    return rows


def choose_tune(results: Sequence[dict]) -> dict | None:
    """Pick the best selection score. Ties break toward fewer steps, then lower LR."""
    usable = [r for r in results if "score" in r]
    if not usable:
        return None
    return max(usable, key=lambda r: (float(r["score"]), -int(r.get("max_steps", 0)), -float(r.get("lr", 0))))


def scaling_check(low_acc: float, high_acc: float, *, floor: float = 0.02) -> dict:
    """Flag when 2x steps does not beat 1x, or both scores stay at the floor."""
    gain = float(high_acc) - float(low_acc)
    flat = float(high_acc) < floor and float(low_acc) < floor
    ok = gain >= 0.0 and not flat
    reason = ""
    if flat:
        reason = "both budgets are near zero; scores do not show learning"
    elif gain < 0.0:
        reason = "higher step budget scored below the shorter run"
    return {"ok": ok, "gain": gain, "low": float(low_acc), "high": float(high_acc), "reason": reason}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_hash() -> str:
    env = os.environ.get("TARDIGRAD_GIT_HASH", "").strip()
    if env:
        return env
    try:
        import subprocess

        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def package_versions(names: Iterable[str] = ("torch", "transformers", "peft", "accelerate", "trl", "lm-eval")) -> dict:
    versions = {}
    try:
        from importlib.metadata import version, PackageNotFoundError
    except ImportError:  # pragma: no cover
        return versions
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "missing"
        except Exception:
            versions[name] = "unknown"
    return versions


def latest_checkpoint(train_dir: Path) -> Path | None:
    if not train_dir.exists():
        return None
    found = []
    for path in train_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        suffix = path.name.split("-", 1)[-1]
        if suffix.isdigit():
            found.append((int(suffix), path))
    if not found:
        return None
    return max(found)[1]


def should_resume(train_dir: Path, finished: Path) -> bool:
    """Resume only when a checkpoint exists and the merged/final model does not."""
    return latest_checkpoint(train_dir) is not None and not finished.exists()


def filter_overlap_file(src: Path, dst: Path, forbidden_texts: Sequence[str], n: int = 8) -> dict:
    """Drop JSONL rows whose prompt hits an exact or n-gram overlap."""
    if not src.exists():
        return {"kept": 0, "dropped": 0, "missing": True}
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompts = [str(json.loads(ln).get("prompt") or "") for ln in lines]
    bad = contaminated_indexes(prompts, forbidden_texts, n=n)
    kept = [ln for i, ln in enumerate(lines) if i not in bad]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(("\n".join(kept) + "\n") if kept else "")
    stats = overlap_stats(prompts, forbidden_texts, n=n)
    stats["kept"] = len(kept)
    stats["dropped"] = len(bad)
    return stats


_BENCHMARK_SPECS = {
    "gsm8k": ("gsm8k", "main", "test", "question"),
    "arc_easy": ("ai2_arc", "ARC-Easy", "test", "question"),
    "arc_challenge": ("ai2_arc", "ARC-Challenge", "test", "question"),
    "hellaswag": ("Rowan/hellaswag", None, "validation", "ctx"),
    "ifeval": ("google/IFEval", None, "train", "prompt"),
}


def load_benchmark_prompts(
    cache_path: Path,
    *,
    download: bool,
    limit: int = 200,
    tasks: Sequence[str] = (),
) -> tuple[list[str], dict]:
    """Prompts for decontamination. A missing download does not fail the screen."""
    if cache_path.exists():
        prompts = []
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("prompt") or row.get("text") or "")
            if text:
                prompts.append(text)
        return prompts, {
            "source": "cache",
            "n": len(prompts),
            "benchmarks_unavailable": False,
            "path": str(cache_path),
        }
    if not download:
        return [], {
            "source": "none",
            "n": 0,
            "benchmarks_unavailable": True,
            "reason": "cache missing; download_benchmarks is false",
        }
    try:
        from datasets import load_dataset
    except Exception as exc:
        return [], {
            "source": "error",
            "n": 0,
            "benchmarks_unavailable": True,
            "reason": f"datasets import failed: {exc}",
        }
    prompts: list[str] = []
    errors: list[str] = []
    for task in tasks:
        spec = _BENCHMARK_SPECS.get(str(task))
        if spec is None:
            errors.append(f"unknown task {task}")
            continue
        repo, config_name, split, field = spec
        try:
            if config_name:
                ds = load_dataset(repo, config_name, split=split)
            else:
                ds = load_dataset(repo, split=split)
            n_task = 0
            for row in ds:
                text = str(row.get(field) or "")
                if text:
                    prompts.append(text)
                    n_task += 1
                if n_task >= limit:
                    break
        except Exception as exc:
            errors.append(f"{task}: {exc}")
    if not prompts:
        return [], {
            "source": "error",
            "n": 0,
            "benchmarks_unavailable": True,
            "reason": "; ".join(errors) or "no prompts",
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for text in prompts:
            fh.write(json.dumps({"prompt": text}) + "\n")
    return prompts, {
        "source": "download",
        "n": len(prompts),
        "benchmarks_unavailable": False,
        "errors": errors,
        "path": str(cache_path),
    }


def summarize_scaling(rows: Sequence[dict]) -> dict:
    """Compare the lowest and highest step budget for each method."""
    grouped: dict[str, dict[int, list[float]]] = {}
    for row in rows:
        method = str(row["method"])
        steps = int(row["max_steps"])
        grouped.setdefault(method, {}).setdefault(steps, []).append(float(row["accuracy"]))
    report: dict[str, dict] = {}
    for method, steps_map in grouped.items():
        ordered = sorted(steps_map)
        if len(ordered) < 2:
            report[method] = {"ok": True, "compared": False, "reason": "need two step budgets"}
            continue
        low_s, high_s = ordered[0], ordered[-1]
        low_vals = steps_map[low_s]
        high_vals = steps_map[high_s]
        low = sum(low_vals) / len(low_vals)
        high = sum(high_vals) / len(high_vals)
        check = scaling_check(low, high)
        check.update({
            "compared": True,
            "low_steps": low_s,
            "high_steps": high_s,
            "n_low": len(low_vals),
            "n_high": len(high_vals),
        })
        report[method] = check
    return report


def apply_quality_file(src: Path, dst: Path, max_chars: int = 256, max_words: int = 48) -> dict:
    """Rewrite JSONL to rows that are correct and short enough for a 135M student."""
    if not src.exists():
        return {"n": 0, "n_kept": 0, "dropped": 0, "missing": True}
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    kept, stats = filter_quality(rows, max_chars=max_chars, max_words=max_words)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    return stats


def write_resolved(out_dir: Path, config: dict, extra: dict | None = None) -> dict:
    payload = {
        "git_hash": git_hash(),
        "packages": package_versions(),
        "config": config,
        "model_revision": (config.get("model_revision") or os.environ.get("TARDIGRAD_MODEL_REVISION") or "unpinned"),
    }
    if extra:
        payload.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return payload
