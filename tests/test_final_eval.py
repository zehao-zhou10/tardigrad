"""Unit tests for the one-time finalist evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.distill.final_eval import (
    CARD_INSTRUCT,
    HARNESS_VERSION,
    TASK_SPECS,
    aggregate_groups,
    assert_not_invoked_by_screen,
    benchmark_row_text,
    build_report,
    collect_train_docs,
    estimate_runtime,
    gsm8k_query,
    hellaswag_preprocess,
    main,
    mmlu_cloze_query,
    ngram_overlap,
    sanity,
    winogrande_parts,
)


def _task(score: float, n: int = 20, items=None) -> dict:
    return {"score": score, "n": n, "items": items or []}


def test_task_settings_match_the_instruct_card():
    by_id = {spec["id"]: spec for spec in TASK_SPECS}
    required = [
        "mmlu",
        "arc_easy",
        "arc_challenge",
        "hellaswag",
        "piqa",
        "winogrande",
        "openbookqa",
        "commonsense_qa",
        "gsm8k",
        "ifeval",
    ]
    assert list(by_id) == required
    for task_id in required:
        if task_id == "gsm8k":
            assert by_id[task_id]["fewshot"] == 5
        else:
            assert by_id[task_id]["fewshot"] == 0
    assert by_id["mmlu"]["metric"] == "acc_norm"
    assert by_id["gsm8k"]["metric"] == "qem"
    assert by_id["ifeval"]["metric"] == "ifeval_strict_avg"
    assert by_id["gsm8k"]["lighteval"] == "custom|gsm8k|5"
    assert CARD_INSTRUCT["mmlu"] == pytest.approx(0.293)
    assert CARD_INSTRUCT["ifeval"] == pytest.approx(0.299)
    assert CARD_INSTRUCT["gsm8k"] == pytest.approx(0.014)
    assert HARNESS_VERSION == "0.11.0"


def test_prompts_match_smollm_cloze_forms():
    query = mmlu_cloze_query("abstract_algebra", "What is a group?")
    assert "A." not in query
    assert "choices" not in query.lower()
    assert query.endswith("Answer:")
    assert "abstract algebra" in query
    cleaned = hellaswag_preprocess("Making a cake [title] Mix the batter.")
    assert "[title]" not in cleaned
    assert "Mix the batter." in cleaned
    assert gsm8k_query("2+2?") == "Question: 2+2?\nAnswer:"
    text, choices, gold = winogrande_parts("The cat _ the mat.", "sat on", "ate", "2")
    assert text == "The cat "
    assert gold == 1
    assert choices[1].startswith("ate ")


def test_thirteen_gram_flags_only_long_overlaps(tmp_path: Path):
    planted = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    short = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
    train = [
        {"source": "train:1", "text": f"prefix {planted} suffix"},
        {"source": "train:2", "text": short},
    ]
    bench = [
        {"task": "mmlu", "id": "mmlu:0", "text": planted},
        {"task": "gsm8k", "id": "gsm8k:0", "text": "unrelated question about boats and tides"},
    ]
    report = ngram_overlap(train, bench, n=13)
    assert report["n_train_flagged"] == 1
    assert report["n_benchmark_flagged"] == 1
    assert report["flagged_per_task"] == {"mmlu": 1}
    assert report["flagged"][0]["source"] == "train:1"
    assert ngram_overlap([{"source": "train:2", "text": short}], bench, n=13)["n_train_flagged"] == 0

    leaked = tmp_path / "data" / "train.jsonl"
    leaked.parent.mkdir()
    leaked.write_text(json.dumps({"prompt": planted, "response": "42"}) + "\n")
    skipped = tmp_path / "runs" / "ckpt.jsonl"
    skipped.parent.mkdir()
    skipped.write_text(json.dumps({"prompt": planted}) + "\n")
    docs = collect_train_docs([tmp_path])
    assert len(docs) == 1
    assert docs[0]["source"].endswith("train.jsonl:1")


def test_seed_aggregate_and_regressions(tmp_path: Path):
    items_low = [{"id": "a", "score": 0.0}, {"id": "b", "score": 0.0}]
    items_high = [{"id": "a", "score": 1.0}, {"id": "b", "score": 1.0}]
    models = {
        "instruct": {"tasks": {"mmlu": _task(1.0, items=items_high), "gsm8k": _task(0.0)}},
        "tardigrad/seed-0": {"tasks": {"mmlu": _task(0.2, items=items_low), "gsm8k": _task(0.0)}},
        "tardigrad/seed-1": {"tasks": {"mmlu": _task(0.4, items=items_low), "gsm8k": _task(0.0)}},
    }
    groups = aggregate_groups(models)
    assert groups["tardigrad"]["tasks"]["mmlu"]["mean"] == pytest.approx(0.3)
    assert groups["tardigrad"]["tasks"]["mmlu"]["n_seeds"] == 2
    assert "instruct" not in groups
    report = build_report(
        models,
        {"harness": "lighteval", "harness_version": "0.11.0", "chat_template": "on", "limit": 20},
        {"status": "ok", "method": "13-gram word overlap", "n_train_flagged": 0, "n_benchmark_flagged": 0},
        reference="instruct",
        n_boot=200,
    )
    from experiments.distill.final_eval import write_report

    write_report(tmp_path, report)
    body = (tmp_path / "report.md").read_text()
    for spec in TASK_SPECS:
        assert spec["id"] in body
    assert "clear" in body or "uncertain" in body
    mmlu_rows = [row for row in report["regressions"] if row["task"] == "mmlu"]
    assert mmlu_rows
    assert all(row["delta"] < 0 for row in mmlu_rows)
    assert "Screen and stage configs must not call it." in body


def test_sanity_and_runtime_estimate():
    assert sanity("hellaswag", 0.4, 20) == "ok"
    assert "0 or 1" in sanity("hellaswag", 0.0, 20)
    assert sanity("gsm8k", 0.0, 20) == "ok"
    assert "above 0.5" in sanity("gsm8k", 0.8, 20)
    estimate = estimate_runtime(
        {"mmlu": {"seconds": 2.0, "n": 20}, "gsm8k": {"seconds": 4.0, "n": 20}},
        n_models=2,
        load_seconds=3.0,
    )
    # 2 * (14042/20) + 4 * (1319/20) + 3
    one = 2.0 * (14042 / 20) + 4.0 * (1319 / 20) + 3.0
    assert estimate["seconds_one_model"] == pytest.approx(one)
    assert estimate["n_models"] == 2
    assert estimate["seconds_n_models"] == pytest.approx(one * 2)


def test_benchmark_text_includes_the_question():
    text = benchmark_row_text("mmlu", {"question": "What is a group?", "choices": ["a set", "a ring"]})
    assert "What is a group?" in text
    assert "a ring" in text


def test_screen_env_blocks_the_entry_point(monkeypatch):
    monkeypatch.setenv("TARDIGRAD_DISTILL_SCREEN", "1")
    with pytest.raises(SystemExit, match="must not call it"):
        assert_not_invoked_by_screen()
    with pytest.raises(SystemExit, match="must not call it"):
        main(["--run", "blocked", "--dry-run"])


def test_screen_sources_do_not_call_final_eval():
    root = Path("experiments/distill")
    screen = (root / "screen.py").read_text()
    assert 'os.environ["TARDIGRAD_DISTILL_SCREEN"] = "1"' in screen
    assert "final_eval" not in screen
    assert "smollm_tasks" not in screen
    for path in (root / "configs").glob("*.yaml"):
        text = path.read_text()
        assert "final_eval" not in text, path
        assert "smollm_tasks" not in text, path


def test_dry_run_writes_the_task_list(tmp_path: Path):
    main(
        [
            "--run",
            "plan",
            "--dry-run",
            "--out-root",
            str(tmp_path),
            "--model",
            "instruct=HuggingFaceTB/SmolLM2-135M-Instruct",
        ]
    )
    report = json.loads((tmp_path / "plan" / "report.json").read_text())
    assert report["meta"]["harness_version"] == "0.11.0"
    assert [spec["id"] for spec in report["tasks"]] == [spec["id"] for spec in TASK_SPECS]
    assert "must not call it" in (tmp_path / "plan" / "report.md").read_text()
