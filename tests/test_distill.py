from __future__ import annotations

import json
from pathlib import Path

from experiments.distill.generate import choose_samples
from experiments.distill.report import aggregate_runs, load_run, pareto
from experiments.distill.tasks import build_items, score_response, task_summary
from experiments.distill.train import format_text


def test_build_items_is_deterministic_and_verifiable():
    a = build_items(tasks=["copy", "add"], lengths=[2], n=2, shots=1, seed=7)
    b = build_items(tasks=["copy", "add"], lengths=[2], n=2, shots=1, seed=7)
    assert [x.prompt for x in a] == [x.prompt for x in b]
    assert len(a) == 4
    assert task_summary(a) == {"add": 2, "copy": 2}
    for item in a:
        assert item.answers
        assert score_response(item, item.answers[0])


def test_score_response_modes():
    items = build_items(tasks=["add", "refusal"], n=1, shots=1, seed=3)
    add = next(item for item in items if item.task == "add")
    refusal = next(item for item in items if item.task == "refusal")
    assert score_response(add, add.answers[0])
    assert score_response(refusal, "unknown")
    assert not score_response(refusal, "Paris")


def test_choose_samples():
    samples = [(0, "wrong", False), (1, "short", True), (2, "a much longer correct answer", True)]
    assert choose_samples(samples, "first") == [(1, "short", True)]
    assert choose_samples(samples, "best") == [(1, "short", True)]
    assert choose_samples(samples, "all") == [(1, "short", True), (2, "a much longer correct answer", True)]
    assert choose_samples([(0, "wrong", False)], "first") == []


class TinyTokenizer:
    eos_token = "<eos>"
    chat_template = None


def test_format_text_completion():
    text = format_text(TinyTokenizer(), {"prompt": "Input: a\nOutput:", "response": "a"}, "auto")
    assert text.startswith("Input: a")
    assert text.endswith("<eos>")


def test_report_aggregation_and_pareto(tmp_path: Path):
    for name, method, accuracy, tokens in [
        ("a", "sft", 0.5, 1000),
        ("b", "sft", 0.7, 1000),
        ("c", "big", 0.7, 5000),
        ("d", "small", 0.6, 500),
    ]:
        run = tmp_path / method / "1m" / name
        run.mkdir(parents=True)
        (run / "eval.json").write_text(
            json.dumps(
                {
                    "overall": {"accuracy": accuracy, "n": 10},
                    "rows": [],
                    "context_utilization": [],
                    "counterfactual_shift": [],
                    "paired_counterfactual": {},
                }
            )
        )
        (run / "meta.json").write_text(
            json.dumps({"method": method, "budget": "1m", "seed": 0, "train_tokens": tokens})
        )

    runs = [load_run(path) for path in sorted(tmp_path.rglob("eval.json"))]
    assert all(runs)
    rows = pareto(aggregate_runs([run for run in runs if run]))
    by_method = {row["method"]: row for row in rows}
    assert by_method["sft"]["accuracy_mean"] == 0.6
    # small matches sft's accuracy with fewer tokens, so sft is dominated;
    # big has the best accuracy and is therefore still on the frontier.
    assert by_method["sft"]["pareto"] is False
    assert by_method["small"]["pareto"] is True
    assert by_method["big"]["pareto"] is True
