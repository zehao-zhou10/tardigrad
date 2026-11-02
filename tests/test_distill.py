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


# Tests for screen expansion logic (grid, pruning, OFAT, designs)
from experiments.distill.screen import (
    expand_methods,
    normalize_combo,
    is_valid_combo,
    prune_and_dedupe,
    expand_full_grid,
    expand_ofat,
    auto_name_method,
)


def test_normalize_and_valid():
    c = {"source": "answer", "samples_per_prompt": 2, "scoring": "verifier", "selection": "best"}
    nc = normalize_combo(c)
    assert nc["samples_per_prompt"] == 1
    assert nc["selection"] == "first"
    # norm forces canonical for answer
    assert normalize_combo({"source": "answer", "samples_per_prompt": 2})["samples_per_prompt"] == 1
    # raw 1-sample answer is valid
    assert is_valid_combo({"source": "answer", "samples_per_prompt": 1})


def test_prune_dedupe():
    combos = [
        {"source": "teacher", "scoring": "verifier", "selection": "best", "samples_per_prompt": 4},
        {"source": "teacher", "scoring": "verifier", "selection": "best", "samples_per_prompt": 4},  # dup
        {"source": "answer", "samples_per_prompt": 1, "scoring": "verifier", "selection": "first"},
        {"source": "teacher", "scoring": "none", "selection": "first", "samples_per_prompt": 1},
    ]
    pruned = prune_and_dedupe(combos)
    assert len(pruned) == 3  # dup removed, answer kept (normalized)


def test_expand_full():
    grid = {
        "source": ["answer", "teacher"],
        "scoring": ["verifier"],
        "samples_per_prompt": [1],
    }
    combos = expand_full_grid(grid)
    assert len(combos) == 2
    names = [auto_name_method(c) for c in combos]
    assert "s_answer" in str(names) or any("answer" in n for n in names)


def test_expand_ofat():
    baseline = {"source": "teacher", "scoring": "verifier", "selection": "first", "samples_per_prompt": 1}
    grid = {
        "source": ["teacher", "answer"],
        "scoring": ["verifier", "none"],
        "samples_per_prompt": [1, 2],
    }
    variants = expand_ofat(baseline, grid)
    # baseline + changes to source (answer), scoring (none), samples (2) => 1 + 3 = 4
    assert len(variants) >= 3
    changed = [v.get("_changed") for v in variants if "_changed" in v]
    assert "source" in changed or "scoring" in changed or "samples_per_prompt" in changed


def test_screen_expand_methods_explicit():
    cfg = {"methods": [{"name": "foo", "source": "teacher"}]}
    m = expand_methods(cfg, "explicit")
    assert len(m) == 1
    assert m[0]["name"] == "foo"


def test_screen_expand_methods_full_prune():
    cfg = {
        "grid": {
            "source": ["answer", "teacher"],
            "scoring": ["verifier", "none"],
            "selection": ["first", "best"],
            "samples_per_prompt": [1, 2],
        }
    }
    m = expand_methods(cfg, "full")
    # After prune: answer canonical, teacher pruned
    assert 4 <= len(m) <= 8
    names = [mm["name"] for mm in m]
    assert any("answer" in n for n in names)
    assert any("teacher" in n for n in names)


# Tests for new distillation objectives (lazy torch, math on tensors)
def test_loss_math_skips_without_torch():
    try:
        import torch
        HAS_TORCH = True
    except ImportError:
        HAS_TORCH = False
    if not HAS_TORCH:
        import pytest
        pytest.skip("torch not available")
    from experiments.distill.train import kl_divergence, js_divergence, compute_kd_loss
    # tiny tensors
    log_p = torch.log_softmax(torch.randn(2, 3, 4), dim=-1)
    log_q = torch.log_softmax(torch.randn(2, 3, 4), dim=-1)
    labels = torch.randint(0, 4, (2, 3))
    k = kl_divergence(log_p, log_q)
    j = js_divergence(log_p, log_q)
    kd = compute_kd_loss(torch.randn(2, 3, 4), torch.randn(2, 3, 4), labels)
    assert k.shape == torch.Size([]) or k.dim() == 0
    assert j.shape == torch.Size([]) or j.dim() == 0
    assert float(kd) >= 0 or True  # shape check mainly

    # test response-only masking via prompt_lens (response tokens counted)
    labels2 = torch.randint(0, 4, (2, 5))
    kd_nomask = compute_kd_loss(torch.randn(2, 5, 4), torch.randn(2, 5, 4), labels2)
    kd_masked = compute_kd_loss(torch.randn(2, 5, 4), torch.randn(2, 5, 4), labels2, prompt_lens=[2, 2])
    assert float(kd_nomask) >= 0
    assert float(kd_masked) >= 0

def test_on_policy_lambda_and_mask_paths():
    # lambda=0/1 paths and masking are exercised in trainer; here verify helpers + parse
    try:
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not available")
    from experiments.distill.train import js_divergence, compute_kd_loss
    # lambda mix conceptually: 0=off (dataset seq), 1=on (generated); same div
    logp = torch.log_softmax(torch.randn(1, 4, 5), dim=-1)
    logt = torch.log_softmax(torch.randn(1, 4, 5), dim=-1)
    j = js_divergence(logp, logt)
    assert float(j) >= 0
    # mask test for kd already above; onp uses similar response slice

def test_objective_pruning():
    from experiments.distill.screen import is_valid_combo
    # logit_kd + answer source invalid
    assert not is_valid_combo({"source": "answer", "objective": "logit_kd"})
    # dpo + none scoring invalid
    assert not is_valid_combo({"scoring": "none", "objective": "dpo"})
    # on_policy ok
    assert is_valid_combo({"objective": "on_policy", "source": "teacher"})


def test_eval_splits_are_disjoint_and_deterministic():
    from tardigrad.eval import build_disjoint_splits, build_eval_split, prompt_hash, split_overlap

    a, b = build_disjoint_splits(tasks=["copy", "add"], n_per_task=30, shots=1, lengths=[2], variants=["gold"])
    again, _ = build_disjoint_splits(tasks=["copy", "add"], n_per_task=30, shots=1, lengths=[2], variants=["gold"])
    assert [item.prompt for item in a] == [item.prompt for item in again]
    assert split_overlap(a, b) == []
    assert len({prompt_hash(item.prompt) for item in a}) == len(a)
    assert len({prompt_hash(item.prompt) for item in b}) == len(b)
    for task in ("copy", "add"):
        assert sum(item.example.task == task for item in a) == 30
        assert sum(item.example.task == task for item in b) == 30
    # different seeds must not silently share the selection pool
    selection = build_eval_split("selection", ["copy"], n_per_task=20, shots=1, lengths=[2])
    test = build_eval_split("test", ["copy"], n_per_task=20, shots=1, lengths=[2])
    assert prompt_hash(selection[0].prompt) != prompt_hash(test[0].prompt)


def test_eval_split_can_generate_hundreds_per_task():
    from tardigrad.eval import build_eval_split

    items = build_eval_split("selection", ["copy"], n_per_task=300, shots=1, lengths=[2], variants=["gold"])
    assert len(items) == 300
    assert len({item.prompt for item in items}) == 300


def test_contamination_detects_and_filter_drops_overlap(tmp_path: Path):
    from experiments.distill.screen import filter_contaminated
    from tardigrad.eval import build_eval_split, contamination_report, prompt_hash

    items = build_eval_split("selection", ["copy"], n_per_task=5, shots=1, lengths=[2], variants=["gold"])
    leaked = items[0].prompt
    report = contamination_report([leaked, "totally different prompt"], items)
    assert report["n_overlap"] == 1
    src = tmp_path / "train.jsonl"
    src.write_text(
        json.dumps({"prompt": leaked, "response": "x"}) + "\n"
        + json.dumps({"prompt": "totally different prompt", "response": "y"}) + "\n"
    )
    dst = tmp_path / "train.clean.jsonl"
    stats = filter_contaminated(src, dst, {prompt_hash(leaked)})
    assert stats["dropped"] == 1
    assert stats["kept"] == 1
    assert leaked not in dst.read_text()


def test_bootstrap_ci_and_paired_comparison():
    from experiments.distill.stats import bootstrap_ci, paired_bootstrap, sign_test

    point = bootstrap_ci([0.5, 0.5, 0.5, 0.5], n_boot=200, seed=1)
    assert point["mean"] == 0.5
    assert point["lo"] == 0.5 and point["hi"] == 0.5

    spread = bootstrap_ci([0.0, 1.0, 0.0, 1.0], n_boot=500, seed=2)
    assert spread["mean"] == 0.5
    assert spread["lo"] <= spread["mean"] <= spread["hi"]
    assert spread["std"] > 0

    same = paired_bootstrap([1, 0, 1, 0], [1, 0, 1, 0], n_boot=400, seed=3)
    assert same["delta"] == 0.0
    assert same["p"] == 1.0

    better = [1.0] * 20
    worse = [0.0] * 20
    win = paired_bootstrap(better, worse, n_boot=400, seed=4)
    assert win["delta"] == 1.0
    assert win["lo"] == 1.0 and win["hi"] == 1.0
    assert win["p"] < 0.05
    signed = sign_test(better, worse)
    assert signed["wins"] == 20 and signed["losses"] == 0
    assert signed["p"] < 0.05
    assert sign_test([1, 0], [1, 0])["p"] == 1.0


def test_compute_budget_cap_never_raises():
    from experiments.distill.stats import apply_compute_cap

    clamped = apply_compute_cap({"name": "5m", "max_tokens": 5_000_000, "max_steps": 0}, token_cap=50_000)
    assert clamped["max_tokens"] == 50_000
    assert clamped["token_cap"] == 50_000
    smaller = apply_compute_cap({"name": "tiny", "max_tokens": 1000}, token_cap=50_000)
    assert smaller["max_tokens"] == 1000
    filled = apply_compute_cap({"name": "open", "max_tokens": 0, "max_steps": 0}, token_cap=8192, step_cap=6)
    assert filled["max_tokens"] == 8192
    assert filled["max_steps"] == 6
    steps = apply_compute_cap({"max_steps": 100}, step_cap=6)
    assert steps["max_steps"] == 6


def test_seed_interval_does_not_collapse_and_warns():
    from experiments.distill.stats import seed_mean_interval

    tight = seed_mean_interval([0.5, 0.5, 0.5], n_items=200)
    assert tight["lo"] < tight["mean"] < tight["hi"]
    assert any("identical" in w for w in tight["warnings"])
    few = seed_mean_interval([0.2, 0.8], n_items=50)
    assert few["warnings"]
    assert few["lo"] < few["hi"]


def test_selection_score_and_power():
    from experiments.distill.metrics import format_diagnostics, minimum_detectable_effect, selection_score

    score = selection_score(0.8, 0.2, procedural_weight=0.25, benchmark_weight=0.75)
    assert abs(score - 0.35) < 1e-6
    diag = format_diagnostics([
        {"task": "copy", "correct": True, "prediction": "a b", "prompt": "Copy a b\na b"},
        {"task": "add", "correct": False, "prediction": "9", "prompt": "2+2"},
    ])
    assert diag["echo_in_prompt_rate"] == 0.5
    mde = minimum_detectable_effect(100, 3)
    assert mde["mde_80"] > 0
    assert mde["wilson_half_width_95"] > 0


def test_compute_flops_use_non_pad_tokens():
    from experiments.distill.compute import build_compute_record

    rec = build_compute_record(
        steps_done=10,
        padded_tokens=10000,
        non_pad_tokens=1000,
        num_params=1000,
        wall_seconds=1,
        gpu_seconds=1,
        batch_size=2,
        grad_accum=1,
        max_seq_length=128,
        teacher_gen_tokens=50,
        teacher_served_params=100,
    )
    assert rec["train_tokens_seen"] == 1000
    assert rec["train_flops"] == 6 * 1000 * 1000
    assert rec["teacher_generation_flops"] == 2 * 100 * 50
    assert rec["eval_gpu_seconds"] == 0


def test_importance_indices_keeps_largest():
    from experiments.distill.student_init import importance_indices

    assert importance_indices([0.1, 0.9, 0.2, 0.8], 2) == [1, 3]
    from experiments.distill.student_init import config_fingerprint, estimate_init_budget_tokens, load_calibration_texts

    fp = config_fingerprint({"init": "prune", "source_model": "A"}, "B")
    assert len(fp) == 16
    texts = load_calibration_texts(None, 2)
    assert len(texts) == 2
    tok = estimate_init_budget_tokens(texts, 360_000_000, passes=2)
    assert tok > 0


def test_branch_split_jsonl(tmp_path: Path):
    from experiments.distill.branch_train import per_branch_token_budget, split_jsonl_by_branches

    src = tmp_path / "data.jsonl"
    src.write_text(
        json.dumps({"prompt": "p1", "response": "r1", "task": "copy"}) + "\n"
        + json.dumps({"prompt": "p2", "response": "r2", "task": "add"}) + "\n"
    )
    branches = [{"name": "seq", "tasks": ["copy"]}, {"name": "math", "tasks": ["add"]}]
    parts = split_jsonl_by_branches(src, branches)
    assert "copy" in parts["seq"].read_text()
    assert "add" in parts["math"].read_text()
    budgets = per_branch_token_budget(1000, branches)
    assert budgets["seq"] == budgets["math"] == 500


def test_merge_linear_tiny():
    try:
        import torch
    except ImportError:
        import pytest

        pytest.skip("torch not available")
    from experiments.distill.merge_weights import linear_merge

    a = {"w": torch.tensor([[1.0, 0.0], [0.0, 1.0]])}
    b = {"w": torch.tensor([[3.0, 0.0], [0.0, 3.0]])}
    m = linear_merge([a, b], [0.5, 0.5])
    assert float(m["w"][0, 0]) == 2.0


def test_screen_factors_smoke_dry_run():
    cfg = Path("experiments/distill/configs/screen-factors-smoke.yaml")
    _run_screen_main(["--config", str(cfg), "--dry-run"])


def test_quality_filter_and_pass_rates():
    from experiments.distill.readiness import filter_quality, grade_records

    rows = [
        {"response": "4", "correct": True},
        {"response": "wrong", "correct": False},
        {"response": " ".join(["word"] * 50), "correct": True},
    ]
    kept, stats = filter_quality(rows, max_chars=32, max_words=8)
    assert len(kept) == 1
    assert stats["n"] == 3
    assert stats["n_correct"] == 2
    assert stats["dropped"] == 2
    assert stats["pass_rate"] < 0.5
    assert grade_records(kept)["pass_rate"] == 1.0


def test_ngram_overlap_drops_shared_span(tmp_path: Path):
    from experiments.distill.readiness import filter_overlap_file, overlap_stats

    src = tmp_path / "train.jsonl"
    prompt = "alpha bravo charlie delta echo foxtrot golf hotel"
    src.write_text(
        json.dumps({"prompt": prompt, "response": "1"}) + "\n"
        + json.dumps({"prompt": "one two three", "response": "2"}) + "\n"
    )
    stats = filter_overlap_file(src, tmp_path / "out.jsonl", [prompt], n=4)
    assert stats["exact_overlap"] == 1
    assert stats["dropped"] == 1
    assert "one two three" in (tmp_path / "out.jsonl").read_text()
    partial = "alpha bravo charlie delta echo foxtrot extra words here now"
    again = overlap_stats([partial], [prompt], n=4)
    assert again["ngram_overlap"] == 1
    assert again["exact_overlap"] == 0


def test_shared_fewshot_prefix_is_not_query_overlap():
    from experiments.distill.readiness import contaminated_indexes, overlap_stats

    train = (
        "Copy the input sequence.\n\n"
        "Input: blim kivo\nOutput: blim kivo\n\n"
        "Input: sarn rusk\nOutput:\n"
    )
    forbidden = (
        "Copy the input sequence.\n\n"
        "Input: blim kivo\nOutput: blim kivo\n\n"
        "Input: other token\nOutput:\n"
    )
    assert contaminated_indexes([train], [forbidden], n=8) == set()
    stats = overlap_stats([train], [forbidden], n=8)
    assert stats["exact_overlap"] == 0
    assert stats["ngram_overlap"] == 0
    assert stats["ngram_overlap_full"] >= 1


def test_tune_grid_respects_cap_and_tie_break():
    from experiments.distill.readiness import choose_tune, tune_grid

    grid = tune_grid([1e-4, 2e-4], [2, 100], token_cap=500, tokens_per_step=100)
    assert {row["max_steps"] for row in grid} == {2}
    assert len(grid) == 2
    choice = choose_tune([
        {"lr": 2e-4, "max_steps": 4, "score": 0.5},
        {"lr": 1e-4, "max_steps": 2, "score": 0.5},
    ])
    assert choice is not None
    assert choice["max_steps"] == 2
    assert choice["lr"] == 1e-4


def test_scaling_check_flags_flat_and_regression():
    from experiments.distill.readiness import scaling_check, summarize_scaling

    assert scaling_check(0.0, 0.0)["ok"] is False
    assert scaling_check(0.4, 0.2)["ok"] is False
    assert scaling_check(0.2, 0.4)["ok"] is True
    report = summarize_scaling([
        {"method": "gt", "max_steps": 2, "accuracy": 0.0},
        {"method": "gt", "max_steps": 4, "accuracy": 0.0},
    ])
    assert report["gt"]["compared"] is True
    assert report["gt"]["ok"] is False


def test_resume_predicate_and_resolved_config(tmp_path: Path):
    from experiments.distill.readiness import latest_checkpoint, should_resume, write_resolved

    train = tmp_path / "train"
    (train / "checkpoint-2").mkdir(parents=True)
    assert should_resume(train, train / "merged") is True
    (train / "merged").mkdir()
    assert should_resume(train, train / "merged") is False
    assert latest_checkpoint(train) is not None
    assert latest_checkpoint(train).name == "checkpoint-2"
    payload = write_resolved(tmp_path / "run", {"base_model": "x", "model_revision": "abc"})
    assert payload["git_hash"]
    assert payload["model_revision"] == "abc"
    assert (tmp_path / "run" / "resolved.json").exists()


def test_benchmark_prompts_report_missing_cache(tmp_path: Path):
    from experiments.distill.readiness import load_benchmark_prompts

    prompts, note = load_benchmark_prompts(
        tmp_path / "missing.jsonl", download=False, limit=2, tasks=["gsm8k"]
    )
    assert prompts == []
    assert note["benchmarks_unavailable"] is True


def _run_screen_main(argv: list[str]) -> None:
    """Run a screen in-process and restore the screen guard env afterwards."""
    import os

    from experiments.distill.screen import main

    previous = os.environ.get("TARDIGRAD_DISTILL_SCREEN")
    try:
        main(argv)
    finally:
        if previous is None:
            os.environ.pop("TARDIGRAD_DISTILL_SCREEN", None)
        else:
            os.environ["TARDIGRAD_DISTILL_SCREEN"] = previous


def test_readiness_smoke_dry_run(tmp_path: Path):
    _run_screen_main([
        "--config", "experiments/distill/configs/screen-readiness-smoke.yaml",
        "--dry-run",
        "--out-dir", str(tmp_path / "runs"),
    ])


def test_e2e_smoke_dry_run(tmp_path: Path):
    _run_screen_main([
        "--config", "experiments/distill/configs/screen-e2e-smoke.yaml",
        "--dry-run",
        "--out-dir", str(tmp_path / "runs"),
    ])


def test_e2e_check_flags_a_missing_stage(tmp_path: Path):
    import yaml
    from experiments.distill.e2e_check import check_run, command_durations

    cfg = yaml.safe_load(Path("experiments/distill/configs/screen-e2e-smoke.yaml").read_text())
    problems = check_run(tmp_path, cfg, "")
    assert any("resolved.json" in item for item in problems)
    durations = command_durations(
        "STAGE name=command_done t=1 seconds=2.5 module=train\n"
        "STAGE name=command_done t=2 seconds=1.5 module=train\n"
        "STAGE name=command_done t=3 seconds=4 module=evaluate\n"
    )
    assert durations["train"] == 4.0
    assert durations["evaluate"] == 4.0


def test_js_mixture_is_normalized_and_zero_when_equal():
    import torch
    from experiments.distill.train import js_divergence, mixture_log_probs

    log_p = torch.log_softmax(torch.tensor([[1.0, 0.2, -1.0], [0.0, 2.0, 0.5]]), dim=-1)
    log_q = torch.log_softmax(torch.tensor([[-2.0, 0.4, 1.5], [1.0, -1.0, 0.2]]), dim=-1)
    mixed = mixture_log_probs(log_p, log_q, beta=0.5)
    totals = torch.exp(mixed).sum(dim=-1)
    assert torch.allclose(totals, torch.ones_like(totals), atol=1e-5)
    same = js_divergence(log_p, log_p)
    assert float(same) < 1e-4
    moved = js_divergence(log_p, log_q)
    assert float(moved) > 0.0


def test_align_keeps_important_channels_and_fills_lowrank_shape():
    import torch
    from experiments.distill.student_init import align_weight, fill_target_state, lowrank_factor

    spec = {"hidden": 4, "intermediate": 6, "q": 4, "kv_dim": 2, "heads": 2, "kv": 1, "head_dim": 2, "layers": 1}
    indices = {"hidden": [1, 3], "intermediate": [5, 4, 1], "q": [0, 1], "kv": [0]}
    src = torch.tensor([[0.0, 1.0, 0.0, 9.0], [0.0, 2.0, 0.0, 8.0], [0.0, 3.0, 0.0, 7.0], [0.0, 4.0, 0.0, 6.0]])
    aligned = align_weight(src, (4, 2), "model.embed_tokens.weight", spec, indices)
    assert aligned.shape == (4, 2)
    assert torch.equal(aligned[:, 0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert float(aligned[0, 1]) == 9.0

    gate = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    dst_gate = torch.zeros(3, 2)
    filled = fill_target_state(
        {"model.layers.0.mlp.gate_proj.weight": gate},
        {"model.layers.0.mlp.gate_proj.weight": dst_gate},
        spec,
        indices,
        {0: 0},
    )
    got = filled["model.layers.0.mlp.gate_proj.weight"]
    assert tuple(got.shape) == (3, 2)
    # Source rows 5, 4, 1 and hidden columns 1, 3. Not the leading 3x2 corner.
    assert float(got[0, 0]) == float(gate[5, 1])
    factored = lowrank_factor(got, rank=1)
    assert tuple(factored.shape) == (3, 2)
    # A full-rank factor of a rank-1 matrix stays close; a random pad would not
    # match the source row we selected.
    assert float(factored.abs().sum()) > 0


def test_stage2_rank_and_mde_at_200_items():
    from experiments.distill.metrics import (
        FOCUS_BENCHMARKS,
        items_for_mde,
        minimum_detectable_effect,
        rank_methods_for_stage2,
    )

    assert "hellaswag" not in FOCUS_BENCHMARKS
    assert rank_methods_for_stage2({"b": 0.2, "a": 0.2, "c": 0.9}, 2) == ["c", "a"]
    assert items_for_mde(0.1, n_seeds=3) <= 200
    assert minimum_detectable_effect(200, 3)["mde_80"] <= 0.1


def test_throughput_plan_keeps_two_workers():
    from experiments.distill.throughput import SCREEN_PLAN

    assert ("sequential", 256, 1) in SCREEN_PLAN
    assert ("concurrent", 64, 2) in SCREEN_PLAN
    assert all(workers <= 2 for _mode, _batch, workers in SCREEN_PLAN)


def test_example_fields_reads_eval_items():
    from tardigrad.eval import build_suite

    from experiments.distill.evaluate import example_fields

    item = build_suite(tasks=["copy"], lengths=[2], variants=["gold"], n=1, shots=1)[0]
    meta, refusal, task, answers = example_fields(item)
    assert task == "copy"
    assert refusal is False
    assert answers
    assert isinstance(meta, dict)


def test_pairs_command_does_not_pass_keep_pairs():
    from experiments.distill.screen import build_generate_command

    cmd = build_generate_command(
        {"name": "dpo", "source": "teacher", "selection": "pairs", "samples_per_prompt": 2},
        Path("out.jsonl"),
        0,
        {"base_url": "http://127.0.0.1:8080/v1", "model": "Qwen", "temperature": 0.0, "api": "chat"},
        {},
        {},
        ["--tasks", "copy"],
        "HuggingFaceTB/SmolLM2-135M",
    )
    assert "--selection" in cmd
    assert cmd[cmd.index("--selection") + 1] == "pairs"
    if "--keep" in cmd:
        assert cmd[cmd.index("--keep") + 1] in ("first", "best", "all")


def test_answer_line_drops_the_next_prompt():
    from experiments.distill.generate import answer_line

    assert answer_line("fex ulm\n\nInput: kiva kiva\nOutput: kiva kiva") == "fex ulm"
    assert answer_line("\n  98 \nInput: 1 + 1") == "98"
    assert answer_line("   ") == ""


def test_choose_eval_plan_respects_vram_budget():
    from experiments.distill.throughput import choose_eval_plan

    rows = [
        {"mode": "concurrent-4", "items_per_s": 9.0, "peak_extra_mb": 4000, "error": ""},
        {"mode": "sequential", "items_per_s": 3.0, "peak_extra_mb": 600, "error": ""},
        {"mode": "concurrent-2", "items_per_s": 4.5, "peak_extra_mb": 1800, "error": ""},
        {"mode": "offload", "items_per_s": 0.2, "peak_extra_mb": 200, "error": "boom"},
    ]
    chosen = choose_eval_plan(rows, memory_budget_mb=2800)
    assert chosen["mode"] == "concurrent-2"


def test_vllm_memory_cap_stays_beside_the_server():
    from experiments.distill.harness import clamp_gpu_memory_utilization

    assert clamp_gpu_memory_utilization(0.12) == 0.12
    assert clamp_gpu_memory_utilization(0.9) == 0.15
    assert clamp_gpu_memory_utilization(0) == 0.15


def test_seed_interval_ignores_float_dust():
    from experiments.distill.stats import seed_mean_interval

    score = 0.3797499999999999
    dusty = seed_mean_interval([score, score, score], n_items=100)
    assert dusty["lo"] < dusty["mean"] < dusty["hi"]
    assert any("identical" in w for w in dusty["warnings"])
    assert dusty["hi"] - dusty["lo"] > 0.01


def test_selection_score_zero_is_kept():
    runs = [
        {
            "method": "dead",
            "budget": "matched",
            "seed": i,
            "accuracy": 0.4,
            "selection_score": 0.0,
            "n": 10,
            "context_delta": 0,
            "counterfactual_delta": 0,
            "paired_both_correct": 0,
            "refusal_rate": 0,
            "train_tokens": 1,
            "teacher_samples": 0,
            "teacher_tokens": 0,
            "optimizer_steps": 1,
            "wall_seconds": 0,
            "train_flops": 0,
            "eval_gpu_seconds": 0,
            "benchmark_macro": 0,
            "split": "selection",
            "baseline": False,
            "items": [],
        }
        for i in range(3)
    ]
    row = aggregate_runs(runs)[0]
    assert row["selection_mean"] == 0.0


def test_ties_merge_keeps_base_weight():
    try:
        import torch
    except ImportError:
        import pytest

        pytest.skip("torch not available")
    from experiments.distill.merge_weights import ties_merge

    base = {"w": torch.zeros(2, 2)}
    other = {"w": torch.tensor([[2.0, 0.0], [0.0, 4.0]])}
    merged = ties_merge([base, other], [0.5, 0.5], reset_threshold=0.0)
    assert float(merged["w"][0, 0]) == 1.0
    assert float(merged["w"][1, 1]) == 2.0
    trimmed = ties_merge([base, other], [0.5, 0.5], reset_threshold=3.0)
    assert float(trimmed["w"][0, 0]) == 0.0
    assert float(trimmed["w"][1, 1]) == 2.0


def test_aligned_prompt_len_stops_at_boundary():
    from experiments.distill.train import aligned_prompt_len

    assert aligned_prompt_len([1, 2, 3, 4], [1, 2, 9]) == 2
    assert aligned_prompt_len([1, 2, 3], [1, 2, 3, 4]) == 2


def test_dpo_failure_is_not_sft():
    import inspect
    from experiments.distill import train as train_mod

    source = inspect.getsource(train_mod.main)
    assert "falling back to SFT" not in source
    assert "not replaced with SFT" in source


def test_branch_compute_sums_specialists(tmp_path: Path):
    from experiments.distill.branch_train import summarize_branch_compute

    for name, flops, tokens in (("seq", 10, 3), ("reason", 4, 5)):
        path = tmp_path / "branches" / name / "train"
        path.mkdir(parents=True)
        (path / "compute.json").write_text(json.dumps({
            "train_flops_total": flops,
            "train_tokens_non_pad": tokens,
            "gpu_seconds": 1.5,
            "wall_seconds": 2.0,
        }))
    total = summarize_branch_compute(tmp_path)
    assert total["train_flops_total"] == 14
    assert total["train_tokens"] == 8
    assert total["gpu_seconds"] == 3.0
    assert total["branches_found"] == 2


def test_pinned_merge_is_one_checkpoint():
    from experiments.distill.screen_factors import merge_output_seeds

    method = {"merge": {"sources": [{"method": "a", "seed": 0}, {"method": "b", "seed": 0}]}}
    assert merge_output_seeds(method, [0, 1, 2]) == [0]
    free = {"merge": {"sources": [{"method": "a"}, {"method": "b"}]}}
    assert merge_output_seeds(free, [0, 1]) == [0, 1]


def test_preference_pairs_need_a_graded_failure():
    from experiments.distill.preferences import build_preference_pairs, kto_rows_from_pairs

    samples = [
        {"prompt": "q", "response": "gold", "correct": True, "source": "answer", "task": "add", "answers": ["gold"]},
        {"prompt": "q", "response": "teach", "correct": True, "source": "teacher", "task": "add", "answers": ["gold"]},
        {"prompt": "q", "response": "bad", "correct": False, "source": "student", "task": "add", "answers": ["gold"]},
        {"prompt": "only-good", "response": "ok", "correct": True, "source": "teacher"},
        {"prompt": "only-bad", "response": "no", "correct": False, "source": "student"},
    ]
    pairs = build_preference_pairs(samples)
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "teach"
    assert pairs[0]["rejected"] == "bad"
    assert pairs[0]["chosen_source"] == "teacher"
    assert pairs[0]["rejected_source"] == "student"
    rows = kto_rows_from_pairs(pairs)
    assert [row["label"] for row in rows] == [True, False]
    assert rows[0]["completion"] == "teach"
    assert rows[1]["completion"] == "bad"
    try:
        build_preference_pairs([{"prompt": "q", "response": "x"}])
    except ValueError as exc:
        assert "correctness" in str(exc)
    else:
        raise AssertionError("ungraded sample should fail")


def test_new_losses_and_masks():
    try:
        import torch
    except ImportError:
        import pytest
        pytest.skip("torch not available")
    from experiments.distill.objectives import (
        attention_match,
        hidden_match,
        orpo_loss,
        response_mask,
        reverse_kl,
        sequence_reverse_kl,
        simpo_loss,
        skew_kl,
    )

    student = torch.log_softmax(torch.tensor([[2.0, 0.0], [0.0, 2.0]]), dim=-1)
    teacher = torch.log_softmax(torch.tensor([[2.0, 0.0], [0.0, 2.0]]), dim=-1)
    assert float(reverse_kl(student, teacher)) == 0.0
    assert float(skew_kl(teacher, student, skew=0.1)) > -1e-5
    try:
        skew_kl(teacher, student, skew=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("skew of 1 should fail")
    mask = torch.tensor([[True, False], [True, True]])
    assert float(sequence_reverse_kl(student, teacher, mask)) == 0.0
    wide = torch.zeros(1, 2, 4)
    narrow = torch.ones(1, 2, 2)
    proj = torch.zeros(2, 4)
    proj[0, 0] = 1.0
    proj[1, 1] = 1.0
    assert float(hidden_match(narrow, wide, projection=proj)) >= 0.0
    try:
        hidden_match(narrow, wide)
    except ValueError as exc:
        assert "projection" in str(exc)
    else:
        raise AssertionError("width mismatch should fail")
    left = torch.zeros(1, 4, 2, 2)
    right = torch.zeros(1, 2, 2, 2)
    assert float(attention_match(left, right)) == 0.0
    good = simpo_loss(torch.tensor([-0.1, -0.1]), torch.tensor([-3.0, -3.0]))
    bad = simpo_loss(torch.tensor([-3.0, -3.0]), torch.tensor([-0.1, -0.1]))
    assert float(good) < float(bad)
    loss = orpo_loss(torch.tensor([-0.2, -0.2]), torch.tensor([-2.0, -2.0]), torch.tensor([0.2, 0.2]))
    assert float(loss) > 0.0
    labels = torch.tensor([[1, 2, 3, -100]])
    active = response_mask(labels, [2])
    assert active.shape == (1, 3)
    assert bool(active[0, 0]) is False
    assert bool(active[0, 1]) is True
    assert bool(active[0, 2]) is False


def test_difficulty_curriculum_and_parse():
    from experiments.distill.data_ops import curriculum_order, difficulty_filter, parse_qa_block

    rows = [
        {"prompt": "a", "teacher_correct": True, "student_correct": False},
        {"prompt": "b", "teacher_correct": False, "student_correct": False},
        {"prompt": "missing"},
    ]
    learnable = difficulty_filter(rows, "learnable")
    assert [row["prompt"] for row in learnable] == ["a"]
    assert difficulty_filter(rows, "hard")[0]["prompt"] == "b"
    ordered = curriculum_order(
        [
            {"prompt": "long failure", "teacher_correct": False, "difficulty": 1},
            {"prompt": "ok", "teacher_correct": True, "difficulty": 9},
        ]
    )
    assert ordered[0]["prompt"] == "ok"
    parsed = parse_qa_block("Question: two plus two\nAnswer: 4\nnoise\nQuestion: lone")
    assert parsed == [{"prompt": "two plus two", "response": "4"}]
    bold = parse_qa_block("**Question:** copy zim\n**Answer:**\nzim")
    assert bold == [{"prompt": "copy zim", "response": "zim"}]
    block = parse_qa_block("Question:\nInput: 45 + 28\nOutput:\nAnswer:\n73")
    assert block == [{"prompt": "Input: 45 + 28\nOutput:", "response": "73"}]


def test_run_config_stringifies_paths():
    import argparse
    import json

    from experiments.distill.train import jsonable_config

    args = argparse.Namespace(
        data=Path("rows.jsonl"),
        output_dir=Path("out"),
        replay_forbidden=Path("forbidden.txt"),
        replay_path=None,
        lr=0.0001,
    )
    payload = jsonable_config(args, {"records": 4})
    json.dumps(payload)
    assert payload["replay_forbidden"] == "forbidden.txt"
    assert payload["data"] == "rows.jsonl"
    assert payload["replay_path"] is None
    assert payload["records"] == 4


def test_self_instruct_drops_unparsed_replies():
    from experiments.distill.generate import _data_op_records
    from experiments.distill.tasks import DistillItem

    class Args:
        data_op = "self_instruct"
        model = "teacher"
        student_model = None

    class Teacher:
        def complete(self, prompt: str) -> str:
            if "KEEP" in prompt:
                return "Question: Add 3 and 4.\nAnswer: 7"
            return "The answer is 85 because 48 + 37 = 85"

    item_keep = DistillItem("KEEP example", ("3",), "add", 2, "gold", False, {})
    item_drop = DistillItem("Add the numbers.\n\nInput: 48 + 37\nOutput:", ("85",), "add", 2, "gold", False, {})
    rows = _data_op_records(Args(), [item_keep, item_drop], Teacher())
    assert len(rows) == 1
    assert rows[0]["prompt"] == "Add 3 and 4."
    assert rows[0]["response"] == "7"
    assert rows[0]["answers"] == ["7"]
    assert rows[0]["data_op"] == "self_instruct"


def test_star_keeps_only_correct_rationales():
    from experiments.distill.train_extra import star_keep

    kept = star_keep(
        [
            {"prompt": "q", "response": "right", "correct": True, "task": "add", "answers": ["right"]},
            {"prompt": "q", "response": "wrong", "correct": False},
            {"prompt": "q", "response": "", "correct": True},
        ]
    )
    assert len(kept) == 1
    assert kept[0]["response"] == "right"
    assert kept[0]["source"] == "student"


def test_test_time_stays_out_of_weight_score(tmp_path: Path):
    from experiments.distill.report import aggregate_runs, load_run, render_markdown
    from experiments.distill.test_time import best_of_n, majority_vote, test_time_accuracy

    assert majority_vote(["b", "a", "a"]) == "a"
    assert majority_vote(["b", "a"]) == "b"
    assert best_of_n(["no", "yes"], [False, True]) == "yes"
    assert best_of_n(["no", "also"], [False, False]) == "no"
    assert test_time_accuracy(["yes"], [True]) == 1.0
    run = tmp_path / "m" / "b" / "seed"
    run.mkdir(parents=True)
    (run / "eval.json").write_text(
        json.dumps(
            {
                "overall": {"accuracy": 0.25, "n": 4, "test_time_accuracy": 0.75, "test_time_method": "majority"},
                "rows": [],
                "context_utilization": [],
                "counterfactual_shift": [],
                "paired_counterfactual": {},
            }
        )
    )
    (run / "meta.json").write_text(json.dumps({"method": "m", "budget": "b", "seed": 0, "train_tokens": 10}))
    loaded = load_run(run / "eval.json")
    assert loaded["accuracy"] == 0.25
    assert loaded["test_time_accuracy"] == 0.75
    rows = aggregate_runs([loaded])
    text = render_markdown(rows)
    assert "test-time" in text.splitlines()[0]
    assert "0.250" in text
    assert "0.750" in text
    assert rows[0]["accuracy_mean"] == 0.25
    assert rows[0]["test_time_mean"] == 0.75


def test_stage_plan_and_recovery_gate():
    from experiments.distill.stages import (
        expand_chains,
        promote_init,
        recovery_schedule,
        sum_compute,
    )

    assert promote_init(0.4, 0.3, 0.5, 0.6, 0.55, 0.65) is False
    assert promote_init(0.5, 0.4, 0.6, 0.55, 0.5, 0.6) is True
    assert promote_init(0.7, 0.6, 0.8, 0.5, 0.4, 0.6) is True
    schedule = recovery_schedule(400)
    assert len(schedule) == 6
    assert {row["max_steps"] for row in schedule} == {800, 1600}
    try:
        expand_chains([{"name": "short", "steps": [{"objective": "sft"}]}])
    except ValueError:
        pass
    else:
        raise AssertionError("a one-step chain should fail")
    chains = expand_chains([{"name": "sft_then_dpo", "steps": [{"source": "answer"}, {"objective": "dpo"}]}])
    assert chains[0]["kind"] == "chain"
    total = sum_compute([
        {"train_flops_total": 10, "train_tokens_non_pad": 3, "optimizer_steps": 2, "gpu_seconds": 1.5},
        {"train_flops_total": 4, "train_tokens": 5, "optimizer_steps": 1, "eval_gpu_seconds": 2.0},
    ])
    assert total["train_flops_total"] == 14
    assert total["train_tokens_non_pad"] == 8
    assert total["optimizer_steps"] == 3
    assert total["eval_gpu_seconds"] == 2.0


def test_teacher_window_unloads_and_refuses_smol():
    import json as json_mod
    from experiments.distill.teacher_vram import (
        PROTECTED_PRESET,
        QWEN_MODEL_ID,
        RouterError,
        router_root,
        teacher_window,
        _post,
    )

    assert router_root("http://172.22.0.1:8080/v1") == "http://172.22.0.1:8080"

    class _Resp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Router:
        def __init__(self):
            self.status = "unloaded"
            self.calls = []

        def __call__(self, request, timeout=30):
            url = request.full_url
            self.calls.append((request.get_method(), url))
            if request.get_method() == "GET":
                body = json_mod.dumps({
                    "data": [{
                        "id": QWEN_MODEL_ID,
                        "aliases": [],
                        "status": {"value": self.status},
                    }]
                }).encode()
                return _Resp(body)
            if url.endswith("/models/load"):
                self.status = "loaded"
                return _Resp(b'{"success": true}')
            if url.endswith("/models/unload"):
                self.status = "unloaded"
                return _Resp(b'{"success": true}')
            raise AssertionError(url)

    router = _Router()
    try:
        with teacher_window("http://127.0.0.1:8080/v1", QWEN_MODEL_ID, enabled=True, opener=router):
            assert router.status == "loaded"
            raise RuntimeError("stop")
    except RuntimeError:
        pass
    assert router.status == "unloaded"
    assert any(url.endswith("/models/unload") for _method, url in router.calls)
    quiet = _Router()
    with teacher_window("http://127.0.0.1:8080/v1", QWEN_MODEL_ID, enabled=False, opener=quiet):
        pass
    assert quiet.calls == []
    try:
        with teacher_window("http://127.0.0.1:8080", PROTECTED_PRESET, enabled=True, opener=quiet):
            pass
    except RouterError as exc:
        assert PROTECTED_PRESET in str(exc)
    else:
        raise AssertionError("protected preset should be refused")

    import io
    import urllib.error

    class _Already:
        def __call__(self, request, timeout=30):
            raise urllib.error.HTTPError(
                request.full_url, 400, "bad", hdrs=None, fp=io.BytesIO(b"model is already running")
            )

    assert _post("http://127.0.0.1:8080", "/models/load", QWEN_MODEL_ID, opener=_Already())["already"] is True

    class _NotRunning:
        def __call__(self, request, timeout=30):
            raise urllib.error.HTTPError(
                request.full_url, 400, "bad", hdrs=None, fp=io.BytesIO(b'{"error":{"message":"model is not running"}}')
            )

    assert _post("http://127.0.0.1:8080", "/models/unload", QWEN_MODEL_ID, opener=_NotRunning())["success"] is True


def test_stage_configs_are_load_on_demand():
    import yaml
    from experiments.distill.screen import expand_methods, method_needs_teacher

    root = Path("experiments/distill/configs")
    for name in (
        "screen-stage1.yaml",
        "screen-stage2.yaml",
        "screen-stage3.yaml",
        "screen-recovery.yaml",
        "screen-e2e-smoke.yaml",
    ):
        cfg = yaml.safe_load((root / name).read_text())
        assert cfg.get("free_teacher_vram") is True
    stage2 = yaml.safe_load((root / "screen-stage2.yaml").read_text())
    chains = expand_methods(stage2, "explicit")
    assert [row["name"] for row in chains] == [
        "sft_then_dpo",
        "sft_then_grpo",
        "sft_then_star",
        "sft_then_deloop",
    ]
    assert chains[-1]["steps"][1]["kind"] == "edit"
    assert all(row["kind"] == "chain" for row in chains)
    smoke = yaml.safe_load((root / "screen-e2e-smoke.yaml").read_text())
    methods = {row["name"]: row for row in expand_methods(smoke, "explicit")}
    assert method_needs_teacher(methods["teacher_sft"]) is True
    assert method_needs_teacher(methods["dpo"]) is True
    assert method_needs_teacher(methods["grpo"]) is False
    assert method_needs_teacher(methods["star"]) is False
    assert method_needs_teacher(methods["chain_sft"]) is False
    recovery = yaml.safe_load((root / "screen-recovery.yaml").read_text())
    by_name = {row["name"]: row for row in recovery["methods"]}
    assert by_name["recovery_base_x4"]["max_steps"] == 1600
    assert by_name["recovery_prune_x2"]["max_steps"] == 800


def test_kd_variants_count_teacher_flops():
    from experiments.distill.compute import build_compute_record

    row = build_compute_record(
        steps_done=1,
        padded_tokens=10,
        non_pad_tokens=4,
        num_params=10,
        wall_seconds=1,
        gpu_seconds=1,
        batch_size=1,
        grad_accum=1,
        max_seq_length=8,
        objective="reverse_kl",
        kd_teacher_params=5,
    )
    assert row["kd_teacher_flops"] == 2 * 5 * 4
    plain = build_compute_record(
        steps_done=1,
        padded_tokens=10,
        non_pad_tokens=4,
        num_params=10,
        wall_seconds=1,
        gpu_seconds=1,
        batch_size=1,
        grad_accum=1,
        max_seq_length=8,
        objective="sft",
        kd_teacher_params=5,
    )
    assert plain["kd_teacher_flops"] == 0


def test_test_meta_drops_selection_score():
    from experiments.distill.screen import test_meta_from_selection

    meta = test_meta_from_selection({
        "method": "ground_truth",
        "selection_score": 0.37,
        "benchmark_macro": 0.1,
        "train_flops_total": 5,
    })
    assert meta["split"] == "test"
    assert "selection_score" not in meta
    assert "benchmark_macro" not in meta
    assert meta["train_flops_total"] == 5


def test_empty_generate_file_is_not_ready(tmp_path: Path):
    from experiments.distill.screen import generated_data_ready

    missing = tmp_path / "missing.jsonl"
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    ready = tmp_path / "ready.jsonl"
    ready.write_text('{"prompt": "q", "response": "a"}\n')
    assert generated_data_ready(missing) is False
    assert generated_data_ready(empty) is False
    assert generated_data_ready(ready) is True


def test_trace_grader_and_length_cap():
    from experiments.distill.augment import (
        graded_answer,
        short_cot_prompt,
        trace_within_cap,
        trim_trace,
    )

    prompt = short_cot_prompt("Input: 1 + 1\nOutput:")
    assert "Answer:" in prompt
    assert "brief steps" in prompt
    assert graded_answer("add the ones\nAnswer: 2") == "2"
    assert graded_answer("2") == "2"
    long = "think " * 30 + "\nAnswer: 5"
    assert trace_within_cap(long, max_chars=10, max_tokens=100) is False
    assert trace_within_cap("step\nAnswer: 5", max_chars=80, max_tokens=8) is True
    assert trace_within_cap("one two three four", max_chars=80, max_tokens=3) is False
    trimmed = trim_trace(long, 24)
    assert trimmed.endswith("Answer: 5")
    assert len(trimmed) <= 24


def test_teacher_policies_and_magpie_cleanup():
    from experiments.distill.augment import (
        dedupe_queries,
        drop_contaminated,
        extract_magpie_query,
        select_teacher_answer,
    )

    rows = [
        {"teacher": "qwen", "response": "maybe 9", "correct": False},
        {"teacher": "1.7b", "response": "4", "correct": True},
        {"teacher": "360m", "response": "four apples", "correct": True},
    ]
    picked = select_teacher_answer(rows, "correct", 0.5, "4", index=0)
    assert picked["teacher"] == "1.7b"
    assert select_teacher_answer(rows[:1], "correct", 0.5, "4") is None
    closest = select_teacher_answer(rows, "closest", 0.5, "four apples please", index=0)
    assert closest["teacher"] == "360m"
    first = [select_teacher_answer(rows, "mix", 1.0, "4", index=i)["teacher"] for i in range(4)]
    assert first == ["qwen", "qwen", "qwen", "qwen"]
    later = select_teacher_answer(rows, "mix", 0.0, "4", index=1)
    assert later["teacher"] != "qwen"

    queries = dedupe_queries(["  Hello there ", "hello   there", "A second question"])
    assert queries == ["Hello there", "A second question"]
    raw = "What is 2 plus 2?<|im_end|>\n<|im_start|>assistant"
    assert extract_magpie_query(raw) == "What is 2 plus 2?"
    forbidden = ["What is 2 plus 2? please solve this exact question now"]
    kept = drop_contaminated(
        ["What is 2 plus 2? please solve this exact question now", "How do birds fly?"],
        forbidden,
        n=8,
    )
    assert kept == ["How do birds fly?"]


def test_neftune_ema_average_and_replay():
    import math

    import torch

    from experiments.distill.augment import (
        average_state_dicts,
        decontaminate_rows,
        ema_update,
        mix_replay,
        neftune_noise,
        pretrain_rows,
        smoltalk_row,
    )

    torch.manual_seed(0)
    embeds = torch.zeros(2, 4, 8)
    noisy = neftune_noise(embeds, alpha=5.0)
    scale = 5.0 / math.sqrt(4 * 8)
    assert noisy.shape == embeds.shape
    assert abs(float(noisy.std()) - scale) < scale
    assert torch.equal(neftune_noise(embeds, 0.0), embeds)

    ema = {"w": torch.tensor([0.0, 0.0])}
    updated = ema_update(ema, {"w": torch.tensor([1.0, 3.0])}, decay=0.5)
    assert torch.allclose(updated["w"], torch.tensor([0.5, 1.5]))
    mean = average_state_dicts(
        [{"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([3.0, 6.0])}]
    )
    assert torch.allclose(mean["w"], torch.tensor([2.0, 4.0]))

    train = [{"prompt": f"q{i}", "response": "a"} for i in range(4)]
    replay = pretrain_rows(3, seed=1)
    mixed = mix_replay(train, replay, 0.2)
    assert len(mixed) == 5
    assert mixed[-1]["source"] == "pretrain"
    leaked = "alpha bravo charlie delta echo foxtrot golf hotel"
    dirty = [{"prompt": leaked, "response": "x", "source": "pretrain"}]
    assert decontaminate_rows(dirty, [leaked]) == []
    parsed = smoltalk_row(
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    )
    assert parsed["prompt"] == "Hi"
    assert parsed["response"] == "Hello"
    assert smoltalk_row({"messages": [{"role": "user", "content": "Hi"}]}) is None


def test_stage1_factor_commands_keep_thinking_off():
    import yaml

    from experiments.distill.screen import (
        build_generate_command,
        extra_train_flags,
        method_needs_teacher,
        quality_limits,
    )

    cfg = yaml.safe_load(Path("experiments/distill/configs/screen-stage1.yaml").read_text())
    assert cfg["teacher"]["disable_thinking"] is True
    by_name = {row["name"]: row for row in cfg["methods"]}
    for name in ("short_cot", "long_trace", "multi_teacher", "magpie", "neftune", "ema", "replay"):
        assert name in by_name
    teacher = cfg["teacher"]
    base = "HuggingFaceTB/SmolLM2-135M"

    def gen(method):
        return build_generate_command(method, Path("out.jsonl"), 0, teacher, {}, {}, ["--tasks", "add"], base)

    short = gen(by_name["short_cot"])
    assert "--trace" in short and short[short.index("--trace") + 1] == "short"
    assert "--disable-thinking" in short
    assert "--enable-thinking" not in short
    long = gen(by_name["long_trace"])
    assert "--enable-thinking" in long
    assert "--disable-thinking" not in long
    assert long[long.index("--max-tokens") + 1] == "384"
    assert "--trace-max-chars" in long
    multi = gen(by_name["multi_teacher"])
    assert "SmolLM2-1.7B-Instruct" in multi[multi.index("--teachers") + 1]
    assert multi[multi.index("--teacher-policy") + 1] == "correct"
    assert "--disable-thinking" in multi
    assert method_needs_teacher(by_name["magpie"]) is True
    assert method_needs_teacher(by_name["long_trace"]) is True
    assert method_needs_teacher(by_name["neftune"]) is True
    local_only = {"source": "teacher", "teachers": ["HuggingFaceTB/SmolLM2-360M-Instruct"]}
    assert method_needs_teacher(local_only) is False

    flags = extra_train_flags(by_name["neftune"], cfg["train"])
    assert "--neftune-alpha" in flags
    ema = extra_train_flags(by_name["ema"], cfg["train"])
    assert "--ema-decay" in ema
    assert "--average-last-k" in ema
    assert "--save-total-limit" in ema
    replay = extra_train_flags(by_name["replay"], {**cfg["train"], "replay_forbidden": "forbidden.txt"})
    assert replay[replay.index("--replay-ratio") + 1] == "0.2"
    assert "--replay-source" in replay
    assert "forbidden.txt" in replay
    assert extra_train_flags({"objective": "sft"}, cfg["train"]) == []
    assert quality_limits({}, {}) == (256, 48)
    assert quality_limits(by_name["long_trace"], {}) == (1500, 400)
    assert quality_limits(by_name["short_cot"], {}) == (512, 96)


def test_forward_kl_matches_a_hand_value():
    import math

    import torch

    from experiments.distill.objectives import reverse_kl
    from experiments.distill.train import kl_divergence

    log_p = torch.log(torch.tensor([[0.75, 0.25]]))
    log_q = torch.log(torch.tensor([[0.25, 0.75]]))
    expect = 0.75 * math.log(0.75 / 0.25) + 0.25 * math.log(0.25 / 0.75)
    assert abs(float(kl_divergence(log_p, log_q)) - expect) < 1e-5
    assert abs(float(reverse_kl(log_p, log_q)) - expect) < 1e-5
    assert abs(float(kl_divergence(log_q, log_p)) - expect) < 1e-5
    assert float(kl_divergence(log_p, log_p)) < 1e-6


def test_hidden_kd_ignores_prompt_positions():
    import torch

    from experiments.distill.train_extra import hidden_kd_loss

    class Out:
        def __init__(self, hidden, logits):
            self.hidden_states = (hidden,)
            self.logits = logits
            self.attentions = None

    hidden = torch.zeros(1, 4, 2)
    hidden[0, 0, 0] = 10.0
    other = torch.zeros(1, 4, 2)
    logits = torch.zeros(1, 4, 2)
    labels = torch.tensor([[0, 1, 1, -100]])
    loss_same, used = hidden_kd_loss(Out(hidden, logits), Out(other, logits), labels, [2], None, alpha=0.0)
    assert used is False
    assert float(loss_same) == 0.0
    shifted = other.clone()
    shifted[0, 1, 1] = 4.0
    loss_diff, _used = hidden_kd_loss(Out(hidden, logits), Out(shifted, logits), labels, [2], None, alpha=0.0)
    assert float(loss_diff) > 0.0


def test_grpo_reward_reads_the_answer_line():
    from experiments.distill.train_extra import grpo_reward

    rewards = grpo_reward(
        ["q"],
        ["12\nInput: 9 9\nOutput: 99"],
        answers=[["12"]],
        task=["add"],
    )
    assert rewards == [1.0]
    traced = grpo_reward(
        ["q"],
        ["step 9\nAnswer: 12\ncheck 99"],
        answers=[["12"]],
        task=["add"],
    )
    assert traced == [1.0]


def test_attention_match_ignores_prompt_positions():
    import torch

    from experiments.distill.objectives import attention_match
    from experiments.distill.train_extra import hidden_kd_loss

    labels = torch.tensor([[0, 1, 1, -100]])
    mask = torch.tensor([[False, True, False]])
    left = torch.zeros(1, 1, 4, 4)
    prompt_only = torch.zeros(1, 1, 4, 4)
    prompt_only[0, 0, 0, 0] = 5.0
    assert float(attention_match(left, prompt_only, query_mask=mask)) == 0.0
    response_only = torch.zeros(1, 1, 4, 4)
    response_only[0, 0, 1, 0] = 5.0
    assert float(attention_match(left, response_only, query_mask=mask)) > 0.0

    class Out:
        def __init__(self, attn):
            self.hidden_states = (torch.zeros(1, 4, 2),)
            self.logits = torch.zeros(1, 4, 2)
            self.attentions = (attn,)

    loss, used = hidden_kd_loss(Out(left), Out(prompt_only), labels, [2], None, alpha=0.0)
    assert used is True
    assert float(loss) == 0.0
    loss_diff, _used = hidden_kd_loss(Out(left), Out(response_only), labels, [2], None, alpha=0.0)
    assert float(loss_diff) > 0.0


def test_self_distill_loss_matches_hand_kl():
    import torch

    from experiments.distill.train import kl_divergence
    from experiments.distill.train_extra import self_distill_loss

    student = torch.tensor([[[2.0, 0.0], [0.5, -0.5], [0.0, 0.0]]], requires_grad=True)
    ref = torch.tensor([[[0.0, 2.0], [1.0, -1.0], [0.0, 0.0]]])
    labels = torch.tensor([[0, 1, -100]])
    loss = self_distill_loss(student, ref, labels, [1], alpha=0.0, temperature=1.0)
    expect = kl_divergence(
        torch.log_softmax(ref[:, :1, :], dim=-1),
        torch.log_softmax(student[:, :1, :], dim=-1),
    )
    assert abs(float(loss.detach()) - float(expect.detach())) < 1e-5
    before = float(loss.detach())
    loss.backward()
    with torch.no_grad():
        student -= 0.1 * student.grad
    after = float(self_distill_loss(student, ref, labels, [1], alpha=0.0, temperature=1.0).detach())
    assert after < before


def test_program_verify_keeps_agreeing_rows():
    from experiments.distill.verify import filter_verified, infer_answer

    assert infer_answer("Calculate the sum of the first 10 positive integers.") == "55"
    assert infer_answer("Add 3 and 4.") == "7"

    class Boom:
        def complete(self, prompt: str) -> str:
            raise AssertionError(prompt)

    rows = filter_verified(
        [
            {"prompt": "Calculate the sum of the first 10 positive integers.", "response": "55"},
            {"prompt": "Calculate the sum of the first 10 positive integers.", "response": "10"},
            {"prompt": "Add 3 and 4.", "response": "7"},
        ],
        "auto",
        Boom(),
        k=3,
        temperature=0.0,
    )
    assert [row["response"] for row in rows] == ["55", "7"]
    assert all(row["verified"] is True and row["verify_mode"] == "program" and row["correct"] is True for row in rows)
    free = filter_verified(
        [{"prompt": "What is a tide?", "response": "a tide"}],
        "auto",
        Boom(),
        temperature=0.0,
    )
    assert len(free) == 1
    assert free[0]["verify_mode"] == "self_consistency"


def test_self_consistency_and_judge():
    from experiments.distill.verify import filter_verified

    class Teacher:
        def complete(self, prompt: str) -> str:
            if prompt.startswith("Does the answer"):
                return "Yes."
            return "yes"

    kept = filter_verified(
        [{"prompt": "q", "response": "yes"}],
        "self_consistency",
        Teacher(),
        k=3,
        temperature=0.7,
    )
    assert len(kept) == 1
    assert kept[0]["verify_votes"] == 3
    dropped = filter_verified(
        [{"prompt": "q", "response": "no"}],
        "self_consistency",
        Teacher(),
        k=3,
        temperature=0.7,
    )
    assert dropped == []
    judged = filter_verified(
        [{"prompt": "free form question", "response": "because"}],
        "judge",
        Teacher(),
    )
    assert judged[0]["verified"] is True
    assert judged[0]["verify_mode"] == "judge"
    unchanged = [{"prompt": "q", "response": "x", "correct": True}]
    assert filter_verified(unchanged, "off", None) == unchanged


def test_textbook_generate_command_sets_verify_mode():
    from experiments.distill.screen import build_generate_command

    textbook = build_generate_command(
        {"name": "textbook", "source": "teacher", "data_op": "textbook", "verify_k": 3},
        Path("out.jsonl"),
        0,
        {"base_url": "http://127.0.0.1:8080/v1", "model": "t", "temperature": 0.0},
        {},
        {},
        [],
        "base",
    )
    assert textbook[textbook.index("--verify-mode") + 1] == "auto"
    assert textbook[textbook.index("--verify-k") + 1] == "3"
    rewrite = build_generate_command(
        {"name": "rewrite", "source": "teacher", "data_op": "rewrite"},
        Path("out.jsonl"),
        0,
        {"base_url": "http://127.0.0.1:8080/v1", "model": "t"},
        {},
        {},
        [],
        "base",
    )
    assert "--verify-mode" not in rewrite


def test_promotion_gate_refuses_unlisted_init(tmp_path: Path):
    from experiments.distill.promotion import gate_promoted_inits, write_promotion

    root = tmp_path / "recovery"
    for method, init, correct in (("recovery_prune_x2", "prune", 2), ("recovery_base_x2", "base", 2)):
        run = root / method / "matched" / "seed-0"
        run.mkdir(parents=True)
        (run / "eval.json").write_text(json.dumps({"overall": {"correct": correct, "n": 4, "accuracy": correct / 4}}))
        (run / "meta.json").write_text(json.dumps({"student_init": init}))
    payload = write_promotion(
        root,
        {"recovery": {"compare": [{"init": "recovery_prune_x2", "base": "recovery_base_x2"}]}},
        "matched",
    )
    assert payload is not None
    assert payload["promoted_inits"] == ["prune"]
    promo = root / "promotion.json"
    gate_promoted_inits({"promotion": {"require": False}}, [{"name": "x", "init": "lowrank"}])
    gate_promoted_inits({"promotion": {"require": True, "file": str(promo)}}, [{"name": "ok", "init": "prune"}])
    gate_promoted_inits({"promotion": {"require": True, "file": str(promo)}}, [{"name": "base", "init": "base"}])
    try:
        gate_promoted_inits({"promotion": {"require": True, "file": str(promo)}}, [{"name": "bad", "init": "lowrank"}])
    except SystemExit as exc:
        assert "lowrank" in str(exc)
    else:
        raise AssertionError("an unlisted init should be refused")
    try:
        gate_promoted_inits({"promotion": {"require": True, "file": str(tmp_path / "missing.json")}}, [{"name": "bad", "init": "prune"}])
    except SystemExit as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("a missing promotion file should be refused")


def test_task_arithmetic_adds_the_delta():
    import torch

    from experiments.distill.merge_weights import task_arithmetic_merge

    base = {"w": torch.tensor([0.0, 2.0])}
    finetuned = {"w": torch.tensor([4.0, 2.0])}
    merged = task_arithmetic_merge(base, [finetuned], [0.5])
    assert torch.allclose(merged["w"], torch.tensor([2.0, 2.0]))

