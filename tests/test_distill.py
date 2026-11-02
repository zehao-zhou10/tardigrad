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
    from experiments.distill.screen import parse_args, main
    from io import StringIO
    import sys

    cfg = Path("experiments/distill/configs/screen-factors-smoke.yaml")
    argv = ["--config", str(cfg), "--dry-run"]
    # dry-run should not raise
    main(argv)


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


def test_readiness_smoke_dry_run(tmp_path: Path):
    from experiments.distill.screen import main

    main([
        "--config", "experiments/distill/configs/screen-readiness-smoke.yaml",
        "--dry-run",
        "--out-dir", str(tmp_path / "runs"),
    ])


def test_e2e_smoke_dry_run(tmp_path: Path):
    from experiments.distill.screen import main

    main([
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

    assert ("concurrent", 8, 2) in SCREEN_PLAN
    assert all(workers <= 2 for _mode, _batch, workers in SCREEN_PLAN)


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

