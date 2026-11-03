"""Facts recall and the opt-in trade-off guard. No GPU and no downloads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import FACTS_SKILLS, PPL_SKILLS, REASONING_SKILLS, load_skill
from tardigrad.edit.facts import item_flips, load_facts, region_bounds, score_facts_item
from tardigrad.edit.facts_pool import POOL
from tardigrad.edit.guard import regression_guard, tradeoff_guard
from tardigrad.edit.report import write_tradeoff
from tardigrad.edit.tradeoff import apply_matched_random_edit, estimate_tradeoff_gpu_hours, guard_mode, skill_groups
from experiments.distill.edit_factor import _load_edit_examples, _map_examples, wants_facts


def _scores(reasoning, facts, ppl, other):
    higher = {"procedural": True, "facts": True, "general_ppl": False, "ifeval": True}
    return (
        {"procedural": reasoning[0], "facts": facts[0], "general_ppl": ppl[0], "ifeval": other[0]},
        {"procedural": reasoning[1], "facts": facts[1], "general_ppl": ppl[1], "ifeval": other[1]},
        {"procedural": reasoning[2], "facts": facts[2], "general_ppl": ppl[2], "ifeval": other[2]},
        higher,
    )


def _ones(n, flips=0):
    values = [1.0] * n
    for index in range(flips):
        values[index] = 0.0
    return values


def test_pool_has_a_few_hundred_held_out_items():
    assert len(POOL) >= 352
    bounds = region_bounds(len(POOL))
    assert bounds["val"][1] - bounds["val"][0] >= 256
    assert bounds["train"][1] <= bounds["search"][0]
    assert bounds["search"][1] <= bounds["val"][0]
    rows = load_facts(n_train=64, n_val=256, n_search=32, seed=0)
    by_split = {split: [row for row in rows if row.split == split] for split in ("train", "val", "search")}
    assert len(by_split["val"]) == 256
    prompts = [{row.prompt for row in by_split[split]} for split in by_split]
    assert prompts[0].isdisjoint(prompts[1])
    assert prompts[0].isdisjoint(prompts[2])
    assert prompts[1].isdisjoint(prompts[2])
    letters = {row.meta["letter"] for row in by_split["val"][:40]}
    assert len(letters) > 1
    assert load_facts.stats["official_test_split"] is False
    assert REASONING_SKILLS == ("procedural", "gsm8k", "arc")
    assert FACTS_SKILLS == ("facts",)
    assert PPL_SKILLS == ("general_ppl",)


def test_facts_loader_drops_contaminated_rows_and_rejects_a_test_split():
    phrase = "copper wire carries the current through the long coil today"
    records = []
    for index in range(12):
        records.append(
            {
                "question": f"What is simple recall item number {index}?",
                "answer": "yes",
                "distractors": ["no", "up", "down"],
            }
        )
    records[5]["question"] = phrase
    kept = load_facts(n_train=0, n_val=12, n_search=0, records=records, forbidden=[phrase], ngram=8)
    assert all(row.meta["question"] != phrase for row in kept)
    assert load_facts.stats["dropped_external"] >= 1
    records[0]["question"] = phrase
    records[6]["question"] = phrase + " extra"
    crossed = load_facts(n_train=4, n_val=8, n_search=0, records=records, ngram=8)
    assert all(phrase not in row.meta["question"] for row in crossed if row.split == "val")
    assert load_facts.stats["dropped_cross_split"] >= 1
    shifted = load_facts(n_train=4, n_val=4, n_search=0, seed=1)
    base = load_facts(n_train=4, n_val=4, n_search=0, seed=0)
    assert [row.meta["question"] for row in shifted if row.split == "train"] != [
        row.meta["question"] for row in base if row.split == "train"
    ]
    with pytest.raises(ValueError):
        from tardigrad.edit.data import assert_allowed_split

        assert_allowed_split("test")


def test_item_flips_count_right_to_wrong():
    report = item_flips([1, 1, 0, 0], [0, 1, 1, 0])
    assert report["right_to_wrong"] == 1
    assert report["right_to_wrong_items"] == [0]
    assert report["wrong_to_right"] == 1
    assert report["wrong_to_right_items"] == [2]
    assert report["baseline_accuracy"] == 0.5
    assert report["drop"] == 0.0


def test_score_uses_the_highest_choice_logprob(monkeypatch):
    def fake_scores(model, tokenizer, prompt, choices, ledger, max_length):
        ledger.note_forward(4, passes=len(choices))
        return [0.1, 0.8, 0.2, 0.0]

    monkeypatch.setattr("tardigrad.edit.facts.choice_logprobs", fake_scores)
    from tardigrad.edit.data import SkillExample

    example = SkillExample(
        skill="facts",
        split="val",
        prompt="Q\nA. a\nB. b\nC. c\nD. d\nAnswer:",
        answer="b",
        corrupted="a",
        checker="facts",
        meta={"choices": ["a", "b", "c", "d"], "gold": 1, "letter": "B", "question": "Q"},
    )

    class Dummy:
        training = False

        def eval(self):
            return None

        def train(self, flag):
            self.training = flag

    ledger = PassLedger()
    assert score_facts_item(Dummy(), None, example, ledger) == 1.0
    example.meta["gold"] = 0
    assert score_facts_item(Dummy(), None, example, ledger) == 0.0
    assert ledger.forward_passes == 8


def test_tiny_model_scores_one_facts_item():
    from tardigrad.edit.data import SkillExample

    model = _ToyLM()
    example = SkillExample(
        skill="facts",
        split="val",
        prompt="What is two plus two?\nA. 4\nB. 5\nC. 6\nD. 7\nAnswer:",
        answer="4",
        corrupted="5",
        checker="facts",
        meta={"choices": ["4", "5", "6", "7"], "gold": 0, "letter": "A", "question": "What is two plus two?"},
    )
    ledger = PassLedger()
    value = score_facts_item(model, _Tok(), example, ledger, max_length=64)
    assert value in (0.0, 1.0)
    assert ledger.forward_passes == 4


def test_tradeoff_accepts_only_when_every_check_passes():
    base, edited, control, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2.2, 2.2, 2.2, 2.2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    decision = tradeoff_guard(base, edited, control, higher, n_boot=50, seed=0)
    assert decision["advance"] is True
    assert decision["failed"] == []
    assert decision["facts"]["right_to_wrong"] == 1
    assert decision["facts"]["right_to_wrong_items"] == [0]
    assert decision["facts"]["drop"] == pytest.approx(0.02)
    assert decision["checks"]["reasoning_ci"] is True
    assert decision["control"]["beats_reasoning"] is True
    assert decision["control"]["facts_loss_ok"] is True

    stalled_base, stalled_edit, stalled_ctrl, higher = _scores(
        ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    stalled = tradeoff_guard(stalled_base, stalled_edit, stalled_ctrl, higher, n_boot=50, seed=0)
    assert stalled["checks"]["reasoning_ci"] is False
    assert stalled["advance"] is False

    costly_base, costly_edit, costly_ctrl, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 2), _ones(50, 3)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    costly = tradeoff_guard(costly_base, costly_edit, costly_ctrl, higher, n_boot=50, seed=0)
    assert costly["facts"]["drop"] == pytest.approx(0.04)
    assert costly["checks"]["facts_budget"] is False

    fixed_base, fixed_edit, fixed_ctrl, higher = _scores(
        ([0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    thin = tradeoff_guard(fixed_base, fixed_edit, fixed_ctrl, higher, config={"exchange_rate": 10.0}, n_boot=50, seed=0)
    assert thin["checks"]["reasoning_ci"] is True
    assert thin["checks"]["facts_budget"] is True
    assert thin["checks"]["exchange"] is False

    loud_base, loud_edit, loud_ctrl, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [6, 6, 6, 6], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    loud = tradeoff_guard(loud_base, loud_edit, loud_ctrl, higher, n_boot=50, seed=0)
    assert loud["checks"]["perplexity"] is False

    hurt_base, hurt_edit, hurt_ctrl, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]),
    )
    hurt = tradeoff_guard(hurt_base, hurt_edit, hurt_ctrl, higher, n_boot=50, seed=0)
    assert hurt["checks"]["other_skills"] is False
    assert hurt["other_skills"]["ifeval"]["regresses"] is True

    tied_base, tied_edit, tied_ctrl, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    tied = tradeoff_guard(tied_base, tied_edit, tied_ctrl, higher, n_boot=50, seed=0)
    assert tied["checks"]["control_reasoning"] is False

    safe_base, safe_edit, safe_ctrl, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 0)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    unsafe = tradeoff_guard(safe_base, safe_edit, safe_ctrl, higher, n_boot=50, seed=0)
    assert unsafe["checks"]["control_facts"] is False
    slack = tradeoff_guard(
        safe_base,
        safe_edit,
        safe_ctrl,
        higher,
        config={"control_facts_slack": 0.02},
        n_boot=50,
        seed=0,
    )
    assert slack["checks"]["control_facts"] is True
    missing = tradeoff_guard(base, edited, None, higher, n_boot=50, seed=0)
    assert missing["advance"] is False
    assert missing["control"]["present"] is False


def test_default_guard_still_rejects_a_facts_drop():
    assert guard_mode({}) == "regression"
    assert wants_facts({}) is False
    assert wants_facts({"guard": "tradeoff"}) is True
    assert wants_facts({"skills": ["procedural", "facts"]}) is True
    assert wants_facts({}, [{"name": "x", "edit": {"guard": "tradeoff"}}]) is True
    with pytest.raises(ValueError):
        guard_mode({"guard": "loose"})
    worse = regression_guard({"facts": [1.0, 1.0, 1.0, 1.0]}, {"facts": [0.0, 0.0, 0.0, 0.0]}, {"facts": True})
    assert worse["advance"] is False
    assert "mode" not in worse
    groups = skill_groups()
    assert "gsm8k" in groups["reasoning"]
    assert "facts" in groups["facts"]


def test_matched_random_edit_keeps_the_relative_size():
    torch.manual_seed(0)
    model = _TwoLinear()
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        model.left.weight.mul_(1.05)
    after = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    name = "left.weight"
    info = apply_matched_random_edit(model, before, after, seed=3)
    assert info["n_tensors"] == 1
    assert info["names"] == [name]
    assert info["mean_relative"] == pytest.approx(0.05, abs=1e-5)
    assert info["mean_achieved_relative"] == pytest.approx(0.05, abs=1e-4)
    updated = model.left.weight.detach()
    assert not torch.allclose(updated.cpu(), after[name])
    assert torch.equal(model.right.weight.detach().cpu(), before["right.weight"])
    again = _TwoLinear()
    apply_matched_random_edit(again, before, after, seed=3)
    assert torch.equal(again.left.weight.detach().cpu(), updated.cpu())


def test_tradeoff_load_is_opt_in_and_facts_stay_off_the_map():
    plain = _load_edit_examples({"skills": ["general_ppl"]}, {}, 0, 2, 2, 0, [])
    assert "facts" not in plain
    loaded = _load_edit_examples(
        {
            "guard": "tradeoff",
            "skills": ["procedural", "general_ppl"],
            "facts_train": 2,
            "facts_val": 4,
            "facts_search": 2,
        },
        {"decontaminate": {"ngram": 8}},
        0,
        1,
        2,
        0,
        [],
    )
    assert {row.split for row in loaded["facts"]} == {"train", "val", "search"}
    assert len([row for row in loaded["facts"] if row.split == "val"]) == 4
    mapped = _map_examples(loaded, {})
    assert "facts" not in mapped
    assert "procedural" in mapped
    kept = _map_examples(loaded, {"localize_facts": True})
    assert "facts" in kept


def test_tradeoff_report_and_stage_plan(tmp_path: Path):
    base, edited, control, higher = _scores(
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]),
        (_ones(50, 0), _ones(50, 1), _ones(50, 2)),
        ([2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]),
        ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
    )
    decision = tradeoff_guard(base, edited, control, higher, n_boot=20, seed=1)
    write_tradeoff(tmp_path, decision)
    body = (tmp_path / "tradeoff.json").read_text()
    assert "right_to_wrong" in body
    assert "advance" in body
    estimate = estimate_tradeoff_gpu_hours()
    text = Path("experiments/distill/configs/screen-stage1-edit-tradeoff.yaml").read_text()
    smoke = Path("experiments/distill/configs/screen-edit-facts-smoke.yaml").read_text()
    assert estimate["summary"] in text
    assert estimate["hours"] == 6.81
    assert estimate["base_hours"] == 6.47
    assert estimate["extra_hours"] == 0.34
    assert estimate["facts_items"] == 256
    assert estimate["localize_facts"] is False
    assert "Not launched" in text
    assert "guard: tradeoff" in smoke
    assert "facts_val: 8" in smoke
    assert "free_teacher_vram: false" in smoke
    assert "stage:" not in smoke


class _TwoLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.left = torch.nn.Linear(32, 16, bias=False)
        self.right = torch.nn.Linear(32, 16, bias=False)


class _ToyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(128, 8)
        self.out = torch.nn.Linear(8, 128, bias=False)

    def forward(self, input_ids, **kwargs):
        logits = self.out(self.embed(input_ids))
        return type("Out", (), {"logits": logits})()


class _Tok:
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [min(120, 2 + (ord(ch) % 80)) for ch in text] or [1]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}
