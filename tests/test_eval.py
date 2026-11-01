"""Sanity checks for the generated reasoning suite (no network, no torch)."""

import random

from tardigrad.eval import (
    Result,
    aggregate,
    answer_match,
    bits_per_byte,
    build_suite,
    context_utilization,
    counterfactual_shift,
    exact_match,
    gen_add,
    gen_copy,
    gen_multihop,
    gen_reverse,
    gen_rule,
    gen_sort,
    is_refusal,
    normalize,
    number_match,
    paired_counterfactual,
    parse_perplexity,
    score,
    wilson_interval,
)


def test_normalize_and_matches():
    assert normalize("  The   Answer: 42. ") == "the answer 42"
    assert exact_match("3 7 1", ["3 7 1"])
    assert not exact_match("3 7", ["3 7 1"])
    assert number_match("total: 42.", ["42"])
    assert number_match("12 + 34 = 46", ["46"])
    assert not number_match("no digits", ["42"])
    assert answer_match("The answer is cavo.", ["cavo"])
    assert not answer_match("zorp is in blim. blim is in cavo.", ["cavo"])


def test_refusal_detection():
    assert is_refusal("unknown")
    assert is_refusal("That is not mentioned in the context.")
    assert is_refusal("I don't know.")
    assert not is_refusal("cavo")


def test_sequence_generators():
    rng = random.Random(0)
    for n in (2, 4, 8):
        ex = gen_copy(rng, n)
        assert ex.answers[0].split() == ex.input.split()

        ex = gen_reverse(rng, n)
        assert ex.answers[0].split() == list(reversed(ex.input.split()))

        ex = gen_sort(rng, n)
        assert [int(x) for x in ex.answers[0].split()] == sorted(
            int(x) for x in ex.input.split()
        )

        ex = gen_add(rng, n)
        assert int(ex.answers[0]) == sum(int(x) for x in ex.input.split(" + "))

        ex = gen_rule(rng, n)
        assert len(ex.answers[0].split()) == n


def test_multihop_variants_are_distinct():
    rng = random.Random(1)
    for hops in (1, 2, 3):
        gold = gen_multihop(rng, hops, "gold")
        counterfactual = gen_multihop(rng, hops, "counterfactual")
        none = gen_multihop(rng, hops, "none")
        assert gold.answers[0] != counterfactual.answers[0]
        assert none.expect_refusal
        assert none.answers == ("unknown",)
        assert score("unknown", none.answers, "refusal")


def test_counterfactual_pairs_share_shots():
    items = build_suite(
        ["multihop"],
        lengths=[1],
        variants=["gold", "counterfactual"],
        n=2,
        shots=2,
        seed=5,
    )
    pairs = {}
    for item in items:
        pairs.setdefault(item.example.meta["pair"], []).append(item)
    assert len(pairs) == 2
    for group in pairs.values():
        assert len(group) == 2
        # Everything before the query's final "Input:" is identical.
        prefixes = {item.prompt.rsplit("Input:", 1)[0] for item in group}
        assert len(prefixes) == 1
        assert group[0].example.answers != group[1].example.answers


def test_paired_counterfactual():
    gold = Result(
        "multihop", 1, "gold", "", "cavo", ("cavo",), False, True, False,
        meta={"pair": "1-0"},
    )
    cf = Result(
        "multihop", 1, "counterfactual", "", "xen", ("xen",), False, True, False,
        meta={"pair": "1-0"},
    )
    stats = paired_counterfactual([gold, cf])
    assert stats == {
        "n": 1,
        "both_correct": 1,
        "gold_only": 0,
        "counterfactual_only": 0,
        "neither": 0,
        "answer_changed": 1,
    }


def test_perplexity_parsing_and_bpb():
    out = "[1]10.0,[2]12.0,\nFinal estimate: PPL = 11.0 +/- 0.5\n"
    assert parse_perplexity(out) == 11.0
    assert abs(bits_per_byte(2.0, 1.0) - 1.0) < 1e-9
    assert abs(bits_per_byte(4.0, 2.0) - 1.0) < 1e-9


def test_wilson_interval_edges():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert 0.8 < lo < 1.0 and hi == 1.0


def test_suite_and_aggregates():
    items = build_suite(
        ["multihop"], lengths=[1], variants=["gold", "none"], n=2, shots=1, seed=3
    )
    assert len(items) == 4
    assert all("Input:" in item.prompt for item in items)

    results = [
        Result("multihop", 1, "gold", "", "cavo", ("cavo",), False, True, False),
        Result("multihop", 1, "gold", "", "wrong", ("cavo",), False, False, False),
        Result("multihop", 1, "none", "", "unknown", ("unknown",), True, True, True),
        Result("multihop", 1, "none", "", "cavo", ("unknown",), True, False, False),
    ]
    rows = aggregate(results)
    gold = next(r for r in rows if r["variant"] == "gold")
    none = next(r for r in rows if r["variant"] == "none")
    assert gold["accuracy"] == 0.5
    assert none["accuracy"] == 0.5
    util = context_utilization(rows)
    assert util == [
        {
            "task": "multihop",
            "difficulty": 1,
            "gold_accuracy": 0.5,
            "none_accuracy": 0.5,
            "delta": 0.0,
        }
    ]
    assert counterfactual_shift(rows) == []
