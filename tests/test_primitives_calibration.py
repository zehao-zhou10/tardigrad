"""Calibration split and validation metric tests."""

from __future__ import annotations

import torch

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.retrieval_data import build_retrieval_calibration_splits, split_counts
from tests.test_primitives import _tiny_llama


def test_retrieval_calibration_splits():
    ex = build_retrieval_calibration_splits(
        seed=0,
        n_discovery=10,
        n_confirmation_words=5,
        n_confirmation_code=5,
        n_stage_b_train=12,
        n_held_out=6,
    )
    counts = split_counts(ex)
    assert counts["discovery"] >= 8
    assert counts["confirmation"] >= 8
    assert counts["stage_b_train"] >= 12
    assert counts["held_out_eval"] == 6


def test_expand_batches_aligns_filtered_calibration_rows():
    from transformers import AutoTokenizer

    from tardigrad.primitives.tokenize import expand_batches_for_step_targets, tokenize_primitive_example

    ex = build_retrieval_calibration_splits(
        seed=1,
        n_discovery=4,
        n_confirmation_words=3,
        n_confirmation_code=2,
        n_stage_b_train=5,
        n_held_out=2,
    )
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", trust_remote_code=True)
    batches: dict[str, list] = {}
    for skill, items in ex.items():
        batches[skill] = []
        for item in items:
            pool = str((item.meta or {}).get("pool") or item.split)
            if pool not in ("discovery", "stage_b_train"):
                continue
            batches[skill].append(
                tokenize_primitive_example(tok, item, 128, focus_primitive="retrieval")
            )
    expanded = expand_batches_for_step_targets(
        batches, ex, tok, focus_primitive="retrieval", max_length=128
    )
    digits = expanded.get("prim_retrieval_digits") or []
    assert len(digits) >= len(batches.get("prim_retrieval_digits") or [])


def test_retrieval_calibration_data_build_fast():
    import time

    t0 = time.perf_counter()
    ex = build_retrieval_calibration_splits(
        seed=0,
        n_discovery=50,
        n_confirmation_words=25,
        n_confirmation_code=25,
        n_stage_b_train=60,
        n_held_out=30,
        n_off_target=20,
    )
    elapsed = time.perf_counter() - t0
    counts = split_counts(ex)
    assert counts["held_out_eval"] == 30
    assert elapsed < 5.0, f"data build took {elapsed:.1f}s"


def test_label_free_calibration_data_held_out():
    from tardigrad.circuits.label_free_data import build_label_free_splits, split_counts
    from tardigrad.primitives.suites import SURFACE_FORMS
    from tardigrad.primitives.catalog import PRIMITIVE_IDS

    ex = build_label_free_splits(
        seed=0,
        n_discovery_per_surface=2,
        n_confirmation_per_surface=2,
        n_held_out_per_surface=2,
        reasoning_n_train=2,
        reasoning_n_val=2,
    )
    counts = split_counts(ex)
    assert counts["held_out_eval"] == len(PRIMITIVE_IDS) * len(SURFACE_FORMS) * 2


def test_patch_validation_fields():
    from tardigrad.circuits.discovery import _validate_component_set
    from tardigrad.circuits.patching import default_units

    model = _tiny_llama()
    ledger = PassLedger()
    units = default_units(model, {"unit_kinds": ["head", "mlp"]})
    item = TokenBatch(
        skill="t",
        split="discovery",
        input_ids=torch.tensor([1, 2, 3, 4]),
        prompt_len=2,
        corrupted_ids=torch.tensor([1, 2, 5, 6]),
        corrupted_prompt_len=2,
        score_start=2,
    )
    out = _validate_component_set(
        model,
        [item],
        units,
        ["L0.H0"],
        ["L1.H0"],
        ledger,
        neuron_group_size=0,
        seed=0,
    )
    assert "patch_recovered_score" in out
    assert "clean_corrupt_gap" in out
