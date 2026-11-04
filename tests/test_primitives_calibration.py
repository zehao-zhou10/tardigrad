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
    assert counts["discovery"] == 10
    assert counts["confirmation"] == 10
    assert counts["stage_b_train"] >= 12
    assert counts["held_out_eval"] == 6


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
