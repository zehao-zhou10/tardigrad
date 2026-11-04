"""CPU tests for per-primitive suites, discovery, proof, and Stage B."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL
from tardigrad.primitives.decontam import decontaminate_examples
from tardigrad.primitives.divergence import divergence_score_start
from tardigrad.primitives.discovery import discover_primitive_circuit
from tardigrad.primitives.gpu_estimates import estimate_gpu_hours
from tardigrad.primitives.proof import circuit_overlap, run_proof_battery
from tardigrad.primitives.stage_b import surgical_reinitialize, zero_output_projection
from tardigrad.primitives.suites import SURFACE_FORMS, build_primitive_suite, suite_summary
from tardigrad.primitives.tokenize import examples_to_batches


def _tiny_llama() -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _fake_tokenizer():
    class Tok:
        eos_token_id = 1
        pad_token_id = 1

        def encode(self, text, add_special_tokens=False):
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

        def __call__(self, text, add_special_tokens=False, truncation=True, max_length=128):
            words = text.split()
            if not words:
                ids = [2]
            else:
                ids = [2 + (hash(word) % 100) for word in words]
            if truncation:
                ids = ids[:max_length]
            return {"input_ids": ids}

    return Tok()


def test_primitive_suite_shapes_and_counterfactuals():
    examples = build_primitive_suite("carry", n_train_per_surface=2, n_val_per_surface=1, seed=1)
    assert OFF_TARGET_SKILL in examples
    for surface in SURFACE_FORMS:
        skill = f"prim_carry_{surface}"
        assert skill in examples
        assert len(examples[skill]) == 3
        for item in examples[skill]:
            assert item.answer.strip() != item.corrupted.strip()
    summary = suite_summary(examples)
    assert summary["total"] > 0


def test_decontam_drops_forbidden_ngram():
    from tardigrad.edit.data import SkillExample

    rows = [
        SkillExample("s", "train", "prompt A", "1", "2"),
        SkillExample("s", "train", "prompt B", "3", "4"),
    ]
    forbidden = ["prompt A 1"]
    kept = decontaminate_examples(rows, forbidden, ngram=4)
    assert len(kept) < len(rows)


def test_divergence_score_start():
    clean = [1, 2, 3, 10, 11]
    corrupt = [1, 2, 3, 20, 21]
    start = divergence_score_start(clean, corrupt, prompt_len=3)
    assert start == 3


def test_discovery_and_proof_on_tiny_model():
    torch.manual_seed(0)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    examples = build_primitive_suite("apply_rule", n_train_per_surface=1, n_val_per_surface=1, seed=3)
    batches = examples_to_batches(tokenizer, examples, max_length=32)
    ledger = PassLedger()
    discovery = discover_primitive_circuit(
        model,
        examples,
        batches,
        ledger,
        {
            "primitive_id": "apply_rule",
            "circuit_size": 2,
            "structure_modes": ["components"],
            "seed": 0,
            "unit_kinds": ["head", "mlp"],
        },
    )
    assert discovery.get("candidates") or discovery.get("structure")
    proof = run_proof_battery(model, discovery, batches, ledger, seed=0)
    assert "necessity" in proof
    assert "sufficiency" in proof
    assert proof["specificity"]["by_surface"]


def test_circuit_overlap():
    assert circuit_overlap(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)


def test_surgical_zero_output_projection():
    model = _tiny_llama()
    from tardigrad.circuits.replacement import components_to_targets
    from tardigrad.edit.targeted import _param_name

    targets = components_to_targets(["L0.MLP"])
    surgical_reinitialize(model, targets, seed=0)
    down_name = _param_name(model, 0, "mlp.down_proj")
    down = dict(model.named_parameters())[down_name]
    assert float(down.abs().max()) == 0.0
    gate_name = _param_name(model, 0, "mlp.gate_proj")
    gate = dict(model.named_parameters())[gate_name]
    assert float(gate.abs().max()) > 0.0


def test_gpu_estimates_positive():
    est = estimate_gpu_hours(n_primitives=5, n_seeds_stage_b=2)
    assert est["discovery_total_gpu_h"] > est["per_primitive_discovery_gpu_h"]
    assert est["stage_b_total_gpu_h"] > 0


def test_score_start_used_in_patching():
    from tardigrad.circuits.patching import _score_start

    batch = TokenBatch(
        skill="t",
        split="train",
        input_ids=torch.tensor([1, 2, 3]),
        prompt_len=1,
        corrupted_ids=torch.tensor([1, 2, 4]),
        corrupted_prompt_len=1,
        score_start=2,
    )
    assert _score_start(batch) == 2
