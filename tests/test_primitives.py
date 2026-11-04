"""CPU tests for per-step primitive suites, metrics, discovery, proof, and Stage B."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import SkillExample
from tardigrad.edit.localize import TokenBatch
from tardigrad.primitives.catalog import OFF_TARGET_SKILL, PRIMITIVE_IDS
from tardigrad.primitives.decontam import decontaminate_examples
from tardigrad.primitives.discovery import discover_primitive_circuit
from tardigrad.primitives.gpu_estimates import estimate_gpu_hours
from tardigrad.primitives.proof import circuit_overlap, run_proof_battery
from tardigrad.primitives.stage_b import surgical_reinitialize
from tardigrad.primitives.step_metrics import measure_primitive_step_accuracy, step_token_targets
from tardigrad.primitives.steps import StepRecord, join_targets, steps_from_meta
from tardigrad.primitives.suites import SURFACE_FORMS, build_primitive_suite, suite_summary
from tardigrad.primitives.tokenize import examples_to_batches, expand_batches_for_step_targets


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


def test_primitive_suite_has_step_tags():
    examples = build_primitive_suite("retrieval", n_train_per_surface=2, n_val_per_surface=1, seed=1)
    assert OFF_TARGET_SKILL in examples
    for surface in SURFACE_FORMS:
        skill = f"prim_retrieval_{surface}"
        assert skill in examples
        for item in examples[skill]:
            steps = steps_from_meta(item.meta)
            assert steps
            assert any(s.primitive == "retrieval" for s in steps)
            assert item.answer.strip() != item.corrupted.strip()
    summary = suite_summary(examples)
    assert summary["step_tags"]["retrieval"] >= 3


def test_step_token_targets_and_expansion():
    tokenizer = _fake_tokenizer()
    examples = build_primitive_suite("binding", n_train_per_surface=1, n_val_per_surface=1, seed=2)
    batches = examples_to_batches(tokenizer, examples, max_length=48, focus_primitive="binding")
    item = examples["prim_binding_digits"][0]
    targets = step_token_targets(tokenizer, item, 48, primitive_id="binding")
    assert targets
    expanded = expand_batches_for_step_targets(
        batches, examples, tokenizer, focus_primitive="binding", max_length=48
    )
    assert sum(len(v) for v in expanded.values()) >= sum(len(v) for v in batches.values())


def test_decontam_drops_forbidden_ngram():
    rows = [
        SkillExample("s", "train", "prompt A", "1", "2"),
        SkillExample("s", "train", "prompt B", "3", "4"),
    ]
    forbidden = ["prompt A 1"]
    kept = decontaminate_examples(rows, forbidden, ngram=4)
    assert len(kept) < len(rows)


def test_per_step_metrics_and_compounding():
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    examples = build_primitive_suite("local_compute", n_train_per_surface=1, n_val_per_surface=2, seed=3)
    stats = measure_primitive_step_accuracy(
        model, tokenizer, examples, primitive_id="local_compute", max_length=48, split="val"
    )
    assert stats["n_step_tokens"] > 0
    assert "mean" in stats["per_step_accuracy"]
    assert stats["compounding"]


def test_discovery_and_proof_on_tiny_model():
    torch.manual_seed(0)
    model = _tiny_llama()
    tokenizer = _fake_tokenizer()
    examples = build_primitive_suite("commitment", n_train_per_surface=1, n_val_per_surface=1, seed=3)
    batches = examples_to_batches(tokenizer, examples, max_length=32, focus_primitive="commitment")
    ledger = PassLedger()
    discovery = discover_primitive_circuit(
        model,
        examples,
        batches,
        ledger,
        {
            "primitive_id": "commitment",
            "circuit_size": 2,
            "structure_modes": ["components"],
            "seed": 0,
            "unit_kinds": ["head", "mlp"],
        },
        tokenizer=tokenizer,
        max_length=32,
    )
    assert discovery.get("candidates") or discovery.get("structure")
    proof = run_proof_battery(
        model,
        discovery,
        batches,
        ledger,
        seed=0,
        tokenizer=tokenizer,
        examples=examples,
        max_length=32,
        focus_primitive="commitment",
    )
    assert "necessity" in proof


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
    assert float(down.detach().abs().max()) == 0.0


def test_gpu_estimates_positive():
    est = estimate_gpu_hours(n_primitives=len(PRIMITIVE_IDS), n_seeds_stage_b=2)
    assert est["discovery_total_gpu_h"] > est["per_primitive_discovery_gpu_h"]


def test_join_targets():
    steps = [StepRecord("retrieval", "9", "4"), StepRecord("retrieval", "4", "9")]
    assert join_targets(steps) == "9 4"
