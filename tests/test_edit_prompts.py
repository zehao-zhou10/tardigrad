"""Tests for edit-track prompt rendering (no GPU)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import IFEVAL_PROXY, SkillExample
from tardigrad.edit.prompts import render_generation_prompt, use_chat_template


def test_use_chat_template_defaults_off_for_base_harness() -> None:
    assert use_chat_template({}) is False
    assert use_chat_template({"chat_template": False}) is False
    assert use_chat_template({"chat_template": "auto"}) is False
    assert use_chat_template({"chat_template": "off"}) is False
    assert use_chat_template({"chat_template": True}) is True
    assert use_chat_template({"chat_template": "on"}) is True


def test_render_generation_prompt_skips_chat_when_disabled() -> None:
    tokenizer = MagicMock()
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tokenizer.apply_chat_template.return_value = "WRAPPED"

    assert render_generation_prompt(tokenizer, "Reply with OK.", use_chat=False) == "Reply with OK."
    tokenizer.apply_chat_template.assert_not_called()

    assert render_generation_prompt(tokenizer, "Reply with OK.", use_chat=True) == "WRAPPED"
    tokenizer.apply_chat_template.assert_called_once()


def test_score_examples_default_uses_plain_prompts() -> None:
    from experiments.distill import edit_factor

    spec = IFEVAL_PROXY[0]
    example = SkillExample(
        skill="ifeval",
        split="val",
        prompt=spec["prompt"],
        answer=spec["answer"],
        corrupted=spec["bad"],
        checker="ifeval",
        meta=dict(spec),
    )
    model = MagicMock()
    tokenizer = MagicMock()
    ledger = PassLedger(max_seq_length=64)

    with patch.object(edit_factor, "generate_text", return_value=spec["answer"]) as gen:
        scores = edit_factor.score_examples(model, tokenizer, [example], ledger, 16)
    gen.assert_called_once()
    assert gen.call_args.kwargs.get("use_chat_template") is False
    assert scores["ifeval"] == [1.0]


def test_opencode_ndjson_text_extraction() -> None:
    from tardigrad.edit.opencode_proposer import _collect_text_from_ndjson

    raw = (
        '{"type":"text","part":{"text":"{\\"proposals\\":[]}"}}\n'
        '{"type":"step_start","part":{}}\n'
    )
    assert _collect_text_from_ndjson(raw) == '{"proposals":[]}'
