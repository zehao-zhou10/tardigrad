"""Prompt rendering for the edit-track scoring harness."""

from __future__ import annotations

from typing import Any


def use_chat_template(edit_cfg: dict[str, Any] | None) -> bool:
    """Return whether generation should use the tokenizer chat template.

    The edit track scores base causal LMs on plain user strings. Chat wrapping
    is opt-in via ``edit.chat_template: true`` (or legacy ``on``).
    """
    if not edit_cfg:
        return False
    raw = edit_cfg.get("chat_template", False)
    if raw in (True, "true", "on", "yes", 1):
        return True
    if raw in (False, "false", "off", "no", 0, None, "auto"):
        return False
    raise ValueError(f"unknown edit.chat_template value: {raw!r}")


def render_generation_prompt(tokenizer, user_prompt: str, *, use_chat: bool) -> str:
    """Format a user task string for ``model.generate``."""
    if use_chat and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_prompt
