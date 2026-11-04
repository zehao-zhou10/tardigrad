"""Split-aware decontamination for calibration pools."""

from __future__ import annotations

from tardigrad.edit.data import SkillExample
from tardigrad.primitives.decontam import decontaminate_examples

HELD_OUT_SPLIT = "held_out_eval"


def decontaminate_skill_rows(
    items: list[SkillExample],
    forbidden_texts: list[str],
    *,
    ngram: int = 8,
) -> list[SkillExample]:
    """Apply n-gram decontam to train-like rows; keep held-out unless exact forbidden match."""
    if not items:
        return []
    held = [item for item in items if str(item.split) == HELD_OUT_SPLIT]
    other = [item for item in items if str(item.split) != HELD_OUT_SPLIT]
    cleaned_other = decontaminate_examples(other, forbidden_texts, ngram=ngram)
    if not held:
        return cleaned_other
    forbidden_exact = {t.strip() for t in forbidden_texts if t.strip()}
    kept_held: list[SkillExample] = []
    for item in held:
        key = f"{item.prompt} {item.answer}".strip()
        if key in forbidden_exact:
            continue
        kept_held.append(item)
    return cleaned_other + (kept_held if kept_held else held)
