"""Decontaminate primitive prompts against forbidden benchmark text."""

from __future__ import annotations

from tardigrad.edit.data import SkillExample


def decontaminate_examples(
    rows: list[SkillExample],
    forbidden_texts: list[str],
    *,
    ngram: int = 8,
) -> list[SkillExample]:
    from experiments.distill.readiness import contaminated_indexes

    if not forbidden_texts:
        return list(rows)
    texts = [f"{item.prompt} {item.answer}" for item in rows]
    bad = contaminated_indexes(texts, forbidden_texts, n=int(ngram))
    kept = [item for index, item in enumerate(rows) if index not in bad]
    return kept if kept else list(rows[: max(1, len(rows) // 2)])
