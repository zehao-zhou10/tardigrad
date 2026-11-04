"""First answer token where clean and corrupt continuations diverge (CCA-style)."""

from __future__ import annotations


def divergence_score_start(
    clean_ids: list[int],
    corrupt_ids: list[int],
    prompt_len: int,
    *,
    min_start: int | None = None,
) -> int:
    """Return the token index (in ``clean_ids``) from which to score log-prob."""
    start = max(int(prompt_len), int(min_start or prompt_len))
    max_len = min(len(clean_ids), len(corrupt_ids))
    for index in range(start, max_len):
        if clean_ids[index] != corrupt_ids[index]:
            return index
    return max(start, max_len - 1)
