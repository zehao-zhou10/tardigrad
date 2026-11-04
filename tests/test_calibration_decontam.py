"""Held-out rows must survive template n-gram decontamination."""

from __future__ import annotations

from tardigrad.primitives.calibration_decontam import decontaminate_skill_rows
from tardigrad.edit.data import SkillExample


def test_decontaminate_skill_rows_keeps_held_out_with_shared_template():
    held = SkillExample(
        "s",
        "held_out_eval",
        "Store A=1 B=2. Q: A? Q: B? Q: A again?",
        "1",
        "9",
        meta={"pool": "held_out_eval"},
    )
    train = SkillExample(
        "s",
        "discovery",
        "Store A=3 B=4. Q: A? Q: B? Q: A again?",
        "3",
        "8",
        meta={"pool": "discovery"},
    )
    forbidden = [f"{held.prompt} {held.answer}"]
    out = decontaminate_skill_rows([train, held], forbidden, ngram=8)
    held_rows = [row for row in out if row.split == "held_out_eval"]
    assert len(held_rows) == 1
