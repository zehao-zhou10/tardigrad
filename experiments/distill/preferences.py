"""Build preference rows from graded samples.

A pair is kept only when one response passed the existing correctness check
and another failed it. Nothing here invents a rejected string.
"""

from __future__ import annotations

SOURCE_RANK = {"teacher": 0, "answer": 1, "student": 2}


def build_preference_pairs(samples: list[dict]) -> list[dict]:
    """Group graded samples by prompt and emit chosen/rejected pairs.

    Each sample needs ``prompt``, ``response``, and ``correct``. ``source``
    may be ``teacher``, ``answer``, or ``student``. Chosen prefers a correct
    teacher sample, then gold, then a correct student sample. Rejected prefers
    an incorrect student sample, then an incorrect teacher sample.
    """
    groups: dict[str, list[dict]] = {}
    for sample in samples:
        prompt = str(sample.get("prompt") or "")
        response = str(sample.get("response") or "")
        if not prompt or not response:
            continue
        if "correct" not in sample:
            raise ValueError("preference sample is missing a correctness grade")
        groups.setdefault(prompt, []).append(sample)

    pairs = []
    for prompt, rows in groups.items():
        good = [row for row in rows if row.get("correct")]
        bad = [row for row in rows if not row.get("correct")]
        if not good or not bad:
            continue
        chosen = sorted(good, key=lambda row: SOURCE_RANK.get(str(row.get("source")), 9))[0]
        rejected = sorted(bad, key=lambda row: SOURCE_RANK.get(str(row.get("source")), 9), reverse=True)[0]
        # Prefer a student failure over a teacher failure when both exist.
        student_bad = [row for row in bad if row.get("source") == "student"]
        if student_bad:
            rejected = student_bad[0]
        pairs.append(
            {
                "prompt": prompt,
                "chosen": str(chosen["response"]),
                "rejected": str(rejected["response"]),
                "chosen_source": chosen.get("source"),
                "rejected_source": rejected.get("source"),
                "task": chosen.get("task") or rejected.get("task"),
                "answers": chosen.get("answers") or rejected.get("answers") or [],
                "correct_chosen": True,
                "correct_rejected": False,
            }
        )
    return pairs


def kto_rows_from_pairs(pairs: list[dict]) -> list[dict]:
    """Unpaired KTO rows: chosen label true, rejected label false."""
    rows = []
    for pair in pairs:
        rows.append(
            {
                "prompt": pair["prompt"],
                "completion": pair["chosen"],
                "label": True,
                "task": pair.get("task"),
                "answers": pair.get("answers") or [],
            }
        )
        rows.append(
            {
                "prompt": pair["prompt"],
                "completion": pair["rejected"],
                "label": False,
                "task": pair.get("task"),
                "answers": pair.get("answers") or [],
            }
        )
    return rows
