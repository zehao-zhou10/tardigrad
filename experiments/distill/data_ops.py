"""Data filters that do not invent labels.

Difficulty and curriculum use grades already stored on the rows.
Rewrite, textbook, and self-instruct prompts are sent to the teacher.
A row is kept only when the existing grader accepts it, then the screen
decontaminates the file the same way as other training data.
"""

from __future__ import annotations


def difficulty_filter(records: list[dict], keep: str = "learnable") -> list[dict]:
    """Keep rows by teacher and student success.

    ``learnable``: teacher correct and student wrong.
    ``hard``: teacher wrong.
    ``easy``: teacher correct.
    Rows missing either grade are dropped, not guessed.
    """
    if keep not in ("learnable", "hard", "easy"):
        raise ValueError(f"unknown difficulty keep={keep}")
    kept = []
    for row in records:
        if "teacher_correct" not in row or "student_correct" not in row:
            continue
        teacher_ok = bool(row["teacher_correct"])
        student_ok = bool(row["student_correct"])
        if keep == "learnable" and teacher_ok and not student_ok:
            kept.append(row)
        elif keep == "hard" and not teacher_ok:
            kept.append(row)
        elif keep == "easy" and teacher_ok:
            kept.append(row)
    return kept


def curriculum_order(records: list[dict]) -> list[dict]:
    """Easy prompts first: teacher successes, then lower difficulty, then shorter prompts."""

    def key(row: dict):
        teacher_ok = row.get("teacher_correct")
        # Unknown grades sort after known successes.
        rank = 0 if teacher_ok is True else 1 if teacher_ok is False else 2
        difficulty = int(row.get("difficulty") or 0)
        return (rank, difficulty, len(str(row.get("prompt") or "")))

    return sorted(records, key=key)


def rewrite_prompt(prompt: str, answer: str) -> str:
    return (
        "Rewrite the answer so a small student can imitate it. "
        "Keep the same final answer. Use one short line.\n"
        f"Question:\n{prompt}\nAnswer:\n{answer}"
    )


def textbook_prompt(task: str, n: int = 1) -> str:
    return (
        f"Write {n} short {task} exercise(s) a student can solve. "
        "For each one, give Question: and Answer: on their own lines. "
        "The answer must be the checkable final value only."
    )


def self_instruct_prompt(prompt: str, answer: str) -> str:
    return (
        "Write a new question with the same kind of answer as the example. "
        "Do not copy the example wording. End with Answer: and the final value.\n"
        f"Example question:\n{prompt}\nExample answer:\n{answer}"
    )


def parse_qa_block(text: str) -> list[dict]:
    """Pull Question/Answer pairs out of a teacher reply. Unparsed text is dropped."""
    rows = []
    question = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().startswith("question:"):
            question = line.split(":", 1)[1].strip()
        elif line.lower().startswith("answer:") and question:
            answer = line.split(":", 1)[1].strip()
            if question and answer:
                rows.append({"prompt": question, "response": answer})
            question = None
    return rows
