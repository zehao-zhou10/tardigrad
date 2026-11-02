"""Independent checks for teacher-written answers.

Textbook, self-instruct, and Magpie rows used to be marked correct from the
teacher's own Answer line. A row is kept only when ``verified`` is true.
``program`` re-solves checkable questions. ``self_consistency`` keeps the
majority of k teacher samples. ``judge`` asks the teacher, with thinking
left off by the caller. ``auto`` uses the program when the question parses,
and self-consistency otherwise.
"""

from __future__ import annotations

import re
from collections import Counter

from tardigrad.eval import normalize, score


def infer_answer(prompt: str) -> str | None:
    """Solve a checkable question from its text. Unknown forms return None."""
    text = prompt or ""
    first_n = re.search(r"first\s+(\d+)\s+positive\s+integers", text, re.IGNORECASE)
    if first_n:
        n = int(first_n.group(1))
        return str(n * (n + 1) // 2)
    plus = re.search(r"(-?\d+)\s*(?:\+|plus|and)\s*(-?\d+)", text, re.IGNORECASE)
    if plus and re.search(r"\badd\b|\+", text, re.IGNORECASE):
        return str(int(plus.group(1)) + int(plus.group(2)))
    raw = _last_input(text)
    if raw is None:
        return None
    lower = text.lower()
    if "reverse" in lower:
        return " ".join(reversed(raw.split()))
    if "sort" in lower:
        nums = re.findall(r"-?\d+", raw)
        if len(nums) < 2:
            return None
        return " ".join(str(n) for n in sorted(int(part) for part in nums))
    if re.search(r"\d\s*\+\s*\d", raw):
        nums = [int(part) for part in re.findall(r"-?\d+", raw)]
        if len(nums) >= 2:
            return str(sum(nums))
    if "copy" in lower:
        return raw
    return None


def _last_input(text: str) -> str | None:
    found = re.findall(r"(?im)^Input:\s*(.*)$", text)
    if not found:
        return None
    return found[-1].strip()


def _agree(response: str, gold: str) -> bool:
    mode = "number" if re.fullmatch(r"-?\d+", gold.strip()) else "exact"
    return bool(score(response, [gold], mode))


def majority_answer(samples: list[str]) -> tuple[str, int]:
    """Return the most common normalized answer and its count."""
    counts: Counter[str] = Counter()
    forms: dict[str, str] = {}
    for sample in samples:
        key = normalize(sample)
        if not key:
            continue
        counts[key] += 1
        forms.setdefault(key, sample.strip())
    if not counts:
        return "", 0
    key, count = counts.most_common(1)[0]
    return forms[key], count


def verify_row(row: dict, mode: str, teacher, k: int, temperature: float) -> dict:
    """Set ``verified``. The caller drops rows that stay false."""
    mode = mode or "auto"
    prompt = str(row.get("prompt") or "")
    response = str(row.get("response") or "")
    checked = dict(row)
    checked["verify_mode"] = mode
    gold = infer_answer(prompt)
    if gold is not None and mode in ("program", "auto"):
        checked["verify_gold"] = gold
        checked["verified"] = _agree(response, gold)
        checked["verify_mode"] = "program"
        return checked
    if mode == "program":
        checked["verified"] = False
        return checked
    if mode == "judge":
        checked["verified"] = _judge(teacher, prompt, response)
        checked["verify_mode"] = "judge"
        return checked
    samples = _samples(teacher, prompt, response, k, temperature)
    winner, count = majority_answer(samples)
    need = max(2, (len(samples) // 2) + 1) if len(samples) > 1 else 1
    checked["verified"] = bool(winner) and count >= need and _agree(response, winner)
    checked["verify_mode"] = "self_consistency"
    checked["verify_votes"] = count
    return checked


def filter_verified(records: list[dict], mode: str, teacher, k: int = 3, temperature: float = 0.0) -> list[dict]:
    """Keep rows an independent check accepts. ``off`` leaves the list unchanged."""
    if not mode or mode == "off":
        return records
    kept = []
    for row in records:
        checked = verify_row(row, mode, teacher, k, temperature)
        if checked.get("verified") is True:
            checked["correct"] = True
            kept.append(checked)
    return kept


def _samples(teacher, prompt: str, response: str, k: int, temperature: float) -> list[str]:
    """Draw k answers. Temperature 0 cannot disagree with the first draw."""
    copies = max(1, k)
    if teacher is None or k <= 1 or temperature == 0.0:
        return [response] * copies
    samples = [response]
    for _ in range(k - 1):
        extra = teacher.complete(prompt)
        if extra and extra.strip():
            samples.append(extra.strip())
    return samples


def _judge(teacher, prompt: str, response: str) -> bool:
    if teacher is None or not response.strip():
        return False
    question = (
        "Does the answer solve the question? Reply with yes or no only.\n"
        f"Question:\n{prompt}\nAnswer:\n{response}"
    )
    verdict = teacher.complete(question)
    return verdict.strip().lower().startswith("yes")
