"""Extra screen factors. Pure helpers live here so tests do not load a model.

The factors are short and long teacher traces, multi-teacher selection,
Magpie query cleanup, NEFTune noise, EMA and checkpoint means, and replay
mixing. Teacher generation is the only place that turns thinking on.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

SHORT_COT_INSTRUCTION = (
    "Write a few brief steps. Then write a line that starts with Answer: "
    "and give the final value only."
)

# Magpie reads the chat template up to an empty user turn and lets the
# model write the user query. This is the Qwen / SmolLM ChatML prefix.
MAGPIE_USER_PREFIX = "<|im_start|>user\n"

LOCAL_TEACHERS = (
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
)

_PRETRAIN_LINES = (
    "The sun rises in the east and sets in the west.",
    "Water freezes at zero degrees Celsius.",
    "A triangle has three sides.",
    "Plants use light to make sugar.",
    "The Pacific Ocean is the largest ocean.",
    "Birds have feathers and most of them fly.",
    "A year has twelve months.",
    "Iron is a metal that rusts in damp air.",
    "The heart pumps blood through the body.",
    "Sound travels slower than light.",
    "A map shows places and the roads between them.",
    "Bees carry pollen from one flower to another.",
    "The moon reflects light from the sun.",
    "People write words to record what they know.",
    "A clock divides the day into hours and minutes.",
    "Rain falls when clouds hold more water than they can keep.",
)


def short_cot_prompt(prompt: str) -> str:
    """Ask the teacher for a few steps and a final Answer line."""
    return f"{prompt.rstrip()}\n{SHORT_COT_INSTRUCTION}"


def graded_answer(text: str) -> str:
    """The span the grader reads. This is the line after the last Answer: marker."""
    raw = text or ""
    lower = raw.lower()
    marker = "answer:"
    idx = lower.rfind(marker)
    if idx == -1:
        return raw.strip()
    span = raw[idx + len(marker) :].strip()
    for line in span.splitlines():
        if line.strip():
            return line.strip()
    return raw.strip()


def trace_within_cap(text: str, max_chars: int, max_tokens: int) -> bool:
    """True when a correct trace is inside the character cap and the token budget.

    The token budget counts whitespace-separated words. That matches the
    length knob without loading a tokenizer.
    """
    if not str(text or "").strip():
        return False
    if max_chars and len(text) > max_chars:
        return False
    if max_tokens and len(text.split()) > max_tokens:
        return False
    return True


def trim_trace(text: str, max_chars: int) -> str:
    """Trim a kept trace to the character cap and keep the Answer line."""
    raw = (text or "").strip()
    if max_chars <= 0 or len(raw) <= max_chars:
        return raw
    lower = raw.lower()
    idx = lower.rfind("answer:")
    if idx == -1:
        return raw[:max_chars].rstrip()
    tail = raw[idx:]
    if len(tail) >= max_chars:
        return tail[:max_chars].rstrip()
    room = max_chars - len(tail) - 1
    if room <= 0:
        return tail[:max_chars].rstrip()
    head = raw[:room].rstrip()
    if not head:
        return tail[:max_chars].rstrip()
    joined = f"{head}\n{tail}"
    if len(joined) > max_chars:
        return tail[:max_chars].rstrip()
    return joined


def _words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", (text or "").lower()))


def select_teacher_answer(
    candidates: list[dict],
    policy: str,
    ratio: float,
    gold: str,
    index: int = 0,
) -> dict | None:
    """Pick one teacher answer.

    ``mix`` uses ``ratio`` as the share of rows taken from the first teacher.
    ``correct`` keeps a correct answer and prefers the shortest one.
    ``closest`` keeps the answer with the most word overlap with ``gold``.
    """
    rows = [row for row in candidates if str(row.get("response") or "").strip()]
    if not rows:
        return None
    name = (policy or "mix").strip().lower()
    if name == "mix":
        if len(rows) == 1:
            return rows[0]
        share = min(1.0, max(0.0, float(ratio)))
        use_first = ((int(index) * 997) % 1000) < int(round(share * 1000))
        if use_first or share >= 1:
            return rows[0]
        if share <= 0:
            rest = rows[1:]
            return rest[int(index) % len(rest)]
        return rows[1 + (int(index) % (len(rows) - 1))]
    if name == "correct":
        good = [row for row in rows if row.get("correct")]
        if not good:
            return None
        return min(good, key=lambda row: (len(str(row["response"])), str(row.get("teacher") or "")))
    if name == "closest":
        gold_words = _words(gold)

        def rank(row: dict) -> tuple:
            overlap = len(_words(str(row["response"])) & gold_words)
            correct = 1 if row.get("correct") else 0
            return (overlap, correct, -len(str(row["response"])))

        return max(rows, key=rank)
    raise ValueError(f"unknown teacher policy {name}")


def is_router_teacher(name: str) -> bool:
    """Router model ids have no slash. Local HF ids do."""
    text = str(name or "").strip()
    return bool(text) and "/" not in text


def dedupe_queries(queries: list[str]) -> list[str]:
    """Drop blank and repeated queries. Comparison ignores case and extra spaces."""
    seen: set[str] = set()
    kept: list[str] = []
    for query in queries:
        key = " ".join(str(query or "").lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(str(query).strip())
    return kept


def extract_magpie_query(text: str) -> str:
    """Take the user text the model wrote after the empty user turn."""
    raw = (text or "").strip()
    for stop in ("<|im_end|>", "<|im_start|>", "<|assistant|>"):
        if stop in raw:
            raw = raw.split(stop, 1)[0]
    raw = raw.strip()
    if "\n\n" in raw:
        raw = raw.split("\n\n", 1)[0].strip()
    return raw


def drop_contaminated(queries: list[str], forbidden: list[str], n: int = 8) -> list[str]:
    """Drop queries that share an n-gram or an exact query with forbidden text."""
    if not queries or not forbidden:
        return list(queries)
    from experiments.distill.readiness import contaminated_indexes

    bad = contaminated_indexes(queries, forbidden, n=n)
    return [query for i, query in enumerate(queries) if i not in bad]


def read_forbidden_file(path: Path | None) -> list[str]:
    if path is None or not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(line)
    return rows


def neftune_noise(embeds, alpha: float):
    """Add NEFTune noise. Scale is alpha / sqrt(sequence length * hidden size)."""
    if alpha is None or float(alpha) == 0.0:
        return embeds
    import torch

    seq = int(embeds.size(1))
    hidden = int(embeds.size(-1))
    denom = math.sqrt(max(1, seq * hidden))
    scale = float(alpha) / denom
    return embeds + torch.randn_like(embeds) * scale


def ema_update(ema: dict, params: dict, decay: float) -> dict:
    """One EMA step. ``decay`` is the weight on the previous average."""
    if not 0.0 <= float(decay) <= 1.0:
        raise ValueError(f"ema decay must be in [0, 1], got {decay}")
    out = {}
    for name, value in params.items():
        previous = ema[name]
        out[name] = previous * float(decay) + value * (1.0 - float(decay))
    return out


def average_state_dicts(states: list[dict]) -> dict:
    """Element-wise mean of state dicts that share keys."""
    if not states:
        return {}
    import torch

    keys = list(states[0].keys())
    count = float(len(states))
    averaged = {}
    for key in keys:
        total = None
        for state in states:
            value = state[key]
            if not torch.is_tensor(value):
                value = torch.tensor(value)
            total = value.clone().float() if total is None else total + value.float()
        averaged[key] = total / count
    return averaged


def mix_replay(train_rows: list[dict], replay_rows: list[dict], ratio: float) -> list[dict]:
    """Append replay rows so they are about ``ratio`` of the mixed list.

    A ratio of 0.2 means about one replay row for every four train rows.
    """
    train = list(train_rows)
    replay = list(replay_rows)
    share = float(ratio or 0.0)
    if share <= 0 or not replay:
        return train
    if share >= 1:
        return replay
    n_replay = int(round(len(train) * share / (1.0 - share)))
    n_replay = max(1, n_replay) if train else len(replay)
    picked = [replay[i % len(replay)] for i in range(n_replay)]
    return train + picked


def decontaminate_rows(rows: list[dict], forbidden: list[str], n: int = 8) -> list[dict]:
    """Drop replay rows whose prompt or answer overlaps forbidden text."""
    if not rows or not forbidden:
        return list(rows)
    from experiments.distill.readiness import contaminated_indexes

    texts = [f"{row.get('prompt', '')}\n{row.get('response', '')}" for row in rows]
    bad = contaminated_indexes(texts, forbidden, n=n)
    return [row for i, row in enumerate(rows) if i not in bad]


def pretrain_rows(n: int, seed: int = 0) -> list[dict]:
    """Local pretraining-style text. No download."""
    count = max(0, int(n))
    rows = []
    offset = int(seed) % len(_PRETRAIN_LINES)
    for i in range(count):
        text = _PRETRAIN_LINES[(offset + i) % len(_PRETRAIN_LINES)]
        rows.append(
            {
                "prompt": "Continue the text.",
                "response": text,
                "source": "pretrain",
                "correct": True,
                "task": "pretrain",
            }
        )
    return rows


def smoltalk_row(record: dict) -> dict | None:
    """One SmolTalk message pair. A row without both sides is dropped."""
    messages = record.get("messages") or []
    user = ""
    answer = ""
    for message in messages:
        role = str(message.get("role") or "")
        content = str(message.get("content") or "").strip()
        if role == "user" and content and not user:
            user = content
        elif role == "assistant" and content and not answer:
            answer = content
    if not user or not answer:
        return None
    return {
        "prompt": user,
        "response": answer,
        "source": "smoltalk",
        "correct": True,
        "task": "smoltalk",
    }


def load_replay_rows(source: str, n: int, seed: int = 0, path: Path | None = None) -> list[dict]:
    """Replay rows from local text, a jsonl file, or SmolTalk."""
    name = (source or "pretrain").strip().lower()
    if path is not None and Path(path).exists():
        import json

        rows = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "messages" in record:
                parsed = smoltalk_row(record)
            else:
                parsed = {
                    "prompt": str(record.get("prompt") or record.get("instruction") or ""),
                    "response": str(record.get("response") or record.get("output") or ""),
                    "source": name,
                    "correct": True,
                    "task": name,
                }
            if parsed and parsed.get("prompt") and parsed.get("response"):
                rows.append(parsed)
            if len(rows) >= n:
                break
        return rows
    if name == "pretrain":
        return pretrain_rows(n, seed=seed)
    if name == "smoltalk":
        from datasets import load_dataset

        dataset = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        rows = []
        skipped = 0
        for record in dataset:
            if skipped < int(seed):
                skipped += 1
                continue
            parsed = smoltalk_row(record)
            if parsed is None:
                continue
            rows.append(parsed)
            if len(rows) >= max(1, int(n)):
                break
        if not rows:
            raise RuntimeError("SmolTalk returned no replay rows")
        return rows
    raise ValueError(f"unknown replay source {source}")
