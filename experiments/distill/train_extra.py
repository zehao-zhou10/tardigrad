"""Trainers for objectives that TRL 1.16 does not ship as a single class.

TRL here provides DPO, KTO, and GRPO. It does not provide ORPO, SimPO, or PPO.
ORPO and SimPO are implemented from their losses. PPO is not implemented.
"""

from __future__ import annotations

from experiments.distill.objectives import (
    attention_match,
    hidden_match,
    mean_logprob,
    orpo_loss,
    response_mask,
    reverse_kl,
    sequence_reverse_kl,
    simpo_loss,
    skew_kl,
)
from experiments.distill.train import aligned_prompt_len


def _token_logprobs(logits, input_ids):
    import torch

    logp = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    target = input_ids[:, 1:].unsqueeze(-1)
    return logp.gather(-1, target).squeeze(-1)


class PairTrainer:
    """Build a Trainer subclass bound to one preference loss."""

    @staticmethod
    def dataset(records, tokenizer, max_length: int):
        rows = []
        for record in records:
            prompt = str(record["prompt"])
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"]
            row = {}
            for key, field in (("chosen", "chosen"), ("rejected", "rejected")):
                text = prompt + str(record[field])
                ids = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"]
                row[f"{key}_ids"] = ids
                row[f"{key}_prompt_len"] = aligned_prompt_len(ids, prompt_ids)
            rows.append(row)
        return rows

    @staticmethod
    def collator(pad_id: int):
        import torch

        def _collate(features):
            def pad(key):
                seqs = [list(row[key]) for row in features]
                width = max(len(seq) for seq in seqs)
                out = [seq + [pad_id] * (width - len(seq)) for seq in seqs]
                return torch.tensor(out, dtype=torch.long)

            return {
                "chosen_ids": pad("chosen_ids"),
                "rejected_ids": pad("rejected_ids"),
                "chosen_prompt_len": torch.tensor([int(row["chosen_prompt_len"]) for row in features]),
                "rejected_prompt_len": torch.tensor([int(row["rejected_prompt_len"]) for row in features]),
            }

        return _collate

    @staticmethod
    def make(trainer_cls, loss_name: str, beta: float, gamma: float):
        class _Trainer(trainer_cls):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                import torch

                device = next(model.parameters()).device
                chosen = inputs["chosen_ids"].to(device)
                rejected = inputs["rejected_ids"].to(device)
                chosen_out = model(input_ids=chosen, attention_mask=(chosen != self.pad_id).long())
                rejected_out = model(input_ids=rejected, attention_mask=(rejected != self.pad_id).long())
                c_lp = _token_logprobs(chosen_out.logits, chosen)
                r_lp = _token_logprobs(rejected_out.logits, rejected)
                c_mask = response_mask(_labels(chosen, self.pad_id), inputs["chosen_prompt_len"])
                r_mask = response_mask(_labels(rejected, self.pad_id), inputs["rejected_prompt_len"])
                c_mean = mean_logprob(c_lp, c_mask)
                r_mean = mean_logprob(r_lp, r_mask)
                if loss_name == "simpo":
                    loss = simpo_loss(c_mean, r_mean, beta=beta, gamma=gamma)
                elif loss_name == "orpo":
                    nll = -(c_lp * c_mask.to(c_lp.dtype)).sum() / c_mask.to(c_lp.dtype).sum().clamp(min=1.0)
                    loss = orpo_loss(c_mean, r_mean, nll, beta=beta)
                else:
                    raise RuntimeError(f"unknown pair loss {loss_name}")
                return (loss, chosen_out) if return_outputs else loss

        return _Trainer


def _labels(input_ids, pad_id: int):
    import torch

    labels = input_ids.clone()
    labels[labels == pad_id] = -100
    return labels


def kd_variant_loss(name: str, student_logits, teacher_logits, labels, prompt_lens, alpha: float, skew: float):
    """Forward the named KD variant. Returns a scalar loss."""
    import torch
    from experiments.distill.train import compute_kd_loss, kl_divergence

    if name == "logit_kd":
        return compute_kd_loss(student_logits, teacher_logits, labels, alpha=alpha, prompt_lens=prompt_lens)
    mask = response_mask(labels, prompt_lens)
    s_log = torch.nn.functional.log_softmax(student_logits[:, :-1, :], dim=-1)
    t_log = torch.nn.functional.log_softmax(teacher_logits[:, :-1, :], dim=-1)
    if name == "reverse_kl":
        kd = reverse_kl(s_log[mask], t_log[mask]) if int(mask.sum()) else s_log.sum() * 0
    elif name == "skew_kl":
        kd = skew_kl(t_log[mask], s_log[mask], skew=skew) if int(mask.sum()) else s_log.sum() * 0
    elif name == "seq_kd":
        kd = sequence_reverse_kl(s_log, t_log, mask)
    else:
        raise RuntimeError(f"unknown kd variant {name}")
    # CE on the student, same mix weight as forward KD.
    shift_labels = labels[:, 1:]
    ce = torch.nn.functional.cross_entropy(student_logits[:, :-1, :][mask], shift_labels[mask])
    return alpha * ce + (1.0 - alpha) * kd


def hidden_kd_loss(student_out, teacher_out, labels, prompt_lens, projection, alpha: float):
    """Match last hidden states, and attention maps when both models return them."""
    import torch
    from experiments.distill.train import compute_kd_loss

    s_h = student_out.hidden_states[-1][:, :-1, :]
    t_h = teacher_out.hidden_states[-1][:, :-1, :]
    mask = response_mask(labels, prompt_lens)
    if int(mask.sum().item()) == 0:
        match = s_h.sum() * 0.0
    else:
        match = hidden_match(s_h[mask], t_h[mask], projection=projection)
    attn = None
    if getattr(student_out, "attentions", None) and getattr(teacher_out, "attentions", None):
        attn = attention_match(
            student_out.attentions[-1], teacher_out.attentions[-1], query_mask=mask
        )
        match = match + attn
    # Keep a CE term so the student still fits the response tokens.
    ce = compute_kd_loss(student_out.logits, teacher_out.logits, labels, alpha=1.0, prompt_lens=prompt_lens)
    return alpha * ce + (1.0 - alpha) * match, attn is not None


def grpo_reward(prompts, completions, answers=None, task=None, **kwargs):
    """1 when the existing grader accepts the completion, else 0.

    ``answers`` comes from the train rows. Eval items are not in this set.
    """
    from tardigrad.eval import TASK_MATCH, score

    rewards = []
    answer_rows = list(answers or [])
    task_rows = list(task or [])
    for index, completion in enumerate(completions):
        text = _graded_completion(_completion_text(completion))
        gold = answer_rows[index] if index < len(answer_rows) else []
        if isinstance(gold, str):
            gold = [gold]
        name = task_rows[index] if index < len(task_rows) else ""
        mode = TASK_MATCH.get(str(name), "contains")
        rewards.append(1.0 if gold and score(text, gold, mode) else 0.0)
    return rewards


def _graded_completion(text: str) -> str:
    """Score the Answer line when the trace has one, else the first line."""
    raw = text or ""
    if "answer:" in raw.lower():
        from experiments.distill.augment import graded_answer

        return graded_answer(raw)
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
    return str(completion)


def self_distill_loss(student_logits, ref_logits, labels, prompt_lens, alpha: float, temperature: float = 1.0):
    """Born-again loss: CE plus KL(earlier || student) on response tokens.

    The reference logits come from a frozen earlier checkpoint, not from a
    separate teacher model. Temperature scales the soft targets. The KL term
    is multiplied by temperature squared, the usual soft-label correction.
    """
    import torch
    from experiments.distill.train import kl_divergence

    temp = max(float(temperature), 1e-6)
    mask = response_mask(labels, prompt_lens)
    s_log = torch.nn.functional.log_softmax(student_logits[:, :-1, :] / temp, dim=-1)
    r_log = torch.nn.functional.log_softmax(ref_logits[:, :-1, :] / temp, dim=-1)
    if int(mask.sum().item()) == 0:
        kd = s_log.sum() * 0.0
        ce = s_log.sum() * 0.0
    else:
        kd = kl_divergence(r_log[mask], s_log[mask]) * (temp * temp)
        shift_labels = labels[:, 1:]
        ce = torch.nn.functional.cross_entropy(student_logits[:, :-1, :][mask], shift_labels[mask])
    return float(alpha) * ce + (1.0 - float(alpha)) * kd


def star_keep(records: list[dict]) -> list[dict]:
    """STaR: keep rationales the grader already marked correct."""
    kept = []
    for row in records:
        if row.get("correct") is True and row.get("response"):
            kept.append(
                {
                    "prompt": row["prompt"],
                    "response": row["response"],
                    "task": row.get("task"),
                    "answers": row.get("answers") or [],
                    "source": "student",
                    "correct": True,
                }
            )
    return kept
