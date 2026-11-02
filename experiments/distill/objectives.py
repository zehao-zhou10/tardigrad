"""Losses for distillation, preference, and sequence-level objectives.

These functions are the math used by the trainers. They do not load a model.
"""

from __future__ import annotations

import math


def _torch():
    import torch
    return torch


def reverse_kl(student_log, teacher_log):
    """KL(student || teacher). ``kl_divergence`` in train.py is KL(p || q) with log p, log q."""
    from experiments.distill.train import kl_divergence

    return kl_divergence(student_log, teacher_log)


def skew_kl(teacher_log, student_log, skew: float = 0.1):
    """DistiLLM skew KL: KL(teacher || (1-skew) * teacher + skew * student).

    ``skew`` is in (0, 1). The mixture is in probability space, then logged.
    """
    from experiments.distill.train import kl_divergence, mixture_log_probs

    if not 0.0 < float(skew) < 1.0:
        raise ValueError("skew must be between 0 and 1")
    mixed = mixture_log_probs(teacher_log, student_log, beta=1.0 - float(skew))
    return kl_divergence(teacher_log, mixed)


def sequence_reverse_kl(student_log, teacher_log, mask):
    """Mean token reverse KL on response positions (MiniLLM-style sequence KD)."""
    torch = _torch()
    active = mask.to(dtype=torch.bool)
    if int(active.sum().item()) == 0:
        return student_log.sum() * 0.0
    return reverse_kl(student_log[active], teacher_log[active])


def hidden_match(student_h, teacher_h, projection=None):
    """MSE between hidden states. ``projection`` maps student width onto teacher width."""
    torch = _torch()
    if projection is not None:
        student_h = student_h @ projection
    if student_h.shape[-1] != teacher_h.shape[-1]:
        raise ValueError(
            f"hidden widths differ ({student_h.shape[-1]} vs {teacher_h.shape[-1]}); pass a projection"
        )
    return torch.nn.functional.mse_loss(student_h.float(), teacher_h.float())


def attention_match(student_attn, teacher_attn, query_mask=None):
    """MSE of attention maps after averaging heads down to a shared head count.

    ``query_mask`` is true on response positions. Prompt and pad queries are
    indexed out of the mean. A mask one shorter than the sequence drops the
    final query, which has no next-token label.
    """
    torch = _torch()
    # Expect [B, H, T, T]
    heads = min(student_attn.size(1), teacher_attn.size(1))
    left = _pool_heads(student_attn, heads)
    right = _pool_heads(teacher_attn, heads)
    if query_mask is None:
        return torch.nn.functional.mse_loss(left.float(), right.float())
    mask = query_mask.to(dtype=torch.bool)
    queries = left.size(-2)
    if mask.size(-1) == queries - 1:
        left = left[:, :, :-1, :]
        right = right[:, :, :-1, :]
    elif mask.size(-1) != queries:
        raise ValueError(f"attention query mask length {mask.size(-1)} does not match {queries}")
    if int(mask.sum().item()) == 0:
        return left.sum() * 0.0
    left_q = left.permute(0, 2, 1, 3)[mask]
    right_q = right.permute(0, 2, 1, 3)[mask]
    return torch.nn.functional.mse_loss(left_q.float(), right_q.float())


def _pool_heads(attn, heads: int):
    torch = _torch()
    current = attn.size(1)
    if current == heads:
        return attn
    # Average contiguous groups of heads. The last group absorbs the remainder.
    bounds = [int(round(i * current / heads)) for i in range(heads + 1)]
    groups = []
    for start, end in zip(bounds, bounds[1:]):
        end = max(end, start + 1)
        groups.append(attn[:, start:end].mean(dim=1, keepdim=True))
    return torch.cat(groups, dim=1)


def mean_logprob(token_logprob, mask):
    """Length-normalized mean log probability. ``mask`` is 1 on response tokens."""
    torch = _torch()
    weights = mask.to(dtype=token_logprob.dtype)
    denom = weights.sum(dim=-1).clamp(min=1.0)
    return (token_logprob * weights).sum(dim=-1) / denom


def simpo_loss(chosen_logprob, rejected_logprob, beta: float = 2.0, gamma: float = 1.0):
    """SimPO: -log sigmoid(beta * (log pi_w - log pi_l) - gamma).

    Inputs are length-normalized sequence log probabilities, shape [B].
    """
    torch = _torch()
    logits = float(beta) * (chosen_logprob - rejected_logprob) - float(gamma)
    return -torch.nn.functional.logsigmoid(logits).mean()


def orpo_loss(chosen_logprob, rejected_logprob, chosen_nll, beta: float = 0.1):
    """ORPO: supervised NLL on the chosen sequence plus an odds-ratio term.

    Log probabilities are length-normalized. Odds use the sequence probability.
    """
    torch = _torch()
    # p / (1-p) in log space. Clamp away from 0 and 1.
    def _log_odds(logp):
        p = logp.exp().clamp(1e-6, 1.0 - 1e-6)
        return torch.log(p) - torch.log1p(-p)

    odds = _log_odds(chosen_logprob) - _log_odds(rejected_logprob)
    pref = -torch.nn.functional.logsigmoid(odds).mean()
    return chosen_nll.mean() + float(beta) * pref


def response_mask(labels, prompt_lens):
    """Boolean mask over shifted labels: response tokens only, pads excluded."""
    torch = _torch()
    shift = labels[..., 1:]
    active = shift != -100
    if prompt_lens is None:
        return active
    pl = prompt_lens if torch.is_tensor(prompt_lens) else torch.tensor(prompt_lens, device=active.device)
    pl = pl.to(active.device)
    for row in range(active.size(0)):
        start = max(0, int(pl[row].item()) - 1)
        if start > 0:
            active[row, :start] = False
    return active
