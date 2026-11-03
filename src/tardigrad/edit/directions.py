"""Contrastive directions and a validation sweep over steering strength.

Directions are fit on train items and judged on validation items.
``run_on`` contrasts a prompt whose demonstrations continue into another
``Input:`` with the same prompt left alone. The last-token residual is
identical when the prefix matches, so the contrast has to be in the prompt.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import HookSession, decoder_layers
from tardigrad.edit.localize import sequence_score
from tardigrad.edit.prompts import render_generation_prompt


def _contrast(positive: list[Tensor], negative: list[Tensor]) -> tuple[Tensor, float, float]:
    if not positive or not negative:
        raise ValueError("a direction needs both sides of the contrast")
    pos = torch.stack(positive).mean(dim=0)
    neg = torch.stack(negative).mean(dim=0)
    diff = pos - neg
    scale = float(torch.linalg.vector_norm(diff))
    denom = float(torch.linalg.vector_norm(pos) + torch.linalg.vector_norm(neg))
    relative = scale / denom if denom > 1e-8 else 0.0
    if scale < 1e-8:
        return diff, scale, relative
    return diff / scale, scale, relative


def mean_difference(positive: list[Tensor], negative: list[Tensor]) -> Tensor:
    unit, _scale, _relative = _contrast(positive, negative)
    return unit


def _last_token_states(model: nn.Module, input_ids: Tensor, ledger: PassLedger) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
    layers = decoder_layers(model)
    residual: dict[int, Tensor] = {}
    mlp: dict[int, Tensor] = {}
    session = HookSession()

    def layer_hook(index):
        def post(module, args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            residual[index] = hidden.detach()[0, -1].float().cpu()
            return output

        return post

    def mlp_hook(index):
        def post(module, args, output, index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            mlp[index] = hidden.detach()[0, -1].float().cpu()
            return output

        return post

    for index, layer in enumerate(layers):
        session.add(layer.register_forward_hook(layer_hook(index)))
        session.add(layer.mlp.register_forward_hook(mlp_hook(index)))
    try:
        ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        ids = ids.to(next(model.parameters()).device)
        with torch.no_grad():
            model(input_ids=ids)
        ledger.note_forward(int(ids.numel()))
    finally:
        session.close()
    return residual, mlp


def fit_direction(
    model: nn.Module,
    positive_ids: list[Tensor],
    negative_ids: list[Tensor],
    ledger: PassLedger,
) -> dict[str, Tensor]:
    """Unit mean-difference at the last token, per layer, residual and MLP."""
    pos_r: dict[int, list[Tensor]] = {}
    pos_m: dict[int, list[Tensor]] = {}
    neg_r: dict[int, list[Tensor]] = {}
    neg_m: dict[int, list[Tensor]] = {}
    for ids in positive_ids:
        residual, mlp = _last_token_states(model, ids, ledger)
        for layer, value in residual.items():
            pos_r.setdefault(layer, []).append(value)
            pos_m.setdefault(layer, []).append(mlp[layer])
    for ids in negative_ids:
        residual, mlp = _last_token_states(model, ids, ledger)
        for layer, value in residual.items():
            neg_r.setdefault(layer, []).append(value)
            neg_m.setdefault(layer, []).append(mlp[layer])
    layers = sorted(set(pos_r) & set(neg_r))
    residual_rows = []
    residual_scale = []
    residual_relative = []
    mlp_rows = []
    mlp_scale = []
    mlp_relative = []
    for layer in layers:
        unit, scale, relative = _contrast(pos_r[layer], neg_r[layer])
        residual_rows.append(unit)
        residual_scale.append(scale)
        residual_relative.append(relative)
        unit, scale, relative = _contrast(pos_m[layer], neg_m[layer])
        mlp_rows.append(unit)
        mlp_scale.append(scale)
        mlp_relative.append(relative)
    return {
        "layers": torch.tensor(layers),
        "residual": torch.stack(residual_rows),
        "mlp": torch.stack(mlp_rows),
        "residual_scale": torch.tensor(residual_scale),
        "mlp_scale": torch.tensor(mlp_scale),
        "residual_relative": torch.tensor(residual_relative),
        "mlp_relative": torch.tensor(mlp_relative),
    }


def induce_runon_prompt(prompt: str) -> str:
    """Add an extra Input/Output turn after every completed demonstration."""
    chunks = prompt.split("\n\n")
    rewritten = []
    for chunk in chunks:
        rewritten.append(chunk)
        completed = "\nOutput:" in chunk and not chunk.rstrip().endswith("Output:")
        if completed:
            rewritten.append("Input: narg obex\nOutput: obex narg")
    return "\n\n".join(rewritten)


def top_layers(directions: Tensor, count: int) -> list[int]:
    norms = torch.linalg.vector_norm(directions, dim=-1)
    order = torch.argsort(norms, descending=True)
    chosen = []
    for index in order.tolist():
        if float(norms[index]) < 1e-4:
            continue
        chosen.append(int(index))
        if len(chosen) >= count:
            break
    return chosen


def steering_hook(model: nn.Module, layers: list[int], direction_by_layer: dict[int, Tensor], alpha: float) -> HookSession:
    session = HookSession()
    decoder = decoder_layers(model)

    def make(index: int):
        direction = direction_by_layer[index]

        def post(module, args, output, direction=direction):
            hidden = output[0] if isinstance(output, tuple) else output
            vector = direction.to(device=hidden.device, dtype=hidden.dtype)
            updated = hidden + float(alpha) * vector.view(1, 1, -1)
            if isinstance(output, tuple):
                return (updated,) + tuple(output[1:])
            return updated

        return post

    for index in layers:
        session.add(decoder[index].register_forward_hook(make(index)))
    return session


def generate_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    *,
    max_new: int,
    ledger: PassLedger,
    use_chat_template: bool = False,
) -> str:
    device = next(model.parameters()).device
    rendered = render_generation_prompt(tokenizer, prompt, use_chat=use_chat_template)
    encoded = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=512)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    previous = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    try:
        output = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=pad_id,
        )
    finally:
        if previous is not None:
            model.config.use_cache = previous
    width = int(encoded["input_ids"].shape[1])
    new_tokens = output[0, width:]
    ledger.note_forward(int(encoded["input_ids"].numel() + new_tokens.numel()), passes=1 + int(new_tokens.numel()))
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def runs_past_answer(completion: str) -> bool:
    return "Input:" in completion


def sweep_steering(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    gold_batches: list,
    direction_by_layer: dict[int, Tensor],
    layers: list[int],
    alphas: list[float],
    ledger: PassLedger,
    *,
    max_new: int,
) -> list[dict]:
    """Validation sweep. ``alpha`` multiplies the harmful direction."""
    rows = []
    was_training = model.training
    model.eval()
    for alpha in alphas:
        session = steering_hook(model, layers, direction_by_layer, alpha) if alpha != 0.0 and layers else None
        try:
            completions = [generate_text(model, tokenizer, prompt, max_new=max_new, ledger=ledger) for prompt in prompts]
            rate = sum(runs_past_answer(text) for text in completions) / len(completions) if completions else 0.0
            logprobs = [
                float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
                for item in gold_batches
            ]
        finally:
            if session is not None:
                session.close()
        rows.append(
            {
                "alpha": float(alpha),
                "layers": list(layers),
                "run_on_rate": float(rate),
                "gold_logprob": sum(logprobs) / len(logprobs) if logprobs else 0.0,
                "n": len(prompts),
            }
        )
    model.train(was_training)
    return rows


def choose_alpha(rows: list[dict], *, logprob_tolerance: float = 0.05) -> float:
    """Pick the alpha that lowers run-on without a large gold-logprob drop.

    Alpha 0 is the baseline. A negative alpha subtracts the harmful direction.
    """
    if not rows:
        return 0.0
    base = min(rows, key=lambda row: abs(float(row["alpha"])))
    base_lp = float(base["gold_logprob"])
    candidates = [row for row in rows if float(row["alpha"]) <= 0.0]
    candidates = [row for row in candidates if float(row["gold_logprob"]) >= base_lp - logprob_tolerance]
    if not candidates:
        return 0.0
    best = min(candidates, key=lambda row: (float(row["run_on_rate"]), float(row["alpha"])))
    return float(best["alpha"])


def contrast_ids(tokenizer, texts_pos: list[str], texts_neg: list[str], *, max_length: int) -> tuple[list[Tensor], list[Tensor]]:
    def encode(text: str) -> Tensor:
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        if len(ids) < 2:
            ids = ids + [tokenizer.eos_token_id or 0]
        return torch.tensor(ids, dtype=torch.long)

    return [encode(text) for text in texts_pos], [encode(text) for text in texts_neg]


def build_behavior_texts(
    behavior: str,
    prompts: list[str],
    answers: list[str],
    corrupted: list[str],
) -> tuple[list[str], list[str]]:
    """Return (positive, reference) strings for one contrast."""
    if behavior == "run_on":
        return [induce_runon_prompt(prompt) for prompt in prompts], list(prompts)
    if behavior == "success":
        positive = [f"{prompt} {answer}" for prompt, answer in zip(prompts, answers)]
        negative = [f"{prompt} {wrong}" for prompt, wrong in zip(prompts, corrupted)]
        return positive, negative
    if behavior == "format":
        positive = [f"{prompt} {answer}" for prompt, answer in zip(prompts, answers)]
        negative = [
            f"{prompt} I think the answer might be {answer}, and then more words."
            for prompt, answer in zip(prompts, answers)
        ]
        return positive, negative
    raise ValueError(f"unknown behavior: {behavior}")


def fit_behaviors(
    model: nn.Module,
    tokenizer,
    behaviors: list[str],
    train_prompts: list[str],
    train_answers: list[str],
    train_corrupted: list[str],
    ledger: PassLedger,
    *,
    max_length: int,
) -> dict[str, dict[str, Tensor]]:
    fitted = {}
    for behavior in behaviors:
        positive, negative = build_behavior_texts(behavior, train_prompts, train_answers, train_corrupted)
        pos_ids, neg_ids = contrast_ids(tokenizer, positive, negative, max_length=max_length)
        fitted[behavior] = fit_direction(model, pos_ids, neg_ids, ledger)
    return fitted
