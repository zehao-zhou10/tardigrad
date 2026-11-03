"""Short numeric cards for heads and MLPs.

Cards reuse the ablation means from ``localize``. Token, snippet, attention,
direction, and interaction fields are computed here. No teacher is loaded.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import (
    Component,
    capture_activations,
    decoder_layers,
    model_dims,
    patch_activation,
)
from tardigrad.edit.localize import TokenBatch, sequence_score

# Fixed local corpus. These lines are not drawn from a test split.
CARD_CORPUS = (
    "The baker counted twelve rolls and set two aside for the morning.",
    "def add(left, right):\n    return left + right\n",
    "Input: 4 7\nOutput: 11\n\nInput: 3 5\nOutput:",
    "She said the bridge closes when the river runs high.",
    "alpha beta alpha gamma alpha",
    "Once upon a Tuesday the clock lost a minute and nobody noticed.",
    "Pick the letter. A red B blue C green. The answer is B.",
    "The recipe uses flour, milk, and one egg, then rests for ten minutes.",
    "He left the hammer on the bench beside the nails and the hammer.",
    "North wind, south wind, north wind again before the rain.",
)


def effect_interval(mean: float, std: float, n: int) -> tuple[float, float]:
    """Normal interval from the localize mean and sample std.

    One item has no spread, so the interval is the point estimate.
    """
    if n <= 1 or std <= 0.0:
        return float(mean), float(mean)
    half = 1.96 * float(std) / math.sqrt(int(n))
    return float(mean) - half, float(mean) + half


LOG10_PPL_CAP = 6.0


def log10_ppl_delta(baseline_logprob: float, zero_effect: float) -> tuple[float, bool]:
    """log10 of the perplexity ratio after the same log-prob clamp as ``ppl_delta``.

    The displayed value stays inside +/- 6 (a million-fold ratio). The flag
    is set when that cap or the log-prob clamp binds.
    """
    base_raw = float(baseline_logprob)
    ablated_raw = base_raw - float(zero_effect)
    base = max(-20.0, min(0.0, base_raw))
    ablated = max(-20.0, min(0.0, ablated_raw))
    raw = (base - ablated) / math.log(10.0)
    clamped = abs(raw) > LOG10_PPL_CAP or base != base_raw or ablated != ablated_raw
    shown = max(-LOG10_PPL_CAP, min(LOG10_PPL_CAP, raw))
    return float(shown), bool(clamped)


def ppl_delta(baseline_logprob: float, zero_effect: float) -> float:
    """Change in perplexity when the component is zeroed.

    ``zero_effect`` is the drop in mean log-probability. Positive means
    the ablation made the text less likely.
    """
    base = max(-20.0, min(0.0, float(baseline_logprob)))
    ablated = max(-20.0, min(0.0, base - float(zero_effect)))
    return float(math.exp(-ablated) - math.exp(-base))


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def index_effects(report: dict) -> dict[str, dict]:
    """One row per head or MLP, with a per-skill effect taken from localize."""
    found: dict[str, dict] = {}
    for skill, payload in (report.get("skills") or {}).items():
        n = int(payload.get("n_train") or 0)
        base = float(payload.get("baseline_logprob") or 0.0)
        for row in payload.get("components") or []:
            if row.get("kind") not in ("head", "mlp"):
                continue
            name = str(row["name"])
            slot = found.setdefault(
                name,
                {
                    "name": name,
                    "kind": str(row["kind"]),
                    "layer": int(row["layer"]),
                    "head": None if row.get("head") is None else int(row["head"]),
                    "effects": {},
                    "rank": -1e9,
                },
            )
            mean = float(row["zero_effect"])
            std = float(row.get("zero_std") or 0.0)
            lo, hi = effect_interval(mean, std, n)
            effect = {"zero": _round(mean), "lo": _round(lo), "hi": _round(hi), "n": n}
            if skill == "general_ppl":
                effect["ppl_delta"] = _round(ppl_delta(base, mean))
                shown, clamped = log10_ppl_delta(base, mean)
                effect["log10_ppl_delta"] = _round(shown)
                effect["log10_ppl_clamped"] = clamped
            slot["effects"][skill] = effect
            slot["rank"] = max(float(slot["rank"]), mean)
    return found


def select_rows(report: dict, limit: int) -> list[dict]:
    rows = list(index_effects(report).values())
    rows.sort(key=lambda row: float(row["rank"]), reverse=True)
    if limit > 0:
        rows = rows[: int(limit)]
    return rows


def output_direction(model: nn.Module, comp: Component) -> Tensor:
    """Top output singular vector of the component's write, shape ``[hidden]``."""
    layer = decoder_layers(model)[comp.layer]
    if comp.kind == "mlp":
        weight = layer.mlp.down_proj.weight.detach().float()
    else:
        dims = model_dims(model)
        start = int(comp.head) * dims.head_dim
        end = start + dims.head_dim
        weight = layer.self_attn.o_proj.weight.detach().float()[:, start:end]
    left, _values, _right = torch.linalg.svd(weight.cpu(), full_matrices=False)
    return left[:, 0].contiguous()


def unembed(model: nn.Module, direction: Tensor) -> Tensor:
    """Project a residual vector through the final norm weight and the unembedding.

    The norm's input-dependent scale is left out. The diagonal norm weight is
    the part that does not depend on the current residual.
    """
    hidden = direction.detach().float().flatten()
    norm = model.model.norm.weight.detach().float()
    scaled = hidden.to(norm.device) * norm
    head = model.lm_head.weight.detach().float()
    return head @ scaled.to(head.device)


def vocab_poles(model: nn.Module, tokenizer, direction: Tensor, k: int = 4) -> tuple[list[str], list[str]]:
    logits = unembed(model, direction)
    k = max(1, min(int(k), int(logits.numel())))
    top = torch.topk(logits, k)
    bottom = torch.topk(-logits, k)

    def decode(indices: Tensor) -> list[str]:
        words = []
        for index in indices.tolist():
            piece = tokenizer.decode([int(index)]).replace("\n", " ").strip()
            words.append(piece or f"#{int(index)}")
        return words

    return decode(top.indices), decode(bottom.indices)


def _encode(tokenizer, text: str, max_length: int) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)
    ids = list(encoded["input_ids"])
    if len(ids) < 2:
        ids = ids + [0]
    return ids[:max_length]


def _snippet(tokenizer, ids: list[int], index: int, window: int) -> str:
    start = max(0, index - window)
    end = min(len(ids), index + window + 1)
    text = tokenizer.decode(ids[start:end]).replace("\n", " ")
    return " ".join(text.split())[:96]


def pattern_scores(attn: Tensor, tokens: list[int]) -> dict[str, float]:
    """Previous-token, sink, duplicate, and induction scores for one head."""
    seq = int(attn.shape[0])
    if seq < 2:
        return {"prev": 0.0, "sink": 0.0, "duplicate": 0.0, "induction": 0.0}
    previous = []
    sink = []
    duplicate = []
    induction = []
    for index in range(1, seq):
        previous.append(float(attn[index, index - 1]))
        sink.append(float(attn[index, 0]))
        earlier = [pos for pos in range(index) if tokens[pos] == tokens[index]]
        if earlier:
            duplicate.append(sum(float(attn[index, pos]) for pos in earlier) / len(earlier))
        prev_token = tokens[index - 1]
        hits = [pos for pos in range(index - 1) if tokens[pos] == prev_token]
        if hits:
            induction.append(sum(float(attn[index, pos + 1]) for pos in hits) / len(hits))

    def average(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "prev": average(previous),
        "sink": average(sink),
        "duplicate": average(duplicate),
        "induction": average(induction),
    }


def _component(row: dict) -> Component:
    head = row.get("head")
    return Component(str(row["kind"]), int(row["layer"]), None if head is None else int(head))


def activating_snippets(
    model: nn.Module,
    tokenizer,
    components: list[Component],
    texts: list[str],
    *,
    max_length: int = 64,
    window: int = 4,
) -> dict[str, str]:
    """Snippet around the token where the component's write is largest."""
    dims = model_dims(model)
    layers = decoder_layers(model)
    best: dict[str, tuple[float, str]] = {}
    for text in texts:
        ids = _encode(tokenizer, text, max_length)
        tensor = torch.tensor(ids, dtype=torch.long)
        captured: dict[str, Tensor] = {}
        handles = []

        def head_pre(layer_index):
            def pre(module, args, layer_index=layer_index):
                flat = args[0].detach()[0].float()
                for head in range(dims.n_heads):
                    name = f"L{layer_index}.H{head}"
                    if name not in wanted:
                        continue
                    start = head * dims.head_dim
                    captured[name] = torch.linalg.vector_norm(flat[:, start : start + dims.head_dim], dim=-1).cpu()
                return None

            return pre

        def mlp_post(layer_index):
            def post(module, args, output, layer_index=layer_index):
                name = f"L{layer_index}.MLP"
                if name in wanted:
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[name] = torch.linalg.vector_norm(hidden.detach()[0].float(), dim=-1).cpu()
                return output

            return post

        wanted = {comp.name for comp in components}
        seen = {comp.layer for comp in components}
        for index in seen:
            layer = layers[index]
            if any(comp.kind == "head" and comp.layer == index for comp in components):
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_pre(index)))
            if any(comp.kind == "mlp" and comp.layer == index for comp in components):
                handles.append(layer.mlp.register_forward_hook(mlp_post(index)))
        try:
            batch = tensor.unsqueeze(0).to(next(model.parameters()).device)
            with torch.no_grad():
                model(input_ids=batch)
        finally:
            for handle in handles:
                handle.remove()
        for name, norms in captured.items():
            if norms.numel() == 0:
                continue
            position = int(torch.argmax(norms).item())
            score = float(norms[position])
            snippet = _snippet(tokenizer, ids, position, window)
            current = best.get(name)
            if current is None or score > current[0]:
                best[name] = (score, snippet)
    return {name: snippet for name, (_score, snippet) in best.items()}


def attention_summary(model: nn.Module, tokenizer, texts: list[str], *, max_length: int = 64) -> dict[str, dict[str, float]]:
    """Mean attention-pattern scores. Empty when the model does not return weights."""
    totals: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    previous = getattr(model.config, "_attn_implementation", None)
    try:
        if hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation("eager")
            except Exception:
                pass
        for text in texts:
            ids = _encode(tokenizer, text, max_length)
            tensor = torch.tensor(ids, dtype=torch.long, device=next(model.parameters()).device).unsqueeze(0)
            with torch.no_grad():
                output = model(input_ids=tensor, output_attentions=True)
            attentions = getattr(output, "attentions", None)
            if not attentions:
                continue
            for layer, attn in enumerate(attentions):
                weight = attn[0].float().cpu()
                for head in range(weight.shape[0]):
                    name = f"L{layer}.H{head}"
                    scores = pattern_scores(weight[head], ids)
                    bucket = totals.setdefault(name, {key: 0.0 for key in scores})
                    for key, value in scores.items():
                        bucket[key] += value
                    counts[name] = counts.get(name, 0) + 1
    finally:
        if previous is not None and hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation(previous)
            except Exception:
                pass
    summary = {}
    for name, bucket in totals.items():
        count = max(1, counts.get(name, 1))
        summary[name] = {key: _round(value / count) for key, value in bucket.items()}
    return summary


def direction_overlap(direction: Tensor, packs: dict | None, comp: Component) -> dict[str, float]:
    """Absolute cosine with each behavior direction at this layer."""
    if not packs:
        return {}
    found = {}
    unit = direction.detach().float().flatten().cpu()
    unit_norm = torch.linalg.vector_norm(unit)
    for behavior, block in packs.items():
        if behavior in ("chosen_alpha", "steering") or not isinstance(block, dict) or "layers" not in block:
            continue
        layers = [int(item) for item in block["layers"].tolist()]
        if comp.layer not in layers:
            found[behavior] = 0.0
            continue
        key = "mlp" if comp.kind == "mlp" else "residual"
        vector = block[key][layers.index(comp.layer)].detach().float().flatten().cpu()
        denom = unit_norm * torch.linalg.vector_norm(vector)
        if float(denom) < 1e-8:
            found[behavior] = 0.0
        else:
            found[behavior] = _round(abs(float(torch.dot(unit, vector) / denom)))
    return found


def pairwise_interactions(
    model: nn.Module,
    items: list[TokenBatch],
    components: list[Component],
    ledger: PassLedger,
    *,
    top_n: int = 2,
) -> dict[str, list[dict]]:
    """Interaction is joint patch effect minus the two single patch effects.

    Only the supplied components are patched. Callers pass the top-K set.
    """
    neighbors: dict[str, list[dict]] = {comp.name: [] for comp in components}
    if len(components) < 2 or not items:
        return neighbors
    from contextlib import ExitStack

    totals: dict[tuple[str, str], float] = {}
    count = 0
    for item in items:
        base = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
        corrupt = capture_activations(model, item.corrupted_ids, components)
        ledger.note_forward(int(item.corrupted_ids.numel()))
        singles: dict[str, float] = {}
        for comp in components:
            activation = corrupt.get(comp.name)
            if activation is None:
                singles[comp.name] = 0.0
                continue
            with patch_activation(model, comp, activation):
                score = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
            singles[comp.name] = base - score
        for left_index, left in enumerate(components):
            for right in components[left_index + 1 :]:
                left_act = corrupt.get(left.name)
                right_act = corrupt.get(right.name)
                if left_act is None or right_act is None:
                    value = 0.0
                else:
                    with ExitStack() as stack:
                        stack.enter_context(patch_activation(model, left, left_act))
                        stack.enter_context(patch_activation(model, right, right_act))
                        score = float(sequence_score(model, item.input_ids, item.prompt_len, ledger).detach())
                    value = (base - score) - singles[left.name] - singles[right.name]
                totals[(left.name, right.name)] = totals.get((left.name, right.name), 0.0) + value
        count += 1
    if count < 1:
        return neighbors
    for (left, right), total in totals.items():
        value = _round(total / count)
        neighbors[left].append({"other": right, "value": value})
        neighbors[right].append({"other": left, "value": value})
    for name in neighbors:
        neighbors[name].sort(key=lambda row: abs(float(row["value"])), reverse=True)
        neighbors[name] = neighbors[name][: max(0, int(top_n))]
    return neighbors


def render_card(card: dict) -> str:
    """One compact line. Numbers come before the prose snippet."""
    effects = []
    for skill, effect in card.get("effects", {}).items():
        effects.append(f"{skill}={effect['zero']:.3f}[{effect['lo']:.3f},{effect['hi']:.3f}]")
    general = (card.get("effects") or {}).get("general_ppl") or {}
    log_ppl = card.get("log10_ppl_delta")
    if not isinstance(log_ppl, (int, float)):
        log_ppl = general.get("log10_ppl_delta")
    clamped = card.get("log10_ppl_clamped")
    if clamped is None:
        clamped = general.get("log10_ppl_clamped")
    if isinstance(log_ppl, (int, float)):
        mark = " clamp" if clamped else ""
        ppl_text = f" log10pplΔ={float(log_ppl):.3f}{mark}"
    else:
        ppl_text = ""
    up = ",".join(card.get("tokens_up") or [])
    down = ",".join(card.get("tokens_down") or [])
    snippet = (card.get("snippets") or [""])[0]
    text = f"{card['name']} {card['kind']} " + " ".join(effects) + ppl_text
    text += f" up=[{up}] down=[{down}] act={snippet!r}"
    attn = card.get("attention") or {}
    if attn:
        text += (
            f" attn prev={float(attn.get('prev', 0.0)):.2f}"
            f" sink={float(attn.get('sink', 0.0)):.2f}"
            f" dup={float(attn.get('duplicate', 0.0)):.2f}"
            f" ind={float(attn.get('induction', 0.0)):.2f}"
        )
    overlap = card.get("direction_overlap") or {}
    if overlap:
        text += " dir " + " ".join(f"{name}={float(value):.2f}" for name, value in overlap.items())
    partners = card.get("interactions") or []
    if partners:
        text += " with " + " ".join(f"{row['other']}={float(row['value']):.3f}" for row in partners)
    return text


def write_cards(directory: Path, cards: list[dict]) -> None:
    import json

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cards.json").write_text(json.dumps(cards, indent=2) + "\n")
    (directory / "cards.txt").write_text("\n".join(render_card(card) for card in cards) + "\n")


def build_cards(
    model: nn.Module,
    tokenizer,
    report: dict,
    *,
    limit: int,
    interaction_k: int,
    corpus_limit: int,
    packs: dict | None,
    items: list[TokenBatch],
    ledger: PassLedger,
    token_k: int = 4,
) -> list[dict]:
    """Build cards for the top heads and MLPs, or all of them when ``limit`` is 0."""
    rows = select_rows(report, limit)
    components = [_component(row) for row in rows]
    texts = list(CARD_CORPUS[: max(1, int(corpus_limit))])
    snippets = activating_snippets(model, tokenizer, components, texts)
    patterns = attention_summary(model, tokenizer, texts)
    ranked = sorted(components, key=lambda comp: next(row["rank"] for row in rows if row["name"] == comp.name), reverse=True)
    focus = ranked[: max(0, int(interaction_k))]
    partners = pairwise_interactions(model, items, focus, ledger)
    cards = []
    for row in rows:
        comp = _component(row)
        direction = output_direction(model, comp)
        up, down = vocab_poles(model, tokenizer, direction, k=token_k)
        general = row["effects"].get("general_ppl") or {}
        card = {
            "name": comp.name,
            "kind": comp.kind,
            "layer": comp.layer,
            "head": comp.head,
            "effects": row["effects"],
            "ppl_delta": general.get("ppl_delta"),
            "log10_ppl_delta": general.get("log10_ppl_delta"),
            "log10_ppl_clamped": bool(general.get("log10_ppl_clamped")),
            "tokens_up": up,
            "tokens_down": down,
            "snippets": [snippets.get(comp.name, "")] if snippets.get(comp.name) else [],
            "attention": patterns.get(comp.name) if comp.kind == "head" else None,
            "direction_overlap": direction_overlap(direction, packs, comp),
            "interactions": partners.get(comp.name, []),
        }
        cards.append(card)
    return cards
