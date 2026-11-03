"""Sparse autoencoders on residual-stream activations.

The corpus is the fixed general-text pool. It is not a test split.
TopK and ReLU+L1 are both available. A feature edit that is a linear
scale of the decoder direction uses the same writer bake as the dials.
A per-feature clamp reads the current residual, so it is not baked.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.cards import vocab_poles
from tardigrad.edit.components import HookSession, decoder_layers
from tardigrad.edit.data import GENERAL_TEXT
from tardigrad.edit.directions import steering_hook
from tardigrad.edit.localize import sequence_score
from tardigrad.edit.targets import bake_residual_writers, judge_dial, writer_projection_hook

DEFAULT_LAYERS = (10, 15, 20)
HIDDEN = 576


def dictionary_size(hidden: int = HIDDEN, expansion: int = 8) -> int:
    """Feature count. Expansion 8 or 16 is the usual width multiple."""
    if int(expansion) < 1:
        raise ValueError("expansion must be positive")
    return int(hidden) * int(expansion)


def resolve_layers(n_layers: int, requested: list[int] | None = None) -> list[int]:
    """Keep requested layers that exist. Otherwise use the middle defaults."""
    if n_layers < 1:
        return []
    wanted = list(requested) if requested else list(DEFAULT_LAYERS)
    found = [int(layer) for layer in wanted if 0 <= int(layer) < int(n_layers)]
    if found:
        return found
    return [min(int(n_layers) - 1, max(0, int(n_layers) // 2))]


def fixed_corpus(limit: int) -> list[str]:
    """Repeat the fixed general-text pool. This pool is not a test split."""
    rows = [str(text) for text in GENERAL_TEXT]
    if not rows:
        raise ValueError("the general-text pool is empty")
    count = max(1, int(limit))
    return [rows[index % len(rows)] for index in range(count)]


class SparseAutoencoder(nn.Module):
    """One residual width. ``decoder.weight[:, feature]`` is that feature's direction."""

    def __init__(self, width: int, n_features: int, *, kind: str = "topk", k: int = 32, l1: float = 1e-3) -> None:
        super().__init__()
        name = str(kind)
        if name not in {"topk", "relu"}:
            raise ValueError(f"unknown SAE kind: {name}")
        if int(n_features) < 1 or int(width) < 1:
            raise ValueError("width and n_features must be positive")
        self.kind = name
        self.k = max(1, int(k))
        self.l1 = float(l1)
        self.encoder = nn.Linear(int(width), int(n_features))
        self.decoder = nn.Linear(int(n_features), int(width))
        self.reset_tied()

    def reset_tied(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.transpose(0, 1))
            self.decoder.bias.zero_()
            norm = torch.linalg.vector_norm(self.decoder.weight, dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.div_(norm)

    def encode(self, hidden: Tensor) -> Tensor:
        centered = hidden.float() - self.decoder.bias.float()
        pre = centered.matmul(self.encoder.weight.float().transpose(0, 1)) + self.encoder.bias.float()
        if self.kind == "relu":
            return torch.relu(pre)
        k = min(self.k, int(pre.shape[-1]))
        values, index = torch.topk(pre, k, dim=-1)
        dense = torch.zeros_like(pre)
        return dense.scatter(-1, index, values)

    def decode(self, features: Tensor) -> Tensor:
        return features.float().matmul(self.decoder.weight.float().transpose(0, 1)) + self.decoder.bias.float()

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        features = self.encode(hidden)
        return self.decode(features), features

    def loss(self, hidden: Tensor) -> Tensor:
        recon, features = self.forward(hidden)
        mse = (recon - hidden.float()).pow(2).mean()
        if self.kind == "relu":
            return mse + self.l1 * features.abs().mean()
        return mse

    def direction(self, feature: int) -> Tensor:
        return self.decoder.weight.detach().float()[:, int(feature)].cpu().contiguous()


def train_sae(
    activations: Tensor,
    *,
    n_features: int,
    kind: str = "topk",
    k: int = 32,
    l1: float = 1e-3,
    steps: int = 100,
    lr: float = 1e-3,
    batch: int = 64,
    seed: int = 0,
) -> SparseAutoencoder:
    """Fit one SAE on cached residual rows. The student is not in this loop."""
    rows = activations.detach().float().cpu()
    if rows.ndim != 2:
        raise ValueError("activations must be [rows, width]")
    sae = SparseAutoencoder(int(rows.shape[1]), int(n_features), kind=kind, k=k, l1=l1)
    opt = torch.optim.Adam(sae.parameters(), lr=float(lr))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    count = int(rows.shape[0])
    width = min(int(batch), count)
    for _step in range(int(steps)):
        index = torch.randint(0, count, (width,), generator=generator)
        opt.zero_grad(set_to_none=True)
        loss = sae.loss(rows[index])
        loss.backward()
        opt.step()
        if sae.kind == "topk":
            with torch.no_grad():
                norm = torch.linalg.vector_norm(sae.decoder.weight, dim=0, keepdim=True).clamp(min=1e-8)
                sae.decoder.weight.div_(norm)
    return sae


def sae_metrics(sae: SparseAutoencoder, activations: Tensor, *, dead_eps: float = 1e-8) -> dict:
    """Reconstruction, explained variance, L0, and dead features on these rows."""
    rows = activations.detach().float()
    recon, features = sae(rows)
    error = (recon - rows).pow(2)
    mse = float(error.mean())
    variance = float((rows - rows.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-12))
    alive = features.abs().amax(dim=0)
    return {
        "mse": mse,
        "explained_variance": float(1.0 - mse / variance),
        "l0": float((features.abs() > dead_eps).float().sum(dim=-1).mean()),
        "dead_features": int((alive <= dead_eps).sum()),
        "n_features": int(features.shape[-1]),
        "rows": int(rows.shape[0]),
    }


def _snippet(text: str, start: int, end: int) -> str:
    tokens = text.split()
    if not tokens:
        return text[:80]
    left = max(0, start)
    right = min(len(tokens), max(left + 1, end))
    return " ".join(tokens[left:right])


def collect_residuals(
    model: nn.Module,
    tokenizer,
    texts: list[str],
    layers: list[int],
    ledger: PassLedger,
    *,
    max_length: int = 64,
) -> dict:
    """Last-token residual at each layer, plus a short snippet for each row."""
    chosen = resolve_layers(len(decoder_layers(model)), layers)
    acts: dict[int, list[Tensor]] = {layer: [] for layer in chosen}
    records: list[dict] = []
    decoder = decoder_layers(model)
    device = next(model.parameters()).device
    for text_index, text in enumerate(texts):
        encoded = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=int(max_length))
        ids = encoded["input_ids"].to(device)
        captured: dict[int, Tensor] = {}

        def make(layer: int):
            def post(module, args, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer] = hidden.detach()[0, -1].float().cpu()
                return output

            return post

        session = HookSession()
        for layer in chosen:
            session.add(decoder[layer].register_forward_hook(make(layer)))
        try:
            with torch.no_grad():
                model(input_ids=ids)
            ledger.note_forward(int(ids.numel()))
        finally:
            session.close()
        words = str(text).split()
        records.append({"text_index": text_index, "snippet": _snippet(str(text), max(0, len(words) - 6), len(words))})
        for layer in chosen:
            acts[layer].append(captured[layer])
    stacked = {layer: torch.stack(rows) for layer, rows in acts.items() if rows}
    return {"layers": chosen, "acts": stacked, "records": records}


def splice_perplexity(
    model: nn.Module,
    tokenizer,
    sae: SparseAutoencoder,
    layer: int,
    texts: list[str],
    ledger: PassLedger,
    *,
    max_length: int = 64,
) -> dict:
    """Log-prob and perplexity change when this layer's residual is replaced by the SAE."""
    device = next(model.parameters()).device
    block = decoder_layers(model)[int(layer)]

    def post(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        flat = hidden.detach().float().reshape(-1, hidden.shape[-1])
        recon, _features = sae(flat.to(next(sae.parameters()).device))
        updated = recon.reshape_as(hidden).to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (updated,) + tuple(output[1:])
        return updated

    base_lp = []
    edit_lp = []
    for text in texts:
        encoded = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=int(max_length))
        ids = encoded["input_ids"].to(device)
        prompt_len = 1 if int(ids.shape[-1]) < 2 else int(ids.shape[-1]) // 2
        with torch.no_grad():
            base_lp.append(float(sequence_score(model, ids[0], prompt_len, ledger).detach()))
        handle = block.register_forward_hook(post)
        try:
            with torch.no_grad():
                edit_lp.append(float(sequence_score(model, ids[0], prompt_len, ledger).detach()))
        finally:
            handle.remove()
    base_mean = sum(base_lp) / len(base_lp) if base_lp else 0.0
    edit_mean = sum(edit_lp) / len(edit_lp) if edit_lp else 0.0
    base_ppl = float(torch.exp(torch.tensor(-base_mean)))
    edit_ppl = float(torch.exp(torch.tensor(-edit_mean)))
    return {
        "layer": int(layer),
        "n": len(texts),
        "baseline_logprob": base_mean,
        "spliced_logprob": edit_mean,
        "delta_logprob": edit_mean - base_mean,
        "baseline_ppl": base_ppl,
        "spliced_ppl": edit_ppl,
        "ppl_hit": edit_ppl - base_ppl,
    }


def dead_feature_count(features: Tensor, *, eps: float = 1e-8) -> int:
    if features.numel() == 0:
        return 0
    return int((features.detach().abs().amax(dim=0) <= float(eps)).sum())


def feature_cards(
    sae: SparseAutoencoder,
    activations: Tensor,
    records: list[dict],
    *,
    model: nn.Module | None = None,
    tokenizer=None,
    top_features: int = 8,
    top_snippets: int = 3,
) -> list[dict]:
    """Top snippets and, when a model is present, top boosted output tokens."""
    _recon, features = sae(activations.detach().float())
    energy = features.abs().mean(dim=0)
    count = min(int(top_features), int(energy.numel()))
    if count < 1:
        return []
    chosen = torch.topk(energy, k=count).indices.tolist()
    cards = []
    for feature in chosen:
        column = features[:, int(feature)]
        take = min(int(top_snippets), int(column.numel()))
        order = torch.topk(column, k=take).indices.tolist()
        snippets = []
        for row in order:
            record = records[row] if row < len(records) else {}
            snippets.append({"activation": float(column[row]), "snippet": str(record.get("snippet", ""))})
        direction = sae.direction(int(feature))
        up: list[str] = []
        down: list[str] = []
        if model is not None and tokenizer is not None:
            up, down = vocab_poles(model, tokenizer, direction, k=3)
        cards.append(
            {
                "feature": int(feature),
                "name": f"F{int(feature)}",
                "mean_abs": float(energy[int(feature)]),
                "snippets": snippets,
                "tokens_up": up,
                "tokens_down": down,
            }
        )
    return cards


def render_feature_card(card: dict, *, layer: int) -> str:
    snippet = ""
    if card.get("snippets"):
        snippet = str(card["snippets"][0].get("snippet", ""))
    up = ",".join(card.get("tokens_up") or [])
    return (
        f"F{int(card['feature'])} L{int(layer)} mean_abs={float(card['mean_abs']):.4f} "
        f"up=[{up}] act={snippet!r}"
    )


def write_feature_cards(directory: Path, cards: list[dict], *, layer: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lines = [render_feature_card(card, layer=layer) for card in cards]
    (directory / "cards.txt").write_text(("\n".join(lines) + "\n") if lines else "")


def separate_features(sae: SparseAutoencoder, positive: Tensor, negative: Tensor) -> list[dict]:
    """Rank features by the mean activation gap between the two sets."""
    pos = sae.encode(positive.detach().float()).mean(dim=0)
    neg = sae.encode(negative.detach().float()).mean(dim=0)
    gap = pos - neg
    order = torch.argsort(gap.abs(), descending=True).tolist()
    ranked = []
    for feature in order:
        ranked.append(
            {
                "feature": int(feature),
                "separation": float(gap[feature]),
                "abs_separation": float(gap[feature].abs()),
                "direction": sae.direction(int(feature)),
            }
        )
    return ranked


def _match_norm(source: Tensor, seed: int) -> Tensor:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    vector = torch.randn(int(source.numel()), generator=generator)
    norm = torch.linalg.vector_norm(vector)
    if float(norm) < 1e-8:
        vector = torch.ones_like(vector)
        norm = torch.linalg.vector_norm(vector)
    target = torch.linalg.vector_norm(source.detach().float().flatten())
    return vector / norm * target


def sweep_decoder_dial(
    model: nn.Module,
    layer: int,
    direction: Tensor,
    alphas: list[float],
    score_at,
    *,
    seed: int = 0,
    margin: float = 0.05,
    strict_two_sided: bool = False,
) -> dict:
    """One-sided dial of a decoder direction against a same-norm random vector."""

    def rows_for(vector: Tensor) -> list[dict]:
        scored = []
        for alpha in alphas:
            with steering_hook(model, [int(layer)], {int(layer): vector}, float(alpha)):
                scored.append({"alpha": float(alpha), "score": float(score_at())})
        return scored

    real = rows_for(direction.detach().float().flatten())
    random_rows = rows_for(_match_norm(direction, seed))
    judged = judge_dial(real, random_rows, margin=float(margin), strict_two_sided=bool(strict_two_sided))
    judged["dial"] = real
    judged["random_dial"] = random_rows
    judged["layer"] = int(layer)
    return judged


def apply_feature_edit(
    model: nn.Module,
    layer: int,
    direction: Tensor,
    *,
    mode: str,
    scale: float = 0.0,
    ceiling: float | None = None,
    embed: bool = False,
) -> dict:
    """Ablate or scale by baking ``(I - alpha d d^T) W``. A clamp is not baked.

    ``scale`` 1 leaves the write unchanged. ``scale`` 0 matches ablation.
    ``ceiling`` is recorded for the clamp and is not applied to the weights.
    """
    name = str(mode)
    if name == "clamp":
        return {
            "mode": name,
            "changed": False,
            "baked": False,
            "input_dependent": True,
            "ceiling": None if ceiling is None else float(ceiling),
            "reason": "a per-feature clamp depends on the current residual and cannot be written into the weights",
        }
    if name == "ablate":
        alpha = 1.0
        factor = 0.0
    elif name == "scale":
        factor = float(scale)
        alpha = 1.0 - factor
    else:
        raise ValueError(f"unknown feature edit: {name}")
    baked = bake_residual_writers(model, [int(layer)], direction, alpha, embed=embed)
    baked.update(
        {
            "mode": name,
            "changed": alpha != 0.0,
            "baked": True,
            "input_dependent": False,
            "scale": factor,
            "layer": int(layer),
        }
    )
    return baked


def clamp_feature_delta(sae: SparseAutoencoder, hidden: Tensor, feature: int, ceiling: float) -> Tensor:
    """Input-dependent residual change for a clamp. This is a hook, not a weight edit."""
    rows = hidden.detach().float()
    flat = rows.reshape(-1, rows.shape[-1])
    features = sae.encode(flat)
    clamped = features.clone()
    clamped[:, int(feature)] = clamped[:, int(feature)].clamp(max=float(ceiling))
    delta = sae.decode(clamped) - sae.decode(features)
    return delta.reshape_as(rows)


def projection_matches_bake(model: nn.Module, layer: int, direction: Tensor, alpha: float, input_ids: Tensor) -> bool:
    """True when the baked weights match the projection hook on these tokens."""
    from tardigrad.edit.components import snapshot_state, restore_state

    base = snapshot_state(model)
    try:
        with torch.no_grad():
            with writer_projection_hook(model, [int(layer)], direction, float(alpha)):
                hooked = model(input_ids=input_ids).logits.detach().clone()
            restore_state(model, base)
            bake_residual_writers(model, [int(layer)], direction, float(alpha), embed=False)
            baked = model(input_ids=input_ids).logits.detach().clone()
        return bool(torch.allclose(hooked, baked, atol=1e-4, rtol=1e-4))
    finally:
        restore_state(model, base)


def _pair_text(pair: dict, side: str) -> str:
    return str(pair["stem"]) + str(pair[side])


def _plain_rank(row: dict) -> dict:
    return {
        "feature": int(row["feature"]),
        "separation": float(row["separation"]),
        "abs_separation": float(row["abs_separation"]),
    }


def link_behaviour_targets(
    model: nn.Module,
    tokenizer,
    saes: dict[int, SparseAutoencoder],
    ledger: PassLedger,
    *,
    pairs: int = 4,
    fit_pairs: int | None = None,
    alphas: list[float] | None = None,
    targets: list[str] | None = None,
    seed: int = 0,
    max_length: int = 64,
    margin: float = 0.05,
    strict_two_sided: bool = False,
) -> list[dict]:
    """Rank SAE features on each contrast, then dial the best decoder direction.

    The dial uses the one-sided rule and a same-norm random direction.
    Ranking uses the fit pairs. The dial scores the held-out pairs.
    """
    from tardigrad.edit.targets import (
        build_copy_pairs,
        build_format_pairs,
        build_jump_pairs,
        build_looping_pairs,
        build_option_pairs,
        build_unsure_pairs,
        build_wrong_pairs,
    )

    builders = {
        "looping": build_looping_pairs,
        "jump_answer": build_jump_pairs,
        "unsure": build_unsure_pairs,
        "ignore_format": build_format_pairs,
        "copy_prompt": build_copy_pairs,
        "option_bias": build_option_pairs,
    }
    names = list(targets) if targets else list(builders) + ["wrong_reasoning"]
    rank_n = max(1, int(fit_pairs if fit_pairs is not None else pairs))
    dial_n = max(1, int(pairs))
    dial_alphas = [float(value) for value in (alphas or [-1.0, -0.5, 0.0, 0.5, 1.0])]
    layers = [int(layer) for layer in saes]
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    linked = []
    for offset, name in enumerate(names):
        local = torch.Generator()
        local.manual_seed(int(seed) + 17 * (offset + 1))
        total = rank_n + dial_n
        if name == "wrong_reasoning":
            built, _student = build_wrong_pairs(total, local, lambda item, slot: "", 0)
        else:
            built = builders[name](total, local)
        fit, held = built[:rank_n], built[rank_n:]
        if not held:
            held = fit
        pos = collect_residuals(model, tokenizer, [_pair_text(pair, "positive") for pair in fit], layers, ledger, max_length=max_length)
        neg = collect_residuals(model, tokenizer, [_pair_text(pair, "negative") for pair in fit], layers, ledger, max_length=max_length)
        best = None
        per_layer = []
        for layer in layers:
            ranked = separate_features(saes[layer], pos["acts"][layer], neg["acts"][layer])
            if not ranked:
                continue
            top = ranked[0]
            per_layer.append({"layer": int(layer), **_plain_rank(top)})
            if best is None or float(top["abs_separation"]) > float(best["abs_separation"]):
                best = {"layer": int(layer), "direction": top["direction"], **_plain_rank(top)}
        if best is None:
            linked.append({"name": name, "passed": False, "reason": "no features"})
            continue
        dial_texts = [_pair_text(pair, "positive") for pair in held]

        def score_at(dial_texts=dial_texts) -> float:
            total_score = 0.0
            device = next(model.parameters()).device
            for text in dial_texts:
                encoded = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=int(max_length))
                ids = encoded["input_ids"].to(device)
                prompt_len = 1 if int(ids.shape[-1]) < 2 else int(ids.shape[-1]) // 2
                total_score += float(sequence_score(model, ids[0], prompt_len, ledger).detach())
            return total_score / len(dial_texts) if dial_texts else 0.0

        judged = sweep_decoder_dial(
            model,
            int(best["layer"]),
            best["direction"],
            dial_alphas,
            score_at,
            seed=int(seed) + offset,
            margin=float(margin),
            strict_two_sided=bool(strict_two_sided),
        )
        linked.append(
            {
                "name": name,
                "feature": int(best["feature"]),
                "layer": int(best["layer"]),
                "separation": float(best["separation"]),
                "abs_separation": float(best["abs_separation"]),
                "layers": per_layer,
                "passed": bool(judged["passed"]),
                "side": judged.get("side"),
                "span": float(judged["span"]),
                "random_span": float(judged["random_span"]),
                "dial_alpha": float(judged["dial_alpha"]),
                "strict_two_sided": bool(judged["strict_two_sided"]),
                "direction": best["direction"],
            }
        )
    return linked


def run_sae_edit(model: nn.Module, tokenizer, op: dict, ledger: PassLedger) -> dict:
    """Train one SAE per selected layer and write feature cards. Weights stay put."""
    layers = resolve_layers(len(decoder_layers(model)), op.get("layers"))
    texts = fixed_corpus(int(op.get("corpus") or 32))
    collected = collect_residuals(model, tokenizer, texts, layers, ledger, max_length=int(op.get("max_length") or 64))
    expansion = int(op.get("expansion") or 8)
    kind = str(op.get("kind") or "topk")
    directory = Path(op["card_dir"]) if op.get("card_dir") else None
    layer_rows = []
    lines: list[str] = []
    saes: dict[int, SparseAutoencoder] = {}
    for layer in collected["layers"]:
        acts = collected["acts"][layer]
        width = int(acts.shape[-1])
        n_features = int(op.get("n_features") or dictionary_size(width, expansion))
        sae = train_sae(
            acts,
            n_features=n_features,
            kind=kind,
            k=int(op.get("k") or 32),
            l1=float(op.get("l1") or 1e-3),
            steps=int(op.get("steps") or 100),
            lr=float(op.get("lr") or 1e-3),
            batch=int(op.get("batch") or 32),
            seed=int(op.get("seed") or 0),
        )
        metrics = sae_metrics(sae, acts)
        splice_n = min(len(texts), int(op.get("splice_items") or 4))
        metrics["splice"] = splice_perplexity(model, tokenizer, sae, layer, texts[:splice_n], ledger)
        cards = feature_cards(
            sae,
            acts,
            collected["records"],
            model=model,
            tokenizer=tokenizer,
            top_features=int(op.get("top_features") or 4),
        )
        for card in cards:
            lines.append(render_feature_card(card, layer=layer))
        if directory is not None:
            write_feature_cards(directory / f"L{layer}", cards, layer=layer)
        saes[int(layer)] = sae
        layer_rows.append({"layer": int(layer), "n_features": n_features, "metrics": metrics, "cards": lines[-len(cards) :]})
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "cards.txt").write_text(("\n".join(lines) + "\n") if lines else "")
    linked = []
    if op.get("link_targets") and saes:
        linked = link_behaviour_targets(
            model,
            tokenizer,
            saes,
            ledger,
            pairs=int(op.get("pairs") or 4),
            fit_pairs=None if op.get("fit_pairs") is None else int(op["fit_pairs"]),
            alphas=[float(value) for value in op["dial_alphas"]] if op.get("dial_alphas") else None,
            targets=list(op["targets"]) if op.get("targets") else None,
            seed=int(op.get("seed") or 0),
            max_length=int(op.get("max_length") or 64),
            strict_two_sided=bool(op.get("strict_two_sided") or False),
        )
    baked = None
    changed = False
    requested = op.get("feature_edit") if isinstance(op.get("feature_edit"), dict) else None
    if requested and saes:
        layer = int(requested.get("layer", next(iter(saes))))
        feature = int(requested.get("feature") or 0)
        baked = apply_feature_edit(
            model,
            layer,
            saes[layer].direction(feature),
            mode=str(requested.get("mode") or "ablate"),
            scale=float(requested.get("scale") or 0.0),
            ceiling=None if requested.get("ceiling") is None else float(requested["ceiling"]),
            embed=bool(requested.get("embed") or False),
        )
        baked["feature"] = feature
        changed = bool(baked.get("changed"))
    elif op.get("bake_passing"):
        passing = [row for row in linked if row.get("passed") and row.get("direction") is not None]
        if passing:
            best = max(passing, key=lambda row: float(row["abs_separation"]))
            alpha = -float(best["dial_alpha"])
            if alpha != 0.0:
                baked = bake_residual_writers(model, [int(best["layer"])], best["direction"], alpha, embed=False)
                baked["feature"] = int(best["feature"])
                baked["target"] = best["name"]
                changed = True
    for row in linked:
        row.pop("direction", None)
    return {
        "op": "sae",
        "changed": changed,
        "layers": layer_rows,
        "sae_lines": lines,
        "corpus": len(texts),
        "contrasts": linked,
        "feature_edit": baked,
        "clamp_baked": False,
    }
