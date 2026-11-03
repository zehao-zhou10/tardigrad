"""Sparse autoencoders on residual-stream activations.

The corpus is the fixed general-text pool. It is not a test split.
Training uses every non-BOS token, centered and scaled to unit mean
norm, then whitened per dimension. TopK training adds an AuxK loss so
dead features still get a gradient. A feature edit that is a linear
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
        self.normalized = False
        self.encoder = nn.Linear(int(width), int(n_features))
        self.decoder = nn.Linear(int(n_features), int(width))
        self.register_buffer("input_mean", torch.zeros(int(width)))
        self.register_buffer("input_std", torch.ones(int(width)))
        self.register_buffer("input_scale", torch.ones(()))
        self.register_buffer("outlier_dim", torch.zeros(int(width), dtype=torch.bool))
        self.dead_features_initial = int(n_features)
        self.reset_tied()

    def reset_tied(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.transpose(0, 1))
            self.decoder.bias.zero_()
            norm = torch.linalg.vector_norm(self.decoder.weight, dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.div_(norm)

    def preactivations(self, hidden: Tensor) -> Tensor:
        centered = hidden.float() - self.decoder.bias.float()
        return centered.matmul(self.encoder.weight.float().transpose(0, 1)) + self.encoder.bias.float()

    def encode(self, hidden: Tensor) -> Tensor:
        pre = self.preactivations(hidden)
        if self.kind == "relu":
            return torch.relu(pre)
        k = min(self.k, int(pre.shape[-1]))
        values, index = torch.topk(pre, k, dim=-1)
        dense = torch.zeros_like(pre)
        return dense.scatter(-1, index, values)

    def _whiten(self, flat: Tensor) -> Tensor:
        if not self.normalized:
            return flat
        scale = self.input_scale.to(device=flat.device, dtype=flat.dtype).clamp(min=1e-8)
        std = self.input_std.to(device=flat.device, dtype=flat.dtype).clamp(min=1e-4)
        mean = self.input_mean.to(device=flat.device, dtype=flat.dtype)
        return (flat - mean) / scale / std

    def _color(self, white: Tensor) -> Tensor:
        if not self.normalized:
            return white
        scale = self.input_scale.to(device=white.device, dtype=white.dtype)
        std = self.input_std.to(device=white.device, dtype=white.dtype)
        mean = self.input_mean.to(device=white.device, dtype=white.dtype)
        return white * std * scale + mean

    def reconstruct(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Raw-space reconstruction and features. Training rows are already whitened."""
        device = next(self.parameters()).device
        flat = hidden.detach().float().reshape(-1, int(self.encoder.in_features)).to(device)
        white = self._whiten(flat)
        recon, features = self.forward(white)
        raw = self._color(recon).reshape_as(hidden.float())
        return raw.to(hidden.device), features

    def decode(self, features: Tensor) -> Tensor:
        return features.float().matmul(self.decoder.weight.float().transpose(0, 1)) + self.decoder.bias.float()

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        features = self.encode(hidden)
        return self.decode(features), features

    def loss(self, hidden: Tensor, dead_mask: Tensor | None = None, *, aux_k: int = 0, aux_coef: float = 0.03125) -> Tensor:
        """Reconstruction loss. AuxK reconstructs the error with dead features only."""
        recon, features = self.forward(hidden)
        mse = (recon - hidden.float()).pow(2).mean()
        if self.kind == "relu":
            mse = mse + self.l1 * features.abs().mean()
        if dead_mask is None or int(aux_k) < 1 or not bool(dead_mask.any()):
            return mse
        error = (hidden.float() - recon).detach()
        pre = self.preactivations(error)
        allowed = dead_mask.to(device=pre.device).view(1, -1)
        pre = pre.masked_fill(~allowed, -1e30)
        k = min(int(aux_k), int(dead_mask.sum()))
        values, index = torch.topk(pre, k, dim=-1)
        aux_feat = torch.zeros_like(pre)
        if self.kind == "relu":
            values = values.clamp(min=0)
        aux_feat.scatter_(-1, index, values)
        aux_recon = self.decode(aux_feat)
        return mse + float(aux_coef) * (aux_recon - error).pow(2).mean()

    def direction(self, feature: int) -> Tensor:
        """Decoder column in raw residual space."""
        column = self.decoder.weight.detach().float()[:, int(feature)]
        if self.normalized:
            column = column * self.input_std.detach().float() * self.input_scale.detach().float()
        return column.cpu().contiguous()


def _unit_columns(weight: Tensor) -> None:
    norm = torch.linalg.vector_norm(weight, dim=0, keepdim=True).clamp(min=1e-8)
    weight.div_(norm)


def _fit_scale(rows: Tensor, *, outlier_ratio: float = 10.0) -> dict[str, Tensor]:
    """Center, scale to unit mean norm, then record per-dim std and outlier dims."""
    mean = rows.mean(dim=0)
    centered = rows - mean
    scale = centered.norm(dim=-1).mean().clamp(min=1e-8)
    normal = centered / scale
    std = normal.std(dim=0, unbiased=False).clamp(min=1e-4)
    raw_std = centered.std(dim=0, unbiased=False)
    median = raw_std.median().clamp(min=1e-8)
    outlier = raw_std > float(outlier_ratio) * median
    return {"mean": mean, "scale": scale, "std": std, "outlier": outlier, "white": normal / std}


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
    normalize: bool = True,
    aux_k: int = 0,
    aux_coef: float = 0.03125,
    resample_every: int = 0,
    dead_window: int = 32,
) -> SparseAutoencoder:
    """Fit one SAE on cached residual rows. The student is not in this loop.

    Rows are whitened when ``normalize`` is set. The decoder columns stay
    unit length. AuxK and resampling give dead features a gradient.
    """
    rows = activations.detach().float()
    if rows.ndim != 2:
        raise ValueError("activations must be [rows, width]")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = rows.to(device)
    sae = SparseAutoencoder(int(rows.shape[1]), int(n_features), kind=kind, k=k, l1=l1).to(device)
    if normalize:
        stats = _fit_scale(rows)
        sae.normalized = True
        sae.input_mean.copy_(stats["mean"])
        sae.input_std.copy_(stats["std"])
        sae.input_scale.copy_(stats["scale"].reshape(()))
        sae.outlier_dim.copy_(stats["outlier"])
        rows = stats["white"]
    opt = torch.optim.Adam(sae.parameters(), lr=float(lr))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    count = int(rows.shape[0])
    width = min(int(batch), count)
    since_fire = torch.zeros(int(n_features), dtype=torch.long)
    probe = rows[: min(count, 2048)]
    with torch.no_grad():
        sae.dead_features_initial = _dead_on(sae, probe)
    sae.dead_trace = [int(sae.dead_features_initial)]
    log_every = max(1, int(resample_every) if int(resample_every) > 0 else 25)
    for step in range(int(steps)):
        draw = torch.randint(0, count, (width,), generator=generator)
        batch_rows = rows[draw.to(rows.device)]
        dead = since_fire >= max(1, int(dead_window))
        opt.zero_grad(set_to_none=True)
        loss = sae.loss(batch_rows, dead.to(device), aux_k=int(aux_k), aux_coef=float(aux_coef))
        loss.backward()
        opt.step()
        with torch.no_grad():
            if sae.kind == "topk":
                _unit_columns(sae.decoder.weight)
            fired = (sae.encode(batch_rows).abs() > 1e-8).any(dim=0).cpu()
            since_fire = torch.where(fired, torch.zeros_like(since_fire), since_fire + 1)
            if int(resample_every) > 0 and step > 0 and step % int(resample_every) == 0:
                _resample_dead(sae, batch_rows, since_fire >= max(1, int(dead_window)))
            if step == int(steps) - 1 or (step > 0 and step % log_every == 0):
                sae.dead_trace.append(_dead_on(sae, probe))
    return sae


def _dead_on(sae: SparseAutoencoder, rows: Tensor, *, chunk: int = 4096) -> int:
    """Features that never fire on these rows. Rows are already in training space."""
    alive = torch.zeros(int(sae.encoder.out_features), dtype=torch.bool)
    pieces = max(1, int(chunk))
    for start in range(0, int(rows.shape[0]), pieces):
        batch = rows[start : start + pieces]
        fired = sae.encode(batch).abs().amax(dim=0).detach().cpu() > 1e-8
        alive |= fired
    return int((~alive).sum())


def _resample_dead(sae: SparseAutoencoder, rows: Tensor, dead: Tensor) -> None:
    """Point dead decoder columns at high-error residuals and tie the encoder."""
    index = dead.nonzero().flatten()
    if index.numel() == 0 or rows.shape[0] == 0:
        return
    recon, _features = sae(rows)
    error = (rows - recon).detach()
    order = torch.argsort(error.norm(dim=-1), descending=True)
    for slot, feature in enumerate(index.tolist()):
        direction = error[int(order[slot % int(order.numel())])]
        norm = torch.linalg.vector_norm(direction).clamp(min=1e-8)
        unit = direction / norm
        sae.decoder.weight[:, int(feature)] = unit.to(dtype=sae.decoder.weight.dtype)
        sae.encoder.weight[int(feature)] = unit.to(dtype=sae.encoder.weight.dtype)
        sae.encoder.bias[int(feature)] = 0


def sae_metrics(sae: SparseAutoencoder, activations: Tensor, *, dead_eps: float = 1e-8, chunk: int = 4096) -> dict:
    """Reconstruction, per-dim variance, L0, and dead features on these rows.

    ``explained_variance`` uses every dimension. ``explained_variance_non_outlier``
    drops dimensions whose raw standard deviation is at least 10 times the median.
    ``explained_variance_per_dim`` is the mean of the per-dimension scores.
    """
    rows = activations.detach().float()
    if rows.ndim != 2:
        raise ValueError("activations must be [rows, width]")
    device = next(sae.parameters()).device
    feat_max = None
    l0_sum = 0.0
    centered_sq = torch.zeros(int(rows.shape[1]), dtype=torch.float32)
    error_sq = torch.zeros(int(rows.shape[1]), dtype=torch.float32)
    mean = rows.mean(dim=0)
    pieces = max(1, int(chunk))
    for start in range(0, int(rows.shape[0]), pieces):
        batch = rows[start : start + pieces].to(device)
        recon, features = sae.reconstruct(batch)
        recon = recon.cpu()
        features = features.detach().cpu()
        batch = batch.cpu()
        error = (recon - batch).pow(2)
        error_sq += error.sum(dim=0)
        centered_sq += (batch - mean).pow(2).sum(dim=0)
        alive = features.abs().amax(dim=0)
        feat_max = alive if feat_max is None else torch.maximum(feat_max, alive)
        l0_sum += float((features.abs() > float(dead_eps)).float().sum())
    n_rows = max(1, int(rows.shape[0]))
    var_d = (centered_sq / n_rows).clamp(min=1e-12)
    mse_d = error_sq / n_rows
    mse = float(mse_d.mean())
    variance = float(var_d.mean())
    per_dim = 1.0 - mse_d / var_d
    outlier = sae.outlier_dim.detach().cpu() if sae.normalized else var_d > 10.0 * var_d.median()
    keep = ~outlier
    if bool(keep.any()) and bool(outlier.any()):
        non_outlier = float(1.0 - mse_d[keep].mean() / var_d[keep].mean().clamp(min=1e-12))
    else:
        non_outlier = float(1.0 - mse / variance)
    alive = feat_max if feat_max is not None else torch.zeros(int(sae.encoder.out_features))
    return {
        "mse": float(mse),
        "explained_variance": float(1.0 - mse / variance),
        "explained_variance_per_dim": float(per_dim.mean()),
        "explained_variance_non_outlier": non_outlier,
        "outlier_dims": int(outlier.sum()),
        "l0": l0_sum / max(1, int(rows.shape[0])),
        "dead_features": int((alive <= float(dead_eps)).sum()),
        "dead_features_initial": int(getattr(sae, "dead_features_initial", alive.numel())),
        "dead_trace": [int(item) for item in getattr(sae, "dead_trace", [])],
        "n_features": int(alive.numel()),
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
    token_budget: int | None = None,
    skip_bos: bool = True,
) -> dict:
    """Non-BOS residuals at each layer. Unique texts are cached, then repeated.

    Position 0 is the BOS or attention-sink slot and is left out when the
    sequence has another token. ``token_budget`` repeats the cache until
    that many rows exist. The repeat stays in memory and does not re-forward.
    """
    chosen = resolve_layers(len(decoder_layers(model)), layers)
    acts: dict[int, list[Tensor]] = {layer: [] for layer in chosen}
    records: list[dict] = []
    decoder = decoder_layers(model)
    device = next(model.parameters()).device
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        item = str(text)
        if item not in seen:
            seen.add(item)
            unique.append(item)
    for text_index, text in enumerate(unique):
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=int(max_length))
        ids = encoded["input_ids"].to(device)
        captured: dict[int, Tensor] = {}

        def make(layer: int):
            def post(module, args, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer] = hidden.detach()[0].float().cpu()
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
        words = text.split()
        snippet = _snippet(text, max(0, len(words) - 6), len(words))
        length = int(captured[chosen[0]].shape[0]) if chosen else 0
        start = 1 if skip_bos and length > 1 else 0
        for pos in range(start, length):
            records.append({"text_index": text_index, "position": pos, "snippet": snippet})
            for layer in chosen:
                acts[layer].append(captured[layer][pos])
        if token_budget is not None and len(records) >= int(token_budget):
            break
    stacked = {layer: torch.stack(rows) for layer, rows in acts.items() if rows}
    seen_unique = len(records)
    budget = 0 if token_budget is None else int(token_budget)
    if seen_unique > 0 and budget > seen_unique:
        repeats = (budget + seen_unique - 1) // seen_unique
        stacked = {layer: rows.repeat((repeats, 1))[:budget] for layer, rows in stacked.items()}
        records = [records[index % seen_unique] for index in range(budget)]
        unique_tokens = seen_unique
    elif seen_unique > 0 and 0 < budget < seen_unique:
        stacked = {layer: rows[:budget] for layer, rows in stacked.items()}
        records = records[:budget]
        unique_tokens = budget
    else:
        unique_tokens = seen_unique
    return {
        "layers": chosen,
        "acts": stacked,
        "records": records,
        "tokens": len(records),
        "unique_tokens": unique_tokens,
        "unique_texts": len(unique),
        "skipped_bos": bool(skip_bos),
    }


def ce_recovered(baseline_logprob: float, spliced_logprob: float, floor_logprob: float) -> float:
    """Fraction of the gap from the floor reconstruction back to the baseline.

    One means the splice matches the baseline. Zero means it matches the floor.
    """
    gap = float(baseline_logprob) - float(floor_logprob)
    if abs(gap) < 1e-8:
        return 1.0 if abs(float(spliced_logprob) - float(baseline_logprob)) < 1e-6 else 0.0
    return (float(spliced_logprob) - float(floor_logprob)) / gap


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
    """Perplexity when this layer's residual is replaced by the SAE.

    The floor replaces later positions with the training mean. Position 0
    stays, matching the tokens the SAE did not train on. ``ce_recovered``
    is the fraction of that gap the SAE wins back. It is the quality gate.
    """
    device = next(model.parameters()).device
    block = decoder_layers(model)[int(layer)]
    sae_device = next(sae.parameters()).device

    def replace(hidden: Tensor, values: Tensor) -> Tensor:
        updated = hidden.clone()
        start = 1 if int(hidden.shape[1]) > 1 else 0
        piece = values.reshape_as(hidden)[:, start:]
        updated[:, start:] = piece.to(device=hidden.device, dtype=hidden.dtype)
        return updated

    def sae_hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        recon, _features = sae.reconstruct(hidden.to(sae_device))
        updated = replace(hidden, recon)
        if isinstance(output, tuple):
            return (updated,) + tuple(output[1:])
        return updated

    def floor_hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if sae.normalized:
            mean = sae.input_mean.detach().float().to(hidden.device)
            values = mean.view(1, 1, -1).expand_as(hidden.float())
        else:
            values = torch.zeros_like(hidden.float())
        updated = replace(hidden, values)
        if isinstance(output, tuple):
            return (updated,) + tuple(output[1:])
        return updated

    def score(hook) -> list[float]:
        found = []
        for text in texts:
            encoded = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=int(max_length))
            ids = encoded["input_ids"].to(device)
            prompt_len = 1 if int(ids.shape[-1]) < 2 else int(ids.shape[-1]) // 2
            handle = None if hook is None else block.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    found.append(float(sequence_score(model, ids[0], prompt_len, ledger).detach()))
            finally:
                if handle is not None:
                    handle.remove()
        return found

    base_lp = score(None)
    edit_lp = score(sae_hook)
    floor_lp = score(floor_hook)
    base_mean = sum(base_lp) / len(base_lp) if base_lp else 0.0
    edit_mean = sum(edit_lp) / len(edit_lp) if edit_lp else 0.0
    floor_mean = sum(floor_lp) / len(floor_lp) if floor_lp else 0.0
    base_ppl = float(torch.exp(torch.tensor(-base_mean)))
    edit_ppl = float(torch.exp(torch.tensor(-edit_mean)))
    recovered = ce_recovered(base_mean, edit_mean, floor_mean)
    return {
        "layer": int(layer),
        "n": len(texts),
        "baseline_logprob": base_mean,
        "spliced_logprob": edit_mean,
        "floor_logprob": floor_mean,
        "delta_logprob": edit_mean - base_mean,
        "baseline_ppl": base_ppl,
        "spliced_ppl": edit_ppl,
        "ppl_hit": edit_ppl - base_ppl,
        "ce_recovered": recovered,
        "quality_gate": recovered,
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
    _recon, features = sae.reconstruct(activations.detach().float())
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
    pos = sae.reconstruct(positive.detach().float())[1].mean(dim=0)
    neg = sae.reconstruct(negative.detach().float())[1].mean(dim=0)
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
    _raw, features = sae.reconstruct(flat)
    clamped = features.clone()
    clamped[:, int(feature)] = clamped[:, int(feature)].clamp(max=float(ceiling))
    delta = sae.decode(clamped) - sae.decode(features)
    if sae.normalized:
        scale = sae.input_scale.detach().float()
        std = sae.input_std.detach().float()
        delta = delta * std * scale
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
    budget = None if op.get("token_budget") is None else int(op["token_budget"])
    collected = collect_residuals(
        model,
        tokenizer,
        texts,
        layers,
        ledger,
        max_length=int(op.get("max_length") or 64),
        token_budget=budget,
    )
    expansion = int(op.get("expansion") or 8)
    kind = str(op.get("kind") or "topk")
    k = int(op.get("k") or 32)
    aux_k = int(op["aux_k"]) if op.get("aux_k") is not None else max(4 * k, 32)
    resample_every = int(op["resample_every"]) if op.get("resample_every") is not None else 100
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
            k=k,
            l1=float(op.get("l1") or 1e-3),
            steps=int(op.get("steps") or 100),
            lr=float(op.get("lr") or 1e-3),
            batch=int(op.get("batch") or 256),
            seed=int(op.get("seed") or 0),
            aux_k=aux_k,
            aux_coef=float(op.get("aux_coef") or 0.03125),
            resample_every=resample_every,
            dead_window=int(op.get("dead_window") or 32),
        )
        metrics = sae_metrics(sae, acts)
        splice_n = min(len(texts), int(op.get("splice_items") or 4))
        metrics["splice"] = splice_perplexity(
            model, tokenizer, sae, layer, texts[:splice_n], ledger, max_length=int(op.get("max_length") or 64)
        )
        card_n = min(int(acts.shape[0]), int(op.get("card_rows") or 2048))
        if card_n < int(acts.shape[0]):
            picker = torch.Generator()
            picker.manual_seed(int(op.get("seed") or 0) + int(layer))
            index = torch.randperm(int(acts.shape[0]), generator=picker)[:card_n]
            card_acts = acts[index]
            card_records = [collected["records"][int(item)] for item in index.tolist()]
        else:
            card_acts = acts
            card_records = collected["records"]
        cards = feature_cards(
            sae,
            card_acts,
            card_records,
            model=model,
            tokenizer=tokenizer,
            top_features=int(op.get("top_features") or 4),
        )
        splice = metrics["splice"]
        print(
            f"sae L{int(layer)} tokens={collected['tokens']} unique={collected['unique_tokens']} "
            f"dead {metrics['dead_features_initial']}->{metrics['dead_features']}/{metrics['n_features']} "
            f"trace={metrics['dead_trace']} ev={metrics['explained_variance']:.3f} "
            f"per_dim={metrics['explained_variance_per_dim']:.3f} "
            f"non_outlier={metrics['explained_variance_non_outlier']:.3f} "
            f"ppl {splice['baseline_ppl']:.2f}->{splice['spliced_ppl']:.2f} ce={splice['ce_recovered']:.3f}",
            flush=True,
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
        "tokens": int(collected["tokens"]),
        "unique_tokens": int(collected["unique_tokens"]),
        "unique_texts": int(collected["unique_texts"]),
        "aux_k": int(aux_k),
        "resample_every": int(resample_every),
        "contrasts": linked,
        "feature_edit": baked,
        "clamp_baked": False,
    }
