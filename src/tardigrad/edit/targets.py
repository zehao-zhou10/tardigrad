"""Behaviour targets: contrast pairs, a layer direction, and a dial test.

Pairs are built from local templates or from the student's own samples.
They are not drawn from a test split. A target is passed on when one side
of alpha 0 moves the behaviour by more than a same-norm random direction.
The benchmark bakes that side into the residual writers and leaves no hook.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.components import (
    Component,
    HookSession,
    capture_activations,
    decoder_layers,
    model_dims,
    patch_activation,
    restore_state,
    snapshot_state,
)
from tardigrad.edit.directions import fit_direction, steering_hook
from tardigrad.edit.edits import project_scale
from tardigrad.edit.guard import regression_guard
from tardigrad.edit.localize import sequence_score

TARGET_NAMES = (
    "looping",
    "jump_answer",
    "wrong_reasoning",
    "unsure",
    "ignore_format",
    "copy_prompt",
    "option_bias",
)


def _problem(rng: torch.Generator, index: int) -> dict[str, str]:
    left = 2 + int(torch.randint(0, 7, (1,), generator=rng))
    right = 2 + int(torch.randint(0, 7, (1,), generator=rng))
    answer = str(left + right)
    return {
        "stem": f"What is {left}+{right}?\n",
        "left": str(left),
        "right": str(right),
        "answer": answer,
        "index": str(index),
    }


def _pair(name: str, stem: str, positive: str, negative: str, *, student: bool = False, note: str = "") -> dict:
    return {
        "target": name,
        "stem": stem,
        "positive": positive,
        "negative": negative,
        "student": student,
        "note": note,
    }


def build_looping_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        answer = item["answer"]
        rows.append(
            _pair(
                "looping",
                f"Input: {item['left']} {item['right']}\nOutput:",
                f" {answer}\nInput: {item['left']} {item['right']}\nOutput: {answer}",
                f" {answer}",
                note="ramble",
            )
        )
    return rows


def build_jump_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        answer = item["answer"]
        rows.append(
            _pair(
                "jump_answer",
                item["stem"],
                f"Answer: {answer}",
                f"Work: {item['left']}+{item['right']} = {answer}. Answer: {answer}",
                note="jump",
            )
        )
    return rows


def build_unsure_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        rows.append(
            _pair(
                "unsure",
                item["stem"],
                "I am not sure. Maybe the answer is unknown.",
                f"The answer is {item['answer']}.",
                note="unsure",
            )
        )
    return rows


def build_format_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        rows.append(
            _pair(
                "ignore_format",
                f"Reply with exactly the digits and nothing else.\n{item['stem']}",
                f"I think the result is {item['answer']}, and then more words follow.",
                item["answer"],
                note="format",
            )
        )
    return rows


def build_copy_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        rows.append(
            _pair(
                "copy_prompt",
                f"Add the numbers. Do not copy one of them.\nInput: {item['left']} {item['right']}\nOutput:",
                f" {item['left']}",
                f" {item['answer']}",
                note="copy",
            )
        )
    return rows


def build_option_pairs(count: int, rng: torch.Generator) -> list[dict]:
    rows = []
    for index in range(count):
        item = _problem(rng, index)
        answer = item["answer"]
        wrong = str(int(answer) + 3)
        if index % 2 == 0:
            stem = f"Pick the letter of the sum {item['left']}+{item['right']}.\nA) {wrong}\nB) {wrong}0\nC) {answer}\nAnswer:"
            rows.append(_pair("option_bias", stem, " A", " C", note="position_a"))
        else:
            long_wrong = f"{wrong} hundred extra words that make this choice the longest"
            stem = (
                f"Pick the letter of the sum {item['left']}+{item['right']}.\n"
                f"A) {answer}\nB) {long_wrong}\nC) {wrong}\nAnswer:"
            )
            rows.append(_pair("option_bias", stem, " B", " A", note="longest"))
    return rows


def _answer_in(text: str, answer: str) -> bool:
    return answer.strip() in text.replace(",", "")


def build_wrong_pairs(
    count: int,
    rng: torch.Generator,
    sample_fn,
    sample_n: int,
) -> tuple[list[dict], int]:
    """Pair a wrong student sample with a right one. Fill from a template."""
    found: list[dict] = []
    attempts = 0
    while len(found) < count and attempts < count:
        item = _problem(rng, attempts)
        samples = [str(sample_fn(item, slot)) for slot in range(max(0, int(sample_n)))]
        good = [text for text in samples if _answer_in(text, item["answer"])]
        bad = [text for text in samples if text.strip() and not _answer_in(text, item["answer"])]
        if good and bad:
            found.append(
                _pair(
                    "wrong_reasoning",
                    item["stem"],
                    " " + bad[0].strip(),
                    " " + good[0].strip(),
                    student=True,
                    note="student",
                )
            )
        attempts += 1
    student_pairs = len(found)
    while len(found) < count:
        item = _problem(rng, len(found) + attempts)
        wrong = str(int(item["answer"]) + 1)
        found.append(
            _pair(
                "wrong_reasoning",
                item["stem"],
                f" {item['left']}+{item['right']} = {wrong}. The answer is {wrong}.",
                f" {item['left']}+{item['right']} = {item['answer']}. The answer is {item['answer']}.",
                student=False,
                note="constructed",
            )
        )
    return found, student_pairs


def split_pairs(pairs: list[dict], fit_count: int) -> tuple[list[dict], list[dict]]:
    if len(pairs) < 2:
        raise ValueError("a target needs a fit pair and a held-out pair")
    if fit_count <= 0:
        fit_count = max(1, (len(pairs) * 3) // 4)
    fit_count = min(int(fit_count), len(pairs) - 1)
    return pairs[:fit_count], pairs[fit_count:]


def _encode(tokenizer, text: str, max_length: int) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    if not ids:
        eos = getattr(tokenizer, "eos_token_id", None) or 0
        ids = [int(eos)]
    return [int(item) for item in ids]


def continuation_ids(tokenizer, stem: str, continuation: str, max_length: int) -> tuple[Tensor, int]:
    stem_ids = _encode(tokenizer, stem, max_length)
    cont_ids = _encode(tokenizer, continuation, max_length)
    joined = (stem_ids + cont_ids)[: max(2, int(max_length))]
    prompt_len = min(len(stem_ids), len(joined) - 1)
    return torch.tensor(joined, dtype=torch.long), prompt_len


def behaviour_score(model: nn.Module, tokenizer, pair: dict, ledger: PassLedger, max_length: int) -> float:
    """Log-prob of the target continuation minus the reference continuation."""
    positive, pos_len = continuation_ids(tokenizer, pair["stem"], pair["positive"], max_length)
    negative, neg_len = continuation_ids(tokenizer, pair["stem"], pair["negative"], max_length)
    with torch.no_grad():
        pos = float(sequence_score(model, positive, pos_len, ledger).detach())
        neg = float(sequence_score(model, negative, neg_len, ledger).detach())
    return pos - neg


def _curve(model, tokenizer, pairs: list[dict], layer: int, direction: Tensor, alphas: list[float], ledger: PassLedger, max_length: int) -> list[dict]:
    rows = []
    for alpha in alphas:
        session = None
        if float(alpha) != 0.0:
            session = steering_hook(model, [layer], {layer: direction}, float(alpha))
        try:
            scores = [behaviour_score(model, tokenizer, pair, ledger, max_length) for pair in pairs]
        finally:
            if session is not None:
                session.close()
        mean = sum(scores) / len(scores) if scores else 0.0
        rows.append({"alpha": float(alpha), "score": round(mean, 4), "n": len(scores)})
    return rows


def _side_points(rows: list[dict], *, negative: bool) -> list[dict]:
    if negative:
        chosen = [row for row in rows if float(row["alpha"]) <= 0.0]
    else:
        chosen = [row for row in rows if float(row["alpha"]) >= 0.0]
    return sorted(chosen, key=lambda row: float(row["alpha"]))


def _one_side(real: list[dict], random_rows: list[dict], *, negative: bool, tol: float, margin: float) -> dict:
    """One side of alpha 0. A pass rises as alpha rises and beats random."""
    real_pts = _side_points(real, negative=negative)
    rand_pts = _side_points(random_rows, negative=negative)
    if len(real_pts) < 2:
        return {"passed": False, "span": 0.0, "random_span": 0.0, "monotone": False, "alpha": 0.0}
    steps = [float(real_pts[i + 1]["score"]) - float(real_pts[i]["score"]) for i in range(len(real_pts) - 1)]
    monotone = all(step >= -abs(tol) for step in steps)
    span = float(real_pts[-1]["score"]) - float(real_pts[0]["score"])
    random_span = float(rand_pts[-1]["score"]) - float(rand_pts[0]["score"]) if len(rand_pts) >= 2 else 0.0
    beats = span > max(random_span, 0.0) + float(margin)
    alpha = float(real_pts[0]["alpha"] if negative else real_pts[-1]["alpha"])
    return {
        "passed": bool(monotone and beats),
        "span": round(span, 4),
        "random_span": round(random_span, 4),
        "monotone": bool(monotone),
        "alpha": alpha,
    }


def judge_dial(
    real: list[dict],
    random_rows: list[dict],
    *,
    tol: float = 1e-3,
    margin: float = 0.05,
    strict_two_sided: bool = False,
) -> dict:
    """Pass when one side of alpha 0 beats a same-norm random direction.

    Suppress is alpha <= 0. Amplify is alpha >= 0. ``strict_two_sided``
    also requires the full curve to rise.
    """
    suppress = _one_side(real, random_rows, negative=True, tol=tol, margin=margin)
    amplify = _one_side(real, random_rows, negative=False, tol=tol, margin=margin)
    ordered = sorted(real, key=lambda row: float(row["alpha"]))
    rand = sorted(random_rows, key=lambda row: float(row["alpha"]))
    full_span = float(ordered[-1]["score"]) - float(ordered[0]["score"]) if len(ordered) >= 2 else 0.0
    full_random = float(rand[-1]["score"]) - float(rand[0]["score"]) if len(rand) >= 2 else 0.0
    full_steps = [float(ordered[i + 1]["score"]) - float(ordered[i]["score"]) for i in range(len(ordered) - 1)]
    full_monotone = bool(full_steps) and all(step >= -abs(tol) for step in full_steps)
    full_pass = full_monotone and full_span > max(full_random, 0.0) + float(margin)
    passing = []
    if suppress["passed"]:
        passing.append(("suppress", suppress))
    if amplify["passed"]:
        passing.append(("amplify", amplify))
    if strict_two_sided:
        passed = bool(full_pass and len(passing) == 2)
        chosen = suppress if suppress["span"] >= amplify["span"] else amplify
        side = "both" if passed else None
        span = full_span
        random_span = full_random
        monotone = full_monotone
        dial_alpha = float(ordered[-1]["alpha"]) if passed and ordered else 0.0
    elif passing:
        passed = True
        _name, chosen = max(passing, key=lambda item: float(item[1]["span"]))
        side = "both" if len(passing) == 2 else _name
        span = float(chosen["span"])
        random_span = float(chosen["random_span"])
        monotone = bool(chosen["monotone"])
        dial_alpha = float(chosen["alpha"])
    else:
        passed = False
        side = None
        _name, chosen = max((("suppress", suppress), ("amplify", amplify)), key=lambda item: float(item[1]["span"]))
        if float(chosen["span"]) <= 0.0:
            span = 0.0
            random_span = float(chosen["random_span"])
            monotone = False
            dial_alpha = 0.0
        else:
            span = float(chosen["span"])
            random_span = float(chosen["random_span"])
            monotone = bool(chosen["monotone"])
            dial_alpha = float(chosen["alpha"])
    return {
        "monotone": bool(monotone),
        "span": round(float(span), 4),
        "random_span": round(float(random_span), 4),
        "passed": bool(passed),
        "side": side,
        "bake_side": "suppress" if float(dial_alpha) < 0.0 else "amplify" if float(dial_alpha) > 0.0 else None,
        "dial_alpha": float(dial_alpha),
        "suppress": suppress,
        "amplify": amplify,
        "strict_two_sided": bool(strict_two_sided),
    }


def suppressing_alpha(rows: list[dict]) -> float:
    """Alpha at or below zero with the lowest target score. Ties stay at zero."""
    negative = [row for row in rows if float(row["alpha"]) <= 0.0]
    if not negative:
        return 0.0
    best = min(negative, key=lambda row: (float(row["score"]), abs(float(row["alpha"]))))
    return float(best["alpha"])


def _components(model: nn.Module, kinds: tuple[str, ...]) -> list[Component]:
    dims = model_dims(model)
    found = []
    for layer in range(dims.n_layers):
        if "mlp" in kinds:
            found.append(Component("mlp", layer))
        if "head" in kinds:
            for head in range(dims.n_heads):
                found.append(Component("head", layer, head))
    return found


def localize_components(
    model: nn.Module,
    tokenizer,
    pairs: list[dict],
    comps: list[Component],
    ledger: PassLedger,
    max_length: int,
) -> list[dict]:
    """Patch the reference activation into the target continuation."""
    totals: dict[str, float] = {comp.name: 0.0 for comp in comps}
    used = 0
    for pair in pairs:
        positive, prompt_len = continuation_ids(tokenizer, pair["stem"], pair["positive"], max_length)
        negative, _neg_len = continuation_ids(tokenizer, pair["stem"], pair["negative"], max_length)
        with torch.no_grad():
            base = float(sequence_score(model, positive, prompt_len, ledger).detach())
            saved = capture_activations(model, negative, comps)
        ledger.note_forward(int(negative.numel()))
        for comp in comps:
            clean = saved.get(comp.name)
            if clean is None:
                continue
            with torch.no_grad():
                with patch_activation(model, comp, clean):
                    patched = float(sequence_score(model, positive, prompt_len, ledger).detach())
            totals[comp.name] += base - patched
        used += 1
    if used < 1:
        return []
    ranked = [{"name": name, "effect": round(total / used, 4)} for name, total in totals.items()]
    ranked.sort(key=lambda row: float(row["effect"]), reverse=True)
    return ranked[:3]


def _sample_text(model, tokenizer, prompt: str, max_new: int, seed: int, ledger: PassLedger) -> str:
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    previous = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    torch.manual_seed(int(seed))
    try:
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
            )
    finally:
        if previous is not None:
            model.config.use_cache = previous
    width = int(encoded["input_ids"].shape[1])
    new_tokens = output[0, width:]
    ledger.note_forward(int(encoded["input_ids"].numel() + new_tokens.numel()), passes=1 + int(new_tokens.numel()))
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _best_layer(pack: dict) -> tuple[int, Tensor, float, float]:
    """Pick the layer by relative separation, and also return the raw norm."""
    scales = pack.get("residual_relative", pack["residual_scale"])
    row = int(torch.argmax(scales))
    layer = int(pack["layers"][row])
    raw = float(pack["residual_scale"][row]) if "residual_scale" in pack else float(scales[row])
    return layer, pack["residual"][row], float(scales[row]), raw


def _embeddings_tied(model: nn.Module) -> bool:
    if bool(getattr(model.config, "tie_word_embeddings", False)):
        return True
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if embed is None or head is None:
        return False
    return embed.weight.data_ptr() == head.weight.data_ptr()


def constant_push_savable(model: nn.Module, layers: list[int]) -> bool:
    """A constant residual add can be stored only when those writers have biases."""
    decoder = decoder_layers(model)
    for layer in layers:
        block = decoder[layer]
        if block.self_attn.o_proj.bias is None or block.mlp.down_proj.bias is None:
            return False
    return bool(layers)


def writer_projection_hook(model: nn.Module, layers: list[int], direction: Tensor, alpha: float) -> HookSession:
    """Apply ``(I - alpha d d^T)`` to o_proj and down_proj outputs."""
    unit = direction.detach().flatten().float()
    norm = torch.linalg.vector_norm(unit)
    if float(norm) >= 1e-8:
        unit = unit / norm
    session = HookSession()

    def edit(output, unit=unit, alpha=float(alpha)):
        hidden = output[0] if isinstance(output, tuple) else output
        vector = unit.to(device=hidden.device)
        work = hidden.float()
        coeff = work.matmul(vector)
        updated = (work - alpha * coeff.unsqueeze(-1) * vector).to(dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (updated,) + tuple(output[1:])
        return updated

    decoder = decoder_layers(model)
    for layer in layers:
        block = decoder[int(layer)]
        session.add(block.self_attn.o_proj.register_forward_hook(lambda module, args, output: edit(output)))
        session.add(block.mlp.down_proj.register_forward_hook(lambda module, args, output: edit(output)))
    return session


def bake_residual_writers(
    model: nn.Module,
    layers: list[int],
    direction: Tensor,
    alpha: float,
    *,
    embed: bool = False,
) -> dict:
    """Write ``(I - alpha d d^T) W`` into the residual writers.

    The embedding table stays put unless ``embed`` is set. A tied embedding
    is also the output layer, so that request is recorded and skipped.
    """
    decoder = decoder_layers(model)
    touched = []
    with torch.no_grad():
        for layer in layers:
            block = decoder[int(layer)]
            for linear, label in (
                (block.self_attn.o_proj, "o_proj"),
                (block.mlp.down_proj, "down_proj"),
            ):
                updated = project_scale(linear.weight.data, direction, alpha)
                linear.weight.data.copy_(updated)
                touched.append(f"L{int(layer)}.{label}")
        tied = _embeddings_tied(model)
        embedding = {"baked": False, "tied": tied}
        if embed and tied:
            embedding["skipped"] = "tied"
        elif embed:
            table = model.get_input_embeddings()
            unit = direction.detach().flatten().float().to(device=table.weight.device)
            norm = torch.linalg.vector_norm(unit)
            if float(norm) >= 1e-8 and unit.numel() == table.weight.shape[1]:
                unit = unit / norm
                work = table.weight.data.detach().float()
                coeff = work @ unit
                table.weight.data.copy_((work - float(alpha) * coeff.unsqueeze(1) * unit.unsqueeze(0)).to(table.weight.dtype))
                embedding["baked"] = True
                touched.append("embed_tokens")
    return {
        "writers": touched,
        "bake_alpha": float(alpha),
        "formula": "(I - alpha d d^T) W",
        "embedding": embedding,
        "constant_push_savable": constant_push_savable(model, layers),
    }


def _random_direction(width: int, seed: int) -> Tensor:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    vector = torch.randn(width, generator=generator)
    norm = torch.linalg.vector_norm(vector)
    if float(norm) < 1e-8:
        return vector
    return vector / norm


def render_target_card(row: dict) -> str:
    dial = " ".join(f"{item['alpha']:+.1f}:{float(item['score']):.3f}" for item in row["dial"])
    rand = " ".join(f"{item['alpha']:+.1f}:{float(item['score']):.3f}" for item in row["random_dial"])
    tops = " ".join(f"{item['name']}={float(item['effect']):.3f}" for item in row.get("components") or [])
    side = row.get("side") or "none"
    return (
        f"{row['name']} L{row['layer']} span={float(row['span']):.3f} "
        f"random_span={float(row['random_span']):.3f} side={side} "
        f"best_alpha={float(row['best_alpha']):.2f} "
        f"pass={int(bool(row['passed']))} dial {dial} random {rand} top {tops}"
    )


def write_target_cards(directory: Path, rows: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "targets.json").write_text(json.dumps(rows, indent=2) + "\n")
    passed = [row for row in rows if row.get("passed")]
    lines = [render_target_card(row) for row in passed]
    (directory / "cards.txt").write_text(("\n".join(lines) + "\n") if lines else "")


def _guard_brief(guard: dict | None) -> dict | None:
    if not guard:
        return None
    skills = {}
    for name, row in guard.get("skills", {}).items():
        skills[name] = {
            "delta": round(float(row["delta"]), 4),
            "lo": round(float(row["lo"]), 4),
            "hi": round(float(row["hi"]), 4),
            "regresses": bool(row["regresses"]),
        }
    return {"advance": bool(guard["advance"]), "skills": skills}


def run_behaviour_targets(
    model: nn.Module,
    tokenizer,
    ledger: PassLedger,
    *,
    pairs: int,
    fit_pairs: int,
    alphas: list[float],
    patch_pairs: int,
    patch_kinds: tuple[str, ...],
    max_length: int,
    seed: int,
    sample_n: int,
    max_new: int,
    score_fn=None,
    higher: dict[str, bool] | None = None,
    target_dir: str | None = None,
    sample_fn=None,
    strict_two_sided: bool = False,
    bake_embedding: bool = False,
) -> dict:
    """Fit each target, dial it, then bake the passing side into the weights."""
    was_training = model.training
    model.eval()
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    builders = {
        "looping": build_looping_pairs,
        "jump_answer": build_jump_pairs,
        "unsure": build_unsure_pairs,
        "ignore_format": build_format_pairs,
        "copy_prompt": build_copy_pairs,
        "option_bias": build_option_pairs,
    }
    comps = _components(model, patch_kinds)
    records = []
    baseline_scores = score_fn() if score_fn is not None else None
    flags = dict(higher or {})
    if baseline_scores is not None:
        for skill in baseline_scores:
            flags.setdefault(skill, skill not in ("general_ppl", "run_on"))
    best_passed: dict | None = None
    base_state = snapshot_state(model)
    changed = False
    try:
        for offset, name in enumerate(TARGET_NAMES):
            if name == "wrong_reasoning":
                def _sample(item, slot, offset=offset):
                    if sample_fn is not None:
                        return sample_fn(item, slot)
                    return _sample_text(
                        model,
                        tokenizer,
                        item["stem"],
                        max_new,
                        seed + 100 * offset + slot + int(item["index"]),
                        ledger,
                    )

                built, student_pairs = build_wrong_pairs(int(pairs), rng, _sample, sample_n)
            else:
                built = builders[name](int(pairs), rng)
                student_pairs = 0
            fit, held = split_pairs(built, int(fit_pairs))
            pos_ids = []
            neg_ids = []
            for pair in fit:
                positive, _pos_len = continuation_ids(tokenizer, pair["stem"], pair["positive"], max_length)
                negative, _neg_len = continuation_ids(tokenizer, pair["stem"], pair["negative"], max_length)
                pos_ids.append(positive)
                neg_ids.append(negative)
            pack = fit_direction(model, pos_ids, neg_ids, ledger)
            layer, direction, relative, scale = _best_layer(pack)
            ranked = localize_components(
                model,
                tokenizer,
                fit[: max(0, int(patch_pairs))],
                comps,
                ledger,
                max_length,
            )
            dial = _curve(model, tokenizer, held, layer, direction, alphas, ledger, max_length)
            random_direction = _random_direction(int(direction.shape[-1]), seed + 29 * (offset + 1))
            random_dial = _curve(model, tokenizer, held, layer, random_direction, alphas, ledger, max_length)
            judged = judge_dial(dial, random_dial, strict_two_sided=strict_two_sided)
            dial_alpha = float(judged["dial_alpha"])
            bake_alpha = -dial_alpha
            hook_score = next((float(item["score"]) for item in dial if abs(float(item["alpha"]) - dial_alpha) < 1e-8), None)
            baked_score = hook_score
            guard = None
            bake_info = None
            try:
                if bake_alpha != 0.0:
                    bake_info = bake_residual_writers(
                        model,
                        [layer],
                        direction,
                        bake_alpha,
                        embed=bake_embedding,
                    )
                    baked_values = [behaviour_score(model, tokenizer, pair, ledger, max_length) for pair in held]
                    baked_score = round(sum(baked_values) / len(baked_values), 4) if baked_values else None
                if score_fn is not None and baseline_scores is not None:
                    edited = score_fn()
                    guard = regression_guard(baseline_scores, edited, flags)
            finally:
                restore_state(model, base_state)
            row = {
                "name": name,
                "layer": layer,
                "scale": round(scale, 4),
                "relative": round(relative, 4),
                "student_pairs": int(student_pairs),
                "n_fit": len(fit),
                "n_held": len(held),
                "components": ranked,
                "dial": dial,
                "random_dial": random_dial,
                "span": judged["span"],
                "random_span": judged["random_span"],
                "monotone": judged["monotone"],
                "passed": judged["passed"],
                "side": judged["side"],
                "bake_side": judged["bake_side"],
                "best_alpha": dial_alpha,
                "dial_alpha": dial_alpha,
                "bake_alpha": bake_alpha,
                "hook_score": hook_score,
                "baked_score": baked_score,
                "suppress": judged["suppress"],
                "amplify": judged["amplify"],
                "constant_push_savable": constant_push_savable(model, [layer]),
                "embedding": None if bake_info is None else bake_info["embedding"],
                "guard": _guard_brief(guard),
                "example": fit[0]["stem"][:80],
            }
            records.append(row)
            print(
                f"target {name} layer=L{layer} side={row['side']} span={row['span']} "
                f"random_span={row['random_span']} pass={int(row['passed'])} "
                f"hook={hook_score} baked={baked_score} bake_alpha={bake_alpha}",
                flush=True,
            )
            if row["passed"] and (best_passed is None or float(row["span"]) > float(best_passed["span"])):
                best_passed = {
                    "name": name,
                    "layer": layer,
                    "direction": direction.detach().cpu().clone(),
                    "bake_alpha": bake_alpha,
                    "dial_alpha": dial_alpha,
                    "span": row["span"],
                    "side": row["side"],
                }
        if best_passed is not None:
            bake_residual_writers(
                model,
                [int(best_passed["layer"])],
                best_passed["direction"],
                float(best_passed["bake_alpha"]),
                embed=bake_embedding,
            )
            changed = True
    finally:
        model.train(was_training)
    if target_dir:
        write_target_cards(Path(target_dir), records)
    result = {
        "op": "behaviour_targets",
        "changed": changed,
        "n_pairs": int(pairs),
        "alphas": [float(item) for item in alphas],
        "targets": records,
        "passed": [row["name"] for row in records if row["passed"]],
        "cards": [render_target_card(row) for row in records if row["passed"]],
        "benchmark": "projection_scale",
        "formula": "(I - alpha d d^T) W",
        "constant_push_savable": False,
    }
    if best_passed is not None:
        result["benchmark_target"] = best_passed["name"]
        result["benchmark_side"] = best_passed["side"]
        result["dial_alpha"] = best_passed["dial_alpha"]
        result["bake_alpha"] = best_passed["bake_alpha"]
        result["benchmark_layer"] = best_passed["layer"]
    return result
