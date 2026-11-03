"""Ask an OpenAI-compatible model for a batch of weight edits, then score them.

The local default loads Qwen through the router and unloads it before
scoring. A hosted base URL can skip that load. Search-split scores are the
only results sent back. The held-out split is scored once, at the end.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.cards import build_cards, render_card, write_cards
from tardigrad.edit.components import Component, decoder_layers, model_dims, restore_state, snapshot_state
from tardigrad.edit.edits import (
    ablate_component_weights,
    apply_block_refit,
    bake_steering,
    collect_linear_io,
    orthogonalize_module,
    project_out,
    region_swap,
)
from tardigrad.edit.guard import regression_guard
from tardigrad.edit.heal import macro_score, run_ablate_and_heal
from tardigrad.edit.localize import TokenBatch

OPS = (
    "ablate",
    "direction_ablation",
    "direction_add",
    "steering_bakein",
    "region_swap",
    "block_refit",
    "ablate_and_heal",
)
_NAME = re.compile(r"L(\d+)\.(MLP|H(\d+))")


def parse_component_name(name: str) -> Component | None:
    match = _NAME.fullmatch(str(name or ""))
    if match is None:
        return None
    layer = int(match.group(1))
    if match.group(2) == "MLP":
        return Component("mlp", layer)
    return Component("head", layer, int(match.group(3)))


def validate_proposal(raw: object, allowed: set[str]) -> dict | None:
    """Return a clean proposal, or None when the row cannot be run."""
    if not isinstance(raw, dict):
        return None
    op = str(raw.get("op") or "")
    if op not in OPS:
        return None
    target = str(raw.get("target") or "")
    comp = parse_component_name(target)
    if comp is None or target not in allowed:
        return None
    if op == "block_refit" and comp.kind != "mlp":
        return None
    params = raw.get("params") if isinstance(raw.get("params"), dict) else None
    if params is None and "params" in raw:
        return None
    params = params or {}
    rationale = " ".join(str(raw.get("rationale") or "").split())
    if not rationale or len(rationale) > 240:
        return None
    clean: dict = {}
    for key in ("mode", "behavior", "cut"):
        if key in params and params[key] is not None:
            clean[key] = str(params[key])
    for key in ("alpha", "lam", "beta", "preserve_weight", "max_relative_delta", "repair_lr", "repair_general_frac"):
        if key in params:
            try:
                clean[key] = float(params[key])
            except (TypeError, ValueError):
                return None
    for key in ("repair_k", "repair_steps"):
        if key in params:
            try:
                clean[key] = int(params[key])
            except (TypeError, ValueError):
                return None
    if clean.get("mode") not in (None, "zero", "mean"):
        return None
    if clean.get("cut") not in (None, "zero", "mean", "direction", "region_swap"):
        return None
    if "alpha" in clean:
        clean["alpha"] = max(-4.0, min(4.0, float(clean["alpha"])))
    return {"op": op, "target": target, "params": clean, "rationale": rationale}


def _extract_json(text: str) -> object | None:
    body = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    start = min((index for index in (body.find("{"), body.find("[")) if index >= 0), default=-1)
    if start < 0:
        return None
    snippet = body[start:]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        end = max(snippet.rfind("}"), snippet.rfind("]"))
        if end < 0:
            return None
        try:
            return json.loads(snippet[: end + 1])
        except json.JSONDecodeError:
            return None


def parse_proposals(text: str, allowed: set[str], limit: int) -> tuple[list[dict], int]:
    """Keep up to ``limit`` valid proposals. Invalid rows are counted and dropped."""
    payload = _extract_json(text or "")
    if isinstance(payload, dict):
        rows = payload.get("proposals") or payload.get("edits") or []
    elif isinstance(payload, list):
        rows = payload
    else:
        return [], 1
    if not isinstance(rows, list):
        return [], 1
    valid = []
    dropped = 0
    for row in rows:
        item = validate_proposal(row, allowed)
        if item is None:
            dropped += 1
            continue
        valid.append(item)
        if len(valid) >= max(0, int(limit)):
            break
    return valid, dropped


def relabel_cards(cards: list[dict], order: list[int]) -> list[dict]:
    """Move names onto other cards. The numeric fields stay on the original row."""
    labels = [
        {"name": card["name"], "kind": card["kind"], "layer": card["layer"], "head": card["head"]}
        for card in cards
    ]
    relabeled = []
    for index, card in enumerate(cards):
        row = dict(card)
        row.update(labels[order[index]])
        relabeled.append(row)
    return relabeled


def permute_labels(cards: list[dict], rng: random.Random) -> list[dict]:
    order = list(range(len(cards)))
    rng.shuffle(order)
    return relabel_cards(cards, order)


def build_prompt(
    cards: list[dict],
    history: list[dict],
    batch: int,
    target_lines: list[str] | None = None,
    sae_lines: list[str] | None = None,
) -> str:
    """Prompt for one round. History carries search-split results only."""
    lines = [render_card(card) for card in cards]
    past = []
    for row in history:
        past.append(
            f"round {row['round']} {row['op']} {row['target']} "
            f"search_macro={float(row['search_macro']):.3f} "
            f"advance={bool(row['search_advance'])} {row['rationale']}"
        )
    history_text = "\n".join(past) if past else "(none)"
    names = ", ".join(card["name"] for card in cards)
    target_text = ""
    if target_lines:
        target_text = "Behaviour targets:\n" + "\n".join(target_lines) + "\n"
    sae_text = ""
    if sae_lines:
        sae_text = "SAE features:\n" + "\n".join(sae_lines) + "\n"
    return (
        f"Propose {int(batch)} weight edits for the student model.\n"
        "Reply with JSON only, no markdown.\n"
        '{"proposals":[{"op":"ablate","target":"L0.MLP","params":{"mode":"zero"},"rationale":"one line"}]}\n'
        "ops: ablate, direction_ablation, direction_add, steering_bakein, region_swap, block_refit, ablate_and_heal.\n"
        "target must be one of: "
        + names
        + ".\n"
        "params may include mode (zero or mean), behavior (run_on), alpha, cut, repair_k, repair_steps, lam, beta.\n"
        "behavior run_on is the looping direction. Keep each rationale under 20 words.\n"
        "Cards:\n"
        + "\n".join(lines)
        + "\n"
        + target_text
        + sae_text
        + "Search history:\n"
        + history_text
        + "\nJSON:"
    )


def random_proposals(components: list[Component], rng: random.Random, count: int, ops: tuple[str, ...] = OPS) -> list[dict]:
    chosen = []
    pool = [comp for comp in components if comp.kind in ("mlp", "head")]
    if not pool:
        return []
    for _ in range(max(0, int(count))):
        comp = rng.choice(pool)
        op = rng.choice(list(ops))
        if op == "block_refit" and comp.kind != "mlp":
            op = "ablate"
        params: dict = {}
        if op == "ablate":
            params = {"mode": "zero"}
        elif op in ("direction_ablation", "direction_add", "steering_bakein"):
            params = {"behavior": "run_on", "alpha": -1.0}
        elif op == "ablate_and_heal":
            params = {"cut": "zero", "repair_k": 1, "repair_steps": 2, "repair_lr": 0.001}
        elif op == "region_swap":
            params = {"alpha": 1.0}
        elif op == "block_refit":
            params = {"lam": 1.0, "beta": 0.5}
        chosen.append({"op": op, "target": comp.name, "params": params, "rationale": "random control"})
    return chosen


def complete_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 900,
    timeout: float = 180.0,
    opener=None,
) -> str:
    """One chat completion against an OpenAI-compatible ``/v1`` URL."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())
    message = ((body.get("choices") or [{}])[0].get("message") or {})
    text = message.get("content") or ""
    if not str(text).strip():
        text = message.get("reasoning_content") or message.get("reasoning") or ""
    return str(text)


def _layer_vector(packs: dict, behavior: str, comp: Component):
    block = packs.get(behavior) if isinstance(packs, dict) else None
    if not isinstance(block, dict) or "layers" not in block:
        return None
    layers = [int(item) for item in block["layers"].tolist()]
    if comp.layer not in layers:
        return None
    key = "mlp" if comp.kind == "mlp" else "residual"
    return block[key][layers.index(comp.layer)]


def _mean_input(model, linear, sequences, ledger):
    if not sequences:
        return None
    keys, _values = collect_linear_io(model, linear, sequences, ledger)
    return keys.mean(dim=1)


def apply_proposal(
    model: nn.Module,
    proposal: dict,
    *,
    packs: dict,
    sequences: list,
    skill_ids: list,
    preserve_ids: list,
    batches: list,
    ledger: PassLedger,
    repair_cap: int,
    repair_k: int,
    repair_lr: float,
    donor: nn.Module | None,
    score_fn,
) -> dict:
    """Apply one validated proposal. The model is left edited."""
    comp = parse_component_name(proposal["target"])
    if comp is None:
        raise ValueError("proposal target is not a component")
    op = proposal["op"]
    params = proposal.get("params") or {}
    behavior = str(params.get("behavior") or "run_on")
    layer = decoder_layers(model)[comp.layer]
    if op == "ablate":
        ablate_component_weights(model, [comp])
        return {"applied": op}
    if op in ("direction_ablation", "direction_add", "steering_bakein"):
        vector = _layer_vector(packs, behavior, comp)
        if vector is None:
            raise ValueError(f"no {behavior} direction for {comp.name}")
        alpha = float(params.get("alpha") if params.get("alpha") is not None else (-1.0 if op != "direction_add" else 1.0))
        if op == "direction_ablation":
            if comp.kind == "mlp":
                orthogonalize_module(layer.mlp.down_proj, vector)
            else:
                dims = model_dims(model)
                start = int(comp.head) * dims.head_dim
                end = start + dims.head_dim
                linear = layer.self_attn.o_proj
                with torch.no_grad():
                    block = project_out(linear.weight.data[:, start:end], vector)
                    linear.weight.data[:, start:end] = block
            return {"applied": op, "behavior": behavior}
        linear = layer.mlp.down_proj if comp.kind == "mlp" else layer.self_attn.o_proj
        mean_input = _mean_input(model, linear, sequences, ledger)
        if mean_input is None:
            raise ValueError("steering bake-in needs train sequences")
        with torch.no_grad():
            if comp.kind == "mlp":
                updated = bake_steering(linear.weight.data, vector, alpha, mean_input.to(linear.weight.device))
                linear.weight.data.copy_(updated)
            else:
                dims = model_dims(model)
                start = int(comp.head) * dims.head_dim
                end = start + dims.head_dim
                block = linear.weight.data[:, start:end]
                updated = bake_steering(block, vector, alpha, mean_input[start:end].to(block.device))
                linear.weight.data[:, start:end] = updated
        return {"applied": op, "alpha": alpha, "behavior": behavior}
    if op == "region_swap":
        if donor is None:
            raise ValueError("region_swap needs a donor model")
        region_swap(model, donor, [comp], alpha=float(params.get("alpha") or 1.0))
        return {"applied": op}
    if op == "block_refit":
        vector = _layer_vector(packs, behavior, comp)
        if vector is None:
            raise ValueError(f"no {behavior} direction for {comp.name}")
        detail = apply_block_refit(
            model,
            layer.mlp.down_proj,
            skill_ids,
            preserve_ids,
            vector,
            ledger,
            beta=float(params.get("beta") or 0.5),
            lam=float(params.get("lam") or 1.0),
            preserve_weight=float(params.get("preserve_weight") or 1.0),
            max_relative_delta=float(params.get("max_relative_delta") or 0.1),
        )
        detail["applied"] = op
        return detail
    if op == "ablate_and_heal":
        steps = min(int(repair_cap), max(1, int(params.get("repair_steps") or repair_cap)))
        detail = run_ablate_and_heal(
            model,
            components=[comp],
            mode=str(params.get("cut") or "zero"),
            batches=batches,
            ledger=ledger,
            score_fn=score_fn,
            steps=steps,
            lr=float(params.get("repair_lr") or repair_lr),
            repair_k=max(1, int(params.get("repair_k") or repair_k)),
            pack=packs.get(behavior) if isinstance(packs, dict) else None,
        )
        detail["applied"] = op
        return detail
    raise ValueError(f"unknown proposal op: {op}")


def _means(scores: dict) -> dict[str, float]:
    found = {}
    for skill, values in scores.items():
        if values:
            found[skill] = round(sum(float(item) for item in values) / len(values), 4)
    return found


def _wait_for_vram(min_free_mb: int) -> None:
    import subprocess

    if not torch.cuda.is_available() or min_free_mb <= 0:
        return
    for _ in range(40):
        try:
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            )
            total = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
            )
            free = int(total.strip().splitlines()[0]) - int(used.strip().splitlines()[0])
        except (OSError, ValueError, subprocess.CalledProcessError):
            return
        print(f"gpu free {free} MB", flush=True)
        if free >= int(min_free_mb):
            return
        print("gpu is busy; waiting 30s", flush=True)
        time.sleep(30)
    raise RuntimeError("GPU did not free enough memory to load the proposer model")


def _move(model: nn.Module, device: torch.device) -> None:
    model.to(device)
    if device.type == "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_proposer(
    model: nn.Module,
    tokenizer,
    report: dict,
    *,
    packs: dict,
    items: list[TokenBatch],
    sequences: list,
    skill_ids: list,
    preserve_ids: list,
    batches: list,
    ledger: PassLedger,
    score_search,
    score_heldout,
    higher: dict[str, bool],
    card_limit: int,
    interaction_k: int,
    corpus_limit: int,
    rounds: int,
    batch: int,
    seed: int,
    repair_cap: int,
    repair_k: int,
    repair_lr: float,
    donor: nn.Module | None,
    card_dir: str | None,
    base_url: str,
    model_id: str,
    router_load: bool,
    min_free_mb: int,
    max_tokens: int,
    control_ops: tuple[str, ...] = OPS,
    opener=None,
    complete=None,
    target_lines: list[str] | None = None,
    sae_lines: list[str] | None = None,
    proposer_backend: str = "router",
    opencode_container: str = "",
    opencode_model: str = "",
    exclude_layers: tuple[int, ...] = (0,),
) -> dict:
    """Run the proposer, the shuffled-card control, and the random-edit control.

    With ``proposer_backend=router``, Qwen is loaded through the llama router when
    ``router_load`` is set. With ``proposer_backend=opencode``, completions use the
    OpenCode container and no local Qwen load runs.
    """
    import os

    from experiments.distill.teacher_vram import model_status, teacher_window, unload_model

    device = next(model.parameters()).device
    cards = build_cards(
        model,
        tokenizer,
        report,
        limit=int(card_limit),
        interaction_k=int(interaction_k),
        corpus_limit=int(corpus_limit),
        packs=packs,
        items=items,
        ledger=ledger,
    )
    if card_dir:
        write_cards(Path(card_dir), cards)
    exclude = tuple(int(layer) for layer in exclude_layers)
    if exclude:
        cards = [card for card in cards if int(card["layer"]) not in exclude]
    allowed = {card["name"] for card in cards}
    components = [parse_component_name(name) for name in allowed]
    components = [comp for comp in components if comp is not None]
    chat = complete or complete_chat
    backend = str(proposer_backend or "router").lower()
    use_router = backend == "router" and bool(router_load)
    calls = {"n": 0}
    load_seconds = {"n": 0.0}
    unload_seconds = {"n": 0.0}
    base_state = snapshot_state(model)
    search_base = score_search()

    def ensure_unloaded() -> str:
        if not use_router:
            return "skipped"
        root = base_url
        status = model_status(root, model_id, opener=opener)
        if status == "loaded":
            started = time.perf_counter()
            status = unload_model(root, model_id, opener=opener)
            unload_seconds["n"] += time.perf_counter() - started
        return status

    def park() -> None:
        _move(model, torch.device("cpu"))
        if donor is not None:
            donor.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def ask(prompt: str) -> str:
        if backend == "opencode":
            from tardigrad.edit.opencode_proposer import complete_opencode

            park()
            container = opencode_container or os.environ.get("TARDIGRAD_OPENCODE_CONTAINER", "zehao-ai-opencode-1")
            model_name = opencode_model or os.environ.get(
                "TARDIGRAD_OPENCODE_MODEL",
                "opencode-go/deepseek-v4.1-flash",
            )
            text = complete_opencode(container=container, model=model_name, prompt=prompt)
            calls["n"] += 1
            print(f"opencode proposer call #{calls['n']} model={model_name}", flush=True)
            _move(model, device)
            if donor is not None:
                donor.to(device)
            return text
        park()
        _wait_for_vram(min_free_mb if use_router else 0)
        times: dict = {}
        try:
            with teacher_window(
                base_url,
                model_id,
                enabled=use_router,
                opener=opener,
                times=times,
                timeout_s=300.0,
            ):
                text = chat(
                    base_url,
                    model_id,
                    prompt,
                    max_tokens=max_tokens,
                    opener=opener,
                )
                calls["n"] += 1
                return text
        finally:
            load_seconds["n"] += float(times.get("load_seconds") or 0.0)
            unload_seconds["n"] += float(times.get("unload_seconds") or 0.0)
            try:
                ensure_unloaded()
            finally:
                _move(model, device)
                if donor is not None:
                    donor.to(device)

    def score_one(proposal: dict) -> dict:
        restore_state(model, base_state)
        if donor is not None:
            donor.to(device)
        detail = apply_proposal(
            model,
            proposal,
            packs=packs,
            sequences=sequences,
            skill_ids=skill_ids,
            preserve_ids=preserve_ids,
            batches=batches,
            ledger=ledger,
            repair_cap=repair_cap,
            repair_k=repair_k,
            repair_lr=repair_lr,
            donor=donor,
            score_fn=score_search,
        )
        if isinstance(detail, dict) and detail.get("edited_scores"):
            scores = detail["edited_scores"]
        else:
            scores = score_search()
        guard = regression_guard(search_base, scores, higher)
        return {
            "op": proposal["op"],
            "target": proposal["target"],
            "params": proposal["params"],
            "rationale": proposal["rationale"],
            "search_macro": round(macro_score(scores, higher), 4),
            "search_advance": bool(guard["advance"]),
            "search_means": _means(scores),
        }

    logs: list[dict] = []

    def run_arm(source: str, view: list[dict], use_llm: bool) -> list[dict]:
        history: list[dict] = []
        arm_logs: list[dict] = []
        rng = random.Random(int(seed) + (0 if source == "proposer" else 17 if source == "random" else 29))
        for round_index in range(int(rounds)):
            if use_llm:
                prompt = build_prompt(view, history, batch, target_lines, sae_lines)
                raw = ask(prompt)
                proposals, dropped = parse_proposals(raw, {card["name"] for card in view}, batch)
            else:
                proposals = random_proposals(components, rng, batch, control_ops)
                dropped = 0
                raw = ""
            print(f"proposer {source} round={round_index} proposals={len(proposals)} dropped={dropped}", flush=True)
            for proposal in proposals:
                row = {
                    "source": source,
                    "round": round_index,
                    "op": proposal["op"],
                    "target": proposal["target"],
                    "rationale": proposal["rationale"],
                    "dropped_in_round": dropped,
                }
                try:
                    scored = score_one(proposal)
                    row.update(scored)
                except Exception as exc:
                    restore_state(model, base_state)
                    row.update(
                        {
                            "search_macro": None,
                            "search_advance": False,
                            "search_means": {},
                            "error": str(exc)[:200],
                        }
                    )
                arm_logs.append(row)
                if row.get("search_macro") is not None:
                    history.append(row)
                print(
                    f"  {source} {row['op']} {row['target']} macro={row.get('search_macro')} {row['rationale']}",
                    flush=True,
                )
            restore_state(model, base_state)
            del raw
        return arm_logs

    status = "not-checked"
    try:
        logs.extend(run_arm("proposer", cards, True))
        shuffled = permute_labels(cards, random.Random(int(seed) + 29))
        logs.extend(run_arm("shuffled", shuffled, False))
        logs.extend(run_arm("random", cards, False))

        def winner(source: str) -> dict | None:
            rows = [row for row in logs if row["source"] == source and row.get("search_macro") is not None]
            if not rows:
                return None
            return max(rows, key=lambda row: float(row["search_macro"]))

        heldout: dict[str, dict] = {}
        snaps = {}
        for source in ("proposer", "random", "shuffled"):
            best = winner(source)
            restore_state(model, base_state)
            if best is not None:
                proposal = {"op": best["op"], "target": best["target"], "params": best.get("params") or {}, "rationale": best["rationale"]}
                apply_proposal(
                    model,
                    proposal,
                    packs=packs,
                    sequences=sequences,
                    skill_ids=skill_ids,
                    preserve_ids=preserve_ids,
                    batches=batches,
                    ledger=ledger,
                    repair_cap=repair_cap,
                    repair_k=repair_k,
                    repair_lr=repair_lr,
                    donor=donor,
                    score_fn=score_search,
                )
            heldout[source] = score_heldout()
            if source == "proposer":
                snaps["proposer"] = snapshot_state(model)
            restore_state(model, base_state)
        if "proposer" in snaps:
            restore_state(model, snaps["proposer"])
        random_scores = heldout.get("random") or {}
        shuffled_scores = heldout.get("shuffled") or {}
        if macro_score(shuffled_scores, higher) > macro_score(random_scores, higher):
            control_scores = shuffled_scores
        else:
            control_scores = random_scores
        status = ensure_unloaded()
        return {
            "op": "edit_proposer",
            "n_cards": len(cards),
            "card_examples": cards[:3],
            "proposal_log": logs,
            "winner": winner("proposer"),
            "random_winner": winner("random"),
            "shuffled_winner": winner("shuffled"),
            "edited_scores": heldout.get("proposer") or {},
            "random_scores": random_scores,
            "shuffled_scores": shuffled_scores,
            "control_scores": control_scores,
            "qwen_calls": calls["n"] if use_router else 0,
            "qwen_load_seconds": round(load_seconds["n"], 3) if use_router else 0.0,
            "qwen_unload_seconds": round(unload_seconds["n"], 3) if use_router else 0.0,
            "qwen_status": status if use_router else "skipped",
            "llm_backend": backend,
            "llm_calls": int(calls["n"]),
            "llm_model": (
                opencode_model
                or os.environ.get("TARDIGRAD_OPENCODE_MODEL", "opencode-go/deepseek-v4.1-flash")
                if backend == "opencode"
                else model_id
            ),
            "rounds": int(rounds),
            "batch": int(batch),
        }
    finally:
        if use_router:
            try:
                final_status = ensure_unloaded()
                print(f"qwen status {final_status}", flush=True)
            except Exception as exc:
                print(f"qwen unload failed: {exc}", flush=True)
                raise
