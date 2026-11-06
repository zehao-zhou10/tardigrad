"""Screen entry for the teacher-free edit track.

The screen calls ``run_edit_method`` for ``kind: edit`` and ``run_edit_on_checkpoint``
for an edit step inside a chain. ``python -m experiments.distill.edit_factor``
runs a config in one process. Neither path loads or unloads the router.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.beam import run_edit_beam, top_candidates
from tardigrad.edit.components import Component, iter_components, model_dims, parameter_count, restore_state, snapshot_state
from tardigrad.edit.data import SkillExample, load_skill, load_skills, passes_ifeval
from tardigrad.edit.heal import average_means, credit_edit, excluded_layers, macro_score, mix_batches, run_ablate_and_heal
from tardigrad.edit.prompts import use_chat_template
from tardigrad.edit.directions import (
    choose_alpha,
    fit_behaviors,
    generate_text,
    runs_past_answer,
    sweep_steering,
)
from tardigrad.edit.edits import (
    ablate_component_weights,
    apply_block_refit,
    apply_direction_ablation,
    apply_steering_bakein,
    targeted_finetune,
)
from tardigrad.edit.guard import regression_guard, tradeoff_guard
from tardigrad.edit.tradeoff import guard_mode
from tardigrad.edit.localize import TokenBatch, localize, sequence_score
from tardigrad.edit.report import write_importance, write_tradeoff


def _device_dtype(cfg: dict) -> tuple[torch.device, torch.dtype]:
    want = str(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(want if want == "cpu" or torch.cuda.is_available() else "cpu")
    name = str(cfg.get("dtype") or "bfloat16")
    if device.type != "cuda":
        return device, torch.float32
    if name == "float32":
        return device, torch.float32
    return device, torch.bfloat16


def wait_for_gpu(min_free_mb: int = 4500, *, max_waits: int = 240) -> None:
    """Wait while another job leaves too little free memory. Do not stop it."""
    import subprocess

    if not torch.cuda.is_available():
        return
    for _ in range(max_waits):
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
        if free >= min_free_mb:
            return
        print("gpu is busy; waiting 30s", flush=True)
        time.sleep(30)
    raise SystemExit("GPU did not free enough memory for a small edit job")


def load_student(path: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    model.to(device)
    model.eval()
    model.config.use_cache = False
    return model, tokenizer


def save_student(model, tokenizer, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def _encode(tokenizer, text: str, max_length: int) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    if len(ids) < 2:
        ids = list(ids) + [tokenizer.eos_token_id or 0]
    return list(ids)


def _fit_pair(tokenizer, prompt: str, answer: str, max_length: int) -> tuple[list[int], int]:
    """Keep the answer tokens. Truncate the prompt so the pair fits."""
    answer_text = answer.strip()
    answer_ids: list[int] = []
    if answer_text:
        answer_ids = list(
            tokenizer(
                " " + answer_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max(1, max_length // 2),
            )["input_ids"]
        )
    room = max(1, max_length - len(answer_ids))
    prompt_ids = list(
        tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=room)["input_ids"]
    )
    if not prompt_ids:
        prompt_ids = [int(tokenizer.eos_token_id or 0)]
    full = (prompt_ids + answer_ids)[:max_length]
    if len(full) < 2:
        full = full + [int(tokenizer.eos_token_id or 0)]
        full = full[:max_length]
    prompt_len = min(len(prompt_ids), max(1, len(full) - 1))
    return full, prompt_len


def tokenize_example(tokenizer, example: SkillExample, max_length: int) -> TokenBatch:
    if example.checker == "ppl":
        full = _encode(tokenizer, example.prompt, max_length)
        corrupted = _encode(tokenizer, example.corrupted, max_length)
        return TokenBatch(
            skill=example.skill,
            split=example.split,
            input_ids=torch.tensor(full, dtype=torch.long),
            prompt_len=1,
            corrupted_ids=torch.tensor(corrupted, dtype=torch.long),
            corrupted_prompt_len=1,
            metric="ppl",
        )
    full, prompt_len = _fit_pair(tokenizer, example.prompt, example.answer, max_length)
    corrupted, corrupted_len = _fit_pair(tokenizer, example.prompt, example.corrupted, max_length)
    return TokenBatch(
        skill=example.skill,
        split=example.split,
        input_ids=torch.tensor(full, dtype=torch.long),
        prompt_len=prompt_len,
        corrupted_ids=torch.tensor(corrupted, dtype=torch.long),
        corrupted_prompt_len=corrupted_len,
        metric="logprob",
    )


def sft_batch(tokenizer, example: SkillExample, max_length: int) -> dict[str, torch.Tensor]:
    if example.checker == "ppl":
        ids = _encode(tokenizer, example.prompt, max_length)
        labels = [-100] + ids[1:]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    full, prompt_len = _fit_pair(tokenizer, example.prompt, example.answer, max_length)
    labels = list(full)
    for index in range(prompt_len):
        labels[index] = -100
    return {
        "input_ids": torch.tensor(full, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _component(row: dict) -> Component:
    head = row.get("head")
    return Component(str(row["kind"]), int(row["layer"]), None if head is None else int(head))


def _region_swap_components(op: dict) -> list[Component]:
    if op.get("region") is None:
        return []
    layer = int(op.get("layer") if op.get("layer") is not None else 0)
    region = str(op["region"])
    if region == "attn":
        return [Component("attn", layer)]
    if region == "mlp":
        return [Component("mlp", layer)]
    if region in ("layer", "full", "block"):
        return [Component("layer", layer)]
    raise ValueError(f"unknown region swap part: {region}")


def _repair_batches(tokenizer, examples: dict[str, list[SkillExample]], focus: str, max_length: int, general_frac: float) -> list[dict]:
    """General text plus a small skill mix. The skill side skips perplexity rows."""
    general = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get("general_ppl", [])
        if item.split == "train"
    ]
    skill = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get(focus, [])
        if item.split == "train" and item.checker != "ppl"
    ]
    if not skill:
        skill = [
            sft_batch(tokenizer, item, max_length)
            for rows in examples.values()
            for item in rows
            if item.split == "train" and item.checker != "ppl"
        ]
    batches = mix_batches(general, skill, general_frac)
    if not batches:
        raise ValueError("repair needs general text or a skill row")
    return batches


def _score_split(
    model,
    tokenizer,
    examples: dict[str, list[SkillExample]],
    split: str,
    ledger: PassLedger,
    max_new: int,
    *,
    use_chat: bool = False,
) -> dict[str, list[float]]:
    rows = [item for skill_rows in examples.values() for item in skill_rows if item.split == split]
    scores = score_examples(model, tokenizer, rows, ledger, max_new, use_chat_template=use_chat)
    prompts = [item.prompt for item in examples.get("procedural", []) if item.split == split]
    scores["run_on"] = run_on_rate(model, tokenizer, prompts, ledger, max_new, use_chat_template=use_chat)
    return scores


def wants_facts(edit_cfg: dict, methods: list[dict] | None = None) -> bool:
    """True when this run should load the recall set. Default guard stays off."""
    from tardigrad.edit.tradeoff import guard_mode

    if "facts" in list(edit_cfg.get("skills") or []):
        return True
    if guard_mode(edit_cfg) == "tradeoff":
        return True
    for method in methods or []:
        block = method.get("edit") or {}
        if isinstance(block, dict) and guard_mode(block) == "tradeoff":
            return True
    return False


def _load_edit_examples(edit_cfg: dict, config: dict, seed: int, n_train: int, n_val: int, n_search: int, methods: list[dict]) -> dict[str, list[SkillExample]]:
    skills = list(edit_cfg.get("skills") or ["procedural", "gsm8k", "ifeval", "arc", "general_ppl"])
    skills = [skill for skill in skills if skill != "facts"]
    examples = load_skills(skills, n_train=n_train, n_val=n_val, seed=seed, n_search=n_search)
    if not wants_facts(edit_cfg, methods):
        return examples
    forbidden = []
    for rows in examples.values():
        for item in rows:
            forbidden.append(item.prompt)
            if item.answer:
                forbidden.append(item.answer)
    cache = Path((config.get("data") or {}).get("cache_dir") or "experiments/distill/cache") / "benchmarks.jsonl"
    ngram = int((config.get("decontaminate") or {}).get("ngram") or 8)
    facts_train = n_train if edit_cfg.get("facts_train") is None else int(edit_cfg["facts_train"])
    facts_val = n_val if edit_cfg.get("facts_val") is None else int(edit_cfg["facts_val"])
    facts_search = n_search if edit_cfg.get("facts_search") is None else int(edit_cfg["facts_search"])
    examples["facts"] = load_skill(
        "facts",
        n_train=facts_train,
        n_val=facts_val,
        seed=seed,
        n_search=facts_search,
        forbidden=forbidden,
        ngram=ngram,
        benchmark_cache=cache,
    )
    return examples


def _map_examples(examples: dict[str, list[SkillExample]], edit_cfg: dict) -> dict[str, list[SkillExample]]:
    """Facts stay out of the importance map unless ``localize_facts`` is set."""
    if edit_cfg.get("localize_facts", False):
        return examples
    return {skill: rows for skill, rows in examples.items() if skill != "facts"}


def _score_tradeoff(model, tokenizer, examples, baseline_scores, edited_scores, higher, before_edit, op, ledger, max_new, seed, *, use_chat: bool = False) -> dict:
    from tardigrad.edit.components import restore_state, snapshot_state
    from tardigrad.edit.tradeoff import apply_matched_random_edit

    edited_state = snapshot_state(model)
    training = model.training
    model.eval()
    started = time.perf_counter()
    try:
        info = apply_matched_random_edit(model, before_edit, edited_state, seed=int(seed) + 17)
        control_scores = score_examples(
            model,
            tokenizer,
            [item for rows in examples.values() for item in rows if item.split == "val"],
            ledger,
            max_new,
            use_chat_template=use_chat,
        )
        prompts = [item.prompt for item in examples.get("procedural", []) if item.split == "val"]
        control_scores["run_on"] = run_on_rate(
            model, tokenizer, prompts, ledger, max_new, use_chat_template=use_chat
        )
    finally:
        restore_state(model, edited_state)
        model.train(training)
    decision = tradeoff_guard(
        baseline_scores,
        edited_scores,
        control_scores,
        higher,
        config=op,
        n_boot=int(op.get("n_boot") or 1000),
        seed=int(seed),
    )
    decision["control_edit"] = info
    decision["control_score_seconds"] = time.perf_counter() - started
    return decision


def _higher_flags(examples: dict[str, list[SkillExample]]) -> dict[str, bool]:
    higher = {skill: skill not in ("general_ppl", "run_on") for skill in list(examples) + ["run_on"]}
    higher["general_ppl"] = False
    higher["run_on"] = False
    return higher


def select_rows(report: dict, skill: str, count: int, *, broken: bool) -> list[dict]:
    rows = list(report["skills"][skill]["components"])
    if broken:
        chosen = [row for row in rows if row.get("broken")]
        chosen.sort(key=lambda row: float(row["zero_effect"]))
        return chosen[:count]
    rows.sort(key=lambda row: float(row["zero_effect"]), reverse=True)
    return rows[:count]


def score_examples(
    model,
    tokenizer,
    examples: list[SkillExample],
    ledger: PassLedger,
    max_new: int,
    *,
    use_chat_template: bool = False,
) -> dict[str, list[float]]:
    """Per-skill scores. Perplexity is lower-better. Other skills are accuracy."""
    from tardigrad.eval import number_match, score

    grouped: dict[str, list[float]] = {}
    for example in examples:
        if example.checker == "ppl":
            batch = tokenize_example(tokenizer, example, 256)
            logprob = float(sequence_score(model, batch.input_ids, batch.prompt_len, ledger).detach())
            value = float(torch.exp(torch.tensor(-logprob)))
        elif example.checker == "facts":
            from tardigrad.edit.facts import score_facts_item

            value = score_facts_item(model, tokenizer, example, ledger)
        else:
            text = generate_text(
                model,
                tokenizer,
                example.prompt,
                max_new=max_new,
                ledger=ledger,
                use_chat_template=use_chat_template,
            )
            if example.checker == "procedural":
                value = float(bool(score(text, (example.answer,), example.match)))
            elif example.checker == "number":
                value = float(bool(number_match(text, (example.answer,))))
            elif example.checker == "letter":
                value = float(text.strip().upper().startswith(example.answer.upper()))
            elif example.checker == "ifeval":
                value = float(passes_ifeval(text, example.meta or {}))
            else:
                value = float(example.answer.lower() in text.lower())
        grouped.setdefault(example.skill, []).append(value)
    return grouped


def run_on_rate(
    model,
    tokenizer,
    prompts: list[str],
    ledger: PassLedger,
    max_new: int,
    *,
    use_chat_template: bool = False,
) -> list[float]:
    rates = []
    for prompt in prompts:
        text = generate_text(
            model,
            tokenizer,
            prompt,
            max_new=max_new,
            ledger=ledger,
            use_chat_template=use_chat_template,
        )
        rates.append(1.0 if runs_past_answer(text) else 0.0)
    return rates


def procedural_eval(model_path: str, out: Path, eval_cfg: dict, data_cfg: dict, limit: int) -> float:
    from tardigrad.evaluate import command as eval_command
    from tardigrad.evaluate import main as eval_main

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = eval_command(
        out=out,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        split=str(eval_cfg.get("split") or "selection"),
        model=model_path,
        chat_template=bool(eval_cfg.get("chat_template", False)),
        limit=int(limit or 0),
    )
    started = time.perf_counter()
    eval_main(cmd[3:])
    return time.perf_counter() - started


def _move(model, device: torch.device) -> None:
    model.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _highlights(report: dict) -> dict:
    highlights = {}
    for skill, payload in report.get("skills", {}).items():
        highlights[skill] = {
            "top": [
                {"name": row["name"], "zero_effect": row["zero_effect"], "kind": row["kind"]}
                for row in payload.get("top_helpful", [])[:5]
            ],
            "broken": [
                {"name": row["name"], "zero_effect": row["zero_effect"], "kind": row["kind"]}
                for row in payload.get("broken", [])[:5]
            ],
            "attribution_validation": payload.get("attribution_validation"),
            "baseline_logprob": payload.get("baseline_logprob"),
        }
    highlights["broken_heads"] = [
        {"skill": row["skill"], "name": row["name"], "zero_effect": row["zero_effect"]}
        for row in report.get("broken_heads", [])[:20]
    ]
    return highlights


def _eval_delta(baseline: Path, edited: Path) -> dict:
    if not baseline.exists() or not edited.exists():
        return {}
    base = json.loads(baseline.read_text())
    new = json.loads(edited.read_text())
    base_items = {row["id"]: row for row in base.get("items") or []}
    paired = []
    for row in new.get("items") or []:
        previous = base_items.get(row["id"])
        if previous is None:
            continue
        paired.append(int(bool(row["correct"])) - int(bool(previous["correct"])))
    by_task = {}
    for row in new.get("rows") or []:
        match = next((item for item in base.get("rows") or [] if item.get("task") == row.get("task") and item.get("variant") == row.get("variant") and item.get("difficulty") == row.get("difficulty")), None)
        if match:
            by_task[f"{row.get('task')}:{row.get('variant')}:{row.get('difficulty')}"] = float(row["accuracy"]) - float(match["accuracy"])
    return {
        "baseline_accuracy": float((base.get("overall") or {}).get("accuracy", 0.0)),
        "edited_accuracy": float((new.get("overall") or {}).get("accuracy", 0.0)),
        "delta_accuracy": float((new.get("overall") or {}).get("accuracy", 0.0)) - float((base.get("overall") or {}).get("accuracy", 0.0)),
        "paired_item_mean": sum(paired) / len(paired) if paired else None,
        "by_task": by_task,
    }


def apply_edit(model, tokenizer, op: dict, examples: dict[str, list[SkillExample]], report: dict, directions: dict, ledger: PassLedger, edit_cfg: dict) -> dict:
    name = str(op.get("op") or "localize")
    focus = str(op.get("focus_skill") or edit_cfg.get("focus_skill") or "procedural")
    max_length = int(edit_cfg.get("max_length") or 128)
    if name == "localize":
        return {"op": name, "changed": False}
    if name == "direction_ablation":
        behavior = str(op.get("behavior") or "run_on")
        detail = apply_direction_ablation(
            model,
            directions[behavior],
            max_layers=int(op.get("max_layers") or 2),
            writers=tuple(op.get("writers") or ["mlp"]),
        )
        detail["op"] = name
        detail["behavior"] = behavior
        return detail
    if name == "steering_bakein":
        behavior = str(op.get("behavior") or "run_on")
        alpha = op.get("alpha")
        if alpha is None:
            alpha = directions.get("chosen_alpha", {}).get(behavior, -1.0)
        train = [item for item in examples.get("procedural", []) if item.split == "train"]
        sequences = [tokenize_example(tokenizer, item, max_length).input_ids for item in train]
        detail = apply_steering_bakein(
            model,
            directions[behavior],
            sequences,
            ledger,
            alpha=float(alpha),
            max_layers=int(op.get("max_layers") or 2),
        )
        detail["op"] = name
        return detail
    if name == "component_ablation":
        rows = select_rows(report, focus, int(op.get("top_k") or 4), broken=True)
        detail = {"op": name, "components": [row["name"] for row in rows], "changed": bool(rows)}
        if rows:
            ablate_component_weights(model, [_component(row) for row in rows])
        return detail
    if name == "block_refit":
        rows = [row for row in select_rows(report, focus, 8, broken=False) if row["kind"] == "mlp"]
        if not rows:
            return {"op": name, "changed": False}
        row = rows[0]
        from tardigrad.edit.components import decoder_layers

        linear = decoder_layers(model)[int(row["layer"])].mlp.down_proj
        behavior = str(op.get("behavior") or "success")
        direction = directions[behavior]["mlp"][int(row["layer"])]
        skill_ids = [
            tokenize_example(tokenizer, item, max_length).input_ids
            for item in examples.get(focus, [])
            if item.split == "train"
        ]
        preserve_ids = [
            tokenize_example(tokenizer, item, max_length).input_ids
            for item in examples.get("general_ppl", [])
            if item.split == "train"
        ]
        detail = apply_block_refit(
            model,
            linear,
            skill_ids,
            preserve_ids,
            direction,
            ledger,
            beta=float(op.get("beta") or 0.5),
            lam=float(op.get("lam") or 1.0),
            preserve_weight=float(op.get("preserve_weight") or 1.0),
            max_relative_delta=float(op.get("max_relative_delta") or 0.1),
        )
        detail.update({"op": name, "component": row["name"]})
        return detail
    if name == "region_swap":
        donor_path = str(op.get("donor") or edit_cfg.get("donor") or "")
        if not donor_path:
            raise ValueError("region_swap needs edit.donor")
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        donor, _tok = load_student(donor_path, device, dtype)
        try:
            fixed = _region_swap_components(op)
            if fixed:
                from tardigrad.edit.edits import region_swap

                detail_names = region_swap(model, donor, fixed, float(op.get("alpha") or 1.0))
                component_names = [comp.name for comp in fixed]
            else:
                rows = select_rows(report, focus, int(op.get("top_k") or 2), broken=False)
                rows = [row for row in rows if row["kind"] in ("mlp", "layer", "head")]
                detail_names = region_swap_names(model, donor, rows, float(op.get("alpha") or 1.0))
                component_names = [row["name"] for row in rows]
        finally:
            donor.to("cpu")
            del donor
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return {
            "op": name,
            "components": component_names,
            "donor": donor_path,
            "region": op.get("region"),
            "layer": op.get("layer"),
        }
    if name == "targeted_ft":
        rows = select_rows(report, focus, int(op.get("top_k") or 4), broken=False)
        if not rows:
            return {"op": name, "changed": False}
        components = [_component(row) for row in rows]
        effects = [max(float(row["zero_effect"]), 0.0) for row in rows]
        peak = max(effects) if effects else 1.0
        scales = None
        if str(op.get("lr_mode") or "freeze") == "scaled":
            scales = [(effect / peak) if peak else 0.0 for effect in effects]
        train_items = [item for item in examples.get(focus, []) if item.split == "train" and item.checker != "ppl"]
        if focus == "procedural" and not train_items:
            train_items = [item for items in examples.values() for item in items if item.split == "train" and item.checker != "ppl"]
        batches = [sft_batch(tokenizer, item, max_length) for item in train_items]
        preserve = [sft_batch(tokenizer, item, max_length) for item in examples.get("general_ppl", []) if item.split == "train"]
        detail = targeted_finetune(
            model,
            batches,
            components,
            ledger,
            steps=int(op.get("max_steps") or 8),
            lr=float(op.get("lr") or 1e-4),
            preserve_batches=preserve,
            preserve_coef=float(op.get("preserve_coef") or 0.25),
            scales=scales,
        )
        detail["op"] = name
        detail["components"] = [row["name"] for row in rows]
        detail["lr_mode"] = str(op.get("lr_mode") or "freeze")
        return detail
    if name == "ablate_and_heal":
        return _ablate_and_heal(model, tokenizer, op, examples, report, directions, ledger, edit_cfg, focus, max_length)
    if name == "edit_beam":
        return _edit_beam(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length)
    if name == "edit_proposer":
        return _edit_proposer(model, tokenizer, op, examples, report, directions, ledger, edit_cfg, focus, max_length)
    if name == "behaviour_targets":
        return _behaviour_targets(model, tokenizer, op, examples, ledger, edit_cfg)
    if name == "sae":
        return _sae(model, tokenizer, op, ledger)
    if name == "targeted_train":
        return _targeted_train(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length)
    if name == "circuit_discover":
        return _circuit_discover(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length)
    if name == "circuit_replace":
        return _circuit_replace(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length)
    raise ValueError(f"unknown edit op: {name}")


def _ablate_and_heal(model, tokenizer, op: dict, examples, report, directions, ledger, edit_cfg, focus: str, max_length: int) -> dict:
    mode = str(op.get("cut") or "zero")
    kinds = tuple(op.get("candidate_kinds") or ["mlp", "head"])
    components = top_candidates(
        report,
        focus,
        int(op.get("top_k") or 1),
        kinds,
        exclude_layers=excluded_layers(op),
    )
    if not components:
        return {"op": "ablate_and_heal", "changed": False, "mode": mode}
    general_frac = 0.5 if op.get("repair_general_frac") is None else float(op.get("repair_general_frac"))
    batches = _repair_batches(tokenizer, examples, focus, max_length, general_frac)
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    chosen = op.get("repair_layers")

    def score_fn():
        return _score_split(model, tokenizer, examples, "val", ledger, max_new, use_chat=render_chat)

    means = None
    pack = None
    donor = None
    donor_path = ""
    if mode == "mean":
        sequences = [
            tokenize_example(tokenizer, item, max_length).input_ids
            for item in examples.get(focus, [])
            if item.split == "train"
        ]
        means = average_means(model, components, sequences)
    elif mode == "direction":
        pack = directions[str(op.get("behavior") or "run_on")]
    elif mode == "region_swap":
        donor_path = str(op.get("donor") or edit_cfg.get("donor") or "")
        if not donor_path:
            raise ValueError("region_swap cut needs edit.donor")
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        donor, _donor_tok = load_student(donor_path, device, dtype)
    try:
        detail = run_ablate_and_heal(
            model,
            components=components,
            mode=mode,
            batches=batches,
            ledger=ledger,
            score_fn=score_fn,
            steps=int(op.get("repair_steps") or op.get("max_steps") or 8),
            lr=float(op.get("repair_lr") or op.get("lr") or 1e-3),
            repair_k=int(op.get("repair_k") or 2),
            chosen_layers=[int(layer) for layer in chosen] if chosen else None,
            means=means,
            pack=pack,
            donor=donor,
            writers=tuple(op.get("writers") or ["mlp"]),
            max_layers=int(op.get("max_layers") or 2),
            alpha=float(op.get("alpha") or 1.0),
        )
    finally:
        if donor is not None:
            donor.to("cpu")
            del donor
            if next(model.parameters()).device.type == "cuda":
                torch.cuda.empty_cache()
    if donor_path:
        detail["donor"] = donor_path
    return detail


def _edit_beam(model, tokenizer, op: dict, examples, report, ledger, edit_cfg, focus: str, max_length: int) -> dict:
    kinds = tuple(op.get("candidate_kinds") or ["mlp", "head"])
    candidates = top_candidates(report, focus, int(op.get("beam_n") or 8), kinds)
    if not candidates:
        return {"op": "edit_beam", "changed": False}
    search_rows = [item for rows in examples.values() for item in rows if item.split == "search"]
    if not search_rows:
        raise RuntimeError("edit_beam needs search items; set edit.search_items")
    general_frac = 0.5 if op.get("repair_general_frac") is None else float(op.get("repair_general_frac"))
    batches = _repair_batches(tokenizer, examples, focus, max_length, general_frac)
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    higher = _higher_flags(examples)

    def score_search() -> float:
        return macro_score(
            _score_split(model, tokenizer, examples, "search", ledger, max_new, use_chat=render_chat),
            higher,
        )

    def score_heldout() -> dict:
        return _score_split(model, tokenizer, examples, "val", ledger, max_new, use_chat=render_chat)

    return run_edit_beam(
        model,
        candidates=candidates,
        pool=[comp for comp in iter_components(model) if comp.kind in kinds],
        beam=int(op.get("beam_b") or 3),
        depth=int(op.get("beam_d") or 3),
        seed=int(op.get("seed") or 0),
        score_search=score_search,
        score_heldout=score_heldout,
        repair_between=bool(op.get("repair_between")),
        repair_k=int(op.get("repair_k") or 2),
        batches=batches,
        ledger=ledger,
        repair_steps=int(op.get("repair_steps") or 8),
        repair_lr=float(op.get("repair_lr") or 1e-3),
    )


def _edit_proposer(model, tokenizer, op, examples, report, directions, ledger, edit_cfg, focus, max_length) -> dict:
    from tardigrad.edit.teacher_vram import QWEN_MODEL_ID
    from tardigrad.edit.heal import excluded_layers
    from tardigrad.edit.proposer import run_proposer

    search_rows = [item for rows in examples.values() for item in rows if item.split == "search"]
    if not search_rows:
        raise RuntimeError("edit_proposer needs search items; set edit.search_items")
    general_frac = 0.5 if op.get("repair_general_frac") is None else float(op.get("repair_general_frac"))
    batches = _repair_batches(tokenizer, examples, focus, max_length, general_frac)
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    backend = str(op.get("proposer_backend") or edit_cfg.get("proposer_backend") or "router")
    exclude = excluded_layers({**edit_cfg, **op})
    higher = _higher_flags(examples)
    train_items = [item for item in examples.get(focus, []) if item.split == "train"]
    card_items = [tokenize_example(tokenizer, item, max_length) for item in train_items[: int(op.get("interaction_items") or 4)]]
    sequences = [batch.input_ids for batch in card_items]
    preserve_ids = [
        tokenize_example(tokenizer, item, max_length).input_ids
        for item in examples.get("general_ppl", [])
        if item.split == "train"
    ]
    donor = None
    donor_path = str(op.get("donor") or edit_cfg.get("donor") or "")
    if donor_path:
        donor, _donor_tok = load_student(donor_path, torch.device("cpu"), torch.float32)

    def score_split(split: str) -> dict:
        return _score_split(model, tokenizer, examples, split, ledger, max_new, use_chat=render_chat)

    try:
        return run_proposer(
            model,
            tokenizer,
            report,
            packs=directions,
            items=card_items,
            sequences=sequences,
            skill_ids=list(sequences),
            preserve_ids=preserve_ids,
            batches=batches,
            ledger=ledger,
            score_search=lambda: score_split("search"),
            score_heldout=lambda: score_split("val"),
            higher=higher,
            card_limit=int(op.get("card_limit") or 0),
            interaction_k=int(op.get("interaction_k") or 8),
            corpus_limit=int(op.get("corpus_limit") or 8),
            rounds=int(op.get("rounds") or 3),
            batch=int(op.get("proposal_batch") or 16),
            seed=int(op.get("seed") or 0),
            repair_cap=int(op.get("repair_steps") or 20),
            repair_k=int(op.get("repair_k") or 2),
            repair_lr=float(op.get("repair_lr") or 1e-3),
            donor=donor,
            card_dir=op.get("card_dir"),
            base_url=str(op.get("teacher_base_url") or "http://127.0.0.1:8080/v1"),
            model_id=str(op.get("teacher_model") or QWEN_MODEL_ID),
            router_load=bool(op.get("router_load", True)) and backend == "router",
            min_free_mb=int(op.get("qwen_min_free_mb") or 14000),
            max_tokens=int(op.get("proposal_max_tokens") or 900),
            target_lines=_target_lines(op.get("target_cards")),
            sae_lines=_target_lines(op.get("sae_cards")),
            proposer_backend=backend,
            opencode_container=str(op.get("opencode_container") or edit_cfg.get("opencode_container") or ""),
            opencode_model=str(op.get("opencode_model") or edit_cfg.get("opencode_model") or ""),
            exclude_layers=exclude,
        )
    finally:
        if donor is not None:
            donor.to("cpu")
            del donor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _sae(model, tokenizer, op, ledger) -> dict:
    from tardigrad.edit.sae import run_sae_edit

    return run_sae_edit(model, tokenizer, op, ledger)


_CIRCUIT_DISCOVERY_CFG_KEYS = (
    "unit_kinds",
    "unit_sample",
    "structure_modes",
    "mask_steps",
    "mask_lr",
    "mask_sparsity",
    "subspace_rank",
    "reasoning_skills",
    "neuron_group_size",
    "circuit_size",
    "top_k",
    "seed",
)


def _circuit_discovery_cfg(op: dict, edit_cfg: dict, skills: list[str]) -> dict:
    merged = dict(edit_cfg)
    merged.update(op)
    cfg: dict = {"skills": skills}
    for key in _CIRCUIT_DISCOVERY_CFG_KEYS:
        if key in merged and merged[key] is not None:
            cfg[key] = merged[key]
    cfg["circuit_size"] = int(cfg.get("circuit_size") or cfg.get("top_k") or 8)
    cfg["neuron_group_size"] = int(cfg.get("neuron_group_size") or 0)
    cfg["seed"] = int(cfg.get("seed") or 0)
    return cfg


def _circuit_discover(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length) -> dict:
    from tardigrad.circuits.discovery import discover_circuit
    from tardigrad.circuits.report import write_circuit_report

    skills = list(op.get("skills") or edit_cfg.get("skills") or edit_cfg.get("reasoning_skills") or [focus])
    batches = {
        skill: [tokenize_example(tokenizer, item, max_length) for item in rows if item.split == "train"]
        for skill, rows in examples.items()
        if skill in skills or not op.get("skills")
    }
    cfg = _circuit_discovery_cfg(op, edit_cfg, skills)
    payload = discover_circuit(model, batches, ledger, cfg)
    out = Path(str(op.get("circuit_dir") or "circuit_report"))
    write_circuit_report(out, payload)
    return {"op": "circuit_discover", "changed": False, "circuit_dir": str(out), "circuit": payload.get("circuit"), "validation": payload.get("validation")}


def _circuit_replace(model, tokenizer, op, examples, report, ledger, edit_cfg, focus, max_length) -> dict:
    from pathlib import Path

    from tardigrad.circuits.discovery import discover_circuit, load_circuit_report
    from tardigrad.circuits.report import write_circuit_report
    from tardigrad.circuits.replacement import run_circuit_replacement

    split = str(op.get("split") or "val")
    skills = list(op.get("skills") or edit_cfg.get("reasoning_skills") or [focus])
    circuit_path = op.get("circuit_path")
    if circuit_path and Path(circuit_path).exists():
        circuit_report = load_circuit_report(Path(circuit_path))
    else:
        batches = {
            skill: [tokenize_example(tokenizer, item, max_length) for item in rows if item.split == "train"]
            for skill, rows in examples.items()
        }
        cfg = _circuit_discovery_cfg(op, edit_cfg, skills)
        circuit_report = discover_circuit(model, batches, ledger, cfg)
        out = Path(str(op.get("circuit_dir") or "circuit_report"))
        write_circuit_report(out, circuit_report)
    general = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get("general_ppl", [])
        if item.split == "train"
    ]
    skill = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get(focus, [])
        if item.split == "train" and item.checker != "ppl"
    ]
    if not skill:
        skill = [
            sft_batch(tokenizer, item, max_length)
            for rows_ in examples.values()
            for item in rows_
            if item.split == "train" and item.checker != "ppl" and item.skill in skills
        ]
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    higher = _higher_flags(examples)

    def score_fn():
        return _score_split(model, tokenizer, examples, split, ledger, max_new, use_chat=render_chat)

    detail = run_circuit_replacement(
        model,
        circuit_report,
        skill,
        general,
        ledger,
        steps=int(op.get("max_steps") or 8),
        lr=float(op.get("lr") or 1e-4),
        general_frac=float(op.get("general_frac") if op.get("general_frac") is not None else 0.5),
        seed=int(op.get("seed") or 0),
        init_mode=str(op.get("init_mode") or "random"),
        reinit=bool(op.get("reinit", True)),
        split=split,
        optimizer=str(op.get("optimizer") or "adam"),
        score_fn=score_fn,
        guard=str(op.get("guard") or edit_cfg.get("guard") or "regression"),
        tradeoff_cfg=edit_cfg,
        higher_better=higher,
    )
    detail["guard_mode"] = str(op.get("guard") or edit_cfg.get("guard") or "regression")
    if op.get("also_gentle"):
        gentle = run_circuit_replacement(
            model,
            circuit_report,
            skill,
            general,
            ledger,
            steps=int(op.get("max_steps") or 8),
            lr=float(op.get("lr") or 1e-4),
            general_frac=float(op.get("general_frac") if op.get("general_frac") is not None else 0.5),
            seed=int(op.get("seed") or 0) + 17,
            init_mode="keep",
            reinit=False,
            split=split,
            optimizer=str(op.get("optimizer") or "adam"),
            score_fn=None,
            guard=str(op.get("guard") or edit_cfg.get("guard") or "regression"),
        )
        detail["gentle_no_reinit"] = gentle
    return detail


def _targeted_train(model, tokenizer, op, examples, report, ledger, edit_cfg, focus: str, max_length: int) -> dict:
    from tardigrad.edit.data import assert_allowed_split
    from tardigrad.edit.targeted import run_targeted_train, targets_from_spec

    split = str(op.get("split") or "val")
    assert_allowed_split(split)
    rows = []
    if not any(op.get(key) for key in ("components", "heads", "mlps", "sae_layers")):
        rows = select_rows(report, focus, int(op.get("top_k") or 4), broken=False)
    targets = targets_from_spec(op, rows)
    if not targets:
        return {"op": "targeted_train", "changed": False, "split": split, "reason": "no components"}
    general = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get("general_ppl", [])
        if item.split == "train"
    ]
    skill = [
        sft_batch(tokenizer, item, max_length)
        for item in examples.get(focus, [])
        if item.split == "train" and item.checker != "ppl"
    ]
    if not skill:
        skill = [
            sft_batch(tokenizer, item, max_length)
            for rows_ in examples.values()
            for item in rows_
            if item.split == "train" and item.checker != "ppl"
        ]
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)

    def score_fn():
        return _score_split(model, tokenizer, examples, split, ledger, max_new, use_chat=render_chat)

    detail = run_targeted_train(
        model,
        targets,
        skill,
        general,
        ledger,
        steps=int(op.get("max_steps") or 8),
        lr=float(op.get("lr") or 1e-4),
        general_frac=float(op.get("general_frac") if op.get("general_frac") is not None else 0.5),
        seed=int(op.get("seed") or 0),
        mode=str(op.get("mode") or "slices"),
        split=split,
        optimizer=str(op.get("optimizer") or "adam"),
        score_fn=score_fn,
    )
    detail["guard_mode"] = str(op.get("guard") or "regression")
    return detail


def _target_lines(path: str | None) -> list[str]:
    if not path:
        return []
    file = Path(path)
    if not file.exists():
        return []
    return [line for line in file.read_text().splitlines() if line.strip()]


def _behaviour_targets(model, tokenizer, op, examples, ledger, edit_cfg) -> dict:
    from tardigrad.edit.targets import run_behaviour_targets

    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    max_length = int(edit_cfg.get("max_length") or 128)
    higher = _higher_flags(examples)
    alphas = [float(value) for value in (op.get("dial_alphas") or [-1.0, -0.5, 0.0, 0.5, 1.0])]
    kinds = tuple(op.get("patch_kinds") or ["mlp", "head"])

    def score_fn():
        return _score_split(model, tokenizer, examples, "val", ledger, max_new, use_chat=render_chat)

    return run_behaviour_targets(
        model,
        tokenizer,
        ledger,
        pairs=int(op.get("pairs") or 256),
        fit_pairs=int(op.get("fit_pairs") or 192),
        alphas=alphas,
        patch_pairs=int(op.get("patch_pairs") or 4),
        patch_kinds=kinds,
        max_length=max_length,
        seed=int(op.get("seed") or 0),
        sample_n=int(op.get("sample_n") or 4),
        max_new=int(op.get("sample_tokens") or min(max_new, 16)),
        score_fn=score_fn,
        higher=higher,
        target_dir=op.get("target_dir"),
        strict_two_sided=bool(op.get("strict_two_sided", False)),
        bake_embedding=bool(op.get("bake_embedding", False)),
    )


def region_swap_names(model, donor, rows: list[dict], alpha: float) -> list[str]:
    from tardigrad.edit.edits import region_swap

    names = region_swap(model, donor, [_component(row) for row in rows], alpha=alpha)
    return [row["name"] for row in rows] or names


def _fit_directions(model, tokenizer, examples, edit_cfg, ledger) -> dict:
    procedural = [item for item in examples.get("procedural", []) if item.split == "train"]
    behaviors = list(edit_cfg.get("behaviors") or ["run_on", "success", "format"])
    max_length = int(edit_cfg.get("max_length") or 128)
    packs = fit_behaviors(
        model,
        tokenizer,
        behaviors,
        [item.prompt for item in procedural],
        [item.answer for item in procedural],
        [item.corrupted for item in procedural],
        ledger,
        max_length=max_length,
    )
    val = [item for item in examples.get("procedural", []) if item.split == "val"]
    chosen = {}
    sweeps = {}
    from tardigrad.edit.edits import direction_rows, select_layers

    alphas = [float(value) for value in (edit_cfg.get("alphas") or [0.0, -0.5, -1.0, -2.0])]
    max_new = int(edit_cfg.get("max_new") or 24)
    for behavior, pack in packs.items():
        layers = select_layers(pack, "residual", int(edit_cfg.get("max_layers") or 2))
        by_layer = direction_rows(pack, "residual")
        gold = [tokenize_example(tokenizer, item, max_length) for item in val[:4]]
        prompts = [item.prompt for item in val[:4]]
        if behavior == "run_on" and prompts:
            rows = sweep_steering(
                model,
                tokenizer,
                prompts,
                gold,
                by_layer,
                layers,
                alphas,
                ledger,
                max_new=max_new,
            )
            sweeps[behavior] = rows
            chosen[behavior] = choose_alpha(rows)
        else:
            chosen[behavior] = -1.0
    packs["chosen_alpha"] = chosen
    packs["steering"] = sweeps
    return packs


def _plain_directions(packs: dict) -> dict:
    summary = {}
    for behavior, pack in packs.items():
        if behavior in ("chosen_alpha", "steering") or not isinstance(pack, dict) or "mlp" not in pack:
            continue
        norms = torch.linalg.vector_norm(pack["mlp"], dim=-1)
        summary[behavior] = {
            "layers": [int(item) for item in pack["layers"].tolist()],
            "mlp_norm": [float(item) for item in norms.tolist()],
        }
    summary["chosen_alpha"] = packs.get("chosen_alpha", {})
    summary["steering"] = packs.get("steering", {})
    return summary


def _save_packs(packs: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_packs = {key: value for key, value in packs.items() if key not in ("chosen_alpha", "steering")}
    torch.save({"packs": tensor_packs, "chosen_alpha": packs.get("chosen_alpha", {}), "steering": packs.get("steering", {})}, path)


def _load_packs(path: Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    packs = payload["packs"]
    packs["chosen_alpha"] = payload.get("chosen_alpha", {})
    packs["steering"] = payload.get("steering", {})
    return packs


def _method_run_dir(out_dir: Path, method_name: str, budget: str, seed: int) -> Path:
    return out_dir / str(method_name) / budget / f"seed-{seed}"


def _score_base_pretrained(
    *,
    out_dir: Path,
    budget: str,
    seed: int,
    base_path: str,
    device,
    dtype,
    val_examples: list,
    baseline_scores: dict[str, list[float]],
    max_new: int,
    run_prompts: list[str],
) -> None:
    from experiments.distill.stats import mean

    ref_dir = out_dir / "base_pretrained" / budget / f"seed-{seed}"
    scores_path = ref_dir / "scores.json"
    if scores_path.exists():
        print(f"resume skip base_pretrained seed-{seed}", flush=True)
        return
    ledger = PassLedger(max_seq_length=128)
    base_model, base_tok = load_student(base_path, device, dtype)
    try:
        scores = score_examples(base_model, base_tok, val_examples, ledger, max_new)
        scores["run_on"] = run_on_rate(base_model, base_tok, run_prompts, ledger, max_new)
    finally:
        _move(base_model, torch.device("cpu"))
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    per_skill: dict = {}
    vs_instruct: dict = {}
    for skill, vals in scores.items():
        if not vals:
            continue
        floats = [float(v) for v in vals]
        per_skill[skill] = {"mean": mean(floats), "n": len(floats)}
        base_vals = baseline_scores.get(skill) or []
        if len(base_vals) == len(floats):
            vs_instruct[skill] = {
                "delta": mean([b - a for b, a in zip(floats, [float(x) for x in base_vals])]),
                "n": len(floats),
            }
    ref_dir.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(
        json.dumps(
            {
                "model": base_path,
                "seed": seed,
                "per_skill": per_skill,
                "vs_instruct": vs_instruct,
            },
            indent=2,
        )
        + "\n",
    )
    if "facts" in per_skill:
        print(
            f"base_pretrained facts n={per_skill['facts']['n']} acc={per_skill['facts']['mean']:.3f}",
            flush=True,
        )


def _method_complete(run_dir: Path, *, tradeoff: bool) -> bool:
    if not (run_dir / "meta.json").exists() or not (run_dir / "eval.json").exists():
        return False
    if tradeoff and not (run_dir / "tradeoff.json").exists():
        return False
    return True


def seed_complete(out_dir: Path, seed: int, methods: list[dict], budget: str, edit_cfg: dict) -> bool:
    for method in methods:
        op = dict(edit_cfg)
        op.update(method.get("edit") or {})
        run_dir = _method_run_dir(out_dir, str(method["name"]), budget, seed)
        if not _method_complete(run_dir, tradeoff=guard_mode(op) == "tradeoff"):
            return False
    return bool(methods)


def execute_seed(config: dict, out_dir: Path, *, dry_run: bool, skip_eval: bool, limit: int, only: set[str] | None) -> dict:
    edit_cfg = dict(config.get("edit") or {})
    methods = [dict(method) for method in config.get("methods") or [] if str(method.get("kind", "edit")) == "edit"]
    if only:
        methods = [method for method in methods if method["name"] in only]
    if dry_run:
        for method in methods:
            print(f"would edit {method['name']} op={(method.get('edit') or {}).get('op')}")
        return {"dry_run": True, "methods": [method["name"] for method in methods]}

    wait_for_gpu(int(edit_cfg.get("min_free_mb") or 4500))
    device, dtype = _device_dtype(edit_cfg)
    model_path = str(edit_cfg.get("base_model") or config.get("base_model"))
    model, tokenizer = load_student(model_path, device, dtype)
    base_count = parameter_count(model)
    base_keys = list(model.state_dict())
    snap = snapshot_state(model)
    n_train = int(edit_cfg.get("items_per_skill") or 4)
    n_val = int(edit_cfg.get("val_items") or n_train)
    seed = int((config.get("seeds") or [0])[0])
    n_search = int(edit_cfg.get("search_items") or 0)
    examples = _load_edit_examples(edit_cfg, config, seed, n_train, n_val, n_search, methods)
    max_length = int(edit_cfg.get("max_length") or 128)
    map_examples = _map_examples(examples, edit_cfg)
    if not any(item.split == "train" for rows in map_examples.values() for item in rows):
        raise ValueError("localization needs a non-facts train skill, or set edit.localize_facts")
    train_batches = {
        skill: [tokenize_example(tokenizer, item, max_length) for item in rows if item.split == "train"]
        for skill, rows in map_examples.items()
    }
    comps = iter_components(model)
    map_ledger = PassLedger(max_seq_length=max_length, batch_size=1)
    cache = out_dir / "_edit_cache" / f"seed-{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    report_path = cache / "importance.json"
    if edit_cfg.get("skip_localize"):
        if report_path.exists() and not edit_cfg.get("relocalize"):
            report = json.loads(report_path.read_text())
            print("skip localize; using cached importance map", flush=True)
        else:
            report = {
                "skills": {
                    skill: {"components": [], "baseline_logprob": 0.0}
                    for skill in map_examples
                },
                "skipped_localize": True,
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print("skip localize (edit.skip_localize)", flush=True)
    elif report_path.exists() and not edit_cfg.get("relocalize"):
        report = json.loads(report_path.read_text())
    else:
        started = time.perf_counter()
        report = localize(model, train_batches, comps, map_ledger, top_k=int(edit_cfg.get("top_k_validate") or 8))
        report["passes"] = {
            "forward_passes": map_ledger.forward_passes,
            "backward_passes": map_ledger.backward_passes,
            "forward_tokens": map_ledger.forward_tokens,
            "backward_tokens": map_ledger.backward_tokens,
        }
        report["student_params"] = base_count
        report["model"] = model_path
        write_importance(report, cache, model_dims(model).n_heads)
        (cache / "compute.json").write_text(json.dumps(map_ledger.to_record(base_count, objective="localize", wall_seconds=time.perf_counter() - started, gpu=device.type == "cuda"), indent=2) + "\n")
    val_examples = [item for rows in examples.values() for item in rows if item.split == "val"]
    score_ledger = PassLedger(max_seq_length=max_length)
    max_new = int(edit_cfg.get("max_new") or edit_cfg.get("max_new_tokens") or 24)
    render_chat = use_chat_template(edit_cfg)
    baseline_scores_path = cache / "baseline_scores.json"
    if baseline_scores_path.exists() and not edit_cfg.get("rescore_baseline"):
        print(f"resume skip baseline scoring seed-{seed} (cache present)", flush=True)
        baseline_scores = json.loads(baseline_scores_path.read_text())
    else:
        print("scoring baseline skills", flush=True)
        baseline_scores = score_examples(
            model, tokenizer, val_examples, score_ledger, max_new, use_chat_template=render_chat
        )
        run_prompts = [item.prompt for item in examples.get("procedural", []) if item.split == "val"]
        baseline_scores["run_on"] = run_on_rate(
            model, tokenizer, run_prompts, score_ledger, max_new, use_chat_template=render_chat
        )
        baseline_scores_path.write_text(json.dumps(baseline_scores, indent=2) + "\n")
        if "facts" in baseline_scores:
            fact_vals = baseline_scores["facts"]
            fact_acc = sum(fact_vals) / len(fact_vals) if fact_vals else 0.0
            print(f"facts baseline n={len(fact_vals)} acc={fact_acc:.3f}", flush=True)
    higher = {skill: skill != "general_ppl" and skill != "run_on" for skill in baseline_scores}
    higher["general_ppl"] = False
    higher["run_on"] = False

    eval_cfg = dict(config.get("eval") or {})
    data_cfg = dict(config.get("data") or {})
    eval_limit = int(limit or edit_cfg.get("eval_limit") or eval_cfg.get("limit") or 0)
    baseline_eval = out_dir / "baseline" / "eval.json"
    eval_seconds = 0.0
    budget = str((config.get("budgets") or [{"name": "edit"}])[0].get("name", "edit"))
    if not skip_eval and not baseline_eval.exists():
        _move(model, torch.device("cpu"))
        eval_seconds += procedural_eval(model_path, baseline_eval, eval_cfg, data_cfg, eval_limit)
        _move(model, device)

    base_cfg = dict(config.get("baselines") or {})
    if base_cfg.get("include_base"):
        base_path = str(base_cfg.get("base_model") or "HuggingFaceTB/SmolLM2-135M")
        _score_base_pretrained(
            out_dir=out_dir,
            budget=budget,
            seed=seed,
            base_path=base_path,
            device=device,
            dtype=dtype,
            val_examples=val_examples,
            baseline_scores=baseline_scores,
            max_new=max_new,
            run_prompts=run_prompts,
        )

    summaries = []
    saved_snaps: dict[str, dict] = {}
    for method in methods:
        op = dict(edit_cfg)
        op.update(method.get("edit") or {})
        restore_state(model, snap)
        parent = op.get("base_method")
        if parent:
            if parent not in saved_snaps:
                raise FileNotFoundError(f"stack parent {parent} has no snapshot")
            restore_state(model, saved_snaps[parent])
            if op.get("relocalize"):
                report = localize(model, train_batches, comps, map_ledger, top_k=int(edit_cfg.get("top_k_validate") or 8))
        # Direction fitting reads activations and does not write weights.
        before_edit = snapshot_state(model)
        ledger = PassLedger(max_seq_length=max_length, batch_size=int(op.get("batch_size") or 1))
        op["seed"] = seed
        directions: dict = {}
        needs_direction = op.get("op") in {"direction_ablation", "steering_bakein", "block_refit", "edit_proposer"} or (
            op.get("op") == "ablate_and_heal" and str(op.get("cut") or "zero") == "direction"
        )
        pack_path = cache / "directions.pt"
        if needs_direction:
            if pack_path.exists():
                directions = _load_packs(pack_path)
            else:
                print("fitting directions", flush=True)
                directions = _fit_directions(model, tokenizer, examples, edit_cfg, ledger)
                _save_packs(directions, pack_path)
                (cache / "directions.json").write_text(json.dumps(_plain_directions(directions), indent=2) + "\n")
        run_dir = _method_run_dir(out_dir, str(method["name"]), budget, seed)
        if _method_complete(run_dir, tradeoff=guard_mode(op) == "tradeoff"):
            print(f"resume skip {method['name']} seed-{seed} (outputs present)", flush=True)
            summaries.append(json.loads((run_dir / "meta.json").read_text()))
            continue
        print(f"edit {method['name']} op={op.get('op')}", flush=True)
        if op.get("op") == "edit_proposer":
            op["card_dir"] = str(run_dir / "cards")
        if op.get("op") == "behaviour_targets":
            op["target_dir"] = str(run_dir / "targets")
        if op.get("op") in {"circuit_discover", "circuit_replace"}:
            op["circuit_dir"] = str(run_dir / "circuit")
        if op.get("op") == "sae":
            op["card_dir"] = str(run_dir / "sae")
        started = time.perf_counter()
        detail = apply_edit(model, tokenizer, op, examples, report, directions, ledger, edit_cfg)
        if parameter_count(model) != base_count or list(model.state_dict()) != base_keys:
            raise RuntimeError(f"{method['name']} changed the parameter count or keys")
        if isinstance(detail, dict) and detail.get("edited_scores"):
            edited_scores = detail["edited_scores"]
        else:
            edited_scores = score_examples(
                model, tokenizer, val_examples, ledger, max_new, use_chat_template=render_chat
            )
            edited_scores["run_on"] = run_on_rate(
                model, tokenizer, run_prompts, ledger, max_new, use_chat_template=render_chat
            )
        guard = regression_guard(baseline_scores, edited_scores, higher)
        advance = bool(guard["advance"])
        raw_guard = None
        control_guard = None
        if isinstance(detail, dict) and detail.get("raw_scores"):
            raw_guard = regression_guard(baseline_scores, detail["raw_scores"], higher)
        control_scores = detail.get("control_scores") or detail.get("random_scores") if isinstance(detail, dict) else None
        if control_scores:
            control_guard = regression_guard(baseline_scores, control_scores, higher)
            advance = credit_edit(baseline_scores, edited_scores, control_scores, higher, guard)
        tradeoff = None
        if guard_mode(op) == "tradeoff":
            tradeoff = _score_tradeoff(
                model,
                tokenizer,
                examples,
                baseline_scores,
                edited_scores,
                higher,
                before_edit,
                op,
                ledger,
                max_new,
                seed,
                use_chat=render_chat,
            )
            advance = bool(tradeoff["advance"])
        wall = time.perf_counter() - started
        candidate = run_dir / "train" / "candidate"
        save_student(model, tokenizer, candidate)
        saved_snaps[str(method["name"])] = snapshot_state(model)
        method_eval = 0.0
        eval_path = run_dir / "eval.json"
        if not skip_eval:
            _move(model, torch.device("cpu"))
            method_eval = procedural_eval(str(candidate), eval_path, eval_cfg, data_cfg, eval_limit)
            _move(model, device)
            eval_seconds += method_eval
        record = ledger.to_record(base_count, objective=str(op.get("op")), wall_seconds=wall, gpu=device.type == "cuda")
        if op.get("op") == "localize":
            record = map_ledger.to_record(base_count, objective="localize", wall_seconds=wall, gpu=device.type == "cuda")
        record["eval_gpu_seconds"] = method_eval
        if isinstance(detail, dict):
            for key in (
                "qwen_calls",
                "qwen_load_seconds",
                "qwen_unload_seconds",
                "qwen_status",
                "llm_backend",
                "llm_calls",
                "llm_model",
            ):
                if key in detail:
                    record[key] = detail[key]
        (run_dir / "train" / "compute.json").write_text(json.dumps(record, indent=2) + "\n")
        delta = _eval_delta(baseline_eval, eval_path)
        payload = {
            "method": method["name"],
            "kind": "edit",
            "op": op.get("op"),
            "budget": budget,
            "seed": seed,
            "advanced": bool(advance),
            "guard": guard,
            "detail": _jsonable(detail),
            "delta": delta,
            "train_flops_total": record["train_flops_total"],
            "forward_passes": record["forward_passes"],
            "backward_passes": record["backward_passes"],
            "student_params": base_count,
            "eval_gpu_seconds": method_eval,
            "model_path": str(candidate),
            "base_model": model_path,
            "stack_parent": parent or "",
            "guard_mode": "tradeoff" if tradeoff is not None else "regression",
        }
        if raw_guard is not None:
            payload["raw_guard"] = raw_guard
        if control_guard is not None:
            payload["control_guard"] = control_guard
        if tradeoff is not None:
            payload["tradeoff"] = tradeoff
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "guard.json").write_text(json.dumps(guard, indent=2) + "\n")
        if tradeoff is not None:
            write_tradeoff(run_dir, tradeoff)
        (run_dir / "meta.json").write_text(json.dumps(payload, indent=2) + "\n")
        summaries.append(payload)
        print(
            f"done {method['name']} advanced={advance} "
            f"procedural_delta={delta.get('delta_accuracy')}",
            flush=True,
        )
        if tradeoff is not None:
            print(f"tradeoff {tradeoff['summary']}", flush=True)
        if isinstance(detail, dict) and detail.get("n_evaluated") is not None:
            print(
                f"beam {method['name']} evaluated={detail['n_evaluated']} "
                f"below_base={detail.get('n_below_base')} best={detail.get('best_chain')}",
                flush=True,
            )
    summary = {
        "model": model_path,
        "highlights": _highlights(report),
        "localization_flops": json.loads((cache / "compute.json").read_text())["train_flops_total"] if (cache / "compute.json").exists() else 0,
        "methods": summaries,
        "baseline_eval": str(baseline_eval),
        "eval_gpu_seconds": eval_seconds,
    }
    if "facts" in examples:
        from tardigrad.edit.facts import load_facts

        summary["facts"] = dict(getattr(load_facts, "stats", {}))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / f".seed-{seed}-complete").write_text("ok\n")
    return summary


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items() if key != "losses" or True}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) or value is None or isinstance(value, bool):
        return value
    if isinstance(value, torch.Tensor):
        if value.numel() > 8:
            return [float(item) for item in value.detach().float().flatten()[:8].tolist()]
        return [float(item) for item in value.detach().float().flatten().tolist()]
    return str(value)


def run_edit_on_checkpoint(
    *,
    model_path: str,
    out_dir: Path,
    edit_cfg: dict,
    seed: int,
    eval_cfg: dict | None = None,
    data_cfg: dict | None = None,
    limit: int = 0,
    skip_eval: bool = False,
    dry_run: bool = False,
    method_name: str = "edit",
    budget_name: str = "edit",
) -> tuple[str, dict]:
    """Apply one edit on ``model_path``. Used by chain steps and the screen."""
    config = {
        "base_model": model_path,
        "seeds": [seed],
        "edit": dict(edit_cfg),
        "eval": dict(eval_cfg or {}),
        "data": dict(data_cfg or {}),
        "budgets": [{"name": budget_name}],
        "methods": [{"name": method_name, "kind": "edit", "edit": dict(edit_cfg)}],
    }
    if dry_run:
        print(f"would weight-edit {method_name} on {model_path}")
        return model_path, {}
    summary = execute_seed(config, out_dir, dry_run=False, skip_eval=skip_eval, limit=limit, only=None)
    method = (summary.get("methods") or [{}])[0]
    promoted = str(method.get("model_path") or model_path)
    if not method.get("advanced", True):
        promoted = model_path
    compute_path = out_dir / method_name / budget_name / f"seed-{seed}" / "train" / "compute.json"
    record = {}
    if compute_path.exists():
        record = json.loads(compute_path.read_text())
    return promoted, record


def run_edit_method(
    *,
    method: dict,
    config: dict,
    out_dir: Path,
    budgets: list[dict],
    seeds: list[int],
    student_path: str,
    eval_cfg: dict,
    data_cfg: dict,
    split_name: str,
    dry_run: bool,
    skip_eval: bool,
    limit: int,
) -> None:
    """One screen method. Localization is cached under the screen directory."""
    del split_name
    edit_cfg = dict(config.get("edit") or {})
    edit_cfg.update(method.get("edit") or {})
    for seed in seeds:
        for budget in budgets:
            done = out_dir / str(method["name"]) / str(budget["name"]) / f"seed-{seed}" / "eval.json"
            force = bool(edit_cfg.get("force_rerun") or os.environ.get("TARDIGRAD_FORCE_EDIT"))
            if done.exists() and not dry_run and not skip_eval and not force:
                continue
            run_edit_on_checkpoint(
                model_path=str(method.get("student_path") or student_path),
                out_dir=out_dir,
                edit_cfg=edit_cfg,
                seed=int(seed),
                eval_cfg=eval_cfg,
                data_cfg=data_cfg,
                limit=int(limit or 0),
                skip_eval=skip_eval,
                dry_run=dry_run,
                method_name=str(method["name"]),
                budget_name=str(budget["name"]),
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--only", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    out_dir = args.out_dir or Path("experiments/distill/runs") / str(config.get("name") or args.config.stem)
    only = {part.strip() for part in args.only.split(",") if part.strip()} if args.only else None
    seeds = list(config.get("seeds") or [0])
    edit_cfg = dict(config.get("edit") or {})
    methods = [dict(method) for method in config.get("methods") or [] if str(method.get("kind", "edit")) == "edit"]
    if only:
        methods = [method for method in methods if method["name"] in only]
    budget = str((config.get("budgets") or [{"name": "edit"}])[0].get("name", "edit"))
    summary = {}
    for seed in seeds:
        seed = int(seed)
        if not args.dry_run and seed_complete(out_dir, seed, methods, budget, edit_cfg):
            print(f"resume skip seed-{seed} (all methods complete)", flush=True)
            continue
        one = dict(config)
        one["seeds"] = [seed]
        summary = execute_seed(one, out_dir, dry_run=args.dry_run, skip_eval=args.skip_eval, limit=args.limit, only=only)
    print(json.dumps({key: summary[key] for key in summary if key != "highlights"}, indent=2, default=str))


if __name__ == "__main__":
    main()
