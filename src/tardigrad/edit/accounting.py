"""Forward and backward counts for localization and weight edits.

FLOPs use the same 2-per-token inference and 6-per-token training factors
as ``experiments.distill.compute``. Eval wall time stays outside the total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PassLedger:
    """Counts passes and tokens. One generate step counts as one forward."""

    forward_passes: int = 0
    backward_passes: int = 0
    forward_tokens: int = 0
    backward_tokens: int = 0
    optimizer_steps: int = 0
    batch_size: int = 1
    max_seq_length: int = 128
    notes: list[str] = field(default_factory=list)

    def note_forward(self, tokens: int, passes: int = 1) -> None:
        self.forward_passes += int(passes)
        self.forward_tokens += max(0, int(tokens))

    def note_backward(self, tokens: int, passes: int = 1) -> None:
        self.backward_passes += int(passes)
        self.backward_tokens += max(0, int(tokens))

    def to_record(self, num_params: int, *, objective: str, wall_seconds: float, gpu: bool) -> dict[str, Any]:
        from experiments.distill.compute import build_compute_record, estimate_infer_flops

        rec = build_compute_record(
            steps_done=self.optimizer_steps,
            padded_tokens=self.backward_tokens,
            non_pad_tokens=self.backward_tokens,
            num_params=int(num_params),
            wall_seconds=float(wall_seconds),
            gpu_seconds=float(wall_seconds) if gpu else 0.0,
            batch_size=int(self.batch_size),
            grad_accum=1,
            max_seq_length=int(self.max_seq_length),
            objective=objective,
        )
        # Training FLOPs cover the backward tokens (6ND). Extra forwards
        # (ablation, patching, scoring) are inference FLOPs (2ND).
        extra_tokens = max(0, self.forward_tokens - self.backward_tokens)
        extra = estimate_infer_flops(int(num_params), extra_tokens)
        rec["forward_passes"] = self.forward_passes
        rec["backward_passes"] = self.backward_passes
        rec["forward_tokens"] = self.forward_tokens
        rec["backward_tokens"] = self.backward_tokens
        rec["infer_flops_extra"] = extra
        rec["train_flops_total"] = int(rec["train_flops_total"] + extra)
        rec["objective"] = objective
        rec["note"] = (
            "train_flops_total includes student training (6ND on backward tokens) "
            "and localization or edit forwards (2ND). eval_gpu_seconds is the "
            "procedural eval and is not inside train_flops_total."
        )
        return rec


def estimate_edit_gpu_hours() -> dict[str, float | int | str]:
    """Planning estimate for ``screen-stage1-edit`` on one RTX 4090.

    The figure is a planning total, not a measurement. The smoke records
    the forward time it actually saw.
    """
    components = 330
    skills = 5
    items = 32
    batch = 8
    seeds = 3
    # One map on the base model and one on the stacked SFT checkpoint.
    maps = seeds + seeds
    ablation_batches = components * 2 * skills * math.ceil(items / batch)
    patch_forwards = components * skills * items
    direction_forwards = 800
    forward_ms = 20.0
    attr_items = skills * items
    per_map_s = (ablation_batches + patch_forwards + direction_forwards) * forward_ms / 1000.0
    per_map_s += attr_items * (3.0 * forward_ms) / 1000.0
    loc_s = maps * per_map_s
    # Seven original edits, plus ablate-and-heal and the edit beam.
    methods = 9
    eval_s = (1 + methods) * seeds * 150.0
    # Full SFT is memory-bound at this size. Use 10 minutes per seed.
    sft_s = seeds * 600.0
    ft_s = seeds * 2 * 30.0
    steer_s = seeds * 120.0
    # One cut, one repair, and the no-edit repair control. 40 steps, 2 seconds each.
    heal_steps = 40
    heal_s = seeds * heal_steps * 2 * 2.0
    from tardigrad.edit.beam import chain_eval_count

    beam_n, beam_b, beam_d = 8, 3, 3
    # The random control repeats the same search budget.
    expansions = chain_eval_count(beam_n, beam_b, beam_d) * 2
    # 8 seconds to score a chain, plus 20 seconds when a repair sits between edits.
    beam_s = seeds * expansions * (8.0 + 20.0)
    total_s = loc_s + eval_s + sft_s + ft_s + steer_s + heal_s + beam_s
    hours = round(total_s / 3600.0, 2)
    return {
        "hours": hours,
        "low_hours": round(hours * 0.6, 2),
        "high_hours": round(hours * 1.6, 2),
        "localization_hours": round(loc_s / 3600.0, 2),
        "eval_hours": round(eval_s / 3600.0, 2),
        "sft_hours": round(sft_s / 3600.0, 2),
        "heal_hours": round(heal_s / 3600.0, 2),
        "beam_hours": round(beam_s / 3600.0, 2),
        "beam_expansions": expansions,
        "components": components,
        "skills": skills,
        "items": items,
        "seeds": seeds,
        "forward_ms": forward_ms,
        "summary": f"{hours:.2f} GPU hours (range {hours * 0.6:.2f}-{hours * 1.6:.2f})",
    }


def estimate_proposer_gpu_hours() -> dict[str, float | int | str]:
    """Planning estimate for one proposer seed. Separate from the 6.47 edit screen.

    Load and unload use the smoke measurement: 188s and 2s. Generate stays
    at 40s because the timer covers only the router load and unload.
    """
    components = 330
    skills = 5
    items = 32
    batch = 8
    forward_ms = 20.0
    ablation_batches = components * 2 * skills * math.ceil(items / batch)
    patch_forwards = components * skills * items
    per_map_s = (ablation_batches + patch_forwards + 800) * forward_ms / 1000.0
    per_map_s += (skills * items) * (3.0 * forward_ms) / 1000.0
    interaction_k = 8
    pairs = interaction_k * (interaction_k - 1) // 2
    card_forwards = pairs * 3 * items + 48
    card_s = card_forwards * forward_ms / 1000.0
    rounds = 3
    proposals = 16
    arms = 3
    seeds = 1
    score_s = seeds * arms * rounds * proposals * 8.0
    heal_s = seeds * arms * rounds * 4 * 20 * 2.0
    qwen_loads = seeds * 2 * rounds
    qwen_s = qwen_loads * (188.0 + 40.0 + 2.0)
    heldout_s = seeds * arms * 20.0
    total_s = seeds * (per_map_s + card_s) + score_s + heal_s + qwen_s + heldout_s
    hours = round(total_s / 3600.0, 2)
    return {
        "hours": hours,
        "low_hours": round(hours * 0.6, 2),
        "high_hours": round(hours * 1.6, 2),
        "map_hours": round(per_map_s / 3600.0, 2),
        "card_hours": round(card_s / 3600.0, 2),
        "qwen_hours": round(qwen_s / 3600.0, 2),
        "qwen_loads": qwen_loads,
        "seeds": seeds,
        "rounds": rounds,
        "proposals": proposals,
        "summary": f"{hours:.2f} GPU hours (range {hours * 0.6:.2f}-{hours * 1.6:.2f})",
    }


def estimate_targets_gpu_hours() -> dict[str, float | int | str]:
    """Planning estimate for one behaviour-target seed. Qwen stays unloaded.

    One importance map, then seven contrasts of 256 pairs. Directions use
    192 fit pairs. The dial uses 64 held-out pairs, five alphas, and a
    same-norm random direction. Patching covers heads and MLPs on 4 pairs.
    """
    components = 330
    skills = 5
    items = 32
    batch = 8
    forward_ms = 20.0
    ablation_batches = components * 2 * skills * math.ceil(items / batch)
    patch_map = components * skills * items
    per_map_s = (ablation_batches + patch_map + 800) * forward_ms / 1000.0
    per_map_s += (skills * items) * (3.0 * forward_ms) / 1000.0
    targets = 7
    fit_pairs = 192
    held_pairs = 64
    alphas = 5
    patch_pairs = 4
    patched = 300
    direction_forwards = targets * fit_pairs * 2
    patch_forwards = targets * patch_pairs * (1 + patched)
    dial_forwards = targets * alphas * held_pairs * 2 * 2
    sample_forwards = 256 * 4
    guard_s = float(targets * 30)
    work_s = (direction_forwards + patch_forwards + dial_forwards + sample_forwards) * forward_ms / 1000.0
    total_s = per_map_s + work_s + guard_s
    hours = round(total_s / 3600.0, 2)
    return {
        "hours": hours,
        "low_hours": round(hours * 0.6, 2),
        "high_hours": round(hours * 1.6, 2),
        "map_hours": round(per_map_s / 3600.0, 2),
        "target_hours": round((work_s + guard_s) / 3600.0, 2),
        "targets": targets,
        "pairs": fit_pairs + held_pairs,
        "seeds": 1,
        "summary": f"{hours:.2f} GPU hours (range {hours * 0.6:.2f}-{hours * 1.6:.2f})",
    }


def estimate_sae_gpu_hours() -> dict[str, float | int | str]:
    """Planning estimate for one SAE seed. Qwen stays unloaded.

    Three residual layers, 1024 general-text rows, and 4000 TopK steps.
    Seven contrasts are ranked on 64 fit pairs and dialled on 64 held-out
    pairs, five alphas, and a same-norm random direction. The splice scores
    the baseline and the reconstruction. One guard scores the saved model.
    """
    layers = 3
    texts = 1024
    forward_ms = 20.0
    steps = 4000
    step_ms = 8.0
    targets = 7
    pairs = 64
    alphas = 5
    splice_items = 128
    collect_s = texts * forward_ms / 1000.0
    train_s = layers * steps * step_ms / 1000.0
    rank_s = targets * pairs * 2 * forward_ms / 1000.0
    dial_s = targets * pairs * alphas * 2 * forward_ms / 1000.0
    splice_s = layers * splice_items * 2 * forward_ms / 1000.0
    guard_s = 20.0
    total_s = collect_s + train_s + rank_s + dial_s + splice_s + guard_s
    hours = round(total_s / 3600.0, 2)
    return {
        "hours": hours,
        "low_hours": round(hours * 0.6, 2),
        "high_hours": round(hours * 1.6, 2),
        "collect_hours": round(collect_s / 3600.0, 2),
        "train_hours": round(train_s / 3600.0, 2),
        "dial_hours": round((rank_s + dial_s) / 3600.0, 2),
        "layers": layers,
        "texts": texts,
        "steps": steps,
        "targets": targets,
        "pairs": pairs,
        "seeds": 1,
        "summary": f"{hours:.2f} GPU hours (range {hours * 0.6:.2f}-{hours * 1.6:.2f})",
    }


def estimate_targeted_gpu_hours() -> dict[str, float | int | str]:
    """Planning estimate for one map-guided training seed. Qwen stays unloaded.

    One importance map, then three arms of 40 steps: the mapped components,
    the same count of random components, and an all-layer LoRA. Four score
    passes cover the baseline and the three arms. The second map reuses the cache.
    """
    components = 330
    skills = 5
    items = 32
    batch = 8
    forward_ms = 20.0
    ablation_batches = components * 2 * skills * math.ceil(items / batch)
    patch_map = components * skills * items
    per_map_s = (ablation_batches + patch_map + 800) * forward_ms / 1000.0
    per_map_s += (skills * items) * (3.0 * forward_ms) / 1000.0
    arms = 3
    steps = 40
    step_s = 2.0
    train_s = arms * steps * step_s
    score_s = 4 * (256 * 4 * forward_ms / 1000.0 + 8.0)
    total_s = per_map_s + train_s + score_s
    hours = round(total_s / 3600.0, 2)
    return {
        "hours": hours,
        "low_hours": round(hours * 0.6, 2),
        "high_hours": round(hours * 1.6, 2),
        "map_hours": round(per_map_s / 3600.0, 2),
        "train_hours": round(train_s / 3600.0, 2),
        "score_hours": round(score_s / 3600.0, 2),
        "arms": arms,
        "steps": steps,
        "seeds": 1,
        "summary": f"{hours:.2f} GPU hours (range {hours * 0.6:.2f}-{hours * 1.6:.2f})",
    }
