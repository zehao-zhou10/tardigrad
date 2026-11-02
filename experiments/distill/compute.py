"""Training-token and FLOP accounting. Eval cost is reported separately."""

from __future__ import annotations

from typing import Any

TRAIN_FLOPS_PER_PARAM_TOKEN = 6
INFER_FLOPS_PER_PARAM_TOKEN = 2


def estimate_train_flops(num_params: int, non_pad_tokens: int) -> int:
    return int(TRAIN_FLOPS_PER_PARAM_TOKEN * max(0, num_params) * max(0, non_pad_tokens))


def estimate_infer_flops(num_params: int, tokens: int) -> int:
    return int(INFER_FLOPS_PER_PARAM_TOKEN * max(0, num_params) * max(0, tokens))


def model_param_count(model) -> int:
    try:
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:
        return 0


def build_compute_record(
    *,
    steps_done: int,
    padded_tokens: int,
    non_pad_tokens: int,
    num_params: int,
    wall_seconds: float,
    gpu_seconds: float,
    batch_size: int,
    grad_accum: int,
    max_seq_length: int,
    objective: str = "sft",
    kd_teacher_params: int = 0,
    teacher_gen_tokens: int = 0,
    teacher_served_params: int = 0,
    eval_gpu_seconds: float = 0.0,
) -> dict[str, Any]:
    train_flops = estimate_train_flops(num_params, non_pad_tokens)
    kd_flops = 0
    kd_objectives = ("logit_kd", "on_policy", "reverse_kl", "skew_kl", "seq_kd", "hidden_kd")
    if objective in kd_objectives and kd_teacher_params > 0:
        kd_flops = estimate_infer_flops(kd_teacher_params, non_pad_tokens)
    gen_flops = 0
    if teacher_gen_tokens > 0 and teacher_served_params > 0:
        gen_flops = estimate_infer_flops(teacher_served_params, teacher_gen_tokens)
    return {
        "optimizer_steps": int(steps_done),
        "train_tokens_padded_upper_bound": int(padded_tokens),
        "train_tokens_non_pad": int(non_pad_tokens),
        "train_tokens_seen": int(non_pad_tokens),
        "student_params": int(num_params),
        "train_flops": train_flops,
        "kd_teacher_flops": kd_flops,
        "teacher_generation_flops": gen_flops,
        "train_flops_total": train_flops + kd_flops + gen_flops,
        "wall_seconds": float(wall_seconds),
        "gpu_seconds": float(gpu_seconds),
        "eval_gpu_seconds": float(eval_gpu_seconds),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_seq_length": max_seq_length,
        "objective": objective,
        "note": (
            "train_tokens_non_pad excludes padding (label != -100, or mean sequence length fallback). "
            "train_flops_total covers student train, same-tokenizer teacher forwards, and served-teacher generation. "
            "eval_gpu_seconds is procedural/benchmark eval and is not inside train_flops_total."
        ),
    }
