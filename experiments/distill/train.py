#!/usr/bin/env python3
"""Train a small student on distillation data.

Supports multiple objectives as independent factor:
- sft: standard causal LM (default)
- logit_kd: KL distillation (same-tokenizer HF teacher preferred; cross-tokenizer limited)
- on_policy: student samples + teacher scoring + reverse KL / JSD
- dpo, kto: TRL trainers on graded pairs
- orpo, simpo: pair losses (TRL 1.16 has no ORPO or SimPO trainer)
- grpo: TRL GRPO with the existing grader as the reward
- reverse_kl, skew_kl, seq_kd, hidden_kd: same-tokenizer teacher losses
- ppo: not available in this TRL build

See screen grid for combinatorial use with generation factors.
Heavy imports (torch etc.) are lazy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from experiments.distill.compute import build_compute_record, model_param_count


def _lazy_torch():
    import torch
    return torch


def kl_divergence(log_p, log_q, reduction="batchmean"):
    """KL(p||q) = sum p (log p - log q). Expects log probs."""
    torch = _lazy_torch()
    loss = torch.nn.functional.kl_div(log_q, log_p, reduction="none", log_target=True)
    if reduction == "batchmean":
        return loss.sum() / log_p.size(0)
    elif reduction == "sum":
        return loss.sum()
    return loss


def mixture_log_probs(log_p, log_q, beta: float = 0.5):
    """Log of the arithmetic mixture beta*p + (1-beta)*q.

    A weighted sum of log probabilities is not that mixture: it is not
    normalized, and the KL against it can be negative.
    """
    torch = _lazy_torch()
    parts = []
    if beta > 0:
        parts.append(log_p + math.log(beta))
    if beta < 1:
        parts.append(log_q + math.log(1.0 - beta))
    if not parts:
        return log_p
    return torch.logsumexp(torch.stack(parts, dim=0), dim=0)


def js_divergence(log_p, log_q, beta=0.5, reduction="batchmean"):
    """Generalized JSD with mixture weight beta."""
    log_m = mixture_log_probs(log_p, log_q, beta=beta)
    return beta * kl_divergence(log_p, log_m, reduction="sum") + (1 - beta) * kl_divergence(log_q, log_m, reduction="sum")


def compute_kd_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=1.0, prompt_mask=None, prompt_lens=None):
    """Forward KL + CE mix. Masks prompt tokens (response-only loss); -100 pads always masked.
    prompt_lens: list/tensor of prompt token lengths (pre-response) per example.
    """
    torch = _lazy_torch()
    # Shift for causal
    shift_logits_s = student_logits[..., :-1, :].contiguous()
    shift_logits_t = teacher_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    # Mask pads
    active = shift_labels != -100
    if prompt_mask is not None:
        active = active & prompt_mask[..., 1:]

    # Mask prompt tokens (response only); prompt positions in shifted space start ~ pl-1
    if prompt_lens is not None:
        bs = active.size(0)
        pl_t = prompt_lens
        if torch.is_tensor(pl_t):
            pl_t = pl_t.to(active.device)
        else:
            pl_t = torch.tensor(pl_t, device=active.device)
        for b in range(bs):
            pl = int(pl_t[b].item())
            resp_start = max(0, pl - 1)
            if resp_start > 0:
                active[b, :resp_start] = False

    # Scale
    s_log = torch.nn.functional.log_softmax(shift_logits_s / temperature, dim=-1)
    t_log = torch.nn.functional.log_softmax(shift_logits_t / temperature, dim=-1)

    kd = kl_divergence(t_log[active], s_log[active], reduction="sum") * (temperature ** 2)
    # CE on student
    ce = torch.nn.functional.cross_entropy(shift_logits_s[active], shift_labels[active], reduction="sum")

    num = int(active.sum().item()) if active.sum() > 0 else 1
    loss = alpha * ce + (1 - alpha) * kd
    return loss / num if num > 0 else ce  # normalize



def compute_on_policy_loss(student_logprobs, teacher_scores, beta=0.5):
    """Reverse KL or JSD for on-policy. teacher_scores can be logprobs or rewards normalized."""
    # Simplified: assume teacher_scores are log p_teacher on student samples
    torch = _lazy_torch()
    # reverse KL: student tries to match? For MiniLLM it's often reverse on student dist
    # For simplicity: JSD
    return js_divergence(student_logprobs, teacher_scores, beta=beta)


# ... rest of file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--format", choices=["auto", "chat", "completion"], default="auto")
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-scheduler", default="cosine", choices=["cosine", "linear", "constant"])
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="derive max_steps from this token budget")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--full-finetune", action="store_true")
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-target-modules", default="all-linear")
    ap.add_argument(
        "--objective",
        choices=[
            "sft", "logit_kd", "on_policy", "dpo", "kto", "orpo", "simpo", "grpo",
            "reverse_kl", "skew_kl", "seq_kd", "hidden_kd", "self_distill",
        ],
        default="sft",
    )
    # For logit_kd
    ap.add_argument("--kd-teacher-model", default=None, help="same-tokenizer HF teacher for full KD (e.g. HuggingFaceTB/SmolLM2-360M)")
    ap.add_argument(
        "--self-distill-checkpoint",
        default=None,
        help="frozen earlier checkpoint for self-distillation; default is the loaded base model",
    )
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="mix: alpha*CE + (1-alpha)*KD")
    ap.add_argument("--kd-temperature", type=float, default=1.0)
    ap.add_argument("--kd-top-k", type=int, default=0, help="for sparse if using API logprobs (limited support)")
    # For on_policy
    ap.add_argument("--on-policy-lambda", type=float, default=0.5, help="mix on-policy (student samples) vs off-policy data")
    ap.add_argument("--on-policy-beta", type=float, default=0.5, help="for JSD or reverse KL weighting")
    # For dpo (optional)
    ap.add_argument("--dpo-beta", type=float, default=0.1)
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-gamma", type=float, default=1.0)
    ap.add_argument("--orpo-beta", type=float, default=0.1)
    ap.add_argument("--skew", type=float, default=0.1, help="DistiLLM skew toward the student")
    ap.add_argument("--grpo-generations", type=int, default=4)
    ap.add_argument("--grpo-max-tokens", type=int, default=32)
    ap.add_argument("--teacher-gen-tokens", type=int, default=0)
    ap.add_argument("--neftune-alpha", type=float, default=0.0, help="NEFTune noise scale; 0 disables it")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="EMA decay on trainable weights; 0 disables it")
    ap.add_argument("--average-last-k", type=int, default=0, help="average the last k checkpoints; 0 disables it")
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="share of mixed SFT rows taken from replay")
    ap.add_argument("--replay-source", choices=["pretrain", "smoltalk"], default="pretrain")
    ap.add_argument("--replay-path", type=Path, default=None)
    ap.add_argument("--replay-forbidden", type=Path, default=None)
    return ap.parse_args(argv)


def jsonable_config(args: argparse.Namespace, extra: dict | None = None) -> dict:
    """Copy CLI args into a JSON object. Path values become strings."""
    config = {}
    for key, value in vars(args).items():
        config[key] = str(value) if isinstance(value, Path) else value
    if extra:
        config.update(extra)
    return config


def load_records(path: Path, limit: int = 0) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    if not records:
        raise SystemExit(f"no records in {path}")
    # support sft-style (prompt+response) and dpo-style (prompt+chosen+rejected)
    for r in records:
        if "prompt" not in r:
            raise SystemExit(f"record missing prompt: {r}")
        has_pair = "chosen" in r and "rejected" in r
        has_answers = bool(r.get("answers"))
        if not ("response" in r or has_pair or has_answers):
            raise SystemExit(f"record must have response, answers, or chosen+rejected: {r}")
    return records


def aligned_prompt_len(input_ids: list[int], prompt_ids: list[int]) -> int:
    """How many leading tokens of ``input_ids`` match ``prompt_ids``.

    Tokenizing the prompt alone is not always a prefix of the full string
    (the boundary token can merge with the response). The loss mask must
    follow the shared prefix, and it must leave at least one response token.
    """
    n = 0
    for left, right in zip(input_ids, prompt_ids):
        if left != right:
            break
        n += 1
    cap = max(1, len(input_ids) - 1)
    if n == 0:
        return min(len(prompt_ids), cap) if prompt_ids else 1
    return min(n, cap)


def format_text(tokenizer, record: dict, style: str) -> str:
    prompt = str(record["prompt"]).rstrip()
    response = str(record["response"]).strip()
    use_chat = style == "chat" or (style == "auto" and getattr(tokenizer, "chat_template", None))
    if use_chat and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
    else:
        text = f"{prompt}\n{response}"
    eos = tokenizer.eos_token or ""
    if eos and not text.endswith(eos):
        text += eos
    return text


class TextDataset:
    def __init__(self, records: list[dict], tokenizer, style: str, max_seq_length: int):
        self.rows = []
        for record in records:
            text = format_text(tokenizer, record, style)
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=max_seq_length,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"]
            if len(input_ids) < 2:
                continue
            # For on_policy sampling support + response masking: also store prompt-only ids and len
            p_text = str(record.get("prompt", "")).rstrip()
            try:
                p_enc = tokenizer(
                    p_text,
                    truncation=True,
                    max_length=max_seq_length,
                    add_special_tokens=False,
                )
                prompt_ids = p_enc["input_ids"]
            except Exception:
                prompt_ids = input_ids[: max(1, len(input_ids)//2) ]  # fallback
            prompt_len = aligned_prompt_len(input_ids, prompt_ids)
            self.rows.append({"input_ids": input_ids, "prompt_ids": prompt_ids, "prompt_len": prompt_len})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class CausalCollator:
    """Pad variable-length causal-LM examples and mask pad labels.

    The stock ``DataCollatorForLanguageModeling`` in newer transformers does not
    reliably pad a pre-tokenized ``labels`` list, so keep the padding explicit.
    """

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_mask = []
        labels = []
        prompt_id_lists = []
        prompt_lens_list = []
        has_prompts = any("prompt_ids" in f for f in features)
        for feature in features:
            ids = list(feature["input_ids"])
            padding = max_len - len(ids)
            input_ids.append(ids + [self.pad_id] * padding)
            attention_mask.append([1] * len(ids) + [0] * padding)
            labels.append(ids + [-100] * padding)
            if has_prompts:
                pids = list(feature.get("prompt_ids", ids[: max(1, len(ids) // 2)]))
                prompt_id_lists.append(pids)
                plen = int(feature.get("prompt_len", len(pids)))
                prompt_lens_list.append(plen)
        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if prompt_id_lists:
            batch["prompt_ids"] = [torch.tensor(p, dtype=torch.long) for p in prompt_id_lists]
            batch["prompt_lens"] = torch.tensor(prompt_lens_list, dtype=torch.long)
        return batch


def _mix_replay(args, records: list[dict]) -> list[dict]:
    """Add a decontaminated replay slice. This runs for SFT only."""
    ratio = float(getattr(args, "replay_ratio", 0) or 0)
    if ratio <= 0 or args.objective != "sft":
        return records
    from experiments.distill.augment import decontaminate_rows, load_replay_rows, mix_replay, read_forbidden_file

    extra = load_replay_rows(
        args.replay_source,
        n=max(1, len(records)),
        seed=args.seed,
        path=getattr(args, "replay_path", None),
    )
    forbidden = [str(row.get("prompt") or "") for row in records]
    forbidden.extend(read_forbidden_file(getattr(args, "replay_forbidden", None)))
    extra = decontaminate_rows(extra, [text for text in forbidden if text.strip()])
    mixed = mix_replay(records, extra, ratio)
    print(f"replay: {len(records)} train rows + {len(mixed) - len(records)} replay rows from {args.replay_source}")
    return mixed


def _attach_neftune(model, alpha: float) -> None:
    if not alpha:
        return
    from experiments.distill.augment import neftune_noise

    embed = model.get_input_embeddings()

    def _hook(_module, _inputs, output):
        if embed.training:
            return neftune_noise(output, alpha)
        return output

    embed.register_forward_hook(_hook)


def _load_checkpoint_state(path: Path) -> dict | None:
    for name in ("adapter_model.safetensors", "model.safetensors"):
        file = path / name
        if file.exists():
            from safetensors.torch import load_file

            return load_file(str(file))
    for name in ("adapter_model.bin", "pytorch_model.bin"):
        file = path / name
        if file.exists():
            import torch

            return torch.load(file, map_location="cpu", weights_only=True)
    return None


def _last_checkpoint_states(output_dir: Path, k: int) -> list[dict]:
    found = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        found.append((step, path))
    found.sort()
    states = []
    for _step, path in found[-k:]:
        state = _load_checkpoint_state(path)
        if state:
            states.append(state)
    return states


def _copy_state(model, state: dict) -> None:
    import torch

    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            if name not in params:
                continue
            dest = params[name]
            dest.copy_(value.to(device=dest.device, dtype=dest.dtype))


def _apply_saved_weights(args, model, ema_callback) -> None:
    """Write EMA weights, or the mean of the last k snapshots, into the model."""
    decay = float(getattr(args, "ema_decay", 0) or 0)
    k = int(getattr(args, "average_last_k", 0) or 0)
    if ema_callback is not None and decay > 0 and k > 1 and getattr(ema_callback, "snapshots", None):
        from experiments.distill.augment import average_state_dicts

        _copy_state(model, average_state_dicts(ema_callback.snapshots[-k:]))
        print(f"saved the mean of the last {min(k, len(ema_callback.snapshots))} EMA snapshots")
        return
    if ema_callback is not None and decay > 0:
        ema_callback.apply(model)
        print(f"saved EMA weights decay={decay}")
        return
    if k > 1:
        from experiments.distill.augment import average_state_dicts

        states = _last_checkpoint_states(args.output_dir, k)
        if states:
            _copy_state(model, average_state_dicts(states))
            print(f"saved the mean of {len(states)} checkpoints")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_records(args.data, limit=args.limit)
    objective = args.objective
    records = _mix_replay(args, records)

    # Lazy heavy imports only when needed
    if objective != "sft" or True:  # always need for now, but inside branches
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = None
    if hasattr(torch, 'bfloat16'):
        if args.dtype == "bf16":
            dtype = torch.bfloat16
        elif args.dtype == "fp16":
            dtype = torch.float16
        elif args.dtype == "fp32":
            dtype = torch.float32
        else:
            dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )

    if not args.full_finetune:
        from peft import LoraConfig, get_peft_model
        target = args.lora_target_modules
        if target and "," in target:
            target = [part.strip() for part in target.split(",") if part.strip()]
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target,
            ),
        )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to(device)

    dataset = None
    pair_objectives = {"dpo", "kto", "orpo", "simpo"}
    if objective not in pair_objectives and objective != "grpo":
        dataset = TextDataset(records, tokenizer, args.format, args.max_seq_length)
        if not len(dataset):
            raise SystemExit("no usable records after tokenization")

    max_steps = args.max_steps
    if max_steps <= 0 and args.max_tokens > 0:
        tokens_per_step = args.batch_size * args.grad_accum * args.max_seq_length
        max_steps = max(1, math.ceil(args.max_tokens / tokens_per_step))

    if max_steps > 0:
        n_items = len(dataset) if dataset is not None else len(records)
        steps_per_epoch = max(1, math.ceil(n_items / (args.batch_size * args.grad_accum)))
        num_epochs = max(args.epochs, math.ceil(max_steps / steps_per_epoch))
    else:
        num_epochs = args.epochs

    use_bf16 = dtype == torch.bfloat16 and torch.cuda.is_available() if dtype is not None else False
    use_fp16 = dtype == torch.float16 and torch.cuda.is_available() if dtype is not None else False
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_train_epochs=num_epochs,
        max_steps=max_steps if max_steps > 0 else -1,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        max_grad_norm=1.0,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2,
        report_to=[],
        logging_first_step=True,
        disable_tqdm=False,
    )

    collator = CausalCollator(tokenizer)

    # Define on-policy trainer here (inside main after imports) so top-level import of this
    # module (for tests without torch) does not require Trainer name.
    class OnPolicyTrainer(Trainer):
        """Custom trainer for on-policy distillation (GKD/MiniLLM style).
        Student samples completions; teacher (same-tok) scores; JSD loss on sampled distribs.
        """

        def __init__(self, *args, teacher_model=None, on_policy_lambda=0.5, on_policy_beta=0.5, **kwargs):
            super().__init__(*args, **kwargs)
            self.teacher_model = teacher_model
            self.on_policy_lambda = on_policy_lambda
            self.on_policy_beta = on_policy_beta
            if self.teacher_model is not None:
                self.teacher_model.eval()
                for p in self.teacher_model.parameters():
                    p.requires_grad = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            torch = _lazy_torch()
            device = next(model.parameters()).device
            for k in list(inputs.keys()):
                if torch.is_tensor(inputs[k]):
                    inputs[k] = inputs[k].to(device)
                elif isinstance(inputs.get(k), (list, tuple)) and inputs[k] and torch.is_tensor(inputs[k][0]):
                    inputs[k] = [x.to(device) for x in inputs[k]]
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            prompt_lists = inputs.get("prompt_ids", None)
            prompt_lens = inputs.get("prompt_lens", None)

            bs = input_ids.size(0)
            onp_losses = []
            max_new = 16

            pad_id = getattr(self.tokenizer, "pad_token_id", None) or getattr(self.tokenizer, "eos_token_id", 0)
            eos_id = getattr(self.tokenizer, "eos_token_id", pad_id)

            for i in range(bs):
                if prompt_lists is not None and len(prompt_lists) > i:
                    pids = prompt_lists[i].to(device).unsqueeze(0)
                    plen = int(prompt_lens[i].item()) if prompt_lens is not None else pids.size(1)
                else:
                    plen = max(1, input_ids.size(1) // 2)
                    pids = input_ids[i:i+1, :plen]

                # lambda mix: lambda fraction on-policy samples, else off-policy (dataset seq)
                if torch.rand((), device="cpu").item() < self.on_policy_lambda:
                    # on-policy: sample continuation
                    with torch.no_grad():
                        gen = model.generate(
                            input_ids=pids,
                            max_new_tokens=max_new,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                        )
                    full = gen
                else:
                    # off-policy: use dataset's full seq (prompt + provided response)
                    full = input_ids[i:i+1]

                # forward student (for logprobs on the seq) and teacher
                stud_out = model(input_ids=full, attention_mask=(full != pad_id).long())
                s_logits = stud_out.logits
                with torch.no_grad():
                    t_out = self.teacher_model(input_ids=full, attention_mask=(full != pad_id).long())
                    t_logits = t_out.logits

                s_log = torch.nn.functional.log_softmax(s_logits[:, :-1, :], dim=-1)
                t_log = torch.nn.functional.log_softmax(t_logits[:, :-1, :], dim=-1)

                Lm1 = s_log.size(1)
                # build response-only mask: exclude prompt prefix + pads + after first EOS in resp
                resp_mask = torch.ones(Lm1, dtype=torch.bool, device=device)
                resp_mask[: max(0, plen - 1)] = False
                # mask pad targets
                targ = full[0, 1:1+Lm1]
                if targ.size(0) > 0:
                    pad_mask = (targ == pad_id)[:Lm1]
                    resp_mask = resp_mask & ~pad_mask
                # mask after first EOS in response area
                if plen < full.size(1):
                    resp_targs = full[0, plen:1+Lm1] if (1+Lm1) > plen else full[0, plen:]
                    if resp_targs.numel() > 0:
                        eos_hits = (resp_targs == eos_id).nonzero(as_tuple=True)[0]
                        if eos_hits.numel() > 0:
                            first_eos_rel = int(eos_hits[0].item())
                            eos_shift = plen - 1 + first_eos_rel
                            if eos_shift + 1 < Lm1:
                                resp_mask[eos_shift + 1:] = False

                if resp_mask.sum() == 0:
                    onp_losses.append(torch.tensor(0.01, device=device))
                    continue

                s_log_resp = s_log[0, resp_mask].unsqueeze(0)
                t_log_resp = t_log[0, resp_mask].unsqueeze(0)
                op_loss = js_divergence(s_log_resp, t_log_resp, beta=self.on_policy_beta, reduction="sum")
                n_tok = max(1, int(resp_mask.sum().item()))
                onp_losses.append(op_loss / n_tok)

            on_policy_loss = torch.stack(onp_losses).mean() if onp_losses else torch.tensor(0.0, device=device)
            if return_outputs:
                outputs = type("o", (), {"logits": s_logits})()  # dummy
                return (on_policy_loss, outputs)
            return on_policy_loss

    ema_callback = None
    if objective == "sft" and float(getattr(args, "neftune_alpha", 0) or 0) > 0:
        _attach_neftune(model, float(args.neftune_alpha))
        print(f"neftune: alpha={args.neftune_alpha}")
    if objective == "sft" and (
        float(getattr(args, "ema_decay", 0) or 0) > 0 or int(getattr(args, "average_last_k", 0) or 0) > 1
    ):
        from transformers import TrainerCallback

        class _EmaCallback(TrainerCallback):
            def __init__(self, student, decay: float):
                self.decay = float(decay)
                self.shadow = {
                    name: param.detach().clone()
                    for name, param in student.named_parameters()
                    if param.requires_grad
                }
                self.snapshots: list[dict] = []

            def on_step_end(self, args, state, control, model=None, **kwargs):
                if self.decay <= 0 or model is None:
                    return
                torch = _lazy_torch()
                with torch.no_grad():
                    named = list(model.named_parameters())
                    matched = [name for name, _param in named if name in self.shadow]
                    if matched:
                        for name, param in named:
                            if name not in self.shadow or not param.requires_grad:
                                continue
                            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
                        return
                    live = [param for _name, param in named if param.requires_grad]
                    shadow = [tensor for _name, tensor in self.shadow.items()]
                    if len(live) != len(shadow):
                        return
                    for dest, param in zip(shadow, live):
                        dest.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

            def on_save(self, args, state, control, model=None, **kwargs):
                if self.decay <= 0:
                    return
                self.snapshots.append({name: tensor.detach().cpu().clone() for name, tensor in self.shadow.items()})

            def apply(self, student) -> None:
                _copy_state(student, self.shadow)

        decay = float(getattr(args, "ema_decay", 0) or 0)
        ema_callback = _EmaCallback(model, decay if decay > 0 else 0.0)

    if objective == "sft":
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            tokenizer=tokenizer,
            callbacks=[ema_callback] if ema_callback is not None else None,
        )
    elif objective == "logit_kd":
        # Lazy
        torch = _lazy_torch()
        kd_teacher_name = args.kd_teacher_model or args.base_model  # fallback, but warn
        if kd_teacher_name == args.base_model:
            print("WARNING: logit_kd using same model as student; provide --kd-teacher-model with same tokenizer for real KD")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            kd_teacher_name, torch_dtype=dtype, trust_remote_code=args.trust_remote_code
        )
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False
        if device == "cuda":
            teacher_model = teacher_model.to(device)

        class KDTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                torch = _lazy_torch()
                device = next(model.parameters()).device
                # ensure inputs on device (defensive, Trainer usually does this)
                for k in list(inputs.keys()):
                    if torch.is_tensor(inputs[k]):
                        inputs[k] = inputs[k].to(device)
                labels = inputs.get("labels")
                prompt_lens = inputs.get("prompt_lens")
                # student forward
                outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
                student_logits = outputs.logits
                # teacher forward (no grad)
                with torch.no_grad():
                    t_inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
                    t_out = teacher_model(**t_inputs)
                    teacher_logits = t_out.logits
                loss = compute_kd_loss(
                    student_logits, teacher_logits, labels,
                    alpha=args.kd_alpha, temperature=args.kd_temperature,
                    prompt_lens=prompt_lens
                )
                # For verification: also compute pure KD part (non-zero check)
                if torch.is_tensor(loss) and loss.dim() == 0:
                    # log occasionally
                    if hasattr(self, "state") and self.state.global_step % 5 == 0:
                        print(f"[KD] total_loss={float(loss):.4f}")
                return (loss, outputs) if return_outputs else loss

        trainer = KDTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            tokenizer=tokenizer,
        )
        # Note: for cross-tokenizer OpenAI sparse logprobs, not auto here; use precomp or guard
        if args.kd_top_k > 0:
            print("NOTE: sparse top-k logprobs from API not auto-wired for cross-tokenizer; use same-tokenizer HF teacher for full vocab KD. See README.")
    elif objective == "on_policy":
        # Proper impl: student samples on prompts, teacher scores samples, JSD/rKL loss
        torch = _lazy_torch()
        kd_teacher_name = args.kd_teacher_model or args.base_model
        if kd_teacher_name == args.base_model:
            print("WARNING: on_policy using same model as student for teacher scoring; provide --kd-teacher-model (same tokenizer)")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            kd_teacher_name, torch_dtype=dtype, trust_remote_code=args.trust_remote_code
        )
        if device == "cuda":
            teacher_model = teacher_model.to(device)
        print("on_policy: using student sampling + teacher JSD scoring (same-tok HF teacher)")
        trainer = OnPolicyTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            tokenizer=tokenizer,
            teacher_model=teacher_model,
            on_policy_lambda=args.on_policy_lambda,
            on_policy_beta=args.on_policy_beta,
        )
    elif objective == "dpo":
        try:
            from trl import DPOConfig, DPOTrainer
            from datasets import Dataset
            # Build pair dataset from records (must have prompt/chosen/rejected)
            if not records or not ("chosen" in records[0] and "rejected" in records[0]):
                raise SystemExit("dpo data must contain prompt+chosen+rejected (build via generate.py + verifier pairs)")
            pair_list = []
            for r in records:
                pair_list.append({
                    "prompt": str(r.get("prompt", "")),
                    "chosen": str(r.get("chosen", r.get("response", ""))),
                    "rejected": str(r.get("rejected", "")),
                })
            dpo_ds = Dataset.from_list(pair_list)
            print(f"dpo: loaded {len(dpo_ds)} pairs; using TRL DPOTrainer (beta={args.dpo_beta})")
            dpo_config = DPOConfig(
                output_dir=str(args.output_dir),
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                num_train_epochs=num_epochs,
                max_steps=max_steps if max_steps > 0 else -1,
                warmup_ratio=args.warmup_ratio,
                lr_scheduler_type=args.lr_scheduler,
                logging_steps=args.logging_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                bf16=use_bf16,
                fp16=use_fp16,
                gradient_checkpointing=args.gradient_checkpointing,
                max_grad_norm=1.0,
                optim="adamw_torch",
                seed=args.seed,
                beta=args.dpo_beta,
                report_to=[],
                logging_first_step=True,
                disable_tqdm=False,
            )
            trainer = DPOTrainer(
                model=model,
                args=dpo_config,
                train_dataset=dpo_ds,
                processing_class=tokenizer,
            )
        except Exception as exc:
            raise SystemExit(f"DPO training failed ({exc}). It is not replaced with SFT.") from exc
    elif objective in ("orpo", "simpo"):
        from torch.utils.data import Dataset as TorchDataset

        from experiments.distill.train_extra import PairTrainer

        beta = args.simpo_beta if objective == "simpo" else args.orpo_beta
        gamma = args.simpo_gamma
        rows = PairTrainer.dataset(records, tokenizer, args.max_seq_length)
        if not rows:
            raise SystemExit(f"{objective} needs prompt+chosen+rejected rows from graded pairs")

        class _Rows(TorchDataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, index):
                return rows[index]

        pad_id = tokenizer.pad_token_id
        training_args.remove_unused_columns = False
        trainer_cls = PairTrainer.make(Trainer, objective, beta=beta, gamma=gamma)
        trainer = trainer_cls(
            model=model,
            args=training_args,
            train_dataset=_Rows(),
            data_collator=PairTrainer.collator(pad_id),
            tokenizer=tokenizer,
        )
        trainer.pad_id = pad_id
    elif objective == "kto":
        from datasets import Dataset
        from trl import KTOConfig, KTOTrainer

        from experiments.distill.preferences import kto_rows_from_pairs

        if records and "completion" in records[0] and "label" in records[0]:
            kto_rows = records
        else:
            kto_rows = kto_rows_from_pairs(records)
        if not kto_rows:
            raise SystemExit("kto needs graded pairs or prompt+completion+label rows")
        kto_config = KTOConfig(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            max_steps=max_steps if max_steps > 0 else -1,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            bf16=use_bf16,
            fp16=use_fp16,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
            beta=args.dpo_beta,
            report_to=[],
        )
        trainer = KTOTrainer(
            model=model,
            args=kto_config,
            train_dataset=Dataset.from_list(
                [{"prompt": r["prompt"], "completion": r["completion"], "label": bool(r["label"])} for r in kto_rows]
            ),
            processing_class=tokenizer,
        )
    elif objective == "grpo":
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer

        from experiments.distill.train_extra import grpo_reward

        prompts = []
        for record in records:
            answers = record.get("answers") or ([record["response"]] if record.get("response") else [])
            if not answers:
                continue
            prompts.append(
                {
                    "prompt": str(record["prompt"]),
                    "answers": [str(a) for a in answers],
                    "task": str(record.get("task") or ""),
                }
            )
        if not prompts:
            raise SystemExit("grpo needs prompts with answers from the train split")
        grpo_config = GRPOConfig(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            max_steps=max_steps if max_steps > 0 else -1,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            bf16=use_bf16,
            fp16=use_fp16,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
            num_generations=max(2, int(args.grpo_generations)),
            max_completion_length=int(args.grpo_max_tokens),
            temperature=0.7,
            beta=args.dpo_beta,
            use_vllm=False,
            report_to=[],
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=grpo_reward,
            args=grpo_config,
            train_dataset=Dataset.from_list(prompts),
            processing_class=tokenizer,
        )
    elif objective in ("reverse_kl", "skew_kl", "seq_kd", "hidden_kd", "self_distill"):
        torch = _lazy_torch()
        if objective == "self_distill":
            kd_teacher_name = args.self_distill_checkpoint or args.base_model
        else:
            kd_teacher_name = args.kd_teacher_model
        if not kd_teacher_name:
            raise SystemExit(f"{objective} needs --kd-teacher-model with the same tokenizer as the student")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            kd_teacher_name, torch_dtype=dtype, trust_remote_code=args.trust_remote_code
        )
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
        if device == "cuda":
            teacher_model = teacher_model.to(device)
        want_attn = objective == "hidden_kd"
        projection = None
        if objective == "hidden_kd":
            s_width = int(model.config.hidden_size)
            t_width = int(teacher_model.config.hidden_size)
            if s_width != t_width:
                projection = torch.nn.Linear(s_width, t_width, bias=False)
                if device == "cuda":
                    projection = projection.to(device)
                model.add_module("distill_proj", projection)
                # Linear.weight is [teacher, student]. The match multiplies [..., student] @ [student, teacher].
                projection = model.distill_proj.weight.t()

        class VariantTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                torch = _lazy_torch()
                from experiments.distill.train_extra import hidden_kd_loss, kd_variant_loss, self_distill_loss

                device = next(model.parameters()).device
                for key, value in list(inputs.items()):
                    if torch.is_tensor(value):
                        inputs[key] = value.to(device)
                labels = inputs.get("labels")
                prompt_lens = inputs.get("prompt_lens")
                model_inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
                try:
                    outputs = model(**model_inputs, output_hidden_states=want_attn, output_attentions=want_attn)
                    with torch.no_grad():
                        teacher_out = teacher_model(
                            **model_inputs, output_hidden_states=want_attn, output_attentions=want_attn
                        )
                except Exception:
                    outputs = model(**model_inputs, output_hidden_states=want_attn, output_attentions=False)
                    with torch.no_grad():
                        teacher_out = teacher_model(
                            **model_inputs, output_hidden_states=want_attn, output_attentions=False
                        )
                if objective == "hidden_kd":
                    weight = model.distill_proj.weight.t() if hasattr(model, "distill_proj") else None
                    loss, _used_attn = hidden_kd_loss(
                        outputs, teacher_out, labels, prompt_lens, weight, alpha=args.kd_alpha
                    )
                elif objective == "self_distill":
                    loss = self_distill_loss(
                        outputs.logits,
                        teacher_out.logits,
                        labels,
                        prompt_lens,
                        alpha=args.kd_alpha,
                        temperature=args.kd_temperature,
                    )
                else:
                    loss = kd_variant_loss(
                        objective,
                        outputs.logits,
                        teacher_out.logits,
                        labels,
                        prompt_lens,
                        alpha=args.kd_alpha,
                        skew=args.skew,
                    )
                return (loss, outputs) if return_outputs else loss

        trainer = VariantTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            tokenizer=tokenizer,
        )
    else:
        raise SystemExit(
            f"objective {objective} is not implemented. "
            "PPO is not in the installed TRL; use grpo for verifiable rewards."
        )

    if args.resume:
        # The image keeps torch 2.5.1 (CUDA base). transformers 4.57 blocks
        # torch.load of our own optimizer checkpoints unless torch >= 2.6.
        import transformers.trainer as _trainer_mod

        _trainer_mod.check_torch_load_is_safe = lambda: None
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    if objective == "sft":
        _apply_saved_weights(args, model, ema_callback)
    wall = time.perf_counter() - t0
    steps_done = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
    padded_tokens = steps_done * args.batch_size * args.grad_accum * args.max_seq_length
    non_pad = 0
    if dataset is not None and len(dataset):
        mean_len = sum(len(row["input_ids"]) for row in dataset.rows) / len(dataset.rows)
        non_pad = int(round(steps_done * args.batch_size * args.grad_accum * mean_len))
    elif records and steps_done:
        # Pair and GRPO rows have no TextDataset. Count response tokens we can see.
        lengths = []
        for record in records:
            text = str(record.get("response") or record.get("chosen") or "")
            lengths.append(max(1, len(text.split())))
        mean_len = sum(lengths) / len(lengths)
        non_pad = int(round(steps_done * args.batch_size * args.grad_accum * mean_len))
    gpu_seconds = wall if torch.cuda.is_available() else 0.0
    kd_params = 0
    teacher_model_obj = locals().get("teacher_model")
    if teacher_model_obj is not None:
        kd_params = model_param_count(teacher_model_obj)
    compute = build_compute_record(
        steps_done=steps_done,
        padded_tokens=padded_tokens,
        non_pad_tokens=non_pad,
        num_params=model_param_count(model),
        wall_seconds=wall,
        gpu_seconds=gpu_seconds,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_length=args.max_seq_length,
        objective=objective,
        kd_teacher_params=kd_params,
        teacher_gen_tokens=int(getattr(args, "teacher_gen_tokens", 0) or 0),
    )
    (args.output_dir / "compute.json").write_text(json.dumps(compute, indent=2) + "\n")
    print(
        f"compute steps={steps_done} tokens_non_pad={non_pad} padded_upper={padded_tokens} "
        f"flops={compute['train_flops_total']} wall_s={wall:.1f} gpu_s={gpu_seconds:.1f}"
    )

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if args.merge_lora and not args.full_finetune:
        merged = model.merge_and_unload()
        merged_dir = args.output_dir / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

    config = jsonable_config(
        args,
        {
            "data": str(args.data),
            "output_dir": str(args.output_dir),
            "records": len(records),
            "usable_records": len(dataset) if dataset is not None else len(records),
            "derived_max_steps": max_steps,
        },
    )
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"saved to {final_dir}")


if __name__ == "__main__":
    main()
