#!/usr/bin/env python3
"""Train a small student on distillation data.

This deliberately uses plain ``transformers.Trainer`` + PEFT rather than a
large training framework.  The point of the screen is to compare data and
objectives, not to hide them behind a trainer.

Examples
--------
LoRA SFT from a teacher JSONL::

    python -m experiments.distill.train \
        --base-model HuggingFaceTB/SmolLM2-135M \
        --data experiments/distill/data/qwen-sft.jsonl \
        --output-dir runs/teacher-sft \
        --max-tokens 5000000 --merge-lora

Full fine-tune::

    python -m experiments.distill.train ... --full-finetune --lr 1e-5
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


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
    return ap.parse_args(argv)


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
    if not all("prompt" in record and "response" in record for record in records):
        raise SystemExit(f"{path} must contain prompt and response fields")
    return records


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
            self.rows.append({"input_ids": input_ids})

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
        for feature in features:
            ids = list(feature["input_ids"])
            padding = max_len - len(ids)
            input_ids.append(ids + [self.pad_id] * padding)
            attention_mask.append([1] * len(ids) + [0] * padding)
            labels.append(ids + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    records = load_records(args.data, limit=args.limit)

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=args.trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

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

    dataset = TextDataset(records, tokenizer, args.format, args.max_seq_length)
    if not len(dataset):
        raise SystemExit("no usable records after tokenization")

    max_steps = args.max_steps
    if max_steps <= 0 and args.max_tokens > 0:
        tokens_per_step = args.batch_size * args.grad_accum * args.max_seq_length
        max_steps = max(1, math.ceil(args.max_tokens / tokens_per_step))

    # A token budget can exceed one pass over a small screen corpus.  Repeat the
    # corpus rather than silently stopping at the end of the first epoch.
    if max_steps > 0:
        steps_per_epoch = max(1, math.ceil(len(dataset) / (args.batch_size * args.grad_accum)))
        num_epochs = max(args.epochs, math.ceil(max_steps / steps_per_epoch))
    else:
        num_epochs = args.epochs

    use_bf16 = dtype == torch.bfloat16 and torch.cuda.is_available()
    use_fp16 = dtype == torch.float16 and torch.cuda.is_available()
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
        lr_scheduler_type="cosine",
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
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if args.merge_lora and not args.full_finetune:
        merged = model.merge_and_unload()
        merged_dir = args.output_dir / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

    config = vars(args).copy()
    config["data"] = str(args.data)
    config["output_dir"] = str(args.output_dir)
    config["records"] = len(records)
    config["usable_records"] = len(dataset)
    config["derived_max_steps"] = max_steps
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"saved to {final_dir}")


if __name__ == "__main__":
    main()
