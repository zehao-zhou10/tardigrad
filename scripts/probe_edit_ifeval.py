#!/usr/bin/env python3
"""Small-n IFEval proxy scores for base SmolLM2-135M via the edit harness."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.distill.edit_factor import score_examples
from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.data import IFEVAL_PROXY, SkillExample


def proxy_val_examples(n: int) -> list[SkillExample]:
    rows: list[SkillExample] = []
    for spec in IFEVAL_PROXY[:n]:
        rows.append(
            SkillExample(
                skill="ifeval",
                split="val",
                prompt=spec["prompt"],
                answer=spec["answer"],
                corrupted=spec["bad"],
                checker="ifeval",
                meta=dict(spec),
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=24)
    parser.add_argument("--chat-template", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    ledger = PassLedger(max_seq_length=128)
    examples = proxy_val_examples(args.n)
    scores = score_examples(
        model,
        tok,
        examples,
        ledger,
        args.max_new,
        use_chat_template=bool(args.chat_template),
    )
    vals = scores["ifeval"]
    mean = sum(vals) / len(vals) if vals else 0.0
    print(f"model={args.model} chat_template={args.chat_template} n={len(vals)} ifeval_mean={mean:.3f}")


if __name__ == "__main__":
    main()
