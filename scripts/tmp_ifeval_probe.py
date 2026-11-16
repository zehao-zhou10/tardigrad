#!/usr/bin/env python3
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tardigrad.edit.data import IFEVAL_PROXY, passes_ifeval
from tardigrad.edit.directions import generate_text
from tardigrad.edit.accounting import PassLedger


def ifeval_acc(model, tok, use_chat, max_new=32, n=8):
    ledger = PassLedger(max_seq_length=128)
    specs = list(IFEVAL_PROXY)[:n]
    hits = 0
    samples = []
    for spec in specs:
        prompt = spec["prompt"]
        if use_chat and getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": spec["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        text = generate_text(model, tok, prompt, max_new=max_new, ledger=ledger)
        ok = passes_ifeval(text, spec)
        hits += int(ok)
        samples.append((spec["check"], ok, text[:100].replace("\n", " ")))
    return hits / len(specs), samples


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    for name in ["HuggingFaceTB/SmolLM2-135M"]:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        model.eval()
        raw_acc, raw_s = ifeval_acc(model, tok, False)
        chat_acc, chat_s = ifeval_acc(model, tok, True)
        print(f"\n=== {name} device={device} ===", flush=True)
        print(f"raw ifeval acc={raw_acc:.3f} chat ifeval acc={chat_acc:.3f}", flush=True)
        print("raw samples:", raw_s, flush=True)
        print("chat samples:", chat_s, flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
