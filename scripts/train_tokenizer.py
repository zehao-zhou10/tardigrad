#!/usr/bin/env python3
"""Train the SentencePiece tokenizer.

SentencePiece (not a byte-level BPE from `tokenizers`) because litgpt's Tokenizer
wraps SentencePieceProcessor, and because an SPM vocabulary with byte_fallback is
what llama.cpp expects for the `llama` architecture.

At 100M parameters the vocab is a real share of the budget: 32000 x 768 ~= 24.6M,
about a quarter of the model. Do not grow this without checking the budget.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import sentencepiece as spm

CONTROL_TOKENS = ["<|user|>", "<|assistant|>", "<|context|>", "<|end|>"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/train/*.txt")
    ap.add_argument("--out-dir", default="data/tokenizer")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--sample-bytes", type=int, default=2_000_000_000)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(args.input))
    if not files:
        raise SystemExit(f"no files matched {args.input!r}")
    print(f"training on {len(files)} file(s)")
    corpus = ",".join(files)

    spm.SentencePieceTrainer.train(
        input=corpus,
        input_sentence_size=0,
        model_prefix=str(out / "tokenizer"),
        vocab_size=args.vocab_size,
        model_type="bpe",
        byte_fallback=True,
        character_coverage=0.9995,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        normalization_rule_name="nmt_nfkc",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        pad_piece="<pad>",
        pad_id=3,
        user_defined_symbols=CONTROL_TOKENS,
        num_threads=8,
    )

    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": True,
                "add_eos_token": False,
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
                "model_max_length": 2048,
                "tokenizer_class": "LlamaTokenizer",
            },
            indent=2,
        )
    )

    sp = spm.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))
    probe = "<|user|>hello world<|end|>"
    print(f"vocab: {sp.get_piece_size()}")
    print(f"probe ids: {sp.encode(probe, out_type=int)}")
    print(f"roundtrip: {sp.decode(sp.encode(probe, out_type=int))!r}")


if __name__ == "__main__":
    main()
