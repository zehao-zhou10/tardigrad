#!/usr/bin/env python3
"""Bits-per-byte on held-out text, via llama.cpp's llama-perplexity.

Loss per token is not comparable across tokenisers; bits per UTF-8 byte is.
Use the same held-out text for every checkpoint and the number means something.

    # llama-perplexity must be on PATH (or pass --llama-perplexity)
    python scripts/eval_bpb.py \
        --gguf dist/tardigrad-f16.gguf \
        --text data/raw/val/val-00000.txt \
        --tokenizer data/tokenizer

If sentencepiece is not available, pass --bytes-per-token directly.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tardigrad.eval import bits_per_byte, parse_perplexity  # noqa: E402


def bytes_per_token(text: str, tokenizer: Path) -> float:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise SystemExit(
            "sentencepiece is not installed; pass --bytes-per-token instead"
        ) from exc
    model_file = tokenizer / "tokenizer.model" if tokenizer.is_dir() else tokenizer
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    tokens = len(sp.encode(text))
    if tokens == 0:
        raise SystemExit("tokenizer produced zero tokens")
    return len(text.encode("utf-8")) / tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--text", required=True, help="held-out plain-text file")
    ap.add_argument("--tokenizer", default=Path("data/tokenizer"))
    ap.add_argument("--bytes-per-token", type=float, default=None)
    ap.add_argument("--llama-perplexity", default="llama-perplexity")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    text = Path(args.text).read_text(encoding="utf-8")
    bpt = args.bytes_per_token or bytes_per_token(text, Path(args.tokenizer))

    cmd = [
        args.llama_perplexity,
        "-m",
        args.gguf,
        "-f",
        args.text,
        "-c",
        str(args.ctx),
        "-ngl",
        str(args.ngl),
    ]
    print(" ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"{args.llama_perplexity} not found; build llama.cpp or pass "
            "--llama-perplexity /path/to/llama-perplexity"
        ) from exc
    output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        print(output, file=sys.stderr)
        raise SystemExit(f"llama-perplexity exited {proc.returncode}")

    ppl = parse_perplexity(output)
    bpb = bits_per_byte(ppl, bpt)
    result = {
        "gguf": args.gguf,
        "text": args.text,
        "perplexity": ppl,
        "bytes_per_token": bpt,
        "bits_per_byte": bpb,
        "ctx": args.ctx,
    }
    print(
        f"PPL {ppl:.4f}  bytes/token {bpt:.3f}  "
        f"bits/token {math.log2(ppl):.3f}  bpb {bpb:.4f}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
