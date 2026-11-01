#!/usr/bin/env python3
"""Convert a HuggingFace checkpoint into GGUF for llama.cpp.

This replaces the old litgpt-checkpoint exporter.  The checkpoint must be a
normal HF directory containing ``config.json`` and tokenizer files.  If you
trained with LoRA, merge the adapter first (``train.py --merge-lora``).

Example::

    python scripts/export_gguf.py runs/teacher-sft/merged \
        --out dist/tardigrad-sft-f16.gguf \
        --llama-cpp .build/llama.cpp
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="HF checkpoint directory")
    ap.add_argument("--out", type=Path, default=Path("dist/tardigrad-f16.gguf"))
    ap.add_argument("--llama-cpp", type=Path, default=Path(".build/llama.cpp"))
    ap.add_argument("--outtype", default="f16", choices=["f16", "bf16", "q8_0"])
    args = ap.parse_args()

    ckpt = args.checkpoint
    if not (ckpt / "config.json").exists():
        sys.exit(f"{ckpt}/config.json not found; pass a merged HF checkpoint")
    if not any((ckpt / name).exists() for name in ("tokenizer.model", "tokenizer.json", "vocab.json")):
        sys.exit(f"{ckpt} does not look like a tokenizer directory")
    converter = args.llama_cpp / "convert_hf_to_gguf.py"
    if not converter.exists():
        sys.exit(f"{converter} not found; clone llama.cpp or pass --llama-cpp")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(converter),
            str(ckpt),
            "--outfile",
            str(args.out),
            "--outtype",
            args.outtype,
        ],
        check=True,
    )
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
