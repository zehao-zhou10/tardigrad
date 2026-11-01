#!/usr/bin/env python3
"""Convert a litgpt pretrain checkpoint into a GGUF file llama.cpp can serve.

Chain (all steps are litgpt + llama.cpp, nothing bespoke except the wiring):

    out/step-XXXX/lit_model.pth
      -> litgpt convert_from_litgpt        (litgpt -> HF state dict)
      -> LlamaForCausalLM.save_pretrained  (HF state dict -> safetensors + config)
      -> convert_hf_to_gguf.py             (HF -> GGUF)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def build_hf_config(model_config: dict) -> dict:
    """Derive an HF LlamaConfig from litgpt's model_config.yaml."""
    hf = dict(model_config.get("hf_config") or {})
    vocab = model_config.get("padded_vocab_size") or model_config["vocab_size"]
    hf.update(
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": model_config["n_embd"],
            "intermediate_size": model_config["intermediate_size"],
            "num_hidden_layers": model_config["n_layer"],
            "num_attention_heads": model_config["n_head"],
            "num_key_value_heads": model_config["n_query_groups"],
            "vocab_size": vocab,
            "max_position_embeddings": model_config["block_size"],
            "rms_norm_eps": model_config.get("norm_eps", 1e-5),
            "rope_theta": model_config.get("rope_base", 10000.0),
            "hidden_act": "silu",
            "tie_word_embeddings": bool(model_config.get("tie_embeddings", True)),
            "torch_dtype": "bfloat16",
        }
    )
    return hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="litgpt checkpoint dir (contains lit_model.pth)")
    ap.add_argument("--out", default="dist/tardigrad-f16.gguf")
    ap.add_argument(
        "--llama-cpp",
        default="llama.cpp",
        help="path to a llama.cpp checkout (needs convert_hf_to_gguf.py)",
    )
    ap.add_argument("--outtype", default="f16", choices=["f16", "bf16", "q8_0"])
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not (ckpt / "lit_model.pth").exists():
        sys.exit(f"{ckpt}/lit_model.pth not found")

    model_config = yaml.safe_load((ckpt / "model_config.yaml").read_text())
    hf_config = build_hf_config(model_config)
    print(f"arch: d={hf_config['hidden_size']} L={hf_config['num_hidden_layers']} "
          f"heads={hf_config['num_attention_heads']}/{hf_config['num_key_value_heads']} "
          f"vocab={hf_config['vocab_size']}")

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 1. litgpt -> HF state dict
        subprocess.run(
            ["litgpt", "convert_from_litgpt", str(ckpt), str(tmp / "lit")],
            check=True,
        )
        state = torch.load(tmp / "lit" / "model.pth", map_location="cpu", weights_only=True)
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]

        # 2. HF state dict -> safetensors + config.json
        model = LlamaForCausalLM(LlamaConfig(**{k: v for k, v in hf_config.items() if k != "torch_dtype"}))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"warning: missing={len(missing)} unexpected={len(unexpected)}")
            for k in missing[:5]:
                print(f"  missing {k}")
            for k in unexpected[:5]:
                print(f"  unexpected {k}")

        hf_dir = tmp / "hf"
        model = model.to(torch.bfloat16)
        model.save_pretrained(hf_dir, safe_serialization=True)

        for name in ("tokenizer.model", "tokenizer_config.json", "tokenizer.json"):
            src = ckpt / name
            if src.exists():
                shutil.copy(src, hf_dir / name)

        # 3. HF -> GGUF
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(args.llama_cpp) / "convert_hf_to_gguf.py"),
                str(hf_dir),
                "--outfile",
                str(out.resolve()),
                "--outtype",
                args.outtype,
            ],
            check=True,
        )

    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
