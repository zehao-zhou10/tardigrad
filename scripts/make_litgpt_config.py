#!/usr/bin/env python3
"""Inject a concrete `model_config` into the litgpt pretrain YAML.

litgpt's CLI takes either `model_name` (a registry entry) or a full
`model_config` dict, but not a name plus overrides. Rather than hand-write every
field (head_size, padded_vocab_size, and the dependent ones), we start from a
known Llama registry entry, override only the size knobs, and let litgpt's own
``__post_init__`` recompute the rest.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import yaml

# TardiGrad-100m: 768 x 12 layers, GQA 12/4, ffn 2048, tied embeddings, 32k vocab.
SIZE = dict(
    n_layer=12,
    n_head=12,
    n_embd=768,
    n_query_groups=4,
    intermediate_size=2048,
    vocab_size=32000,
    block_size=2048,
    head_size=None,
    padded_vocab_size=None,
)

HF_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 768,
    "intermediate_size": 2048,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "num_key_value_heads": 4,
    "vocab_size": 32000,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": True,
}


def build(base_name: str):
    try:
        from litgpt import Config
    except ImportError:
        sys.exit(
            "litgpt is not installed. Run this inside the training container: "
            "scripts/run_gpu.sh python scripts/make_litgpt_config.py"
        )

    base = Config.from_name(base_name)
    cfg = dataclasses.replace(
        base, name="tardigrad-100m", hf_config=HF_CONFIG, **SIZE
    )
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default="configs/litgpt/tardigrad-100m.yaml")
    ap.add_argument("--out", default="configs/generated/tardigrad-100m.yaml")
    ap.add_argument("--registry-model", default="tiny-llama-1.1b")
    args = ap.parse_args()

    cfg = build(args.registry_model)
    model_config = {k: v for k, v in dataclasses.asdict(cfg).items() if not k.startswith("_")}

    raw = yaml.safe_load(Path(args.base_config).read_text())
    raw["model_config"] = model_config
    # litgpt rejects model_name: null; the key must be absent when model_config is used.
    raw.pop("model_name", None)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False, default_flow_style=False))

    n = (
        cfg.n_layer
        * (
            cfg.n_embd * (cfg.n_head + 2 * cfg.n_query_groups) * cfg.head_size
            + cfg.n_head * cfg.head_size * cfg.n_embd
            + 3 * cfg.n_embd * cfg.intermediate_size
        )
    )
    print(f"wrote {out}")
    print(f"layers only: {n/1e6:.1f}M   + tied embeddings: {cfg.padded_vocab_size*cfg.n_embd/1e6:.1f}M")


if __name__ == "__main__":
    main()
