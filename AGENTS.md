# AGENTS.md — wren

Project instructions for AI agents. Read this before changing code.

## What this is

A ~100M-parameter language model trained from scratch, designed to **reason over
retrieved context** rather than store facts. Standalone repo: no dependency on
any other project.

## Key facts

| | |
|---|---|
| Params | 100.1M (75.5M layers + 24.6M tied embedding) |
| Arch | Llama family: 768 d, 12 layers, GQA 12/4, SwiGLU 2048, RMSNorm, RoPE |
| Tokenizer | SentencePiece BPE, 32000, byte_fallback |
| Context | 2048 |
| Trainer | litgpt (not a hand-rolled loop) |

## Why litgpt

The hard constraint is GGUF export for llama.cpp. nanochat's model has value
embeddings / smear / backout that do not convert; torchtitan checkpoints in DCP
format and needs an extra hop. litgpt goes pretrain → HF → GGUF directly.

Do not replace litgpt with a custom training loop without a reason that
addresses GGUF conversion.

## Environment

This dev container has **no GPU** (`/dev/nvidia*` absent). The 4090 is reachable
through the nvidia container runtime:

```bash
docker run --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi   # must work
scripts/run_gpu.sh <cmd>                                               # use this
```

Run every training/tokenizer/export command through `scripts/run_gpu.sh`.

## Commands

```bash
scripts/run_gpu.sh python scripts/prepare_corpus.py --input 'data/src/*.jsonl'
scripts/run_gpu.sh python scripts/train_tokenizer.py --input 'data/raw/train/*.txt'
scripts/run_gpu.sh bash scripts/train.sh
scripts/run_gpu.sh python scripts/export_gguf.py <ckpt> --out dist/wren-f16.gguf --llama-cpp .build/llama.cpp
bash scripts/smoke_test.sh          # end-to-end, tiny settings
```

## Rules

- **Never commit weights.** GitHub rejects files over 100 MB. `checkpoints/`,
  `dist/`, `*.pt`, `*.gguf` are gitignored. Publish weights to HF Hub.
- **Keep the repo standalone.** No references to any local deployment, machine,
  container name, or path outside this repo. Deployment details are arguments
  (`--container`, `--models-dir`, `LLAMA_HOST`), never defaults.
- **Keep the architecture GGUF-convertible.** No custom ops, no `qk_norm` unless
  you switch llama.cpp to the `qwen3` arch.
- Vocabulary is a real share of the budget: 32000 × 768 ≈ 24.6M. Do not grow it
  without recounting params.
- SentencePiece, not a byte-level HF BPE: litgpt's `Tokenizer` wraps
  `SentencePieceProcessor`, and llama.cpp expects an SPM vocab for `llama`.
- Use `uint16` token shards: vocab must stay under 65535.

## Status

| Component | State |
|---|---|
| Model math (100.1M) | verified |
| Unit tests | written, not yet run |
| litgpt config generation | untested |
| Training | untested |
| GGUF export | untested |
| Serving | untested |

Do not claim any of these work until they have been run.
