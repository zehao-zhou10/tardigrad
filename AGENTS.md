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
scripts/run_gpu.sh python scripts/fetch_corpus.py --tokens 950000000
python scripts/gen_synthetic.py --tokens 50000000
scripts/run_gpu.sh python scripts/prepare_corpus.py --input 'data/src/**/*.jsonl'
scripts/run_gpu.sh python scripts/train_tokenizer.py --input 'data/raw/train/*.txt'
scripts/run_gpu.sh bash scripts/train.sh
scripts/train_run.sh --tokens 1000000000 --name wren-1b   # detached, overnight
scripts/train_status.sh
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
| Model math | **verified** — litgpt reports 100,092,672 params |
| Unit tests | not run (dev container has no torch) |
| litgpt config generation | **verified** |
| Training | **verified** — 20 steps, loss 7.36 → 7.13 |
| GGUF export | **verified** — 200 MB f16, correct GQA metadata |
| llama.cpp serving | **verified** — returns completions over /v1 |

Measured on a 4090: ~55k tokens/s at 100M with a small batch. The published
budget assumes ~35% MFU, so re-measure before trusting the multi-day estimate.

## Gotchas (each of these cost real time)

- **`run_gpu.sh` cannot bind-mount the repo.** The Docker daemon runs in a
  different WSL distro and cannot see this container's `/root/projects`; a `-v`
  mount silently produces an empty directory. The script bridges through a named
  volume instead. Do not "simplify" it back to `-v "$PWD":/work`.
- **litgpt owns `--config`.** `setup()` calls `capture_hparams()`, which builds a
  jsonargparse parser from the call signature and parses `sys.argv`.
  `save_hyperparameters()` does the same at every checkpoint. Both are stubbed in
  `scripts/train.py`; that is why the script does not use litgpt's CLI.
- **litgpt has no `max_steps`.** Run length is `max_tokens` only. `train.py`
  converts.
- **Pin torch.** Installing litgpt without constraints pulls torch 2.15 + CUDA 13
  and fails mid-training with a sticky `CUDA error: unknown error`.
- **Validation loader drops partial batches.** The val split must produce at
  least `micro_batch_size` blocks or litgpt crashes with an empty tensor list.
- **A llama.cpp router with `models_max 1` serves one model.** A second preset
  queues forever behind the pinned startup model. Serve wren on its own port
  (`scripts/serve_local.sh`) or raise `models_max`.
- **litgpt's tokenizer spawns `os.cpu_count() - 1` workers.** On a 32-core host
  that reached ~45 GB RSS and the OOM killer took the container. `train.py` caps
  it with `WREN_TOKENIZE_WORKERS` (default 2).
- **Do not launch long runs with `run_gpu.sh` from a tool session.** The Docker
  client can die (the container keeps running, but the result-copy step never
  happens). Use `scripts/train_run.sh`, which detaches and starts a watcher that
  collects `out/`, `dist/`, and the log.

