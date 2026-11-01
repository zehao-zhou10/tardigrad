# wren

A ~100M-parameter language model, trained from scratch, built to **reason over retrieved context** rather than to memorize facts.

The name: a wren is a tiny bird with a song far louder than its size suggests.

## Design thesis

At 100M parameters the 2-bits-per-parameter knowledge law leaves ~25 MB of factual storage. That is not a knowledge store, it is a *program*. So:

- **weights** hold skill: syntax, format, procedure, tool syntax, refusal, citation
- **index** holds facts: everything with a long tail or a shelf life
- **verifier/tools** hold checking: arithmetic, execution, tests

This repo trains the model half of that system. Retrieval is a separate component.

## Why litgpt

The hard constraint is that the final weights must convert to GGUF and load in the existing llama.cpp server, so the model shows up in Open WebUI.

| | litgpt | nanochat | torchtitan |
|---|---|---|---|
| From-scratch pretrain | yes | yes | yes |
| Single GPU | yes | yes | yes (but built for 8B+) |
| Pretrain → HF → GGUF | direct | no (custom arch) | extra hop (DCP) |
| SFT included | yes | yes | no |
| Maintenance | active | very active | very active |

nanochat is the better *learning* stack and the better full-pipeline demo, but its model uses value embeddings, smear, and backout — none of which convert cleanly to llama.cpp. torchtitan is built for large clusters and checkpoints in DCP format. litgpt is the only one that is simultaneously single-GPU, from-scratch, and GGUF-compatible, so it does the training and everything else in this repo is glue around it.

## Architecture

Llama-family block, chosen so `convert_hf_to_gguf.py` accepts the checkpoint with no custom converter.

```
d_model      768
layers       12
heads        12 query / 4 KV (GQA, head_dim 64)
FFN          SwiGLU, hidden 2048
norm         pre-RMSNorm, eps 1e-5
pos          RoPE theta 10000
embeddings   tied
bias         none
vocab        32000 SentencePiece BPE, byte fallback
context      2048
params       ~100M (24.6M of it is the tied embedding)
```

SentencePiece rather than a byte-level BPE because litgpt's `Tokenizer` wraps `SentencePieceProcessor`, and because an SPM vocab with byte fallback is what llama.cpp expects for the `llama` arch.

## Pipeline

```
corpus ──prepare_corpus──> data/raw/{train,val}/*.txt
       ──train_tokenizer─> data/tokenizer/tokenizer.model
       ──litgpt pretrain─> out/pretrain/step-XXXXXX/
       ──export_gguf─────> dist/wren-f16.gguf
       ──deploy_gguf─────> llama.cpp ──> Open WebUI picker
```

## Quickstart

```bash
# 0. corpus: any .txt / .jsonl / .parquet tree
scripts/run_gpu.sh python scripts/prepare_corpus.py --input 'data/src/**/*.jsonl'

# 1. tokenizer
scripts/run_gpu.sh python scripts/train_tokenizer.py --input 'data/raw/train/*.txt'

# 2. pretrain (litgpt)
scripts/run_gpu.sh bash scripts/train.sh

# 3. export + serve
scripts/run_gpu.sh python scripts/export_gguf.py out/pretrain/step-150000 \
  --out dist/wren-f16.gguf --llama-cpp /path/to/llama.cpp
scripts/deploy_gguf.sh dist/wren-f16.gguf
```

Smoke test the wiring without a GPU run (checks the config generator and the
architecture math):

```bash
scripts/run_gpu.sh python scripts/make_litgpt_config.py
```

## Serving

The GGUF runs in llama.cpp, which exposes an OpenAI-compatible endpoint at
`/v1`. Any client that speaks that API — Open WebUI, LibreChat, the `openai`
Python SDK — will list `wren:100m` in its model picker.

```bash
# single model
llama-server -m dist/wren-f16.gguf --port 8080 --alias wren:100m -c 8192
```

For a router with a preset file:

```bash
scripts/deploy_gguf.sh dist/wren-f16.gguf --container <name> --models-dir /models
```

That copies the GGUF into the container and prints a preset block to paste into
your router config, then restart the server.

To wire up Open WebUI: **Settings → Connections → OpenAI API**, base URL
`http://<host>:8080/v1`, API key any non-empty string. The model then appears in
the picker.


## Training budget

~30B tokens at ~35% MFU on a 4090 is roughly 3.5–4 days, assuming nothing
breaks. Budget one restart. The binding constraint is the data pipeline, not the
GPU.

## Layout

```
configs/litgpt/   litgpt pretrain config (template)
configs/generated/ generated config with model_config injected (gitignored)
src/wren/         reference implementation + eval + serving helpers
scripts/          corpus prep, tokenizer, train, export, deploy
docker/           training image
data/             corpus and token shards (gitignored)
checkpoints/      weights (gitignored)
```

`src/wren/model.py` is a self-contained reimplementation of the same
architecture, kept for unit tests and a dependency-light dev server. It is not
the trainer — litgpt is.

## License

TBD.
