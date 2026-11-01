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
fetch_corpus / gen_synthetic ──> data/src/*.jsonl
       ──prepare_corpus──> data/raw/{train,val}/*.txt
       ──train_tokenizer─> data/tokenizer/tokenizer.model
       ──litgpt pretrain─> out/pretrain/step-XXXXXX/
       ──export_gguf─────> dist/wren-f16.gguf
       ──deploy_gguf─────> llama.cpp ──> Open WebUI picker
```

## Quickstart

Every step runs inside a GPU container:

```bash
# 0a. real corpus: stream a pinned mix from the Hub (~950M tokens)
scripts/run_gpu.sh python scripts/fetch_corpus.py --tokens 950000000

# 0b. synthetic reasoning text: fictional worlds + procedures (~50M tokens)
python scripts/gen_synthetic.py --tokens 50000000

# 0c. shard it for litgpt
scripts/run_gpu.sh python scripts/prepare_corpus.py --input 'data/src/**/*.jsonl'

# 1. tokenizer
scripts/run_gpu.sh python scripts/train_tokenizer.py --input 'data/raw/train/*.txt'

# 2. pretrain (litgpt)
scripts/run_gpu.sh bash scripts/train.sh

# 3. export + serve
scripts/run_gpu.sh python scripts/export_gguf.py out/pretrain/final \
  --out dist/wren-f16.gguf --llama-cpp .build/llama.cpp
scripts/serve_local.sh dist/wren-f16.gguf 8081
```

Or run the whole chain on a tiny corpus first to prove the plumbing:

```bash
scripts/run_gpu.sh bash scripts/smoke_test.sh
```

### Overnight runs

`train_run.sh` launches a **detached** container, so closing the terminal does
not kill training. It caps litgpt's tokenisation workers (the default
`os.cpu_count() - 1` path reached ~45 GB of RSS and was OOM-killed), checkpoints
every 250 steps, and starts a host-side watcher that copies checkpoints and the
full log back when the container exits.

```bash
# ~5-6 h on a 4090 for 1B tokens
scripts/train_run.sh --tokens 1000000000 --name wren-1b

scripts/train_status.sh          # status, recent loss, checkpoints
docker logs -f wren-1b           # follow live

# after a crash or `docker stop`
scripts/train_run.sh --resume --name wren-1b
```

The run writes `out/pretrain/step-*/` and `out/pretrain/final/`, plus
`out/<name>.log` and `out/last_exit` when it finishes. `--foreground` keeps the
old attached behaviour; `--fresh` deletes previous checkpoints and tokenised
caches.

## Data

There is no corpus in git. `scripts/fetch_corpus.py` names five open sources
and streams only the budget, so the tail of a 10B-token dataset is never
downloaded:

| key | source | licence | share |
|---|---|---|---|
| `fineweb` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | ODC-By | 60% |
| `cosmopedia` | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | ODC-By | 18% |
| `code` | `codeparrot/codeparrot-clean` | per-file | 9% |
| `wikipedia` | `wikimedia/wikipedia` (`20231101.en`) | CC-BY-SA-3.0 | 8% |
| `math` | `open-web-math/open-web-math` | ODC-By | 5% |

The mix over-weights textbooks, code, and math relative to a web-only recipe:
at 100M those carry more reasoning per token. `--mix` overrides it, and
`manifest.json` records what was actually written.

`scripts/gen_synthetic.py` adds knowledge-free reasoning text: fictional
countries with people, cities, regions, and employers; multi-hop questions with
explicit traces; counterfactual variants; refusals; and procedural tasks
(arithmetic, sorting, reversal, copying, in-context rules) in the same
`Input:` / `Output:` shape the eval suite uses. Nothing in it is a real fact, so
it teaches composition rather than recall. It is deterministic for a seed and
takes a few seconds for 50M tokens.

`prepare_corpus.py` accepts any `.txt` / `.jsonl` / `.parquet` tree, so a
different mix is a flag change, not a code change.

## Verified

Run on a 4090: 100,092,672 parameters, 20 training steps, GGUF export with
correct GQA metadata, served over an OpenAI-compatible `/v1`, completion
returned. The full set of gotchas that had to be solved is in `AGENTS.md`.


## Serving

The GGUF runs in llama.cpp, which exposes an OpenAI-compatible endpoint at
`/v1`. Any client that speaks that API — Open WebUI, LibreChat, the `openai`
Python SDK — will list `wren-100m-base` in its model picker.

```bash
# single model, own port
scripts/serve_local.sh dist/wren-f16.gguf 8081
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

Measured on the 4090: ~55k tokens/s at 100M with 2048-token sequences, so a
1B-token run is ~5 hours and the 30B design target is ~6 days.

| tokens | wall clock | what it buys |
|---|---|---|
| 1B | ~5 h | coherent text, a real loss curve, an eval signal |
| 10B | ~2 days | the first serious baseline |
| 30B | ~6 days | the design target, ~300 tokens/param |

The checked-in overnight run is 1B tokens: 950M fetched from the mix above plus
50M synthetic. It is an ablation-scale model, not the final one. The binding
constraint remains the data pipeline, not the GPU.

## Evaluation

MMLU is mostly a knowledge test, and at 100M parameters the ~25 MB knowledge
budget makes it close to chance (25%). The useful evals are generated, not
fixed, and scored by a program:

```bash
# reasoning suite against any OpenAI-compatible server
scripts/eval_model.py --base-url http://127.0.0.1:8081/v1 \
  --model wren-100m-base --n 20

# held-out bits per byte, comparable across tokenizers
# (llama-perplexity must be on PATH, e.g. from a llama.cpp build)
python scripts/eval_bpb.py --gguf dist/wren-f16.gguf \
  --text data/raw/val/val-00000.txt
```

`eval_model.py` reports accuracy by task, difficulty, and context variant:

- **gold vs no context** — does the model use the retrieved facts?
- **counterfactual vs gold** — does the answer follow a changed fact?
- **accuracy vs length** — where does the horizon cliff start?
- **refusal rate** — does it say "unknown" when the answer is absent?

Prompts are few-shot and use nonce entities, so memorization cannot help.
`--dry-run` prints one prompt without contacting a server, `--list-tasks`
lists the suite, and `--data` loads a custom JSONL suite.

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
