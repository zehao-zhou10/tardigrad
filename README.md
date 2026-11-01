# TardiGrad

This repo is now a **small-model distillation lab**.  It screens distillation
procedures against a small open-weight student before committing GPU time to a
larger run.

The previous from-scratch 100M pretraining path has been removed: the model,
corpus fetcher, tokenizer trainer, litgpt launcher, and live checkpoint watcher
were specific to that experiment.  The stopped run's **step-13 checkpoint**
remains as a baseline for comparison.

## Start here

- [Distillation experiments](experiments/distill/README.md)
- [Procedural evaluation suite](src/tardigrad/eval.py)
- [Serving a GGUF](scripts/serve_local.sh)

## Quick screen

```bash
python -m experiments.distill.screen \
  --config experiments/distill/configs/screen-smoke.yaml
```

Then read `experiments/distill/runs/screen-smoke/summary.md`.

## What remains

- `src/tardigrad/eval.py` — procedural, verifiable reasoning/context eval
- `scripts/eval_model.py` — evaluate a served OpenAI-compatible model
- `scripts/export_gguf.py` — HF checkpoint -> GGUF
- `scripts/serve_local.sh` — throwaway llama.cpp server
- `scripts/deploy_gguf.sh` — install a GGUF in a router
- `experiments/distill/` — generation, training, screening, reporting

## What was removed

From-scratch corpus/tokenizer/training code, the old litgpt configurations,
the 100M model definition, and the live checkpoint watcher.  They remain in git
history if the from-scratch baseline is ever needed again.