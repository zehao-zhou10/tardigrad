# TardiGrad

**Small-model distillation lab.** Screens distillation procedures on small
open-weight students before committing to larger runs.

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

## Tools

- `src/tardigrad/eval.py` — procedural, verifiable reasoning/context eval
- `scripts/eval_model.py` — evaluate a served OpenAI-compatible model
- `scripts/export_gguf.py` — HF checkpoint -> GGUF
- `scripts/serve_local.sh` — throwaway llama.cpp server
- `scripts/deploy_gguf.sh` — install a GGUF in a router
- `experiments/distill/` — generation, training, screening, reporting
