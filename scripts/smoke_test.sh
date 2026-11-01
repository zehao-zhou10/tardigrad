#!/usr/bin/env bash
# End-to-end smoke test: corpus -> tokenizer -> 20 steps -> GGUF -> llama.cpp.
#
# This proves the plumbing, not the model. Twenty steps on a few MB of text
# produces gibberish; the point is that a checkpoint travels all the way to a
# served GGUF.
#
# Requires a source corpus at data/src/*.jsonl. For a throwaway run, any text
# works. Verified end to end on a 4090.
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS="${STEPS:-20}"
VOCAB="${VOCAB:-32000}"
LLAMA_CPP="${LLAMA_CPP:-.build/llama.cpp}"

echo "== 1. corpus =="
# A high val fraction because the smoke corpus is tiny: the validation loader
# drops partial batches, so it needs at least micro_batch_size blocks.
INPUT="${INPUT:-data/src/*.jsonl}"
if ! compgen -G "$INPUT" >/dev/null; then
  INPUT="data/fixture/*.jsonl"
fi
if ! compgen -G "$INPUT" >/dev/null; then
  echo "no corpus found; generating a synthetic smoke corpus"
  python scripts/gen_synthetic.py --tokens 400000 --out data/smoke
  INPUT="data/smoke/*.jsonl"
fi
python scripts/prepare_corpus.py \
  --input "$INPUT" \
  --out data/raw \
  --val-fraction 0.2

echo "== 2. tokenizer =="
python scripts/train_tokenizer.py \
  --input 'data/raw/train/*.txt' \
  --out-dir data/tokenizer \
  --vocab-size "$VOCAB"

echo "== 3. pretrain $STEPS steps =="
bash scripts/train.sh \
  --max-steps "$STEPS" \
  --micro-batch-size 8 \
  --global-batch-size 64 \
  --out-dir out/smoke

echo "== 4. export GGUF =="
python scripts/export_gguf.py out/smoke/final \
  --out dist/tardigrad-smoke.gguf \
  --llama-cpp "$LLAMA_CPP"

echo "== 5. done =="
echo 'serve it with: scripts/serve_local.sh dist/tardigrad-smoke.gguf 8081 "TardiGrad 100M Smoke"'
