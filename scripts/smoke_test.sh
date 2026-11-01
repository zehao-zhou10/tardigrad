#!/usr/bin/env bash
# End-to-end smoke test: tokenizer -> 20 training steps -> GGUF -> llama.cpp.
#
# This proves the plumbing, not the model. A 20-step checkpoint on a few MB of
# text produces gibberish; the point is that the checkpoint travels all the way
# to the Open WebUI picker and answers a request.
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS="${STEPS:-20}"
OUT="${OUT:-out/smoke}"
VOCAB="${VOCAB:-32000}"
LLAMA_CPP="${LLAMA_CPP:-.build/llama.cpp}"

echo "== 1. tokenizer (vocab $VOCAB) =="
python scripts/train_tokenizer.py \
  --input 'data/raw/train/*.txt' \
  --out-dir data/tokenizer \
  --vocab-size "$VOCAB"

echo "== 2. litgpt config =="
python scripts/make_litgpt_config.py --out configs/generated/wren-100m.yaml

echo "== 3. pretrain $STEPS steps =="
litgpt pretrain \
  --config configs/generated/wren-100m.yaml \
  --data TextFiles \
  --data.train_data_path data/raw/train \
  --data.val_data_path data/raw/val \
  --tokenizer_dir data/tokenizer \
  --devices 1 \
  --train.max_steps "$STEPS" \
  --train.max_tokens 5000000 \
  --train.save_interval "$STEPS" \
  --train.log_interval 1 \
  --eval.interval 100000 \
  --eval.final_validation false \
  --out_dir "$OUT"

CKPT="$(find "$OUT" -maxdepth 1 -type d -name 'step-*' | sort | tail -1)"
echo "== 4. export $CKPT -> GGUF =="
python scripts/export_gguf.py "$CKPT" \
  --out dist/wren-smoke.gguf \
  --llama-cpp "$LLAMA_CPP"

echo "== 5. deploy =="
bash scripts/deploy_gguf.sh dist/wren-smoke.gguf --preset "wren smoke" --alias "wren:smoke"

echo
echo "== 6. verify =="
curl -s "${LLAMA_HOST:-http://127.0.0.1:8080}/v1/models" | python3 -c \
  'import json,sys; d=json.load(sys.stdin); print("\n".join(m["id"] for m in d["data"]))'
