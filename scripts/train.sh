#!/usr/bin/env bash
# Pretrain wren with litgpt. Everything else in the repo is glue around this.
set -euo pipefail
cd "$(dirname "$0")/.."

CFG="${CFG:-configs/generated/wren-100m.yaml}"

python scripts/make_litgpt_config.py \
  --base-config configs/litgpt/wren-100m.yaml \
  --out "$CFG"

litgpt pretrain \
  --config "$CFG" \
  --data TextFiles \
  --data.train_data_path data/raw/train \
  --data.val_data_path data/raw/val \
  --tokenizer_dir data/tokenizer \
  --devices 1 \
  "$@"
