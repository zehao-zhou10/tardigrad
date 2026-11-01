#!/usr/bin/env bash
# Pretrain wren. Everything else in the repo is glue around this.
set -euo pipefail
cd "$(dirname "$0")/.."

CFG="${CFG:-configs/generated/wren-100m.yaml}"

python scripts/make_litgpt_config.py \
  --base-config configs/litgpt/wren-100m.yaml \
  --out "$CFG"

python scripts/train.py --cfg "$CFG" "$@"
