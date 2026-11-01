#!/usr/bin/env bash
# Pretrain TardiGrad. Everything else in the repo is glue around this.
set -euo pipefail
cd "$(dirname "$0")/.."

CFG="${CFG:-configs/generated/tardigrad-100m.yaml}"

python scripts/make_litgpt_config.py \
  --base-config configs/litgpt/tardigrad-100m.yaml \
  --out "$CFG"

exec python scripts/train.py --cfg "$CFG" "$@"
