#!/usr/bin/env bash
# Start or resume training based on whether a checkpoint already exists.
#
# Used as the container command so a Docker restart (host reboot, crash,
# `--restart unless-stopped`) continues from the latest checkpoint instead of
# starting from zero.
set -euo pipefail
OUT_DIR="${1:?usage: train_auto.sh <out-dir> [train args...]}"
shift

if compgen -G "$OUT_DIR/step-*/lit_model.pth" >/dev/null; then
  echo "auto-resume: found checkpoint in $OUT_DIR"
  exec bash scripts/train.sh "$@" --resume
fi

echo "auto-resume: no checkpoint in $OUT_DIR; starting fresh"
exec bash scripts/train.sh "$@"
