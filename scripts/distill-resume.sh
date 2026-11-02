#!/usr/bin/env bash
# Bring the distill GPU job back after a WSL or Docker restart.
#
# Does not stop, start, or reconfigure northlock-hq-llama-1.
# The screen skips finished runs and passes --resume when a Trainer
# checkpoint exists but the merged model does not.
#
#   scripts/distill-resume.sh experiments/distill/configs/screen.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-experiments/distill/configs/screen.yaml}"

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker inside WSL, then rerun this script."
  exit 1
fi

if ! docker image inspect "${TARDIGRAD_DISTILL_IMAGE:-tardigrad-distill:latest}" >/dev/null 2>&1; then
  echo "distill image missing; run_distill.sh will build it"
fi

echo "llama container is left untouched"
echo "resuming screen from ${CONFIG}"
exec scripts/run_distill.sh python -m experiments.distill.screen --config "$CONFIG"
