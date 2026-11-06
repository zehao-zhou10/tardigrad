#!/usr/bin/env bash
# Re-proof the ultrawide cluster on the corrected splits, behind the GPU lock.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"; LOCK="${GPU_LOCK_FILE:-$ROOT/.gpu-run.lock}"
cd "$ROOT"; export PYTHONPATH=src
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"; LOG_DIR="$RUNS/label-free-chain-logs"; mkdir -p "$LOG_DIR"
echo "[$(date -Iseconds)] clean re-proof queued" | tee -a "$LOG_DIR/clean-reproof.log"
flock -x "$LOCK" timeout 60m "$PYTHON_BIN" -u -m experiments.distill.label_free_cluster_recheck \
  --config experiments/distill/configs/label-free-recheck-ultrawide-clean.yaml \
  --out-dir "$RUNS/label-free-recheck-ultrawide-clean" \
  >> "$LOG_DIR/clean-reproof.log" 2>&1 || true
echo "[$(date -Iseconds)] clean re-proof done" | tee -a "$LOG_DIR/clean-reproof.log"
