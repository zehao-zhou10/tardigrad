#!/usr/bin/env bash
# Free-generation evaluation of the alpha dial, behind the repo GPU lock.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"; LOCK="${GPU_LOCK_FILE:-$ROOT/.gpu-run.lock}"
cd "$ROOT"; export PYTHONPATH=src
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"; LOG_DIR="$RUNS/label-free-chain-logs"; mkdir -p "$LOG_DIR"
echo "[$(date -Iseconds)] freegen queued" | tee -a "$LOG_DIR/freegen.log"
flock -x "$LOCK" timeout 45m "$PYTHON_BIN" -u -m experiments.distill.label_free_freegen_eval \
  --config experiments/distill/configs/label-free-freegen.yaml \
  --artifact "$RUNS/label-free-structure-fine-ultrawide/label_free_report.json" \
  --cluster-id 0 --out-dir "$RUNS/label-free-freegen" \
  >> "$LOG_DIR/freegen.log" 2>&1 || true
echo "[$(date -Iseconds)] freegen done" | tee -a "$LOG_DIR/freegen.log"
