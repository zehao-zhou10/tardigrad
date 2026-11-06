#!/usr/bin/env bash
# Re-run the three experiments whose controls failed, plus the 360M consensus
# gate. Each was a design bug, not a null result.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"; export PYTHONPATH=src
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"; CONFIGS="experiments/distill/configs"
REPORT="$RUNS/label-free-structure-fine-ultrawide/label_free_report.json"
LOG_DIR="$RUNS/label-free-chain-logs"; mkdir -p "$LOG_DIR"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/recheck-experiments.log"; }
run() { local n="$1"; shift; log "$n start"
  "$ROOT/experiments/distill/run_with_gpu_lock.sh" timeout 45m "$PYTHON_BIN" -u "$@" \
    2>&1 | tee -a "$LOG_DIR/$n.log" || true; log "$n done"; }
log "recheck-experiments start"
run composition -m experiments.distill.label_free_composition_eval \
  --config "$CONFIGS/label-free-composition-eval.yaml" --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-composition-eval"
run interchange -m experiments.distill.label_free_interchange \
  --config "$CONFIGS/label-free-interchange.yaml" --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-interchange"
run ood -m experiments.distill.label_free_ood \
  --config "$CONFIGS/label-free-ood.yaml" --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-ood"
log "recheck-experiments done"
