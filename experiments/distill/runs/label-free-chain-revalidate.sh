#!/usr/bin/env bash
# Re-validate every patch-based measurement after the order-dependence fix.
# patch_fine_units now measures all direction coefficients on the original
# tensor, so multi-unit sites patch exactly; before the fix a unit patched with
# its own captured value still moved the logits by ~0.25.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"; export PYTHONPATH=src
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"; CONFIGS="experiments/distill/configs"
REPORT="$RUNS/label-free-structure-fine-ultrawide/label_free_report.json"
LOG="$RUNS/label-free-chain-logs/revalidate.log"; mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }
run() { local n="$1" t="$2"; shift 2; log "$n start"
  "$ROOT/experiments/distill/run_with_gpu_lock.sh" timeout "$t" "$PYTHON_BIN" -u "$@" \
    2>&1 | tee -a "$RUNS/label-free-chain-logs/$n.log" || true; log "$n done"; }
log "revalidate start"
run steering 30m -m experiments.distill.label_free_steering_sweep --config "$CONFIGS/label-free-steering-sweep-ultrawide.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-steering-sweep-ultrawide"
run interchange 30m -m experiments.distill.label_free_interchange --config "$CONFIGS/label-free-interchange.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-interchange"
run composition 30m -m experiments.distill.label_free_composition_eval --config "$CONFIGS/label-free-composition-eval.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-composition-eval"
run ood 30m -m experiments.distill.label_free_ood --config "$CONFIGS/label-free-ood.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-ood"
run graft 45m -m experiments.distill.label_free_graft --config "$CONFIGS/label-free-graft.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-graft"
run ablate-heal 45m -m experiments.distill.label_free_ablate_heal --config "$CONFIGS/label-free-ablate-heal.yaml" --artifact "$REPORT" --cluster-id 0 --out-dir "$RUNS/label-free-ablate-heal"
log "revalidate done"
