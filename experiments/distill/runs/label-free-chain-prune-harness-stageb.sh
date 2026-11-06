#!/usr/bin/env bash
# Three follow-ups to the ultrawide position_format cluster, in one launch:
#
#   1. prune    - how much of the 250-member cluster is redundant
#   2. harness  - what a format-fixing harness would recover (gold vs drift)
#   3. stage-b  - reset/retrain with a per-eval probe curve (was blind before)
#
# All three run under the repo-wide GPU lock so they cannot overlap another GPU
# job. Every stage resumes from its fixed out-dir, so re-running this script
# continues instead of repeating work: prune skips finished fractions, harness
# rewrites its single artifact, stage B restarts its arms.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
LOCK_HELPER="$ROOT/experiments/distill/run_with_gpu_lock.sh"

if [[ "${TARDIGRAD_GPU_LOCK_HELD:-0}" != "1" ]]; then
  export TARDIGRAD_GPU_LOCK_HELD=1
  exec "$LOCK_HELPER" "$0" "$@"
fi

cd "$ROOT"
export PYTHONPATH=src
export TARDIGRAD_STALL_SECONDS="${TARDIGRAD_STALL_SECONDS:-900}"
export TARDIGRAD_FORCE_EDIT=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
ULTRAWIDE_RUN="experiments/distill/runs/label-free-structure-fine-ultrawide"
LOG_DIR="experiments/distill/runs/label-free-chain-logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/followup.log"; }

run_stage() {
  local name="$1" timeout_value="$2" out_dir="$3"
  shift 3
  mkdir -p "$out_dir"
  log "$name start timeout=$timeout_value out=$out_dir"
  local status=0
  timeout "$timeout_value" "$PYTHON_BIN" -u "$@" 2>&1 | tee -a "$LOG_DIR/$name.log" || status=${PIPESTATUS[0]}
  log "$name exit status=$status"
  return "$status"
}

log "follow-up chain start pid=$$ host=$(hostname)"

prune_status=0
run_stage prune "${PRUNE_TIMEOUT:-45m}" \
  "experiments/distill/runs/label-free-cluster-prune-ultrawide" \
  -m experiments.distill.label_free_cluster_prune \
  --config experiments/distill/configs/label-free-cluster-prune-ultrawide.yaml \
  --artifact "$ULTRAWIDE_RUN/label_free_report.json" \
  --cluster-id 0 \
  --out-dir experiments/distill/runs/label-free-cluster-prune-ultrawide \
  --resume || prune_status=$?

harness_status=0
run_stage harness "${HARNESS_TIMEOUT:-20m}" \
  "experiments/distill/runs/label-free-harness-eval" \
  -m experiments.distill.label_free_harness_eval \
  --config experiments/distill/configs/label-free-harness-eval.yaml \
  --out-dir experiments/distill/runs/label-free-harness-eval || harness_status=$?

stageb_status=0
run_stage stageb "${STAGEB_TIMEOUT:-60m}" \
  "experiments/distill/runs/label-free-stage-b-ultrawide-c0" \
  -m experiments.distill.label_free_stage_b \
  --config experiments/distill/configs/label-free-stage-b-ultrawide-c0.yaml \
  --out-dir experiments/distill/runs/label-free-stage-b-ultrawide-c0 || stageb_status=$?

log "follow-up chain done prune=$prune_status harness=$harness_status stageb=$stageb_status"
if [[ "$prune_status" -ne 0 || "$harness_status" -ne 0 || "$stageb_status" -ne 0 ]]; then
  exit 1
fi
