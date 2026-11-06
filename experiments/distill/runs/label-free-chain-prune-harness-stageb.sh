#!/usr/bin/env bash
# Intervention stack for the ultrawide position_format cluster, in one launch:
#
#   1. prune    - how much of the cluster is redundant (needs + ppl control)
#   2. purify   - which members are the function (core vs passenger tail)
#   3. steering - alpha sweep on the clean-minus-corrupt delta (the dial)
#   4. gate     - free argmax vs grammar-constrained argmax on step tokens
#   5. stage-b  - reset/retrain with per-eval probe curves and a budget sweep
#
# Everything runs under the repo-wide GPU lock and resumes from fixed out-dirs:
# prune starts fresh by default because the shipped artifact predates the
# perplexity-control fix (set PRUNE_FLAGS=--resume to continue an interrupted
# run instead), the rest rewrite their single artifact.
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
RUNS="experiments/distill/runs"
ULTRAWIDE="$RUNS/label-free-structure-fine-ultrawide"
REPORT="$ULTRAWIDE/label_free_report.json"
CONFIGS="experiments/distill/configs"
LOG_DIR="$RUNS/label-free-chain-logs"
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

statuses=()

prune=0
run_stage prune "${PRUNE_TIMEOUT:-45m}" "$RUNS/label-free-cluster-prune-ultrawide" \
  -m experiments.distill.label_free_cluster_prune \
  --config "$CONFIGS/label-free-cluster-prune-ultrawide.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-cluster-prune-ultrawide" \
  "${PRUNE_FLAGS:---fresh}" || prune=$?
statuses+=("prune=$prune")

purify=0
run_stage purify "${PURIFY_TIMEOUT:-30m}" "$RUNS/label-free-cluster-purify-ultrawide" \
  -m experiments.distill.label_free_cluster_purify \
  --config "$CONFIGS/label-free-cluster-purify-ultrawide.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-cluster-purify-ultrawide" || purify=$?
statuses+=("purify=$purify")

steering=0
run_stage steering "${STEERING_TIMEOUT:-60m}" "$RUNS/label-free-steering-sweep-ultrawide" \
  -m experiments.distill.label_free_steering_sweep \
  --config "$CONFIGS/label-free-steering-sweep-ultrawide.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-steering-sweep-ultrawide" || steering=$?
statuses+=("steering=$steering")

gate=0
run_stage gate "${GATE_TIMEOUT:-20m}" "$RUNS/label-free-format-gate" \
  -m experiments.distill.label_free_format_gate \
  --config "$CONFIGS/label-free-format-gate.yaml" \
  --out-dir "$RUNS/label-free-format-gate" || gate=$?
statuses+=("gate=$gate")

stageb=0
run_stage stageb "${STAGEB_TIMEOUT:-90m}" "$RUNS/label-free-stage-b-ultrawide-c0" \
  -m experiments.distill.label_free_stage_b \
  --config "$CONFIGS/label-free-stage-b-ultrawide-c0.yaml" \
  --out-dir "$RUNS/label-free-stage-b-ultrawide-c0" || stageb=$?
statuses+=("stageb=$stageb")

log "follow-up chain done ${statuses[*]}"
for entry in "${statuses[@]}"; do
  code="${entry#*=}"
  if [[ "$code" -ne 0 ]]; then exit 1; fi
done
