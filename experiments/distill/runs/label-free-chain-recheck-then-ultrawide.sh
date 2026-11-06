#!/usr/bin/env bash
# Recheck the frozen wide-run clusters, then launch the ultrawide discovery.
#
# Both stages run under the same repo-wide GPU lock (`.gpu-run.lock`) so they
# cannot overlap another GPU job.  Re-running the script resumes from the fixed
# out-dirs: completed seed/cluster rechecks are skipped and the ultrawide run
# continues from its profile checkpoint.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
LOCK_HELPER="$ROOT/experiments/distill/run_with_gpu_lock.sh"

# Re-exec once under the lock, keeping stdout/stderr attached to the caller.
if [[ "${TARDIGRAD_GPU_LOCK_HELD:-0}" != "1" ]]; then
  export TARDIGRAD_GPU_LOCK_HELD=1
  exec "$LOCK_HELPER" "$0" "$@"
fi

cd "$ROOT"
export PYTHONPATH=src
export TARDIGRAD_STALL_SECONDS="${TARDIGRAD_STALL_SECONDS:-900}"
export TARDIGRAD_FORCE_EDIT=1
export FORCE_RERUN=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
RECHECK_CONFIG="experiments/distill/configs/label-free-structure-fine-recheck-passers.yaml"
ULTRAWIDE_CONFIG="experiments/distill/configs/label-free-structure-fine-ultrawide.yaml"
RECHECK_OUT="experiments/distill/runs/label-free-fine-recheck-wide"
ULTRAWIDE_OUT="experiments/distill/runs/label-free-structure-fine-ultrawide"
LOG_DIR="experiments/distill/runs/label-free-chain-logs"
RECHECK_TIMEOUT="${RECHECK_TIMEOUT:-90m}"
ULTRAWIDE_TIMEOUT="${ULTRAWIDE_TIMEOUT:-12h}"

mkdir -p "$LOG_DIR" "$RECHECK_OUT" "$ULTRAWIDE_OUT"

log() {
  echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/orchestrator.log"
}

resume_flag() {
  local out_dir="$1"
  local sentinel="$2"
  if [[ -f "$out_dir/$sentinel" ]]; then
    echo "--resume"
  fi
}

run_recheck() {
  local args=(
    "$PYTHON_BIN" -u -m experiments.distill.label_free_cluster_recheck
    --config "$RECHECK_CONFIG"
    --out-dir "$RECHECK_OUT"
  )
  local resume
  resume="$(resume_flag "$RECHECK_OUT" recheck.json)"
  if [[ -z "$resume" ]]; then
    resume="$(resume_flag "$RECHECK_OUT" progress.jsonl)"
  fi
  if [[ -n "$resume" ]]; then
    args+=("$resume")
  fi
  log "recheck start timeout=$RECHECK_TIMEOUT out=$RECHECK_OUT resume=${resume:-no}"
  timeout "$RECHECK_TIMEOUT" "${args[@]}" 2>&1 | tee -a "$LOG_DIR/recheck.log"
  local status=${PIPESTATUS[0]}
  log "recheck exit status=$status"
  return "$status"
}

run_ultrawide() {
  local args=(
    "$PYTHON_BIN" -u -m experiments.distill.label_free_structure_search
    --config "$ULTRAWIDE_CONFIG"
    --out-dir "$ULTRAWIDE_OUT"
  )
  local resume
  resume="$(resume_flag "$ULTRAWIDE_OUT" progress.jsonl)"
  if [[ -z "$resume" ]]; then
    resume="$(resume_flag "$ULTRAWIDE_OUT" probe.json)"
  fi
  if [[ -n "$resume" ]]; then
    args+=("$resume")
  fi
  log "ultrawide start timeout=$ULTRAWIDE_TIMEOUT out=$ULTRAWIDE_OUT resume=${resume:-no}"
  timeout "$ULTRAWIDE_TIMEOUT" "${args[@]}" 2>&1 | tee -a "$LOG_DIR/ultrawide.log"
  local status=${PIPESTATUS[0]}
  log "ultrawide exit status=$status"
  return "$status"
}

log "chain start pid=$$ host=$(hostname)"

recheck_status=0
run_recheck || recheck_status=$?
if [[ "$recheck_status" -ne 0 ]]; then
  log "recheck failed/timed out (status=$recheck_status); starting ultrawide anyway"
fi

ultrawide_status=0
run_ultrawide || ultrawide_status=$?

log "chain done recheck_status=$recheck_status ultrawide_status=$ultrawide_status"
if [[ "$recheck_status" -ne 0 || "$ultrawide_status" -ne 0 ]]; then
  exit 1
fi
