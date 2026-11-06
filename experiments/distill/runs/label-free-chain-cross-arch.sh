#!/usr/bin/env bash
# Overnight cross-architecture replication of the position_format cluster.
#
#   1. Pythia-160M   (GPTNeoX, plain decoder)  wide discovery, 1500 units
#   2. Falcon-H1-90M (parallel Mamba2 hybrid)  wide discovery, 1500 units
#   3. Pythia-160M   ultrawide discovery, 6000 units, if time remains
#
# Wide is the right first depth: on SmolLM2-135M the wide run already found the
# cluster with a necessity gap of 4.50 whose CI excluded zero, in about 90
# minutes. Ultrawide is a later depth pass, and resumable from its checkpoint.
#
# Every stage holds the repo-wide GPU lock and resumes from a fixed out-dir.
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
export TARDIGRAD_STALL_SECONDS="${TARDIGRAD_STALL_SECONDS:-1800}"
export TARDIGRAD_FORCE_EDIT=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"
CONFIGS="experiments/distill/configs"
LOG_DIR="$RUNS/label-free-chain-logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/cross-arch.log"; }

run_discovery() {
  local name="$1" timeout_value="$2" config="$3" out_dir="$4"
  mkdir -p "$out_dir"
  local args=("$PYTHON_BIN" -u -m experiments.distill.label_free_structure_search
              --config "$config" --out-dir "$out_dir")
  [[ -f "$out_dir/progress.jsonl" ]] && args+=(--resume)
  log "$name start timeout=$timeout_value out=$out_dir"
  local status=0
  timeout "$timeout_value" "${args[@]}" 2>&1 | tee -a "$LOG_DIR/$name.log" || status=${PIPESTATUS[0]}
  log "$name exit status=$status"
  return 0
}

log "cross-arch chain start pid=$$ host=$(hostname)"

run_discovery pythia-wide "${PYTHIA_WIDE_TIMEOUT:-3h}" \
  "$CONFIGS/label-free-structure-fine-pythia-160m-wide.yaml" \
  "$RUNS/label-free-structure-fine-pythia-160m-wide"

run_discovery falcon-wide "${FALCON_WIDE_TIMEOUT:-3h}" \
  "$CONFIGS/label-free-structure-fine-falcon-h1-90m-wide.yaml" \
  "$RUNS/label-free-structure-fine-falcon-h1-90m-wide"

run_discovery pythia-ultrawide "${PYTHIA_ULTRAWIDE_TIMEOUT:-4h}" \
  "$CONFIGS/label-free-structure-fine-pythia-160m.yaml" \
  "$RUNS/label-free-structure-fine-pythia-160m"

log "cross-arch chain done"
