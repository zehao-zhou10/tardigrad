#!/usr/bin/env bash
# Overnight run: composition test first, then cross-architecture replication.
#
#   1. composition  - does the format cluster reach the steps that follow it?
#                     (composed episodes; the test the pipeline never had)
#   2. pythia-wide  - replication on a different architecture (GPTNeoX, 160M)
#   3. 360m-wide    - scale arm on the same tokenizer (SmolLM2-360M)
#   4. pythia-ultra - depth pass if time remains, resumable from its checkpoint
#
# Falcon-H1 is deliberately not in this chain: its Mamba2 branch is outside the
# unit vocabulary, so a null result there is ambiguous. It stays as a stress
# test config for later.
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
REPORT="$RUNS/label-free-structure-fine-ultrawide/label_free_report.json"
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

log "overnight chain start pid=$$ host=$(hostname)"

# 1. composition test on the existing SmolLM2-135M cluster
mkdir -p "$RUNS/label-free-composition-eval"
log "composition start out=$RUNS/label-free-composition-eval"
timeout "${COMPOSITION_TIMEOUT:-45m}" "$PYTHON_BIN" -u -m experiments.distill.label_free_composition_eval \
  --config "$CONFIGS/label-free-composition-eval.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-composition-eval" 2>&1 | tee -a "$LOG_DIR/composition.log" || true
log "composition stage finished"

# 2-4. model spread
run_discovery pythia-wide "${PYTHIA_WIDE_TIMEOUT:-3h}" \
  "$CONFIGS/label-free-structure-fine-pythia-160m-wide.yaml" \
  "$RUNS/label-free-structure-fine-pythia-160m-wide"

run_discovery smollm2-360m-wide "${SMOLLM360_WIDE_TIMEOUT:-3h}" \
  "$CONFIGS/label-free-structure-fine-smollm2-360m-wide.yaml" \
  "$RUNS/label-free-structure-fine-smollm2-360m-wide"

run_discovery pythia-ultrawide "${PYTHIA_ULTRAWIDE_TIMEOUT:-2h}" \
  "$CONFIGS/label-free-structure-fine-pythia-160m.yaml" \
  "$RUNS/label-free-structure-fine-pythia-160m"

log "overnight chain done"
