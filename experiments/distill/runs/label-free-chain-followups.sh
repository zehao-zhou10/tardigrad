#!/usr/bin/env bash
# Follow-up battery on the SmolLM2-135M position_format cluster: every
# intervention route that could still produce a defensible claim.
#
#   1. steering rerun   - decides whether the alpha=1.25 gain is real or a
#                         constant-token artifact (records predictions now)
#   2. interchange      - does the set carry the variable (donor swap)
#   3. graft            - do the *trained slice weights* carry the skill
#   4. ablate-heal      - can the rest of the model reabsorb the function
#   5. ood              - is the circuit a mechanism or a memorised pattern
#
# Waits for the repo GPU lock instead of failing when another job holds it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
LOCK_FILE="${GPU_LOCK_FILE:-$ROOT/.gpu-run.lock}"

cd "$ROOT"
export PYTHONPATH=src
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS="experiments/distill/runs"
CONFIGS="experiments/distill/configs"
LOG_DIR="$RUNS/label-free-chain-logs"
REPORT="$RUNS/label-free-structure-fine-ultrawide/label_free_report.json"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/followups.log"; }

# Wait (bounded) for whoever holds the lock to finish.
waited=0
while ! flock -n "$LOCK_FILE" true 2>/dev/null; do
  sleep 60
  waited=$((waited + 1))
  if [[ "$waited" -eq 1 ]]; then log "waiting for GPU lock"; fi
  if [[ "$waited" -ge 600 ]]; then log "gave up waiting for GPU lock"; exit 2; fi
done
log "lock free after ~$((waited)) min"

run_stage() {
  local name="$1" timeout_value="$2"; shift 2
  "$ROOT/experiments/distill/run_with_gpu_lock.sh" \
    timeout "$timeout_value" "$PYTHON_BIN" -u "$@" 2>&1 | tee -a "$LOG_DIR/$name.log" || true
  log "$name finished"
}

run_stage steering-rerun 30m -m experiments.distill.label_free_steering_sweep \
  --config "$CONFIGS/label-free-steering-sweep-ultrawide.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-steering-sweep-ultrawide"

run_stage interchange 30m -m experiments.distill.label_free_interchange \
  --config "$CONFIGS/label-free-interchange.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-interchange"

run_stage graft 45m -m experiments.distill.label_free_graft \
  --config "$CONFIGS/label-free-graft.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-graft"

run_stage ablate-heal 45m -m experiments.distill.label_free_ablate_heal \
  --config "$CONFIGS/label-free-ablate-heal.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-ablate-heal"

run_stage ood 30m -m experiments.distill.label_free_ood \
  --config "$CONFIGS/label-free-ood.yaml" \
  --artifact "$REPORT" --cluster-id 0 \
  --out-dir "$RUNS/label-free-ood"

log "follow-up battery done"
