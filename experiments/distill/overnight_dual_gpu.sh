#!/usr/bin/env bash
# Overnight dual-GPU-shared runner (Job 1 retrieval calibration, Job 2 label-free).
set -euo pipefail
cd "$(dirname "$0")/../.."
export TARDIGRAD_FORCE_EDIT=1
export FORCE_RERUN=1
export PYTHONPATH=src

JOB1_DIR=experiments/distill/runs/primitive-retrieval-calibration
JOB2_DIR=experiments/distill/runs/label-free-structure-search
LOG_DIR=experiments/distill/runs/overnight-logs
mkdir -p "$LOG_DIR" "$JOB1_DIR" "$JOB2_DIR"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/orchestrator.log"; }

run_job2_probe() {
  log "Job2 probe start"
  uv run --extra distill python -u -m experiments.distill.label_free_structure_search \
    --config experiments/distill/configs/label-free-structure-probe.yaml \
    --out-dir "$JOB2_DIR/probe" 2>&1 | tee "$JOB2_DIR/probe/run.log" || {
      log "Job2 probe FAILED"; return 1; }
  log "Job2 probe done"
}

run_job2_full() {
  local cfg=experiments/distill/configs/label-free-structure.yaml
  if [[ -f "$JOB2_DIR/probe/probe.json" ]]; then
    python3 - <<'PY' || true
import json, yaml, pathlib
probe = json.loads(pathlib.Path("experiments/distill/runs/label-free-structure-search/probe/probe.json").read_text())
if not probe.get("within_5_5h_wall", True):
    cfg = yaml.safe_load(pathlib.Path("experiments/distill/configs/label-free-structure.yaml").read_text())
    cfg["label_free"]["unit_sample"] = 200
    cfg["label_free"]["mask_steps"] = 10
    cfg["label_free"]["data"]["n_discovery_per_surface"] = 4
    pathlib.Path("experiments/distill/configs/label-free-structure-shrink.yaml").write_text(yaml.dump(cfg))
PY
    if [[ -f experiments/distill/configs/label-free-structure-shrink.yaml ]]; then
      cfg=experiments/distill/configs/label-free-structure-shrink.yaml
      log "Job2 using shrink config"
    fi
  fi
  log "Job2 full start cfg=$cfg"
  uv run --extra distill python -u -m experiments.distill.label_free_structure_search \
    --config "$cfg" \
    --out-dir "$JOB2_DIR/full" 2>&1 | tee "$JOB2_DIR/full/run.log" || {
      log "Job2 full FAILED"; return 1; }
  log "Job2 full done"
}

wait_job1_probe() {
  if [[ -f "$JOB1_DIR/probe/probe.json" ]]; then
    log "Job1 probe.json present"
    return 0
  fi
  log "Job1 probe start"
  uv run --extra distill python -u -m experiments.distill.primitive_retrieval_calibration \
    --config experiments/distill/configs/primitive-retrieval-calibration-probe.yaml \
    --out-dir "$JOB1_DIR/probe" 2>&1 | tee "$JOB1_DIR/probe/run.log" || {
      log "Job1 probe FAILED"; return 1; }
  if [[ ! -f "$JOB1_DIR/probe/probe.json" ]]; then
    log "Job1 probe missing probe.json"
    return 1
  fi
  log "Job1 probe done"
  return 0
}

wait_job1_probe_legacy() {
  if [[ -f "$JOB1_DIR/probe/probe.json" ]]; then
    log "Job1 probe.json present"
    return 0
  fi
  log "Waiting for Job1 probe (external process) ..."
  for _ in $(seq 1 720); do
    if [[ -f "$JOB1_DIR/probe/probe.json" ]]; then
      log "Job1 probe finished"
      return 0
    fi
    if ! pgrep -f "primitive_retrieval_calibration.*probe-only" >/dev/null 2>&1; then
      if [[ -f "$JOB1_DIR/probe/probe.log" ]] && grep -q Traceback "$JOB1_DIR/probe/probe.log" 2>/dev/null; then
        log "Job1 probe process gone with traceback"
        return 1
      fi
    fi
    sleep 30
  done
  log "Job1 probe wait timeout"
  return 1
}

run_job1_full() {
  local cfg=experiments/distill/configs/primitive-retrieval-calibration.yaml
  local seeds=1
  if [[ -f "$JOB1_DIR/probe/probe.json" ]]; then
    seeds=$(python3 -c "import json;print(json.load(open('$JOB1_DIR/probe/probe.json')).get('recommended_stage_b_seeds',1))")
    within=$(python3 -c "import json;print(json.load(open('$JOB1_DIR/probe/probe.json')).get('within_5_5h_wall_parallel',False))")
    if [[ "$within" != "True" ]]; then
      cfg=experiments/distill/configs/primitive-retrieval-calibration-shrink.yaml
      if [[ ! -f "$cfg" ]]; then
        log "Job1 over budget; writing shrink config"
        python3 - <<'PY'
import yaml, pathlib
base = yaml.safe_load(pathlib.Path("experiments/distill/configs/primitive-retrieval-calibration.yaml").read_text())
base["calibration"]["unit_sample"] = 220
base["calibration"]["mask_steps"] = 14
base["calibration"]["data"]["n_discovery"] = 35
base["calibration"]["data"]["n_stage_b_train"] = 40
pathlib.Path("experiments/distill/configs/primitive-retrieval-calibration-shrink.yaml").write_text(yaml.dump(base))
PY
      fi
    fi
  fi
  export TARDIGRAD_STAGE_B_SEEDS="$seeds"
  log "Job1 full start seeds=$seeds cfg=$cfg"
  uv run --extra distill python -u -m experiments.distill.primitive_retrieval_calibration \
    --config "$cfg" \
    --out-dir "$JOB1_DIR/full" 2>&1 | tee "$JOB1_DIR/full/run.log" || {
      log "Job1 full FAILED"; return 1; }
  log "Job1 full done"
}

(
  run_job2_probe
  run_job2_full
) >"$LOG_DIR/job2.log" 2>&1 &
PID2=$!

(
  wait_job1_probe || exit 1
  run_job1_full
) >"$LOG_DIR/job1.log" 2>&1 &
PID1=$!

wait "$PID2" || log "Job2 exit non-zero"
wait "$PID1" || log "Job1 exit non-zero"
log "Overnight orchestrator finished"
