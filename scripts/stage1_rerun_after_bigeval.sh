#!/usr/bin/env bash
# Wait for screen-bigeval-deloop-regionswap to finish, then rerun stage-1 SAE and targeted.
set -euo pipefail
cd "$(dirname "$0")/.."

BIGEVAL_RUN="/root/projects/tardigrad-bigeval/experiments/distill/runs/screen-bigeval-deloop-regionswap"
BIGEVAL_EXIT="${BIGEVAL_RUN}/job.exit"
ORCH_DIR="experiments/distill/runs/_stage1-rerun"
SAE_RUN="experiments/distill/runs/screen-stage1-sae"
TGT_RUN="experiments/distill/runs/screen-stage1-targeted"
LOG="${ORCH_DIR}/orchestrator.log"
SAE_LOG="${SAE_RUN}/rerun.log"
TGT_LOG="${TGT_RUN}/rerun.log"
SAE_EXIT="${SAE_RUN}/job.exit"
TGT_EXIT="${TGT_RUN}/job.exit"
DEADLINE_EPOCH=$(date -d '2026-11-03 17:30:00 EST' +%s 2>/dev/null || date -d '2026-11-03 17:30:00' +%s)

mkdir -p "$ORCH_DIR" "$(dirname "$SAE_LOG")" "$(dirname "$TGT_LOG")"

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

bigeval_running() {
  if docker ps --format '{{.Names}}' 2>/dev/null | rg -qx 'tardigrad-bigeval-run'; then
    return 0
  fi
  if pgrep -f 'run_edit_job.sh run experiments/distill/configs/screen-bigeval-deloop-regionswap.yaml' >/dev/null 2>&1; then
    return 0
  fi
  if pgrep -f 'experiments.distill.edit_factor.*screen-bigeval-deloop-regionswap' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

bigeval_done() {
  if bigeval_running; then
    return 1
  fi
  if [ ! -f "$BIGEVAL_EXIT" ]; then
    return 1
  fi
  for path in \
    deloop_ablation/matched/seed-0/eval.json \
    deloop_ablation/matched/seed-1/eval.json \
    region_swap/matched/seed-0/eval.json \
    region_swap/matched/seed-1/eval.json
  do
    if [ ! -f "${BIGEVAL_RUN}/${path}" ]; then
      log "bigeval job.exit present but missing ${path}; still waiting for a complete run"
      return 1
    fi
  done
  return 0
}

wait_gpu_mb() {
  local need="${1:-6000}"
  local tries=0
  while [ "$tries" -lt 480 ]; do
    local used total free
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
    total="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
    if [ -n "$used" ] && [ -n "$total" ]; then
      free=$((total - used))
      log "gpu free ${free} MB (need ${need})"
      if [ "$free" -ge "$need" ]; then
        return 0
      fi
    fi
    tries=$((tries + 1))
    sleep 30
  done
  return 1
}

push_run_dirs_to_volume() {
  local vol="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"
  for name in screen-stage1-sae screen-stage1-targeted; do
    if [ -d "experiments/distill/runs/${name}" ]; then
      tar -C "$PWD" -cf - "experiments/distill/runs/${name}" \
        | docker run --rm -i -v "${vol}:/work" alpine sh -c 'mkdir -p /work/experiments/distill/runs && tar -xf - -C /work'
    fi
  done
}

prepare_rerun_dirs() {
  log "preparing rerun directories on host"
  rm -rf \
    "${SAE_RUN}/sae" \
    "${TGT_RUN}/targeted_train" \
    "${TGT_RUN}/importance_map"
  rm -f "$SAE_EXIT" "$TGT_EXIT"
  mkdir -p "${SAE_RUN}/_edit_cache/seed-0" "${TGT_RUN}/_edit_cache/seed-0"
  local cache_src="experiments/distill/runs/screen-stage1-edit-tradeoff-2seed/_edit_cache/seed-0/importance.json"
  if [ -f "$cache_src" ]; then
    cp -f "$cache_src" "${TGT_RUN}/_edit_cache/seed-0/importance.json"
    log "reused warm importance map from tradeoff seed-0 for targeted"
    if [ ! -f "${SAE_RUN}/_edit_cache/seed-0/importance.json" ]; then
      cp -f "$cache_src" "${SAE_RUN}/_edit_cache/seed-0/importance.json"
      log "seeded SAE localize cache (SAE ignores the map)"
    fi
  fi
  push_run_dirs_to_volume
}

run_screen() {
  local cfg="$1"
  local logfile="$2"
  local exitfile="$3"
  log "starting screen ${cfg}"
  wait_gpu_mb 6000
  echo "=== job start $(date -Is) ===" >>"$logfile"
  set +e
  scripts/run_distill.sh python -u -m experiments.distill.screen \
    --config "$cfg" \
    --skip-lm-eval \
    --skip-test 2>&1 | tee -a "$logfile"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "$rc" >"$exitfile"
  log "finished ${cfg} exit=${rc}"
  return "$rc"
}

log "orchestrator start deadline_epoch=${DEADLINE_EPOCH} (5:30 PM ET)"
while true; do
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE_EPOCH" ]; then
    log "deadline 5:30 PM ET reached; bigeval not confirmed done — aborting stage reruns"
    exit 2
  fi
  if bigeval_done; then
    log "bigeval finished job.exit=$(cat "$BIGEVAL_EXIT")"
    break
  fi
  status="no job.exit"
  if [ -f "$BIGEVAL_EXIT" ]; then
    status="job.exit=$(cat "$BIGEVAL_EXIT") incomplete artifacts"
  elif [ -f "${BIGEVAL_RUN}/job.log" ]; then
    status="$(tail -1 "${BIGEVAL_RUN}/job.log" 2>/dev/null || echo job.log)"
  fi
  if bigeval_running; then
    status="running … ${status}"
  fi
  log "waiting for bigeval … ${status}"
  sleep 300
done

wait_gpu_mb 6000
prepare_rerun_dirs

run_screen experiments/distill/configs/screen-stage1-sae.yaml "$SAE_LOG" "$SAE_EXIT"
sae_rc=$?
if [ "$sae_rc" -ne 0 ]; then
  log "SAE screen failed rc=${sae_rc}; skipping targeted"
  exit "$sae_rc"
fi

run_screen experiments/distill/configs/screen-stage1-targeted.yaml "$TGT_LOG" "$TGT_EXIT"
exit $?
