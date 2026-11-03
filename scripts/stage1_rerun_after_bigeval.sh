#!/usr/bin/env bash
# After screen-bigeval-regionswap-l0-split finishes, rerun stage-1 SAE and targeted
# with a distill-volume method wipe and TARDIGRAD_FORCE_EDIT=1.
set -euo pipefail
cd "$(dirname "$0")/.."

L0_SPLIT_RUN="/root/projects/tardigrad-bigeval/experiments/distill/runs/screen-bigeval-regionswap-l0-split"
L0_SPLIT_EXIT="${L0_SPLIT_RUN}/job.exit"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen 3.8 27B UD-Q3_K_XL}"
ROUTER_URL="${TEACHER_ROUTER_URL:-http://127.0.0.1:8080}"
ORCH_DIR="experiments/distill/runs/_stage1-rerun"
SAE_RUN="experiments/distill/runs/screen-stage1-sae"
TGT_RUN="experiments/distill/runs/screen-stage1-targeted"
LOG="${ORCH_DIR}/orchestrator.log"
SAE_LOG="${SAE_RUN}/rerun.log"
TGT_LOG="${TGT_RUN}/rerun.log"
SAE_EXIT="${SAE_RUN}/job.exit"
TGT_EXIT="${TGT_RUN}/job.exit"
POLL_SEC="${STAGE1_ORCH_POLL_SEC:-300}"

mkdir -p "$ORCH_DIR" "$(dirname "$SAE_LOG")" "$(dirname "$TGT_LOG")"

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

l0_split_running() {
  if docker ps --format '{{.Names}}' 2>/dev/null | rg -qx 'tardigrad-l0-split-run'; then
    return 0
  fi
  if pgrep -f 'run_edit_job.sh run experiments/distill/configs/screen-bigeval-regionswap-l0-split.yaml' >/dev/null 2>&1; then
    return 0
  fi
  if pgrep -f 'screen-bigeval-regionswap-l0-split' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

l0_split_done() {
  if l0_split_running; then
    return 1
  fi
  if [ ! -f "$L0_SPLIT_EXIT" ]; then
    return 1
  fi
  return 0
}

gpu_edit_job_running() {
  local names
  names="$(docker ps --format '{{.Names}}' 2>/dev/null || true)"
  if echo "$names" | rg -q 'tardigrad-(l0-split|bigeval|edit|distill)-run'; then
    return 0
  fi
  if pgrep -f 'scripts/run_distill.sh' >/dev/null 2>&1; then
    return 0
  fi
  if pgrep -f 'scripts/run_edit_job.sh' >/dev/null 2>&1; then
    return 0
  fi
  if pgrep -f 'experiments\.distill\.(screen|edit_factor)' >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

maybe_unload_qwen() {
  if ! curl -sf -m 3 "${ROUTER_URL}/v1/models" >/dev/null 2>&1; then
    return 0
  fi
  local status
  status="$(curl -sf -m 3 "${ROUTER_URL}/v1/models" 2>/dev/null | QWEN_ID="${QWEN_MODEL_ID}" python3 -c "
import json, os, sys
try:
  data = json.load(sys.stdin)
except Exception:
  sys.exit(0)
want = os.environ.get('QWEN_ID', '')
for m in data.get('data') or []:
  if m.get('id') == want or want in (m.get('aliases') or []):
    print((m.get('status') or {}).get('value', ''))
    break
" 2>/dev/null || true)"
  if [ "$status" = "loaded" ] || [ "$status" = "loading" ]; then
    log "Qwen status=${status}; POST ${ROUTER_URL}/models/unload (no container changes)"
    curl -sS -m 60 -X POST "${ROUTER_URL}/models/unload" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"${QWEN_MODEL_ID}\"}" >>"$LOG" 2>&1 || true
    sleep 5
  fi
}

wait_gpu_ready() {
  local need="${1:-6000}"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
    | while read -r line; do log "nvidia-smi compute: ${line}"; done || true
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 \
    | while IFS=, read -r used free; do log "nvidia-smi used=${used}MB free=${free}MB"; done || true
  maybe_unload_qwen
  local tries=0
  while [ "$tries" -lt 480 ]; do
    if gpu_edit_job_running; then
      log "waiting: another edit/distill job still running"
      tries=$((tries + 1))
      sleep 30
      continue
    fi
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
    if [ $((tries % 4)) -eq 0 ]; then
      maybe_unload_qwen
    fi
    sleep 30
  done
  return 1
}

clear_distill_volume_method_dirs() {
  local vol="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"
  docker run --rm -v "${vol}:/work" alpine sh -c '
    set -e
    rm -rf \
      /work/experiments/distill/runs/screen-stage1-sae/sae \
      /work/experiments/distill/runs/screen-stage1-targeted/targeted_train \
      /work/experiments/distill/runs/screen-stage1-targeted/importance_map
  '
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
  log "preparing rerun directories on host and distill volume"
  rm -rf \
    "${SAE_RUN}/sae" \
    "${TGT_RUN}/targeted_train" \
    "${TGT_RUN}/importance_map"
  rm -f "$SAE_EXIT" "$TGT_EXIT"
  clear_distill_volume_method_dirs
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
  wait_gpu_ready 6000
  echo "=== job start $(date -Is) git=$(git rev-parse --short HEAD) ===" >>"$logfile"
  set +e
  TARDIGRAD_FORCE_EDIT=1 scripts/run_distill.sh python -u -m experiments.distill.screen \
    --config "$cfg" \
    --skip-lm-eval \
    --skip-test 2>&1 | tee -a "$logfile"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "$rc" >"$exitfile"
  log "finished ${cfg} exit=${rc}"
  return "$rc"
}

log "orchestrator start (wait L0-split then stage-1 SAE + targeted; poll=${POLL_SEC}s)"
while true; do
  if l0_split_done; then
    log "L0-split finished job.exit=$(cat "$L0_SPLIT_EXIT")"
    break
  fi
  status="no job.exit"
  if [ -f "$L0_SPLIT_EXIT" ]; then
    status="job.exit=$(cat "$L0_SPLIT_EXIT") but container/process still running"
  elif [ -f "${L0_SPLIT_RUN}/job.log" ]; then
    status="$(tail -1 "${L0_SPLIT_RUN}/job.log" 2>/dev/null || echo job.log)"
  fi
  if l0_split_running; then
    status="running … ${status}"
  fi
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
    | head -3 | while read -r line; do log "gpu: ${line}"; done || true
  log "waiting for L0-split … ${status}"
  sleep "$POLL_SEC"
done

wait_gpu_ready 6000
log "aborted partial Instruct SAE rerun (user: edit track uses SmolLM2-135M base only)"
prepare_rerun_dirs

run_screen experiments/distill/configs/screen-stage1-sae-smoke.yaml \
  "${SAE_RUN}/smoke.log" "${SAE_RUN}/smoke.exit"
smoke_sae_rc=$?
if [ "$smoke_sae_rc" -ne 0 ]; then
  log "SAE smoke failed rc=${smoke_sae_rc}; aborting real screens"
  exit "$smoke_sae_rc"
fi

run_screen experiments/distill/configs/screen-stage1-targeted-smoke.yaml \
  "${TGT_RUN}/smoke.log" "${TGT_RUN}/smoke.exit"
smoke_tgt_rc=$?
if [ "$smoke_tgt_rc" -ne 0 ]; then
  log "targeted smoke failed rc=${smoke_tgt_rc}; aborting real screens"
  exit "$smoke_tgt_rc"
fi

prepare_rerun_dirs

run_screen experiments/distill/configs/screen-stage1-sae.yaml "$SAE_LOG" "$SAE_EXIT"
sae_rc=$?
if [ "$sae_rc" -ne 0 ]; then
  log "SAE screen failed rc=${sae_rc}; skipping targeted"
  exit "$sae_rc"
fi

run_screen experiments/distill/configs/screen-stage1-targeted.yaml "$TGT_LOG" "$TGT_EXIT"
exit $?
