#!/usr/bin/env bash
# Wait for tardigrad-bigeval-run to finish, then rerun stage-1 SAE and targeted screens.
set -euo pipefail
cd "$(dirname "$0")/.."

LOG=/tmp/stage1-rerun-orchestrator.log
SAE_LOG=/tmp/stage1-sae-rerun.log
TGT_LOG=/tmp/stage1-targeted-rerun.log
SAE_EXIT=/tmp/stage1-sae-rerun.exit
TGT_EXIT=/tmp/stage1-targeted-rerun.exit
BIGEVAL_EXIT=/tmp/bigeval-run.exit
DEADLINE_EPOCH=$(date -d '2026-11-03 16:00:00 America/Toronto' +%s 2>/dev/null || date -d '2026-11-03 16:00:00' +%s)

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

bigeval_done() {
  if docker ps --format '{{.Names}}' 2>/dev/null | rg -q '^tardigrad-bigeval-run$'; then
    return 1
  fi
  if tmux has-session -t tardigrad-bigeval-run 2>/dev/null; then
    local pane
    pane="$(tmux list-panes -t tardigrad-bigeval-run -F '#{pane_current_command}' 2>/dev/null | head -1 || true)"
    if [ "$pane" = "docker" ] || [ "$pane" = "bash" ]; then
      # Session may still exist while container is gone; treat exit file as authoritative.
      :
    fi
  fi
  if [ -f "$BIGEVAL_EXIT" ]; then
    return 0
  fi
  if ! tmux has-session -t tardigrad-bigeval-run 2>/dev/null; then
    return 0
  fi
  if ! docker ps --format '{{.Names}}' 2>/dev/null | rg -q '^tardigrad-bigeval-run$'; then
    if tmux capture-pane -pt tardigrad-bigeval-run -S -5 2>/dev/null | rg -q 'EXIT:|exit code|error|Traceback'; then
      return 0
    fi
    # Container gone and session idle — likely finished.
    if ! pgrep -f 'screen-bigeval-deloop-regionswap' >/dev/null 2>&1; then
      return 0
    fi
  fi
  return 1
}

wait_gpu_mb() {
  local need="${1:-6000}"
  local tries=0
  while [ "$tries" -lt 120 ]; do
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
    experiments/distill/runs/screen-stage1-sae/sae \
    experiments/distill/runs/screen-stage1-targeted/targeted_train \
    experiments/distill/runs/screen-stage1-targeted/importance_map
  mkdir -p experiments/distill/runs/screen-stage1-sae/_edit_cache/seed-0
  mkdir -p experiments/distill/runs/screen-stage1-targeted/_edit_cache/seed-0
  local cache_src="experiments/distill/runs/screen-stage1-edit-tradeoff-2seed/_edit_cache/seed-0/importance.json"
  local cache_tgt="experiments/distill/runs/screen-stage1-targeted/_edit_cache/seed-0/importance.json"
  if [ -f "$cache_src" ]; then
    cp -f "$cache_src" "$cache_tgt"
    log "reused warm importance map from tradeoff seed-0"
  fi
  if [ ! -f experiments/distill/runs/screen-stage1-sae/_edit_cache/seed-0/importance.json ] && [ -f "$cache_src" ]; then
    cp -f "$cache_src" experiments/distill/runs/screen-stage1-sae/_edit_cache/seed-0/importance.json
    log "seeded SAE localize cache (SAE ignores the map)"
  fi
  push_run_dirs_to_volume
}

run_screen() {
  local cfg="$1"
  local logfile="$2"
  local exitfile="$3"
  log "starting screen ${cfg}"
  wait_gpu_mb 6000
  set +e
  scripts/run_distill.sh python -u -m experiments.distill.screen \
    --config "$cfg" \
    --skip-lm-eval \
    --skip-test 2>&1 | tee "$logfile"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "$rc" >"$exitfile"
  log "finished ${cfg} exit=${rc}"
  return "$rc"
}

log "orchestrator start deadline_epoch=${DEADLINE_EPOCH}"
while true; do
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE_EPOCH" ]; then
    log "deadline 4 PM ET reached; bigeval still running or not confirmed done — aborting stage reruns"
    exit 2
  fi
  if bigeval_done; then
    log "bigeval finished (exit file=$(cat "$BIGEVAL_EXIT" 2>/dev/null || echo missing))"
    break
  fi
  item="$(tmux capture-pane -pt tardigrad-bigeval-run -S -2 2>/dev/null | tail -1 || echo unknown)"
  log "waiting for bigeval … ${item}"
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
