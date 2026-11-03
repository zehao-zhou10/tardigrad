#!/usr/bin/env bash
# Behaviour-target dials, then the two-seed trade-off edit screen.
# Run 2 starts after run 1 even when run 1 fails. A failed edit method
# is recorded, and the next method still starts when time remains.
# A new edit method starts only when its plan time fits in the 6.5 h
# budget. The method that is already running is left to finish.
# This script does not load Qwen and does not name a llama container.
set -u

cd "$(dirname "$0")/.."

RUN_DIR="experiments/distill/runs/overnight-edit"
LOG="${RUN_DIR}/chain.log"
STATUS="${RUN_DIR}/status.json"
mkdir -p "$RUN_DIR"
exec >> "$LOG" 2>&1
trap '' HUP

START_EPOCH="$(date +%s)"
BUDGET_S=$((6 * 3600 + 30 * 60))
DEADLINE_EPOCH=$((START_EPOCH + BUDGET_S))
echo "$$" > "${RUN_DIR}/chain.pid"

toronto() {
  TZ=America/Toronto date -d "@$1" '+%Y-%m-%d %H:%M:%S %Z' 2>/dev/null \
    || TZ=America/Toronto date -r "$1" '+%Y-%m-%d %H:%M:%S %Z'
}

log() {
  echo "$(TZ=America/Toronto date '+%Y-%m-%d %H:%M:%S %Z') $*"
}

write_status() {
  python3 - "$STATUS" "$1" <<'PY'
import json, sys
path, payload = sys.argv[1], sys.argv[2]
from pathlib import Path
Path(path).write_text(payload)
PY
}

TARGETS_CONFIG="experiments/distill/configs/screen-stage1-targets.yaml"
EDIT_CONFIG="experiments/distill/configs/screen-stage1-edit-tradeoff-2seed.yaml"
TARGETS_RUN="experiments/distill/runs/screen-stage1-targets"
EDIT_RUN="experiments/distill/runs/screen-stage1-edit-tradeoff-2seed"

# Plan seconds for two seeds. The beam figure is chain_eval_count(8, 3, 3) * 2
# expansions * 28 s. The map figure is one importance map per seed.
METHODS=(
  importance_map
  deloop_ablation
  steering_bakein
  component_ablation
  block_refit
  region_swap
  targeted_ft
  ablate_and_heal
  edit_beam
)
NEED_S=(
  3600
  1200
  1200
  900
  1200
  1500
  1200
  1800
  5400
)

qwen_unloaded() {
  python3 - <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=5) as handle:
        payload = json.load(handle)
except Exception as exc:
    print(f"router status unread: {exc}", file=sys.stderr)
    sys.exit(2)
for row in payload.get("data") or []:
    if row.get("id") == "Qwen 3.8 27B UD-Q3_K_XL":
        state = ((row.get("status") or {}).get("value"))
        print(state)
        sys.exit(0 if state == "unloaded" else 1)
print("missing")
sys.exit(1)
PY
}

gpu_free_mb() {
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' 'NR==1 {print $1-$2}'
}

refresh_status() {
  local targets_state="$1"
  local targets_exit="$2"
  local edit_state="$3"
  local edit_note="$4"
  python3 - "$STATUS" <<PY
import json
from pathlib import Path
doc = {
    "start_epoch": ${START_EPOCH},
    "start_toronto": "$(toronto "$START_EPOCH")",
    "deadline_epoch": ${DEADLINE_EPOCH},
    "deadline_toronto": "$(toronto "$DEADLINE_EPOCH")",
    "budget_hours": 6.5,
    "targets": {"state": "${targets_state}", "exit": ${targets_exit}, "run": "${TARGETS_RUN}"},
    "edit": {"state": "${edit_state}", "note": """${edit_note}""", "run": "${EDIT_RUN}"},
    "methods": json.loads(Path("${RUN_DIR}/methods.json").read_text()) if Path("${RUN_DIR}/methods.json").exists() else [],
}
Path("$STATUS").write_text(json.dumps(doc, indent=2) + "\n")
PY
}

record_method() {
  local name="$1"
  local state="$2"
  local exit_code="$3"
  python3 - "${RUN_DIR}/methods.json" "$name" "$state" "$exit_code" <<'PY'
import json, sys
from pathlib import Path
path, name, state, code = sys.argv[1:]
file = Path(path)
rows = json.loads(file.read_text()) if file.exists() else []
rows.append({"method": name, "state": state, "exit": None if code == "" else int(code)})
file.write_text(json.dumps(rows, indent=2) + "\n")
PY
}

run_screen() {
  local config="$1"
  local sync_runs="$2"
  shift 2
  log "screen config=${config} extra=$*"
  TARDIGRAD_DISTILL_SYNC_RUNS="$sync_runs" \
    scripts/run_distill.sh python -u -m experiments.distill.screen \
      --config "$config" \
      --skip-lm-eval \
      --skip-test \
      "$@"
}

log "chain start pid=$$ toronto=$(toronto "$START_EPOCH") deadline=$(toronto "$DEADLINE_EPOCH")"
echo "[]" > "${RUN_DIR}/methods.json"

QWEN_STATE="$(qwen_unloaded)" || true
log "qwen=${QWEN_STATE:-unknown}"
if [ "${QWEN_STATE}" != "unloaded" ]; then
  log "stop: Qwen is not unloaded. No run was started."
  refresh_status "blocked" "null" "blocked" "Qwen was not unloaded"
  exit 1
fi

FREE_MB="$(gpu_free_mb || echo 0)"
log "gpu_free_mb=${FREE_MB}"
if [ "${FREE_MB}" -lt 4500 ]; then
  log "stop: GPU free ${FREE_MB} MB is below 4500 MB. No run was started."
  refresh_status "blocked" "null" "blocked" "GPU free memory was below 4500 MB"
  exit 1
fi

refresh_status "running" "null" "queued" "waiting for behaviour targets"
log "START behaviour targets"
run_screen "$TARGETS_CONFIG" "$TARGETS_RUN"
TARGETS_RC=$?
log "behaviour targets exit=${TARGETS_RC}"
if [ "$TARGETS_RC" -eq 0 ]; then
  TARGETS_STATE=done
else
  TARGETS_STATE=failed
  log "behaviour targets failed; the edit screen still starts"
fi
refresh_status "$TARGETS_STATE" "$TARGETS_RC" "running" "starting edit methods"

QWEN_STATE="$(qwen_unloaded)" || true
log "qwen_after_targets=${QWEN_STATE:-unknown}"
if [ "${QWEN_STATE}" != "unloaded" ]; then
  log "stop before edit screen: Qwen is not unloaded"
  refresh_status "failed" "$TARGETS_RC" "blocked" "Qwen was loaded after the targets run"
  exit 1
fi

for index in "${!METHODS[@]}"; do
  name="${METHODS[$index]}"
  need="${NEED_S[$index]}"
  now="$(date +%s)"
  remain=$((DEADLINE_EPOCH - now))
  if [ "$remain" -lt "$need" ]; then
    log "STOP before ${name}: remain=${remain}s need=${need}s. Current checkpoints stay as written."
    later="$index"
    while [ "$later" -lt "${#METHODS[@]}" ]; do
      record_method "${METHODS[$later]}" "skipped" ""
      later=$((later + 1))
    done
    refresh_status "$TARGETS_STATE" "$TARGETS_RC" "stopped" "skipped from ${name}"
    log "chain finished early toronto=$(toronto "$(date +%s)")"
    exit 0
  fi
  log "START edit method=${name} remain=${remain}s need=${need}s"
  refresh_status "$TARGETS_STATE" "$TARGETS_RC" "running" "method ${name}"
  run_screen "$EDIT_CONFIG" "$EDIT_RUN" --only "$name"
  method_rc=$?
  if [ "$method_rc" -eq 0 ]; then
    log "edit method=${name} exit=0"
    record_method "$name" "done" "$method_rc"
  else
    log "edit method=${name} exit=${method_rc}; continuing"
    record_method "$name" "failed" "$method_rc"
  fi
done

log "chain finished toronto=$(toronto "$(date +%s)")"
refresh_status "$TARGETS_STATE" "$TARGETS_RC" "done" "all edit methods attempted"
exit 0
