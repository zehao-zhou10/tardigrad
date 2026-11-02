#!/usr/bin/env bash
# End-to-end distill smoke. Kills the first checkpoint once, then resumes.
#
# Does not stop, start, or reconfigure northlock-hq-llama-1.
# Fails if any required stage is missing.
#
#   scripts/run_e2e_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-experiments/distill/configs/screen-e2e-smoke.yaml}"
IMAGE="${TARDIGRAD_DISTILL_IMAGE:-tardigrad-distill:latest}"
VOL="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"
export TARDIGRAD_DISTILL_SYNC_RUNS="experiments/distill/runs/screen-e2e-smoke"
RUN_NAME="screen-e2e-smoke"
HOST_RUN="experiments/distill/runs/${RUN_NAME}"
LOG1="experiments/distill/runs/${RUN_NAME}-attempt1.log"
LOG2="experiments/distill/runs/${RUN_NAME}-attempt2.log"
STAGES="experiments/distill/runs/${RUN_NAME}-stages.txt"

mkdir -p experiments/distill/runs
: > "$STAGES"

# The screen also unloads in finally. This trap covers a killed container,
# which does not get to run that finally. It never reloads Qwen.
unload_qwen() {
  curl -sS -m 30 -X POST http://127.0.0.1:8080/models/unload \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen 3.8 27B UD-Q3_K_XL"}' >/dev/null || true
}
trap unload_qwen EXIT
stage() { echo "$(date +%s) STAGE name=$1 ${2:-}" | tee -a "$STAGES"; }

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running." >&2
  exit 1
fi

# Refuse anything that would select the llama server container.
refuse_llama() {
  local name="$1"
  case "$name" in
    *llama*)
      echo "refusing to touch container ${name}" >&2
      exit 1
      ;;
  esac
}

stage script_start "config=${CONFIG}"
rm -rf "$HOST_RUN"
docker volume create "$VOL" >/dev/null
docker run --rm -v "$VOL":/work alpine \
  rm -rf "/work/experiments/distill/runs/${RUN_NAME}"

stage screen_attempt1_start
set +e
scripts/run_distill.sh python -u -m experiments.distill.screen --config "$CONFIG" \
  > "$LOG1" 2>&1 &
pid=$!
set -e

deadline=$((SECONDS + 2700))
killed=0
cid=""
hit=""
while [ "$killed" -eq 0 ]; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "FAIL: no trainer checkpoint within 45 minutes" >&2
    if [ -n "${cid}" ]; then
      refuse_llama "$(docker inspect -f '{{.Name}}' "$cid" 2>/dev/null || echo none)"
      docker kill "$cid" >/dev/null 2>&1 || true
    fi
    wait "$pid" || true
    exit 1
  fi
  cid="$(docker ps -q --filter "ancestor=${IMAGE}" | head -n 1 || true)"
  if [ -n "$cid" ]; then
    name="$(docker inspect -f '{{.Name}}' "$cid")"
    refuse_llama "$name"
    hit="$(docker exec "$cid" sh -c "find /work/experiments/distill/runs/${RUN_NAME} -name trainer_state.json 2>/dev/null | head -n 1" || true)"
    if [ -n "$hit" ]; then
      sleep 1
      echo "killing distill container ${cid} at ${hit}"
      docker kill "$cid" >/dev/null
      killed=1
      break
    fi
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "FAIL: screen exited before a checkpoint was saved" >&2
    wait "$pid" || true
    tail -n 40 "$LOG1" || true
    exit 1
  fi
  sleep 1
done

set +e
wait "$pid"
rc1=$?
set -e
stage screen_attempt1_killed "exit=${rc1} checkpoint=${hit}"

# If the kill landed after merge, drop the merged model so --resume is required.
docker run --rm -v "$VOL":/work alpine sh -c "
hit='$hit'
train=\$(dirname \"\$(dirname \"\$hit\")\")
if [ -d \"\$train/merged\" ] || [ -d \"\$train/final\" ]; then
  rm -rf \"\$train/merged\" \"\$train/final\"
  echo removed_merged
fi
"

mkdir -p "$HOST_RUN"
python3 - <<PY
import json
from pathlib import Path
Path("$HOST_RUN").mkdir(parents=True, exist_ok=True)
Path("$HOST_RUN/resume.json").write_text(json.dumps({
    "killed": True,
    "container": "$cid",
    "checkpoint": "$hit",
}, indent=2) + "\n")
PY
# The screen run dir is replaced by the volume copy. Keep resume.json in the volume too.
docker run --rm -v "$VOL":/work -v "$PWD/$HOST_RUN/resume.json":/resume.json:ro alpine \
  sh -c "mkdir -p /work/experiments/distill/runs/${RUN_NAME} && cp /resume.json /work/experiments/distill/runs/${RUN_NAME}/resume.json"

stage screen_attempt2_start
scripts/run_distill.sh python -u -m experiments.distill.screen --config "$CONFIG" \
  > "$LOG2" 2>&1
stage screen_attempt2_done

# Volume copy can overwrite resume.json if the screen started from an empty file.
# Put the kill record back if the copy dropped it.
if [ ! -f "$HOST_RUN/resume.json" ]; then
  python3 - <<PY
import json
from pathlib import Path
Path("$HOST_RUN/resume.json").write_text(json.dumps({
    "killed": True,
    "container": "$cid",
    "checkpoint": "$hit",
}, indent=2) + "\n")
PY
fi

stage check_start
uv run python -m experiments.distill.e2e_check "$HOST_RUN" "$CONFIG" "$LOG1" "$LOG2" "$STAGES"
stage script_done

# One-time finalist harness, smoke slice only. The screen does not call this.
stage final_eval_smoke_start
scripts/final_eval.sh \
  --run smoke-e2e \
  --model instruct=HuggingFaceTB/SmolLM2-135M-Instruct \
  --limit 5 \
  --skip-decontam \
  --estimate-models 1 \
  > experiments/distill/runs/${RUN_NAME}-final-eval.log 2>&1
stage final_eval_smoke_done
echo "logs: $LOG1 $LOG2"
echo "stages: $STAGES"
