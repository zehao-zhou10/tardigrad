#!/usr/bin/env bash
# Run an edit-track job in the existing distill image.
#
# The worktree is bind-mounted. The shared tardigrad-distill volume is
# not mounted. A private cache is seeded from that volume, read-only.
# This script does not stop, start, load, or unload northlock-hq-llama-1.
#
#   scripts/run_edit_job.sh test
#   scripts/run_edit_job.sh smoke [config]
#   scripts/run_edit_job.sh run [config] [out-dir-name]
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-test}"
IMAGE="${TARDIGRAD_DISTILL_IMAGE:-tardigrad-distill:latest}"
CACHE_VOL="${TARDIGRAD_EDIT_CACHE:-tardigrad-edit-cache}"
SRC_VOL="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"
NAME="${TARDIGRAD_EDIT_NAME:-tardigrad-edit-job}"
OUT_NAME="${3:-}"

refuse_llama() {
  local label="$1"
  case "$label" in
    *llama*)
      echo "refusing to touch container ${label}" >&2
      exit 1
      ;;
  esac
}
refuse_llama "$NAME"
refuse_llama "$IMAGE"
refuse_llama "$CACHE_VOL"

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running." >&2
  exit 1
fi

docker volume create "$CACHE_VOL" >/dev/null
docker run --rm \
  -v "${SRC_VOL}:/src:ro" \
  -v "${CACHE_VOL}:/dst" \
  alpine sh -c '
    set -e
    mkdir -p /dst/huggingface/hub /dst/huggingface/datasets
    copy_if() {
      if [ -e "$1" ] && [ ! -e "$2" ]; then
        mkdir -p "$(dirname "$2")"
        cp -a "$1" "$2"
      fi
    }
    copy_if /src/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct \
      /dst/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct
    copy_if /src/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M \
      /dst/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M
    for name in \
      datasets--gsm8k \
      datasets--openai--gsm8k \
      datasets--allenai--ai2_arc \
      datasets--ai2_arc
    do
      copy_if "/src/.cache/huggingface/hub/${name}" "/dst/huggingface/hub/${name}"
    done
    if [ -d /src/.cache/huggingface/datasets ]; then
      for name in gsm8k openai___gsm8k allenai___ai2_arc ai2_arc; do
        if [ -d "/src/.cache/huggingface/datasets/${name}" ]; then
          copy_if "/src/.cache/huggingface/datasets/${name}" "/dst/huggingface/datasets/${name}"
        fi
      done
    fi
  '

GPU_ARGS=()
ENV_ARGS=(-e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)
DOCKER_EXTRA=()
if [ "$MODE" = "smoke" ] || [ "$MODE" = "run" ]; then
  GPU_ARGS=(--gpus all --ipc=host --shm-size=16g)
  ENV_ARGS=(-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)
  DOCKER_BIN="$(command -v docker)"
  DOCKER_EXTRA=(
    -v /var/run/docker.sock:/var/run/docker.sock
    --add-host=host.docker.internal:host-gateway
  )
  if [ -n "$DOCKER_BIN" ] && [ -x "$DOCKER_BIN" ]; then
    DOCKER_EXTRA+=(-v "${DOCKER_BIN}:/usr/bin/docker:ro")
  fi
fi

if [ "$MODE" = "test" ]; then
  CMD=(python -m pytest tests/test_edit.py -q)
elif [ "$MODE" = "smoke" ]; then
  CONFIG="${2:-experiments/distill/configs/screen-edit-smoke.yaml}"
  CMD=(python -u -m experiments.distill.edit_factor --config "$CONFIG")
elif [ "$MODE" = "run" ]; then
  CONFIG="${2:-experiments/distill/configs/screen-stage1-proposer.yaml}"
  RUN_NAME="$(basename "${CONFIG%.yaml}")"
  RUN_DIR="experiments/distill/runs/${OUT_NAME:-$RUN_NAME}"
  rm -rf "$RUN_DIR/edit_proposer" "$RUN_DIR/importance_map" "$RUN_DIR/_edit_cache" "$RUN_DIR/baseline" 2>/dev/null || true
  mkdir -p "$RUN_DIR"
  echo "=== job start $(date -Is) git=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) ===" | tee "$RUN_DIR/job.log"
  CMD=(python -u -m experiments.distill.edit_factor --config "$CONFIG" --out-dir "$RUN_DIR")
else
  echo "usage: scripts/run_edit_job.sh test|smoke|run [config] [out-dir-name]" >&2
  exit 2
fi

set +e
docker run --rm --name "$NAME" \
  "${GPU_ARGS[@]}" \
  "${DOCKER_EXTRA[@]}" \
  -v "$PWD":/work \
  -v "${CACHE_VOL}:/cache" \
  -w /work \
  -e HF_HOME=/cache/huggingface \
  -e PYTHONPATH=/work/src:/work \
  -e PYTHONUNBUFFERED=1 \
  -e TARDIGRAD_FORCE_EDIT=1 \
  -e TARDIGRAD_OPENCODE_CONTAINER="${TARDIGRAD_OPENCODE_CONTAINER:-zehao-ai-opencode-1}" \
  "${ENV_ARGS[@]}" \
  "$IMAGE" "${CMD[@]}"
rc=$?
set -e

if [ "$MODE" = "run" ]; then
  CONFIG="${2:-experiments/distill/configs/screen-stage1-proposer.yaml}"
  RUN_NAME="$(basename "${CONFIG%.yaml}")"
  RUN_DIR="experiments/distill/runs/${OUT_NAME:-$RUN_NAME}"
  echo "$rc" >"$RUN_DIR/job.exit"
  echo "=== job end exit=$rc ===" >>"$RUN_DIR/job.log"
fi
exit "$rc"
