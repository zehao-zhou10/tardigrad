#!/usr/bin/env bash
# One-time finalist evaluation. A distill screen must not call this script.
#
# lighteval 0.11.0 lives in a virtualenv on the distill volume. This script
# does not rebuild the distill image and does not install into that image.
#
#   scripts/final_eval.sh --run smoke --limit 20 --skip-decontam \
#       --model instruct=HuggingFaceTB/SmolLM2-135M-Instruct
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${TARDIGRAD_DISTILL_SCREEN:-}" = "1" ]; then
  echo "This is a one-time finalist evaluation. A distill screen must not call it." >&2
  exit 2
fi

IMAGE="${TARDIGRAD_DISTILL_IMAGE:-tardigrad-distill:latest}"
VOL="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "missing image $IMAGE" >&2
  exit 1
fi

docker volume create "$VOL" >/dev/null

# Code only. Leave runs, caches, and the lighteval virtualenv on the volume.
tar -C "$PWD" \
    --exclude=.git \
    --exclude=.venv \
    --exclude=.build \
    --exclude=out \
    --exclude=dist \
    --exclude=data \
    --exclude=.pytest_cache \
    --exclude=experiments/distill/runs \
    --exclude=experiments/distill/cache \
    --exclude=experiments/distill/data \
    --exclude=experiments/distill/final_eval \
    -cf - . \
  | docker run --rm -i -v "$VOL":/work alpine \
      sh -c 'mkdir -p /work && tar -xf - -C /work'

if ! docker run --rm -v "$VOL":/work "$IMAGE" test -x /work/.venv-lighteval/bin/python; then
  echo "lighteval virtualenv is missing at /work/.venv-lighteval" >&2
  echo "Create it in the volume with lighteval==0.11.0. Do not install it into the image." >&2
  exit 1
fi

# IFEval pulls the extended task package, which imports emoji. Keep the pin
# in the side virtualenv. Do not install it into the distill image.
if ! docker run --rm -v "$VOL":/work "$IMAGE" \
    /work/.venv-lighteval/bin/python -c 'import emoji' >/dev/null 2>&1; then
  docker run --rm -v "$VOL":/work "$IMAGE" \
    /work/.venv-lighteval/bin/pip install 'emoji==2.16.0'
fi

GIT_HASH="$(git rev-parse HEAD 2>/dev/null || echo unknown)"

set +e
docker run --rm \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -v "$VOL":/work \
  -w /work \
  -e HF_HOME=/work/.cache/huggingface \
  -e PYTHONUNBUFFERED=1 \
  -e TARDIGRAD_GIT_HASH="${GIT_HASH}" \
  "$IMAGE" /work/.venv-lighteval/bin/python -m experiments.distill.final_eval "$@"
rc=$?
set -e

mkdir -p experiments/distill
docker run --rm -v "$VOL":/work alpine \
  sh -c 'cd /work && tar -cf - experiments/distill/final_eval 2>/dev/null' \
  | tar -C "$PWD" -xf - || true

exit "$rc"
