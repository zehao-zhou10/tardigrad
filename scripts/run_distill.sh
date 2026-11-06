#!/usr/bin/env bash
# Run a GPU experiment command in the container (file name is legacy).
#
# The Docker daemon cannot bind-mount this checkout, so the repo is synced into
# a named volume.  Generated data, caches, runs, and HF downloads live in that
# volume between invocations; only code paths are re-synced each time.
#
#   scripts/run_distill.sh python -m experiments.distill.label_free_structure_search \
#       --config experiments/distill/configs/label-free-structure-fine-ultrawide.yaml \
#       --out-dir experiments/distill/runs/label-free-structure-fine-ultrawide
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${TARDIGRAD_DISTILL_IMAGE:-tardigrad-distill:latest}"
VOL="${TARDIGRAD_DISTILL_VOLUME:-tardigrad-distill}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building $IMAGE"
  docker build -f docker/Dockerfile.distill -t "$IMAGE" .
fi

docker volume create "$VOL" >/dev/null

# Repo -> volume.  Keep generated data, caches, runs, and HF downloads in the
# volume; they are expensive to regenerate and should survive code syncs.
tar -C "$PWD" \
    --exclude=.git \
    --exclude=.build \
    --exclude=out \
    --exclude=dist \
    --exclude=data \
    --exclude=.pytest_cache \
    --exclude=experiments/distill/runs \
    --exclude=experiments/distill/cache \
    --exclude=experiments/distill/data \
    -cf - . \
  | docker run --rm -i -v "$VOL":/work alpine \
      sh -c 'mkdir -p /work && tar -xf - -C /work'

GIT_HASH="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
export TARDIGRAD_GIT_HASH="$GIT_HASH"

TTY=()
if [ -t 0 ]; then TTY=(-it); fi

set +e
docker run --rm "${TTY[@]}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -v "$VOL":/work \
  -w /work \
  -e HF_HOME=/work/.cache/huggingface \
  -e PYTHONUNBUFFERED=1 \
  -e TARDIGRAD_GIT_HASH="${TARDIGRAD_GIT_HASH}" \
  "$IMAGE" "$@"
rc=$?
set -e

# Results -> host.  Best-effort: a failed copy should not hide the run status.
# TARDIGRAD_DISTILL_SYNC_RUNS limits the copy. The volume also holds older runs.
mkdir -p experiments/distill
SYNC_RUNS="${TARDIGRAD_DISTILL_SYNC_RUNS:-experiments/distill/runs}"
docker run --rm -v "$VOL":/work alpine \
  sh -c "cd /work && tar -cf - ${SYNC_RUNS} experiments/distill/data 2>/dev/null" 2>/dev/null \
  | tar -C "$PWD" -xf - 2>/dev/null || true

exit "$rc"
