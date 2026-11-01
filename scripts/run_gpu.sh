#!/usr/bin/env bash
# Run a command in the GPU training container.
#
# The Docker daemon lives in a different WSL distro and cannot see this
# container's filesystem, so `-v "$PWD":/work` silently mounts an empty
# directory. We bridge through a named volume instead: tar the tree in, run,
# then copy results back.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${TARDIGRAD_IMAGE:-tardigrad-train:latest}"
VOL="${TARDIGRAD_VOLUME:-tardigrad-work}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -f docker/Dockerfile.train -t "$IMAGE" .
fi

docker volume create "$VOL" >/dev/null

# --- repo -> volume -------------------------------------------------------
# Exclude things that are either huge or owned by the volume between runs.
tar -C "$PWD" \
    --exclude=.git \
    --exclude=.build \
    --exclude=data/raw \
    --exclude=data/raw-full \
    --exclude=data/cache \
    --exclude=out \
    --exclude=checkpoints \
    --exclude=dist \
    -cf - . \
  | docker run --rm -i -v "$VOL":/work alpine \
      sh -c 'mkdir -p /work && tar -xf - -C /work'

# --- llama.cpp inside the volume (needed by the export step) --------------
docker run --rm -v "$VOL":/work alpine sh -c '
  [ -f /work/.build/llama.cpp/convert_hf_to_gguf.py ] && exit 0
  apk add --no-cache git >/dev/null 2>&1 || true
  git clone --depth 1 https://github.com/ggml-org/llama.cpp /work/.build/llama.cpp >/dev/null 2>&1
' || echo "warning: could not fetch llama.cpp into the volume"

# --- run ------------------------------------------------------------------
TTY=()
if [ -t 0 ]; then TTY=(-it); fi

set +e
docker run --rm "${TTY[@]}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -v "$VOL":/work \
  -w /work \
  -v /var/run/docker.sock:/var/run/docker.sock \
  "$IMAGE" "$@"
rc=$?
set -e

# --- volume -> repo (results only) ---------------------------------------
mkdir -p out dist configs/generated
docker run --rm -v "$VOL":/work alpine \
  sh -c 'cd /work && tar -cf - out dist configs/generated 2>/dev/null' 2>/dev/null \
  | tar -C "$PWD" -xf - 2>/dev/null || true

exit "$rc"
