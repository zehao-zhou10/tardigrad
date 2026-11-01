#!/usr/bin/env bash
# Run a command in the GPU training container with the repo mounted at /work.
#
#   scripts/run_gpu.sh python scripts/make_litgpt_config.py
#   scripts/run_gpu.sh bash scripts/train.sh
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${WREN_IMAGE:-wren-train:latest}"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -f docker/Dockerfile.train -t "$IMAGE" .
fi

TTY=()
if [ -t 0 ]; then TTY=(-it); fi

exec docker run --rm "${TTY[@]}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -v "$PWD":/work \
  -w /work \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "$IMAGE" "$@"
