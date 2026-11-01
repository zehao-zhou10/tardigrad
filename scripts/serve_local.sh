#!/usr/bin/env bash
# Serve a GGUF in a throwaway llama.cpp container, exposing an OpenAI-compatible
# endpoint. Useful for testing a checkpoint without touching a shared router.
#
#   scripts/serve_local.sh dist/tardigrad-f16.gguf 8081
#
# The model file is passed through a named volume because the Docker daemon
# cannot see this container's filesystem (see scripts/run_gpu.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${1:?usage: serve_local.sh <file.gguf> [port] [alias]}"
PORT="${2:-8081}"
ALIAS="${3:-TardiGrad-100M}"
VOL="${TARDIGRAD_MODELS_VOLUME:-tardigrad-models}"
# The plain :server tag is a CPU build; --gpus all would be silently ignored.
IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"

docker volume create "$VOL" >/dev/null
tar -C "$(dirname "$GGUF")" -cf - "$(basename "$GGUF")" \
  | docker run --rm -i -v "$VOL":/models alpine sh -c 'tar -xf - -C /models'

echo "serving $(basename "$GGUF") as $ALIAS on http://localhost:$PORT/v1"
exec docker run --rm --gpus all \
  -v "$VOL":/models \
  -p "$PORT":8080 \
  "$IMAGE" \
    -m "/models/$(basename "$GGUF")" \
    --host 0.0.0.0 --port 8080 \
    --alias "$ALIAS" \
    -c 4096 -ngl 99
