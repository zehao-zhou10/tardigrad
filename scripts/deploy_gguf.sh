#!/usr/bin/env bash
# Copy a GGUF into the running llama.cpp server and print the preset to add.
#
# The llama runtime lives under C:\Users\realu\AppData\Local\northlock-hq\llama-runtime
# and is bind-mounted into northlock-hq-llama-1, so docker cp lands it on the
# Windows side without this container needing a Windows path.
set -euo pipefail

GGUF="${1:?usage: deploy_gguf.sh <file.gguf> [preset-name]}"
NAME="${2:-wren 100M}"
ALIAS="${3:-wren:100m}"
CTR="${LLAMA_CONTAINER:-northlock-hq-llama-1}"

BASE="$(basename "$GGUF")"
docker cp "$GGUF" "$CTR:/root/llama-runtime/models/$BASE"

cat <<EOF

Copied to /root/llama-runtime/models/$BASE

Append this block to C:\\Users\\realu\\AppData\\Local\\northlock-hq\\llama-runtime\\wsl-models.ini
(back it up first), then: docker restart $CTR

[$NAME]
alias = $ALIAS
model = /root/llama-runtime/models/$BASE
ctx-size = 8192
n-gpu-layers = 99
device = CUDA0
jinja = 1
temperature = 0.6
top-k = 20
top-p = 0.95

Then $ALIAS appears in Open WebUI at http://localhost:3000
EOF
