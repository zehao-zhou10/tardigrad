#!/usr/bin/env bash
# Install a GGUF into a running llama.cpp server container and print the preset
# block to register it.
#
#   scripts/deploy_gguf.sh dist/tardigrad-f16.gguf --container llama --models-dir /models
#
# Without --container this only prints the preset, for a server running directly
# on the host or managed some other way.
set -euo pipefail

GGUF=""
CONTAINER=""
MODELS_DIR="/models"
NAME="TardiGrad 100M"
ALIAS="${TARDIGRAD_ALIAS:-TardiGrad 100M}"

while [ $# -gt 0 ]; do
  case "$1" in
    --container)  CONTAINER="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --preset)     NAME="$2"; shift 2 ;;
    --alias)      ALIAS="$2"; shift 2 ;;
    -h|--help)    sed -n '2,8p' "$0"; exit 0 ;;
    *)            GGUF="$1"; shift ;;
  esac
done

[ -n "$GGUF" ] || { echo "usage: $0 <file.gguf> [--container NAME] [--models-dir PATH]" >&2; exit 2; }
[ -f "$GGUF" ] || { echo "not found: $GGUF" >&2; exit 2; }

BASE="$(basename "$GGUF")"

if [ -n "$CONTAINER" ]; then
  docker cp "$GGUF" "$CONTAINER:$MODELS_DIR/$BASE"
  echo "copied to $CONTAINER:$MODELS_DIR/$BASE"
else
  echo "no --container given; copy the file to your server's model directory yourself:"
  echo "  $GGUF"
fi

cat <<EOF

Register it with your llama.cpp router by adding this block to its preset file:

[$NAME]
alias = $ALIAS
model = $MODELS_DIR/$BASE
ctx-size = 8192
n-gpu-layers = 99
jinja = 1
temperature = 0.6
top-k = 20
top-p = 0.95

Then restart the server. Any OpenAI-compatible client pointed at
http://<host>:8080/v1 will list "$ALIAS" in its model picker.
EOF
