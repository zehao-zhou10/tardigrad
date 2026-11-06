#!/usr/bin/env bash
# Run a command while holding the repo-wide GPU lock.
#
# Usage:
#   experiments/distill/run_with_gpu_lock.sh <command> [args...]
#
# The lock file lives at the repo root (`.gpu-run.lock`).  If another GPU job
# already holds it this exits with status 2 instead of queueing, so launch
# orchestration can distinguish "busy" from "command failed".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LOCK_FILE="${GPU_LOCK_FILE:-$ROOT/.gpu-run.lock}"

if [[ $# -eq 0 ]]; then
  echo "error: no command supplied" >&2
  echo "usage: $0 <command> [args...]" >&2
  exit 64
fi

# fd 9 stays open across exec, so the lock is held for the command's lifetime.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "error: GPU lock $LOCK_FILE is held by another run; refusing to start" >&2
  exit 2
fi

exec "$@"
