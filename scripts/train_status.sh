#!/usr/bin/env bash
# One-screen status for the most recent scripts/train_run.sh launch.
set -uo pipefail
cd "$(dirname "$0")/.."

NAME="${1:-$(cat out/last_run.txt 2>/dev/null || true)}"
if [ -z "$NAME" ]; then
  echo "no run recorded; pass a container name" >&2
  docker ps --format '{{.Names}}' | grep '^tardigrad-' || true
  exit 1
fi

if ! docker container inspect "$NAME" >/dev/null 2>&1; then
  echo "container $NAME no longer exists"
  [ -f "out/${NAME}.log" ] && tail -20 "out/${NAME}.log"
  [ -f out/last_exit ] && echo "exit: $(cat out/last_exit)"
  exit 0
fi

echo "run:       $NAME"
docker inspect -f 'status:     {{.State.Status}}   oom-killed: {{.State.OOMKilled}}' "$NAME"
docker inspect -f 'started:    {{.State.StartedAt}}' "$NAME"
[ "$(docker inspect -f '{{.State.Status}}' "$NAME")" = "exited" ] && \
  docker inspect -f 'exit code:  {{.State.ExitCode}}' "$NAME"

echo
echo "recent output:"
docker logs --tail 15 "$NAME" 2>&1 || true

echo
echo "checkpoints in volume:"
OUT_DIR="${TARDIGRAD_OUT_DIR:-$(cat out/last_out_dir.txt 2>/dev/null || echo out/pretrain)}"
docker run --rm -v "${TARDIGRAD_VOLUME:-tardigrad-work}":/work alpine \
  sh -c "ls -d /work/$OUT_DIR/step-* /work/$OUT_DIR/final 2>/dev/null | tail -6" || true
