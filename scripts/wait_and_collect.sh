#!/usr/bin/env bash
# Wait for a detached training container, then copy results back to the repo.
#
# Started by scripts/train_run.sh under setsid/nohup, so it keeps running if
# the terminal or agent session goes away. It waits through restart-policy
# restarts instead of returning on the first exit.
set -uo pipefail

NAME="${1:?usage: wait_and_collect.sh <container> <volume> <dest>}"
VOL="${2:?}"
DEST="${3:?}"

while true; do
  running=$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)
  restarting=$(docker inspect -f '{{.State.Restarting}}' "$NAME" 2>/dev/null || echo false)
  [ "$running" = "true" ] || [ "$restarting" = "true" ] || break
  sleep 15
done

rc=$(docker inspect -f '{{.State.ExitCode}}' "$NAME" 2>/dev/null || echo 0)
mkdir -p "$DEST/out"

docker logs "$NAME" > "$DEST/out/${NAME}.log" 2>&1 || true

docker run --rm -v "$VOL":/work alpine \
    sh -c 'cd /work && tar -cf - out dist configs/generated 2>/dev/null' 2>/dev/null \
  | tar -C "$DEST" -xf - 2>/dev/null || true

echo "$rc" > "$DEST/out/last_exit"
echo "container $NAME exited with $rc" >> "$DEST/out/watcher.log"
