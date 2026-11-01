#!/usr/bin/env bash
# Wait for a detached training container, then copy results back to the repo.
#
# Started by scripts/train_run.sh under setsid/nohup, so it keeps running if
# the terminal or agent session goes away.
set -uo pipefail

NAME="${1:?usage: wait_and_collect.sh <container> <volume> <dest>}"
VOL="${2:?}"
DEST="${3:?}"

rc=$(docker wait "$NAME")
mkdir -p "$DEST/out"

# Full container log, so a crash is diagnosable after the container is gone.
docker logs "$NAME" > "$DEST/out/${NAME}.log" 2>&1 || true

# Results only: checkpoints, exports, generated configs.
docker run --rm -v "$VOL":/work alpine \
    sh -c 'cd /work && tar -cf - out dist configs/generated 2>/dev/null' 2>/dev/null \
  | tar -C "$DEST" -xf - 2>/dev/null || true

echo "$rc" > "$DEST/out/last_exit"
echo "container $NAME exited with $rc" >> "$DEST/out/watcher.log"
