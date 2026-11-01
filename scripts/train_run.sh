#!/usr/bin/env bash
# Launch a pretraining run that survives the terminal.
#
# This wraps the pieces that bit us on long runs:
#
#   * the Docker *client* dying does not kill training (detached container),
#   * tokenisation is capped at a sane worker count (the default
#     os.cpu_count()-1 path reached ~45 GB and OOM-killed the container),
#   * checkpoints are frequent enough to resume after a crash,
#   * a host-side watcher copies `out/`, `dist/`, and the log back when the
#     container exits, even if nobody is watching.
#
# Typical overnight run (~5-6 h on a 4090 for 1B tokens):
#
#     scripts/train_run.sh --tokens 1000000000
#
# Monitor:
#
#     scripts/train_status.sh
#     docker logs -f "$(cat out/last_run.txt)"
#
# Stop at any time:
#
#     docker stop -t 60 <container>
#
# SIGTERM is caught inside the container and a checkpoint is written to
# out/<run>/step-<n>/ before exit. `docker kill` cannot be caught; for that,
# the periodic --save-interval checkpoint is the fallback.
#
# Resume after a crash or a stop (the token/hour budget is the TOTAL run
# budget, not an additional amount):
#
#     scripts/train_run.sh --resume --hours 2
#
# Data is expected in the tardigrad-work volume: data/tokenizer/tokenizer.model and
# data/raw-full/{train,val}/*.txt. See README "Data" for how to build it.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${TARDIGRAD_IMAGE:-tardigrad-train:latest}"
VOL="${TARDIGRAD_VOLUME:-tardigrad-work}"
NAME="${TARDIGRAD_RUN_NAME:-tardigrad-$(date +%Y%m%d-%H%M%S)}"

HOURS=0
TOKENS=1000000000
SEQ=2048
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-512}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}"
TOKENIZE_WORKERS="${TARDIGRAD_TOKENIZE_WORKERS:-2}"
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"
EVAL_INTERVAL="${EVAL_INTERVAL:-500}"
OUT_DIR="${OUT_DIR:-out/pretrain}"
RESUME=0
FRESH=0
DETACH=1
FREE_GPU=1

usage() {
  sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Flags:
  --tokens N              token budget (default 1e9)
  --hours N               wall-clock budget; tokens = N * 3600 * TARDIGRAD_TOKENS_PER_SEC (default 6000)
  --name NAME             container name (default tardigrad-<timestamp>)
  --resume                continue from the latest checkpoint in OUT_DIR
  --fresh                 delete OUT_DIR and tokenised caches first
  --no-free-gpu           do not unload other GPU models first (default: unload)
  --foreground            stay attached instead of detaching
  --tokenize-workers N    litgpt tokenisation workers (default 2)
  --micro-batch-size N    default 16
  --global-batch-size N   default 512
  --save-interval N       steps between checkpoints (default auto: ~10% of steps, max 50)
  --eval-interval N       steps between validation runs (default 500)
  --out-dir PATH          default out/pretrain
  -h, --help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tokens) TOKENS="$2"; shift 2 ;;
    --hours) HOURS="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --fresh) FRESH=1; shift ;;
    --no-free-gpu) FREE_GPU=0; shift ;;
    --foreground) DETACH=0; shift ;;
    --tokenize-workers) TOKENIZE_WORKERS="$2"; shift 2 ;;
    --micro-batch-size) MICRO_BATCH_SIZE="$2"; shift 2 ;;
    --global-batch-size) GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
    --eval-interval) EVAL_INTERVAL="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [ "$HOURS" != 0 ]; then
  TOKENS=$(( HOURS * 3600 * ${TARDIGRAD_TOKENS_PER_SEC:-6000} ))
  echo "wall clock: ${HOURS}h -> ${TOKENS} tokens at ${TARDIGRAD_TOKENS_PER_SEC:-6000} tok/s"
fi

TOKENS_PER_STEP=$((GLOBAL_BATCH_SIZE * SEQ))
STEPS=$(( (TOKENS + TOKENS_PER_STEP - 1) / TOKENS_PER_STEP ))

if [ "$RESUME" = 0 ]; then
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    echo "container $NAME already exists; pass --name, or remove it:" >&2
    echo "  docker rm -f $NAME" >&2
    exit 1
  fi
else
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = "true" ]; then
      echo "container $NAME is still running; refusing to resume" >&2
      exit 1
    fi
    docker rm -f "$NAME" >/dev/null
  fi
fi

gpu_used_mib() {
  docker run --rm --gpus all "$IMAGE" nvidia-smi \
      --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | tr -d ' '
}

free_gpu() {
  # Kill any orphaned tardigrad container first; those are the usual culprit.
  local stale
  stale=$(docker ps -q --filter ancestor="$IMAGE" 2>/dev/null || true)
  if [ -n "$stale" ]; then
    echo "stopping orphaned tardigrad container(s): $(echo "$stale" | tr '\n' ' ')"
    echo "$stale" | xargs -r docker stop >/dev/null 2>&1 || true
  fi
  # The tardigrad test server is ours and small, but stop it too so the card is
  # genuinely empty before a run.
  docker ps -q --filter name=tardigrad-test-server 2>/dev/null | xargs -r docker stop >/dev/null 2>&1 || true

  stale=$(docker ps -aq --filter ancestor="$IMAGE" 2>/dev/null || true)
  if [ -n "$stale" ]; then
    echo "$stale" | xargs -r docker rm -f >/dev/null 2>&1 || true
  fi

  # Unload models from the llama router. This frees VRAM without stopping the
  # server, and leaves OWUI able to reload a model later.
  local url="${TARDIGRAD_LLAMA_URL:-http://172.22.0.1:8080}"
  python3 - "$url" <<'PYUNLOAD' || true
import json, sys, urllib.request
url = sys.argv[1].rstrip("/")
try:
    payload = json.load(urllib.request.urlopen(url + "/v1/models", timeout=3))
except Exception:
    sys.exit(0)
for item in payload.get("data", []):
    model = item.get("id")
    if not model:
        continue
    req = urllib.request.Request(
        url + "/models/unload",
        data=json.dumps({"model": model}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=10).read()
        print(f"unloaded {model}")
    except Exception as exc:
        print(f"could not unload {model}: {exc}", file=sys.stderr)
PYUNLOAD

  sleep 2
  local used
  used=$(gpu_used_mib)
  if [ -n "$used" ] && [ "$used" -gt "${GPU_FREE_MIB:-512}" ] 2>/dev/null; then
    echo "GPU still has ${used} MiB in use; refusing to start" >&2
    docker run --rm --gpus all "$IMAGE" nvidia-smi >&2 || true
    exit 1
  fi
  echo "GPU free: ${used:-0} MiB used"
}

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building $IMAGE"
  docker build -f docker/Dockerfile.train -t "$IMAGE" .
fi

if [ "$FREE_GPU" = 1 ]; then
  free_gpu
fi

# repo -> volume (same bridge as run_gpu.sh: the daemon cannot see this tree)
docker volume create "$VOL" >/dev/null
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

if [ "$FRESH" = 1 ]; then
  echo "removing $OUT_DIR and tokenised caches"
  docker run --rm -v "$VOL":/work alpine sh -c \
    "rm -rf /work/$OUT_DIR /work/data/raw-full/train/train /work/data/raw-full/val/val"
fi

# Fail fast, before spending an hour tokenising.
if ! docker run --rm -v "$VOL":/work "$IMAGE" bash -c '
    test -f data/tokenizer/tokenizer.model || { echo "missing data/tokenizer/tokenizer.model" >&2; exit 1; }
    compgen -G "data/raw-full/train/*.txt" >/dev/null || { echo "missing data/raw-full/train/*.txt" >&2; exit 1; }
    compgen -G "data/raw-full/val/*.txt" >/dev/null || { echo "missing data/raw-full/val/*.txt" >&2; exit 1; }
  '; then
  echo "build the corpus and tokenizer first (README: Data)" >&2
  exit 1
fi

RESUME_FLAG=()
if [ "$RESUME" = 1 ]; then
  RESUME_FLAG=(--resume)
fi
SAVE_ARGS=()
if [ "$SAVE_INTERVAL" -gt 0 ]; then
  SAVE_ARGS=(--save-interval "$SAVE_INTERVAL")
fi

echo "run:    $NAME"
echo "tokens: $TOKENS  ($STEPS steps x $TOKENS_PER_STEP)"
echo "out:    $OUT_DIR  (inside volume $VOL)"
if [ "$SAVE_INTERVAL" -gt 0 ]; then
  echo "ckpt:   every $SAVE_INTERVAL steps"
else
  echo "ckpt:   auto (about every $(( STEPS / 10 > 0 ? STEPS / 10 : 1 )) steps, max 50)"
fi

TTY=()
[ -t 0 ] && [ "$DETACH" = 0 ] && TTY=(-it)
DETACH_FLAG=()
[ "$DETACH" = 1 ] && DETACH_FLAG=(-d)

set +e
docker run "${TTY[@]}" "${DETACH_FLAG[@]}" \
  --name "$NAME" \
  --stop-timeout 60 \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -v "$VOL":/work \
  -w /work \
  -e TARDIGRAD_TOKENIZE_WORKERS="$TOKENIZE_WORKERS" \
  -e OMP_NUM_THREADS=4 \
  "$IMAGE" \
  bash scripts/train.sh \
    --max-steps "$STEPS" \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" \
    "${SAVE_ARGS[@]}" \
    --eval-interval "$EVAL_INTERVAL" \
    --out-dir "$OUT_DIR" \
    "${RESUME_FLAG[@]}"
rc=$?
set -e

if [ "$DETACH" = 1 ]; then
  mkdir -p out
  echo "$NAME" > out/last_run.txt
  echo "$OUT_DIR" > out/last_out_dir.txt
  setsid nohup bash scripts/wait_and_collect.sh "$NAME" "$VOL" "$PWD" \
    > out/watcher.log 2>&1 < /dev/null &
  echo $! > out/watcher.pid
  echo
  echo "detached. monitor with:"
  echo "  scripts/train_status.sh"
  echo "  docker logs -f $NAME"
  exit 0
fi

exit "$rc"
