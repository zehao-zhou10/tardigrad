#!/usr/bin/env bash
# Keep the latest TardiGrad checkpoint available through a dedicated
# llama.cpp server, so Open WebUI always has a model to talk to.
#
# The training run writes litgpt checkpoints into the tardigrad-work volume.
# This script watches that volume, exports a complete checkpoint to GGUF in
# the tardigrad-models volume, and restarts a dedicated `tardigrad-live`
# llama.cpp container with a stable alias.
#
# OWUI only needs one OpenAI connection:
#
#     http://172.22.0.1:8081/v1     (any non-empty API key)
#     model: TardiGrad live
#
# 172.22.0.1 is the gateway of OWUI's northlock-hq_default network. From the
# host itself use http://localhost:8081/v1 instead.
#
# CPU serving is the default: a 100M model is cheap on CPU and it leaves the
# 4090 entirely to training. Pass --gpu to use llama.cpp's CUDA image instead
# (it fits, but inference and training then share the GPU).
#
# Usage:
#   scripts/live_serve.sh start [options]       # background watcher
#   scripts/live_serve.sh stop [--server]       # stop watcher (and server)
#   scripts/live_serve.sh status [options]      # one-screen state
#   scripts/live_serve.sh once [options]        # one export/serve cycle
#   scripts/live_serve.sh serve [options]       # (re)start server from latest GGUF
#   scripts/live_serve.sh seed FILE.gguf [opts] # install an existing GGUF
#   scripts/live_serve.sh watch [options]       # foreground watcher
#
# Common options:
#   --port N              host port (default 8081)
#   --alias NAME          model alias in OWUI (default "TardiGrad live")
#   --gpu / --cpu         serve on GPU / CPU (default CPU)
#   --threads N           CPU threads for llama.cpp (default 4)
#   --ctx N               context size (default 2048, the model's limit)
#   --interval N          poll seconds (default 30)
#   --min-interval N      minimum seconds between exports (default 300)
#   --min-step N          do not publish checkpoints below this step (default 0)
#   --stable-sec N        require checkpoint mtime this old (default 10)
#   --out-dir PATH        checkpoint dir inside the volume (default out/pretrain)
#   --work-volume NAME    (default tardigrad-work)
#   --models-volume NAME  (default tardigrad-models)
#   --train-image NAME    exporter image (default tardigrad-train:latest)
#   --llama-image NAME    CPU server image (default llama.cpp:server)
#   --container NAME      live server container (default tardigrad-live)
#   --timeout N           health-check seconds (default 60)
#   --probe-hosts "A B"   hosts used to health-check the published port
#                         (default "172.22.0.1 host.docker.internal 127.0.0.1")
#   --force               ignore the export throttle
#   --export-only         with `once`, do not (re)start the server
#   --no-rollback         do not fall back to the previous GGUF on failure
#
# Examples:
#   scripts/live_serve.sh start
#   scripts/live_serve.sh start --min-step 200 --threads 8
#   scripts/live_serve.sh seed dist/tardigrad-100m.gguf
#   scripts/live_serve.sh status
#   scripts/live_serve.sh stop --server
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."
SCRIPT_PATH="$SCRIPT_DIR/$(basename "$0")"

usage() { sed -n '2,59p' "$0" | sed 's/^# \{0,1\}//'; }

CMD="${1:-}"
if [ -z "$CMD" ] || [ "$CMD" = "-h" ] || [ "$CMD" = "--help" ]; then
  usage
  [ -n "$CMD" ] && exit 0
  exit 2
fi
shift

SEED_FILE=""
if [ "$CMD" = "seed" ]; then
  SEED_FILE="${1:-}"
  [ -n "$SEED_FILE" ] || { echo "seed requires a .gguf file" >&2; exit 2; }
  shift
fi

OPTS=("$@")

POLL=30
MIN_INTERVAL=300
MIN_STEP=0
STABLE_SEC=10
PORT=8081
ALIAS="TardiGrad live"
CTX=2048
THREADS=4
USE_GPU=0
WORK_VOL="tardigrad-work"
MODELS_VOL="tardigrad-models"
TRAIN_IMAGE="tardigrad-train:latest"
LLAMA_CPU_IMAGE="ghcr.io/ggml-org/llama.cpp:server"
LLAMA_GPU_IMAGE="ghcr.io/ggml-org/llama.cpp:server-cuda"
CONTAINER="tardigrad-live"
OUT_DIR="out/pretrain"
LOG="out/live_serve.log"
STATE="out/live_serve.state"
PIDFILE="out/live_serve.pid"
LOCKDIR="out/live_serve.lock"
EXPORT_CPUS=4
HEALTH_TIMEOUT=60
PROBE_HOSTS="${LIVE_SERVE_PROBE_HOSTS:-172.22.0.1 host.docker.internal 127.0.0.1}"
FORCE=0
EXPORT_ONLY=0
ROLLBACK=1
STOP_SERVER=0

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --alias) ALIAS="${2:?--alias needs a value}"; shift 2 ;;
    --gpu) USE_GPU=1; shift ;;
    --cpu) USE_GPU=0; shift ;;
    --threads) THREADS="${2:?--threads needs a value}"; shift 2 ;;
    --ctx) CTX="${2:?--ctx needs a value}"; shift 2 ;;
    --interval) POLL="${2:?--interval needs a value}"; shift 2 ;;
    --min-interval) MIN_INTERVAL="${2:?--min-interval needs a value}"; shift 2 ;;
    --min-step) MIN_STEP="${2:?--min-step needs a value}"; shift 2 ;;
    --stable-sec) STABLE_SEC="${2:?--stable-sec needs a value}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?--out-dir needs a value}"; shift 2 ;;
    --work-volume) WORK_VOL="${2:?--work-volume needs a value}"; shift 2 ;;
    --models-volume) MODELS_VOL="${2:?--models-volume needs a value}"; shift 2 ;;
    --train-image) TRAIN_IMAGE="${2:?--train-image needs a value}"; shift 2 ;;
    --llama-image) LLAMA_CPU_IMAGE="${2:?--llama-image needs a value}"; shift 2 ;;
    --llama-gpu-image) LLAMA_GPU_IMAGE="${2:?--llama-gpu-image needs a value}"; shift 2 ;;
    --container) CONTAINER="${2:?--container needs a value}"; shift 2 ;;
    --log) LOG="${2:?--log needs a value}"; shift 2 ;;
    --state) STATE="${2:?--state needs a value}"; shift 2 ;;
    --pidfile) PIDFILE="${2:?--pidfile needs a value}"; shift 2 ;;
    --export-cpus) EXPORT_CPUS="${2:?--export-cpus needs a value}"; shift 2 ;;
    --timeout) HEALTH_TIMEOUT="${2:?--timeout needs a value}"; shift 2 ;;
    --probe-hosts) PROBE_HOSTS="${2:?--probe-hosts needs a value}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --export-only) EXPORT_ONLY=1; shift ;;
    --no-rollback) ROLLBACK=0; shift ;;
    --server) STOP_SERVER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die() { echo "$*" >&2; exit 1; }

ensure_volumes() {
  docker volume inspect "$WORK_VOL" >/dev/null 2>&1 \
    || die "Docker volume '$WORK_VOL' does not exist"
  docker volume inspect "$MODELS_VOL" >/dev/null 2>&1 \
    || docker volume create "$MODELS_VOL" >/dev/null
}

have_latest() {
  docker run --rm -v "$MODELS_VOL":/models alpine \
    test -f /models/tardigrad-latest.gguf >/dev/null 2>&1
}

have_previous() {
  docker run --rm -v "$MODELS_VOL":/models alpine \
    test -f /models/tardigrad-previous.gguf >/dev/null 2>&1
}

# Print "<mtime>\t<step>\t<absolute path>" for the newest complete checkpoint.
# The mtime is the lit_model.pth mtime, so `final` only wins when it is newer
# than the latest step directory (which is the normal case).
find_latest_checkpoint() {
  docker run --rm \
    -e OUT_DIR="$OUT_DIR" \
    -e STABLE_SEC="$STABLE_SEC" \
    -v "$WORK_VOL":/work \
    alpine sh -c '
      now=$(date +%s)
      for d in /work/"$OUT_DIR"/step-* /work/"$OUT_DIR"/final; do
        [ -d "$d" ] || continue
        [ -f "$d/lit_model.pth" ] || continue
        [ -f "$d/model_config.yaml" ] || continue
        [ -f "$d/tokenizer.model" ] || continue
        age=$(( now - $(stat -c %Y "$d/lit_model.pth") ))
        [ "$age" -ge "$STABLE_SEC" ] || continue
        base=$(basename "$d")
        case "$base" in
          step-*) n=$(echo "${base#step-}" | sed "s/^0*//"); [ -n "$n" ] || n=0 ;;
          final) n=999999999 ;;
          *) continue ;;
        esac
        printf "%s\t%s\t%s\n" "$(stat -c %Y "$d/lit_model.pth")" "$n" "$d"
      done | sort -k1,1n -k2,2n | tail -1
    '
}

read_state() {
  LAST_EXPORT=0
  STATE_MTIME=""
  STATE_PATH=""
  if [ -f "$STATE" ]; then
    IFS=$'\t' read -r LAST_EXPORT STATE_MTIME _STATE_STEP STATE_PATH < "$STATE" || true
  fi
  LAST_EXPORT="${LAST_EXPORT:-0}"
}

write_state() {
  local mtime="$1" step="$2" path="$3"
  mkdir -p "$(dirname "$STATE")"
  printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$mtime" "$step" "$path" > "$STATE.tmp"
  mv -f "$STATE.tmp" "$STATE"
}

probe_url() {
  local host
  for host in $PROBE_HOSTS; do
    if curl -fsS --max-time 2 "http://${host}:${PORT}/v1/models" >/dev/null 2>&1; then
      printf 'http://%s:%s' "$host" "$PORT"
      return 0
    fi
  done
  return 1
}

health_check_quick() {
  probe_url >/dev/null
}

health_check() {
  local i=0 url=""
  while [ "$i" -lt "$HEALTH_TIMEOUT" ]; do
    if url=$(probe_url); then
      log "server healthy on ${url}/v1"
      return 0
    fi
    i=$((i + 1))
    sleep 1
  done
  log "server failed health check after ${HEALTH_TIMEOUT}s"
  docker logs --tail 40 "$CONTAINER" >>"$LOG" 2>&1 || true
  return 1
}

start_server() {
  local image="$LLAMA_CPU_IMAGE" gpu_args=() extra=()
  if [ "$USE_GPU" = 1 ]; then
    image="$LLAMA_GPU_IMAGE"
    gpu_args=(--gpus all)
    extra=(-ngl 99)
  else
    extra=(-t "$THREADS")
  fi

  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  log "starting $CONTAINER ($image) on host port $PORT, alias '$ALIAS'"
  if ! docker run -d --name "$CONTAINER" --restart unless-stopped \
      "${gpu_args[@]}" \
      -v "$MODELS_VOL":/models \
      -p "$PORT":8080 \
      "$image" \
      -m /models/tardigrad-latest.gguf \
      --host 0.0.0.0 --port 8080 \
      --alias "$ALIAS" \
      -c "$CTX" \
      "${extra[@]}" >>"$LOG" 2>&1; then
    log "failed to start $CONTAINER"
    return 1
  fi
  health_check
}

# Start the server from the latest GGUF. On failure, fall back to the previous
# GGUF if one exists.
serve_latest() {
  if ! have_latest; then
    log "no tardigrad-latest.gguf yet"
    return 1
  fi
  if start_server; then
    return 0
  fi
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  if [ "$ROLLBACK" = 1 ] && have_previous; then
    log "new GGUF failed; rolling back to previous"
    docker run --rm -v "$MODELS_VOL":/models alpine \
      sh -c 'cp -f /models/tardigrad-previous.gguf /models/tardigrad-latest.gguf'
    if start_server; then
      log "rolled back to previous GGUF"
      return 1
    fi
  fi
  log "no working GGUF; server is stopped"
  return 1
}

export_checkpoint() {
  local mtime="$1" step="$2" path="$3"
  local tmp="/models/.tmp-${step}-$$.gguf"

  log "exporting $path (step $step)"
  if ! docker run --rm --cpus "$EXPORT_CPUS" \
      -v "$WORK_VOL":/work \
      -v "$MODELS_VOL":/models \
      -w /work \
      "$TRAIN_IMAGE" \
      python scripts/export_gguf.py "$path" \
        --out "$tmp" --llama-cpp .build/llama.cpp >>"$LOG" 2>&1; then
    log "export failed for $path; keeping current model"
    docker run --rm -v "$MODELS_VOL":/models -e TMP="$tmp" alpine \
      sh -c 'rm -f "$TMP"' >/dev/null 2>&1 || true
    return 1
  fi

  if ! docker run --rm -v "$MODELS_VOL":/models -e TMP="$tmp" alpine sh -c '
      [ -f "$TMP" ] || { echo "missing $TMP" >&2; exit 1; }
      [ "$(stat -c %s "$TMP")" -gt 50000000 ] || { echo "suspiciously small $TMP" >&2; exit 1; }
      if [ -f /models/tardigrad-latest.gguf ]; then
        cp -f /models/tardigrad-latest.gguf /models/tardigrad-previous.gguf
      fi
      mv -f "$TMP" /models/tardigrad-latest.gguf
    ' >>"$LOG" 2>&1; then
    log "could not install exported GGUF; keeping current model"
    docker run --rm -v "$MODELS_VOL":/models -e TMP="$tmp" alpine \
      sh -c 'rm -f "$TMP"' >/dev/null 2>&1 || true
    return 1
  fi

  write_state "$mtime" "$step" "$path"
  log "installed /models/tardigrad-latest.gguf from $path"
  return 0
}

acquire_lock() {
  mkdir -p out
  if ! mkdir "$LOCKDIR" 2>/dev/null; then
    if [ -f "$LOCKDIR/pid" ] && kill -0 "$(cat "$LOCKDIR/pid")" 2>/dev/null; then
      die "another live_serve process is running (pid $(cat "$LOCKDIR/pid"))"
    fi
    rm -rf "$LOCKDIR"
    mkdir "$LOCKDIR"
  fi
  printf '%s\n' "$$" > "$LOCKDIR/pid"
  trap cleanup EXIT
}

cleanup() {
  rm -f "$PIDFILE"
  rm -rf "$LOCKDIR"
}

watcher_pid() {
  [ -f "$PIDFILE" ] || return 1
  local pid
  pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  [ -n "$pid" ] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  printf '%s\n' "$pid"
}

print_owui() {
  cat <<EOF
OWUI connection:
  URL:   http://172.22.0.1:${PORT}/v1   (from the host: http://localhost:${PORT}/v1)
  key:   any non-empty string
  model: ${ALIAS}
EOF
}

case "$CMD" in
  start)
    mkdir -p out
    if pid=$(watcher_pid); then
      echo "live_serve watcher already running (pid $pid)"
      exit 0
    fi
    rm -f "$PIDFILE"
    mkdir -p "$(dirname "$LOG")"
    if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG" 2>/dev/null || echo 0)" -gt 10000000 ]; then
      mv -f "$LOG" "$LOG.1"
    fi
    setsid nohup "$SCRIPT_PATH" watch "${OPTS[@]}" >>"$LOG" 2>&1 < /dev/null &
    echo "$!" > "$PIDFILE"
    echo "started live_serve watcher (pid $(cat "$PIDFILE"))"
    echo "log: $LOG"
    print_owui
    ;;

  stop)
    if pid=$(watcher_pid); then
      kill "$pid" 2>/dev/null || true
      i=0
      while [ "$i" -lt 10 ] && kill -0 "$pid" 2>/dev/null; do
        sleep 1
        i=$((i + 1))
      done
      kill -9 "$pid" 2>/dev/null || true
      echo "stopped live_serve watcher (pid $pid)"
    else
      echo "live_serve watcher is not running"
    fi
    rm -f "$PIDFILE"
    rm -rf "$LOCKDIR"
    if [ "$STOP_SERVER" = 1 ]; then
      docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
      echo "stopped $CONTAINER"
    fi
    ;;

  status)
    ensure_volumes
    if pid=$(watcher_pid); then
      echo "watcher: running (pid $pid)"
    else
      echo "watcher: not running"
    fi
    echo "log:     $LOG"
    if [ -f "$STATE" ]; then
      echo "state:   $(cat "$STATE")"
    fi
    candidate=$(find_latest_checkpoint 2>/dev/null || true)
    if [ -n "$candidate" ]; then
      printf 'latest:  %s\n' "$candidate"
    else
      echo "latest:  no complete checkpoint in $OUT_DIR"
    fi
    echo -n "gguf:    "
    docker run --rm -v "$MODELS_VOL":/models alpine \
      sh -c 'ls -lh /models/*.gguf 2>/dev/null | awk "{print \$9, \$5}"' 2>/dev/null \
      | tr '\n' ' ' || true
    echo
    if docker inspect "$CONTAINER" >/dev/null 2>&1; then
      docker inspect "$CONTAINER" --format 'server:  {{.State.Status}} (started {{.State.StartedAt}})'
      if url=$(probe_url); then
        echo "health:  OK (${url}/v1)"
        curl -fsS --max-time 3 "${url}/v1/models" 2>/dev/null | head -c 400 || true
        echo
      else
        echo "health:  DOWN"
      fi
    else
      echo "server:  not created"
    fi
    print_owui
    ;;

  once)
    ensure_volumes
    acquire_lock
    candidate=$(find_latest_checkpoint)
    [ -n "$candidate" ] || die "no complete checkpoint in $OUT_DIR"
    IFS=$'\t' read -r mtime step path <<< "$candidate"
    read_state
    if [ "$FORCE" = 1 ] || [ "$path" != "$STATE_PATH" ] || [ "$mtime" != "$STATE_MTIME" ]; then
      export_checkpoint "$mtime" "$step" "$path" || exit 1
    else
      log "checkpoint already exported; use --force to re-export"
    fi
    if [ "$EXPORT_ONLY" = 0 ]; then
      serve_latest || exit 1
    fi
    ;;

  serve)
    ensure_volumes
    acquire_lock
    serve_latest || exit 1
    print_owui
    ;;

  seed)
    [ -f "$SEED_FILE" ] || die "not found: $SEED_FILE"
    ensure_volumes
    acquire_lock
    if have_latest; then
      docker run --rm -v "$MODELS_VOL":/models alpine \
        sh -c 'cp -f /models/tardigrad-latest.gguf /models/tardigrad-previous.gguf'
    fi
    cid=$(docker create -v "$MODELS_VOL":/models alpine true)
    docker cp "$SEED_FILE" "$cid:/models/tardigrad-latest.gguf"
    docker rm "$cid" >/dev/null
    log "seeded /models/tardigrad-latest.gguf from $SEED_FILE"
    serve_latest || exit 1
    print_owui
    ;;

  watch)
    ensure_volumes
    acquire_lock
    mkdir -p out
    echo $$ > "$PIDFILE"
    trap cleanup EXIT INT TERM
    log "watcher started (poll ${POLL}s, min interval ${MIN_INTERVAL}s, out_dir $OUT_DIR)"
    if have_latest; then
      health_check_quick || serve_latest || true
    fi
    WAITING_LOGGED=0
    LAST_SEEN=""
    while :; do
      candidate=$(find_latest_checkpoint 2>>"$LOG" || true)
      if [ -z "$candidate" ]; then
        if [ "$WAITING_LOGGED" = 0 ]; then
          log "waiting for a complete checkpoint in $OUT_DIR"
          WAITING_LOGGED=1
        fi
      else
        WAITING_LOGGED=0
        IFS=$'\t' read -r mtime step path <<< "$candidate"
        read_state
        if [ "$path" != "$STATE_PATH" ] || [ "$mtime" != "$STATE_MTIME" ]; then
          key="${path}:${mtime}"
          if [ "$key" != "$LAST_SEEN" ]; then
            log "new checkpoint: $path (step $step)"
            LAST_SEEN="$key"
          fi
          if [ "$step" -lt "$MIN_STEP" ] && [ "$step" -ne 999999999 ]; then
            :
          elif [ "$FORCE" != 1 ] && [ "$(($(date +%s) - LAST_EXPORT))" -lt "$MIN_INTERVAL" ]; then
            :
          else
            if export_checkpoint "$mtime" "$step" "$path"; then
              serve_latest || true
              LAST_SEEN=""
            fi
          fi
        fi
      fi
      if ! health_check_quick; then
        if have_latest; then
          serve_latest || true
        fi
      fi
      sleep "$POLL"
    done
    ;;

  *)
    die "unknown command: $CMD (try --help)"
    ;;
esac
