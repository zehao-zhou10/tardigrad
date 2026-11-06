#!/usr/bin/env bash
# Solo retrieval calibration: probe then full if extrapolated total <= ~4 GPU h.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TARDIGRAD_FORCE_EDIT=1
export FORCE_RERUN=1
export PYTHONPATH=src

ROOT=experiments/distill/runs/primitive-retrieval-calibration-rerun
mkdir -p "$ROOT/probe" "$ROOT/full"
LOG="$ROOT/orchestrator.log"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

log "probe start"
uv run --extra weight-edit python -u -m experiments.distill.primitive_retrieval_calibration \
  --config experiments/distill/configs/primitive-retrieval-calibration-probe.yaml \
  --out-dir "$ROOT/probe" \
  --probe-only 2>&1 | tee "$ROOT/probe/run.log"
if [[ ! -f "$ROOT/probe/probe.json" ]]; then
  log "probe failed: no probe.json"
  exit 1
fi
within=$(python3 -c "import json;print(json.load(open('$ROOT/probe/probe.json')).get('within_4_gpu_h', False))")
seeds=$(python3 -c "import json;print(json.load(open('$ROOT/probe/probe.json')).get('recommended_stage_b_seeds', 1))")
ok=$(python3 -c "import json;print(json.load(open('$ROOT/probe/probe.json')).get('ok', False))")
if [[ "$ok" != "True" ]]; then
  log "probe reported ok=False"
  exit 1
fi
if [[ "$within" != "True" ]]; then
  log "extrapolation over 4 GPU h; skipping full run"
  exit 0
fi
export TARDIGRAD_STAGE_B_SEEDS="$seeds"
log "full calibration start seeds=$seeds"
uv run --extra weight-edit python -u -m experiments.distill.primitive_retrieval_calibration \
  --config experiments/distill/configs/primitive-retrieval-calibration.yaml \
  --out-dir "$ROOT/full" 2>&1 | tee "$ROOT/full/run.log"
log "done"
