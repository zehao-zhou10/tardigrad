# Experiment drivers

TardiGrad is a **weight-editing and circuit-discovery** repo; the directory
name is historical. The distillation screen/training pipeline that used to live
here (`screen.py`, `generate.py`, `train.py`, `student_init.py`,
`teacher_vram.py`, `screen-*` data configs) has been removed. Git history keeps
it if it is ever needed.

## Layout

| path | purpose |
| --- | --- |
| `label_free_structure_search.py` | profile units, cluster them without labels, prove clusters on held-out items |
| `label_free_cluster_recheck.py` | re-prove frozen clusters on new held-out seeds |
| `label_free_cluster_prune.py` | nested keep-fraction sweep: necessity and perplexity of removing members |
| `label_free_harness_eval.py` | gold vs `drift_format` vs `drift_all` prefixes; bounds a format-fixing harness |
| `label_free_stage_b.py` | reset/retrain arms (circuit vs matched random, train-only, data control) |
| `label_free_dry_run.py` | CPU fixture check for the drivers |
| `edit_factor.py` | factorized weight-edit driver (localize, ablate, steer, heal, propose) |
| `primitive_circuits.py` | primitive-level circuit discovery |
| `primitive_retrieval_calibration.py` | retrieval-calibration splits and probes |
| `configs/` | one YAML per run; `label-free-*`, `primitive-*`, `screen-edit-*`, `screen-stage1-*` |
| `runs/` | generated artifacts (git-ignored except the chain scripts) |

## Label-free discovery

The pipeline is resumable at every stage; each driver writes to its own
`runs/<name>/` directory and skips completed work.

```bash
# 1. discover and prove clusters (wide or ultrawide config)
uv run --extra weight-edit python -m experiments.distill.label_free_structure_search \
  --config experiments/distill/configs/label-free-structure-fine-ultrawide.yaml \
  --out-dir experiments/distill/runs/label-free-structure-fine-ultrawide

# 2. re-prove frozen clusters on fresh held-out seeds
uv run --extra weight-edit python -m experiments.distill.label_free_cluster_recheck \
  --config experiments/distill/configs/label-free-structure-fine-recheck-passers.yaml \
  --out-dir experiments/distill/runs/label-free-fine-recheck-wide

# 3. prune: how much of a proved cluster is redundant
uv run --extra weight-edit python -m experiments.distill.label_free_cluster_prune \
  --config experiments/distill/configs/label-free-cluster-prune-ultrawide.yaml \
  --artifact experiments/distill/runs/label-free-structure-fine-ultrawide/label_free_report.json \
  --out-dir experiments/distill/runs/label-free-cluster-prune-ultrawide --resume

# 4. harness: what constrained decoding can recover after format drift
uv run --extra weight-edit python -m experiments.distill.label_free_harness_eval \
  --config experiments/distill/configs/label-free-harness-eval.yaml \
  --out-dir experiments/distill/runs/label-free-harness-eval

# 5. Stage B: reset/retrain a cluster vs matched controls
uv run --extra weight-edit python -m experiments.distill.label_free_stage_b \
  --config experiments/distill/configs/label-free-stage-b-ultrawide-c0.yaml \
  --out-dir experiments/distill/runs/label-free-stage-b-ultrawide-c0
```

Two convenience chains hold the repo-wide GPU lock and run the stages in order:

```bash
bash experiments/distill/runs/label-free-chain-recheck-then-ultrawide.sh
bash experiments/distill/runs/label-free-chain-prune-harness-stageb.sh
```

The wide and ultrawide results live in
`runs/label-free-fine-recheck-wide/`, `runs/label-free-structure-fine-ultrawide/`,
`runs/label-free-ultrawide-probe/`, and the follow-up run directories. The run
artifacts are large and git-ignored; the drivers, configs and chain scripts are
tracked.

## Weight editing

`edit_factor.py` drives the edit-tracking jobs; `scripts/run_edit_job.sh` wraps
it (and runs the edit tests in `test` mode). The editing primitives themselves
live in `src/tardigrad/edit/`.

```bash
python -m experiments.distill.edit_factor \
  --config experiments/distill/configs/screen-stage1-proposer.yaml \
  --out-dir experiments/distill/runs/screen-stage1-proposer
```

## Runner

`scripts/run_distill.sh` is still the GPU container runner (name legacy). It
syncs the checkout into the `tardigrad-distill` Docker volume, runs the command,
and copies selected run directories back. `experiments/distill/run_with_gpu_lock.sh`
takes the repo-wide `.gpu-run.lock`; `overnight_dual_gpu.sh` is the shared-GPU
launcher for the label-free and retrieval-calibration jobs.

## Extras

Install the runtime stack with `pip install -e '.[weight-edit,dev]'` (the old
`distill` extra name is gone).
