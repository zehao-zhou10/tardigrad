# TardiGrad

**Weight editing and circuit discovery for small open-weight language models.**
Find behaviorally specific units, prove them causally on held-out data, then
edit, repair or retrain only those units instead of the whole model.

## Start here

- **Circuit discovery and causal proof** — `src/tardigrad/circuits/`
  (fine units, patching, sufficiency, Stage B)
- **Weight editing** — `src/tardigrad/edit/`
  (fact edits, targeted edits, healing, directions/steering, guards, tradeoffs)
- **Step primitives and metrics** — `src/tardigrad/primitives/`
- **Procedural evaluation** — `src/tardigrad/eval.py`
- **Experiment drivers** — `experiments/distill/` holds the active drivers
  (`label_free_*`, `edit_factor.py`, `primitive_*`) and their configs, despite
  the legacy directory name.

## Current result: a `position_format` circuit

The wide and ultrawide discovery runs found one reproducible unit cluster in
SmolLM2-135M that is necessary, specific and partly sufficient for
position/format behavior:

| run | members | necessity gap | specificity gap | sufficiency gap |
| --- | --- | --- | --- | --- |
| wide | 120 | 4.50 | 4.97 | 0.73 |
| ultrawide | 250 (128 proved) | 6.16 | 6.06 | 1.06 |

The ultrawide run profiled 6,000 units across MLP neurons, MLP directions and
head directions; the cluster spans layers 0-29. The necessity and specificity
gaps are 95% CIs that exclude zero, and matched random-unit controls recover
about 0.05. Only 1 of 10 clusters survived bootstrap consensus (jaccard 0.50
against a 0.40 threshold), so this is one solid circuit, not a full circuit map.

Follow-ups live under `experiments/distill/runs/label-free-*`: redundancy
pruning (half the cluster retains about 87% of the effect), harness value
(format drift costs about 3.8 points overall), and Stage B (targeted
retraining fixes format but does not beat matched-random units). Run artifacts
are generated and git-ignored; the drivers, configs and chain scripts are
tracked.

Reproduce:

```bash
bash experiments/distill/runs/label-free-chain-recheck-then-ultrawide.sh
bash experiments/distill/runs/label-free-chain-prune-harness-stageb.sh
```

Both scripts hold the repo-wide GPU lock and resume from their output
directories. `scripts/run_distill.sh` is still the GPU container runner (the
name is legacy); `experiments/distill/run_with_gpu_lock.sh` is the lock helper.

## Layout

```
src/tardigrad/circuits/    discovery, fine units, patching, sufficiency, Stage B
src/tardigrad/edit/        weight editing: facts, heal, directions, guard, tradeoff
src/tardigrad/primitives/  step primitives, metrics, calibration, training
src/tardigrad/eval.py      procedural, verifiable reasoning/context eval
experiments/distill/       drivers, configs and generated runs
scripts/                   GPU runner, evaluation and GGUF tooling
```

## Legacy distillation pipeline

`experiments/distill/` still contains the original distillation screen
(`screen.py`, `generate.py`, `train.py`, `student_init.py`, `teacher_vram.py`,
the `screen-*` configs and `distill`/`export` extras). That pipeline predates
the weight-editing focus, is not part of the current line of work, and is kept
only until a separate cleanup removes it. The label-free and primitive drivers
in the same directory are current and should not be removed with it.
