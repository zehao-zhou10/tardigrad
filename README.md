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

Follow-ups live under `experiments/distill/runs/label-free-*`. What they support
is narrower than what they first appeared to show:

- **Stage B** - resetting and retraining the cluster raises format-step accuracy
  from 0.35 to ~1.0, but matched-random units and a data control reach the same
  place, so this is ordinary fine-tuning of 0.15% of the parameters, not
  evidence that the cluster is special. Every arm saturated; the first Stage B
  run also recorded no benchmarks, so a fluency guard is now mandatory.
- **Harness value** - the earlier 3.8-point number came from a run whose
  `downstream_of_format` cell was empty, because no episode ever places another
  primitive after a format step. Treat it as unmeasured, not as a small effect.
- **Redundancy pruning** - the necessity side suggests the tail is weak, but
  the perplexity control was broken and the run crashed before its last
  fraction. Unproven.

The building-block premise these experiments were meant to test (a primitive
circuit generalising to composed tasks) is **still untested**: episodes in this
pipeline are single-primitive by construction. `circuits/edges.py` already
implements cross-layer edge and path patching and is not wired into the
label-free path, which is the gap to close before claiming composition.

Run artifacts are generated and git-ignored; the drivers, configs and chain
scripts are tracked.

Reproduce:

```bash
bash experiments/distill/runs/label-free-chain-recheck-then-ultrawide.sh
bash experiments/distill/runs/label-free-chain-prune-harness-stageb.sh
```

The second script now runs the full intervention stack: redundancy pruning,
core/passenger purification, the alpha steering sweep (the dial), the
format-grammar gate, and Stage B with a budget sweep plus a perplexity/arc/facts
guard.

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

## History

The distillation screen/training pipeline (`screen.py`, `generate.py`,
`train.py`, `student_init.py`, `teacher_vram.py` and the `screen-*` data
configs) was removed in the weight-editing refocus. `experiments/distill/`
keeps its historical name but now holds only circuit-discovery and
weight-editing drivers. The old pipeline remains in git history.
