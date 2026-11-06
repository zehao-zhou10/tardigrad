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
- **Redundancy pruning** - 10% of the units can go for free (91.7% of the
  effect retained, perplexity flat), 25% costs about 11 points of retained
  necessity, half about 14. Redundant at the edges, not hollow.
- **Steering dial (the one positive result)** - patching
  `mean + alpha*(clean - mean)` at the cluster sites and sweeping alpha beats
  the intact model: format-step accuracy 0.246 -> 0.383 at alpha=1.25 on one
  held-out split and 0.358 -> 0.475 on a second, with perplexity, ARC and facts
  unchanged (alpha=2 degrades both). Replicated across two independent splits,
  ~40 episodes each; weight-free and reversible.

### Replication arms

`label-free-structure-fine-pythia-160m.yaml` is the first cross-model arm.
Pythia-160M shares the decoder shape assumptions but not the corpus, and its
GPT-NeoX names (`model.gpt_neox.layers`, `attention.dense`,
`mlp.dense_4h_to_h`) resolve through the shared lookups in
`edit/components.py`. Replication is functional, not unit-name overlap: a
consensus cluster whose necessity and specificity CIs exclude zero, with a
matched-random control near 0.05. `...-pythia-160m-smoke.yaml` runs the real
tokenizer and model on CPU with 16 profiled units.

`label-free-structure-fine-falcon-h1-90m.yaml` is a **stress test**, not a
replication. Falcon-H1-Tiny-90M is a parallel Mamba2/attention hybrid: the
pipeline reaches its `feed_forward` block, but the SSM branch is unmodelled
and can compensate for an ablated attention/MLP circuit, so a null result is
ambiguous and only a surviving cluster is informative.

The intervention stack (`label_free_cluster_prune`, `_purify`,
`_steering_sweep`, `_format_gate`, Stage B budgets) turns the cluster into four
tunable knobs; only steering moves the model on its own task.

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
