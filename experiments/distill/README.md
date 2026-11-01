# Distillation experiments

The project focus has moved from pretraining a 100M model from scratch to
**screening distillation procedures** for small open-weight students.  The
from-scratch run is stopped; its step-13 checkpoint remains as a baseline.

The screen compares procedures under matched budgets, on a held-out procedural
suite, before committing to an extended run.

## What is compared

The default screen has three methods:

| Method | Data | Purpose |
|---|---|---|
| `ground_truth` | reference answers, no teacher | How much can be learned from the task data alone? |
| `teacher_sft` | one teacher trace per prompt | Does the teacher add value? |
| `rejection` | several teacher traces, keep a correct one | Does sampling + verification help? |

The matrix is deliberately small.  Add methods by editing
`configs/screen.yaml` and extending `train.py` or `generate.py` for new signals
(logit KD, feature KD, on-policy/GKD, DPO) once the sequence-level screen is
stable.

## Components

- **Student/base:** `HuggingFaceTB/SmolLM2-135M` by default.  Qwen2.5-0.5B is a
  useful larger student if the 135M model cannot absorb the teacher.  Check the
  licence of whichever base you use.
- **Teacher:** any OpenAI-compatible endpoint.  The config defaults to the local
  Qwen 27B router.  A quantized teacher is acceptable for screening; use a
  stronger teacher for the final run if the student still has headroom.
- **Training:** plain `transformers.Trainer` + PEFT LoRA.  No trainer hides the
  data or objective.
- **Evaluation:** `tardigrad.eval` procedural tasks with exact/verifier scoring.
  The training seed and the evaluation seed are different.

## Setup

```bash
pip install -e '.[distill,dev]'
```

Inside the GPU container:

```bash
scripts/run_distill.sh python -m experiments.distill.screen \
  --config experiments/distill/configs/screen-smoke.yaml
```

`run_distill.sh` builds `tardigrad-distill:latest` from
`docker/Dockerfile.distill`, syncs the repo into a Docker volume, and runs the
command there.  The Docker daemon cannot bind-mount this checkout directly.

## Quickstart

1. Start the teacher endpoint (the local llama.cpp router or vLLM).  Check it:

   ```bash
   curl http://172.22.0.1:8080/v1/models
   ```

2. Inspect the commands without spending teacher calls:

   ```bash
   python -m experiments.distill.screen \
     --config experiments/distill/configs/screen.yaml --dry-run
   ```

3. Run the tiny wiring screen:

   ```bash
   python -m experiments.distill.screen \
     --config experiments/distill/configs/screen-smoke.yaml
   ```

4. Run the real screen:

   ```bash
   python -m experiments.distill.screen \
     --config experiments/distill/configs/screen.yaml
   ```

5. Read `experiments/distill/runs/<screen>/summary.md` and `summary.csv`.

## Running the stages manually

Generate ground-truth SFT data:

```bash
python -m experiments.distill.generate \
  --source answer \
  --out experiments/distill/data/gt.jsonl
```

Generate teacher traces with rejection sampling:

```bash
python -m experiments.distill.generate \
  --source teacher \
  --base-url http://172.22.0.1:8080/v1 \
  --model "Qwen 3.8 27B UD-Q3_K_XL" \
  --samples-per-prompt 4 --keep best \
  --out experiments/distill/data/qwen-rejection.jsonl
```

Train a LoRA student and merge it for export:

```bash
python -m experiments.distill.train \
  --base-model HuggingFaceTB/SmolLM2-135M \
  --data experiments/distill/data/qwen-rejection.jsonl \
  --output-dir experiments/distill/runs/manual \
  --max-tokens 5000000 --merge-lora
```

Evaluate locally:

```bash
python -m experiments.distill.evaluate \
  --model experiments/distill/runs/manual/merged \
  --out experiments/distill/runs/manual/eval.json
```

Aggregate:

```bash
python -m experiments.distill.report \
  --runs experiments/distill/runs
```

## Evaluation

Primary signal:

- exact match / verifier pass on procedural tasks
- context utilization: gold context minus no context
- counterfactual shift: does the answer follow a changed fact?
- paired gold/counterfactual both-correct rate
- refusal correctness

Report quality and cost together.  The report marks the Pareto frontier on
accuracy versus student training tokens.  Teacher samples are also recorded, so
you can recompute the frontier against teacher cost.

Do not select a method on the held-out test seed.  Use the screen results to
promote methods, then run the finalists with more seeds and a larger budget.

## Design notes

- **Multi-fidelity:** 100k tokens for wiring, 1M–5M for screening, 20M+ for
  finalists.  Do not compare a 1M-token run to a 20M-token run.
- **Matched budgets:** same student, teacher, tasks, eval seed, and tuning
  budget.  Otherwise the comparison is meaningless.
- **Data filtering is a factor:** `teacher_sft` vs `rejection` tests whether
  verification/filtering is worth the extra teacher calls.
- **Tokenizer mismatch:** sequence-level distillation works across tokenizers.
  Logit/feature KD need a shared or projected vocabulary and are deliberately
  not in the first screen.
- **Teacher contamination:** the evaluation suite uses procedural, nonce tasks
  and a different seed.  Do not evaluate on teacher-generated prompts.
- **Capacity:** a 135M student will not match a 27B teacher.  Use the screen to
  find the best procedure per unit cost, not to expect parity.

## Adding a procedure

1. Add a config block under `methods` with `source: teacher` or `answer`.
2. If it needs a new data source, extend `generate.py`.
3. If it needs a new loss or student-generated data, extend `train.py` and add
   a matching evaluator path.
4. Add a test in `tests/test_distill.py` for any pure logic.

Keep the run contract: one data file, one training command, one `eval.json`,
one `meta.json`.

## Layout

```text
experiments/distill/
  tasks.py              prompt/answer generation and verification
  generate.py           teacher calls, cache, rejection sampling
  train.py              LoRA/full SFT student training
  evaluate.py           local HF or OpenAI-compatible evaluation
  screen.py             config-driven method x budget x seed runner
  report.py             seed aggregation and Pareto table
  configs/              screen definitions
  data/                 generated JSONL (gitignored)
  cache/                teacher response cache (gitignored)
  runs/                 training/eval outputs (gitignored)
```
