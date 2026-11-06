# Distillation experiments

> **Status (Nov 2026):** TardiGrad's focus is now **weight editing and circuit
> discovery**. The `label_free_*`, `edit_factor.py` and `primitive_*` drivers
> and the `label-free-*` configs/runs in this directory are current. The
> distillation sections below (`screen.py`, `generate.py`, `train.py`,
> `student_init.py`, `teacher_vram.py`, `screen-*` configs) are legacy and are
> slated for removal in a separate cleanup.

Screens distillation procedures for small open-weight students under matched
budgets on a held-out procedural suite, before committing to larger runs.

The screen compares procedures under matched budgets, on a held-out procedural
suite, before committing to an extended run.

## What is compared

The default screen exposes the generation stage via **mostly independent factors**
(allowing combinatorial testing of many procedures without full X^Y cost):

**Core factors (see `generate.py` and method entries in configs):**

- `source`: `"answer"` (programmatic gold answers) | `"teacher"`
- `scoring`: `"verifier"` (use the task verifier) | `"none"` (accept everything)
- `selection`: `"first"` | `"best"` (shortest valid) | `"all"` | `"random"`
- `samples_per_prompt`: positive integer (candidates per prompt)

Current interesting combinations (defined in the configs):

- `ground_truth`: source=answer + verifier + first
- `teacher_sft`: source=teacher + 1 sample + verifier + first (first *correct* trace)
- `teacher_raw_sft`: source=teacher + 1 sample + none + first (raw trace, may be wrong)
- `rejection`: source=teacher + N samples + verifier + best
- `rejection_all`: ... + selection=all
- `rejection_random`: ... + selection=random

The matrix is deliberately small but now structured for expansion. Add new options to the factors, or extend `train.py`/`generate.py` for new signals (logit KD, feature KD, on-policy/GKD, DPO, etc.) once the sequence-level screen is stable.

Add/combine methods by editing `configs/screen.yaml` and extending the relevant modules.

## Experiment designs (`--design`)

Use `python -m experiments.distill.screen --design <mode> --config ...`

- **explicit** (default): Use the literal `methods:` list in the config. Backward-compatible. Use when you have carefully chosen a small set of procedures.

- **full**: Cartesian product over the `grid:` section (all combinations of factor values). Use for exhaustive but small grids. Prunes obvious invalids (source=answer forces samples_per_prompt=1; selection largely irrelevant for 1 sample) and dedupes combos that produce identical generate commands.

- **ofat** (one-factor-at-a-time): Requires a `baseline:` method. Produces the baseline plus one variant per factor-value that differs from baseline in *exactly one* factor. Excellent for isolating effects when factors interact.

- **pairwise**: Generates combinations that cover all pairs of (factor, value) at least once (via singles + 2-way products). Good middle ground between full and ofat for larger grids.

**Important caveat on interactions**: The X*Y savings only holds when factors are independent. In reality they interact:
- `source=answer` makes `samples_per_prompt>1`, `scoring`, and `selection` largely irrelevant (normalized to 1 + verifier + first).
- With `samples_per_prompt=1`, `selection=best`/`all`/`random` collapse to `first`.
- `selection=random` vs `best` only differs when there are multiple valid samples (i.e. scoring=verifier and samples>1).
- Always inspect the dry-run and the resulting meta.json to understand effective combos.

See `experiments/distill/configs/screen-grid-example.yaml` for a grid + baseline example. Use `--dry-run` and check `runs/...` meta for each expanded method.

## Distillation families (objective factor)

New independent `objective` factor (alongside generation factors in grid/OFAT/pairwise):

- **sft** (default): Sequence-level supervised fine-tuning on (prompt, response) from the generation stage (ground_truth / teacher traces / rejection etc.). Simple next-token loss. Works across tokenizers.

- **logit_kd**: Logit distillation (forward KL on teacher distributions, optionally mixed alpha*CE + (1-alpha)*KD at temperature T). 
  - Preferred: load same-tokenizer local HF teacher (e.g. --kd-teacher-model HuggingFaceTB/SmolLM2-360M or 1.7B) for full vocab alignment.
  - Limited: sparse top-k logprobs via OpenAI-compat endpoint (cross-tokenizer from main Qwen teacher); will warn/guard as targets may misalign with student vocab. Precompute via utilities if possible.
  - Prune: incompatible with pure answer source without teacher dists.

- **on_policy**: On-policy distillation (GKD/MiniLLM style). Student samples its own completions on training prompts; teacher (local same-tok HF first) scores them; student updated with reverse KL or JSD (beta param) on own distribution. Mix with off-policy data via lambda. Generation selection/scoring often moot here as student generates its samples.

- **dpo** (optional, via TRL): DPO on verifier-ranked pairs (chosen=correct vs rejected=incorrect from teacher/student samples). Second-stage friendly. Requires pair data (generate with scoring to produce pairs).

Interactions pruned in grid (e.g. logit_kd needs teacher dists; dpo needs scoring=verifier for pairs; on_policy de-emphasizes some generation filters).

Use in grid:
  objective: [sft, logit_kd, on_policy]

See train.py for --kd-* --on-policy-* --dpo-* flags. Heavy training requires GPU + deps.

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

Procedural tasks are diagnostics. The selection score mixes them with
GSM8K, IFEval, ARC-Easy, and ARC-Challenge:

`selection = 0.35 * procedural + 0.65 * benchmark macro`

HellaSwag is off that list. On the overnight screen its acc_norm stayed
at 0.125 for the SFT, KD, and merge runs (8 items, 3 seeds).

The screen loads Qwen through the llama.cpp router only while teacher
rows are generated, then unloads it (`free_teacher_vram`, default true).
It does not stop the router container and it does not reload Qwen at the
end. SmolLM2-135M-Instruct is left alone. With Qwen unloaded, about 22 GB
is free. Full fine-tuning of the 135M student and a frozen SmolLM2-1.7B
teacher fit there. PPO and the TRL ORPO trainer are not in TRL 1.16;
ORPO and SimPO use the losses in `objectives.py`, and verifiable RL is GRPO.
Textbook, self-instruct, and Magpie rows keep a `verified` flag.
`verify_mode` is `auto`, `program`, `self_consistency`, `judge`, or `off`.
`auto` re-solves a checkable question. Free-form rows need a majority
of k teacher samples, or a yes/no judge pass with thinking off.
GRPO uses the procedural train answers, not a separate GSM8K train download.
Attention KD drops prompt and pad queries from the map match.
Self-distillation trains on a frozen earlier checkpoint. The loss is
CE plus KL from that checkpoint to the student, on response tokens.
After recovery, the screen writes `promotion.json`. Stage 3 reads that
file and refuses an init the file does not list.

`screen-real` scores one checkpoint at a time with batch size 256, and
trains LoRA at batch size 8. With Qwen unloaded, 256 prompts of 32 new
tokens scored at 197 items/s (batch 32 was 22 items/s, batch 128 was 138).
Batch 256 used under 1 GB extra. Two processes and four processes were
slower. LoRA at sequence length 512 does about 23k tokens/s at batch 8
(about 10 GB). Batch 16 reached 32k tokens/s and 18 GB, which leaves
little room for a frozen 1.7B teacher. A 400-step LoRA step at batch 8
is about 2.6x shorter than batch 2 with gradient accumulation 2, and it
sees twice the tokens. `screen-real` is about 3 GPU hours (range 2-4).
This stage-1 file is about 8.5 GPU hours (range 6-12). The edit screen
is 6.47 GPU hours (range 3.88-10.35). The proposer adds 1.51 GPU hours
(range 0.91-2.42). Behaviour targets add 0.55 GPU hours (range 0.33-0.88).
Those three plans total 8.53 GPU hours (range 5.12-13.65). The trade-off
guard replaces the edit screen with 6.81 GPU hours (range 4.09-10.90).
That set totals 8.87 GPU hours (range 5.33-14.20). Combined stage 1 is
17.03 GPU hours (range 11.12-25.65). With the trade-off guard, combined
stage 1 is 17.37 GPU hours (range 11.33-26.20). Stage 2 is about 3.5
(range 2.5-5), stage 3 about 2 (range 1-3), and the recovery check about
2 (range 1.5-3).
Launch the two stage-1 screens in order. Do not merge them. Their base
models differ.

```bash
scripts/run_distill.sh python -u -m experiments.distill.screen --config experiments/distill/configs/screen-stage1.yaml
scripts/run_distill.sh python -u -m experiments.distill.screen --config experiments/distill/configs/screen-stage1-edit.yaml
```

GRPO and the 1.7B hidden-state run still dominate the original stage-1
set. Short traces, long thinking traces, multi-teacher selection, and
Magpie add about 3 GPU hours. Long traces and the 1.7B local teacher
dominate that addition. NEFTune, EMA, replay, and self-distillation
each cost about one LoRA SFT run. Answer checks add about 0.3 GPU hours.
Thinking stays off except for the long-trace teacher job.
Stage 2 can end a chain with a weight edit, for example `sft_then_deloop`.

Stage 1 scores every checkpoint on `stage1_limit` (or `limit`) items.
Stage 2, when `stage2_limit` is set, rescores the top `stage2_top_k`
methods on that many items. The test benchmark starts at `test_offset`
(default: `stage2_limit`) so it does not reuse the selection items.
`power.json` reports the 80% power MDE for that item count. About 200
items and 3 seeds put the per-task MDE under 0.1.

Use at least 3 seeds. Use 5 or more when two methods are close. The report
warns when a seed interval would otherwise collapse, and it widens that
interval from the item-level Wilson width.

`train_tokens` counts non-padding tokens. `train FLOPs` estimates student
training (6 * params * tokens), same-tokenizer teacher forwards, and served
teacher generation. Eval GPU seconds are separate and are not inside the
FLOP total.

The pilot ranked ground-truth SFT near the top because selection was the
mean of short procedural items. On seed 0, copy was 0.94, multihop and
refusal were 1.00, reverse was 0.51, and add was 0.03 (400 items,
`max_tokens` 32). Gold SFT and verified teacher traces both emit the short
reference string, so they tie. That is format match on easy items, not a
general-capability result. GSM8K on a 10-example smoke of that checkpoint
was 0.


The screen evaluates every run on a **selection** (dev) split and only the
top-k methods on a disjoint **test** split.  Both pools are deterministic
(`SPLIT_SEEDS` in `src/tardigrad/eval.py`), default to about 300 items per
task, and are checked against training prompts by normalized prompt hash.
Overlapping training rows are dropped before training (`contamination.json`).

Primary signal:

- exact match / verifier pass on procedural tasks
- context utilization: gold context minus no context
- counterfactual shift: does the answer follow a changed fact?
- paired gold/counterfactual both-correct rate
- refusal correctness

Reports (`summary.md` / `summary.csv` for selection, `summary_test.md` for the
held-out split) include:

- mean, sample std, and a 95% bootstrap CI over seeds and over items
- a paired bootstrap plus a sign test (`A` beats `B` on the same items, with a p-value)
- baselines: untrained `SmolLM2-135M-Instruct`, ground-truth SFT (the
  `ground_truth` method, or a dedicated run), and the served teacher as an
  upper bound on the same items
- compute: training tokens seen (padded upper bound), optimizer steps, teacher
  tokens generated, wall-clock and GPU-seconds

Do not pick a winner on the test split.  Selection ranks methods; test is
reported once, for the top-k only.

### How to run

Procedural eval of one checkpoint on the selection pool (300 items/task):

```bash
python -m experiments.distill.evaluate \
  --model experiments/distill/runs/manual/merged \
  --split selection \
  --out experiments/distill/runs/manual/eval.json
```

Use `--split test` only for a finalist.  `--n` overrides items per task.

Standard benchmarks (GSM8K, ARC-Easy, ARC-Challenge, HellaSwag, IFEval) via
lm-evaluation-harness.  `--limit` is the per-task example cap for a quick run.
JSON is written next to the run:

```bash
python -m experiments.distill.harness \
  --model experiments/distill/runs/manual/merged \
  --limit 8 \
  --out experiments/distill/runs/manual/lm_eval.json
```

The screen runs this when the config has `lm_eval.enabled: true`.  The image
installs `lm-eval` plus IFEval's `langdetect` / `immutabledict` / NLTK punkt
data.  Qwen3-style teachers spend the token budget in a reasoning channel
unless the client sends `chat_template_kwargs.enable_thinking=false`; the
teacher baseline passes `--disable-thinking` so the upper bound is the actual
answer, not an empty string.

Matched compute: set `compute.train_token_cap` (or pass `--token-cap`).  Every
budget is clamped down to that ceiling and never raised.  Use 3-5 `seeds` so
the seed CI is meaningful.  `compute.top_k` controls how many methods get a
test-split eval.

### How to read the table

`accuracy` is the mean over training seeds.  `95% CI (seeds)` resamples those
seed means; with only two seeds it is wide on purpose.  `95% CI (items)`
resamples per-item correctness and is the tighter uncertainty on a fixed
checkpoint.  A paired row with `delta` > 0 means the method beat that anchor
on the shared items; trust it only when the CI excludes 0 and `p` is small.
`train tokens` is steps × batch × grad-accum × max sequence length (padding
included), so compare methods at the same cap.  `baseline=yes` marks the
untrained base, the teacher, and ground-truth SFT.  Pareto is still accuracy
up, training tokens down, and is not a substitute for the paired test.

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

## Adding a procedure / new factor option

The generation stage is factored (see "What is compared" above). To add:

1. Add (or extend) a method in the config using the factor keys (`source`, `scoring`, `selection`, `samples_per_prompt`).
2. To add a new option for a factor (e.g. new `selection: "topk"` or new `scoring: "llm_judge"`), extend `generate.py`.
3. For new training objectives (beyond SFT), extend `train.py`.
4. Add a test in `tests/test_distill.py` for any pure logic.

### Student init axis (`student.init` / per-method `init`)

- **`base`**: train from `base_model` (default; unchanged behaviour).
- **`prune`**: build ~135M student from `SmolLM2-360M` via activation-ranked depth selection + width slice into the 135M config (`experiments/distill/student_init.py`). Cached under `experiments/distill/cache/students/`.
- **`lowrank`**: same target config, MLP weights SVD-compressed then width-aligned.

Init work is charged against `compute.train_token_cap` via `init_budget_tokens` (see run `meta.json`).

### Post-hoc merges (`kind: weight_merge`)

Merge merged LoRA checkpoints with `linear`, `ties`, or `task_arithmetic` (`experiments/distill/merge_weights.py`). Evaluated like any other method.

### Branch-train-merge (`kind: branch_train_merge`)

Split JSONL by `task`, train one specialist per branch at `total_tokens / n_branches`, merge with TIES/linear, compare to a joint reference method. See `screen-factors-example.yaml`.

Keep the run contract: one data file, one training command, one `eval.json`, one `meta.json`.

## Readiness

These checks run before a method is ranked. They do not start a new screen by themselves.

Teacher rows must be correct and short. `generate.py` grades each response and drops failures. The screen applies the same filter again to an existing JSONL, so an old file is filtered without a new teacher call. Defaults are 256 characters and 48 words (`quality` in the config). The manifest and `meta.json` store `correct_rate`, `length_pass_rate`, and `pass_rate`. Qwen thinking stays off (`chat_template_kwargs.enable_thinking=false`) for normal teacher answers and for baselines. The long-trace method is the one job that turns thinking on.

Short traces ask for a few steps and a final `Answer:` line. The student trains on the steps and the answer. The grader reads the answer line. Long traces are kept when that answer is correct and the trace is under the length cap, then trimmed to the cap. `max_tokens` is the token budget. `trace_max_chars` is the length cap. Multi-teacher selection mixes Qwen with SmolLM2-1.7B-Instruct and SmolLM2-360M-Instruct. The policy is `mix`, `correct`, or `closest`. Magpie asks the teacher for user queries from an empty user turn, drops duplicates and n-gram overlaps with the eval splits, then answers the queries that remain. NEFTune adds noise to SFT embeddings (`neftune_alpha`). EMA tracks trainable weights (`ema_decay`). `average_last_k` saves the mean of the last k EMA snapshots, or the last k checkpoints when EMA is off. Replay mixes decontaminated pretrain text, or SmolTalk when `replay_source` is `smoltalk`, into SFT at `replay_ratio`.

Training prompts are checked against the procedural selection and test items. They are also checked against GSM8K, ARC-Easy, ARC-Challenge, HellaSwag, and IFEval when `decontaminate.download_benchmarks` is true or `experiments/distill/cache/benchmarks.jsonl` exists. A missing download is recorded as `benchmarks_unavailable` and does not stop the run. An exact prompt match drops the row. An n-gram overlap (default 8 words) drops the row when it hits the last `Input:` question, not the shared few-shot lines. Full-prompt n-gram counts are stored as `ngram_overlap_full` and do not drop rows. Counts go to `overlap.json`.

`tune` is one shared grid of learning rates and step counts. The same grid is used for every method. A candidate whose token count exceeds `train_token_cap` is skipped. The winner is the highest selection-set procedural score. Ties keep the shorter run, then the lower learning rate. Official budgets use that learning rate. A budget with the same step count reuses the winning checkpoint. The search does not call lm-eval.

Each run writes `resolved.json` (git hash, package versions, the config, model revision). `meta.json` adds `git_hash` and `data_sha256`. The host passes `TARDIGRAD_GIT_HASH` because the container sync omits `.git`. Package pins for the next image build are in `docker/constraints.distill.txt`.

A finished `merged` or `final` directory is skipped. If `checkpoint-*` exists and the merged model does not, training gets `--resume`. After a WSL restart, start Docker and run:

```bash
scripts/distill-resume.sh experiments/distill/configs/screen.yaml
```

That script does not stop or reconfigure the llama-server container.

`scaling.json` compares the lowest and highest step budget for each method. The run prints `FLAG scaling` when the longer run scores lower, or when both scores stay near zero.

End-to-end smoke (about 15–30 minutes on one GPU). It generates teacher data with thinking off, grades those rows, checks decontamination, trains SFT, rejection, logit KD, and on-policy, builds prune and low-rank students, merges checkpoints, branch-trains, runs a tiny selection and test split plus lm-eval, and writes the report. The script kills the first Trainer checkpoint and resumes. It does not stop or reconfigure the llama-server container. DPO is not in this smoke: the generator does not emit chosen/rejected pairs.

```bash
scripts/run_e2e_smoke.sh
```

## Final evaluation

`scripts/final_eval.sh` is a one-time comparison for a finalist checkpoint. It runs Hugging Face lighteval 0.11.0 in a side virtualenv (`/work/.venv-lighteval` on the distill volume). It does not change the distill image.

Screen configs and `screen.py` must not call it. `screen.py` sets `TARDIGRAD_DISTILL_SCREEN=1`. The final-eval entry point exits when that variable is set.

The suite matches the SmolLM2-135M-Instruct card: MMLU cloze, ARC-Easy, ARC-Challenge, HellaSwag, PIQA, Winogrande, OpenBookQA, CommonsenseQA, GSM8K (5-shot), and IFEval. MT-Bench is omitted. It needs an LLM judge. Every model uses the same prompts, the same few-shot counts, and the chat template. The SmolLM2-135M base card did not use the chat template. Those card numbers are a setup check only.

```bash
scripts/final_eval.sh \
  --run finalist \
  --model instruct=HuggingFaceTB/SmolLM2-135M-Instruct \
  --model base=HuggingFaceTB/SmolLM2-135M \
  --model tardigrad/seed-0=experiments/distill/runs/finalist/seed-0
```

A smoke run adds `--limit 20` and `--skip-decontam`. Reports land in `experiments/distill/final_eval/<run>/` (gitignored).

## Layout

```text
experiments/distill/
  tasks.py              prompt/answer generation and verification
  generate.py           teacher calls, cache, rejection sampling
  augment.py            traces, multi-teacher, Magpie, NEFTune, EMA, replay
  train.py              LoRA/full SFT student training
  evaluate.py           local HF or OpenAI-compatible evaluation
  screen.py             config-driven method x budget x seed runner
  final_eval.py         one-time lighteval comparison for finalists
  smollm_tasks.py       SmolLM2 prompt and metric definitions for final_eval
  readiness.py          quality, decontamination, tune, resume, scaling
  report.py             seed aggregation and Pareto table
  configs/              screen definitions
  data/                 generated JSONL (gitignored)
  cache/                teacher response cache (gitignored)
  runs/                 training/eval outputs (gitignored)
```
