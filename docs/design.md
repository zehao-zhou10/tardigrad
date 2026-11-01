# Design

## The thesis

Knowledge capacity is ~2 bits per parameter, linear, and survives quantization
(Allen-Zhu & Li, ICLR'25). At 100M parameters that is:

$$
100 \times 10^6 \times 2 = 200\ \text{Mbit} = 25\ \text{MB}
$$

25 MB is not a knowledge store. It is a program. So the system must be split:

| Component | Holds | Property |
|---|---|---|
| weights | skill: syntax, format, procedure, tool syntax, refusal, citation | cheap, reusable, does not expire |
| index | facts: long tail, recency, provenance | unbounded, updatable |
| verifier/tools | arithmetic, execution, tests | exact, external |

This is RAG with an explicit division of labour, and it is the standard
production pattern. RETRO (7.5B + 2T-token index, competitive with models ~10x
larger) is the canonical evidence that retrieval substitutes for parameters on
knowledge.

## Why 100M and not 0.8B

At a fixed tokens-per-parameter ratio, training cost scales as \(N^2\). On one
4090 at ~58 TFLOPS effective:

| Params | 100 tok/param |
|---|---|
| 100M | ~1.2 days |
| 800M | ~66 days |

At 100M you get an *ablation loop*: a 1B-token run is ~3 hours, so learning
rate, data mix, and architecture can actually be swept. At 0.8B you get one
shot and no science.

## What this model is not

It will not match a frontier model. The binding constraints are not reasoning:

1. **Knowledge** — 25 MB, a hard counting bound.
2. **Calibration** — a verifier must be roughly as capable as the generator, so
   a small model cannot bootstrap past its own errors.
3. **Horizon** — errors compound over long tasks, which is what frontier
   benchmarks actually measure now.

Reasoning itself may well be cheap; the evidence (2.7M-param chess models,
grokked arithmetic, TinyStories at 1-10M) supports that. The disagreement with
"tiny models can be as capable" is about the package, not about reasoning.

## Training plan

1. Baseline reproduction on ~10B tokens, to get a reference loss curve.
2. Tokenizer on the target distribution.
3. Pretrain 20-30B tokens (~300 tokens/param).
4. Continued pretrain on domain data.
5. SFT for retrieval-conditioned behaviour.

## Eval plan

Written before training, with three splits that most "small beats large" claims
fail:

- **paraphrase split** — catches memorization
- **distractor split** — context present but not containing the answer; correct
  response is refusal
- **length-stratified** — 1 step / 10 steps / 100 steps, to find where horizon
  breaks

Prediction to be tested: competitive at 1-10 steps, cliff by 100.

## Open questions

- Does a verifier-closed loop (compiler, unit tests) move the horizon cliff?
- What is the minimum parameter count for reliable multi-document reading?
- Does skill-only pretraining plus a fixed RAG pipeline beat a larger base model
  with a thin fine-tune, on the same corpus?
