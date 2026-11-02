"""SmolLM2 task table for lighteval 0.11.

The screen must not import this module. ``final_eval`` loads it as a custom
task file. Prompts follow the SmolLM2 evaluation script. The metric is
character-normalized accuracy that ignores one leading space. That is the
0.11 form of ``loglikelihood_acc_norm_nospace``.
"""

from __future__ import annotations

import numpy as np

from lighteval.metrics.metrics_sample import ExactMatches, LoglikelihoodAcc
from lighteval.metrics.normalizations import LogProbCharNorm, gsm8k_normalizer
from lighteval.metrics.utils.metric_utils import SampleLevelMetric
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod

from experiments.distill.final_eval import (
    arc_query,
    commonsense_query,
    gsm8k_query,
    hellaswag_choices,
    hellaswag_query,
    mmlu_cloze_instruction,
    mmlu_cloze_query,
    openbook_query,
    piqa_query,
    winogrande_parts,
)


def _acc_norm() -> SampleLevelMetric:
    return SampleLevelMetric(
        metric_name="acc_norm",
        sample_level_fn=LoglikelihoodAcc(
            logprob_normalization=LogProbCharNorm(ignore_first_space=True)
        ),
        category=SamplingMethod.LOGPROBS,
        corpus_level_fn=np.mean,
        higher_is_better=True,
    )


def _gsm8k_qem() -> SampleLevelMetric:
    return SampleLevelMetric(
        metric_name="qem",
        sample_level_fn=ExactMatches(
            strip_strings=True,
            normalize_gold=gsm8k_normalizer,
            normalize_pred=gsm8k_normalizer,
        ),
        category=SamplingMethod.GENERATIVE,
        corpus_level_fn=np.mean,
        higher_is_better=True,
    )


def _gold_index(value) -> int:
    if value is None or value == "":
        return -1
    return int(value)


def prompt_hellaswag(line, task_name: str = None):
    endings = line["endings"]
    return Doc(
        task_name=task_name,
        query=hellaswag_query(line["activity_label"], line["ctx_a"], line["ctx_b"]),
        choices=hellaswag_choices(endings),
        gold_index=_gold_index(line["label"]),
    )


def prompt_arc(line, task_name: str = None):
    labels = list(line["choices"]["label"])
    return Doc(
        task_name=task_name,
        query=arc_query(line["question"]),
        choices=[f" {choice}" for choice in line["choices"]["text"]],
        gold_index=labels.index(line["answerKey"]),
    )


def prompt_piqa(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=piqa_query(line["goal"]),
        choices=[f" {line['sol1']}", f" {line['sol2']}"],
        gold_index=_gold_index(line["label"]),
    )


def prompt_winogrande(line, task_name: str = None):
    query, choices, gold = winogrande_parts(line["sentence"], line["option1"], line["option2"], line["answer"])
    return Doc(task_name=task_name, query=query, choices=choices, gold_index=gold)


def prompt_openbook(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=openbook_query(line["question_stem"]),
        choices=[f" {choice}" for choice in line["choices"]["text"]],
        gold_index=["A", "B", "C", "D", "E"].index(line["answerKey"].strip()),
    )


def prompt_commonsense(line, task_name: str = None):
    labels = list(line["choices"]["label"])
    return Doc(
        task_name=task_name,
        query=commonsense_query(line["question"]),
        choices=[f" {choice}" for choice in line["choices"]["text"]],
        gold_index=labels.index(line["answerKey"].strip()),
        instruction="",
    )


def prompt_mmlu(line, task_name: str = None):
    subject = str(line["subject"])
    return Doc(
        task_name=task_name,
        query=mmlu_cloze_query(subject, line["question"]),
        choices=[f" {choice}" for choice in line["choices"]],
        gold_index=_gold_index(line["answer"]),
        instruction=mmlu_cloze_instruction(subject),
    )


def prompt_gsm8k(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=gsm8k_query(line["question"]),
        choices=[f" {line['answer']}"],
        gold_index=0,
    )


def _mc(name, prompt, repo, subset, eval_splits, revision=None, avail=None):
    return LightevalTaskConfig(
        name=name,
        prompt_function=prompt,
        suite=["custom"],
        hf_repo=repo,
        hf_subset=subset,
        hf_revision=revision,
        hf_avail_splits=avail or ["train", "validation", "test"],
        evaluation_splits=eval_splits,
        metrics=[_acc_norm()],
        generation_size=None,
        stop_sequence=None,
        version=1,
    )


# Dataset scripts for the original PIQA and Winogrande repos do not load on
# datasets 5. The parquet mirrors keep the same validation rows.
TASKS_TABLE = [
    _mc(
        "arc:easy",
        prompt_arc,
        "ai2_arc",
        "ARC-Easy",
        ["test"],
        revision="210d026faf9955653af8916fad021475a3f00453",
    ),
    _mc(
        "arc:challenge",
        prompt_arc,
        "ai2_arc",
        "ARC-Challenge",
        ["test"],
        revision="210d026faf9955653af8916fad021475a3f00453",
    ),
    _mc("hellaswag", prompt_hellaswag, "hellaswag", "default", ["validation"]),
    _mc("piqa", prompt_piqa, "lighteval/piqa", "plain_text", ["validation"]),
    _mc("winogrande", prompt_winogrande, "winogrande", "winogrande_xl", ["validation"]),
    _mc(
        "openbook_qa",
        prompt_openbook,
        "allenai/openbookqa",
        "main",
        ["validation"],
        revision="388097ea7776314e93a529163e0fea805b8a6454",
    ),
    _mc(
        "commonsense_qa",
        prompt_commonsense,
        "tau/commonsense_qa",
        "default",
        ["validation"],
        revision="94630fe30dad47192a8546eb75f094926d47e155",
    ),
    _mc(
        "mmlu",
        prompt_mmlu,
        "cais/mmlu",
        "all",
        ["test"],
        revision="c30699e8356da336a370243923dbaf21066bb9fe",
        avail=["test", "validation", "dev", "auxiliary_train"],
    ),
    LightevalTaskConfig(
        name="gsm8k",
        prompt_function=prompt_gsm8k,
        suite=["custom"],
        hf_repo="openai/gsm8k",
        hf_subset="main",
        hf_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
        hf_avail_splits=["train", "test"],
        evaluation_splits=["test"],
        few_shots_split="train",
        few_shots_select="random_sampling_from_train",
        generation_size=256,
        stop_sequence=["Question:", "Question"],
        metrics=[_gsm8k_qem()],
        version=1,
    ),
]
