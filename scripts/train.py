#!/usr/bin/env python3
"""Launch litgpt pretraining from the project config.

Two litgpt quirks this works around:

1. litgpt's CLI (jsonargparse) refuses a config that supplies `model_config`
   without `model_name`. We call `litgpt.pretrain.setup` with real objects.
2. jsonargparse owns `--config` and reads `sys.argv` when litgpt is imported, so
   it would parse *our* flags and *our* YAML. We parse our own arguments first,
   then blank `sys.argv` before importing litgpt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", "--config", dest="cfg", default="configs/generated/wren-100m.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--global-batch-size", type=int, default=None)
    return ap.parse_args(argv)


def main() -> None:
    args = parse(sys.argv[1:])
    # Must happen before litgpt is imported: its parser reads sys.argv.
    sys.argv = [sys.argv[0]]

    from litgpt import Config
    from litgpt import pretrain as _pretrain
    from litgpt.args import EvalArgs, TrainArgs
    from litgpt.data import TextFiles

    # setup() calls capture_hparams(), which builds a jsonargparse parser from the
    # call signature and parses sys.argv. That makes it consume this script's
    # flags (and its --cfg YAML). Hyperparams are only logged, so stub it out.
    # save_hyperparameters() does the same via capture_parser at every checkpoint.
    _pretrain.capture_hparams = lambda: {}
    _pretrain.save_hyperparameters = lambda *a, **k: None

    from litgpt.pretrain import setup

    raw = yaml.safe_load(Path(args.cfg).read_text())

    model_config = Config(**raw["model_config"])
    print(
        f"model: {model_config.name}  layers={model_config.n_layer} "
        f"d={model_config.n_embd} heads={model_config.n_head}/{model_config.n_query_groups} "
        f"vocab={model_config.padded_vocab_size}"
    )

    train = dict(raw["train"])
    if args.micro_batch_size is not None:
        train["micro_batch_size"] = args.micro_batch_size
    if args.global_batch_size is not None:
        train["global_batch_size"] = args.global_batch_size

    # litgpt controls run length with max_tokens only (no max_steps argument).
    if args.max_steps is not None:
        seq = train.get("max_seq_length") or model_config.block_size
        train["max_tokens"] = args.max_steps * train["global_batch_size"] * seq
        train["save_interval"] = max(1, args.max_steps)
        train["lr_warmup_steps"] = min(
            train.get("lr_warmup_steps") or 0, max(1, args.max_steps // 5)
        )
        print(f"max_steps={args.max_steps} -> max_tokens={train['max_tokens']:,}")

    data_cfg = dict(raw["data"])
    data = TextFiles(
        train_data_path=Path(data_cfg["train_data_path"]),
        val_data_path=Path(data_cfg["val_data_path"]) if data_cfg.get("val_data_path") else None,
    )

    setup(
        model_name="",  # unused when model_config is supplied
        model_config=model_config,
        out_dir=Path(args.out_dir or raw["out_dir"]),
        precision=raw["precision"],
        resume=raw.get("resume", False),
        data=data,
        train=TrainArgs(**train),
        eval=EvalArgs(**raw["eval"]),
        optimizer=raw["optimizer"],
        devices=raw["devices"],
        num_nodes=raw["num_nodes"],
        tokenizer_dir=Path(raw["tokenizer_dir"]),
        logger_name=raw["logger_name"],
        seed=raw["seed"],
    )

    # Record the resolved config next to the checkpoints: litgpt's own
    # hyperparameter capture is stubbed out above.
    out_dir = Path(args.out_dir or raw["out_dir"])
    if out_dir.is_dir():
        (out_dir / "hparams.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))


if __name__ == "__main__":
    main()
