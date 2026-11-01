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
    ap.add_argument("--cfg", "--config", dest="cfg", default="configs/generated/tardigrad-100m.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--global-batch-size", type=int, default=None)
    ap.add_argument("--save-interval", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse(sys.argv[1:])
    # Must happen before litgpt is imported: its parser reads sys.argv.
    sys.argv = [sys.argv[0]]

    import os
    import torch

    # litgpt's TextFiles.prepare_data spawns os.cpu_count() - 1 tokenizer
    # workers; cap it so it does not OOM the host. Tokenisation is cached
    # after the first run, so this only matters on a fresh corpus.
    import litgpt.data.text_files as _tf

    _tok = int(os.environ.get("TARDIGRAD_TOKENIZE_WORKERS", "2"))
    _tf.os.cpu_count = lambda: _tok + 1

    # Ampere matmuls default to full FP32 precision; that is ~8-10x slower
    # on a 4090 than TF32. litgpt does not set this for us.
    torch.set_float32_matmul_precision(
        os.environ.get("TARDIGRAD_MATMUL_PRECISION", "high")
    )

    # litgpt always wraps the model in torch.compile. On this single 4090 the
    # Inductor pass is slow and holds ~20 GB of GPU memory; eager mode is the
    # reliable overnight default. (Inductor gave no measurable speedup at 100M.)
    if os.environ.get("TARDIGRAD_COMPILE", "0") != "1":
        torch.compile = lambda model, *args, **kwargs: model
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

    # Save a checkpoint when the container is stopped (docker stop -> SIGTERM)
    # instead of throwing the current run away. train.sh execs python so the
    # signal reaches this process rather than the shell.
    import signal

    _orig_fit = _pretrain.fit

    def _fit_with_interrupt_checkpoint(*a, **kw):
        try:
            return _orig_fit(*a, **kw)
        except KeyboardInterrupt:
            state = kw.get("state")
            fabric = kw.get("fabric")
            out_dir = kw.get("out_dir")
            if state is not None and fabric is not None and out_dir is not None:
                step = state.get("step_count", state.get("iter_num", 0))
                path = Path(out_dir) / f"step-{step:08d}" / "lit_model.pth"
                try:
                    _pretrain.save_checkpoint(
                        fabric, state, kw.get("tokenizer_dir"), path
                    )
                    fabric.print(f"saved interrupted checkpoint: {path}")
                except Exception as exc:
                    fabric.print(f"could not save interrupted checkpoint: {exc}")
            raise

    _pretrain.fit = _fit_with_interrupt_checkpoint

    def _on_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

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
        # Keep the maximum loss from a stop bounded: ~10% of the run, capped.
        auto_save = max(1, min(50, max(1, args.max_steps) // 10))
        train["save_interval"] = args.save_interval or auto_save
        train["lr_warmup_steps"] = min(
            train.get("lr_warmup_steps") or 0, max(1, args.max_steps // 5)
        )
        print(f"max_steps={args.max_steps} -> max_tokens={train['max_tokens']:,}")

    if args.save_interval is not None:
        train["save_interval"] = args.save_interval
    eval_cfg = dict(raw["eval"])
    if args.eval_interval is not None:
        eval_cfg["interval"] = args.eval_interval

    if args.max_steps is not None:
        eval_cfg["final_validation"] = False
        eval_cfg["initial_validation"] = False

    data_cfg = dict(raw["data"])
    data = TextFiles(
        train_data_path=Path(data_cfg["train_data_path"]),
        val_data_path=Path(data_cfg["val_data_path"]) if data_cfg.get("val_data_path") else None,
    )
    data.num_workers = int(os.environ.get("TARDIGRAD_DATA_WORKERS", "0"))

    setup(
        model_name="",  # unused when model_config is supplied
        model_config=model_config,
        out_dir=Path(args.out_dir or raw["out_dir"]),
        precision=raw["precision"],
        resume=args.resume or raw.get("resume", False),
        data=data,
        train=TrainArgs(**train),
        eval=EvalArgs(**eval_cfg),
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
        resolved = dict(raw)
        resolved["train"] = train
        resolved["eval"] = eval_cfg
        (out_dir / "hparams.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))


if __name__ == "__main__":
    main()
