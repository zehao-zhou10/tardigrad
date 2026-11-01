#!/usr/bin/env python3
"""Turn a raw corpus into the .txt shard layout litgpt's TextFiles expects.

    data/raw/train/*.txt
    data/raw/val/val.txt

litgpt tokenizes these itself on first run (litdata TokensLoader), so this step
only has to produce clean, sharded text.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import shutil
from pathlib import Path

SHARD_BYTES = 256 * 1024 * 1024


def purge_stale(out: Path) -> None:
    """Delete output from a previous run into the same --out.

    Two things would silently leak into the next training text otherwise:

    * higher-indexed shards from an earlier (bigger) corpus — the training
      glob ``data/raw/train/*.txt`` picks them up next to the fresh ones;
    * litgpt's tokenised cache directories (``data/raw/train/train`` and
      ``data/raw/val/val``), which make litgpt skip tokenisation entirely
      ("Preprocessed data found; reprocessing is skipped") and so train on
      the *old* corpus.

    Both are plain derived data, so rebuilding them is always correct.
    """
    removed = 0
    for prefix in ("train", "val"):
        d = out / prefix
        for stale in d.glob(f"{prefix}-*.txt"):
            stale.unlink()
            removed += 1
        cache = d / prefix  # litgpt/litdata writes its cache named like this
        if cache.is_dir():
            shutil.rmtree(cache)
            print(f"purged tokenised cache: {cache}")
    if removed:
        print(f"purged {removed} stale shard(s)")


def iter_texts(pattern: str):
    for path in sorted(glob.glob(pattern, recursive=True)):
        p = Path(path)
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = obj.get("text") or obj.get("content") or obj.get("document")
                    if text:
                        yield text
        elif p.suffix == ".parquet":
            import pyarrow.parquet as pq  # optional dependency

            for batch in pq.ParquetFile(p).iter_batches(columns=["text"]):
                yield from batch.column("text").to_pylist()
        else:
            yield p.read_text(encoding="utf-8", errors="replace")


class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.idx = 0
        self.written = 0
        self.fh = None
        self._open()

    def _open(self) -> None:
        path = self.out_dir / f"{self.prefix}-{self.idx:05d}.txt"
        self.fh = path.open("w", encoding="utf-8")
        self.written = 0
        self.idx += 1

    def write(self, text: str) -> None:
        if self.fh is None:
            self._open()
        self.fh.write(text.rstrip())
        self.fh.write("\n\n")
        self.written += len(text) + 2
        if self.written >= SHARD_BYTES:
            self.close()
            self._open()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="glob, e.g. 'data/raw-src/**/*.jsonl'")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--val-fraction", type=float, default=0.005)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    purge_stale(out)
    train = ShardWriter(out / "train", "train")
    val = ShardWriter(out / "val", "val")

    n_train = n_val = 0
    for text in iter_texts(args.input):
        if len(text) < args.min_chars:
            continue
        if rng.random() < args.val_fraction:
            val.write(text)
            n_val += 1
        else:
            train.write(text)
            n_train += 1

    train.close()
    val.close()
    print(f"train docs: {n_train:,}  val docs: {n_val:,}")
    print(f"shards: {out/'train'} -> {len(list((out/'train').glob('*.txt')))}, "
          f"{out/'val'} -> {len(list((out/'val').glob('*.txt')))}")
    if n_val == 0:
        raise SystemExit("no validation documents; lower --min-chars or raise --val-fraction")


if __name__ == "__main__":
    main()
