#!/usr/bin/env python3
"""Download a pinned, reproducible pretraining mix from the Hugging Face Hub.

The repo deliberately ships no corpus. This script names the sources, their
licences, and a token budget, then streams only as much as the budget needs —
nothing is downloaded twice and the tail of a 10B-token dataset is never
touched.

    scripts/run_gpu.sh python scripts/fetch_corpus.py \
        --out data/src/fetched --tokens 950000000

Sources (all open, no token required):

    fineweb      HuggingFaceFW/fineweb-edu sample-10BT      ODC-By
    cosmopedia   HuggingFaceTB/smollm-corpus cosmopedia-v2  ODC-By
    code         codeparrot/codeparrot-clean                per-file licence
    wikipedia    wikimedia/wikipedia 20231101.en            CC-BY-SA
    math         open-web-math/open-web-math                ODC-By

The mix is a starting point for a 100M model, not a law. It over-weights
textbooks, code, and math relative to a web-only recipe because those carry
more reasoning per token at this scale. `--mix` overrides it.

Token counts are estimated as characters / 4. That is close enough for a
budget; `litgpt` reports the real count once the corpus is tokenised.

The output is JSONL: one `{"text": ..., "source": ...}` object per line, sharded
at 256 MB, plus `manifest.json`. `prepare_corpus.py` accepts it directly.

Files come from the Hub's parquet conversion endpoint rather than `datasets`'
streaming API. That endpoint is a plain file download: faster, resumable, and
not subject to the per-IP metadata rate limit anonymous `load_dataset` calls
hit. Shards are cached under `--cache`, so a second run reuses them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SHARD_BYTES = 256 * 1024 * 1024
PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset={repo}"


@dataclass(frozen=True)
class Source:
    key: str
    repo: str
    name: str | None
    split: str
    text_field: str
    licence: str


SOURCES: dict[str, Source] = {
    "fineweb": Source(
        "fineweb", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", "ODC-By"
    ),
    "cosmopedia": Source(
        "cosmopedia", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text", "ODC-By"
    ),
    "code": Source(
        "code", "codeparrot/codeparrot-clean", None, "train", "content", "see card"
    ),
    "wikipedia": Source(
        "wikipedia", "wikimedia/wikipedia", "20231101.en", "train", "text", "CC-BY-SA-3.0"
    ),
    "math": Source(
        "math", "open-web-math/open-web-math", None, "train", "text", "ODC-By"
    ),
}

# Reasoned starting mix. Synthetic data is added separately by gen_synthetic.py.
DEFAULT_MIX = {
    "fineweb": 0.60,
    "cosmopedia": 0.18,
    "code": 0.09,
    "wikipedia": 0.08,
    "math": 0.05,
}


def parse_mix(value: str) -> dict[str, float]:
    mix: dict[str, float] = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, weight = part.partition("=")
        key = key.strip()
        if key not in SOURCES:
            raise SystemExit(f"unknown source {key!r}; choose from {sorted(SOURCES)}")
        try:
            mix[key] = float(weight)
        except ValueError as exc:
            raise SystemExit(f"bad weight in {part!r}") from exc
    total = sum(mix.values())
    if total <= 0:
        raise SystemExit("mix weights must sum to more than zero")
    return {key: weight / total for key, weight in mix.items()}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ShardWriter:
    def __init__(self, out_dir: Path, source: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.source = source
        self.idx = 0
        self.written = 0
        self.docs = 0
        self.tokens = 0
        self.fh = None
        self._open()

    def _open(self) -> None:
        path = self.out_dir / f"{self.source}-{self.idx:05d}.jsonl"
        self.fh = path.open("w", encoding="utf-8")
        self.written = 0
        self.idx += 1

    def write(self, text: str) -> None:
        if self.fh is None:
            self._open()
        line = json.dumps({"text": text, "source": self.source}, ensure_ascii=False)
        self.fh.write(line)
        self.fh.write("\n")
        size = len(line) + 1
        self.written += size
        self.docs += 1
        self.tokens += estimate_tokens(text)
        if self.written >= SHARD_BYTES:
            self.close()
            self._open()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def parquet_files(source: Source) -> list[dict]:
    config = source.name or "default"
    url = PARQUET_API.format(repo=source.repo)
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = json.load(response)
    files = [
        item
        for item in payload.get("parquet_files", [])
        if item.get("config") == config and item.get("split") == source.split
    ]
    if not files:
        raise RuntimeError(f"no parquet files for {source.repo} {config}/{source.split}")
    files.sort(key=lambda item: item["filename"])
    return files


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url.rsplit('/', 1)[-1]}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        next_mark = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done >= next_mark:
                suffix = f"/{total / 1e6:.0f}" if total else ""
                print(f"  {done / 1e6:.0f}{suffix} MB", file=sys.stderr)
                next_mark = done + 64 * 1024 * 1024
    partial.replace(dest)
    return dest


def stream_source(source: Source, cache: Path):
    import pyarrow.parquet as pq

    for item in parquet_files(source):
        path = download(
            item["url"],
            cache / source.repo.replace("/", "__") / (source.name or "default") / item["filename"],
        )
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=2048, columns=[source.text_field]):
            for text in batch.column(0).to_pylist():
                if isinstance(text, str) and text.strip():
                    yield text


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="data/src/fetched")
    ap.add_argument("--tokens", type=int, default=950_000_000)
    ap.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in DEFAULT_MIX.items()))
    ap.add_argument("--sources", default=None, help="comma-separated subset of the mix")
    ap.add_argument("--cache", default="data/cache", help="downloaded parquet shards")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mix = parse_mix(args.mix)
    if args.sources:
        wanted = {part.strip() for part in args.sources.split(",") if part.strip()}
        unknown = wanted - set(mix)
        if unknown:
            raise SystemExit(f"--sources not in mix: {sorted(unknown)}")
        mix = {key: weight for key, weight in mix.items() if key in wanted}
        total = sum(mix.values())
        mix = {key: weight / total for key, weight in mix.items()}

    out = Path(args.out)
    budget = {key: int(args.tokens * weight) for key, weight in mix.items()}

    print(f"target: {args.tokens:,} tokens across {len(mix)} source(s)")
    for key, tokens in sorted(budget.items(), key=lambda item: -item[1]):
        source = SOURCES[key]
        print(f"  {key:<11} {tokens:>12,}  {source.repo} [{source.licence}]")
    if args.dry_run:
        return

    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise SystemExit(f"{manifest_path} exists; pass --force to replace it")
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"target_tokens": args.tokens, "mix": mix, "sources": {}}
    started = time.time()

    for key, tokens in sorted(budget.items(), key=lambda item: -item[1]):
        source = SOURCES[key]
        # A previous fetch into the same tree may have stopped later than
        # this run's budget; leftover higher-indexed shards would silently
        # rejoin the corpus through prepare_corpus's glob. Eject them first.
        for stale in (out / key).glob(f"{key}-*.jsonl"):
            stale.unlink()
        writer = ShardWriter(out / key, key)
        skipped = False
        print(f"\n== {key}: {source.repo} {source.name or ''}".rstrip())
        try:
            for text in stream_source(source, Path(args.cache)):
                writer.write(text)
                if writer.tokens >= tokens:
                    break
                if writer.docs % 20_000 == 0:
                    print(
                        f"  {writer.tokens:>12,} tokens  {writer.docs:>9,} docs",
                        file=sys.stderr,
                    )
        except Exception as exc:  # one bad source must not waste the rest
            skipped = True
            print(f"  skipped: {exc}", file=sys.stderr)
        finally:
            writer.close()

        manifest["sources"][key] = {
            "repo": source.repo,
            "config": source.name,
            "licence": source.licence,
            "tokens": writer.tokens,
            "docs": writer.docs,
            "shards": writer.idx,
            "skipped": skipped,
        }
        print(f"  wrote {writer.tokens:,} tokens / {writer.docs:,} docs")

    manifest["elapsed_seconds"] = round(time.time() - started, 1)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    total = sum(item["tokens"] for item in manifest["sources"].values())
    print(f"\ntotal: {total:,} estimated tokens")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
