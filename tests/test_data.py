"""Checks for the corpus fetcher and the synthetic generator (no network)."""

import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves annotations through sys.modules; register first.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fetch_corpus = load("fetch_corpus", "scripts/fetch_corpus.py")
gen_synthetic = load("gen_synthetic", "scripts/gen_synthetic.py")
prepare_corpus = load("prepare_corpus", "scripts/prepare_corpus.py")


def test_mix_parsing_normalises():
    mix = fetch_corpus.parse_mix("fineweb=3,wikipedia=1")
    assert abs(mix["fineweb"] - 0.75) < 1e-9
    assert abs(mix["wikipedia"] - 0.25) < 1e-9


def test_token_estimate():
    assert fetch_corpus.estimate_tokens("a" * 400) == 100
    assert fetch_corpus.estimate_tokens("") == 1


def test_world_is_self_consistent():
    rng = random.Random(0)
    world = gen_synthetic.World(rng, n_people=12)

    assert len(set(world.people)) == len(world.people)
    assert len(set(world.cities)) == len(world.cities)
    assert all(city in world.city_region for city in world.cities)
    assert all(org in world.org_city for org in world.orgs)

    for person in world.people:
        article = world.article(person)
        city = world.birth_city[person]
        region = world.city_region[city]
        assert city in article
        assert region in article
        assert world.country in article

        questions = world.questions(person)
        assert len(questions) >= 7
        assert all("Question:" in qa and "Answer:" in qa for qa in questions)
        # A refusal example is always present.
        assert any("unknown" in qa for qa in questions)


def test_counterfactual_changes_the_region():
    rng = random.Random(1)
    world = gen_synthetic.World(rng, n_people=12)
    for person in world.people[:4]:
        text = world.counterfactual(person)
        answer = text.rsplit("Answer: ", 1)[1].strip()
        facts = text.split("Facts:")[1].split("Question:")[0]
        birth = next(line for line in facts.splitlines() if "was born in" in line)
        city = birth.rstrip(".").split("was born in ")[1]
        assert answer in world.regions
        assert answer == world.city_region[city]


def test_procedural_answers_are_correct():
    rng = random.Random(2)
    for _ in range(50):
        for text in gen_synthetic.gen_procedural(rng):
            if text.startswith("Input: ") and "+" in text:
                expr = text.splitlines()[0][len("Input: "):]
                expected = sum(int(part) for part in expr.split(" + "))
                got = int(text.rsplit("Output: ", 1)[1])
                assert got == expected


def test_prepare_corpus_purges_stale_output(tmp_path):
    """A rerun into the same --out must not leave shards from the old corpus."""
    src = tmp_path / "src"
    src.mkdir()
    for i in range(40):
        (src / f"doc-{i}.txt").write_text("some filler text long enough. " * 40)
    out = tmp_path / "raw"

    argv = sys.argv
    shard_bytes = prepare_corpus.SHARD_BYTES
    try:
        sys.argv = [
            "prepare_corpus", "--input", str(src / "*.txt"),
            "--out", str(out), "--val-fraction", "0.4",
        ]
        prepare_corpus.SHARD_BYTES = 64  # each doc rotates to its own shard
        prepare_corpus.main()
        shards = sorted((out / "train").glob("train-*.txt"))
        assert len(shards) > 1

        prepare_corpus.SHARD_BYTES = 16 * 1024 * 1024  # one shard now
        prepare_corpus.main()
    finally:
        sys.argv = argv
        prepare_corpus.SHARD_BYTES = shard_bytes

    assert (out / "train" / "train-00000.txt").exists()
    assert not (out / "train" / "train-00001.txt").exists()
    assert not (out / "val" / "val-00001.txt").exists()
    # no litdata cache directories pretending a stale tokenisation is current
    assert not (out / "train" / "train").exists()
    assert not (out / "val" / "val").exists()


def test_prepare_corpus_purges_litdata_cache(tmp_path):
    """litgpt skips tokenisation when data/raw/{train,val}/<name> exists."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "doc.txt").write_text("fresh corpus text " * 100)
    (src / "doc2.txt").write_text("fresher corpus text " * 100)
    out = tmp_path / "raw"
    cache_train = out / "train" / "train"
    cache_val = out / "val" / "val"
    cache_train.mkdir(parents=True); cache_val.mkdir(parents=True)
    (out / "train" / "train-00009.txt").write_text("stale shard")

    argv = sys.argv
    try:
        sys.argv = [
            "prepare_corpus", "--input", str(src / "*.txt"),
            "--out", str(out), "--val-fraction", "0.5",
        ]
        prepare_corpus.main()
    finally:
        sys.argv = argv

    assert not cache_train.exists()
    assert not cache_val.exists()
    assert (out / "train" / "train-00000.txt").read_text().startswith("fresh")


def test_gen_synthetic_purges_stale_shards(tmp_path):
    """A rerun with a smaller budget must not leave old higher-index shards."""
    argv = sys.argv
    old_shard_bytes = gen_synthetic.SHARD_BYTES
    try:
        sys.argv = ["gen", "--out", str(tmp_path), "--tokens", "120000"]
        gen_synthetic.SHARD_BYTES = 2000  # force multiple shards cheaply
        gen_synthetic.main()
        shards = sorted(tmp_path.glob("synthetic-*.jsonl"))
        assert len(shards) > 1
        big = {p.name: p.stat().st_size for p in shards}

        sys.argv = ["gen", "--out", str(tmp_path), "--tokens", "15000"]
        gen_synthetic.main()
        after = sorted(tmp_path.glob("synthetic-*.jsonl"))
        assert len(after) < len(shards)
        assert all(p.name in big for p in after)  # no stale surplus shards
    finally:
        sys.argv = argv
        gen_synthetic.SHARD_BYTES = old_shard_bytes
