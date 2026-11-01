"""Checks for the corpus fetcher and the synthetic generator (no network)."""

import importlib.util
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
