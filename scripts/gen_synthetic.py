#!/usr/bin/env python3
"""Generate knowledge-free reasoning text: fictional worlds plus procedures.

The idea is PhantomWiki's: invent a consistent universe, describe it in
Wikipedia-like articles, and ask multi-hop questions whose answers are
verifiable from those articles. Nothing in the text is a real fact, so a model
cannot pass by memorising the corpus; it can only learn to compose relations,
follow a chain, and say "unknown" when the chain is missing.

The second half is procedural: arithmetic, sorting, reversal, copying, and
in-context rules, rendered in the same ``Input:`` / ``Output:`` shape the eval
suite uses. That teaches format and short procedures without teaching facts.

    python scripts/gen_synthetic.py --tokens 50000000 --out data/src/synthetic

Deterministic for a given seed. Output is JSONL sharded at 256 MB, with a
manifest that records the seed and token estimate.

This is a data generator, not a benchmark. It intentionally overlaps in *form*
with ``src/tardigrad/eval.py`` and not in *content*: different seed, different names,
different worlds.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

SHARD_BYTES = 256 * 1024 * 1024

ONSETS = (
    "b d f g h j k l m n p r s t v z br dr fl gr kl pl pr sk sl st tr vr zh "
    "ch sh th"
).split()
VOWELS = "a e i o u ai ei ou".split()
CODAS = "n l r s t m k d v".split()

FIELDS = (
    "cartography geology linguistics metallurgy optics botany acoustics "
    "hydrology topology agronomy clockmaking navigation"
).split()

ROLES = (
    "surveyor archivist cartographer translator quartermaster registrar "
    "inspector curator navigator analyst"
).split()


def make_word(rng: random.Random, syllables: int = 2) -> str:
    parts = []
    for _ in range(syllables):
        parts.append(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS))
    return "".join(parts)


def make_name(rng: random.Random) -> str:
    return f"{make_word(rng, 2).capitalize()} {make_word(rng, 2).capitalize()}"


def unique_names(rng: random.Random, n: int, taken: set[str] | None = None) -> list[str]:
    taken = set() if taken is None else taken
    out: list[str] = []
    while len(out) < n:
        name = make_name(rng)
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


class World:
    """A small fictional country with people, cities, regions, and employers."""

    def __init__(self, rng: random.Random, n_people: int = 24) -> None:
        self.rng = rng
        self.country = make_name(rng)
        taken = {self.country}
        self.regions = unique_names(rng, rng.randint(3, 5), taken)
        self.region_country = {region: self.country for region in self.regions}
        self.cities = unique_names(rng, rng.randint(6, 10), taken)
        self.city_region = {
            city: rng.choice(self.regions) for city in self.cities
        }
        self.orgs = unique_names(rng, rng.randint(4, 7), taken)
        self.org_city = {org: rng.choice(self.cities) for org in self.orgs}
        self.org_field = {org: rng.choice(FIELDS) for org in self.orgs}
        self.people = sorted(unique_names(rng, n_people, taken))
        self.birth_city = {p: rng.choice(self.cities) for p in self.people}
        self.employer = {p: rng.choice(self.orgs) for p in self.people}
        self.field = {p: self.org_field[self.employer[p]] for p in self.people}
        self.role = {p: rng.choice(ROLES) for p in self.people}

        shuffled = self.people[:]
        rng.shuffle(shuffled)
        self.spouse: dict[str, str] = {}
        for i in range(0, len(shuffled) - 1, 2):
            a, b = shuffled[i], shuffled[i + 1]
            self.spouse[a] = b
            self.spouse[b] = a
        # Odd one out has no spouse; that is deliberate, it feeds refusals.
        self.unmarried = [p for p in self.people if p not in self.spouse]

    def article(self, person: str) -> str:
        city = self.birth_city[person]
        region = self.city_region[city]
        org = self.employer[person]
        org_city = self.org_city[org]
        born = self.rng.choice(
            [
                f"{person} was born in {city}.",
                f"{person} comes from {city}.",
                f"{city} is the birthplace of {person}.",
            ]
        )
        works = self.rng.choice(
            [
                f"{person} works at {org}, an organisation based in {org_city}.",
                f"{person} is employed by {org}, which is based in {org_city}.",
                f"{org}, based in {org_city}, employs {person}.",
            ]
        )
        lines = [
            f"# {person}",
            "",
            f"{person} is a {self.role[person]} working in {self.field[person]}.",
            f"{born} {city} is a city in {region}, which is a region of {self.country}.",
            works,
        ]
        if person in self.spouse:
            lines.append(
                self.rng.choice(
                    [
                        f"{person} is married to {self.spouse[person]}.",
                        f"{person} and {self.spouse[person]} are married.",
                    ]
                )
            )
        else:
            lines.append(f"{person} is not married.")
        lines += [
            "",
            "## Relations",
            f"- born in: {city}",
            f"- birthplace region: {region}",
            f"- birthplace country: {self.country}",
            f"- works at: {org}",
            f"- employer city: {org_city}",
            f"- field: {self.field[person]}",
        ]
        if person in self.spouse:
            lines.append(f"- married to: {self.spouse[person]}")
        return "\n".join(lines)

    def _qa(self, facts: list[str], question: str, trace: str, answer: str) -> str:
        fact_block = "\n".join(f"- {line}" for line in facts)
        return (
            f"Facts:\n{fact_block}\n\n"
            f"Question: {question}\n"
            f"Reasoning: {trace}\n"
            f"Answer: {answer}"
        )

    def questions(self, person: str) -> list[str]:
        city = self.birth_city[person]
        region = self.city_region[city]
        org = self.employer[person]
        org_city = self.org_city[org]
        field = self.field[person]

        out = [
            self._qa(
                [f"{person} was born in {city}."],
                self.rng.choice(
                    [
                        f"Where was {person} born?",
                        f"In which city was {person} born?",
                        f"What is the birthplace of {person}?",
                    ]
                ),
                f"The facts say {person} was born in {city}.",
                city,
            ),
            self._qa(
                [f"{person} was born in {city}.", f"{city} is in {region}."],
                f"Which region was {person} born in?",
                f"{person} was born in {city}, and {city} is in {region}.",
                region,
            ),
            self._qa(
                [
                    f"{person} was born in {city}.",
                    f"{city} is in {region}.",
                    f"{region} is in {self.country}.",
                ],
                f"Which country was {person} born in?",
                f"{person} was born in {city}, {city} is in {region}, "
                f"and {region} is in {self.country}. So the answer is {self.country}.",
                self.country,
            ),
            self._qa(
                [f"{person} works at {org}.", f"{org} is based in {org_city}."],
                f"Where is the organisation that {person} works at?",
                f"{person} works at {org}, and {org} is based in {org_city}.",
                org_city,
            ),
            self._qa(
                [
                    f"{person} works at {org}.",
                    f"{org} is based in {org_city}.",
                    f"{org_city} is in {self.city_region[org_city]}.",
                    f"{self.city_region[org_city]} is in {self.country}.",
                ],
                f"Which country is the employer of {person} based in?",
                f"{person} works at {org}, {org} is in {org_city}, "
                f"{org_city} is in {self.city_region[org_city]}, so the answer is "
                f"{self.country}.",
                self.country,
            ),
            self._qa(
                [f"{person} works in {field}.", f"{person} is a {self.role[person]}."],
                f"What field does {person} work in?",
                f"The facts say {person} works in {field}.",
                field,
            ),
        ]

        if person in self.spouse:
            spouse = self.spouse[person]
            spouse_city = self.birth_city[spouse]
            out.append(
                self._qa(
                    [f"{person} is married to {spouse}.", f"{spouse} was born in {spouse_city}."],
                    f"Where was the spouse of {person} born?",
                    f"{person} is married to {spouse}, and {spouse} was born in "
                    f"{spouse_city}.",
                    spouse_city,
                )
            )
            out.append(
                self._qa(
                    [
                        f"{person} is married to {spouse}.",
                        f"{spouse} was born in {spouse_city}.",
                        f"{spouse_city} is in {self.city_region[spouse_city]}.",
                        f"{self.city_region[spouse_city]} is in {self.country}.",
                    ],
                    f"Which country was the spouse of {person} born in?",
                    f"{person} is married to {spouse}, who was born in {spouse_city}, "
                    f"which is in {self.city_region[spouse_city]}, so the answer is "
                    f"{self.country}.",
                    self.country,
                )
            )
        else:
            out.append(
                self._qa(
                    [f"{person} is not married."],
                    f"Where was the spouse of {person} born?",
                    f"The facts do not mention a spouse for {person}, so the answer "
                    "is unknown.",
                    "unknown",
                )
            )

        # A question the facts cannot answer. The correct behaviour is refusal.
        out.append(
            self._qa(
                [f"{person} was born in {city}.", f"{person} works at {org}."],
                f"What is the favourite colour of {person}?",
                "The facts do not state a favourite colour, so the answer is unknown.",
                "unknown",
            )
        )
        return out

    def counterfactual(self, person: str) -> str:
        """A question whose answer follows a fact that was just replaced."""
        other = self.birth_city[self.rng.choice(self.people)]
        city = self.birth_city[person]
        if other == city:
            other = next(c for c in self.cities if c != city)
        region = self.city_region[other]
        return self._qa(
            [
                f"{person} was born in {other}.",
                f"{other} is in {region}.",
                f"{region} is in {self.country}.",
            ],
            f"Which region was {person} born in?",
            f"The facts say {person} was born in {other}, and {other} is in "
            f"{region}. So the answer is {region}.",
            region,
        )

    def eval_style(self, person: str) -> str:
        """The exact prompt shape used by eval_model.py."""
        city = self.birth_city[person]
        region = self.city_region[city]
        facts = (
            f"{person} was born in {city}.\n"
            f"{city} is in {region}.\n"
            f"{region} is in {self.country}."
        )
        return (
            "Answer the question using only the facts. "
            "If the facts do not contain the answer, write unknown.\n\n"
            f"Input: {facts}\n\nQuestion: which country was {person} born in?\n"
            f"Output: {self.country}"
        )


def gen_procedural(rng: random.Random) -> list[str]:
    out: list[str] = []

    n = rng.randint(2, 5)
    nums = [rng.randint(10, 99) for _ in range(n)]
    total = sum(nums)
    trace = " + ".join(map(str, nums))
    out.append(
        f"Input: {' + '.join(map(str, nums))}\n"
        f"Reasoning: {trace} = {total}\nOutput: {total}"
    )

    n = rng.randint(3, 8)
    nums = [rng.randint(0, 99) for _ in range(n)]
    ordered = sorted(nums)
    out.append(
        f"Input: {' '.join(map(str, nums))}\n"
        f"Reasoning: compare the numbers and place them in increasing order.\n"
        f"Output: {' '.join(map(str, ordered))}"
    )

    words = [make_word(rng) for _ in range(rng.randint(3, 7))]
    out.append(f"Input: {' '.join(words)}\nOutput: {' '.join(reversed(words))}")

    words = [make_word(rng) for _ in range(rng.randint(3, 7))]
    out.append(f"Input: {' '.join(words)}\nOutput: {' '.join(words)}")

    symbols = [make_word(rng, 1) for _ in range(4)]
    values = rng.sample(range(1, 10), 4)
    mapping = dict(zip(symbols, values))
    query = [rng.choice(symbols) for _ in range(rng.randint(3, 6))]
    rules = "; ".join(f"{s} = {mapping[s]}" for s in symbols)
    answer = " ".join(str(mapping[s]) for s in query)
    out.append(
        f"Rule: {rules}\nInput: {' '.join(query)}\n"
        f"Reasoning: replace each symbol using the rule.\nOutput: {answer}"
    )
    return out


class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self.prefix = prefix
        self.idx = 0
        self.written = 0
        self.docs = 0
        self.tokens = 0
        self.fh = None
        self._open()

    def _open(self) -> None:
        path = self.out_dir / f"{self.prefix}-{self.idx:05d}.jsonl"
        self.fh = path.open("w", encoding="utf-8")
        self.written = 0
        self.idx += 1

    def write(self, text: str, kind: str) -> None:
        if self.fh is None:
            self._open()
        line = json.dumps({"text": text, "source": "synthetic", "kind": kind},
                          ensure_ascii=False)
        self.fh.write(line + "\n")
        self.written += len(line) + 1
        self.docs += 1
        self.tokens += max(1, len(text) // 4)
        if self.written >= SHARD_BYTES:
            self.close()
            self._open()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="data/src/synthetic")
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--world-share", type=float, default=0.7)
    ap.add_argument("--people-per-world", type=int, default=24)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    # A previous run with a larger budget may have left higher-indexed shards
    # behind (each rerun only overwrites them from 00000 up); the manifest
    # would still lie about the token count. Eject every old shard first.
    for stale in out_dir.glob("synthetic-*.jsonl"):
        stale.unlink()
    writer = ShardWriter(out_dir, "synthetic")
    started = time.time()
    worlds = 0

    while writer.tokens < args.tokens:
        if rng.random() < args.world_share:
            world = World(rng, args.people_per_world)
            worlds += 1
            for person in world.people:
                writer.write(world.article(person), "article")
                for qa in world.questions(person):
                    writer.write(qa, "qa")
            for _ in range(6):
                person = rng.choice(world.people)
                writer.write(world.counterfactual(person), "counterfactual")
                writer.write(world.eval_style(person), "eval")
        else:
            for text in gen_procedural(rng):
                writer.write(text, "procedural")

        if worlds % 50 == 0 and worlds:
            print(
                f"  {writer.tokens:>12,} tokens  {writer.docs:>9,} docs  "
                f"{worlds:>4} worlds",
                flush=True,
            )

    writer.close()
    manifest = {
        "seed": args.seed,
        "target_tokens": args.tokens,
        "tokens": writer.tokens,
        "docs": writer.docs,
        "shards": writer.idx,
        "worlds": worlds,
        "world_share": args.world_share,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {writer.tokens:,} tokens / {writer.docs:,} docs to {args.out}")
    print(f"worlds: {worlds}  elapsed: {manifest['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
