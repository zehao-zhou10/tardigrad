"""Beam search over short edit chains, with a matched random control.

Search scores use the search split only. The held-out split is scored
after the beam has chosen a chain. Partial chains may sit below the base.
Every evaluated chain is logged.
"""

from __future__ import annotations

import random

from tardigrad.edit.components import Component, restore_state, snapshot_state
from tardigrad.edit.edits import ablate_component_weights, targeted_finetune
from tardigrad.edit.heal import repair_components


def chain_eval_count(n_candidates: int, beam: int, depth: int) -> int:
    """How many non-empty chains one beam evaluates. The random control doubles this."""
    if n_candidates < 1 or beam < 1 or depth < 1:
        return 0
    total = int(n_candidates)
    width = min(int(beam), int(n_candidates))
    for level in range(1, int(depth)):
        total += width * max(0, int(n_candidates) - level)
    return total


def top_candidates(
    report: dict,
    skill: str,
    count: int,
    kinds: tuple[str, ...],
    *,
    exclude_layers: tuple[int, ...] = (),
) -> list[Component]:
    blocked = {int(layer) for layer in exclude_layers}
    rows = [
        row
        for row in report["skills"][skill]["components"]
        if row["kind"] in kinds and int(row["layer"]) not in blocked
    ]
    rows.sort(key=lambda row: float(row["zero_effect"]), reverse=True)
    chosen = []
    for row in rows[: max(0, int(count))]:
        head = row.get("head")
        chosen.append(Component(str(row["kind"]), int(row["layer"]), None if head is None else int(head)))
    return chosen


def matched_random(chosen: list[Component], pool: list[Component], rng: random.Random, *, exclude: set[str] | None = None) -> list[Component]:
    """Same number and kinds as ``chosen``, drawn from ``pool``."""
    blocked = set(exclude or ())
    buckets: dict[str, list[Component]] = {}
    for item in pool:
        if item.name in blocked:
            continue
        buckets.setdefault(item.kind, []).append(item)
    for kind in buckets:
        rng.shuffle(buckets[kind])
    picked = []
    used: set[str] = set()
    for comp in chosen:
        options = [item for item in buckets.get(comp.kind, []) if item.name not in used]
        if not options:
            raise ValueError(f"no random component of kind {comp.kind}")
        take = options[0]
        used.add(take.name)
        picked.append(take)
    return picked


def search_beam(
    candidates: list[Component],
    *,
    beam: int,
    depth: int,
    evaluate,
    base_score: float,
    source: str,
) -> dict:
    """Keep the best ``beam`` chains at each depth. Do not drop chains below the base."""
    if beam < 1 or depth < 1:
        raise ValueError("beam and depth must be positive")
    frontier: list[tuple[Component, ...]] = [()]
    log = []
    best_chain: tuple[Component, ...] = ()
    best_score = float(base_score)
    for level in range(int(depth)):
        scored = []
        for chain in frontier:
            used = {comp.name for comp in chain}
            for cand in candidates:
                if cand.name in used:
                    continue
                nxt = chain + (cand,)
                value = float(evaluate(nxt))
                log.append(
                    {
                        "source": source,
                        "depth": level + 1,
                        "chain": [comp.name for comp in nxt],
                        "score": value,
                        "below_base": value < float(base_score),
                    }
                )
                scored.append((value, nxt))
        if not scored:
            break
        scored.sort(key=lambda item: item[0], reverse=True)
        frontier = [chain for _, chain in scored[: int(beam)]]
        # Depth 0 always keeps its best chain, even when that chain is below the base.
        if level == 0 or scored[0][0] >= best_score:
            best_score = scored[0][0]
            best_chain = scored[0][1]
    return {
        "best_chain": best_chain,
        "best_score": float(best_score),
        "frontier": frontier,
        "log": log,
        "n_evaluated": len(log),
        "n_below_base": sum(1 for row in log if row["below_base"]),
    }


def _apply_chain(model, chain: tuple[Component, ...], *, repair_between: bool, repair_k: int, batches: list, ledger, steps: int, lr: float) -> None:
    for index, comp in enumerate(chain):
        ablate_component_weights(model, [comp])
        between = repair_between and index < len(chain) - 1
        if between:
            targets = repair_components(model, [comp.layer], repair_k, None)
            targeted_finetune(model, batches, targets, ledger, steps=steps, lr=lr)


def run_edit_beam(
    model,
    *,
    candidates: list[Component],
    pool: list[Component],
    beam: int,
    depth: int,
    seed: int,
    score_search,
    score_heldout,
    repair_between: bool,
    repair_k: int,
    batches: list,
    ledger,
    repair_steps: int,
    repair_lr: float,
) -> dict:
    """Search on ``score_search``. Score held-out only for the two winners."""
    base_state = snapshot_state(model)

    def search_value(chain: tuple[Component, ...]) -> float:
        restore_state(model, base_state)
        _apply_chain(
            model,
            chain,
            repair_between=repair_between,
            repair_k=repair_k,
            batches=batches,
            ledger=ledger,
            steps=repair_steps,
            lr=repair_lr,
        )
        return float(score_search())

    base_score = search_value(())
    mapped = search_beam(candidates, beam=beam, depth=depth, evaluate=search_value, base_score=base_score, source="map")
    rng = random.Random(int(seed) + 17)
    random_pool = matched_random(candidates, pool, rng, exclude={comp.name for comp in candidates})
    random_found = search_beam(
        random_pool,
        beam=beam,
        depth=depth,
        evaluate=search_value,
        base_score=base_score,
        source="random",
    )

    def heldout(chain: tuple[Component, ...]) -> dict:
        restore_state(model, base_state)
        _apply_chain(
            model,
            chain,
            repair_between=repair_between,
            repair_k=repair_k,
            batches=batches,
            ledger=ledger,
            steps=repair_steps,
            lr=repair_lr,
        )
        return score_heldout()

    random_scores = heldout(random_found["best_chain"])
    edited_scores = heldout(mapped["best_chain"])
    chain_log = [{"source": "base", "depth": 0, "chain": [], "score": base_score, "below_base": False}]
    chain_log.extend(mapped["log"])
    chain_log.extend(random_found["log"])
    return {
        "op": "edit_beam",
        "candidates": [comp.name for comp in candidates],
        "random_candidates": [comp.name for comp in random_pool],
        "best_chain": [comp.name for comp in mapped["best_chain"]],
        "random_chain": [comp.name for comp in random_found["best_chain"]],
        "search_base": base_score,
        "search_best": mapped["best_score"],
        "search_random": random_found["best_score"],
        "n_evaluated": len(chain_log),
        "n_below_base": mapped["n_below_base"] + random_found["n_below_base"],
        "chain_log": chain_log,
        "edited_scores": edited_scores,
        "random_scores": random_scores,
        "repair_between": bool(repair_between),
        "beam": int(beam),
        "depth": int(depth),
    }
