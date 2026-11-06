#!/usr/bin/env python3
"""CPU-only dry-run for the recheck / ultrawide fine pipelines.

Checks the smoke and production configs, the frozen-cluster artifact, the pure
resume helpers, and (when torch/transformers are installed) imports both
drivers without running a model forward.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [
    "experiments/distill/configs/label-free-structure-fine-recheck-passers.yaml",
    "experiments/distill/configs/label-free-structure-fine-recheck-passers-smoke.yaml",
    "experiments/distill/configs/label-free-structure-fine-ultrawide.yaml",
    "experiments/distill/configs/label-free-structure-fine-ultrawide-smoke.yaml",
    "experiments/distill/configs/label-free-structure-fine-pythia-160m.yaml",
    "experiments/distill/configs/label-free-structure-fine-pythia-160m-smoke.yaml",
    "experiments/distill/configs/label-free-structure-fine-falcon-h1-90m.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=ROOT)
    args = parser.parse_args()

    try:
        from tardigrad.circuits.label_free_resume import (
            consensus_filter,
            profile_signature,
            select_mixed_rank_candidates,
        )
    except ModuleNotFoundError as exc:  # musl/no-torch host
        if "torch" not in str(exc):
            raise
        import importlib.util

        module_path = ROOT / "src/tardigrad/circuits/label_free_resume.py"
        spec = importlib.util.spec_from_file_location("_label_free_resume", module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        consensus_filter = module.consensus_filter
        profile_signature = module.profile_signature
        select_mixed_rank_candidates = module.select_mixed_rank_candidates

    for relative in CONFIGS:
        path = args.config_dir / relative
        payload = yaml.safe_load(path.read_text())
        run_cfg = payload.get("label_free") or payload
        assert payload.get("name"), path
        for key in ("model", "device", "seed", "data"):
            assert key in run_cfg, f"{path}: missing {key}"
        print(f"config ok: {relative} ({run_cfg.get('device')}/{run_cfg.get('model')})")

    frozen_path = (
        ROOT / "experiments/distill/artifacts/wide-20261105-0048-pass-clusters.json"
    )
    frozen = json.loads(frozen_path.read_text())
    assert {"3", "13", "11", "5"}.issubset(set(frozen["clusters"])), frozen["clusters"].keys()
    for cluster_id in ("3", "13", "11", "5"):
        cluster = frozen["clusters"][cluster_id]
        assert cluster["members"], cluster_id
        assert cluster["post_hoc_dominant_label"], cluster_id
        print(
            f"frozen cluster {cluster_id}: members={len(cluster['members'])} "
            f"label={cluster['post_hoc_dominant_label']}"
        )

    ranked = [f"u{index}" for index in range(10)]
    mixed = select_mixed_rank_candidates(ranked, 4, seed=0)
    assert len(mixed["top"]) == 2 and len(mixed["bottom"]) == 2
    keep = consensus_filter([["a"], ["b"]], {"0": 0.5, "1": 0.1}, 0.4)
    assert keep["keep_indices"] == [0]
    signature = profile_signature(ranked, n_items=2, max_length=8, direction_rank=2, seed=0)
    assert signature == profile_signature(
        ranked, n_items=2, max_length=8, direction_rank=2, seed=0
    )
    print("resume helpers ok")

    try:
        import experiments.distill.label_free_cluster_recheck  # noqa: F401
        import experiments.distill.label_free_structure_search  # noqa: F401
    except ModuleNotFoundError as exc:
        print(f"driver imports skipped: {exc}")
    else:
        print("driver imports ok")


if __name__ == "__main__":
    main()
