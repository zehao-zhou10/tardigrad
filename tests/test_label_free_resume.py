"""Pure-python tests for fine-run resume, mixed selection, and consensus."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

try:  # Normal path: the full package (with torch) is installed.
    from tardigrad.circuits.label_free_resume import (
        build_profile_checkpoint,
        checkpoint_effects,
        consensus_filter,
        ensure_out_dir_ready,
        load_profile_checkpoint,
        previous_run_files,
        profile_checkpoint_path,
        profile_signature,
        save_profile_checkpoint,
        select_mixed_rank_candidates,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - musl/no-torch smoke host
    if "torch" not in str(exc):
        raise
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tardigrad"
        / "circuits"
        / "label_free_resume.py"
    )
    spec = importlib.util.spec_from_file_location("_label_free_resume", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    build_profile_checkpoint = module.build_profile_checkpoint
    checkpoint_effects = module.checkpoint_effects
    consensus_filter = module.consensus_filter
    ensure_out_dir_ready = module.ensure_out_dir_ready
    load_profile_checkpoint = module.load_profile_checkpoint
    previous_run_files = module.previous_run_files
    profile_checkpoint_path = module.profile_checkpoint_path
    profile_signature = module.profile_signature
    save_profile_checkpoint = module.save_profile_checkpoint
    select_mixed_rank_candidates = module.select_mixed_rank_candidates


def test_out_dir_refuses_existing_run_without_resume(tmp_path):
    assert previous_run_files(tmp_path) == []
    ensure_out_dir_ready(tmp_path, resume=False)

    (tmp_path / "progress.jsonl").write_text("{}\n")
    assert "progress.jsonl" in previous_run_files(tmp_path)
    with pytest.raises(FileExistsError):
        ensure_out_dir_ready(tmp_path, resume=False)

    # --resume explicitly allows continuing in place.
    ensure_out_dir_ready(tmp_path, resume=True)


def test_out_dir_refuses_probe_or_recheck_json(tmp_path):
    (tmp_path / "probe.json").write_text(json.dumps({"ok": True}))
    with pytest.raises(FileExistsError):
        ensure_out_dir_ready(tmp_path, resume=False)
    (tmp_path / "probe.json").unlink()
    (tmp_path / "recheck.json").write_text(json.dumps({"ok": True}))
    with pytest.raises(FileExistsError):
        ensure_out_dir_ready(tmp_path, resume=False)
    ensure_out_dir_ready(tmp_path, resume=True)


def test_mixed_rank_selection_splits_top_and_bottom():
    ranked = [f"u{index}" for index in range(20)]
    selected = select_mixed_rank_candidates(ranked, 6, top_fraction=0.5, seed=7)

    assert len(selected["selected"]) == 6
    assert selected["top"] == ranked[:3]
    assert len(selected["bottom"]) == 3
    assert not set(selected["top"]) & set(selected["bottom"])
    assert selected["metadata"]["top_units"] == 3
    assert selected["metadata"]["bottom_units"] == 3
    assert selected["metadata"]["top_rank_cutoff"] == 3
    # The bottom sample is drawn from ranks >= 3, never from the top block.
    assert set(selected["bottom"]).issubset(set(ranked[3:]))
    # Deterministic for a fixed seed.
    again = select_mixed_rank_candidates(ranked, 6, top_fraction=0.5, seed=7)
    assert again["selected"] == selected["selected"]


def test_mixed_rank_selection_handles_small_pool_and_exclusions():
    ranked = ["a", "b", "c", "d"]
    all_units = select_mixed_rank_candidates(ranked, 10, top_fraction=0.5, seed=0)
    assert all_units["selected"] == ranked
    assert all_units["metadata"]["bottom_units"] == 0

    excluded = select_mixed_rank_candidates(
        ranked, 2, top_fraction=0.5, seed=0, exclude={"a", "b"}
    )
    assert excluded["selected"] == ["c", "d"]


def test_consensus_filter_keeps_clusters_above_threshold():
    clusters = [
        ["a", "b", "c"],
        ["d", "e"],
        ["f", "g", "h", "i"],
    ]
    scores = {"0": 0.8, "1": 0.2, "2": 0.4}
    filtered = consensus_filter(clusters, scores, 0.4)

    assert filtered["keep_indices"] == [0, 2]
    assert filtered["clusters"] == [clusters[0], clusters[2]]
    assert filtered["report"]["available"] is True
    assert filtered["report"]["dropped"] == [1]
    assert filtered["report"]["recurrence"]["0"]["kept"] is True
    assert filtered["report"]["recurrence"]["1"]["kept"] is False
    assert filtered["report"]["per_cluster_best_jaccard"]["2"] == pytest.approx(0.4)


def test_consensus_filter_is_noop_without_scores():
    clusters = [["a"], ["b"]]
    filtered = consensus_filter(clusters, {}, 0.4)
    assert filtered["keep_indices"] == [0, 1]
    assert filtered["clusters"] == clusters
    assert filtered["report"]["available"] is False


def test_consensus_filter_min_keep_takes_best_scoring():
    clusters = [["a"], ["b"], ["c"]]
    filtered = consensus_filter(clusters, {"0": 0.1, "1": 0.3, "2": 0.2}, 0.9, min_keep=1)
    assert filtered["keep_indices"] == [1]


def test_profile_checkpoint_roundtrip(tmp_path):
    candidates = ["L0.MLP.n1", "L0.MLP.d2"]
    signature = profile_signature(
        candidates,
        n_items=3,
        max_length=48,
        direction_rank=2,
        seed=0,
    )
    effects = {
        "L0.MLP.n1": [
            {"item_index": 0, "bucket": "step:retrieval", "effect": 0.25},
            {"item_index": 1, "bucket": "step:commitment", "effect": -0.5},
        ]
    }
    path = profile_checkpoint_path(tmp_path)
    save_profile_checkpoint(
        path,
        build_profile_checkpoint(
            signature=signature,
            candidates=candidates,
            effects_by_unit=effects,
            chunk_size=1,
            completed_chunks=1,
        ),
    )

    loaded = load_profile_checkpoint(path)
    assert loaded is not None
    assert loaded["completed_chunks"] == 1
    restored = checkpoint_effects(loaded, signature=signature, candidates=candidates)
    assert restored == effects


def test_profile_checkpoint_rejects_changed_inputs(tmp_path):
    candidates = ["L0.MLP.n1"]
    signature = profile_signature(
        candidates,
        n_items=3,
        max_length=48,
        direction_rank=2,
        seed=0,
    )
    path = profile_checkpoint_path(tmp_path)
    save_profile_checkpoint(
        path,
        build_profile_checkpoint(
            signature=signature,
            candidates=candidates,
            effects_by_unit={},
            chunk_size=1,
            completed_chunks=0,
        ),
    )
    other = profile_signature(
        candidates,
        n_items=4,
        max_length=48,
        direction_rank=2,
        seed=0,
    )
    loaded = load_profile_checkpoint(path)
    with pytest.raises(ValueError, match="signature mismatch"):
        checkpoint_effects(loaded, signature=other, candidates=candidates)
    with pytest.raises(ValueError, match="candidate order"):
        checkpoint_effects(loaded, signature=signature, candidates=["L0.MLP.n2"])
