# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the framework-agnostic unified :class:`eyvan.track.EyvanTracker`."""

from __future__ import annotations

from pathlib import Path

import pytest

import eyvan.track as track
from eyvan.track._format import META_START, STREAM_META, STREAM_TABLES, decode_segment
from eyvan.track._store import store_for_uri
from eyvan.track.tracker.index import TrackingIndex


def _read_meta(store_dir: Path, run_id: str) -> list[dict]:
    store = store_for_uri(str(store_dir))
    records: list[dict] = []
    for key in sorted(store.list(f"{run_id}/{STREAM_META}/")):
        records.extend(decode_segment(store.get(key)))
    return records


def test_unified_tracker_standalone_lifecycle_and_collab_fields(tmp_path: Path) -> None:
    """Any Python job can use ``eyvan.track.EyvanTracker`` without JAX/PyTorch/NumPy."""
    store_root = tmp_path / "track-store"
    store_dir = store_root / "default" / "custom-rl"
    with track.EyvanTracker(
        uri=str(store_dir),
        project="custom-rl",
        name="standalone-ppo",
        group="sweep-a",
        owner="alice",
        visibility="SHARED",
        experiment="speedrun-1",
        tags=("ppo", "custom"),
        config={"lr": 1e-4, "batch_size": 32},
        flush_interval_s=0.05,
        report_progress=False,
    ) as tracker:
        assert tracker.enabled is True
        run = tracker.ensure_run()
        assert run is not None
        run_id = run.id

        axes = tracker.build_axes({"train/loss": 0.5, "tokens_per_step": 1024}, mode="train")
        assert axes["tokens"] == 1024.0
        assert axes["wall_s"] >= 0.0

        tracker.log_metrics({"train/loss": 0.5, "grad_norm": [0.1, 0.2, 0.3]}, step=1, axes=axes)
        tracker.log_checkpoint("/ckpt/step-1", step=1)
        tracker.log_eval_summary({"eval/acc": 0.875})
        tracker.log_table("samples", ["prompt", "score"], [["hello", 1.0]], step=1)

    meta = _read_meta(store_dir, run_id)
    start_rec = next(r for r in meta if r["op"] == META_START)
    assert start_rec["owner"] == "alice"
    assert start_rec["visibility"] == "shared"
    assert start_rec["experiment"] == "speedrun-1"
    assert "ppo" in start_rec["tags"]

    idx = TrackingIndex(tmp_path / "idx.db")
    scan = idx.scan(store_for_uri(str(store_root)))
    assert scan.errors == 0
    detail = idx.run_detail("default", "custom-rl", run_id)
    assert detail is not None
    assert detail["summary"]["checkpoint_path"] == "/ckpt/step-1"
    assert detail["summary"]["eval/acc"] == pytest.approx(0.875)
    assert detail["summary"]["total_tokens_seen"] == pytest.approx(1024.0)
    assert "train/loss" in detail["keys"]
    assert "grad_norm" in detail["hist_keys"]
    table_store = store_for_uri(str(store_dir))
    table_records = [
        rec
        for key in sorted(table_store.list(f"{run_id}/{STREAM_TABLES}/"))
        for rec in decode_segment(table_store.get(key))
    ]
    assert any(rec.get("key") == "samples" for rec in table_records)


def test_unified_tracker_rl_batch_and_agentic_episodes_pure_python(tmp_path: Path) -> None:
    """``log_rl_batch`` and ``log_agentic_episodes`` work with pure Python lists."""
    store_root = tmp_path / "rl-store"
    store_dir = store_root / "default" / "rl-bench"
    with track.EyvanTracker(
        uri=str(store_dir),
        project="rl-bench",
        name="pure-python-rl",
        flush_interval_s=0.05,
        report_progress=False,
    ) as tracker:
        run_id = tracker.ensure_run().id

        tracker.log_rl_batch(
            step=1,
            prompts=["What is 2+2?"],
            completions=["4", "5"],
            rewards=[1.0, 0.0],
            advantages=[1.0, -1.0],
            completion_mask=[[1, 1], [1, 0]],
            rewards_per_func=[[0.8, 0.2], [0.0, 0.0]],
            reward_func_names=["accuracy", "format"],
            reward_weights=[1.0, 1.0],
            old_per_token_logps=[[-0.2, -0.3], [-0.5, 0.0]],
            ref_per_token_logps=[[-0.25, -0.35], [-0.4, 0.0]],
            generation_factor=2,
        )

        episodes = [
            track.TrackedEpisode(
                reward=1.0,
                turns=(
                    track.TrackedTurn(reward=0.0, action_text="inspect", action_tokens=10, obs_tokens=20),
                    track.TrackedTurn(reward=1.0, action_text="patch", action_tokens=15, obs_tokens=5, terminated=True),
                ),
                action_tokens=25,
                group_key="p0",
                episode_id="s2-p0-g0",
                prompt_text="Fix the failing test",
                response_text="[Turn 1] inspect\n[Turn 2] patch",
                extra={"env_error": 0.0},
            ),
            track.TrackedEpisode(
                reward=0.0,
                turns=(track.TrackedTurn(reward=0.0, action_text="noop", action_tokens=8, truncated=True),),
                action_tokens=8,
                truncated=True,
                group_key="p0",
                episode_id="s2-p0-g1",
                prompt_text="Fix the failing test",
                response_text="[Turn 1] noop",
                extra={"env_error": 0.0},
            ),
        ]
        tracker.log_agentic_episodes(
            episodes,
            step=2,
            env_name="code-gym",
            advantages=[1.0, -1.0],
            comp_mask=[[1, 1], [1, 0]],
            policy_logps=[[-0.1, -0.2], [-0.3, 0.0]],
            ref_logps=[[-0.15, -0.25], [-0.35, 0.0]],
        )
        assert tracker.total_turns == 3
        assert tracker.total_action_tokens == 33

    idx = TrackingIndex(tmp_path / "rl_idx.db")
    scan = idx.scan(store_for_uri(str(store_root)))
    assert scan.errors == 0
    detail = idx.run_detail("default", "rl-bench", run_id)
    assert detail is not None
    assert detail["episodes"] == {"train": 2, "eval": 0}
    assert detail["rollouts"] == 2
    assert detail["completion_groups"] == 2
    assert "rl/reward_dist" in detail["hist_keys"]
    assert "rl/kl_dist" in detail["hist_keys"]
    assert "rl/action_tokens_dist" in detail["hist_keys"]


def test_normalize_visibility_validation() -> None:
    assert track.normalize_visibility(None) is None
    assert track.normalize_visibility("   ") is None
    assert track.normalize_visibility("  PRIVATE ") == "private"
    assert track.normalize_visibility("Shared") == "shared"
    assert track.normalize_visibility("team") == "team"
    with pytest.raises(ValueError, match="visibility"):
        track.normalize_visibility("public")
    with pytest.raises(TypeError, match="visibility"):
        track.normalize_visibility(123)
