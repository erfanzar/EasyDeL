# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only tests for the unified EyvanTracker and BaseTrainer tracking foundation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from easydel.trainers import (
    AgentFlowConfig,
    AgentFlowTrainer,
    BaseTrainer,
    EyvanTracker,
    GRPOConfig,
    GRPOTrainer,
    TrackedEpisode,
    TrackedTurn,
    Trainer,
    TrainingArguments,
)
from eyvan.track._store import store_for_uri
from eyvan.track.tracker.index import TrackingIndex

pytestmark = pytest.mark.cpu_ok


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setattr(TrainingArguments, "_setup_distributed", lambda self: None)
    for key in (
        "EYVAN_TRACKING_URI",
        "EYVAN_WORKLOAD_ID",
        "EYVAN_PROGRESS_URL",
        "EYVAN_MANAGED_RESULT_TOKEN",
        "EYVAN_DISTRIBUTED_PROCESS_ID",
        "JAX_PROCESS_ID",
        "EYVAN_ATTEMPT",
    ):
        monkeypatch.delenv(key, raising=False)


class _CustomFutureRLTrainer(Trainer):
    """Minimal custom RL trainer inheriting BaseTrainer (via Trainer) with zero Eyvan boilerplate."""


def test_unified_tracker_identity_across_arguments_base_trainer_and_agent_flow(tmp_path: Path):
    args = GRPOConfig(
        model_name="org/custom-rl-model",
        use_wandb=False,
        save_directory=None,
        use_eyvan_track=True,
        eyvan_track_uri=str(tmp_path / "default" / "identity-proj"),
        eyvan_track_project="identity-proj",
        beta=0.0,
    )
    inner = object.__new__(GRPOTrainer)
    inner.arguments = args
    inner._model = None
    inner.config = None
    inner.model_state = None
    inner._preprocess_batch_input = lambda state, batch, is_train: (batch, {})

    flow = AgentFlowTrainer(
        arguments=AgentFlowConfig(max_turns=2, group_size=1),
        trainer=inner,
        environment="custom_env",
    )

    assert isinstance(inner, BaseTrainer)
    assert isinstance(args.eyvan_tracker, EyvanTracker)
    assert isinstance(inner.tracker, EyvanTracker)
    assert inner.tracker.arguments is args
    assert flow.tracker is inner.tracker

    # Distinct trainers sharing one config keep independent monotonic counters.
    second = object.__new__(GRPOTrainer)
    second.arguments = args
    assert second.tracker is not inner.tracker
    inner.tracker.tokens_seen = 512.0
    assert second.tracker.tokens_seen == 0.0


def test_base_trainer_unified_tracking_api_end_to_end_index_scan(tmp_path: Path):
    store_root = tmp_path / "unified_store"
    scope_uri = store_root / "default" / "unified-rl"
    args = TrainingArguments(
        model_name="org/future-rl-7b",
        use_wandb=False,
        save_directory=None,
        use_eyvan_track=True,
        eyvan_track_uri=str(scope_uri),
        eyvan_track_project="unified-rl",
        eyvan_track_flush_interval_s=0.1,
    )
    trainer = object.__new__(_CustomFutureRLTrainer)
    trainer.arguments = args
    trainer._model = None
    trainer.config = None
    trainer.model_state = None

    # 1. Direct primitive methods on BaseTrainer.
    assert trainer.track_episode(1.0, 3, success=True, env="demo_env", step=1) is True
    assert (
        trainer.track_episodes(
            [
                {"ret": 0.5, "length": 2, "success": True},
                TrackedEpisode(reward=0.0, num_steps=4, success=False, extra={"retries": 2.0}),
            ],
            env="demo_env",
            step=1,
        )
        == 2
    )
    assert (
        trainer.track_rollout(
            tracks={"reward": [0.0, 1.0]},
            actions=["search", "answer"],
            episode_id="custom-ep-0",
            env="demo_env",
            step=1,
        )
        is True
    )
    assert (
        trainer.track_completions(
            "What is 2+2?",
            ["4", "5"],
            rewards=[1.0, 0.0],
            advantages=[1.0, -1.0],
            tokens=[1, 1],
            group="manual-g0",
            step=1,
        )
        is True
    )
    assert trainer.track_distributions({"custom/score": np.array([0.1, 0.9, 0.5])}, step=1) == 1
    assert trainer.track_table("samples/preview", ["prompt", "answer"], [["hi", "hello"]], step=1) is True
    trainer.track_checkpoint("/tmp/ckpt-step-1", step=1)
    trainer.track_summary({"custom_summary_flag": 1.0})

    # 2. Single-turn RL batch entry point on BaseTrainer.
    trainer.track_rl_batch(
        step=2,
        prompts=["p0", "p0"],
        completions=["good", "bad"],
        rewards=np.array([1.0, 0.0], dtype=np.float32),
        rewards_per_func=np.array([[1.0], [0.0]], dtype=np.float32),
        reward_func_names=["accuracy"],
        advantages=np.array([1.0, -1.0], dtype=np.float32),
        completion_mask=np.array([[1, 1, 0], [1, 0, 0]], dtype=np.float32),
        ref_per_token_logps=np.array([[-0.5, -0.5, 0.0], [-0.4, 0.0, 0.0]], dtype=np.float32),
        old_per_token_logps=np.array([[-0.4, -0.4, 0.0], [-0.5, 0.0, 0.0]], dtype=np.float32),
        truncated_flags=[False, True],
        generation_factor=2,
    )

    # 3. Multi-turn / agentic entry point on BaseTrainer.
    agentic_eps = [
        TrackedEpisode(
            reward=1.0,
            turns=(
                TrackedTurn(reward=0.0, action_text="run pytest", action_tokens=4, obs_tokens=10),
                TrackedTurn(reward=1.0, action_text="fix bug", action_tokens=6, obs_tokens=0, terminated=True),
            ),
            action_tokens=10,
            env="swe_env",
            group_key="p0",
            episode_id="s3-p0-g0",
            prompt_text="Fix the failing test",
            response_text="[Turn 0] run pytest\n[Turn 1] fix bug",
            extra={"tool_calls": 2.0},
        ),
        TrackedEpisode(
            reward=0.0,
            turns=(TrackedTurn(reward=0.0, action_text="give up", action_tokens=3, truncated=True),),
            action_tokens=3,
            truncated=True,
            env="swe_env",
            group_key="p0",
            episode_id="s3-p0-g1",
            prompt_text="Fix the failing test",
            response_text="[Turn 0] give up",
        ),
    ]
    trainer.track_agentic_episodes(
        agentic_eps,
        step=3,
        is_train=True,
        env_name="swe_env",
        advantages=np.array([1.0, -1.0], dtype=np.float32),
    )
    assert trainer.tracker.total_turns == 3
    assert trainer.tracker.total_action_tokens == 13

    run_id = trainer.eyvan_run.id
    trainer.finish()
    assert trainer.eyvan_run is None

    idx = TrackingIndex(tmp_path / "unified.db")
    scan = idx.scan(store_for_uri(str(store_root)))
    assert scan.errors == 0
    detail = idx.run_detail("default", "unified-rl", run_id)
    assert detail is not None
    assert detail["status"] == "finished"
    # 1 + 2 direct episodes + 2 agentic episodes = 5 train episodes
    assert detail["episodes"] == {"train": 5, "eval": 0}
    # 1 direct rollout + 2 agentic rollouts = 3 rollouts
    assert detail["rollouts"] == 3
    # 1 direct + 1 rl_batch + 1 agentic completion group = 3 groups
    assert detail["completion_groups"] == 3
    assert detail["summary"]["last_checkpoint_path"] == "/tmp/ckpt-step-1"
    assert detail["summary"]["custom_summary_flag"] == pytest.approx(1.0)
