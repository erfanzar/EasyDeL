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

"""Regression tests for deep RL audit fixes in GFPO, ReplayBuffer, PAPO, AsyncRolloutMixin, and CompactionRL."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from easydel.trainers.async_grpo_trainer import async_grpo_trainer as async_grpo
from easydel.trainers.compaction_reinforcement_learning_trainer import CompactionRLConfig, CompactionRLTrainer
from easydel.trainers.group_filtered_policy_optimization import GFPOConfig, GFPOTrainer
from easydel.trainers.grpo_replay_buffer_trainer import GRPOWithReplayBufferTrainer
from easydel.trainers.grpo_replay_buffer_trainer.replay_buffer import _ReplayBuffer
from easydel.trainers.papo_trainer import PAPOConfig, PAPOTrainer
from jax import numpy as jnp


def test_gfpo_masked_truncated_rows_get_neg_inf_and_negative_rewards_prefer_shorter():
    """Masked truncated completions never beat valid ones, and negative rewards do not invert length preference."""
    trainer = object.__new__(GFPOTrainer)
    trainer.arguments = GFPOConfig(
        num_generations=4,
        num_remains_in_group=2,
        filter_by_efficiency=True,
        filter_by_length=True,
        efficiency_weight=0.5,
        length_weight=0.5,
    )
    trainer.group_filter_func = None

    # Row 0: truncated (completion_mask all 0, true attn len 4), partial reward 0.5 -> must be -inf!
    # Row 1: valid complete (len 4), reward 1.0 -> must rank in top 2!
    # Row 2: valid complete (len 2), reward 1.0 -> highest score (shorter + correct)!
    # Row 3: truncated (completion_mask all 0, true attn len 4), reward 0.0 -> must be -inf!
    ids = jnp.ones((4, 4), dtype=jnp.int32)
    comp_mask = jnp.asarray([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=jnp.int32)
    attn_mask = jnp.asarray([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=jnp.int32)
    rewards = jnp.asarray([0.5, 1.0, 1.0, 0.0], dtype=jnp.float32)

    scores = trainer._default_filter_func(ids, rewards, comp_mask, completion_attention_mask=attn_mask)
    assert float(scores[0]) == float("-inf")
    assert float(scores[3]) == float("-inf")
    assert np.isfinite(float(scores[1])) and np.isfinite(float(scores[2]))
    assert float(scores[2]) > float(scores[1])

    selected = trainer._select_rollout_indices(ids, comp_mask, rewards, 4, completion_attention_mask=attn_mask)
    assert set(np.asarray(selected).tolist()) == {1, 2}

    # Negative rewards: shorter bad response (len 1, reward -1) must beat longer bad response (len 4, reward -1).
    neg_mask = jnp.asarray([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=jnp.int32)
    neg_rewards = jnp.asarray([-1.0, -1.0], dtype=jnp.float32)
    neg_scores = trainer._default_filter_func(
        jnp.ones((2, 4), dtype=jnp.int32), neg_rewards, neg_mask, completion_attention_mask=neg_mask
    )
    assert float(neg_scores[0]) > float(neg_scores[1])


def test_replay_buffer_rejects_nan_dead_groups_self_duplication_and_side_key_mismatch():
    """ReplayBuffer rejects NaN scores & all-truncated groups, samples before insert, and checks side keys."""
    buf = _ReplayBuffer(max_size=2, seed=0)
    buf.add(float("nan"), {"bad": True})
    buf.add(float("inf"), {"bad": True})
    assert len(buf) == 0

    trainer = object.__new__(GRPOWithReplayBufferTrainer)
    trainer.arguments = SimpleNamespace(num_generations=2, esurge_importance_sampling_mode="token_truncate")
    trainer._pad_token_id = 0
    trainer.replay_buffer = _ReplayBuffer(max_size=4, seed=0)

    # Batch 1: group 0 is all-truncated (mask=0) with non-zero advantages (must NOT be added!);
    # group 1 is live informative (added), group 2 is flat (must NOT be replaced by group 1 from the same step!).
    batch1 = {
        "prompt_ids": jnp.asarray([[1], [2], [3]], dtype=jnp.int32),
        "prompt_mask": jnp.ones((3, 1), dtype=jnp.int32),
        "completion_ids": jnp.asarray([[10, 11], [12, 13], [20, 21], [22, 23], [30, 31], [32, 33]], dtype=jnp.int32),
        "completion_mask": jnp.asarray([[0, 0], [0, 0], [1, 1], [1, 1], [1, 1], [1, 1]], dtype=jnp.int32),
        "advantages": jnp.asarray([2.0, -2.0, 1.0, -1.0, 0.0, 0.0], dtype=jnp.float32),
        "num_items_in_batch": jnp.asarray(8),
    }
    out1, metrics1 = trainer._apply_replay_buffer(batch1)
    assert metrics1["replay_groups_added"] == 1
    assert metrics1["replay_groups_replaced"] == 0
    assert len(trainer.replay_buffer) == 1
    # Stored group must be group 1 (prompt 2), never dead group 0 (prompt 1).
    assert int(trainer.replay_buffer.sample(1)[0]["prompt_ids"][0, 0]) == 2
    # Group 2 was not self-duplicated with group 1 on the same step.
    assert int(out1["prompt_ids"][2, 0]) == 3

    # Batch 2 has sampling_per_token_logps, while buffer's stored group lacks it -> must NOT leave stale logps!
    batch2 = {
        "prompt_ids": jnp.asarray([[9]], dtype=jnp.int32),
        "prompt_mask": jnp.ones((1, 1), dtype=jnp.int32),
        "completion_ids": jnp.asarray([[90, 91], [92, 93]], dtype=jnp.int32),
        "completion_mask": jnp.ones((2, 2), dtype=jnp.int32),
        "advantages": jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        "sampling_per_token_logps": jnp.full((2, 2), -0.7, dtype=jnp.float32),
        "num_items_in_batch": jnp.asarray(4),
    }
    out2, metrics2 = trainer._apply_replay_buffer(batch2)
    assert metrics2["replay_groups_replaced"] == 0
    assert int(out2["prompt_ids"][0, 0]) == 9


def test_papo_objective_mask_respects_multiturn_observation_gaps_and_multihost_gather(monkeypatch):
    """PAPO prefix/suffix/alternate masks index active tokens so multi-turn observation gaps don't wipe Turn 2."""
    # Turn 1: 4 active tokens [0..3], Tool obs: 6 zero tokens [4..9], Turn 2: 4 active tokens [10..13] (total 8 active).
    mask = jnp.asarray([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=jnp.int32)
    trainer = object.__new__(PAPOTrainer)
    trainer.arguments = PAPOConfig(mask_type="suffix", mask_ratio=0.25)
    # 25% of 8 active tokens = drop last 2 active tokens (cols 12, 13); keep 6 active tokens (4 in Turn 1, 2 in Turn 2).
    suffix_masked = np.asarray(trainer._papo_objective_mask(mask))[0]
    np.testing.assert_array_equal(suffix_masked, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0])

    trainer.arguments = PAPOConfig(mask_type="prefix", mask_ratio=0.25)
    # 25% prefix of 8 active tokens = drop first 2 active tokens (cols 0, 1); keep cols 2, 3 and all of Turn 2.
    prefix_masked = np.asarray(trainer._papo_objective_mask(mask))[0]
    np.testing.assert_array_equal(prefix_masked, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])

    # Multi-host reward column gather: process_allgather concatenates host-local columns cleanly.
    from easydel.trainers.papo_trainer import papo_trainer as papo_mod

    trainer.arguments = PAPOConfig(perception_loss_weight=0.5)
    trainer._all_gather = lambda x: x
    monkeypatch.setattr(papo_mod.jax, "process_count", lambda: 2)
    monkeypatch.setattr(
        papo_mod.multihost_utils,
        "process_allgather",
        lambda arr, tiled=True: np.concatenate([arr, arr + 10.0], axis=0),
    )
    model_batch = {
        "prompt_ids": jnp.ones((2, 2), dtype=jnp.int32),
        "completion_ids": jnp.ones((4, 2), dtype=jnp.int32),
        "advantages": jnp.zeros((4,), dtype=jnp.float32),
    }
    shaped, metrics = trainer._apply_papo_reward_columns(
        model_batch, {"perception": np.asarray([1.0], dtype=np.float32)}, local_prompt_count=1
    )
    assert metrics["papo/reward_columns"] == 1
    assert "papo/perception_reward_skipped_shape_mismatch" not in metrics
    np.testing.assert_allclose(np.asarray(shaped["advantages"]), [0.5, 0.5, 5.5, 5.5], atol=1e-6)


def test_compaction_rl_whitening_before_cross_segment_correction_preserves_sign_and_ratio():
    """Whitening before cross-segment GAE preserves early-segment signs and exact ``(gamma * lam)^N_after`` ratio."""
    trainer = object.__new__(CompactionRLTrainer)
    trainer.arguments = CompactionRLConfig(
        gamma=0.9,
        lam=0.9,
        policy_gae_mode="fixed",
        length_adaptive_gae=False,
        whiten_advantages=True,
        cross_trajectory_gae=True,
        max_prompt_length=128,
        max_completion_length=16,
    )
    trainer.rollout_provider = None
    # Two trajectories; traj 0 has 2 segments (seg 0: 2 tokens, seg 1: 4 tokens -> N_after for seg 0 is 4).
    # Choose values/rewards so local GAE has a positive batch mean, where post-scaling shift_mean would flip seg 0.
    done_mask = jnp.asarray([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=jnp.float32)
    # Row 0: traj 0 seg 0 (2 active tokens); Row 1: traj 0 seg 1 (4 active tokens); Row 2: traj 1 seg 0.
    action_mask = jnp.asarray([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=jnp.float32)
    rewards = jnp.asarray([[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
    batch = {
        "input_ids": jnp.ones((3, 5), dtype=jnp.int32),
        "attention_mask": jnp.ones((3, 5), dtype=jnp.int32),
        "action_mask": action_mask,
        "done_mask": done_mask,
        "rewards": rewards,
        "behavior_logps": jnp.zeros((3, 4), dtype=jnp.float32),
        "trajectory_ids": jnp.asarray([0, 0, 1], dtype=jnp.int32),
        "segment_ids": jnp.asarray([0, 1, 0], dtype=jnp.int32),
    }
    trainer.compute_critic_values = lambda *a, **kw: jnp.zeros((3, 4), dtype=jnp.float32)
    trainer.critic_state = SimpleNamespace(graphstate=None, graphother=None)
    prepared = trainer._prepare_target_batch(batch)
    adv = np.asarray(prepared["advantages"])
    # Row 0 (winning seg 0) and Row 1 (winning seg 1) have identical positive local GAE at their last action token;
    # after whiten-then-scale, row 0 must STILL be strictly positive and scaled by exactly (0.9 * 0.9)^4!
    assert adv[0, 1] > 0.0 and adv[1, 3] > 0.0
    expected_factor = (0.9 * 0.9) ** 4
    np.testing.assert_allclose(adv[0, 1] / adv[1, 3], expected_factor, rtol=1e-5)

    # Also verify runtime prompt_length != max_prompt_length works in _score_rollout_policy_and_values.
    trainer.compute_actor_logps_full = lambda gs, go, ids, mask: jnp.arange(ids.shape[1] - 1, dtype=jnp.float32)[
        None, :
    ]
    trainer.compute_critic_values = lambda gs, go, ids, mask: (
        jnp.arange(ids.shape[1] - 1, dtype=jnp.float32)[None, :] + 100.0
    )
    actor_state = SimpleNamespace(graphstate=None, graphother=None)
    # Prompt length is 4 (NOT max_prompt_length=128!), completion length is 3 -> total seq length 7, targets length 6.
    logps, vals = trainer._score_rollout_policy_and_values(
        actor_state, jnp.ones((1, 7), dtype=jnp.int32), jnp.ones((1, 7), dtype=jnp.int32), prompt_length=4
    )
    assert logps.shape == (1, 3) and vals.shape == (1, 3)
    np.testing.assert_array_equal(np.asarray(logps), [[3.0, 4.0, 5.0]])
    np.testing.assert_array_equal(np.asarray(vals), [[103.0, 104.0, 105.0]])


@pytest.mark.cpu_ok
def test_async_rollout_mixin_preserves_bucket_idx_across_reuse_and_defers_stale_retries(monkeypatch):
    """AsyncRolloutMixin preserves bucket_idx on reused chunks and gates stale-dropped batches via retry_batches."""
    monkeypatch.setattr(async_grpo.jax, "device_get", lambda value: value)
    monkeypatch.setattr(async_grpo.jax, "process_count", lambda: 1)

    executed_buckets = []
    admitted_count = [0]

    class _BucketRule:
        # Alternates bucket 0 and bucket 1 every step; a 2-chunk rollout fetched at step 0 belongs to bucket 0!
        def select(self, step):
            return int(step) % 2

    def take(state, *, policy_step, cache_scope_key, **kwargs):
        owner = SimpleNamespace(state=SimpleNamespace(step=policy_step), policy_step=policy_step, nbytes=0)
        owner.release = lambda: None
        return owner

    def preprocess(*, state, batch, produced_at_step):
        chunks = tuple(batch["chunks"])
        return async_grpo._AsyncRolloutResult(
            chunks[0], {"version": produced_at_step}, produced_at_step, 0.0, minibatches=chunks
        )

    def execute(*, state, batch, informations):
        executed_buckets.append((state.step, batch["bucket"], trainer._bucket_for_step))
        return SimpleNamespace(step=state.step + 1, esurge_cache_scope_key="test"), SimpleNamespace(
            loss=0.0, accuracy=None
        ), None

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def admit(rollout):
        admitted_count[0] += 1
        return rollout

    trainer = SimpleNamespace(
        data_collator=None,
        max_training_steps=4,
        steps_per_generation=2,
        _has_buckets=True,
        _bucket_rule=_BucketRule(),
        _bucket_loaders={0: None, 1: None},
        _bucket_collators={0: lambda x: x, 1: lambda x: x},
        _bucket_iters={
            0: iter([{"bucket": 0, "i": i} for i in range(10)]),
            1: iter([{"bucket": 1, "i": i} for i in range(10)]),
        },
        _bucket_for_step=None,
        _concat_raw_prompt_batches=lambda rows: {"chunks": rows},
        _on_async_rollout_admitted=admit,
        arguments=SimpleNamespace(
            max_inflight_tasks=2,
            queue_maxsize=0,
            max_staleness=2,
            weight_sync_steps=10,
            request_timeout=1.0,
            heartbeat_stale_after_s=1.0,
            learning_rate=0.1,
            max_length=4,
            merge_lora_before_save=False,
        ),
        _async_grpo_train_compiled_once=True,
        _get_next_batch=lambda it, ds: (next(it), it),
        _sync_rollout_snapshot=lambda *a, **kw: async_grpo.AsyncGRPOTrainer._sync_rollout_snapshot(trainer, *a, **kw),
        _take_rollout_snapshot=take,
        _preprocess_async_rollout=preprocess,
        _execute_preprocessed_train_step=execute,
        on_step_start=lambda **kwargs: kwargs["state"],
        on_step_end=lambda **kwargs: (kwargs["state"], kwargs["metrics"]),
        train_tracker=SimpleNamespace(trace_compilation=lambda: _Ctx()),
        _maybe_start_profiler=lambda *args: None,
        apply_training_hooks=lambda **kwargs: kwargs["metrics"],
        scheduler=None,
        _backward_flops_per_token=0,
        _extra_backward_flops_per_token=0,
        training_batch_size=1,
        log_metrics=lambda **kwargs: None,
        _should_save_tpu_preemption_checkpoint=lambda *args: False,
        log_weight_distribution=lambda **kwargs: None,
        log_watchers=lambda **kwargs: None,
        maybe_generate=lambda **kwargs: None,
        maybe_benchmark=lambda **kwargs: None,
        _save_checkpoint_for_step=lambda **kwargs: None,
        _should_run_evaluation=lambda *args: False,
        _profiler_should_block_until_ready=lambda: False,
    )
    state, error, _ = async_grpo.AsyncGRPOTrainer._train_epoch(
        trainer,
        SimpleNamespace(step=0, esurge_cache_scope_key="test"),
        None,
        iter(()),
        SimpleNamespace(update=lambda **kw: (0.0, None)),
        SimpleNamespace(start_step=lambda: None, calculate=lambda **kw: {}),
        None,
        0,
        epoch_start_step=0,
        epoch_end_step=4,
    )
    assert error is None
    assert state.step == 4
    # Every step's _bucket_for_step MUST match the batch's actual bucket (even on reused step 1 & step 3!).
    assert all(batch_bi == active_bi for _, batch_bi, active_bi in executed_buckets), executed_buckets
    # Admitted hook ran once per freshly generated rollout (2 rollouts for 4 steps with steps_per_generation=2).
    assert admitted_count[0] == 2
