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

"""Regression tests for deep RL audit fixes in core GRPO, batch prefetcher, and shared loss math."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from easydel.trainers.base_trainer import GenerationResults
from easydel.trainers.batch_prefetcher import TrainBatchPrefetcher
from easydel.trainers.group_relative_policy_optimization._fn import (
    _compute_grpo_policy_loss_terms,
    _compute_log_importance_weights,
    grpo_step,
)
from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import (
    GRPOTrainer,
    _compute_rewards_and_advantages,
    _leave_one_out_group_baseline,
    _ScoredRollout,
    _zero_variance_groups,
)
from easydel.trainers.training_utils import ScheduledStepCall, get_scheduled_loss_adapter
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec

VOCAB = 6


def test_dynamic_sampling_flags_pass_vs_trunc_only_groups_and_recomputes_batch_advantages():
    """``pass_vs_trunc_ONLY`` groups must fail dynamic sampling when ``exclude_truncated_from_advantage=True``."""
    cfg = GRPOConfig(
        num_generations=4,
        scale_rewards="batch_advantage",
        mask_truncated_completions=True,
        exclude_truncated_from_advantage=True,
        dynamic_sampling=True,
        dynamic_sampling_max_attempts=2,
        dynamic_sampling_resample_mode="same_batch",
    )
    # Group 0: pass_vs_trunc_ONLY ([1, 1] completed + [0, 0] truncated -> zero contrast among completed rows)
    # Group 1: TRUE_completed_mixed ([1, 0, 1, 0] all completed)
    rewards = jnp.asarray([[1.0], [1.0], [0.0], [0.0], [1.0], [0.0], [1.0], [0.0]], dtype=jnp.float32)
    mask = jnp.asarray(
        [[1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1], [1, 1]],
        dtype=jnp.int32,
    )
    adv_valid = jnp.any(mask > 0, axis=-1)
    zero = _zero_variance_groups(
        rewards_per_func=rewards,
        reward_weights=jnp.ones((1,), dtype=jnp.float32),
        generation_factor=4,
        scale_rewards="batch_advantage",
        multi_objective_aggregation="sum_then_normalize",
        arguments=cfg,
        advantage_valid_mask=adv_valid,
    )
    np.testing.assert_array_equal(zero, [True, False])

    # Run _apply_dynamic_sampling where attempt 2 stays pass_vs_trunc_ONLY for group 0.
    trainer = object.__new__(GRPOTrainer)
    trainer.arguments = cfg
    trainer.scale_rewards = "batch_advantage"
    trainer.multi_objective_aggregation = "sum_then_normalize"
    trainer.steps_per_generation = 1
    trainer.num_iterations = 1
    trainer._buffered_grpo_batch = None
    trainer._buffered_grpo_remaining = 0
    trainer.reward_funcs = []

    def _make_scored(r, m):
        return _ScoredRollout(
            model_batch={
                "prompt_ids": jnp.asarray([[10], [20]], dtype=jnp.int32),
                "prompt_mask": jnp.ones((2, 1), dtype=jnp.int32),
                "completion_ids": jnp.ones((8, 2), dtype=jnp.int32),
                "completion_mask": m,
                "completion_attention_mask": jnp.ones((8, 2), dtype=jnp.int32),
                "ref_per_token_logps": jnp.zeros((8, 2), dtype=jnp.float32),
                "advantages": jnp.zeros((8,), dtype=jnp.float32),
                "num_items_in_batch": jnp.sum(m),
            },
            metrics={"generation_time": 1.0},
            rewards_per_func=r,
            reward_weights=jnp.ones((1,), dtype=jnp.float32),
        )

    attempts = iter([_make_scored(rewards, mask), _make_scored(rewards, mask)])
    trainer._generate_and_score_batch = lambda state, batch, is_train: next(attempts)
    model_batch, metrics = trainer._preprocess_batch_input(None, {}, True)

    # Group 0 must be completely masked out (completion_mask=0, difficulty_weights=0, advantages=0)
    # and Group 1 advantages must match Group 1 alone (no inflation from Group 0!).
    np.testing.assert_array_equal(np.asarray(model_batch["completion_mask"][:4]).sum(-1), [0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(model_batch["difficulty_weights"]), [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(np.asarray(model_batch["advantages"][:4]), 0.0, atol=1e-6)
    expected_g1 = np.asarray([0.5, -0.5, 0.5, -0.5]) / (0.5 + 1e-4)
    np.testing.assert_allclose(np.asarray(model_batch["advantages"][4:]), expected_g1, rtol=1e-5)
    assert metrics["dynamic_sampling/filtered_group_frac"] == pytest.approx(0.5)
    assert int(model_batch["num_items_in_batch"]) == 8


def test_dynamic_sampling_fresh_prompts_slot_packs_and_aligns_widths():
    """``fresh_prompts`` draws fresh prompt batches, packs any informative group into zero slots, and pads widths."""
    cfg = GRPOConfig(
        num_generations=2,
        dynamic_sampling=True,
        dynamic_sampling_max_attempts=3,
        dynamic_sampling_resample_mode="fresh_prompts",
    )
    trainer = object.__new__(GRPOTrainer)
    trainer.arguments = cfg
    trainer.scale_rewards = "group"
    trainer.multi_objective_aggregation = "sum_then_normalize"
    trainer.steps_per_generation = 1
    trainer.num_iterations = 1
    trainer._buffered_grpo_batch = None
    trainer._buffered_grpo_remaining = 0
    trainer.reward_funcs = []
    trainer._pad_token_id = 0

    fresh_pulls = []

    def fetch_extra():
        idx = len(fresh_pulls) + 1
        fresh_pulls.append(idx)
        return {"batch_id": idx}

    trainer._dynamic_sampling_fetch_batch_fn = fetch_extra

    # Initial batch (width: prompt=2, completion=2): group 0 dead [1,1], group 1 live [0,1], group 2 dead [0,0].
    # Fresh candidate 1 (wider! prompt=3, completion=4): group 0 dead [2,2], group 1 live [0,2], group 2 live [1,3].
    # Slot-packing must place candidate groups 1 and 2 into slots 0 and 2 (even though indices don't match!).
    init_scored = _ScoredRollout(
        model_batch={
            "prompt_ids": jnp.asarray([[1, 2], [3, 4], [5, 6]], dtype=jnp.int32),
            "prompt_mask": jnp.ones((3, 2), dtype=jnp.int32),
            "completion_ids": jnp.asarray([[10, 11], [12, 13], [14, 15], [16, 17], [18, 19], [20, 21]], dtype=jnp.int32),
            "completion_mask": jnp.ones((6, 2), dtype=jnp.int32),
            "completion_attention_mask": jnp.ones((6, 2), dtype=jnp.int32),
            "ref_per_token_logps": jnp.full((6, 2), -1.0, dtype=jnp.float32),
            "advantages": jnp.zeros((6,), dtype=jnp.float32),
            "num_items_in_batch": jnp.asarray(12),
        },
        metrics={"generation_time": 1.0},
        rewards_per_func=jnp.asarray([[1.0], [1.0], [0.0], [1.0], [0.0], [0.0]], dtype=jnp.float32),
        reward_weights=jnp.ones((1,), dtype=jnp.float32),
    )
    cand_scored = _ScoredRollout(
        model_batch={
            "prompt_ids": jnp.asarray([[101, 102, 103], [201, 202, 203], [301, 302, 303]], dtype=jnp.int32),
            "prompt_mask": jnp.ones((3, 3), dtype=jnp.int32),
            "completion_ids": jnp.asarray(
                [
                    [31, 32, 33, 34],
                    [35, 36, 37, 38],
                    [41, 42, 43, 44],
                    [45, 46, 47, 48],
                    [51, 52, 53, 54],
                    [55, 56, 57, 58],
                ],
                dtype=jnp.int32,
            ),
            "completion_mask": jnp.ones((6, 4), dtype=jnp.int32),
            "completion_attention_mask": jnp.ones((6, 4), dtype=jnp.int32),
            "ref_per_token_logps": jnp.full((6, 4), -2.0, dtype=jnp.float32),
            "advantages": jnp.zeros((6,), dtype=jnp.float32),
            "num_items_in_batch": jnp.asarray(24),
        },
        metrics={"generation_time": 1.5},
        rewards_per_func=jnp.asarray([[2.0], [2.0], [0.0], [2.0], [1.0], [3.0]], dtype=jnp.float32),
        reward_weights=jnp.ones((1,), dtype=jnp.float32),
    )

    seen_batches = []
    responses = iter([init_scored, cand_scored])

    def _gen(state, batch, is_train):
        seen_batches.append(batch)
        return next(responses)

    trainer._generate_and_score_batch = _gen
    model_batch, metrics = trainer._preprocess_batch_input(None, {"batch_id": 0}, True)

    assert seen_batches == [{"batch_id": 0}, {"batch_id": 1}]
    assert metrics["dynamic_sampling/attempts"] == 2
    assert metrics["dynamic_sampling/resampled_group_frac"] == pytest.approx(2 / 3)
    assert metrics["dynamic_sampling/filtered_group_frac"] == pytest.approx(0.0)
    # Prompt width aligned to 3 (left-padded for kept group 1); slots 0 & 2 carry candidate groups 1 & 2.
    np.testing.assert_array_equal(
        np.asarray(model_batch["prompt_ids"]),
        [[201, 202, 203], [0, 3, 4], [301, 302, 303]],
    )
    np.testing.assert_array_equal(
        np.asarray(model_batch["prompt_mask"]),
        [[1, 1, 1], [0, 1, 1], [1, 1, 1]],
    )
    # Completion width aligned to 4 (right-padded for kept group 1).
    np.testing.assert_array_equal(np.asarray(model_batch["completion_ids"][0]), [41, 42, 43, 44])
    np.testing.assert_array_equal(np.asarray(model_batch["completion_ids"][2]), [14, 15, 0, 0])
    np.testing.assert_array_equal(np.asarray(model_batch["completion_ids"][4]), [51, 52, 53, 54])
    np.testing.assert_array_equal(np.asarray(model_batch["completion_mask"].sum(-1)), [4, 4, 2, 2, 4, 4])
    assert int(model_batch["num_items_in_batch"]) == 20


@pytest.mark.cpu_ok
def test_dynamic_sampling_runtime_does_not_leak_into_evaluation_on_failure():
    """Only the training rollout may borrow the sampling runtime, even on a nested failure."""
    trainer = GRPOTrainer.__new__(GRPOTrainer)
    trainer.arguments = SimpleNamespace(dynamic_sampling=True, dynamic_sampling_max_attempts=2)
    trainer._purify_batch = lambda batch: batch
    trainer._extract_reward_batch_sidechannels = lambda batch: {}
    state = SimpleNamespace(model=lambda: None)
    batch = {"input_ids": SimpleNamespace(shape=(1, 2)), "attention_mask": object()}
    calls = []

    def rollout(*, release_runtime_after_generation=True, **kwargs):
        calls.append(release_runtime_after_generation)
        if len(calls) == 1:
            trainer._preprocess_batch_input(state, batch, is_train=False)
        raise RuntimeError("generation failed")

    trainer.rollout = rollout
    releases = []
    trainer.release_generation_runtime = lambda *, state, **kwargs: releases.append(state)
    with pytest.raises(RuntimeError, match="generation failed"):
        trainer._preprocess_batch_input(state, batch, is_train=True)
    assert calls == [False, True]
    assert releases == [state]


@pytest.mark.parametrize("needs_retry", [False, True])
def test_dynamic_sampling_min_valid_group_frac_and_deferred_logps_finalize_once(needs_retry):
    """Score only the accepted rows and never carry a rejected completion's sampling probabilities."""
    trainer = GRPOTrainer.__new__(GRPOTrainer)
    trainer.arguments = GRPOConfig(
        num_generations=2,
        dynamic_sampling=True,
        dynamic_sampling_max_attempts=4,
        dynamic_sampling_resample_mode="same_batch",
        dynamic_sampling_min_valid_group_frac=0.65,
        loss_type="sn_bridge",
        sn_bridge_num_shadows=4,
        beta=0.01,
    )
    trainer.loss_type = "sn_bridge"
    trainer.scale_rewards = "none"
    trainer.multi_objective_aggregation = "sum_then_normalize"
    trainer._pad_token_id = 0
    trainer._eos_token_id = [99]
    trainer.ref_state = SimpleNamespace()
    trainer._uses_ref_bypass_loop_core = lambda: False
    trainer._all_gather = lambda x: x
    trainer._take_buffered_grpo_batch = lambda: None
    trainer._store_buffered_grpo_batch = lambda b, m: (b, m)

    # Two informative groups meet the 65% threshold. For the retry case only group 2 starts live.
    init_scored = _ScoredRollout(
        model_batch={
            "prompt_ids": jnp.asarray([[1, 2], [3, 4], [5, 6]], dtype=jnp.int32),
            "prompt_mask": jnp.ones((3, 2), dtype=jnp.int32),
            "completion_ids": jnp.arange(1, 13, dtype=jnp.int32).reshape(6, 2),
            "sampling_per_token_logps": jnp.full((6, 2), -0.75),
            "completion_mask": jnp.ones((6, 2), dtype=jnp.int32),
            "completion_attention_mask": jnp.ones((6, 2), dtype=jnp.int32),
            "advantages": jnp.zeros((6,), dtype=jnp.float32),
            "num_items_in_batch": jnp.asarray(12),
        },
        metrics={"generation_time": 2.0, "preprocessing_time": 2.0},
        rewards_per_func=jnp.asarray([[0.0], [1.0], [1.0], [1.0], [0.0], [1.0]], dtype=jnp.float32),
        reward_weights=jnp.ones((1,), dtype=jnp.float32),
    )

    attempts = [init_scored]
    if needs_retry:
        first = init_scored._replace(rewards_per_func=init_scored.rewards_per_func.at[1, 0].set(0.0))
        # A tool follow-up can lack logps. Accepting just its token IDs would pair them with stale logps.
        incomplete = dict(init_scored.model_batch)
        del incomplete["sampling_per_token_logps"]
        replacement = dict(init_scored.model_batch)
        replacement["completion_ids"] = replacement["completion_ids"] + 100
        replacement["sampling_per_token_logps"] = jnp.full((6, 2), -0.25)
        attempts = [first, init_scored._replace(model_batch=incomplete), init_scored._replace(model_batch=replacement)]
    responses = iter(attempts)
    logp_calls = []

    def _fake_ref_logps(ref_state, ids, mask, kwargs, prompt_length):
        logp_calls.append(("ref", ids.shape, prompt_length))
        np.testing.assert_array_equal(np.asarray(ids[0, -2:]), [101, 102] if needs_retry else [1, 2])
        return jnp.full((ids.shape[0], ids.shape[1] - prompt_length), -0.5, dtype=jnp.float32)

    def _fake_sn_bridge(state, ids, mask, draw_counter, kwargs, *, prompt_length, num_shadows, **_kw):
        logp_calls.append(("sn_bridge", ids.shape, prompt_length, num_shadows))
        clen = ids.shape[1] - prompt_length
        return (
            jnp.full((ids.shape[0], clen), -0.4, dtype=jnp.float32),
            jnp.zeros((ids.shape[0], clen, num_shadows), dtype=jnp.int32),
            jnp.zeros((ids.shape[0], clen, num_shadows), dtype=jnp.float32),
        )

    trainer._generate_and_score_batch = lambda state, batch, is_train: next(responses)
    trainer._reference_logps = _fake_ref_logps
    trainer._call_compute_state_logps_and_sn_bridge_shadows = _fake_sn_bridge

    fake_state = SimpleNamespace(model=SimpleNamespace(forward=lambda *a, **k: None), step=jnp.asarray(0))
    model_batch, metrics = trainer._preprocess_batch_input(fake_state, {"batch_id": 0}, True)

    assert metrics["dynamic_sampling/attempts"] == len(attempts)
    np.testing.assert_array_equal(
        np.asarray(model_batch["sampling_per_token_logps"][:, 0]),
        ([-0.25] * 2 + [-0.75] * 4) if needs_retry else [-0.75] * 6,
    )
    assert metrics["dynamic_sampling/filtered_group_frac"] == pytest.approx(1 / 3)
    assert logp_calls == [("ref", (6, 4), 2), ("sn_bridge", (6, 4), 2, 4)]
    assert model_batch["ref_per_token_logps"].shape == (6, 2)
    assert model_batch["old_per_token_logps"].shape == (6, 2)
    assert model_batch["sn_bridge_shadow_ids"].shape == (6, 2, 4)
    # Filtered zero-std group 1 stays masked out in completion_mask.
    np.testing.assert_array_equal(np.asarray(model_batch["completion_mask"].sum(-1)), [2, 2, 0, 0, 2, 2])


def test_rloo_and_reinforce_plus_plus_exclude_invalid_and_singleton_rows_from_batch_stats():
    """LOO invalid/singleton rows and group_mean singleton rows emit NaN before batch whitening."""
    # RLOO: group 0 has 2 valid [1, 3] + 1 NaN, group 1 has 1 valid singleton [5] + 2 NaN.
    vals = jnp.asarray([[1.0, 3.0, jnp.nan], [5.0, jnp.nan, jnp.nan]], dtype=jnp.float32)
    _, centered = _leave_one_out_group_baseline(vals, axis=1)
    assert np.isnan(np.asarray(centered[0, 2]))
    assert np.all(np.isnan(np.asarray(centered[1])))
    np.testing.assert_allclose(np.asarray(centered[0, :2]), [-2.0, 2.0], atol=1e-6)

    # REINFORCE++ batch_advantage: group 0 has 2 valid [0, 2], group 1 has 1 valid singleton + 1 truncated.
    # Batch std must equal std([-1, 1]) = 1.0 (NOT diluted by a fake 0.0 from the singleton row!).
    cfg = GRPOConfig(num_generations=2, scale_rewards="batch_advantage")
    rewards = jnp.asarray([[0.0], [2.0], [5.0], [0.0]], dtype=jnp.float32)
    valid_mask = jnp.asarray([True, True, True, False])
    _, adv, std, is_std_zero = _compute_rewards_and_advantages(
        rewards_per_func=rewards,
        reward_weights=jnp.ones((1,), dtype=jnp.float32),
        generation_factor=2,
        scale_rewards="batch_advantage",
        multi_objective_aggregation="sum_then_normalize",
        arguments=cfg,
        advantage_valid_mask=valid_mask,
    )
    np.testing.assert_allclose(np.asarray(std), np.ones(4, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(np.asarray(adv), [-1.0 / (1.0 + 1e-4), 1.0 / (1.0 + 1e-4), 0.0, 0.0], rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(is_std_zero), [False, False, True, True])


def test_gdpo_normalize_then_sum_zero_var_groups_stay_zero_and_dynamic_sampling_exact():
    """GDPO keeps zero-variance groups at exactly 0 advantage under clipping and flags exact normalized variance."""
    # Group 0: zero-variance after per-reward normalization (r1=[0,1,0,1], r2=[1,0,1,0], weights=[1,1] -> [0,0,0,0]).
    # Group 1: skewed [0,0,0,1] clipped at 1.0 -> non-zero batch mean!
    cfg = SimpleNamespace(
        advantage_estimator="group_mean",
        scale_rewards="group",
        discard_unscorable_groups=None,
        reward_clip_range=1.0,
    )
    rpf = jnp.asarray(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    weights = jnp.asarray([1.0, 1.0], dtype=jnp.float32)
    _, adv, _, is_std_zero = _compute_rewards_and_advantages(
        rewards_per_func=rpf,
        reward_weights=weights,
        generation_factor=4,
        scale_rewards="group",
        multi_objective_aggregation="normalize_then_sum",
        arguments=cfg,
    )
    np.testing.assert_array_equal(np.asarray(is_std_zero), [True, True, True, True, False, False, False, False])
    np.testing.assert_allclose(np.asarray(adv[:4]), 0.0, atol=1e-6)
    assert float(adv[7]) > 0.0 and float(adv[4]) < 0.0

    # _zero_variance_groups must agree on both flat cancellation and false-positive scale-mismatch cases.
    zero_a = _zero_variance_groups(
        rewards_per_func=rpf,
        reward_weights=weights,
        generation_factor=4,
        scale_rewards="group",
        multi_objective_aggregation="normalize_then_sum",
        arguments=cfg,
    )
    np.testing.assert_array_equal(zero_a, [True, False])

    # Counterexample B: r1=[0,2,0,2] (centered [-1,1], norm [-1,1]), r2=[1,0,1,0] (centered [0.5,-0.5], norm [1,-1]),
    # weights [1, 2] -> unnormalized sum is [0,0,0,0], but normalized sum is [1, -1, 1, -1] (INFORMATIVE!).
    rpf_b = jnp.asarray([[0.0, 1.0], [2.0, 0.0], [0.0, 1.0], [2.0, 0.0]], dtype=jnp.float32)
    zero_b = _zero_variance_groups(
        rewards_per_func=rpf_b,
        reward_weights=jnp.asarray([1.0, 2.0], dtype=jnp.float32),
        generation_factor=4,
        scale_rewards="group",
        multi_objective_aggregation="normalize_then_sum",
        arguments=GRPOConfig(num_generations=4, decouple_reward_normalization=True),
    )
    np.testing.assert_array_equal(zero_b, [False])


def test_mask_truncated_completions_preserves_stop_string_completions():
    """``mask_truncated_completions=True`` keeps ``finish_reason=='stop'`` completions without EOS token."""
    trainer = object.__new__(GRPOTrainer)
    trainer.arguments = GRPOConfig(
        num_generations=2,
        max_prompt_length=1,
        max_completion_length=3,
        beta=0.0,
        esurge_importance_sampling_correction=False,
        mask_truncated_completions=True,
        scale_rewards="group",
    )
    trainer.steps_per_generation = 1
    trainer.num_iterations = 1
    trainer._buffered_grpo_batch = None
    trainer._buffered_grpo_remaining = 0
    trainer.ref_state = None
    trainer.train_is_conversational = False
    trainer.eval_is_conversational = False
    trainer.scale_rewards = "group"
    trainer.multi_objective_aggregation = "sum_then_normalize"
    trainer.reward_weights = jnp.ones((1,))
    trainer.reward_funcs = [lambda **kwargs: [1.0, 0.0]]
    trainer.reward_processing_classes = [None]
    trainer.reward_func_names = ["reward"]
    trainer._pad_token_id = 0
    trainer._eos_token_id = jnp.asarray([2], dtype=jnp.int32)
    trainer._apply_user_data_collator = lambda batch: batch
    trainer._extract_reward_batch_sidechannels = lambda batch: {}
    trainer._purify_batch = lambda batch: batch
    trainer._all_gather = lambda value: value
    trainer._make_attn_mask = lambda ids: (ids != 0).astype(jnp.int32)
    trainer._tool_call_loop_enabled = lambda: False
    trainer._run_environment_feedback = lambda **kwargs: None
    trainer._build_reward_call_kwargs = lambda func, **kwargs: kwargs
    trainer._maybe_log_grpo_completions = lambda **kwargs: None
    trainer._log_training_generations_to_wandb = lambda **kwargs: None
    prompt_ids = jnp.asarray([[1]], dtype=jnp.int32)
    # Row 0 stopped on custom stop string (no EOS token 2, finish_reason='stop');
    # Row 1 hit length cap (finish_reason='length').
    ids = jnp.asarray([[5, 6, 0], [7, 8, 9]], dtype=jnp.int32)
    trainer.rollout = lambda **kwargs: GenerationResults(
        generation_results=["a", "b"],
        prompt_ids=prompt_ids,
        prompt_mask=jnp.ones_like(prompt_ids),
        sequences=jnp.concatenate([prompt_ids.repeat(2, 0), ids], axis=1),
        completion_ids=ids,
        completion_mask=(ids != 0).astype(jnp.int32),
        decoded_prompts=["p0"],
        completion_prompts=["p0", "p0"],
        text=["a", "b"],
        raw_text=["a", "b"],
        finish_reason=["stop", "length"],
    )
    state = SimpleNamespace(model=lambda **kwargs: None, step=jnp.asarray(1))
    model_batch, _ = trainer._preprocess_batch_input(
        state, {"input_ids": prompt_ids, "attention_mask": jnp.ones_like(prompt_ids)}, True
    )
    # Row 0 (stop-string) is preserved; row 1 (length-truncated) is masked out.
    np.testing.assert_array_equal(np.asarray(model_batch["completion_mask"]), [[1, 1, 0], [0, 0, 0]])
    assert int(model_batch["num_items_in_batch"]) == 2


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "sapo", "gmpo", "cispo"])
@pytest.mark.parametrize("is_level", ["token", "sequence", "sequence_token"])
def test_grpo_policy_losses_and_vjp_stay_finite_under_extreme_off_policy_log_ratios(loss_type, is_level):
    """Extreme off-policy log ratios (+200, -200) and -inf pads must never yield inf/NaN loss or VJP."""
    if loss_type == "gmpo" and is_level != "token":
        pytest.skip("GMPO requires token-level IS")
    old_logps = jnp.asarray([[-200.0, -1.0, -1.0], [-200.0, -1.0, -1.0], [-1.0, -1.0, -1.0]], dtype=jnp.float32)
    mask = jnp.asarray([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=jnp.float32)
    advantages = jnp.asarray([[1.0], [-1.0], [0.0]], dtype=jnp.float32)

    def _loss(cur_logps):
        # Put -inf on padded column to ensure masked positions never create (-inf) - (-inf) = NaN.
        padded_cur = cur_logps.at[:, 2].set(-jnp.inf)
        terms, _ = _compute_grpo_policy_loss_terms(
            per_token_logps=padded_cur,
            old_per_token_logps=old_logps,
            advantages=advantages,
            completion_mask=mask,
            loss_type=loss_type,
            epsilon=0.2,
            epsilon_high=0.2,
            delta=None,
            importance_sampling_level=is_level,
            sapo_temperature_pos=1.0,
            sapo_temperature_neg=1.05,
            vespo_k_pos=2.0,
            vespo_lambda_pos=3.0,
            vespo_k_neg=3.0,
            vespo_lambda_neg=2.0,
        )
        return jnp.sum(jnp.where(mask > 0, terms, 0.0))

    cur = jnp.asarray([[0.0, -1.0, -1.0], [0.0, -1.0, -1.0], [0.0, -1.0, -1.0]], dtype=jnp.float32)
    loss, grad = jax.value_and_grad(_loss)(cur)
    assert np.isfinite(float(loss))
    assert np.all(np.isfinite(np.asarray(grad)))

    if is_level == "sequence_token":
        lw = _compute_log_importance_weights(
            per_token_logps=cur.at[:, 2].set(-jnp.inf),
            old_per_token_logps=old_logps,
            completion_mask=mask,
            importance_sampling_level="sequence_token",
        )
        assert np.all(np.isfinite(np.asarray(lw)))
        np.testing.assert_array_equal(np.asarray(grad[:, 2]), 0.0)


def test_grpo_ga_with_max_loss_completion_tokens_matches_full_batch_loss():
    """Unweighted ``dapo`` with ``gradient_accumulation_steps > 1`` and ``max_loss_completion_tokens`` matches GA=1."""
    rng = np.random.default_rng(7)
    bias = jnp.asarray(rng.normal(size=(5, VOCAB)).astype(np.float32))
    mesh = Mesh(np.array(jax.devices()[:1]), ("dp",))

    class _Model:
        def __init__(self, tree):
            self.tree = tree
            self.mesh = mesh

        def __call__(self, input_ids, **kwargs):
            tilt = 0.1 * input_ids[:, :, None].astype(jnp.float32) * jnp.arange(VOCAB, dtype=jnp.float32)[None, None, :]
            return SimpleNamespace(logits=self.tree[None, : input_ids.shape[1], :] + tilt)

    class _State:
        def __init__(self, tree):
            self.mesh = mesh
            self.model = _Model(tree)
            self.graphstate = tree
            self.graphdef = None
            self.graphother = None

        def merge(self, tree):
            return _Model(tree)

        def replace(self, **kwargs):
            return _State(kwargs.get("graphstate", self.graphstate))

    # Microbatch 0 has 1 active token within cap=2; microbatch 1 has 4 active tokens within cap=2!
    # Unfixed local denominator would give unequal weights (1/1 vs 1/4) under GA=2.
    batch = {
        "prompt_ids": jnp.asarray([[1], [2]], dtype=jnp.int32),
        "prompt_mask": jnp.ones((2, 1), dtype=jnp.int32),
        "completion_ids": jnp.asarray([[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 2], [4, 1, 2, 3]], dtype=jnp.int32),
        "completion_mask": jnp.asarray([[1, 0, 1, 1], [0, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=jnp.float32),
        "advantages": jnp.asarray([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32),
        "old_per_token_logps": jnp.full((4, 4), -1.5, dtype=jnp.float32),
        "num_items_in_batch": jnp.asarray(13.0, dtype=jnp.float32),
    }

    def _run(ga_steps):
        bound = inspect.signature(grpo_step).bind(
            _State(bias),
            batch,
            2,
            0.0,
            is_training=True,
            loss_type="dapo",
            max_loss_completion_tokens=2,
            gradient_accumulation_steps=ga_steps,
            partition_spec=PartitionSpec(),
        )
        bound.apply_defaults()
        call = ScheduledStepCall(
            step_fn=grpo_step,
            state=_State(bias),
            batch=batch,
            args=(),
            kwargs={},
            bound_arguments=bound.arguments,
            schedule=None,
        )
        fn = get_scheduled_loss_adapter(grpo_step).make_loss(call)
        return jax.value_and_grad(fn)(bias, batch)

    loss_ga1, grad_ga1 = _run(1)
    # Emulate GA=2 minibatch_call directly via grpo_step's full-batch vs microbatch scaling.
    # Use minibatch_call via grpo_step by supplying a tiny opt_state/tx or checking _fn directly.
    import optax

    tx = optax.sgd(0.0)

    class _TrainState(_State):
        def __init__(self, tree):
            super().__init__(tree)
            self.tx = tx
            self.opt_state = tx.init(tree)
            self.step = jnp.asarray(0, dtype=jnp.int32)

        def apply_gradients(self, grads):
            self._last_grads = grads
            return self

    s1 = _TrainState(bias)
    _, m1 = grpo_step(
        s1,
        batch,
        2,
        0.0,
        is_training=True,
        loss_type="dapo",
        max_loss_completion_tokens=2,
        gradient_accumulation_steps=1,
        partition_spec=PartitionSpec(),
    )
    s2 = _TrainState(bias)
    _, m2 = grpo_step(
        s2,
        batch,
        2,
        0.0,
        is_training=True,
        loss_type="dapo",
        max_loss_completion_tokens=2,
        gradient_accumulation_steps=2,
        partition_spec=PartitionSpec(),
    )
    np.testing.assert_allclose(float(m2.loss), float(m1.loss), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s2._last_grads), np.asarray(s1._last_grads), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(loss_ga1), float(m1.loss), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad_ga1), np.asarray(s1._last_grads), rtol=1e-5, atol=1e-6)


@pytest.mark.cpu_ok
def test_grpo_mrope_3d_position_ids_concat_and_slice_chunks():
    """3-axis M-RoPE ``position_ids`` ``(3, B, S)`` concat and slice along axis 1 even when ``B == 3``."""
    trainer = object.__new__(GRPOTrainer)
    trainer.padding_value = 0
    chunk0 = {
        "input_ids": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "position_ids": np.arange(3 * 2 * 2, dtype=np.int32).reshape(3, 2, 2),
    }
    chunk1 = {
        "input_ids": np.array([[5, 6, 7]], dtype=np.int32),
        "position_ids": np.arange(3 * 1 * 3, dtype=np.int32).reshape(3, 1, 3) + 100,
    }
    combined = trainer._concat_raw_prompt_batches([chunk0, chunk1])
    assert combined["position_ids"].shape == (3, 3, 3)
    # Chunk 0 left-padded along axis 2 with zeros; chunk 1 untouched.
    np.testing.assert_array_equal(combined["position_ids"][:, :2, 0], 0)
    np.testing.assert_array_equal(combined["position_ids"][:, :2, 1:], chunk0["position_ids"])
    np.testing.assert_array_equal(combined["position_ids"][:, 2:, :], chunk1["position_ids"])

    # Slice with prompt_rows == 3 (must still slice along axis 1, NOT axis 0!).
    model_batch = {
        "prompt_ids": np.arange(3 * 3, dtype=np.int32).reshape(3, 3),
        "completion_ids": np.arange(6 * 2, dtype=np.int32).reshape(6, 2),
        "completion_mask": np.ones((6, 2), dtype=np.int32),
        "position_ids": combined["position_ids"],
    }
    chunks = GRPOTrainer._slice_model_batch_chunks(model_batch, 3)
    assert len(chunks) == 3
    for idx, sub in enumerate(chunks):
        assert sub["position_ids"].shape == (3, 1, 3)
        np.testing.assert_array_equal(sub["position_ids"], combined["position_ids"][:, idx : idx + 1, :])


@pytest.mark.cpu_ok
def test_train_batch_prefetcher_fetch_unbuffered_preserves_buffered_order():
    """``fetch_unbuffered`` pulls an extra batch safely without racing or corrupting prefetched lookahead."""
    items = list(range(20))

    def _fetch(it, dl):
        return next(it), it

    pf = TrainBatchPrefetcher(
        fetch_fn=_fetch,
        data_iter=iter(items),
        dataloader=items,
        data_collator=lambda x: {"val": x},
        worker_count=2,
        buffer_size=3,
    )
    try:
        b0, _, _ = pf.next(schedule_next=False)
        assert b0 == {"val": 0}
        extra = pf.fetch_unbuffered()
        # Tickets 0, 1, 2 were already prefetched; extra claimed ticket 3.
        assert extra == {"val": 3}
        b1, _, _ = pf.next(schedule_next=True)
        b2, _, _ = pf.next(schedule_next=True)
        b4, _, _ = pf.next(schedule_next=False)
        assert [b1["val"], b2["val"], b4["val"]] == [1, 2, 4]
    finally:
        pf.close()
