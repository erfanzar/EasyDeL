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
"""Deep-audit regression tests for OnlineDPO, XPO, NashMD, GKD, SeqKD, TPO, and shared multi-host helpers."""

from __future__ import annotations

import random
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.trainers._preference_base import compute_xpo_loss_from_logps
from easydel.trainers.direct_preference_optimization_trainer import DPOTrainer
from easydel.trainers.direct_preference_optimization_trainer._fn import _dpo_counts
from easydel.trainers.generalized_knowledge_distillation_trainer import GKDConfig, GKDTrainer
from easydel.trainers.nash_md_trainer import NashMDTrainer
from easydel.trainers.online_dpo_trainer import OnlineDPOConfig, OnlineDPOTrainer
from easydel.trainers.seq_kd_trainer import SeqKDTrainer
from easydel.trainers.tpo_trainer.tpo_preprocess import TPOPreprocessTransform
from easydel.trainers.xpo_trainer import XPOTrainer


def test_online_dpo_masks_tie_pairs_so_ties_contribute_zero_loss_and_no_sample0_bias(monkeypatch):
    """Tied reward pairs in OnlineDPO must zero chosen_loss_mask and rejected_loss_mask."""
    monkeypatch.setattr(DPOTrainer, "__init__", lambda self, **kwargs: None)
    cfg = OnlineDPOConfig(max_prompt_length=3, max_completion_length=2, max_length=5)
    trainer = OnlineDPOTrainer(cfg, model=None, reward_funcs=(lambda **kwargs: [1.0, 1.0, 2.0, 0.5],))
    trainer.arguments = cfg
    trainer._eos_token_id = [99]

    prompt_ids = jnp.array([[10, 11, 12], [13, 14, 15]], dtype=jnp.int32)
    prompt_mask = jnp.ones_like(prompt_ids)
    comp_ids = jnp.array([[20, 99], [21, 99], [22, 99], [23, 99]], dtype=jnp.int32)
    comp_mask = jnp.ones_like(comp_ids)
    # Pair 0 is a tie (1.0 == 1.0); Pair 1 is decisive (2.0 > 0.5).
    rewards = jnp.array([1.0, 1.0, 2.0, 0.5], dtype=jnp.float32)

    dpo_batch, metrics = trainer._build_online_dpo_batch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        rewards=rewards,
    )
    assert metrics["online_dpo/tie_rate"] == pytest.approx(0.5)
    np.testing.assert_array_equal(np.asarray(jax.device_get(dpo_batch["chosen_loss_mask"]))[0], [0, 0])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dpo_batch["rejected_loss_mask"]))[0], [0, 0])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dpo_batch["chosen_loss_mask"]))[1], [1, 1])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dpo_batch["rejected_loss_mask"]))[1], [1, 1])

    # DPO pair counter excludes tied pair 0 and counts only decisive pair 1.
    valid_pairs, _ = _dpo_counts(dpo_batch, is_encoder_decoder=False, max_length=5, truncation_mode="keep_end")
    assert float(jax.device_get(valid_pairs)) == pytest.approx(1.0)


def test_xpo_tie_masking_and_multi_eos_in_xpo_and_nash_md():
    """XPO masks tied pairs out of DPO loss while retaining exploration; XPO & NashMD honor multi-EOS _eos_token_id."""
    # 1) XPO loss with pair_valid_mask=[0.0, 1.0] excludes tied row 0 from DPO loss while keeping alpha * pol_ref.
    pol_pol = jnp.array([[-1.0, -1.0], [-0.5, -0.5]], dtype=jnp.float32)
    pol_ref = jnp.array([[-2.0, -2.0], [-1.5, -1.5]], dtype=jnp.float32)
    ref_pol = jnp.array([[-1.2, -1.2], [-1.0, -1.0]], dtype=jnp.float32)
    ref_ref = jnp.array([[-1.8, -1.8], [-1.0, -1.0]], dtype=jnp.float32)
    mask = jnp.ones((2, 2), dtype=jnp.int32)
    chosen = jnp.array([True, True])
    pair_valid = jnp.array([0.0, 1.0], dtype=jnp.float32)

    total_all, diag_all = compute_xpo_loss_from_logps(
        policy_on_policy=pol_pol,
        policy_on_ref=pol_ref,
        ref_on_policy=ref_pol,
        ref_on_ref=ref_ref,
        policy_completion_mask=mask,
        ref_completion_mask=mask,
        chosen_mask=chosen,
        beta=jnp.asarray(0.5),
        alpha=jnp.asarray(0.1),
        loss_type=jnp.asarray(0.0),
        pair_valid_mask=pair_valid,
        return_diagnostics=True,
    )
    # Row 1 alone:
    _, diag_row1 = compute_xpo_loss_from_logps(
        policy_on_policy=pol_pol[1:2],
        policy_on_ref=pol_ref[1:2],
        ref_on_policy=ref_pol[1:2],
        ref_on_ref=ref_ref[1:2],
        policy_completion_mask=mask[1:2],
        ref_completion_mask=mask[1:2],
        chosen_mask=chosen[1:2],
        beta=jnp.asarray(0.5),
        alpha=jnp.asarray(0.1),
        loss_type=jnp.asarray(0.0),
        pair_valid_mask=jnp.array([1.0], dtype=jnp.float32),
        return_diagnostics=True,
    )
    np.testing.assert_allclose(float(jax.device_get(diag_all["loss_dpo"])), float(jax.device_get(diag_row1["loss_dpo"])), atol=1e-6)
    # Exploration bonus still averages over BOTH rows: 0.1 * mean([-4.0, -3.0]) = -0.35!
    np.testing.assert_allclose(float(jax.device_get(diag_all["loss_xpo"])), -0.35, atol=1e-6)
    np.testing.assert_allclose(float(jax.device_get(total_all)), float(jax.device_get(diag_row1["loss_dpo"])) - 0.35, atol=1e-6)

    # 2) XPO honors self._eos_token_id=[98, 99] even when processing_class.eos_token_id is only 98.
    xpo = object.__new__(XPOTrainer)
    xpo.arguments = SimpleNamespace(missing_eos_penalty=5.0)
    xpo._beta_schedule = 0.0
    xpo._alpha_schedule = 0.1
    xpo.loss_type_id = 0
    xpo.ref_state = object()
    xpo.reward_funcs = []
    xpo.reward_processing_classes = None
    xpo._eos_token_id = [98, 99]
    xpo.processing_class = SimpleNamespace(eos_token_id=98)
    xpo._apply_user_data_collator = lambda b: b
    xpo._purify_batch = lambda b: b
    xpo._all_gather = lambda v: v
    xpo._log_generation_sources = lambda *a, **kw: None
    p_ids = jnp.array([[1], [2]], dtype=jnp.int32)
    p_mask = jnp.ones_like(p_ids)
    # Policy emits secondary EOS 99; ref emits primary EOS 98. Neither should be penalized -> tie -> pair_valid_mask=0!
    pol_ids = jnp.array([[7, 99], [7, 99]], dtype=jnp.int32)
    ref_ids = jnp.array([[8, 98], [8, 98]], dtype=jnp.int32)
    cmask = jnp.ones_like(pol_ids)
    xpo.rollout = lambda **kw: SimpleNamespace(
        sequences=ref_ids if kw["state"] is xpo.ref_state else pol_ids,
        prompt_ids=p_ids,
        prompt_mask=p_mask,
        completion_ids=ref_ids if kw["state"] is xpo.ref_state else pol_ids,
        completion_mask=cmask,
        text=None,
        raw_text=None,
        reasoning=None,
        tool_calls=None,
    )
    scores_iter = iter([jnp.array([1.0, 2.0]), jnp.array([1.0, 1.0])])
    xpo._score_rewards = lambda *a, **kw: (next(scores_iter), {})
    out, _ = xpo._preprocess_batch_input(object(), {"input_ids": p_ids, "attention_mask": p_mask}, is_train=True)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out["pair_valid_mask"])), [0.0, 1.0])

    # 3) NashMD also honors self._eos_token_id secondary EOS without penalizing.
    nash = object.__new__(NashMDTrainer)
    nash._eos_token_id = [98, 99]
    nash.processing_class = SimpleNamespace(eos_token_id=98)
    penalized = nash._apply_missing_eos_penalty(
        jnp.array([1.0, 1.0], dtype=jnp.float32),
        jnp.array([[7, 99], [7, 10]], dtype=jnp.int32),
        jnp.ones((2, 2), dtype=jnp.int32),
        nash._eos_token_id,
        5.0,
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(penalized)), [1.0, -4.0], atol=1e-6)


def test_gkd_deterministic_rng_multihost_broadcast_empty_prompt_guard_and_seq_kd_host0(monkeypatch):
    """GKD broadcasts sampling coin flip, guards empty prompt rows, and SeqKD runs teacher_fn only on host 0."""
    from jax.experimental import multihost_utils

    # 1) GKD _should_use_student_sampling broadcasts host 0's decision on multi-host.
    gkd = object.__new__(GKDTrainer)
    gkd.arguments = GKDConfig(max_length=16, max_new_tokens=4)
    gkd.lmbda = 0.5
    gkd._on_policy_rng = random.Random(0)
    gkd.pad_token_id = 0
    gkd.tokenizer = SimpleNamespace(eos_token_id=2)

    bcast_calls: list[np.ndarray] = []
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", lambda arr: (bcast_calls.append(np.asarray(arr)), np.array([1], dtype=np.int32))[1])
    assert gkd._should_use_student_sampling() is True
    assert len(bcast_calls) == 1

    # 2) GKD _extract_prompts inserts a fallback token for an empty-prompt row (completion starting at col 0).
    batch = {
        "input_ids": np.array([[5, 6, 7, 8], [10, 11, 12, 13]], dtype=np.int32),
        "attention_mask": np.ones((2, 4), dtype=np.int32),
        "completion_mask": np.array([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=np.int32),
    }
    p_ids, p_mask, p_lens = gkd._extract_prompts(batch)
    assert int(p_lens[0]) == 1 and int(jnp.sum(p_mask[0])) == 1
    assert int(p_ids[0, -1]) == 2  # EOS fallback
    assert int(p_lens[1]) == 2

    # 3) SeqKD executes teacher_fn on host 0 ONLY and broadcasts completions to followers.
    calls = {"n": 0}

    def _teacher_fn(prompts):
        calls["n"] += 1
        return [f"ans:{p}" for p in prompts]

    seqkd = object.__new__(SeqKDTrainer)
    seqkd.arguments = SimpleNamespace(generation_num_return_sequences=1, num_generations_per_prompt=1)
    seqkd.teacher_fn = _teacher_fn
    seqkd.processing_class = SimpleNamespace(batch_decode=lambda arr, skip_special_tokens=True: ["q0"])
    seqkd._apply_user_data_collator = lambda b: b
    seqkd._purify_batch = lambda b: b
    seqkd._all_gather = lambda x: x
    seqkd._encode_teacher_fn_completions = lambda texts: (
        np.array([[len(texts[0]), 99]], dtype=np.int32),
        np.array([[1, 1]], dtype=np.int32),
    )

    import pickle

    expected_payload = pickle.dumps({"ok": True, "texts": ["ans:q0"]})
    bcast_step = iter([np.array([len(expected_payload)], dtype=np.int64), np.frombuffer(expected_payload, dtype=np.uint8)])
    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", lambda arr: next(bcast_step))
    out, _ = seqkd._preprocess_batch_input(
        state=None,
        batch={"input_ids": jnp.array([[5, 6]], dtype=jnp.int32), "attention_mask": jnp.ones((1, 2), dtype=jnp.int32)},
        is_train=False,
    )
    # Follower (process_index == 1) must NOT invoke teacher_fn locally, yet still receives host 0's encoded completion!
    assert calls["n"] == 0
    assert int(out["input_ids"][0, 2]) == len("ans:q0")


def test_tpo_preprocess_does_not_double_append_eos():
    """TPOPreprocessTransform must not append a second EOS token when a branch already ends with EOS."""

    class _SimpleTok:
        eos_token_id = (8, 9)

        def __call__(self, text, add_special_tokens=False):
            del add_special_tokens
            vocab = {"p": 1, "a": 4, "b": 5, "r": 6, "<eos>": 8, "<eos2>": 9}
            return {"input_ids": [vocab[tok] for tok in str(text).split()]}

    tf = TPOPreprocessTransform(_SimpleTok())
    out = tf({"prompt": "p", "chosen": "a <eos>", "rejected": "b <eos2>", "reference": "r"})
    assert out["chosen_input_ids"] == [1, 4, 8]
    assert out["rejected_input_ids"] == [1, 5, 9]
    assert out["reference_input_ids"] == [1, 6, 8]
