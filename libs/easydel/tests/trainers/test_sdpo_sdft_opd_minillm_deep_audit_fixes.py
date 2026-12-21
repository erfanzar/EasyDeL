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
"""Deep-audit regression tests for SDPO, SDFT, OnPolicyDistillation, and MiniLLM."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.trainers._distillation_base import FullVocabProjection, trust_region_distillation_loss
from easydel.trainers.minillm_trainer import MiniLLMConfig, MiniLLMTrainer
from easydel.trainers.sdft_trainer import SDFTConfig, SDFTTrainer
from easydel.trainers.self_distillation_policy_optimization import SDPOConfig, SDPOTrainer
from easydel.trainers.self_distillation_policy_optimization.sdpo_trainer import _build_feedback_separator


def test_sdpo_ema_defaults_ref_model_sync_steps_to_one_and_preserves_explicit_override():
    """EMA teacher must sync every step by default, while non-EMA keeps 64 and explicit overrides win."""
    ema_cfg = SDPOConfig(max_prompt_length=64, max_completion_length=64, teacher_regularization="ema")
    assert ema_cfg.sync_ref_model is True
    assert ema_cfg.ref_model_sync_steps == 1

    ema_override = SDPOConfig(
        max_prompt_length=64, max_completion_length=64, teacher_regularization="ema", ref_model_sync_steps=4
    )
    assert ema_override.ref_model_sync_steps == 4

    none_cfg = SDPOConfig(max_prompt_length=64, max_completion_length=64, teacher_regularization="none")
    assert none_cfg.ref_model_sync_steps == 64


def test_sdpo_excludes_truncated_and_nan_demos_and_emits_empty_feedback_without_signal():
    """Truncated/unscorable rollouts cannot be chosen as teacher demos, and empty-feedback failures emit ''."""
    assert _build_feedback_separator(is_successful=False, env_feedback="", correct_solution=None) == ""

    trainer = object.__new__(SDPOTrainer)
    trainer.arguments = SDPOConfig(max_prompt_length=32, max_completion_length=32)

    # Row 0 has NaN reward (unscorable); row 1 is truncated with reward 10.0; row 2 is valid completed with 1.0; row 3 failed.
    completions = ["nan_attempt", "truncated_attempt", "good_completed", "failed_attempt"]
    rewards = jnp.asarray([jnp.nan, 10.0, 1.0, 0.0], dtype=jnp.float32)
    eligible = np.asarray([False, False, True, True], dtype=bool)
    texts, _ = trainer._get_self_feedback(completions, rewards, generation_factor=4, eligible_demo_mask=eligible)
    # Row 3 (failed) must receive "good_completed", NOT "nan_attempt" (np.argmax NaN bug!) and NOT "truncated_attempt"!
    assert "good_completed" in texts[3]
    assert "truncated_attempt" not in texts[3]
    assert "nan_attempt" not in texts[3]

    # All-failed group with no rich feedback emits empty strings (zero prompt-drift KL noise).
    all_fail_texts, _ = trainer._get_self_feedback(
        ["a", "b"], jnp.asarray([0.0, 0.0], dtype=jnp.float32), generation_factor=2
    )
    assert all_fail_texts == ["", ""]


def test_sdft_generate_from_teacher_uses_ref_state_and_left_truncates_teacher_prefix():
    """SDFT with generate_from_teacher=True passes ref_state into sdpo_step and preserves privileged_context via left truncation."""
    trainer = object.__new__(SDFTTrainer)
    trainer.arguments = SDFTConfig(
        max_prompt_length=8,
        max_completion_length=8,
        max_feedback_length=8,
        generate_from_teacher=True,
        teacher_regularization="none",
    )
    ref_sentinel = SimpleNamespace(tag="frozen_teacher")
    trainer.ref_state = ref_sentinel
    assert trainer._uses_ref_teacher is True
    assert trainer._train_shared_fn_extra_args == (ref_sentinel,)
    assert trainer._eval_shared_fn_extra_args == (ref_sentinel,)

    # Left truncation must keep the tail ({privileged_context} / instruction) when the prompt exceeds target_length.
    class _TruncTokenizer:
        pad_token_id = 0
        padding_side = "right"
        truncation_side = "right"

        def __call__(self, texts, *, max_length, truncation, padding, return_tensors, add_special_tokens=False, **kw):
            del truncation, padding, return_tensors, add_special_tokens
            p_side = kw.get("padding_side", self.padding_side)
            ids_out, mask_out = [], []
            for t in texts:
                toks = [ord(c) for c in t]
                if len(toks) > max_length:
                    toks = toks[-max_length:] if self.truncation_side == "left" else toks[:max_length]
                pad = max_length - len(toks)
                if p_side == "left":
                    ids_out.append([0] * pad + toks)
                    mask_out.append([0] * pad + [1] * len(toks))
                else:
                    ids_out.append(toks + [0] * pad)
                    mask_out.append([1] * len(toks) + [0] * pad)
            return {"input_ids": np.asarray(ids_out, dtype=np.int32), "attention_mask": np.asarray(mask_out, dtype=np.int32)}

    tok = _TruncTokenizer()
    trainer.processing_class = tok
    prefix_ids, prefix_mask = trainer._tokenize_teacher_prefixes(["LONGPROMPT_SECRET"], target_length=6)
    assert tok.truncation_side == "right"  # restored cleanly after call
    np.testing.assert_array_equal(np.asarray(jax.device_get(prefix_ids))[0], [ord(c) for c in "SECRET"])
    np.testing.assert_array_equal(np.asarray(jax.device_get(prefix_mask))[0], [1] * 6)


def test_trust_region_distillation_loss_tail_bucket_nonnegative_zero_grad_at_match_and_honors_alpha():
    """Tail-bucketed top-k KL in trust_region_distillation_loss is >= 0, has 0 grad at p_s == p_t, and scales by alpha."""
    B, L, H, V = 2, 5, 6, 16
    rng = np.random.default_rng(7)
    h_t = jnp.asarray(rng.normal(size=(B, L, H)), jnp.float32)
    w = jnp.asarray(rng.normal(size=(H, V)) * 0.5, jnp.float32)
    ids = jnp.asarray(rng.integers(0, V, size=(B, L)), jnp.int32)
    mask = jnp.ones((B, L), dtype=jnp.int32)
    rejected_all = jnp.zeros((B, L - 1), dtype=jnp.float32)
    proj = FullVocabProjection(lambda h: jnp.einsum("...h,hv->...v", h, w))

    # 1) When student == teacher on ALL-REJECTED positions with top_k=4 < V=16:
    #    loss MUST be 0.0 AND gradient w.r.t. student hidden MUST be identically 0.0!
    def _loss_at_hs(hs, alpha_val=1.0):
        return trust_region_distillation_loss(
            hs,
            h_t,
            proj,
            proj,
            ids,
            loss_mask=mask,
            temperature=1.0,
            alpha=alpha_val,
            top_k=4,
            acceptance_mask=rejected_all,
        )[0]

    val_match, grad_match = jax.value_and_grad(_loss_at_hs)(h_t)
    np.testing.assert_allclose(np.asarray(jax.device_get(val_match)), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jax.device_get(grad_match)), 0.0, atol=1e-5)

    # 2) Even when student puts MORE mass on teacher's top-4 tokens than teacher, tail-bucketed KL >= 0!
    h_s_sharper = h_t * 2.5
    val_1 = float(jax.device_get(_loss_at_hs(h_s_sharper, alpha_val=1.0)))
    val_half = float(jax.device_get(_loss_at_hs(h_s_sharper, alpha_val=0.5)))
    assert val_1 >= -1e-6
    assert val_half == pytest.approx(0.5 * val_1, rel=1e-5, abs=1e-6)


def test_minillm_rejects_dynamic_sampling_with_default_zero_reward():
    """MiniLLM must fail fast if dynamic_sampling=True is paired with constant zero_reward_func."""
    cfg = MiniLLMConfig(dynamic_sampling=True, beta=0.1)
    with pytest.raises(ValueError, match="dynamic_sampling"):
        MiniLLMTrainer(arguments=cfg, model=None, reward_funcs=None)
