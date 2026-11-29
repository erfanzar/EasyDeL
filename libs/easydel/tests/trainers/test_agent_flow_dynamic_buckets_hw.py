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

"""Accelerator hardware parity test verifying dynamic sequence bucketing preserves exact GSPO gradients."""

from __future__ import annotations

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import spectrax as spx


def _to_host_np(arr: jax.Array) -> np.ndarray:
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils

        return np.asarray(multihost_utils.process_allgather(arr, tiled=True))
    return np.asarray(arr)


def test_dynamic_sequence_bucket_exact_gspo_logps_and_gradient_parity():
    """Verify bucketed completion padding produces identical per-token logps, loss, and grads vs full padding."""
    if jax.default_backend() not in {"tpu", "gpu", "cuda", "rocm"}:
        pytest.skip("Requires TPU or GPU accelerator.")

    from easydel.trainers.agent_flow_trainer.agent_flow_trainer import resolve_dynamic_sequence_widths
    from easydel.trainers.group_relative_policy_optimization._fn import (
        get_per_token_logps,
        grpo_step,
    )

    n_dev = jax.device_count()
    tp = min(4, n_dev) if n_dev >= 4 else 1
    dims = (1, 1, -1, 1, tp, 1)

    config = ed.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=max(8, tp * 2),
        num_key_value_heads=max(4, tp),
        head_dim=32,
        linear_num_key_heads=max(4, tp),
        linear_num_value_heads=max(8, tp * 2),
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        max_position_embeddings=512,
        attn_mechanism="vanilla",
        sharding_axis_dims=dims,
    )
    with config.mesh:
        model = ed.Qwen3_5ForCausalLM(
            config=config,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
            rngs=spx.Rngs(0),
        ).shard_model()

    prompt_w = 32
    full_comp_w = 224  # total 256
    real_comp_len = 24
    bucket_p_w, bucket_c_w = resolve_dynamic_sequence_widths(
        prompt_width=prompt_w,
        max_comp_width=full_comp_w,
        max_observed_comp_len=real_comp_len,
        loss_type="gspo",
    )
    assert (bucket_p_w, bucket_c_w) == (32, 32)  # total 64 vs 256!

    rng = np.random.default_rng(7)
    bsz = 4
    prompt_ids_np = rng.integers(5, 200, size=(bsz, prompt_w), dtype=np.int32)
    prompt_mask_np = np.ones((bsz, prompt_w), dtype=np.int32)
    prompt_mask_np[:, :6] = 0
    prompt_ids_np[:, :6] = 0

    real_comp_ids = rng.integers(5, 200, size=(bsz, real_comp_len), dtype=np.int32)
    real_act_mask = np.ones((bsz, real_comp_len), dtype=np.int32)
    real_act_mask[:, 10:14] = 0  # simulated observation span
    advantages_np = np.asarray([1.0, -1.0, 0.5, -0.5], dtype=np.float32)

    def _make_batch(comp_w: int) -> dict[str, jax.Array]:
        comp_ids = np.zeros((bsz, comp_w), dtype=np.int32)
        comp_mask = np.zeros((bsz, comp_w), dtype=np.int32)
        comp_attn = np.zeros((bsz, comp_w), dtype=np.int32)
        comp_ids[:, :real_comp_len] = real_comp_ids
        comp_mask[:, :real_comp_len] = real_act_mask
        comp_attn[:, :real_comp_len] = 1
        return {
            "prompt_ids": jnp.asarray(prompt_ids_np),
            "prompt_mask": jnp.asarray(prompt_mask_np),
            "completion_ids": jnp.asarray(comp_ids),
            "completion_mask": jnp.asarray(comp_mask),
            "completion_attention_mask": jnp.asarray(comp_attn),
            "advantages": jnp.asarray(advantages_np),
            "num_items_in_batch": jnp.sum(jnp.asarray(comp_mask)),
        }

    batch_full = _make_batch(full_comp_w)
    batch_bucket = _make_batch(bucket_c_w)

    gdef, gs, go = model.split_module()

    def _loss_and_logps(graphstate, batch):
        m = model.merge_module(gdef, graphstate, go)
        full_ids = jnp.concatenate([batch["prompt_ids"], batch["completion_ids"]], axis=1)
        full_mask = jnp.concatenate([batch["prompt_mask"], batch["completion_attention_mask"]], axis=1)
        lps = get_per_token_logps(m, full_ids, full_mask, prompt_w)
        # GSPO sequence-level importance-weighted surrogate (with on-policy old_logps = stop_grad(lps)).
        old_lps = jax.lax.stop_gradient(lps)
        mask = batch["completion_mask"].astype(jnp.float32)
        log_ratio = (lps - old_lps) * mask
        seq_log_ratio = jnp.sum(log_ratio, axis=-1) / jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
        ratio = jnp.exp(seq_log_ratio)
        adv = batch["advantages"]
        loss = -jnp.mean(ratio * adv)
        return loss, lps

    with model.mesh:
        (loss_full, lps_full), grads_full = jax.value_and_grad(_loss_and_logps, has_aux=True)(gs, batch_full)
        (loss_bkt, lps_bkt), grads_bkt = jax.value_and_grad(_loss_and_logps, has_aux=True)(gs, batch_bucket)

    np.testing.assert_allclose(_to_host_np(loss_bkt), _to_host_np(loss_full), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_host_np(lps_bkt)[:, :real_comp_len],
        _to_host_np(lps_full)[:, :real_comp_len],
        atol=1e-4,
        rtol=1e-4,
    )
    for g_b, g_f in zip(jax.tree_util.tree_leaves(grads_bkt), jax.tree_util.tree_leaves(grads_full), strict=True):
        if isinstance(g_b, jax.Array) and isinstance(g_f, jax.Array):
            np.testing.assert_allclose(_to_host_np(g_b), _to_host_np(g_f), atol=1e-4, rtol=1e-4)
    assert grpo_step is not None
