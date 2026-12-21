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
"""Accelerator tests for RLTT (arXiv:2602.10520) trajectory-weighted GRPO/GSPO on looped models."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
import spectrax as spx
from easydel.modules.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM
from easydel.trainers.group_relative_policy_optimization._fn import (
    _compute_grpo_policy_loss_terms,
    _compute_per_token_kl,
    get_per_token_logps,
    grpo_step,
)
from ejkernel.modules.operations.configs import GatedDeltaRuleConfig
from jax.sharding import PartitionSpec


def test_grpo_step_rltt_parity_and_chunked_equivalence():
    """RLTT grpo_step matches explicit (1-w)*L_final + w*L_pass1 + beta*KL in unchunked and chunked modes."""
    cfg = Qwen3NextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        decoder_sparse_step=99,
        num_experts=0,
        layer_types=["full_attention", "linear_attention", "full_attention", "full_attention"],
        loop_mode="shared",
        loop_start_layer=1,
        loop_end_layer=3,
        num_loop_iterations=2,
        loop_reentry_mode="gated",
        loop_reentry_init_bias=-0.5,
        loop_gate_init_biases=[4.0, -1.5],
        loop_aux_step_loss_weight=0.0,
        scan_layers=False,
        max_position_embeddings=64,
        attn_mechanism="vanilla",
        operation_configs={"gated_delta_rule": GatedDeltaRuleConfig(platform="xla")},
        sharding_axis_dims=(1, 1, -1, 1, 1, 1),
    )
    assert cfg.is_looped is True

    model = Qwen3NextForCausalLM(
        config=cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        rngs=spx.Rngs(0),
    )
    if getattr(model.model, "loop_iter_embeddings", None) is not None:
        model.model.loop_iter_embeddings.value = jnp.ones_like(model.model.loop_iter_embeddings.value) * 0.25

    state = model.to_state()
    state = state.init_tx(optax.sgd(1.0))

    batch_size = 4
    prompt_len = 4
    comp_len = 6
    prompt_ids = jax.random.randint(jax.random.PRNGKey(42), (batch_size, prompt_len), 1, 60)
    prompt_mask = jnp.ones((batch_size, prompt_len), dtype=jnp.int32)
    completion_ids = jax.random.randint(jax.random.PRNGKey(43), (batch_size, comp_len), 1, 60)
    completion_mask = jnp.ones((batch_size, comp_len), dtype=jnp.int32)
    advantages = jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32)

    full_ids = jnp.concatenate([prompt_ids, completion_ids], axis=1)
    full_mask = jnp.concatenate([prompt_mask, completion_mask], axis=1)
    main_lp, aux_lps = jax.jit(
        lambda gs, ids, m: get_per_token_logps(
            state.merge(gs),
            ids,
            m,
            prompt_len,
            return_loop_aux_logps=True,
        )
    )(state.graphstate, full_ids, full_mask)
    assert len(aux_lps) == 1
    assert not jnp.allclose(main_lp, aux_lps[0], atol=1e-4)

    ref_lp = main_lp - 0.05
    batch = {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "advantages": advantages,
        "ref_per_token_logps": ref_lp,
    }

    w = 0.25
    beta = 0.01
    m_unchunked = jax.jit(
        lambda st, b: grpo_step(
            state=st,
            batch=b,
            num_generations=1,
            beta=beta,
            partition_spec=PartitionSpec(),
            is_training=False,
            loss_type="dapo",
            epsilon=3e-4,
            epsilon_high=6e-4,
            importance_sampling_level="sequence",
            kl_estimator="k2",
            loop_rltt_aux_weight=w,
        )
    )(state, batch)
    m_chunked = jax.jit(
        lambda st, b: grpo_step(
            state=st,
            batch=b,
            num_generations=1,
            beta=beta,
            partition_spec=PartitionSpec(),
            is_training=False,
            loss_type="dapo",
            epsilon=3e-4,
            epsilon_high=6e-4,
            importance_sampling_level="sequence",
            kl_estimator="k2",
            completion_chunk_size=2,
            loop_rltt_aux_weight=w,
        )
    )(state, batch)

    main_pl, _ = _compute_grpo_policy_loss_terms(
        per_token_logps=main_lp,
        old_per_token_logps=main_lp,
        advantages=advantages[:, None],
        completion_mask=completion_mask,
        loss_type="dapo",
        epsilon=3e-4,
        epsilon_high=6e-4,
        delta=None,
        importance_sampling_level="sequence",
        sapo_temperature_pos=1.0,
        sapo_temperature_neg=1.05,
        vespo_k_pos=2.0,
        vespo_lambda_pos=3.0,
        vespo_k_neg=3.0,
        vespo_lambda_neg=2.0,
    )
    aux_pl, _ = _compute_grpo_policy_loss_terms(
        per_token_logps=aux_lps[0],
        old_per_token_logps=aux_lps[0],
        advantages=advantages[:, None],
        completion_mask=completion_mask,
        loss_type="dapo",
        epsilon=3e-4,
        epsilon_high=6e-4,
        delta=None,
        importance_sampling_level="sequence",
        sapo_temperature_pos=1.0,
        sapo_temperature_neg=1.05,
        vespo_k_pos=2.0,
        vespo_lambda_pos=3.0,
        vespo_k_neg=3.0,
        vespo_lambda_neg=2.0,
    )
    kl = _compute_per_token_kl(main_lp, ref_lp, "k2", completion_mask=completion_mask)
    expected_loss = jnp.sum(((1.0 - w) * main_pl + w * aux_pl + beta * kl) * completion_mask) / jnp.sum(completion_mask)
    expected_delta = jnp.sum((main_lp - aux_lps[0]) * completion_mask) / jnp.sum(completion_mask)

    assert jnp.allclose(m_unchunked.loss, expected_loss, atol=1e-5)
    assert jnp.allclose(m_chunked.loss, expected_loss, atol=1e-5)
    assert jnp.allclose(m_unchunked.other_metrics["rltt/delta_logp"], expected_delta, atol=1e-5)
    assert jnp.allclose(m_chunked.other_metrics["rltt/delta_logp"], expected_delta, atol=1e-5)

    next_unchunked, _ = jax.jit(
        lambda st, b: grpo_step(
            state=st,
            batch=b,
            num_generations=1,
            beta=beta,
            learning_rate_fn=lambda _: 1.0,
            partition_spec=PartitionSpec(),
            is_training=True,
            loss_type="dapo",
            epsilon=3e-4,
            epsilon_high=6e-4,
            importance_sampling_level="sequence",
            kl_estimator="k2",
            loop_rltt_aux_weight=w,
        )
    )(state, batch)
    next_chunked, _ = jax.jit(
        lambda st, b: grpo_step(
            state=st,
            batch=b,
            num_generations=1,
            beta=beta,
            learning_rate_fn=lambda _: 1.0,
            partition_spec=PartitionSpec(),
            is_training=True,
            loss_type="dapo",
            epsilon=3e-4,
            epsilon_high=6e-4,
            importance_sampling_level="sequence",
            kl_estimator="k2",
            completion_chunk_size=2,
            loop_rltt_aux_weight=w,
        )
    )(state, batch)
    for l_u, l_c in zip(
        jax.tree_util.tree_leaves(next_unchunked.graphstate),
        jax.tree_util.tree_leaves(next_chunked.graphstate),
        strict=True,
    ):
        assert jnp.allclose(l_u, l_c, atol=5e-4)
