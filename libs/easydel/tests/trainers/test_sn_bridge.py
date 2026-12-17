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
"""Unit tests verifying SN-Bridge mathematical guarantees and chunked LM-head parity."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from easydel.trainers.group_relative_policy_optimization._sn_bridge import (
    compute_sn_bridge_loss_from_hidden_states,
    compute_sn_bridge_per_token_loss,
    sample_shadow_tokens_and_deltas,
)


class TestSNBridgeMathematicalProperties:
    """Verify Propositions 3.1-3.4 and Theorem 3.2 of SN-Bridge."""

    @pytest.mark.parametrize("gamma", [0.25, 0.5, 1.0])
    @pytest.mark.parametrize("num_shadows", [1, 4, 8])
    def test_exact_selection_objective_gradient_proposition_3_1(self, gamma: float, num_shadows: int):
        """Logit gradient of SN-Bridge surrogate equals grad of -(c_M / gamma) * A * alpha_0^(gamma)."""
        key = jax.random.PRNGKey(42)
        k1, k2, k3 = jax.random.split(key, 3)
        logits = jax.random.normal(k1, (3, 5, num_shadows + 1), dtype=jnp.float32)
        deltas = jax.random.normal(k2, (3, 5, num_shadows), dtype=jnp.float32) * 0.7
        adv = jax.random.normal(k3, (3, 5), dtype=jnp.float32)
        c_m = ((num_shadows + 1.0) ** 2) / float(num_shadows)

        def surrogate_loss(z):
            loss, _ = compute_sn_bridge_per_token_loss(z, deltas, adv, gamma=gamma)
            return jnp.sum(loss)

        def selection_objective(z):
            d = jnp.concatenate([jnp.zeros_like(deltas[..., :1]), deltas], axis=-1)
            alpha0 = jax.nn.softmax(gamma * (z - d), axis=-1)[..., 0]
            return jnp.sum(-(c_m / gamma) * adv * alpha0)

        g_surr = jax.grad(surrogate_loss)(logits)
        g_sel = jax.grad(selection_objective)(logits)
        assert jnp.allclose(g_surr, g_sel, atol=1e-5, rtol=1e-5)

        # Zero-sum logit conservation: sum_k g_k == 0 identically.
        assert jnp.allclose(jnp.sum(g_surr, axis=-1), 0.0, atol=1e-6)

        # Proposition 3.3 L1 bound: ||g||_1 <= ((M + 1)^2 / (2M)) * |A|.
        l1_norm = jnp.sum(jnp.abs(g_surr), axis=-1)
        ceiling = (c_m / 2.0) * jnp.abs(adv) + 1e-5
        assert bool(jnp.all(l1_norm <= ceiling))

    def test_log_partition_shift_invariance_proposition_3_4(self):
        """Adding any per-token constant shift c(h) to all logits leaves gradient unchanged."""
        key = jax.random.PRNGKey(7)
        k1, k2, k3, k4 = jax.random.split(key, 4)
        logits = jax.random.normal(k1, (2, 4, 9), dtype=jnp.float32)
        deltas = jax.random.normal(k2, (2, 4, 8), dtype=jnp.float32)
        adv = jax.random.normal(k3, (2, 4), dtype=jnp.float32)
        shift = jax.random.normal(k4, (2, 4, 1), dtype=jnp.float32) * 100.0

        g_base = jax.grad(lambda z: jnp.sum(compute_sn_bridge_per_token_loss(z, deltas, adv, gamma=0.5)[0]))(logits)
        g_shift = jax.grad(lambda z: jnp.sum(compute_sn_bridge_per_token_loss(z, deltas, adv, gamma=0.5)[0]))(
            logits + shift
        )
        assert jnp.allclose(g_base, g_shift, atol=1e-5, rtol=1e-5)

    def test_finite_m_baseline_shift_invariance_theorem_3_2(self):
        """Expected gradient over exchangeable draws S=(X_0..X_M)~q vanishes for constant A under p != q."""
        # Exact enumeration over all V^(M+1) = 3^3 = 27 exchangeable tuples for V=3, M=2.
        z_theta = jnp.array([1.4, -0.7, 0.2], dtype=jnp.float32)
        z_q = jnp.array([-0.5, 0.9, 0.1], dtype=jnp.float32)
        log_q = jax.nn.log_softmax(z_q)
        q = jnp.exp(log_q)

        tuples = jnp.stack(
            jnp.meshgrid(jnp.arange(3), jnp.arange(3), jnp.arange(3), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)  # [27, 3]
        probs = q[tuples[:, 0]] * q[tuples[:, 1]] * q[tuples[:, 2]]  # [27]
        deltas = log_q[tuples[:, 1:]] - log_q[tuples[:, 0:1]]  # [27, 2]
        const_adv = jnp.full((27,), -2.5, dtype=jnp.float32)

        def expected_loss(z_vocab):
            gathered = z_vocab[tuples]  # [27, 3]
            loss_per_tuple, _ = compute_sn_bridge_per_token_loss(gathered, deltas, const_adv, gamma=0.5)
            return jnp.sum(probs * loss_per_tuple)

        expected_grad = jax.grad(expected_loss)(z_theta)
        assert jnp.allclose(expected_grad, jnp.zeros(3), atol=1e-6)

    def test_chunked_hidden_states_matches_dense_logits(self):
        """Sequence-chunked SN-Bridge from hidden states matches dense unchunked logits and grads."""
        key = jax.random.PRNGKey(99)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        batch_size, seq_len, hidden_dim, vocab_size, m = 2, 7, 8, 16, 4

        hidden = jax.random.normal(k1, (batch_size, seq_len, hidden_dim), dtype=jnp.float32)
        head = jax.random.normal(k2, (hidden_dim, vocab_size), dtype=jnp.float32) * 0.4
        beh_logits = jax.random.normal(k3, (batch_size, seq_len, vocab_size), dtype=jnp.float32)
        emitted_ids = jax.random.randint(k4, (batch_size, seq_len), 0, vocab_size)
        shadow_ids, shadow_deltas = sample_shadow_tokens_and_deltas(
            beh_logits, emitted_ids, rng_key=k5, num_shadows=m, temperature=0.8
        )
        adv = jax.random.normal(k4, (batch_size, seq_len), dtype=jnp.float32)

        class _ToyModel:
            def __init__(self, w):
                self.w = w

            def compute_lm_logits(self, h):
                return h @ self.w

        def dense_fn(h_and_w):
            h, w = h_and_w
            logits = (h @ w) / 0.8
            all_ids = jnp.concatenate([emitted_ids[..., None], shadow_ids], axis=-1)
            gathered = jnp.take_along_axis(logits, all_ids, axis=-1)
            loss, _ = compute_sn_bridge_per_token_loss(gathered, shadow_deltas, adv, gamma=0.5)
            return jnp.mean(loss)

        def chunked_fn(h_and_w):
            h, w = h_and_w
            loss, _ = compute_sn_bridge_loss_from_hidden_states(
                _ToyModel(w),
                h,
                emitted_ids,
                shadow_ids,
                shadow_deltas,
                adv,
                token_chunk_size=3,
                gamma=0.5,
                temperature=0.8,
            )
            return jnp.mean(loss)

        d_val, d_grads = jax.value_and_grad(dense_fn)((hidden, head))
        c_val, c_grads = jax.value_and_grad(chunked_fn)((hidden, head))
        assert jnp.allclose(c_val, d_val, atol=1e-5, rtol=1e-5)
        for cg, dg in zip(c_grads, d_grads, strict=True):
            assert jnp.allclose(cg, dg, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
