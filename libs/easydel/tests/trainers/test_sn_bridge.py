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

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from easydel.trainers.group_relative_policy_optimization import GRPOConfig
from easydel.trainers.group_relative_policy_optimization._fn import (
    get_per_token_logps_and_sn_bridge_shadows,
    grpo_step,
)
from easydel.trainers.group_relative_policy_optimization._sn_bridge import (
    compute_sn_bridge_loss_and_logps_from_hidden_states,
    compute_sn_bridge_loss_from_hidden_states,
    compute_sn_bridge_per_token_loss,
    sample_shadow_tokens_and_deltas,
    sample_sn_bridge_shadows_and_logps_from_hidden_states,
)
from jax.sharding import Mesh, PartitionSpec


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

    def test_chunked_shadows_and_loss_with_logps_parity(self):
        """Chunked shadow sampling and fused loss+logps match dense unchunked logits and grads."""
        key = jax.random.PRNGKey(123)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        batch_size, seq_len, hidden_dim, vocab_size, m = 2, 7, 8, 16, 4

        hidden = jax.random.normal(k1, (batch_size, seq_len, hidden_dim), dtype=jnp.float32)
        head = jax.random.normal(k2, (hidden_dim, vocab_size), dtype=jnp.float32) * 0.35
        emitted_ids = jax.random.randint(k3, (batch_size, seq_len), 0, vocab_size)
        adv = jax.random.normal(k4, (batch_size, seq_len), dtype=jnp.float32)

        class _ToyLM:
            def __init__(self, w):
                self.w = w

            def compute_lm_logits(self, h):
                return h @ self.w

        c_logps, c_sids, c_deltas = sample_sn_bridge_shadows_and_logps_from_hidden_states(
            _ToyLM(head),
            hidden,
            emitted_ids,
            rng_key=k5,
            token_chunk_size=3,
            num_shadows=m,
            temperature=0.9,
        )
        dense_logits = hidden @ head
        dense_logps = jnp.take_along_axis(jax.nn.log_softmax(dense_logits, axis=-1), emitted_ids[..., None], axis=-1)[
            ..., 0
        ]
        assert jnp.allclose(c_logps, dense_logps, atol=1e-5, rtol=1e-5)
        assert c_sids.shape == (batch_size, seq_len, m)
        assert c_deltas.shape == (batch_size, seq_len, m)
        expected_deltas = jnp.take_along_axis(dense_logits / 0.9, c_sids, axis=-1) - jnp.take_along_axis(
            dense_logits / 0.9, emitted_ids[..., None], axis=-1
        )
        assert jnp.allclose(c_deltas, expected_deltas, atol=1e-5, rtol=1e-5)

        def dense_obj(h_and_w):
            h, w = h_and_w
            logits = h @ w
            all_ids = jnp.concatenate([emitted_ids[..., None], c_sids], axis=-1)
            gathered = jnp.take_along_axis(logits, all_ids, axis=-1) / 0.9
            sn_loss, _ = compute_sn_bridge_per_token_loss(gathered, c_deltas, adv, gamma=0.5)
            lp = jnp.take_along_axis(jax.nn.log_softmax(logits, axis=-1), emitted_ids[..., None], axis=-1)[..., 0]
            return jnp.mean(sn_loss + 0.05 * (lp - jax.lax.stop_gradient(dense_logps)) ** 2)

        def chunked_obj(h_and_w):
            h, w = h_and_w
            sn_loss, lp, _ = compute_sn_bridge_loss_and_logps_from_hidden_states(
                _ToyLM(w),
                h,
                emitted_ids,
                c_sids,
                c_deltas,
                adv,
                token_chunk_size=3,
                gamma=0.5,
                temperature=0.9,
                return_logps=True,
            )
            assert lp is not None
            return jnp.mean(sn_loss + 0.05 * (lp - jax.lax.stop_gradient(dense_logps)) ** 2)

        d_val, d_grads = jax.value_and_grad(dense_obj)((hidden, head))
        c_val, c_grads = jax.value_and_grad(chunked_obj)((hidden, head))
        assert jnp.allclose(c_val, d_val, atol=1e-5, rtol=1e-5)
        for cg, dg in zip(c_grads, d_grads, strict=True):
            assert jnp.allclose(cg, dg, atol=1e-5, rtol=1e-5)


class TestGRPOStepSNBridgeIntegration:
    """Verify end-to-end ``grpo_step(..., loss_type='sn_bridge')`` parity and config contracts."""

    @staticmethod
    def _single_device_mesh() -> Mesh:
        devices = np.array(jax.devices()[:1]).reshape((1, 1, 1, 1, 1, 1))
        return Mesh(devices, ("pp", "dp", "fsdp", "ep", "tp", "sp"))

    @staticmethod
    def _make_state(embed: jax.Array, head: jax.Array, mesh: Mesh, lmhead_chunksize: int | None):
        class _ToyLM:
            def __init__(self, e, w, m, chunk):
                self.embed = e
                self.head = w
                self.mesh = m
                self.config = SimpleNamespace(lmhead_chunksize=chunk)

            def compute_lm_logits(self, h):
                return h @ self.head

            def __call__(self, input_ids, attention_mask=None, apply_lm_head=True, **kwargs):
                del attention_mask, kwargs
                h = self.embed[input_ids]
                if not apply_lm_head:
                    return SimpleNamespace(logits=None, last_hidden_state=h)
                return SimpleNamespace(logits=h @ self.head, last_hidden_state=h)

        class _ToyState:
            def __init__(self, tree, m, chunk, step=None):
                self.mesh = m
                self.graphstate = tree
                self._chunk = chunk
                self.model = _ToyLM(tree["embed"], tree["head"], m, chunk)
                self.step = jnp.asarray(0, dtype=jnp.int32) if step is None else step
                self.tx = optax.sgd(0.05)
                self.opt_state = self.tx.init(tree)

            def merge(self, tree):
                return _ToyLM(tree["embed"], tree["head"], self.mesh, self._chunk)

            def apply_gradients(self, *, grads):
                updates, new_opt_state = self.tx.update(grads, self.opt_state, self.graphstate)
                new_tree = optax.apply_updates(self.graphstate, updates)
                out = _ToyState(new_tree, self.mesh, self._chunk, step=self.step + 1)
                out.opt_state = new_opt_state
                return out

        return _ToyState({"embed": embed, "head": head}, mesh, lmhead_chunksize)

    @pytest.mark.parametrize("beta", [0.0, 0.05])
    @pytest.mark.parametrize("lmhead_chunksize", [None, 2])
    def test_grpo_step_sn_bridge_chunked_matches_unchunked(self, beta: float, lmhead_chunksize: int | None):
        mesh = self._single_device_mesh()
        key = jax.random.PRNGKey(2026)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        vocab, dim = 12, 8
        prompt_len, comp_len, batch_size, num_gens, num_shadows = 3, 5, 4, 2, 4

        embed = jax.random.normal(k1, (vocab, dim), dtype=jnp.float32) * 0.3
        head = jax.random.normal(k2, (dim, vocab), dtype=jnp.float32) * 0.3
        state_full = self._make_state(embed, head, mesh, lmhead_chunksize)
        state_chunk = self._make_state(embed, head, mesh, lmhead_chunksize)

        prompt_ids = jax.random.randint(k3, (batch_size // num_gens, prompt_len), 0, vocab)
        prompt_mask = jnp.ones_like(prompt_ids)
        completion_ids = jax.random.randint(k4, (batch_size, comp_len), 0, vocab)
        completion_mask = jnp.array(
            [
                [1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 0, 0, 0],
            ],
            dtype=jnp.int32,
        )
        full_ids = jnp.concatenate([prompt_ids.repeat(num_gens, axis=0), completion_ids], axis=1)
        full_mask = jnp.concatenate([prompt_mask.repeat(num_gens, axis=0), completion_mask], axis=1)

        old_logps, shadow_ids, shadow_deltas = get_per_token_logps_and_sn_bridge_shadows(
            state_full.model,
            full_ids,
            full_mask,
            prompt_len,
            k5,
            num_shadows=num_shadows,
            temperature=1.0,
        )
        advantages = jnp.array([1.2, -1.2, 0.8, -0.8], dtype=jnp.float32)
        batch = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "completion_attention_mask": completion_mask,
            "ref_per_token_logps": old_logps - 0.05,
            "old_per_token_logps": old_logps,
            "sn_bridge_shadow_ids": shadow_ids,
            "sn_bridge_shadow_deltas": shadow_deltas,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(completion_mask),
        }

        common = dict(
            batch=batch,
            num_generations=num_gens,
            beta=beta,
            partition_spec=PartitionSpec(),
            gradient_accumulation_steps=1,
            is_training=True,
            loss_type="sn_bridge",
            sn_bridge_gamma=0.5,
            sn_bridge_temperature=1.0,
        )
        out_full, metrics_full = grpo_step(state=state_full, completion_chunk_size=None, **common)
        out_chunk, metrics_chunk = grpo_step(state=state_chunk, completion_chunk_size=2, **common)

        assert jnp.allclose(metrics_full.loss, metrics_chunk.loss, atol=1e-5, rtol=1e-5)
        for name in ("embed", "head"):
            assert jnp.allclose(out_full.graphstate[name], out_chunk.graphstate[name], atol=1e-5, rtol=1e-5)
        # On-policy (theta == theta_old), alpha_0 == 1/(M+1) and eff_weight == 1.0 identically.
        expected_alpha0 = 1.0 / float(num_shadows + 1)
        assert abs(float(metrics_full.other_metrics["sn_bridge/alpha_0_mean"]) - expected_alpha0) < 1e-5
        assert abs(float(metrics_chunk.other_metrics["sn_bridge/alpha_0_mean"]) - expected_alpha0) < 1e-5
        assert abs(float(metrics_full.other_metrics["sn_bridge/eff_weight_mean"]) - 1.0) < 1e-5
        assert abs(float(metrics_chunk.other_metrics["sn_bridge/eff_weight_mean"]) - 1.0) < 1e-5
        if beta > 0.0:
            assert jnp.allclose(
                metrics_full.other_metrics["mean_kl"],
                metrics_chunk.other_metrics["mean_kl"],
                atol=1e-5,
                rtol=1e-5,
            )

    @pytest.mark.cpu_ok
    def test_grpo_config_sn_bridge_validation_and_roundtrip(self):
        cfg = GRPOConfig(
            max_prompt_length=256,
            max_completion_length=256,
            loss_type="sn_bridge",
            sn_bridge_gamma=0.5,
            sn_bridge_num_shadows=8,
        )
        assert cfg.loss_type == "sn_bridge"
        assert cfg.sn_bridge_gamma == 0.5
        assert cfg.sn_bridge_num_shadows == 8
        payload = json.loads(cfg.to_json_string())
        assert payload["loss_type"] == "sn_bridge"
        assert payload["sn_bridge_gamma"] == 0.5
        assert payload["sn_bridge_num_shadows"] == 8

        with pytest.raises(ValueError, match="sn_bridge_gamma"):
            GRPOConfig(max_prompt_length=128, max_completion_length=128, loss_type="sn_bridge", sn_bridge_gamma=1.5)
        with pytest.raises(ValueError, match="sn_bridge_num_shadows"):
            GRPOConfig(max_prompt_length=128, max_completion_length=128, loss_type="sn_bridge", sn_bridge_num_shadows=0)
        with pytest.raises(ValueError, match="prefix_shared_forward"):
            GRPOConfig(
                max_prompt_length=128, max_completion_length=128, loss_type="sn_bridge", prefix_shared_forward=True
            )
        with pytest.raises(ValueError, match="loop_rltt_aux_weight"):
            GRPOConfig(max_prompt_length=128, max_completion_length=128, loss_type="sn_bridge", loop_rltt_aux_weight=0.2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
