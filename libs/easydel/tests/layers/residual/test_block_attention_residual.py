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

"""Parity, tuple-carry, and zero-stacking tests for ``BlockAttentionResidual`` and ``LoopMessageAttentionResidual``."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import spectrax as spx
from easydel.layers.residual import (
    BlockAttentionResidual,
    LoopMessageAttentionResidual,
)
from easydel.layers.residual._attention import _iter_residual_blocks
from jax import numpy as jnp


def _reference_block_attention_residual(
    block_states: np.ndarray,
    partial_block_states: np.ndarray,
    query: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, ...]:
    """Independent NumPy reference matching the canonical stacked implementation."""
    stacked = np.concatenate([block_states, partial_block_states[..., None, :]], axis=-2).astype(np.float32)
    rms = np.sqrt(np.mean(stacked**2, axis=-1, keepdims=True) + eps)
    normed = stacked / rms
    q = query.astype(np.float32).reshape(-1, normed.shape[-1])
    scores = np.einsum("qh,...nh->...qn", q, normed) * (normed.shape[-1] ** -0.5)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)
    out = np.einsum("...qn,...nh->...qh", weights, normed)
    return tuple(out[..., i, :] for i in range(q.shape[0]))


def _reference_stacked_jax(
    block_states: jax.Array,
    partial_block_states: jax.Array,
    query: jax.Array,
    eps: float = 1e-6,
) -> tuple[jax.Array, ...]:
    """Original stacked JAX formulation used as exact autodiff reference."""
    stacked = jnp.concatenate([block_states, partial_block_states[..., None, :]], axis=-2).astype(jnp.float32)
    stacked = stacked * jax.lax.rsqrt(jnp.mean(jnp.square(stacked), axis=-1, keepdims=True) + eps)
    q = query.astype(jnp.float32).reshape(-1, stacked.shape[-1])
    scores = jnp.einsum("qh,...nh->...qn", q, stacked, precision=jax.lax.Precision.HIGHEST) * (stacked.shape[-1] ** -0.5)
    weights = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("...qn,...nh->...qh", weights, stacked, precision=jax.lax.Precision.HIGHEST)
    return tuple(out[..., i, :] for i in range(q.shape[0]))


@pytest.mark.cpu_ok
def test_block_attention_residual_contracts_without_array_compute():
    """Verify public signatures, constructor validation, and ``_iter_residual_blocks`` handling."""
    sig = inspect.signature(BlockAttentionResidual.forward)
    assert list(sig.parameters)[1:] == ["block_states", "partial_block_states"]
    loop_sig = inspect.signature(LoopMessageAttentionResidual.forward)
    assert list(loop_sig.parameters)[1:] == ["block_states", "partial_block_states", "loop_layer_idx"]

    b0, b1, partial = object(), object(), object()
    assert _iter_residual_blocks((), partial) == (partial,)
    assert _iter_residual_blocks((b0, b1), partial) == (b0, b1, partial)
    assert _iter_residual_blocks([b0, b1], partial) == (b0, b1, partial)

    bad_stacked = SimpleNamespace(ndim=3, shape=(2, 4, 8))
    stub_partial = SimpleNamespace(ndim=3, shape=(2, 4, 8))
    with pytest.raises(ValueError, match="rank"):
        _iter_residual_blocks(bad_stacked, stub_partial)

    with pytest.raises(ValueError, match="hidden_size"):
        BlockAttentionResidual(0, num_queries=1, rngs=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_queries"):
        BlockAttentionResidual(16, num_queries=0, rngs=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        LoopMessageAttentionResidual(16, num_loop_layers=0, num_messages=4, rngs=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("num_blocks", [0, 1, 4, 8])
@pytest.mark.parametrize("input_dtype", [jnp.float32, jnp.bfloat16])
def test_block_attention_residual_matches_reference_stacked_and_tuple(
    num_queries: int, num_blocks: int, input_dtype: jnp.dtype
):
    rng = np.random.default_rng(500 + num_queries * 10 + num_blocks)
    batch_size, seq_len, hidden_size = 2, 7, 32
    module = BlockAttentionResidual(hidden_size=hidden_size, num_queries=num_queries, rngs=spx.Rngs(0))
    q_shape = (hidden_size,) if num_queries == 1 else (num_queries, hidden_size)
    q_np = rng.standard_normal(q_shape).astype(np.float32) * 0.5
    module.query.value = jnp.asarray(q_np)

    blocks_np = rng.standard_normal((batch_size, seq_len, num_blocks, hidden_size)).astype(np.float32)
    partial_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)

    blocks_arr = jnp.asarray(blocks_np, dtype=input_dtype)
    blocks_tuple = tuple(blocks_arr[..., i, :] for i in range(num_blocks))
    blocks_list = list(blocks_tuple)
    partial_arr = jnp.asarray(partial_np, dtype=input_dtype)

    out_stacked = module(blocks_arr, partial_arr)
    out_tuple = module(blocks_tuple, partial_arr)
    out_list = module(blocks_list, partial_arr)

    expected = _reference_block_attention_residual(
        np.asarray(blocks_arr, dtype=np.float32),
        np.asarray(partial_arr, dtype=np.float32),
        q_np,
    )

    assert len(out_stacked) == num_queries
    assert len(out_tuple) == num_queries
    assert len(out_list) == num_queries
    for os_i, ot_i, ol_i, ref_i in zip(out_stacked, out_tuple, out_list, expected, strict=True):
        assert os_i.dtype == jnp.float32
        assert ot_i.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(os_i), ref_i, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(ot_i), np.asarray(os_i), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(ol_i), np.asarray(os_i), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("num_blocks", [0, 1, 8])
def test_block_attention_residual_grad_parity(num_queries: int, num_blocks: int):
    rng = np.random.default_rng(600 + num_queries * 10 + num_blocks)
    batch_size, seq_len, hidden_size = 2, 5, 32
    module = BlockAttentionResidual(hidden_size=hidden_size, num_queries=num_queries, rngs=spx.Rngs(1))
    q_shape = (hidden_size,) if num_queries == 1 else (num_queries, hidden_size)
    q = jnp.asarray(rng.standard_normal(q_shape).astype(np.float32) * 0.5)
    module.query.value = q
    graphdef, state = spx.export(module)

    blocks_arr = jnp.asarray(rng.standard_normal((batch_size, seq_len, num_blocks, hidden_size)).astype(np.float32))
    blocks_tuple = tuple(blocks_arr[..., i, :] for i in range(num_blocks))
    partial_arr = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    cotangents = tuple(
        jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
        for _ in range(num_queries)
    )

    def _loss_stacked(state_in, b_in, p_in):
        mod = spx.bind(graphdef, state_in)
        outs = mod(b_in, p_in)
        return sum(jnp.sum(o * c) for o, c in zip(outs, cotangents, strict=True))

    def _loss_tuple(state_in, b_tup, p_in):
        mod = spx.bind(graphdef, state_in)
        outs = mod(b_tup, p_in)
        return sum(jnp.sum(o * c) for o, c in zip(outs, cotangents, strict=True))

    def _loss_ref(q_in, b_in, p_in):
        outs = _reference_stacked_jax(b_in, p_in, q_in)
        return sum(jnp.sum(o * c) for o, c in zip(outs, cotangents, strict=True))

    gst_s, gb_s, gp_s = jax.grad(_loss_stacked, argnums=(0, 1, 2))(state, blocks_arr, partial_arr)
    gst_t, gb_t, gp_t = jax.grad(_loss_tuple, argnums=(0, 1, 2))(state, blocks_tuple, partial_arr)
    gq_r, gb_r, gp_r = jax.grad(_loss_ref, argnums=(0, 1, 2))(q, blocks_arr, partial_arr)

    gq_s = gst_s.flatten()["parameters/query"]
    gq_t = gst_t.flatten()["parameters/query"]
    np.testing.assert_allclose(np.asarray(gq_s), np.asarray(gq_r), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gb_s), np.asarray(gb_r), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gp_s), np.asarray(gp_r), rtol=1e-5, atol=1e-5)

    np.testing.assert_allclose(np.asarray(gq_t), np.asarray(gq_s), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gp_t), np.asarray(gp_s), rtol=1e-6, atol=1e-6)
    for bi in range(num_blocks):
        np.testing.assert_allclose(np.asarray(gb_t[bi]), np.asarray(gb_s[..., bi, :]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("num_blocks", [0, 1, 8])
def test_loop_message_attention_residual_matches_reference_and_grad(num_blocks: int):
    rng = np.random.default_rng(700 + num_blocks)
    batch_size, seq_len, hidden_size, num_loop_layers, num_messages = 2, 6, 32, 3, 4
    module = LoopMessageAttentionResidual(
        hidden_size=hidden_size,
        num_loop_layers=num_loop_layers,
        num_messages=num_messages,
        rngs=spx.Rngs(2),
    )
    q_all = jnp.asarray(rng.standard_normal((num_loop_layers, num_messages, hidden_size)).astype(np.float32) * 0.5)
    module.query.value = q_all
    graphdef, state = spx.export(module)

    blocks_arr = jnp.asarray(rng.standard_normal((batch_size, seq_len, num_blocks, hidden_size)).astype(np.float32))
    blocks_tuple = tuple(blocks_arr[..., i, :] for i in range(num_blocks))
    partial_arr = jnp.asarray(rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32))
    cotangent = jnp.asarray(rng.standard_normal((batch_size, seq_len, num_messages, hidden_size)).astype(np.float32))

    for loop_idx in range(num_loop_layers):
        out_stacked = module(blocks_arr, partial_arr, loop_layer_idx=loop_idx)
        out_tuple = module(blocks_tuple, partial_arr, loop_layer_idx=loop_idx)
        ref = np.stack(
            _reference_block_attention_residual(
                np.asarray(blocks_arr),
                np.asarray(partial_arr),
                np.asarray(q_all[loop_idx]),
            ),
            axis=-2,
        )
        np.testing.assert_allclose(np.asarray(out_stacked), ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_tuple), np.asarray(out_stacked), rtol=0.0, atol=0.0)

    def _loss_new(state_in, b_tup, p_in):
        mod = spx.bind(graphdef, state_in)
        return jnp.sum(mod(b_tup, p_in, loop_layer_idx=1) * cotangent)

    def _loss_ref(q_in, b_in, p_in):
        outs = _reference_stacked_jax(b_in, p_in, q_in[1])
        return jnp.sum(jnp.stack(outs, axis=-2) * cotangent)

    gst_n, gb_n, gp_n = jax.grad(_loss_new, argnums=(0, 1, 2))(state, blocks_tuple, partial_arr)
    gq_r, gb_r, gp_r = jax.grad(_loss_ref, argnums=(0, 1, 2))(q_all, blocks_arr, partial_arr)
    np.testing.assert_allclose(np.asarray(gst_n.flatten()["parameters/query"]), np.asarray(gq_r), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gp_n), np.asarray(gp_r), rtol=1e-5, atol=1e-5)
    for bi in range(num_blocks):
        np.testing.assert_allclose(np.asarray(gb_n[bi]), np.asarray(gb_r[..., bi, :]), rtol=1e-5, atol=1e-5)


def test_block_attention_residual_hlo_avoids_stacked_fp32_buffer():
    """Verify lowered StableHLO never materializes a ``[B, L, num_blocks + 1, H]`` block stack."""
    batch_size, seq_len, num_blocks, hidden_size = 1, 16, 8, 64
    module = BlockAttentionResidual(hidden_size=hidden_size, num_queries=3, rngs=spx.Rngs(5))
    blocks_tuple = tuple(jnp.ones((batch_size, seq_len, hidden_size), dtype=jnp.bfloat16) for _ in range(num_blocks))
    partial = jnp.ones((batch_size, seq_len, hidden_size), dtype=jnp.bfloat16)

    def _fn(b_tup, p_in):
        return module(b_tup, p_in)

    stablehlo = jax.jit(_fn).lower(blocks_tuple, partial).as_text()
    stacked_shape = f"{batch_size}x{seq_len}x{num_blocks + 1}x{hidden_size}"
    assert stacked_shape not in stablehlo
