# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Public-module tests for alibi_blockwise_attention."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.modules import (
    AlibiBlockwiseAttention,
    AlibiBlockwiseAttentionConfig,
    alibi_blockwise_attention,
)
from ejkernel.types import MaskInfo
from jax import numpy as jnp


def _numpy_alibi_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alibi_slopes: np.ndarray | None = None,
    alibi_bias: np.ndarray | None = None,
    attention_mask: np.ndarray | None = None,
    q_seg: np.ndarray | None = None,
    kv_seg: np.ndarray | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    softmax_scale: float | None = None,
    logits_soft_cap: float | None = None,
    softmax_aux: np.ndarray | None = None,
) -> np.ndarray:
    """Independent float64 NumPy reference for ALiBi attention."""
    b, ql, hq, d = q.shape
    kl = k.shape[1]
    hkv = k.shape[2]
    dv = v.shape[-1]
    reps = hq // hkv
    k_rep = np.repeat(k.astype(np.float64), reps, axis=2)
    v_rep = np.repeat(v.astype(np.float64), reps, axis=2)
    scale = d**-0.5 if softmax_scale is None else float(softmax_scale)

    scores = np.einsum("bqhd,bkhd->bhqk", q.astype(np.float64), k_rep) * scale
    if alibi_bias is not None:
        scores = scores + alibi_bias.astype(np.float64)
    elif alibi_slopes is not None:
        q_pos = np.arange(ql, dtype=np.float64)[:, None]
        k_pos = np.arange(kl, dtype=np.float64)[None, :]
        rel = k_pos - q_pos
        s = alibi_slopes.astype(np.float64)
        s = s[None, :, None, None] if s.ndim == 1 else s[:, :, None, None]
        scores = scores + s * rel[None, None, :, :]

    if logits_soft_cap is not None:
        scores = logits_soft_cap * np.tanh(scores / logits_soft_cap)

    valid = np.ones((b, hq, ql, kl), dtype=bool)
    if causal and not (ql == 1 and kl > 1):
        valid &= np.arange(kl)[None, None, None, :] <= np.arange(ql)[None, None, :, None]
    if sliding_window is not None:
        left, right = sliding_window if isinstance(sliding_window, tuple) else (sliding_window - 1, sliding_window - 1)
        valid &= np.arange(kl)[None, None, None, :] >= np.arange(ql)[None, None, :, None] - left
        valid &= np.arange(kl)[None, None, None, :] <= np.arange(ql)[None, None, :, None] + right
    if q_seg is not None or kv_seg is not None:
        qs = q_seg if q_seg is not None else kv_seg
        ks = kv_seg if kv_seg is not None else q_seg
        seg_ok = (qs[:, :, None] >= 0) & (ks[:, None, :] >= 0) & (qs[:, :, None] == ks[:, None, :])
        valid &= seg_ok[:, None, :, :]
    if attention_mask is not None:
        dm = attention_mask.astype(bool)
        if dm.ndim == 2:
            dm = dm[:, None, None, :]
        elif dm.ndim == 3:
            dm = dm[:, None, :, :]
        valid &= dm

    out = np.zeros((b, ql, hq, dv), dtype=np.float64)
    for bi in range(b):
        for hi in range(hq):
            for qi in range(ql):
                row_valid = valid[bi, hi, qi]
                row_scores = np.where(row_valid, scores[bi, hi, qi], -np.inf)
                if softmax_aux is not None:
                    aux_vals = softmax_aux[hi] if softmax_aux.ndim == 2 else np.array([softmax_aux[hi]])
                    all_s = np.concatenate([row_scores, aux_vals.astype(np.float64)])
                else:
                    all_s = row_scores
                m = np.max(all_s)
                if not np.isfinite(m):
                    continue
                exps = np.where(row_valid, np.exp(row_scores - m), 0.0)
                denom = np.sum(exps)
                if softmax_aux is not None:
                    denom += np.sum(np.exp(aux_vals.astype(np.float64) - m))
                if denom > 0.0:
                    out[bi, qi, hi] = (exps / denom) @ v_rep[bi, :, hi]
    return out


@pytest.mark.cpu_ok
def test_alibi_blockwise_config_and_registry():
    cfg = AlibiBlockwiseAttentionConfig(query_chunk_size=64, key_chunk_size=128, platform="xla", backend="any")
    rt = AlibiBlockwiseAttentionConfig.from_json(cfg.to_json())
    assert rt.query_chunk_size == 64 and rt.key_chunk_size == 128 and rt.platform == "xla"
    assert AlibiBlockwiseAttention().op_id == "alibi_blockwise_attention"
    assert "create_shard_map_wrapper" in AlibiBlockwiseAttention.__dict__
    assert kernel_registry.validate_signatures("alibi_blockwise_attention")
    assert kernel_registry.get("alibi_blockwise_attention", platform=Platform.XLA, backend=Backend.ANY) is not None


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 9, (7, 3)])
@pytest.mark.parametrize("soft_cap", [None, 25.0])
def test_alibi_blockwise_matches_reference_gqa(causal, sliding_window, soft_cap):
    rng = np.random.default_rng(11)
    q = rng.standard_normal((2, 37, 8, 32)).astype(np.float32)
    k = rng.standard_normal((2, 53, 2, 32)).astype(np.float32)
    v = rng.standard_normal((2, 53, 2, 24)).astype(np.float32)
    slopes = np.array([2.0 ** (-8.0 * (i + 1) / 8) for i in range(8)], dtype=np.float32)
    sinks = rng.standard_normal((8,)).astype(np.float32) * 0.2

    got = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_slopes=jnp.asarray(slopes),
            softmax_aux=jnp.asarray(sinks),
            causal=causal,
            sliding_window=sliding_window,
            logits_soft_cap=soft_cap,
            query_chunk_size=16,
            key_chunk_size=24,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )
    ref = _numpy_alibi_attention(
        q,
        k,
        v,
        alibi_slopes=slopes,
        causal=causal,
        sliding_window=sliding_window,
        logits_soft_cap=soft_cap,
        softmax_aux=sinks,
    )
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_alibi_blockwise_segments_mask_info_and_bias():
    rng = np.random.default_rng(23)
    q = rng.standard_normal((2, 20, 4, 16)).astype(np.float32)
    k = rng.standard_normal((2, 20, 4, 16)).astype(np.float32)
    v = rng.standard_normal((2, 20, 4, 16)).astype(np.float32)
    bias = rng.standard_normal((1, 4, 20, 20)).astype(np.float32) * 0.1
    seg = np.array(
        [[0] * 8 + [1] * 9 + [-1] * 3, [0] * 12 + [1] * 8],
        dtype=np.int32,
    )
    mask = np.ones((2, 20), dtype=bool)
    mask[1, 18:] = False
    mi = MaskInfo.from_segments(q_segment_ids=jnp.asarray(seg), kv_segment_ids=jnp.asarray(seg))

    got = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_bias=jnp.asarray(bias),
            attention_mask=jnp.asarray(mask),
            mask_info=mi,
            causal=True,
            query_chunk_size=7,
            key_chunk_size=9,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )
    ref = _numpy_alibi_attention(
        q,
        k,
        v,
        alibi_bias=bias,
        attention_mask=mask,
        q_seg=seg,
        kv_seg=seg,
        causal=True,
    )
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)
    assert np.all(got[0, 17:, :, :] == 0.0)


def test_alibi_blockwise_gradients():
    rng = np.random.default_rng(31)
    q = jnp.asarray(rng.standard_normal((1, 18, 4, 16)), jnp.float32)
    k = jnp.asarray(rng.standard_normal((1, 18, 2, 16)), jnp.float32)
    v = jnp.asarray(rng.standard_normal((1, 18, 2, 16)), jnp.float32)
    slopes = jnp.asarray([0.5, 0.25, 0.125, 0.0625], jnp.float32)

    def _tiled_loss(qq, kk, vv):
        out = alibi_blockwise_attention(
            qq,
            kk,
            vv,
            alibi_slopes=slopes,
            causal=True,
            query_chunk_size=6,
            key_chunk_size=7,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
        return jnp.sum(out**2)

    def _dense_loss(qq, kk, vv):
        out = alibi_blockwise_attention(
            qq,
            kk,
            vv,
            alibi_slopes=slopes,
            causal=True,
            query_chunk_size=64,
            key_chunk_size=64,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
        return jnp.sum(out**2)

    g_tiled = jax.grad(_tiled_loss, argnums=(0, 1, 2))(q, k, v)
    g_dense = jax.grad(_dense_loss, argnums=(0, 1, 2))(q, k, v)
    for gt, gd in zip(g_tiled, g_dense, strict=True):
        assert jnp.isfinite(gt).all()
        assert np.allclose(np.asarray(gt), np.asarray(gd), atol=1e-4, rtol=1e-4)


def test_alibi_blockwise_single_token_decode_positions_and_mask_info():
    """Single-token cached decode with explicit positions (direct or via MaskInfo) masks kv_pos > q_pos."""
    rng = np.random.default_rng(41)
    bsz, kv_len, hq, hkv, hd = 2, 12, 4, 2, 16
    q = rng.standard_normal((bsz, 1, hq, hd)).astype(np.float32)
    k = rng.standard_normal((bsz, kv_len, hkv, hd)).astype(np.float32)
    v = rng.standard_normal((bsz, kv_len, hkv, hd)).astype(np.float32)
    # Place extreme values in future cache slots (kv_pos > q_pos) to catch causal leakage.
    v[0, 6:, :, :] = 1e4
    v[1, 9:, :, :] = -1e4
    slopes = np.array([0.5, 0.25, 0.125, 0.0625], dtype=np.float32)
    q_positions = np.array([[5], [8]], dtype=np.int32)
    kv_positions = np.broadcast_to(np.arange(kv_len, dtype=np.int32)[None, :], (bsz, kv_len))

    got_direct = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_slopes=jnp.asarray(slopes),
            q_positions=jnp.asarray(q_positions),
            kv_positions=jnp.asarray(kv_positions),
            causal=True,
            sliding_window=4,
            query_chunk_size=1,
            key_chunk_size=5,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )

    mi = MaskInfo(q_positions=jnp.asarray(q_positions), kv_positions=jnp.asarray(kv_positions))
    got_mask_info = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_slopes=jnp.asarray(slopes),
            mask_info=mi,
            causal=True,
            sliding_window=4,
            query_chunk_size=1,
            key_chunk_size=5,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )

    # Independent float64 reference over valid window [q_pos - 3, q_pos]
    k_rep = np.repeat(k.astype(np.float64), hq // hkv, axis=2)
    v_rep = np.repeat(v.astype(np.float64), hq // hkv, axis=2)
    scores = np.einsum("bqhd,bkhd->bhqk", q.astype(np.float64), k_rep) * (hd**-0.5)
    rel = kv_positions[:, None, :] - q_positions[:, :, None]
    scores = scores + slopes[None, :, None, None] * rel[:, None, :, :]
    valid = (kv_positions[:, None, :] <= q_positions[:, :, None]) & (
        kv_positions[:, None, :] >= q_positions[:, :, None] - 3
    )
    masked = np.where(valid[:, None, :, :], scores, -np.inf)
    m = np.max(masked, axis=-1, keepdims=True)
    probs = np.where(valid[:, None, :, :], np.exp(masked - m), 0.0)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ref = np.einsum("bhqk,bkhd->bqhd", probs, v_rep)

    assert np.allclose(got_direct, ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(got_mask_info, ref, atol=1e-4, rtol=1e-4)


def test_alibi_blockwise_single_token_decode_default_offset_matches_full_causal():
    """Single-token causal decode without explicit positions places q_pos at kv_len - 1."""
    rng = np.random.default_rng(43)
    bsz, seq_len, hq, hkv, hd = 2, 16, 4, 2, 16
    q = rng.standard_normal((bsz, seq_len, hq, hd)).astype(np.float32)
    k = rng.standard_normal((bsz, seq_len, hkv, hd)).astype(np.float32)
    v = rng.standard_normal((bsz, seq_len, hkv, hd)).astype(np.float32)
    slopes = np.array([0.5, 0.25, 0.125, 0.0625], dtype=np.float32)
    sinks = rng.standard_normal((hq,)).astype(np.float32) * 0.2

    full = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_slopes=jnp.asarray(slopes),
            softmax_aux=jnp.asarray(sinks),
            causal=True,
            sliding_window=5,
            logits_soft_cap=15.0,
            query_chunk_size=8,
            key_chunk_size=6,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )
    decode = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q[:, -1:, :, :]),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_slopes=jnp.asarray(slopes),
            softmax_aux=jnp.asarray(sinks),
            causal=True,
            sliding_window=5,
            logits_soft_cap=15.0,
            query_chunk_size=1,
            key_chunk_size=6,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )
    assert np.allclose(decode, full[:, -1:, :, :], atol=1e-4, rtol=1e-4)


def test_alibi_blockwise_oversized_alibi_bias_sliced_before_padding():
    """Oversized alibi_bias with len between (q_len, q_len_pad) / (kv_len, kv_len_pad) must slice before padding."""
    rng = np.random.default_rng(47)
    bsz, q_len, kv_len, hq, hd = 2, 10, 20, 4, 16
    q = rng.standard_normal((bsz, q_len, hq, hd)).astype(np.float32)
    k = rng.standard_normal((bsz, kv_len, hq, hd)).astype(np.float32)
    v = rng.standard_normal((bsz, kv_len, hq, hd)).astype(np.float32)
    # With query_chunk_size=8 (q_len_pad=16) and key_chunk_size=16 (kv_len_pad=32),
    # shape (1, hq, 12, 24) falls strictly between actual and padded lengths.
    oversized_bias = rng.standard_normal((1, hq, 12, 24)).astype(np.float32) * 0.3

    got = np.asarray(
        alibi_blockwise_attention(
            jnp.asarray(q),
            jnp.asarray(k),
            jnp.asarray(v),
            alibi_bias=jnp.asarray(oversized_bias),
            causal=True,
            query_chunk_size=8,
            key_chunk_size=16,
            precision=jax.lax.Precision.HIGHEST,
            platform="xla",
        )
    )
    ref = _numpy_alibi_attention(
        q,
        k,
        v,
        alibi_bias=oversized_bias[:, :, :q_len, :kv_len],
        causal=True,
    )
    assert np.allclose(got, ref, atol=1e-4, rtol=1e-4)
