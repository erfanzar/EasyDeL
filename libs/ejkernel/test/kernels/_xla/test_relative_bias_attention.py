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

"""XLA tiled Relative-Position-Bias + Per-Token-Sink Attention parity & gradient tests."""

from __future__ import annotations

import math

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._xla.relative_bias_attention import relative_bias_attention


def _dense_relative_bias_reference(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    rel_states: jax.Array | None = None,
    rel_proj: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    kv_positions: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
) -> jax.Array:
    """Independent float32 dense reference matching EasyDeL's VanillaAttn + Inkling2 math."""
    bsz, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    assert num_q_heads % num_kv_heads == 0
    repeats = num_q_heads // num_kv_heads

    k_exp = jnp.repeat(key, repeats, axis=2) if repeats > 1 else key
    v_exp = jnp.repeat(value, repeats, axis=2) if repeats > 1 else value

    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    logits = (
        jnp.einsum(
            "bqhd,bkhd->bhqk",
            query.astype(jnp.float32),
            k_exp.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale
    )

    q_pos = (
        jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        if q_positions is None
        else q_positions.astype(jnp.int32)
    )
    kv_pos = (
        jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (bsz, kv_len))
        if kv_positions is None
        else kv_positions.astype(jnp.int32)
    )
    dist = q_pos[:, :, None] - kv_pos[:, None, :]  # [B, Q, K]

    if rel_states is not None and rel_proj is not None:
        rel_extent = rel_proj.shape[1]
        rel_logits = jnp.einsum(
            "bqhd,dr->bhqr",
            rel_states.astype(jnp.float32),
            rel_proj.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        gather_idx = jnp.clip(dist, 0, rel_extent - 1)[:, None, :, :]
        gather_idx = jnp.broadcast_to(gather_idx, (bsz, num_q_heads, q_len, kv_len))
        gathered = jnp.take_along_axis(rel_logits, gather_idx, axis=-1)
        in_range = ((dist >= 0) & (dist < rel_extent))[:, None, :, :]
        logits = logits + jnp.where(in_range, gathered, 0.0)

    valid = jnp.ones((bsz, 1, q_len, kv_len), dtype=jnp.bool_)
    if q_segment_ids is not None or kv_segment_ids is not None:
        qs = jnp.zeros((bsz, q_len), dtype=jnp.int32) if q_segment_ids is None else q_segment_ids.astype(jnp.int32)
        kvs = qs if kv_segment_ids is None else kv_segment_ids.astype(jnp.int32)
        seg_ok = (qs[:, :, None] >= 0) & (kvs[:, None, :] >= 0) & (qs[:, :, None] == kvs[:, None, :])
        valid = valid & seg_ok[:, None, :, :]
    if causal:
        valid = valid & (dist >= 0)[:, None, :, :]
    if sliding_window is not None:
        if isinstance(sliding_window, tuple):
            w_left, w_right = int(sliding_window[0]), int(sliding_window[1])
        else:
            w_left = w_right = max(int(sliding_window) - 1, 0)
        valid = valid & ((dist <= w_left) & (dist >= -w_right))[:, None, :, :]
    if attention_mask is not None:
        m = attention_mask.astype(jnp.bool_)
        if m.ndim == 2:
            m = m[:, None, None, :]
        elif m.ndim == 3:
            m = m[:, None, :, :]
        valid = valid & m

    logits = jnp.where(valid, logits, -jnp.inf)

    if softmax_aux is not None:
        aux = softmax_aux.astype(jnp.float32)
        if aux.ndim == 1:
            aux = aux[None, :, None, None] if aux.shape[0] == num_q_heads else aux[None, None, None, :]
        elif aux.ndim == 2:
            if aux.shape[0] == num_kv_heads and repeats > 1:
                aux = jnp.repeat(aux, repeats, axis=0)
            aux = aux[None, :, None, :]
        elif aux.ndim == 3:
            aux = aux.transpose(0, 2, 1)[..., None]
            if aux.shape[1] == num_kv_heads and repeats > 1:
                aux = jnp.repeat(aux, repeats, axis=1)
        elif aux.ndim == 4:
            aux = aux.transpose(0, 2, 1, 3)
            if aux.shape[1] == num_kv_heads and repeats > 1:
                aux = jnp.repeat(aux, repeats, axis=1)
        aux = jnp.broadcast_to(aux, (bsz, num_q_heads, q_len, aux.shape[-1]))
        all_logits = jnp.concatenate([logits, aux], axis=-1)
        all_max = jnp.max(all_logits, axis=-1, keepdims=True)
        has_any = jnp.isfinite(all_max)
        safe_max = jnp.where(has_any, all_max, 0.0)
        exp_all = jnp.exp(all_logits - safe_max)
        probs = jnp.where(has_any, exp_all[..., :kv_len] / jnp.sum(exp_all, axis=-1, keepdims=True), 0.0)
    else:
        row_max = jnp.max(logits, axis=-1, keepdims=True)
        has_any = jnp.isfinite(row_max)
        safe_max = jnp.where(has_any, row_max, 0.0)
        exp_logits = jnp.where(valid, jnp.exp(logits - safe_max), 0.0)
        denom = jnp.sum(exp_logits, axis=-1, keepdims=True)
        probs = jnp.where(has_any & (denom > 0), exp_logits / jnp.where(denom > 0, denom, 1.0), 0.0)

    out = jnp.einsum(
        "bhqk,bkhd->bqhd",
        probs,
        v_exp.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    return out.astype(query.dtype)


@pytest.mark.parametrize("sliding_window", [32, 48, None])
def test_xla_tiled_fwd_and_bwd_matches_dense_reference(sliding_window):
    """Tiled XLA forward + exact custom-VJP backward match dense fp32 reference across W<=R, W>R, and full."""
    rng = np.random.default_rng(101 + (0 if sliding_window is None else sliding_window))
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 96, 8, 2, 32, 8, 32

    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.float32)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.float32)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.3, jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.float32)

    out_xla = relative_bias_attention(
        q,
        k,
        v,
        rs,
        rp,
        sinks,
        causal=True,
        sliding_window=sliding_window,
        q_chunk_size=32,
        kv_chunk_size=24,
    )
    out_ref = _dense_relative_bias_reference(
        q,
        k,
        v,
        rs,
        rp,
        sinks,
        causal=True,
        sliding_window=sliding_window,
    )
    np.testing.assert_allclose(np.asarray(out_xla), np.asarray(out_ref), rtol=1e-4, atol=1e-4)

    def _loss(fn):
        def _f(q_, k_, v_, rs_, rp_, sk_):
            y = fn(q_, k_, v_, rs_, rp_, sk_)
            return jnp.sum(y * cotangent)

        return _f

    grads_xla = jax.grad(
        _loss(
            lambda q_, k_, v_, rs_, rp_, sk_: relative_bias_attention(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                sk_,
                causal=True,
                sliding_window=sliding_window,
                q_chunk_size=32,
                kv_chunk_size=24,
            )
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)
    grads_ref = jax.grad(
        _loss(
            lambda q_, k_, v_, rs_, rp_, sk_: _dense_relative_bias_reference(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                sk_,
                causal=True,
                sliding_window=sliding_window,
            )
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(q, k, v, rs, rp, sinks)

    for name, gx, gr in zip(
        ("dQ", "dK", "dV", "d_rel_states", "d_rel_proj", "d_sink"), grads_xla, grads_ref, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(gx),
            np.asarray(gr),
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Gradient mismatch on {name} for sliding_window={sliding_window}",
        )


@pytest.mark.parametrize("sink_kind", ["none", "1d_head", "1d_shared", "2d_hq", "2d_hkv", "3d_bth", "4d_multi"])
def test_xla_no_rel_bias_and_all_sink_ranks(sink_kind):
    """Tiled XLA matches dense reference without relative bias and across every supported softmax_aux rank."""
    rng = np.random.default_rng(202)
    bsz, seq_len, hq, hkv, dim = 2, 48, 6, 2, 24
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.float32)

    sink_shapes = {
        "none": None,
        "1d_head": (hq,),
        "1d_shared": (3,),
        "2d_hq": (hq, 2),
        "2d_hkv": (hkv, 2),
        "3d_bth": (bsz, seq_len, hq),
        "4d_multi": (bsz, seq_len, hq, 3),
    }
    sh = sink_shapes[sink_kind]
    sinks = None if sh is None else jnp.asarray(rng.standard_normal(sh) * 0.3, jnp.float32)

    out_xla = relative_bias_attention(q, k, v, softmax_aux=sinks, causal=True, q_chunk_size=16, kv_chunk_size=16)
    out_ref = _dense_relative_bias_reference(q, k, v, softmax_aux=sinks, causal=True)
    np.testing.assert_allclose(np.asarray(out_xla), np.asarray(out_ref), rtol=1e-4, atol=1e-4)

    if sinks is not None:
        g_xla = jax.grad(
            lambda q_, k_, v_, sk_: jnp.sum(
                relative_bias_attention(q_, k_, v_, softmax_aux=sk_, causal=True, q_chunk_size=16, kv_chunk_size=16)
                * cotangent
            ),
            argnums=(0, 1, 2, 3),
        )(q, k, v, sinks)
        g_ref = jax.grad(
            lambda q_, k_, v_, sk_: jnp.sum(
                _dense_relative_bias_reference(q_, k_, v_, softmax_aux=sk_, causal=True) * cotangent
            ),
            argnums=(0, 1, 2, 3),
        )(q, k, v, sinks)
        for gx, gr in zip(g_xla, g_ref, strict=True):
            np.testing.assert_allclose(np.asarray(gx), np.asarray(gr), rtol=2e-4, atol=2e-4)


def test_xla_packed_segments_padding_positions_and_explicit_mask():
    """Packed multi-doc segments (-1 padding), cached decode positions, and explicit attention_mask match dense ref."""
    rng = np.random.default_rng(303)
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 73, 4, 2, 24, 5, 23
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.float32)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.float32)
    sinks = jnp.asarray(rng.standard_normal((bsz, seq_len, hq)) * 0.3, jnp.float32)

    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, 30:60] = 1
    seg[0, 60:] = -1
    seg[1, 25:55] = 1
    seg[1, 55:] = -1
    seg_j = jnp.asarray(seg)

    out_xla = relative_bias_attention(
        q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=20, q_chunk_size=16, kv_chunk_size=16
    )
    out_ref = _dense_relative_bias_reference(q, k, v, rs, rp, sinks, seg_j, seg_j, causal=True, sliding_window=20)
    np.testing.assert_allclose(np.asarray(out_xla), np.asarray(out_ref), rtol=1e-4, atol=1e-4)
    # Padded query rows must produce exact zeros.
    np.testing.assert_allclose(np.asarray(out_xla[0, 60:]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_xla[1, 55:]), 0.0, atol=1e-6)

    # Cached decode step: q_len=1, kv_len=73 with explicit non-zero query positions & explicit mask.
    q_dec = q[:, :1]
    rs_dec = rs[:, :1]
    sk_dec = sinks[:, :1]
    q_pos = jnp.asarray([[41], [63]], dtype=jnp.int32)
    kv_pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
    dec_mask = (kv_pos <= q_pos)[:, None, None, :] & (kv_pos >= (q_pos - 19))[:, None, None, :]
    out_dec_xla = relative_bias_attention(
        q_dec,
        k,
        v,
        rs_dec,
        rp,
        sk_dec,
        q_positions=q_pos,
        kv_positions=kv_pos,
        attention_mask=dec_mask,
        causal=False,
        sliding_window=None,
        q_chunk_size=1,
        kv_chunk_size=16,
    )
    out_dec_ref = _dense_relative_bias_reference(
        q_dec,
        k,
        v,
        rs_dec,
        rp,
        sk_dec,
        q_positions=q_pos,
        kv_positions=kv_pos,
        attention_mask=dec_mask,
        causal=False,
        sliding_window=None,
    )
    np.testing.assert_allclose(np.asarray(out_dec_xla), np.asarray(out_dec_ref), rtol=1e-4, atol=1e-4)


def test_xla_non_causal_symmetric_window():
    """Non-causal attention with asymmetric (left, right) sliding window matches dense reference."""
    rng = np.random.default_rng(404)
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 1, 50, 4, 2, 16, 4, 15
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.float32)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.float32)

    out_xla = relative_bias_attention(
        q, k, v, rs, rp, causal=False, sliding_window=(10, 5), q_chunk_size=16, kv_chunk_size=16
    )
    out_ref = _dense_relative_bias_reference(q, k, v, rs, rp, causal=False, sliding_window=(10, 5))
    np.testing.assert_allclose(np.asarray(out_xla), np.asarray(out_ref), rtol=1e-4, atol=1e-4)


def test_131k_jaxpr_has_zero_quadratic_materialization():
    """Inkling 2 Small 131K forward + backward traces with zero [*, L, L] arrays anywhere in the jaxpr."""
    seq_len = 131_072
    q = jax.ShapeDtypeStruct((1, seq_len, 48, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, seq_len, 8, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, seq_len, 8, 128), jnp.bfloat16)
    rs = jax.ShapeDtypeStruct((1, seq_len, 48, 16), jnp.bfloat16)
    rp = jax.ShapeDtypeStruct((16, 1024), jnp.bfloat16)
    sinks = jax.ShapeDtypeStruct((1, seq_len, 48), jnp.bfloat16)
    seg = jax.ShapeDtypeStruct((1, seq_len), jnp.int32)

    def _loss(q_, k_, v_, rs_, rp_, sk_, seg_):
        out = relative_bias_attention(q_, k_, v_, rs_, rp_, sk_, seg_, seg_, causal=True, sliding_window=1024)
        return jnp.sum(out.astype(jnp.float32))

    jaxpr = jax.make_jaxpr(jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5)))(q, k, v, rs, rp, sinks, seg)
    quadratic: list[tuple[str, tuple[int, ...]]] = []

    def _walk(jp):
        for eq in jp.eqns:
            for out_var in eq.outvars:
                shape = tuple(getattr(out_var.aval, "shape", ()))
                if shape.count(seq_len) >= 2:
                    quadratic.append((eq.primitive.name, shape))
            for sub in jax.extend.core.jaxprs_in_params(eq.params):
                _walk(sub)

    _walk(jaxpr.jaxpr)
    assert not quadratic, f"Materialized O(L^2) tensor(s) at L={seq_len}: {quadratic}"
    assert math.prod(jaxpr.out_avals[0].shape) == seq_len * 48 * 128


def test_xla_bwd_scatter_free_tiny_bf16_and_chunked_positions():
    """Verify scatter-free relative-bias adjoint on tiny bf16 shapes and chunked arbitrary positions."""
    rng = np.random.default_rng(505)

    # 1. Tiny bfloat16 shape (repro of TPU SparseCore <8 x i11> SIGSEGV on 5-D scatter_add).
    q_tiny = jnp.asarray(rng.standard_normal((1, 4, 4, 8)) * 0.25, jnp.bfloat16)
    k_tiny = jnp.asarray(rng.standard_normal((1, 4, 2, 8)) * 0.25, jnp.bfloat16)
    v_tiny = jnp.asarray(rng.standard_normal((1, 4, 2, 8)) * 0.25, jnp.bfloat16)
    rs_tiny = jnp.asarray(rng.standard_normal((1, 4, 4, 4)) * 0.2, jnp.bfloat16)
    rp_tiny = jnp.asarray(rng.standard_normal((4, 4)) * 0.2, jnp.bfloat16)
    sk_tiny = jnp.asarray(rng.standard_normal((1, 4, 4)) * 0.2, jnp.bfloat16)
    pos_tiny = jnp.arange(4, dtype=jnp.int32)[None, :]

    def _tiny_loss(q_, k_, v_, rs_, rp_, sk_):
        y = relative_bias_attention(
            q_,
            k_,
            v_,
            rs_,
            rp_,
            sk_,
            q_positions=pos_tiny,
            kv_positions=pos_tiny,
            causal=True,
            sliding_window=3,
        )
        return jnp.sum(y.astype(jnp.float32) ** 2)

    tiny_grads = jax.grad(_tiny_loss, argnums=(0, 1, 2, 3, 4, 5))(q_tiny, k_tiny, v_tiny, rs_tiny, rp_tiny, sk_tiny)
    for g in tiny_grads:
        assert bool(jnp.all(jnp.isfinite(g)))

    # 2. Chunked general-position adjoint (rel_extent=40 > 32, kv_chunk_size=80 > 64) with
    # packed segment-reset positions (non-injective dist within a single KV tile).
    bsz, seq_len, hq, hkv, dim, d_rel, rel_extent = 2, 80, 4, 2, 16, 6, 40
    q = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.25, jnp.float32)
    k = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    v = jnp.asarray(rng.standard_normal((bsz, seq_len, hkv, dim)) * 0.25, jnp.float32)
    rs = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, d_rel)) * 0.2, jnp.float32)
    rp = jnp.asarray(rng.standard_normal((d_rel, rel_extent)) * 0.2, jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((bsz, seq_len, hq, dim)) * 0.2, jnp.float32)

    seg = np.zeros((bsz, seq_len), dtype=np.int32)
    seg[0, 35:] = 1
    seg[1, 50:] = 1
    pos = np.zeros((bsz, seq_len), dtype=np.int32)
    pos[0, :35] = np.arange(35)
    pos[0, 35:] = np.arange(seq_len - 35)
    pos[1, :50] = np.arange(50)
    pos[1, 50:] = np.arange(seq_len - 50)
    seg_a = jnp.asarray(seg)
    pos_a = jnp.asarray(pos)

    grads_xla = jax.grad(
        lambda q_, k_, v_, rs_, rp_: jnp.sum(
            relative_bias_attention(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                q_segment_ids=seg_a,
                kv_segment_ids=seg_a,
                q_positions=pos_a,
                kv_positions=pos_a,
                causal=True,
                q_chunk_size=40,
                kv_chunk_size=80,
            )
            * cotangent
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q, k, v, rs, rp)
    grads_ref = jax.grad(
        lambda q_, k_, v_, rs_, rp_: jnp.sum(
            _dense_relative_bias_reference(
                q_,
                k_,
                v_,
                rs_,
                rp_,
                q_segment_ids=seg_a,
                kv_segment_ids=seg_a,
                q_positions=pos_a,
                kv_positions=pos_a,
                causal=True,
            )
            * cotangent
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q, k, v, rs, rp)

    for name, gx, gr in zip(("dQ", "dK", "dV", "d_rel_states", "d_rel_proj"), grads_xla, grads_ref, strict=True):
        np.testing.assert_allclose(np.asarray(gx), np.asarray(gr), rtol=2e-4, atol=2e-4, err_msg=name)
