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

"""TileLang parity tests for deepseek_attn."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from ._helpers import (
    _SEED,
    _deepseek_inputs,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


@pytest.mark.parametrize("index_topk", [64, 16])
def test_deepseek_attn_parity(index_topk):
    """DeepSeek Sparse Attention - native indexer + sparse MLA / dense fast path."""
    q, kv, w_kc, w_vc, qi, ki, iw = _deepseek_inputs()
    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")
    o_tl = tl(q, kv, w_kc, w_vc, qi, ki, iw, index_topk=index_topk, causal=True)
    o_x = xla(q, kv, w_kc, w_vc, qi, ki, iw, index_topk=index_topk, causal=True)
    assert _max_abs(o_tl, o_x) < 2e-2


def test_deepseek_attn_bwd():
    """DSA backward - dquery / dkey_value / dw_kc / dw_vc match XLA."""
    q, kv, w_kc, w_vc, qi, ki, iw = _deepseek_inputs()
    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")

    def f_tl(*a):
        return jnp.sum(tl(*a, qi, ki, iw, index_topk=16, causal=True).astype(jnp.float32))

    def f_x(*a):
        return jnp.sum(xla(*a, qi, ki, iw, index_topk=16, causal=True).astype(jnp.float32))

    g_tl = jax.grad(f_tl, argnums=(0, 1, 2, 3))(q, kv, w_kc, w_vc)
    g_x = jax.grad(f_x, argnums=(0, 1, 2, 3))(q, kv, w_kc, w_vc)
    for a, b, nm in zip(g_tl, g_x, "query key_value w_kc w_vc".split(), strict=True):
        assert _max_abs(a, b) < 3e-2, f"grad d{nm} diff too large"


def test_deepseek_attn_rope_vdim_bwd():
    B, S, Hq, Hkv, D, R, DV, L, Hi, Di = 1, 32, 2, 1, 16, 16, 24, 32, 2, 16
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 19), 10)
    q = _randn(ks[0], (B, S, Hq, D))
    kv = _randn(ks[1], (B, S, L))
    w_kc = _randn(ks[2], (L, Hkv, D))
    w_vc = _randn(ks[3], (L, Hkv, DV))
    qi = _randn(ks[4], (B, S, Hi, Di))
    ki = _randn(ks[5], (B, S, Di))
    iw = _randn(ks[6], (B, S, Hi), scale=0.5)
    b_q = _randn(ks[7], (B, S, R))
    b_k = _randn(ks[8], (B, S, R))
    kwargs = {"index_topk": 12, "softmax_scale": 1.0 / math.sqrt(D + R), "causal": True}

    out_tl = _tl("deepseek_attn")(q, kv, w_kc, w_vc, qi, ki, iw, b_q=b_q, b_k=b_k, **kwargs)
    out_x = _xla("deepseek_attn")(q, kv, w_kc, w_vc, qi, ki, iw, b_q=b_q, b_k=b_k, **kwargs)
    assert _max_abs(out_tl, out_x) < 7e-2

    def loss(fn, q_, kv_, wkc_, wvc_, bq_, bk_):
        out = fn(q_, kv_, wkc_, wvc_, qi, ki, iw, b_q=bq_, b_k=bk_, **kwargs).astype(jnp.float32)
        return jnp.sum(out * out)

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(_tl("deepseek_attn"), q, kv, w_kc, w_vc, b_q, b_k)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(_xla("deepseek_attn"), q, kv, w_kc, w_vc, b_q, b_k)
    for a, b in zip(g_tl, g_x, strict=True):
        assert _max_abs(a, b) < 9e-2


def test_deepseek_attn_bk_only_rope_and_noncausal_bwd():
    """Verify Mode-1 RoPE (b_q=None, b_k!=None, Q=[q_nope|q_rope]) and causal=False."""
    B, S, Hq, Hkv, D, R, DV, L, Hi, Di = 1, 64, 4, 2, 32, 16, 48, 64, 2, 32
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 23), 9)
    q = _randn(ks[0], (B, S, Hq, D + R))
    kv = _randn(ks[1], (B, S, L))
    w_kc = _randn(ks[2], (L, Hkv, D))
    w_vc = _randn(ks[3], (L, Hkv, DV))
    qi = _randn(ks[4], (B, S, Hi, Di))
    ki = _randn(ks[5], (B, S, Di))
    iw = _randn(ks[6], (B, S, Hi), scale=0.5)
    b_k = _randn(ks[7], (B, S, R))
    kwargs = {"index_topk": 16, "softmax_scale": 1.0 / math.sqrt(D + R), "causal": False}

    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")
    out_tl = tl(q, kv, w_kc, w_vc, qi, ki, iw, b_k=b_k, **kwargs)
    out_x = xla(q, kv, w_kc, w_vc, qi, ki, iw, b_k=b_k, **kwargs)
    assert _max_abs(out_tl, out_x) < 3e-2

    def loss(fn, q_, kv_, wkc_, wvc_, bk_):
        out = fn(q_, kv_, wkc_, wvc_, qi, ki, iw, b_k=bk_, **kwargs).astype(jnp.float32)
        return jnp.sum(out * out)

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(tl, q, kv, w_kc, w_vc, b_k)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5))(xla, q, kv, w_kc, w_vc, b_k)
    for a, b, nm in zip(g_tl, g_x, "query key_value w_kc w_vc b_k".split(), strict=True):
        assert _max_abs(a, b) < 5e-2, f"grad d{nm} diff too large"


@pytest.mark.parametrize(
    ("seq_len", "h_kv", "with_rope"),
    [
        (512, 64, True),  # Absorbed BH=64 MHA with L=512 + RoPE (DeepSeek/GLM-5 regime)
        (512, 1, True),  # Decompressed BH=64 MQA (G=64, D_nope+D_v < L) with RoPE
        (2048, 64, False),  # B300 headline S=2048, H=64, K=128 sparse parity
    ],
)
def test_deepseek_attn_large_sparse_parity_and_grad(seq_len, h_kv, with_rope):
    """Parity + gradient check at production S=512..2048, H=64, K=128 (Absorbed & Decompressed)."""
    B, S, Hq, Hkv = 1, seq_len, 64, h_kv
    D, R, DV, L, Hi, Di, K = 128, 64, 128, 512, 4, 64, 128
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 31 + seq_len + h_kv), 10)
    dtype = jnp.bfloat16
    q = _randn(ks[0], (B, S, Hq, D + R if with_rope else D), dtype=dtype, scale=0.05)
    kv = _randn(ks[1], (B, S, L), dtype=dtype, scale=0.05)
    w_kc = _randn(ks[2], (L, Hkv, D), dtype=dtype, scale=0.05)
    w_vc = _randn(ks[3], (L, Hkv, DV), dtype=dtype, scale=0.05)
    qi = _randn(ks[4], (B, S, Hi, Di), dtype=dtype, scale=0.1)
    ki = _randn(ks[5], (B, S, Di), dtype=dtype, scale=0.1)
    iw = _randn(ks[6], (B, S, Hi), dtype=dtype, scale=0.5)
    b_k = _randn(ks[7], (B, S, R), dtype=dtype, scale=0.05) if with_rope else None
    kwargs = {
        "index_topk": K,
        "softmax_scale": 1.0 / math.sqrt(D + (R if with_rope else 0)),
        "causal": True,
    }

    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")
    out_tl = jax.jit(lambda *a: tl(*a, b_k=b_k, **kwargs))(q, kv, w_kc, w_vc, qi, ki, iw)
    out_x = jax.jit(lambda *a: xla(*a, b_k=b_k, **kwargs))(q, kv, w_kc, w_vc, qi, ki, iw)
    assert _max_abs(out_tl, out_x) < 3e-2

    if seq_len <= 512:

        def loss(fn, q_, kv_, wkc_, wvc_, bk_):
            out = fn(q_, kv_, wkc_, wvc_, qi, ki, iw, b_k=bk_, **kwargs).astype(jnp.float32)
            return jnp.sum(out) * 1e-3

        if with_rope:
            g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3, 4, 5)), static_argnums=(0,))(tl, q, kv, w_kc, w_vc, b_k)
            g_x = jax.jit(jax.grad(loss, argnums=(1, 2, 3, 4, 5)), static_argnums=(0,))(xla, q, kv, w_kc, w_vc, b_k)
            names = ("query", "key_value", "w_kc", "w_vc", "b_k")
        else:
            g_tl = jax.jit(jax.grad(loss, argnums=(1, 2, 3, 4)), static_argnums=(0,))(tl, q, kv, w_kc, w_vc, None)
            g_x = jax.jit(jax.grad(loss, argnums=(1, 2, 3, 4)), static_argnums=(0,))(xla, q, kv, w_kc, w_vc, None)
            names = ("query", "key_value", "w_kc", "w_vc")
        for a, b, nm in zip(g_tl, g_x, names, strict=True):
            assert _max_abs(a, b) < 5e-2, f"large sparse grad d{nm} diff too large"


def _dsa_decode_reference(
    q,
    kv,
    w_kc,
    w_vc,
    qi,
    ki,
    iw,
    *,
    index_topk: int,
    softmax_scale: float,
    index_softmax_scale: float,
    b_q=None,
    b_k=None,
    causal: bool = True,
):
    """Independent FP32 JAX reference for DeepSeek Sparse Attention supporting ``Q <= KV``."""
    _b, q_len, h_q, _ = q.shape
    kv_len = kv.shape[1]
    h_kv, d_nope = w_kc.shape[1], w_kc.shape[2]
    g = h_q // h_kv
    q_offset = kv_len - q_len

    raw_idx = jnp.einsum("bthd,bsd->bths", qi.astype(jnp.float32), ki.astype(jnp.float32)) * index_softmax_scale
    idx_score = jnp.einsum("bths,bth->bts", jax.nn.relu(raw_idx), iw.astype(jnp.float32))
    q_pos = jnp.arange(q_len, dtype=jnp.int32)[None, :, None] + q_offset
    k_pos = jnp.arange(kv_len, dtype=jnp.int32)[None, None, :]
    if causal:
        idx_score = jnp.where(k_pos > q_pos, -jnp.inf, idx_score)

    k_sel = min(int(index_topk), kv_len)
    _, topk_idx = jax.lax.top_k(idx_score, k_sel)
    # Match exact boolean selected mask including forced self-attention at q_pos.
    sel_mask = jnp.any(k_pos[:, :, :, None] == topk_idx[:, :, None, :], axis=-1)
    if causal:
        sel_mask = (sel_mask | (k_pos == q_pos)) & (k_pos <= q_pos)
    else:
        sel_mask = sel_mask | (k_pos == q_pos)
    sel_mask = jax.lax.stop_gradient(sel_mask)

    k_nope = jnp.einsum("bsl,lhd->bshd", kv.astype(jnp.float32), w_kc.astype(jnp.float32))
    v = jnp.einsum("bsl,lhd->bshd", kv.astype(jnp.float32), w_vc.astype(jnp.float32))
    k_nope_exp = jnp.repeat(k_nope, g, axis=2)
    v_exp = jnp.repeat(v, g, axis=2)

    if b_q is not None and b_k is not None:
        s_nope = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_nope_exp)
        s_rope = jnp.einsum("bqr,bkr->bqk", b_q.astype(jnp.float32), b_k.astype(jnp.float32))
        logits = (s_nope + s_rope[:, None, :, :]) * softmax_scale
    elif b_k is not None:
        s_nope = jnp.einsum("bqhd,bkhd->bhqk", q[..., :d_nope].astype(jnp.float32), k_nope_exp)
        s_rope = jnp.einsum("bqhr,bkr->bhqk", q[..., d_nope:].astype(jnp.float32), b_k.astype(jnp.float32))
        logits = (s_nope + s_rope) * softmax_scale
    else:
        logits = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_nope_exp) * softmax_scale

    logits = jnp.where(sel_mask[:, None, :, :], logits, -1.0e30)
    probs = jax.nn.softmax(logits, axis=-1)
    probs = jnp.where(sel_mask[:, None, :, :], probs, 0.0)
    out = jnp.einsum("bhqk,bkhd->bqhd", probs, v_exp)
    return out.astype(q.dtype)


@pytest.mark.parametrize(
    ("q_len", "kv_len", "h_kv", "index_topk", "rope_mode", "v_dim", "causal"),
    [
        (1, 512, 64, 256, 1, 128, True),  # Absorbed single-query decode + Mode-1 RoPE
        (16, 1024, 64, 512, 1, 128, True),  # Absorbed Q=16 decode + Mode-1 RoPE
        (4, 512, 1, 256, 2, 192, False),  # Decompressed MQA decode (v_dim!=d_nope) + Mode-2 RoPE + non-causal
        (64, 256, 64, 128, 0, 128, True),  # Split-K Q=64 boundary without RoPE
    ],
)
def test_deepseek_attn_splitk_decode_and_grad(q_len, kv_len, h_kv, index_topk, rope_mode, v_dim, causal):
    """Verify Blackwell Split-K decode (Q <= 64, topk >= 128) forward + custom_vjp grad parity."""
    from ejkernel.kernels._tilelang.deepseek_attn._impl import _select_splitk_schedule

    B, Hq, D, R, L, Hi, Di = 1, 64, 128, 64, 512, 4, 64
    num_splits, _, _, _ = _select_splitk_schedule(
        B,
        q_len,
        1 if h_kv == 64 else h_kv,
        Hq if h_kv == 64 else (Hq // h_kv),
        min(index_topk + 1, kv_len),
        64,
        64,
        128,
        is_fp32=False,
    )
    assert num_splits > 1, f"expected Split-K active for q_len={q_len}, topk={index_topk}, got splits={num_splits}"

    ks = jax.random.split(jax.random.PRNGKey(_SEED + 71 + q_len + h_kv + rope_mode), 10)
    dtype = jnp.bfloat16
    q_dim = D + R if rope_mode == 1 else D
    q = _randn(ks[0], (B, q_len, Hq, q_dim), dtype=dtype, scale=0.05)
    kv = _randn(ks[1], (B, kv_len, L), dtype=dtype, scale=0.05)
    w_kc = _randn(ks[2], (L, h_kv, D), dtype=dtype, scale=0.05)
    w_vc = _randn(ks[3], (L, h_kv, v_dim), dtype=dtype, scale=0.05)
    qi = _randn(ks[4], (B, q_len, Hi, Di), dtype=dtype, scale=0.1)
    ki = _randn(ks[5], (B, kv_len, Di), dtype=dtype, scale=0.1)
    iw = _randn(ks[6], (B, q_len, Hi), dtype=dtype, scale=0.5)
    b_q = _randn(ks[7], (B, q_len, R), dtype=dtype, scale=0.05) if rope_mode == 2 else None
    b_k = _randn(ks[8], (B, kv_len, R), dtype=dtype, scale=0.05) if rope_mode != 0 else None
    scale = 1.0 / math.sqrt(D + (R if rope_mode != 0 else 0))
    idx_scale = 1.0 / math.sqrt(Di)

    tl = _tl("deepseek_attn")
    out_tl = jax.jit(
        lambda *a: tl(
            *a,
            b_q=b_q,
            b_k=b_k,
            index_topk=index_topk,
            softmax_scale=scale,
            index_softmax_scale=idx_scale,
            causal=causal,
        )
    )(q, kv, w_kc, w_vc, qi, ki, iw)
    out_ref = _dsa_decode_reference(
        q,
        kv,
        w_kc,
        w_vc,
        qi,
        ki,
        iw,
        index_topk=index_topk,
        softmax_scale=scale,
        index_softmax_scale=idx_scale,
        b_q=b_q,
        b_k=b_k,
        causal=causal,
    )
    assert out_tl.shape == (B, q_len, Hq, v_dim)
    assert _max_abs(out_tl, out_ref) < 3e-2

    def loss_tl(q_, kv_, wkc_, wvc_, bq_, bk_):
        o = tl(
            q_,
            kv_,
            wkc_,
            wvc_,
            qi,
            ki,
            iw,
            b_q=bq_,
            b_k=bk_,
            index_topk=index_topk,
            softmax_scale=scale,
            index_softmax_scale=idx_scale,
            causal=causal,
        ).astype(jnp.float32)
        return jnp.sum(o * o) * 1e-2

    def loss_ref(q_, kv_, wkc_, wvc_, bq_, bk_):
        o = _dsa_decode_reference(
            q_,
            kv_,
            wkc_,
            wvc_,
            qi,
            ki,
            iw,
            index_topk=index_topk,
            softmax_scale=scale,
            index_softmax_scale=idx_scale,
            b_q=bq_,
            b_k=bk_,
            causal=causal,
        ).astype(jnp.float32)
        return jnp.sum(o * o) * 1e-2

    if rope_mode == 2:
        argnums = (0, 1, 2, 3, 4, 5)
        names = ("query", "key_value", "w_kc", "w_vc", "b_q", "b_k")
    elif rope_mode == 1:
        argnums = (0, 1, 2, 3, 5)
        names = ("query", "key_value", "w_kc", "w_vc", "b_k")
    else:
        argnums = (0, 1, 2, 3)
        names = ("query", "key_value", "w_kc", "w_vc")

    g_tl = jax.jit(jax.grad(loss_tl, argnums=argnums))(q, kv, w_kc, w_vc, b_q, b_k)
    g_ref = jax.grad(loss_ref, argnums=argnums)(q, kv, w_kc, w_vc, b_q, b_k)
    for a, b, nm in zip(g_tl, g_ref, names, strict=True):
        assert _max_abs(a, b) < 5e-2, f"split-k decode grad d{nm} diff too large"


def test_deepseek_attn_splitk_q_eq_kv_vs_xla():
    """Verify Split-K fwd + grad directly against XLA when Q == KV < 148 and K >= 128."""
    B, S, Hq, Hkv, D, L, Hi, Di, K = 1, 140, 32, 32, 64, 128, 2, 32, 128
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 91), 8)
    dtype = jnp.bfloat16
    q = _randn(ks[0], (B, S, Hq, D), dtype=dtype, scale=0.05)
    kv = _randn(ks[1], (B, S, L), dtype=dtype, scale=0.05)
    w_kc = _randn(ks[2], (L, Hkv, D), dtype=dtype, scale=0.05)
    w_vc = _randn(ks[3], (L, Hkv, D), dtype=dtype, scale=0.05)
    qi = _randn(ks[4], (B, S, Hi, Di), dtype=dtype, scale=0.1)
    ki = _randn(ks[5], (B, S, Di), dtype=dtype, scale=0.1)
    iw = _randn(ks[6], (B, S, Hi), dtype=dtype, scale=0.5)
    kwargs = {"index_topk": K, "causal": True}

    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")
    out_tl = tl(q, kv, w_kc, w_vc, qi, ki, iw, **kwargs)
    out_x = xla(q, kv, w_kc, w_vc, qi, ki, iw, **kwargs)
    assert _max_abs(out_tl, out_x) < 3e-2

    def loss(fn, q_, kv_, wkc_, wvc_):
        o = fn(q_, kv_, wkc_, wvc_, qi, ki, iw, **kwargs).astype(jnp.float32)
        return jnp.sum(o * o) * 1e-2

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4))(tl, q, kv, w_kc, w_vc)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4))(xla, q, kv, w_kc, w_vc)
    for a, b, nm in zip(g_tl, g_x, "query key_value w_kc w_vc".split(), strict=True):
        assert _max_abs(a, b) < 5e-2, f"split-k Q==KV grad d{nm} diff too large"


@pytest.mark.parametrize("index_topk", [32, 12])
def test_deepseek_attn_float16_fwd_bwd(index_topk):
    """Verify float16 dense & sparse fwd + bwd compile cleanly on SM100 (no pack_float16x4 bug)."""
    B, S, Hq, Hkv, D, R, DV, L, Hi, Di = 1, 32, 2, 1, 16, 16, 24, 32, 2, 16
    ks = jax.random.split(jax.random.PRNGKey(_SEED + 109 + index_topk), 9)
    q = _randn(ks[0], (B, S, Hq, D), dtype=jnp.float16, scale=0.2)
    kv = _randn(ks[1], (B, S, L), dtype=jnp.float16, scale=0.2)
    w_kc = _randn(ks[2], (L, Hkv, D), dtype=jnp.float16, scale=0.2)
    w_vc = _randn(ks[3], (L, Hkv, DV), dtype=jnp.float16, scale=0.2)
    qi = _randn(ks[4], (B, S, Hi, Di), dtype=jnp.float16, scale=0.2)
    ki = _randn(ks[5], (B, S, Di), dtype=jnp.float16, scale=0.2)
    iw = _randn(ks[6], (B, S, Hi), dtype=jnp.float16, scale=0.5)
    b_q = _randn(ks[7], (B, S, R), dtype=jnp.float16, scale=0.2)
    b_k = _randn(ks[8], (B, S, R), dtype=jnp.float16, scale=0.2)
    kwargs = {"index_topk": index_topk, "softmax_scale": 1.0 / math.sqrt(D + R), "causal": True}

    tl, xla = _tl("deepseek_attn"), _xla("deepseek_attn")
    out_tl = tl(q, kv, w_kc, w_vc, qi, ki, iw, b_q=b_q, b_k=b_k, **kwargs)
    out_x = xla(q, kv, w_kc, w_vc, qi, ki, iw, b_q=b_q, b_k=b_k, **kwargs)
    assert _max_abs(out_tl, out_x) < 5e-2

    def loss(fn, q_, kv_, wkc_, wvc_, bq_, bk_):
        o = fn(q_, kv_, wkc_, wvc_, qi, ki, iw, b_q=bq_, b_k=bk_, **kwargs).astype(jnp.float32)
        return jnp.sum(o * o)

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, kv, w_kc, w_vc, b_q, b_k)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, kv, w_kc, w_vc, b_q, b_k)
    for a, b, nm in zip(g_tl, g_x, "query key_value w_kc w_vc b_q b_k".split(), strict=True):
        assert _max_abs(a, b) < 8e-2, f"float16 grad d{nm} diff too large"


def test_deepseek_attn_public_op_gpu_default():
    """Verify public DeepSeekAttention op selects TileLang automatically on NVIDIA GPU."""
    from ejkernel.modules.operations.deepseek_attn import DeepSeekAttention, DeepSeekAttentionConfig

    op = DeepSeekAttention()
    impl = op.get_impl(DeepSeekAttentionConfig(platform="auto", backend="any"))
    assert impl is _tl("deepseek_attn")
