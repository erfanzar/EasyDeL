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

"""TileLang parity tests for ragged_gated_delta_rule."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import kernel_registry
from ejkernel.modules.operations.ragged_gated_delta_rule import RaggedGatedDeltaRule, ragged_gated_delta_rule
from ejkernel.ops.core import Invocation

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _randn,
    _tl,
    _xla,
)


def _make_inputs(
    seed: int,
    num_tokens: int,
    num_heads: int,
    dq: int,
    dv: int,
    num_slots: int,
    dtype,
    use_decay: bool = True,
    use_qk_l2norm: bool = True,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    # When L2 norm is off, keep E[||k||^2] < 1 so the delta-rule transition (I - beta k k^T) stays contractive.
    qk_scale = 0.4 if use_qk_l2norm else (0.75 / math.sqrt(dq))
    q = (jax.random.normal(k1, (num_tokens, num_heads, dq)) * qk_scale).astype(dtype)
    k = (jax.random.normal(k2, (num_tokens, num_heads, dq)) * qk_scale).astype(dtype)
    v = (jax.random.normal(k3, (num_tokens, num_heads, dv)) * 0.4).astype(dtype)
    beta = (jax.random.uniform(k4, (num_tokens, num_heads)) * 0.6 + 0.05).astype(dtype)
    decay = (jax.random.normal(k5, (num_tokens, num_heads)) * 0.08 - 0.35).astype(dtype) if use_decay else None
    state = (jax.random.normal(k6, (num_slots, num_heads, dq, dv)) * 0.15).astype(jnp.float32)
    return q, k, v, beta, decay, state


def _fwd_tol(dtype) -> float:
    dt = jnp.dtype(dtype)
    if dt == jnp.float32:
        # Platform.XLA prefill internally casts operands to compute_dtype=bfloat16,
        # introducing ~2e-3 quantization noise relative to exact IEEE-FP32 TileLang.
        return 5e-3
    if dt == jnp.bfloat16:
        return 3.5e-2
    return _FP16_FWD_TOL


def test_ragged_gated_delta_rule_decode():
    """Decode-only fast path: 1 token per request."""
    num_requests = 4
    H, Dq, Dv = 4, 32, 32
    NS = 8
    key = jax.random.PRNGKey(_SEED)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = (jax.random.normal(k1, (num_requests, H, Dq)) * 0.5).astype(jnp.float16)
    k = (jax.random.normal(k2, (num_requests, H, Dq)) * 0.5).astype(jnp.float16)
    v = (jax.random.normal(k3, (num_requests, H, Dv)) * 0.5).astype(jnp.float16)
    beta = (jax.random.uniform(k4, (num_requests, H)) * 0.9 + 0.05).astype(jnp.float16)
    decay = (jax.random.normal(k5, (num_requests, H)) * 0.1 - 1.0).astype(jnp.float16)
    state = (jax.random.normal(k6, (NS, H, Dq, Dv)) * 0.2).astype(jnp.float32)
    qsl = jnp.arange(num_requests + 1, dtype=jnp.int32)
    si = jnp.arange(num_requests, dtype=jnp.int32)
    o_tl, sf_tl = _tl("ragged_gated_delta_rule")(
        q,
        k,
        v,
        beta,
        decay,
        state,
        qsl,
        si,
        use_qk_l2norm=True,
    )
    o_x, sf_x = _xla("ragged_gated_delta_rule")(
        q,
        k,
        v,
        beta,
        decay,
        state,
        qsl,
        si,
        use_qk_l2norm=True,
    )
    assert _max_abs(o_tl, o_x) < _FP16_FWD_TOL
    assert _max_abs(sf_tl, sf_x) < _FP16_FWD_TOL


def test_ragged_gated_delta_rule_decode_large_batch():
    """Pure decode batch with ``NT == NR >= 16`` routes all q_len=1 requests cleanly through the direct path."""
    NR = 32
    H, Dq, Dv, NS = 4, 128, 128, 40
    q, k, v, beta, decay, state = _make_inputs(_SEED + 101, NR, H, Dq, Dv, NS, jnp.bfloat16, use_decay=True)
    qsl = jnp.arange(NR + 1, dtype=jnp.int32)
    si = jnp.arange(NR, dtype=jnp.int32) + 3
    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=64, use_qk_l2norm=True))(q, k, v, beta, decay, state, qsl, si)
    o_x, sf_x = jax.jit(lambda *a: xla(*a, chunk_size=64, use_qk_l2norm=True))(q, k, v, beta, decay, state, qsl, si)
    tol = _fwd_tol(jnp.bfloat16)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol


@pytest.mark.parametrize("seq_len", [64, 256, 512])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_ragged_gated_delta_rule_pure_prefill_wy(seq_len, dtype, use_qk_l2norm):
    """Pure prefill (L=64, 256, 512) matches Platform.XLA on both output and final state."""
    num_seqs = 2 if seq_len <= 256 else 1
    NT = num_seqs * seq_len
    H, Dq, Dv, NS = 4, 64, 64, 6
    q, k, v, beta, decay, state = _make_inputs(
        _SEED + seq_len + (17 if use_qk_l2norm else 0),
        NT,
        H,
        Dq,
        Dv,
        NS,
        dtype,
        use_decay=True,
        use_qk_l2norm=use_qk_l2norm,
    )
    qsl = jnp.array([i * seq_len for i in range(num_seqs + 1)], dtype=jnp.int32)
    si = jnp.array([3, 1][:num_seqs], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm))(
        q, k, v, beta, decay, state, qsl, si
    )
    o_x, sf_x = jax.jit(lambda *a: xla(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm))(
        q, k, v, beta, decay, state, qsl, si
    )
    tol = _fwd_tol(dtype)
    assert o_tl.dtype == dtype and sf_tl.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl))
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol

    if dtype == jnp.float32:
        # Verify TileLang float32 strictly matches exact IEEE-FP32 recurrence (1e-4).
        from ejkernel.kernels._xla.ragged_gated_delta_rule._xla_impl_fwd import _ragged_gdr_chunked_prefill

        sf_f32, o_f32 = jax.jit(
            lambda *a: _ragged_gdr_chunked_prefill(
                *a, chunk_size=64, use_qk_l2norm=use_qk_l2norm, compute_dtype=jnp.float32
            )
        )(q, k, v, beta, decay, state, qsl, si)
        assert _max_abs(o_tl, o_f32) < 1e-4
        assert _max_abs(sf_tl, sf_f32) < 1e-4


@pytest.mark.parametrize("seq_len", [17, 73, 129])
@pytest.mark.parametrize("chunk_size", [32, 64])
@pytest.mark.parametrize("use_decay", [True, False])
def test_ragged_gated_delta_rule_partial_chunks(seq_len, chunk_size, use_decay):
    """Partial last chunks (L=17, 73, 129) with decay on/off match Platform.XLA."""
    H, Dq, Dv, NS = 4, 128, 128, 4
    q, k, v, beta, decay, state = _make_inputs(
        _SEED + 300 + seq_len + chunk_size,
        seq_len,
        H,
        Dq,
        Dv,
        NS,
        jnp.bfloat16,
        use_decay=use_decay,
    )
    qsl = jnp.array([0, seq_len], dtype=jnp.int32)
    si = jnp.array([2], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=chunk_size, use_qk_l2norm=True))(
        q, k, v, beta, decay, state, qsl, si
    )
    o_x, sf_x = jax.jit(lambda *a: xla(*a, chunk_size=chunk_size, use_qk_l2norm=True))(
        q, k, v, beta, decay, state, qsl, si
    )
    tol = _fwd_tol(jnp.bfloat16)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    # Untouched state slots must remain bit-exact.
    assert jnp.array_equal(sf_tl[0], state[0])
    assert jnp.array_equal(sf_tl[1], state[1])
    assert jnp.array_equal(sf_tl[3], state[3])


@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_ragged_gated_delta_rule_mixed_prefill_and_decode(use_qk_l2norm, dtype):
    """Mixed chunked-prefill + decode batch (q_len in {1, 5, 17, 64, 73, 130}) matches Platform.XLA."""
    lens = [1, 73, 1, 17, 5, 130, 1, 64]
    NT = sum(lens)
    H, Dq, Dv, NS = 4, 128, 128, 12
    q, k, v, beta, decay, state = _make_inputs(
        _SEED + 600 + (31 if use_qk_l2norm else 0),
        NT,
        H,
        Dq,
        Dv,
        NS,
        dtype,
        use_decay=True,
        use_qk_l2norm=use_qk_l2norm,
    )
    offsets = [0]
    for ln in lens:
        offsets.append(offsets[-1] + ln)
    qsl = jnp.array(offsets, dtype=jnp.int32)
    si = jnp.array([10, 2, 7, 0, 5, 11, 3, 8], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm))(
        q, k, v, beta, decay, state, qsl, si
    )
    o_x, sf_x = jax.jit(lambda *a: xla(*a, chunk_size=64, use_qk_l2norm=use_qk_l2norm))(
        q, k, v, beta, decay, state, qsl, si
    )
    tol = _fwd_tol(dtype)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    # Unused pool slots (1, 4, 6, 9) stay bit-exact.
    for unused in (1, 4, 6, 9):
        assert jnp.array_equal(sf_tl[unused], state[unused])


def test_ragged_gated_delta_rule_padding_slots_and_negative_indices():
    """Empty slots (q_len=0), negative state_indices, and trailing padding stay safe and match XLA on live rows."""
    H, Dq, Dv, NS = 4, 64, 64, 8
    live_lens = [1, 73, 64]
    neg_short_len = 2
    neg_long_len = 20
    pad_tail = 12
    NT = sum(live_lens) + neg_short_len + neg_long_len + pad_tail

    q, k, v, beta, decay, state = _make_inputs(_SEED + 900, NT, H, Dq, Dv, NS, jnp.bfloat16, use_decay=True)
    # Requests:
    #   r0: empty row aliasing live slot 2 (must be ignored)
    #   r1: live decode (q_len=1, slot=2)
    #   r2: empty row with negative slot -1 (must be ignored)
    #   r3: live partial prefill (q_len=73, slot=5)
    #   r4: invalid-slot short padding request (q_len=2, slot=-1 -> starts from 0, no state writeback)
    #   r5: live full prefill (q_len=64, slot=1)
    #   r6: invalid-slot long WY request (q_len=20, slot=-1 -> starts from 0, no state writeback)
    #   r7: trailing empty slot (q_len=0, slot=0 -> must leave slot 0 untouched)
    # Plus `pad_tail` unowned trailing tokens after qsl[-1].
    req_lens = [0, 1, 0, 73, neg_short_len, 64, neg_long_len, 0]
    offsets = [0]
    for ln in req_lens:
        offsets.append(offsets[-1] + ln)
    qsl = jnp.array(offsets, dtype=jnp.int32)
    si = jnp.array([2, 2, -1, 5, -1, 1, -1, 0], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=64, use_qk_l2norm=True))(q, k, v, beta, decay, state, qsl, si)

    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl))
    # Unowned trailing padding tokens must be exact zeros.
    valid_end = offsets[-1]
    assert jnp.all(o_tl[valid_end:] == 0)

    # Untouched state slots (including slot 0 and slot NS-1 which negative indexing would corrupt if unchecked).
    for unused in (0, 3, 4, 6, 7):
        assert jnp.array_equal(sf_tl[unused], state[unused])

    # Compare each live request independently against Platform.XLA.
    tol = _fwd_tol(jnp.bfloat16)
    for req_idx, slot_idx in ((1, 2), (3, 5), (5, 1)):
        s0, s1 = offsets[req_idx], offsets[req_idx + 1]
        o_ref, sf_ref = xla(
            q[s0:s1],
            k[s0:s1],
            v[s0:s1],
            beta[s0:s1],
            decay[s0:s1],
            state,
            jnp.array([0, s1 - s0], dtype=jnp.int32),
            jnp.array([slot_idx], dtype=jnp.int32),
            chunk_size=64,
            use_qk_l2norm=True,
        )
        assert _max_abs(o_tl[s0:s1], o_ref) < tol
        assert _max_abs(sf_tl[slot_idx], sf_ref[slot_idx]) < tol


def test_ragged_gated_delta_rule_strong_decay_clamping():
    """Large negative log-decay across long chunks remains finite and matches Platform.XLA."""
    NT, H, Dq, Dv, NS = 140, 4, 64, 64, 4
    q, k, v, beta, _decay, state = _make_inputs(_SEED + 950, NT, H, Dq, Dv, NS, jnp.bfloat16, use_decay=False)
    decay = jnp.full((NT, H), -6.0, dtype=jnp.bfloat16)
    qsl = jnp.array([0, 140], dtype=jnp.int32)
    si = jnp.array([1], dtype=jnp.int32)
    tl, xla = _tl("ragged_gated_delta_rule"), _xla("ragged_gated_delta_rule")
    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=64, use_qk_l2norm=True))(q, k, v, beta, decay, state, qsl, si)
    o_x, sf_x = jax.jit(lambda *a: xla(*a, chunk_size=64, use_qk_l2norm=True))(q, k, v, beta, decay, state, qsl, si)
    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl))
    tol = _fwd_tol(jnp.bfloat16)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol


def test_ragged_gated_delta_rule_decode_bwd():
    num_requests = 3
    H, Dq, Dv = 2, 16, 16
    NS = 5
    key = jax.random.PRNGKey(_SEED + 36)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (num_requests, H, Dq), scale=0.35)
    k = _randn(k2, (num_requests, H, Dq), scale=0.35)
    v = _randn(k3, (num_requests, H, Dv), scale=0.35)
    beta = (jax.random.uniform(k4, (num_requests, H)) * 0.7 + 0.1).astype(jnp.float16)
    decay = (jax.random.normal(k5, (num_requests, H)) * 0.05 - 0.5).astype(jnp.float16)
    state = (jax.random.normal(k6, (NS, H, Dq, Dv)) * 0.1).astype(jnp.float32)
    qsl = jnp.arange(num_requests + 1, dtype=jnp.int32)
    si = jnp.array([2, 0, 4], dtype=jnp.int32)
    tl = _tl("ragged_gated_delta_rule")
    xla = _xla("ragged_gated_delta_rule")

    def loss(fn, q_, k_, v_, beta_, decay_, state_):
        out, state_f = fn(q_, k_, v_, beta_, decay_, state_, qsl, si, use_qk_l2norm=True)
        return jnp.sum(out.astype(jnp.float32)) + 0.25 * jnp.sum(state_f.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, k, v, beta, decay, state)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, k, v, beta, decay, state)
    for a, b, name in zip(g_tl, g_x, "q k v beta decay state".split(), strict=True):
        assert _max_abs(a, b) < 6e-2, f"ragged GDR grad d{name} diff too large"


def test_ragged_gated_delta_rule_prefill_bwd():
    NT, H, Dq, Dv = 5, 2, 8, 8
    NS = 4
    key = jax.random.PRNGKey(_SEED + 43)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    q = _randn(k1, (NT, H, Dq), scale=0.25)
    k = _randn(k2, (NT, H, Dq), scale=0.25)
    v = _randn(k3, (NT, H, Dv), scale=0.25)
    beta = (jax.random.uniform(k4, (NT, H)) * 0.7 + 0.1).astype(jnp.float16)
    decay = (jax.random.normal(k5, (NT, H)) * 0.05 - 0.5).astype(jnp.float16)
    state = (jax.random.normal(k6, (NS, H, Dq, Dv)) * 0.1).astype(jnp.float32)
    qsl = jnp.array([0, 2, 5], dtype=jnp.int32)
    si = jnp.array([1, 3], dtype=jnp.int32)
    tl = _tl("ragged_gated_delta_rule")
    xla = _xla("ragged_gated_delta_rule")

    def loss(fn, q_, k_, v_, beta_, decay_, state_):
        out, state_f = fn(q_, k_, v_, beta_, decay_, state_, qsl, si, use_qk_l2norm=True)
        return jnp.sum(out.astype(jnp.float32)) + 0.25 * jnp.sum(state_f.astype(jnp.float32))

    g_tl = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(tl, q, k, v, beta, decay, state)
    g_x = jax.grad(loss, argnums=(1, 2, 3, 4, 5, 6))(xla, q, k, v, beta, decay, state)
    for a, b, name in zip(g_tl, g_x, "q k v beta decay state".split(), strict=True):
        assert _max_abs(a, b) < 6e-2, f"ragged prefill GDR grad d{name} diff too large"


def test_ragged_gated_delta_rule_fp32_wy_and_small_decay_prefill_to_decode():
    """Regression: FP32 WY intermediates + 3-term split TC + FP32 beta/decay eliminate BF16 compounding.

    Exercises Qwen3-Next head geometry (H=32, Dq=128, Dv=128, B=2, L=64,
    chunk_size=16) with correlated keys and small negative FP32 log-decay
    (~ -1e-3, which rounds coarsely in bf16) across prefill followed by 1-step
    decode, comparing strictly against the exact FP32 XLA recurrence.
    """
    from ejkernel.kernels._xla.ragged_gated_delta_rule._xla_impl_fwd import (
        _ragged_gdr_chunked_prefill,
        _ragged_gdr_decode_only,
    )

    B, L, H, Dq, Dv, NS = 2, 64, 32, 128, 128, 4
    NT = B * L
    key = jax.random.PRNGKey(_SEED + 1401)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)

    # Correlated keys amplify alternating-sign entries in T = (I + A)^{-1},
    # exposing BF16 truncation of T/W/U/PrevH/V_new immediately.
    base_dir = jax.random.normal(k1, (1, H, Dq)) * 0.6
    q = (base_dir + jax.random.normal(k2, (NT, H, Dq)) * 0.25).astype(jnp.bfloat16)
    k = (base_dir + jax.random.normal(k3, (NT, H, Dq)) * 0.25).astype(jnp.bfloat16)
    v = (jax.random.normal(k4, (NT, H, Dv)) * 0.5).astype(jnp.bfloat16)
    beta = (jax.random.uniform(k5, (NT, H)) * 0.6 + 0.35).astype(jnp.float32)
    decay = -(jax.random.uniform(k6, (NT, H)) * 2e-3 + 5e-4).astype(jnp.float32)
    state0 = (jax.random.normal(k7, (NS, H, Dq, Dv)) * 0.1).astype(jnp.float32)

    qsl_prefill = jnp.array([0, L, 2 * L], dtype=jnp.int32)
    si = jnp.array([0, 2], dtype=jnp.int32)
    tl = _tl("ragged_gated_delta_rule")

    o_tl, sf_tl = jax.jit(lambda *a: tl(*a, chunk_size=16, use_qk_l2norm=True))(
        q, k, v, beta, decay, state0, qsl_prefill, si
    )
    sf_ref, o_ref = jax.jit(
        lambda *a: _ragged_gdr_chunked_prefill(*a, chunk_size=16, use_qk_l2norm=True, compute_dtype=jnp.float32)
    )(q, k, v, beta, decay, state0, qsl_prefill, si)

    assert _max_abs(o_tl, o_ref) < 8e-3
    assert _max_abs(sf_tl, sf_ref) < 5e-3

    # Chained 1-step decode reading the prefill state pool: verifies both
    # prefill state integrity and FP32 beta/decay retention in rgdr_short_direct.
    q_dec = q[:B]
    k_dec = k[:B]
    v_dec = v[:B]
    beta_dec = beta[:B]
    decay_dec = decay[:B]
    qsl_dec = jnp.arange(B + 1, dtype=jnp.int32)

    od_tl, sfd_tl = jax.jit(lambda *a: tl(*a, chunk_size=16, use_qk_l2norm=True))(
        q_dec, k_dec, v_dec, beta_dec, decay_dec, sf_tl, qsl_dec, si
    )
    sfd_ref, od_ref = jax.jit(lambda *a: _ragged_gdr_decode_only(*a, use_qk_l2norm=True))(
        q_dec, k_dec, v_dec, beta_dec, decay_dec, sf_ref, qsl_dec, si
    )
    assert _max_abs(od_tl, od_ref) < 8e-3
    assert _max_abs(sfd_tl, sfd_ref) < 5e-3


def test_ragged_gated_delta_rule_registry_and_gpu_auto_dispatch():
    """Verify signature parity and GPU default dispatch to TileLang for ragged_gated_delta_rule."""
    assert kernel_registry.validate_signatures("ragged_gated_delta_rule")
    tl_impl = _tl("ragged_gated_delta_rule")
    xla_impl = _xla("ragged_gated_delta_rule")
    assert tl_impl is not xla_impl

    q, k, v, beta, decay, state = _make_inputs(_SEED + 1700, 4, 4, 64, 64, 6, jnp.bfloat16, use_decay=True)
    qsl = jnp.arange(5, dtype=jnp.int32)
    si = jnp.arange(4, dtype=jnp.int32)
    op = RaggedGatedDeltaRule()
    inv = Invocation(
        op_id="ragged_gated_delta_rule",
        args=(q, k, v, beta, decay, state, qsl, si),
        kwargs={"chunk_size": 64},
    )
    gpu_cfg = op.heuristic_cfg_gpu(inv)
    assert gpu_cfg.platform == "tilelang"
    assert gpu_cfg.backend == "gpu"
    assert op.get_impl(gpu_cfg) is tl_impl

    o_auto, sf_auto = ragged_gated_delta_rule(q, k, v, beta, decay, state, qsl, si, platform="auto")
    o_ref, sf_ref = xla_impl(q, k, v, beta, decay, state, qsl, si)
    tol = _fwd_tol(jnp.bfloat16)
    assert _max_abs(o_auto, o_ref) < tol
    assert _max_abs(sf_auto, sf_ref) < tol
