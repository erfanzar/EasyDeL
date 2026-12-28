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

"""TileLang GPU parity and dispatch tests for ragged_gated_delta_rule_v2."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import kernel_registry
from ejkernel.modules.operations.ragged_gated_delta_rule_v2 import (
    RaggedGatedDeltaRuleV2,
    ragged_gated_delta_rule_v2,
)
from ejkernel.ops.core import Invocation

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _tl,
    _xla,
)


def _make_v2_inputs(
    seed: int,
    num_tokens: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    num_slots: int,
    dtype,
    *,
    state_dtype=jnp.float32,
    use_qk_norm_in_gdn: bool = True,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
    qk_scale = 0.4 if use_qk_norm_in_gdn else (0.7 / math.sqrt(d_k))
    q = (jax.random.normal(k1, (num_tokens, n_kq * d_k)) * qk_scale).astype(dtype)
    k = (jax.random.normal(k2, (num_tokens, n_kq * d_k)) * qk_scale).astype(dtype)
    v = (jax.random.normal(k3, (num_tokens, n_v * d_v)) * 0.4).astype(dtype)
    mixed_qkv = jnp.concatenate([q, k, v], axis=-1).astype(dtype)
    b = (jax.random.normal(k4, (num_tokens, n_v)) * 0.8 - 0.3).astype(dtype)
    a = (jax.random.normal(k5, (num_tokens, n_v)) * 0.5 - 1.5).astype(dtype)
    A_log = (jax.random.normal(k6, (n_v,)) * 0.2 - 0.6).astype(jnp.float32)
    dt_bias = (jax.random.normal(k7, (n_v,)) * 0.2 - 0.5).astype(jnp.float32)
    state = (jax.random.normal(k8, (num_slots, n_v, d_k, d_v)) * 0.15).astype(state_dtype)
    return mixed_qkv, b, a, state, A_log, dt_bias


def _fwd_tol(dtype, state_dtype=jnp.float32) -> float:
    dt = jnp.dtype(dtype)
    sdt = jnp.dtype(state_dtype)
    if dt == jnp.bfloat16 or sdt == jnp.bfloat16:
        return 4.0e-2
    if dt == jnp.float16 or sdt == jnp.float16:
        return max(_FP16_FWD_TOL, 1.5e-2)
    return 1.5e-3


def test_ragged_gated_delta_rule_v2_registry_and_auto_dispatch():
    """Verify signature parity and GPU auto-dispatch to (Platform.TILELANG, Backend.GPU)."""
    assert kernel_registry.validate_signatures("ragged_gated_delta_rule_v2")
    tl_impl = _tl("ragged_gated_delta_rule_v2")
    xla_impl = _xla("ragged_gated_delta_rule_v2")
    assert tl_impl is not xla_impl

    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 1, 4, n_kq=2, n_v=4, d_k=32, d_v=32, num_slots=6, dtype=jnp.bfloat16
    )
    qsl = jnp.arange(5, dtype=jnp.int32)
    si = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    dist = jnp.array([4, 4, 4], dtype=jnp.int32)

    op = RaggedGatedDeltaRuleV2()
    inv = Invocation(
        op_id="ragged_gated_delta_rule_v2",
        args=(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist),
        kwargs={"n_kq": 2, "n_v": 4, "d_k": 32, "d_v": 32, "chunk_size": 64},
    )
    gpu_cfg = op.heuristic_cfg_gpu(inv)
    assert gpu_cfg.platform == "tilelang"
    assert gpu_cfg.backend == "gpu"
    assert op.get_impl(gpu_cfg) is tl_impl

    auto_state, auto_out = ragged_gated_delta_rule_v2(
        mixed_qkv,
        b,
        a,
        state,
        A_log,
        dt_bias,
        qsl,
        si,
        dist,
        n_kq=2,
        n_v=4,
        d_k=32,
        d_v=32,
        chunk_size=64,
        platform="auto",
    )
    ref_state, ref_out = xla_impl(
        mixed_qkv,
        b,
        a,
        state,
        A_log,
        dt_bias,
        qsl,
        si,
        dist,
        n_kq=2,
        n_v=4,
        d_k=32,
        d_v=32,
        chunk_size=64,
    )
    tol = _fwd_tol(jnp.bfloat16)
    assert auto_state.dtype == state.dtype
    assert auto_out.dtype == mixed_qkv.dtype
    assert auto_out.shape == (4, 4 * 32)
    assert _max_abs(auto_out, ref_out) < tol
    assert _max_abs(auto_state, ref_state) < tol


@pytest.mark.parametrize("batch_size", [1, 8, 32, 64])
@pytest.mark.parametrize("heads", [(16, 32), (16, 48)])
def test_ragged_gated_delta_rule_v2_pure_decode_qwen_geometries(batch_size, heads):
    """Pure decode parity for Qwen3-Next (n_kq=16, n_v=32) and Qwen4-Exp (n_kq=16, n_v=48), d_k=d_v=128."""
    n_kq, n_v = heads
    d_k, d_v = 128, 128
    num_slots = batch_size + 4
    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 100 + batch_size + n_v,
        batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
    )
    qsl = jnp.arange(batch_size + 1, dtype=jnp.int32)
    si = jnp.arange(batch_size, dtype=jnp.int32)
    dist = jnp.array([batch_size, batch_size, batch_size], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    sf_tl, o_tl = jax.jit(
        lambda *args: tl(*args, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, chunk_size=64, use_qk_norm_in_gdn=True)
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)
    sf_x, o_x = jax.jit(
        lambda *args: xla(*args, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, chunk_size=64, use_qk_norm_in_gdn=True)
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)

    tol = _fwd_tol(jnp.bfloat16, jnp.bfloat16)
    assert sf_tl.dtype == jnp.bfloat16
    assert o_tl.dtype == jnp.bfloat16
    assert o_tl.shape == (batch_size, n_v * d_v)
    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl.astype(jnp.float32)))
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    # Trailing unused slots remain bit-exact.
    assert jnp.array_equal(sf_tl[batch_size:], state[batch_size:])


@pytest.mark.parametrize("seq_len", [64, 256, 512])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_ragged_gated_delta_rule_v2_pure_prefill(seq_len, dtype):
    """Pure prefill parity across L=64, 256, 512 and bf16/fp16/fp32."""
    n_kq, n_v, d_k, d_v = 2, 6, 64, 64
    num_seqs = 2 if seq_len <= 256 else 1
    num_tokens = num_seqs * seq_len
    num_slots = 6
    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 300 + seq_len,
        num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=dtype,
        state_dtype=jnp.float32,
    )
    qsl = jnp.array([i * seq_len for i in range(num_seqs + 1)], dtype=jnp.int32)
    si = jnp.array([0, 4][:num_seqs], dtype=jnp.int32)
    dist = jnp.array([0, num_seqs, num_seqs], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    sf_tl, o_tl = jax.jit(
        lambda *args: tl(*args, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, chunk_size=64, use_qk_norm_in_gdn=True)
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)
    sf_x, o_x = jax.jit(
        lambda *args: xla(*args, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, chunk_size=64, use_qk_norm_in_gdn=True)
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)

    tol = _fwd_tol(dtype, jnp.float32)
    assert sf_tl.dtype == jnp.float32
    assert o_tl.dtype == dtype
    assert o_tl.shape == (num_tokens, n_v * d_v)
    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl))
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    for unused in (1, 2, 3, 5):
        assert jnp.array_equal(sf_tl[unused], state[unused])


@pytest.mark.parametrize("apply_silu_in_gdr", [False, True])
@pytest.mark.parametrize("use_qk_norm_in_gdn", [True, False])
def test_ragged_gated_delta_rule_v2_mixed_prefill_decode_and_flags(apply_silu_in_gdr, use_qk_norm_in_gdn):
    """Mixed prefill+decode with partial chunks across apply_silu_in_gdr and use_qk_norm_in_gdn."""
    n_kq, n_v, d_k, d_v = 4, 8, 128, 128
    lens = [1, 73, 1, 17, 5, 130, 1, 64]
    num_tokens = sum(lens)
    num_slots = 12
    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 600 + (11 if apply_silu_in_gdr else 0) + (23 if use_qk_norm_in_gdn else 0),
        num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        state_dtype=jnp.float32,
        use_qk_norm_in_gdn=use_qk_norm_in_gdn,
    )
    offsets = [0]
    for ln in lens:
        offsets.append(offsets[-1] + ln)
    qsl = jnp.array(offsets, dtype=jnp.int32)
    si = jnp.array([10, 2, 7, 0, 5, 11, 3, 8], dtype=jnp.int32)
    dist = jnp.array([3, len(lens), len(lens)], dtype=jnp.int32)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    sf_tl, o_tl = jax.jit(
        lambda *args: tl(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)
    sf_x, o_x = jax.jit(
        lambda *args: xla(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist)

    tol = _fwd_tol(jnp.bfloat16)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    for unused in (1, 4, 6, 9):
        assert jnp.array_equal(sf_tl[unused], state[unused])


@pytest.mark.parametrize("mask_initial_state", [False, True])
@pytest.mark.parametrize("is_decode", [True, False])
def test_ragged_gated_delta_rule_v2_mask_initial_state_and_distribution_padding(mask_initial_state, is_decode):
    """Test mask_initial_state with stale nonzero state, empty rows, invalid slots, and distribution[2] padding."""
    n_kq, n_v, d_k, d_v = 2, 6, 64, 64
    num_slots = 10
    if is_decode:
        # 5 active positional rows (including empty row aliasing slot 0 and invalid slot -1),
        # plus 3 inactive padding rows beyond distribution[2] == 5, plus 6 trailing pad tokens.
        req_lens = [1, 0, 1, 1, 1, 1, 1, 0]
        num_valid = 5
        dist = jnp.array([num_valid, num_valid, num_valid], dtype=jnp.int32)
    else:
        # Mixed batch with partial chunks, empty row, invalid slot -1, and inactive padding rows.
        req_lens = [1, 0, 73, 18, 20, 10, 5, 0]
        num_valid = 5
        dist = jnp.array([1, num_valid, num_valid], dtype=jnp.int32)

    pad_tail = 6
    offsets = [0]
    for ln in req_lens:
        offsets.append(offsets[-1] + ln)
    num_tokens = offsets[-1] + pad_tail

    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 900 + (7 if mask_initial_state else 0) + (19 if is_decode else 0),
        num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        state_dtype=jnp.float32,
    )
    # Deliberately large stale state in pool so failing to zero fresh requests causes obvious mismatch.
    state = state * 5.0 + 1.25

    qsl = jnp.array(offsets, dtype=jnp.int32)
    # Row 0: active valid slot 0 (fresh: has_initial_state=False)
    # Row 1: empty row aliasing live slot 0 with has_initial_state=False (must NOT zero or clobber slot 0!)
    # Row 2: active valid slot 4 (cached: has_initial_state=True)
    # Row 3: active invalid slot -1 (must output exact zero and not mutate state)
    # Row 4: active valid slot 2 (fresh: has_initial_state=False)
    # Row 5..7: inactive beyond distribution[2] == 5 (pointing to live/unused slots 7, 8, 4; must be untouched!)
    si = jnp.array([0, 0, 4, -1, 2, 7, 8, 4], dtype=jnp.int32)
    has_initial_state = jnp.array([False, False, True, False, False, False, False, False], dtype=jnp.bool_)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    sf_tl, o_tl = jax.jit(
        lambda *args: tl(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=True,
            mask_initial_state=mask_initial_state,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist, has_initial_state)
    sf_x, o_x = jax.jit(
        lambda *args: xla(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=True,
            mask_initial_state=mask_initial_state,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist, has_initial_state)

    tol = _fwd_tol(jnp.bfloat16)
    assert jnp.all(jnp.isfinite(o_tl.astype(jnp.float32)))
    assert jnp.all(jnp.isfinite(sf_tl))
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol

    # Tokens belonging to invalid slot (row 3) and inactive/padding tokens (>= qsl[num_valid]) must be exact zero.
    assert jnp.all(o_tl[offsets[3] : offsets[4]] == 0)
    assert jnp.all(o_tl[offsets[num_valid] :] == 0)

    # All untouched slots (including slots referenced by inactive rows 5..7) must remain bit-exact.
    for unused in (1, 3, 5, 6, 7, 8, 9):
        assert jnp.array_equal(sf_tl[unused], state[unused])


def test_ragged_gated_delta_rule_v2_runtime_dtype_and_small_unaligned_dims():
    """Verify runtime_dtype casting (state preserves dtype) and small non-power-of-two (d_k=4, d_v=3)."""
    n_kq, n_v, d_k, d_v = 1, 2, 4, 3
    num_tokens, num_slots = 5, 4
    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 1234,
        num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=jnp.float32,
        state_dtype=jnp.bfloat16,
    )
    qsl = jnp.array([0, 2, 5, 5], dtype=jnp.int32)
    si = jnp.array([0, 2, 1], dtype=jnp.int32)
    dist = jnp.array([0, 2, 2], dtype=jnp.int32)
    has_init = jnp.array([False, True, False], dtype=jnp.bool_)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    state_ref = jnp.array(state)
    sf_tl, o_tl = tl(
        mixed_qkv,
        b,
        a,
        jnp.array(state_ref),
        A_log,
        dt_bias,
        qsl,
        si,
        dist,
        has_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        chunk_size=4,
        use_qk_norm_in_gdn=True,
        apply_silu_in_gdr=True,
        mask_initial_state=True,
        runtime_dtype=jnp.bfloat16,
    )
    sf_x, o_x = xla(
        mixed_qkv,
        b,
        a,
        jnp.array(state_ref),
        A_log,
        dt_bias,
        qsl,
        si,
        dist,
        has_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        chunk_size=4,
        use_qk_norm_in_gdn=True,
        apply_silu_in_gdr=True,
        mask_initial_state=True,
        runtime_dtype=jnp.bfloat16,
    )
    tol = _fwd_tol(jnp.bfloat16, jnp.bfloat16)
    assert sf_tl.dtype == jnp.bfloat16
    assert o_tl.dtype == jnp.bfloat16
    assert o_tl.shape == (num_tokens, n_v * d_v)
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    assert jnp.array_equal(sf_tl[1], state_ref[1])
    assert jnp.array_equal(sf_tl[3], state_ref[3])


def test_ragged_gated_delta_rule_v2_qwen3_next_prefill_then_decode_tight_parity():
    """Regression: Qwen3-Next (n_kq=16, n_v=32, d_k=d_v=128, B=2, L=64, chunk_size=16) prefill -> decode.

    With correlated keys and small negative per-step decay (~ -1e-3), BF16
    truncation of beta/decay or WY intermediates causes >0.15 drift; FP32 gates
    + 3-term split Tensor-Core WY keep both prefill and chained 1-step decode
    tightly matched against Platform.XLA.
    """
    B, L = 2, 64
    n_kq, n_v, d_k, d_v = 16, 32, 128, 128
    num_tokens, num_slots = B * L, 4
    key = jax.random.PRNGKey(_SEED + 1501)
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)

    base_qk = jax.random.normal(k1, (1, n_kq * d_k)) * 0.55
    q = (base_qk + jax.random.normal(k2, (num_tokens, n_kq * d_k)) * 0.25).astype(jnp.bfloat16)
    k = (base_qk + jax.random.normal(k3, (num_tokens, n_kq * d_k)) * 0.25).astype(jnp.bfloat16)
    v = (jax.random.normal(k4, (num_tokens, n_v * d_v)) * 0.45).astype(jnp.bfloat16)
    mixed_qkv = jnp.concatenate([q, k, v], axis=-1).astype(jnp.bfloat16)
    b = (jax.random.normal(k5, (num_tokens, n_v)) * 0.7 + 0.4).astype(jnp.bfloat16)
    # Choose a + dt_bias negative enough that softplus(a + dt_bias) ~ 1e-3..1e-2.
    a = (jax.random.normal(k6, (num_tokens, n_v)) * 0.4 - 5.5).astype(jnp.bfloat16)
    A_log = (jax.random.normal(k7, (n_v,)) * 0.1 - 0.5).astype(jnp.float32)
    dt_bias = jnp.zeros((n_v,), dtype=jnp.float32)
    state0 = (jax.random.normal(k8, (num_slots, n_v, d_k, d_v)) * 0.1).astype(jnp.float32)

    qsl_p = jnp.array([0, L, 2 * L], dtype=jnp.int32)
    si = jnp.array([0, 2], dtype=jnp.int32)
    dist_p = jnp.array([0, B, B], dtype=jnp.int32)
    has_init_p = jnp.array([False, False], dtype=jnp.bool_)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    run_tl = jax.jit(
        lambda *args: tl(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=16,
            use_qk_norm_in_gdn=True,
            mask_initial_state=True,
        )
    )
    run_xla = jax.jit(
        lambda *args: xla(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=16,
            use_qk_norm_in_gdn=True,
            mask_initial_state=True,
        )
    )

    sf_tl, o_tl = run_tl(mixed_qkv, b, a, state0, A_log, dt_bias, qsl_p, si, dist_p, has_init_p)
    sf_x, o_x = run_xla(mixed_qkv, b, a, state0, A_log, dt_bias, qsl_p, si, dist_p, has_init_p)

    assert _max_abs(o_tl, o_x) < 1.5e-2
    assert _max_abs(sf_tl, sf_x) < 5e-3

    # Step 2: 1-step decode continuing from the prefill state.
    qsl_d = jnp.arange(B + 1, dtype=jnp.int32)
    dist_d = jnp.array([B, B, B], dtype=jnp.int32)
    has_init_d = jnp.array([True, True], dtype=jnp.bool_)
    sfd_tl, od_tl = run_tl(mixed_qkv[:B], b[:B], a[:B], sf_tl, A_log, dt_bias, qsl_d, si, dist_d, has_init_d)
    sfd_x, od_x = run_xla(mixed_qkv[:B], b[:B], a[:B], sf_x, A_log, dt_bias, qsl_d, si, dist_d, has_init_d)

    assert _max_abs(od_tl, od_x) < 1.5e-2
    assert _max_abs(sfd_tl, sfd_x) < 5e-3


@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("state_dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("apply_silu_in_gdr", [False, True])
def test_ragged_gated_delta_rule_v2_decode_fused_state_dtypes(batch_size, state_dtype, apply_silu_in_gdr):
    """Exercise single-launch mega-fused v2 decode fast path across state dtypes, SiLU, and fresh/OOB slots."""
    n_kq, n_v, d_k, d_v = 4, 8, 64, 64
    num_slots = batch_size + 3
    mixed_qkv, b, a, state, A_log, dt_bias = _make_v2_inputs(
        _SEED + 1800 + batch_size + (13 if apply_silu_in_gdr else 0),
        batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        state_dtype=state_dtype,
    )
    state = (state.astype(jnp.float32) * 3.0 + 0.5).astype(state_dtype)
    qsl = jnp.arange(batch_size + 1, dtype=jnp.int32)
    si_list = list(range(batch_size))
    if batch_size > 1:
        si_list[0] = -1
    si = jnp.array(si_list, dtype=jnp.int32)
    dist = jnp.array([batch_size, batch_size, batch_size], dtype=jnp.int32)
    has_init = (jnp.arange(batch_size) % 2 == 1).astype(jnp.bool_)

    tl, xla = _tl("ragged_gated_delta_rule_v2"), _xla("ragged_gated_delta_rule_v2")
    sf_tl, o_tl = jax.jit(
        lambda *args: tl(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=True,
            apply_silu_in_gdr=apply_silu_in_gdr,
            mask_initial_state=True,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist, has_init)
    sf_x, o_x = jax.jit(
        lambda *args: xla(
            *args,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=64,
            use_qk_norm_in_gdn=True,
            apply_silu_in_gdr=apply_silu_in_gdr,
            mask_initial_state=True,
        )
    )(mixed_qkv, b, a, state, A_log, dt_bias, qsl, si, dist, has_init)

    tol = _fwd_tol(jnp.bfloat16, state_dtype)
    assert sf_tl.dtype == state_dtype
    assert o_tl.dtype == jnp.bfloat16
    assert _max_abs(o_tl, o_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol
    assert jnp.array_equal(sf_tl[batch_size:], state[batch_size:])
