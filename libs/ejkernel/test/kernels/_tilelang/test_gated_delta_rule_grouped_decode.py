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

"""TileLang GPU parity and dispatch tests for gated_delta_rule_grouped_decode and ragged_gdn_conv_decode."""

from __future__ import annotations

import math

import ejkernel.kernels._tilelang.gated_delta_rule_grouped_decode  # noqa: F401
import jax
import jax.numpy as jnp
import pytest
from ejkernel.kernels._registry import kernel_registry
from ejkernel.modules.operations.gated_delta_rule_grouped_decode import (
    GatedDeltaRuleGroupedDecode,
    gated_delta_rule_grouped_decode,
)
from ejkernel.modules.operations.ragged_gated_delta_rule_v2 import ragged_gdn_conv_decode_head_sharded
from ejkernel.ops.core import Invocation

from ._helpers import (
    _FP16_FWD_TOL,
    _SEED,
    _max_abs,
    _tl,
    _xla,
)


def _make_grouped_decode_inputs(
    seed: int,
    batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    dtype,
    *,
    state_dtype=jnp.float32,
    use_decay: bool = True,
):
    expand_ratio = n_v // n_kq
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    qk_scale = 0.7 / math.sqrt(d_k)
    q = (jax.random.normal(k1, (batch_size, n_kq, d_k)) * qk_scale).astype(dtype)
    k = (jax.random.normal(k2, (batch_size, n_kq, d_k)) * qk_scale).astype(dtype)
    v = (jax.random.normal(k3, (batch_size, n_kq, expand_ratio, d_v)) * 0.4).astype(dtype)
    beta = (jax.random.uniform(k4, (batch_size, n_kq, expand_ratio)) * 0.7 + 0.1).astype(dtype)
    decay = -(jax.random.uniform(k5, (batch_size, n_kq, expand_ratio)) * 0.4 + 0.05).astype(dtype) if use_decay else None
    state = (jax.random.normal(k6, (batch_size, n_v, d_k, d_v)) * 0.15).astype(state_dtype)
    return q, k, v, beta, decay, state


def _make_conv_decode_inputs(
    seed: int,
    num_tokens: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    d_conv: int,
    num_conv_slots: int,
    num_rec_slots: int,
    dtype,
    *,
    conv_pool_dtype=None,
    rec_pool_dtype=jnp.float32,
    use_qk_l2norm: bool = True,
):
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    cp_dtype = dtype if conv_pool_dtype is None else conv_pool_dtype
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
    x_scale = 0.4 if use_qk_l2norm else (0.5 / math.sqrt(d_k))
    conv_input = (jax.random.normal(k1, (num_tokens, conv_dim)) * x_scale).astype(dtype)
    b_raw = (jax.random.normal(k2, (num_tokens, n_v)) * 0.8 - 0.2).astype(dtype)
    a_raw = (jax.random.normal(k3, (num_tokens, n_v)) * 0.5 - 1.5).astype(dtype)
    conv_weight = (jax.random.normal(k4, (conv_dim, d_conv)) * 0.3).astype(dtype)
    conv_pool = (jax.random.normal(k5, (num_conv_slots, conv_dim, d_conv)) * 0.2).astype(cp_dtype)
    recurrent_pool = (jax.random.normal(k6, (num_rec_slots, n_v, d_k, d_v)) * 0.15).astype(rec_pool_dtype)
    A_log = (jax.random.normal(k7, (n_v,)) * 0.2 - 0.6).astype(jnp.float32)
    dt_bias = (jax.random.normal(k8, (n_v,)) * 0.2 - 0.5).astype(jnp.float32)
    return conv_input, b_raw, a_raw, conv_weight, conv_pool, recurrent_pool, A_log, dt_bias


def _tol(dtype, state_dtype=jnp.float32) -> float:
    dt = jnp.dtype(dtype)
    sdt = jnp.dtype(state_dtype)
    if dt == jnp.bfloat16 or sdt == jnp.bfloat16:
        return 3.0e-2
    if dt == jnp.float16 or sdt == jnp.float16:
        return max(_FP16_FWD_TOL, 1.0e-2)
    return 1.0e-4


def test_grouped_decode_registry_and_gpu_auto_dispatch():
    """Verify signature parity and GPU default dispatch for both grouped decode and fused conv decode."""
    assert kernel_registry.validate_signatures("gated_delta_rule_grouped_decode")
    assert kernel_registry.validate_signatures("ragged_gdn_conv_decode")

    tl_gd = _tl("gated_delta_rule_grouped_decode")
    xla_gd = _xla("gated_delta_rule_grouped_decode")
    assert tl_gd is not xla_gd

    tl_cd = _tl("ragged_gdn_conv_decode")
    xla_cd = _xla("ragged_gdn_conv_decode")
    assert tl_cd is not xla_cd

    q, k, v, beta, decay, state = _make_grouped_decode_inputs(
        _SEED + 1, batch_size=4, n_kq=4, n_v=8, d_k=64, d_v=64, dtype=jnp.bfloat16
    )
    op = GatedDeltaRuleGroupedDecode()
    inv = Invocation(
        op_id="gated_delta_rule_grouped_decode",
        args=(q, k, v, beta, decay, state),
        kwargs={},
    )
    gpu_cfg = op.heuristic_cfg_gpu(inv)
    assert gpu_cfg.platform == "tilelang"
    assert gpu_cfg.backend == "gpu"
    assert op.get_impl(gpu_cfg) is tl_gd

    out_auto, sf_auto = gated_delta_rule_grouped_decode(q, k, v, beta, decay, state, platform="auto")
    out_ref, sf_ref = xla_gd(q, k, v, beta, decay, state)
    tol = _tol(jnp.bfloat16)
    assert out_auto.dtype == state.dtype
    assert sf_auto.dtype == state.dtype
    assert _max_abs(out_auto, out_ref) < tol
    assert _max_abs(sf_auto, sf_ref) < tol


@pytest.mark.parametrize("batch_size", [1, 8, 32, 64])
def test_grouped_decode_qwen_geometries(batch_size):
    """Qwen3-Next / Qwen4 MoE geometry (n_kq=16, n_v=32, d_k=d_v=128) across B=1..64."""
    q, k, v, beta, decay, state = _make_grouped_decode_inputs(
        _SEED + 100 + batch_size,
        batch_size=batch_size,
        n_kq=16,
        n_v=32,
        d_k=128,
        d_v=128,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
    )
    tl, xla = _tl("gated_delta_rule_grouped_decode"), _xla("gated_delta_rule_grouped_decode")
    out_tl, sf_tl = jax.jit(tl)(q, k, v, beta, decay, state)
    out_x, sf_x = jax.jit(xla)(q, k, v, beta, decay, state)
    tol = _tol(jnp.bfloat16, jnp.bfloat16)
    assert out_tl.dtype == jnp.bfloat16 and sf_tl.dtype == jnp.bfloat16
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("use_decay", [True, False])
def test_grouped_decode_dtypes_dims_and_decay(dtype, dim, use_decay):
    """Grouped decode parity across bf16/fp16/fp32, d_k=d_v in {64, 128}, and decay on/off."""
    q, k, v, beta, decay, state = _make_grouped_decode_inputs(
        _SEED + 200 + dim + (17 if use_decay else 0),
        batch_size=8,
        n_kq=4,
        n_v=8,
        d_k=dim,
        d_v=dim,
        dtype=dtype,
        state_dtype=jnp.float32,
        use_decay=use_decay,
    )
    tl, xla = _tl("gated_delta_rule_grouped_decode"), _xla("gated_delta_rule_grouped_decode")
    out_tl, sf_tl = jax.jit(tl)(q, k, v, beta, decay, state)
    out_x, sf_x = jax.jit(xla)(q, k, v, beta, decay, state)
    tol = _tol(dtype)
    assert out_tl.dtype == state.dtype and sf_tl.dtype == jnp.float32
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol


def test_grouped_decode_unaligned_dims():
    """Grouped decode handles non-16-divisible head dimensions via scalar fallback path."""
    q, k, v, beta, decay, state = _make_grouped_decode_inputs(
        _SEED + 333,
        batch_size=3,
        n_kq=2,
        n_v=6,
        d_k=48,
        d_v=24,
        dtype=jnp.float16,
        state_dtype=jnp.float32,
    )
    tl, xla = _tl("gated_delta_rule_grouped_decode"), _xla("gated_delta_rule_grouped_decode")
    out_tl, sf_tl = jax.jit(tl)(q, k, v, beta, decay, state)
    out_x, sf_x = jax.jit(xla)(q, k, v, beta, decay, state)
    tol = _tol(jnp.float16)
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(sf_tl, sf_x) < tol


@pytest.mark.parametrize("batch_size", [1, 8, 32, 64, 128])
def test_ragged_gdn_conv_decode_qwen_geometries(batch_size):
    """Fused conv+GDN decode for Qwen3-Next (n_kq=16, n_v=32, d_k=d_v=128, d_conv=4) across B=1..128.

    Exercises both Path B (low/medium-batch BV=16 CTA saturation at B=1..64)
    and Path A (single-launch mega-fused at B=128).
    """
    n_kq, n_v, d_k, d_v, d_conv = 16, 32, 128, 128, 4
    num_slots = batch_size + 4
    conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias = _make_conv_decode_inputs(
        _SEED + 400 + batch_size,
        num_tokens=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        d_conv=d_conv,
        num_conv_slots=num_slots,
        num_rec_slots=num_slots,
        dtype=jnp.bfloat16,
        conv_pool_dtype=jnp.bfloat16,
        rec_pool_dtype=jnp.bfloat16,
    )
    token_slots = jnp.arange(batch_size, dtype=jnp.int32) + 1
    token_init = jnp.zeros((batch_size,), dtype=jnp.bool_)

    tl, xla = _tl("ragged_gdn_conv_decode"), _xla("ragged_gdn_conv_decode")
    out_tl, cp_tl, rp_tl = jax.jit(
        lambda *a: tl(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=True,
            apply_silu=True,
            conv_output_dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)
    out_x, cp_x, rp_x = jax.jit(
        lambda *a: xla(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=True,
            apply_silu=True,
            conv_output_dtype=jnp.bfloat16,
            out_dtype=jnp.bfloat16,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)

    tol = _tol(jnp.bfloat16, jnp.bfloat16)
    assert out_tl.dtype == jnp.bfloat16
    assert cp_tl.dtype == conv_pool.dtype
    assert rp_tl.dtype == rec_pool.dtype
    assert out_tl.shape == (batch_size, n_v, d_v)
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(cp_tl, cp_x) < tol
    assert _max_abs(rp_tl, rp_x) < tol
    # Untouched slot 0 and trailing slots remain bit-exact.
    assert jnp.array_equal(cp_tl[0], conv_pool[0])
    assert jnp.array_equal(rp_tl[0], rec_pool[0])
    assert jnp.array_equal(cp_tl[batch_size + 1 :], conv_pool[batch_size + 1 :])
    assert jnp.array_equal(rp_tl[batch_size + 1 :], rec_pool[batch_size + 1 :])


@pytest.mark.parametrize("batch_size", [1, 32])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("apply_silu", [True, False])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_ragged_gdn_conv_decode_flags_and_dtypes(batch_size, dtype, dim, apply_silu, use_qk_l2norm):
    """Fused conv+GDN decode across Path A & B, bf16/fp16/fp32, d_k=d_v in {64, 128}, silu and l2norm flags."""
    n_kq, n_v, d_conv = 4, 8, 4
    num_slots = batch_size + 2
    conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias = _make_conv_decode_inputs(
        _SEED + 600 + batch_size + dim + (7 if apply_silu else 0) + (19 if use_qk_l2norm else 0),
        num_tokens=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=dim,
        d_v=dim,
        d_conv=d_conv,
        num_conv_slots=num_slots,
        num_rec_slots=num_slots,
        dtype=dtype,
        conv_pool_dtype=dtype,
        rec_pool_dtype=jnp.float32,
        use_qk_l2norm=use_qk_l2norm,
    )
    token_slots = jnp.arange(batch_size, dtype=jnp.int32)
    token_init = (jnp.arange(batch_size) % 3 == 0).astype(jnp.bool_)

    tl, xla = _tl("ragged_gdn_conv_decode"), _xla("ragged_gdn_conv_decode")
    out_tl, cp_tl, rp_tl = jax.jit(
        lambda *a: tl(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=dim,
            d_v=dim,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            out_dtype=jnp.float32,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)
    out_x, cp_x, rp_x = jax.jit(
        lambda *a: xla(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=dim,
            d_v=dim,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            out_dtype=jnp.float32,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)

    tol = _tol(dtype)
    assert out_tl.dtype == jnp.float32
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(cp_tl, cp_x) < tol
    assert _max_abs(rp_tl, rp_x) < tol


@pytest.mark.parametrize(("batch_size", "n_kq", "n_v"), [(4, 4, 8), (128, 16, 32)])
def test_ragged_gdn_conv_decode_token_init_oob_and_mismatched_pools(batch_size, n_kq, n_v):
    """Verify token_init resets, negative/OOB slots, and mismatched pool sizes across Path A & B."""
    d_k, d_v, d_conv = 64, 64, 4
    num_conv_slots = batch_size + 2
    num_rec_slots = batch_size - 1  # Strictly smaller than conv_pool so slot == num_rec_slots is OOB for rec_pool!
    conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias = _make_conv_decode_inputs(
        _SEED + 900 + batch_size,
        num_tokens=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        d_conv=d_conv,
        num_conv_slots=num_conv_slots,
        num_rec_slots=num_rec_slots,
        dtype=jnp.bfloat16,
        conv_pool_dtype=jnp.bfloat16,
        rec_pool_dtype=jnp.float32,
    )
    # Large stale values to expose missing token_init resets immediately.
    conv_pool = conv_pool * 4.0 + 1.5
    rec_pool = rec_pool * 4.0 + 1.5

    slots_list = list(range(batch_size))
    slots_list[0] = -1  # negative OOB
    slots_list[1] = num_rec_slots  # in-bounds for conv_pool, OOB for rec_pool -> dropped!
    slots_list[2] = num_conv_slots + 3  # OOB for both
    token_slots = jnp.array(slots_list, dtype=jnp.int32)
    token_init = (jnp.arange(batch_size) % 2 == 1).astype(jnp.bool_)

    tl, xla = _tl("ragged_gdn_conv_decode"), _xla("ragged_gdn_conv_decode")
    out_tl, cp_tl, rp_tl = jax.jit(
        lambda *a: tl(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=True,
            apply_silu=True,
            conv_output_dtype=jnp.bfloat16,
            out_dtype=jnp.float32,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)
    out_x, cp_x, rp_x = jax.jit(
        lambda *a: xla(
            *a,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=True,
            apply_silu=True,
            conv_output_dtype=jnp.bfloat16,
            out_dtype=jnp.float32,
        )
    )(conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias, token_slots, token_init)

    tol = _tol(jnp.bfloat16)
    assert jnp.all(jnp.isfinite(out_tl))
    assert jnp.all(out_tl[:3] == 0)
    assert jnp.array_equal(cp_tl[num_rec_slots], conv_pool[num_rec_slots])
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(cp_tl, cp_x) < tol
    assert _max_abs(rp_tl, rp_x) < tol


def test_ragged_gdn_conv_decode_public_op_gpu_default():
    """Verify public ragged_gdn_conv_decode_head_sharded routes to TileLang by default on GPU."""
    n_kq, n_v, d_k, d_v, d_conv = 4, 8, 64, 64, 4
    batch_size = 8
    conv_input, b_raw, a_raw, conv_weight, conv_pool, rec_pool, A_log, dt_bias = _make_conv_decode_inputs(
        _SEED + 1234,
        num_tokens=batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        d_conv=d_conv,
        num_conv_slots=batch_size + 2,
        num_rec_slots=batch_size + 2,
        dtype=jnp.bfloat16,
    )
    token_slots = jnp.arange(batch_size, dtype=jnp.int32)
    token_init = jnp.zeros((batch_size,), dtype=jnp.bool_)

    out_auto, cp_auto, rp_auto = ragged_gdn_conv_decode_head_sharded(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        rec_pool,
        A_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        platform="auto",
    )
    out_ref, cp_ref, rp_ref = ragged_gdn_conv_decode_head_sharded(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        rec_pool,
        A_log,
        dt_bias,
        token_slots,
        token_init,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        platform="xla",
    )
    tol = _tol(jnp.bfloat16)
    assert _max_abs(out_auto, out_ref) < tol
    assert _max_abs(cp_auto, cp_ref) < tol
    assert _max_abs(rp_auto, rp_ref) < tol
