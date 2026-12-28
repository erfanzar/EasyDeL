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

"""TileLang GPU parity tests for fused KDA conv + decode (``ragged_kda_conv_decode``)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Platform, kernel_registry
from ejkernel.modules.operations import RaggedKDAConvDecode, RaggedKDAConvDecodeConfig, ragged_kda_conv_decode

from ._helpers import _SEED, _max_abs, _tl, _xla


def _make_inputs(
    *,
    seed: int,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    d_conv: int,
    num_slots: int,
    dtype,
    state_dtype=None,
    mixed_init: bool = True,
    include_padding: bool = True,
):
    rng = np.random.default_rng(seed)
    st_dtype = dtype if state_dtype is None else state_dtype
    key_dim = num_heads * head_dim
    val_dim = num_heads * v_dim

    slots = rng.permutation(num_slots)[:num_tokens].astype(np.int32)
    init = np.ones((num_tokens,), dtype=bool)
    if mixed_init and num_tokens >= 2:
        init[::2] = False
    elif mixed_init:
        init[0] = False
    if include_padding and num_tokens >= 4:
        slots[-1] = -1
        slots[-2] = num_slots + 3

    query = jnp.asarray(rng.normal(scale=0.5, size=(num_tokens, key_dim)), dtype)
    key = jnp.asarray(rng.normal(scale=0.5, size=(num_tokens, key_dim)), dtype)
    value = jnp.asarray(rng.normal(scale=0.5, size=(num_tokens, val_dim)), dtype)
    beta = jnp.asarray(1.0 / (1.0 + np.exp(-rng.normal(size=(num_tokens, num_heads)))), dtype)
    decay = jnp.asarray(-5.0 / (1.0 + np.exp(-rng.normal(size=(num_tokens, num_heads, head_dim)))), jnp.float32)
    conv_weights = tuple(jnp.asarray(0.4 * rng.normal(size=(dim, d_conv)), dtype) for dim in (key_dim, key_dim, val_dim))
    conv_pools = tuple(
        jnp.asarray(0.5 * rng.normal(size=(num_slots, dim, d_conv)), dtype) for dim in (key_dim, key_dim, val_dim)
    )
    recurrent_state = jnp.asarray(0.1 * rng.normal(size=(num_slots, num_heads, head_dim, v_dim)), st_dtype)
    token_slots = jnp.asarray(slots, jnp.int32)
    token_init = jnp.asarray(init, jnp.bool_)
    return (
        query,
        key,
        value,
        beta,
        decay,
        conv_weights,
        conv_pools,
        recurrent_state,
        token_slots,
        token_init,
    )


def _assert_parity(got, want, inputs, *, dtype, state_dtype):
    out_tl, (qp_tl, kp_tl, vp_tl, rec_tl) = got
    out_x, (qp_x, kp_x, vp_x, rec_x) = want
    _, _, _, _, _, _, (qp0, kp0, vp0), rec0, token_slots, _ = inputs

    assert out_tl.dtype == jnp.float32
    assert qp_tl.dtype == qp0.dtype
    assert kp_tl.dtype == kp0.dtype
    assert vp_tl.dtype == vp0.dtype
    assert rec_tl.dtype == state_dtype

    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert bool(jnp.all(jnp.isfinite(rec_tl)))

    out_tol = (
        2e-2 if (dtype == jnp.bfloat16 or state_dtype == jnp.bfloat16) else (8e-3 if dtype == jnp.float16 else 2e-4)
    )
    state_tol = out_tol
    assert _max_abs(out_tl, out_x) < out_tol
    assert _max_abs(rec_tl, rec_x) < state_tol
    assert _max_abs(qp_tl, qp_x) < 1e-5
    assert _max_abs(kp_tl, kp_x) < 1e-5
    assert _max_abs(vp_tl, vp_x) < 1e-5

    # Invalid / out-of-range slots must output exact zeros and untouched slots must stay bit-exact.
    slots_np = np.asarray(token_slots)
    num_slots = int(rec0.shape[0])
    live_slots = {int(s) for s in slots_np if 0 <= int(s) < num_slots}
    for t_idx, s_val in enumerate(slots_np):
        if int(s_val) < 0 or int(s_val) >= num_slots:
            np.testing.assert_array_equal(np.asarray(out_tl[t_idx]), 0.0)
    for slot_idx in range(num_slots):
        if slot_idx not in live_slots:
            np.testing.assert_array_equal(np.asarray(qp_tl[slot_idx]), np.asarray(qp0[slot_idx]))
            np.testing.assert_array_equal(np.asarray(kp_tl[slot_idx]), np.asarray(kp0[slot_idx]))
            np.testing.assert_array_equal(np.asarray(vp_tl[slot_idx]), np.asarray(vp0[slot_idx]))
            np.testing.assert_array_equal(np.asarray(rec_tl[slot_idx]), np.asarray(rec0[slot_idx]))


@pytest.mark.parametrize("batch", [1, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("heads", [8, 32])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("d_conv", [3, 4])
def test_ragged_kda_conv_decode_serving_grid_parity(batch: int, heads: int, dim: int, d_conv: int):
    """Verify Path A (fused, T*H>=512) and Path B (V-tiled, T*H<512) parity vs XLA across serving shapes."""
    num_slots = batch + 6
    inputs = _make_inputs(
        seed=_SEED + batch * 17 + heads * 7 + dim + d_conv,
        num_tokens=batch,
        num_heads=heads,
        head_dim=dim,
        v_dim=dim,
        d_conv=d_conv,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        mixed_init=True,
        include_padding=True,
    )
    tl_fn = jax.jit(lambda *a: _tl("ragged_kda_conv_decode")(*a, conv_dtype=jnp.bfloat16, use_qk_l2norm=True))
    xla_fn = jax.jit(lambda *a: _xla("ragged_kda_conv_decode")(*a, conv_dtype=jnp.bfloat16, use_qk_l2norm=True))
    _assert_parity(tl_fn(*inputs), xla_fn(*inputs), inputs, dtype=jnp.bfloat16, state_dtype=jnp.bfloat16)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("batch", [1, 16])
def test_ragged_kda_conv_decode_dtypes_and_l2norm_parity(dtype, use_qk_l2norm: bool, batch: int):
    """Verify bf16/fp16/fp32 and use_qk_l2norm=True/False across both Path A and Path B under jax.jit."""
    heads = 16
    dim = 64
    inputs = _make_inputs(
        seed=_SEED + 301 + batch + (1 if use_qk_l2norm else 0),
        num_tokens=batch,
        num_heads=heads,
        head_dim=dim,
        v_dim=dim,
        d_conv=4,
        num_slots=batch + 8,
        dtype=dtype,
        mixed_init=True,
        include_padding=True,
    )
    tl_fn = jax.jit(lambda *a: _tl("ragged_kda_conv_decode")(*a, conv_dtype=dtype, use_qk_l2norm=use_qk_l2norm))
    xla_fn = jax.jit(lambda *a: _xla("ragged_kda_conv_decode")(*a, conv_dtype=dtype, use_qk_l2norm=use_qk_l2norm))
    _assert_parity(tl_fn(*inputs), xla_fn(*inputs), inputs, dtype=dtype, state_dtype=dtype)


def test_ragged_kda_conv_decode_operation_dispatch_and_signatures():
    """Verify module operation GPU default dispatch to TileLang and registry signature validation."""
    assert kernel_registry.validate_signatures("ragged_kda_conv_decode") is True
    op = RaggedKDAConvDecode()
    impl_auto = op.get_impl(RaggedKDAConvDecodeConfig(platform="auto"))
    impl_tl = kernel_registry.get("ragged_kda_conv_decode", platform=Platform.TILELANG)
    assert impl_auto is impl_tl
    inputs = _make_inputs(
        seed=_SEED + 999,
        num_tokens=8,
        num_heads=16,
        head_dim=128,
        v_dim=128,
        d_conv=4,
        num_slots=16,
        dtype=jnp.bfloat16,
        state_dtype=jnp.float32,
        mixed_init=True,
        include_padding=True,
    )
    op_auto = jax.jit(lambda *a: ragged_kda_conv_decode(*a, conv_dtype=jnp.bfloat16))
    op_xla = jax.jit(lambda *a: ragged_kda_conv_decode(*a, conv_dtype=jnp.bfloat16, platform="xla"))
    _assert_parity(op_auto(*inputs), op_xla(*inputs), inputs, dtype=jnp.bfloat16, state_dtype=jnp.float32)
