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

"""TileLang GPU parity and dispatch tests for per-row KDA decode (``ragged_kda_decode``)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ejkernel.kernels._registry import Platform, kernel_registry
from ejkernel.modules.operations import RaggedKDADecode, RaggedKDADecodeConfig, ragged_kda_decode

from ._helpers import _SEED, _max_abs, _tl, _xla


def _make_inputs(
    *,
    seed: int,
    num_rows: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    num_slots: int,
    dtype,
    state_dtype=None,
    explicit_slots: bool = True,
    mixed_valid: bool = True,
    mixed_init: bool = True,
    include_oob: bool = True,
):
    rng = np.random.default_rng(seed)
    st_dtype = dtype if state_dtype is None else state_dtype

    valid = np.ones((num_rows,), dtype=bool)
    if mixed_valid and num_rows >= 4:
        valid[1] = False
        valid[-1] = False
    elif mixed_valid and num_rows == 1:
        valid[0] = True

    if explicit_slots:
        slots = rng.permutation(num_slots)[:num_rows].astype(np.int32)
        if mixed_valid and num_rows >= 4:
            # Idle row naming an active row's slot must never clobber the active slot.
            slots[1] = slots[0]
        if include_oob and num_rows >= 4:
            slots[-2] = -1
            slots[min(2, num_rows - 1)] = num_slots + 3
        state_indices = jnp.asarray(slots, jnp.int32)
    else:
        slots = np.arange(num_rows, dtype=np.int32)
        state_indices = None

    if mixed_init:
        init = np.ones((num_rows,), dtype=bool)
        if num_rows >= 2:
            init[::3] = False
        else:
            init[0] = False
        has_initial_state = jnp.asarray(init, jnp.bool_)
    else:
        has_initial_state = None

    query = jnp.asarray(rng.normal(scale=0.5, size=(num_rows, num_heads, head_dim)), dtype)
    key = jnp.asarray(rng.normal(scale=0.5, size=(num_rows, num_heads, head_dim)), dtype)
    value = jnp.asarray(rng.normal(scale=0.5, size=(num_rows, num_heads, v_dim)), dtype)
    beta = jnp.asarray(1.0 / (1.0 + np.exp(-rng.normal(size=(num_rows, num_heads)))), dtype)
    decay = jnp.asarray(-5.0 / (1.0 + np.exp(-rng.normal(size=(num_rows, num_heads, head_dim)))), jnp.float32)
    recurrent_state = jnp.asarray(0.15 * rng.normal(size=(num_slots, num_heads, head_dim, v_dim)), st_dtype)
    valid_arr = jnp.asarray(valid, jnp.bool_)
    return (
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        state_indices,
        valid_arr,
        has_initial_state,
    ), slots


def _assert_parity(got, want, inputs, slots, *, dtype, state_dtype):
    out_tl, pool_tl = got
    out_x, pool_x = want
    _, _, _, _, _, pool0, _, valid, _ = inputs

    assert out_tl.dtype == jnp.float32
    assert pool_tl.dtype == jnp.dtype(state_dtype)
    assert bool(jnp.all(jnp.isfinite(out_tl)))
    assert bool(jnp.all(jnp.isfinite(pool_tl)))

    tol = 2e-2 if (dtype == jnp.bfloat16 or state_dtype == jnp.bfloat16) else (8e-3 if dtype == jnp.float16 else 2e-4)
    assert _max_abs(out_tl, out_x) < tol
    assert _max_abs(pool_tl, pool_x) < tol

    num_slots = int(pool0.shape[0])
    valid_np = np.asarray(valid, dtype=bool)
    advancing = valid_np & (slots >= 0) & (slots < num_slots)
    if np.any(~advancing):
        np.testing.assert_array_equal(np.asarray(out_tl)[~advancing], 0.0)
    touched = {int(s) for s in slots[advancing]}
    for slot_idx in range(num_slots):
        if slot_idx not in touched:
            np.testing.assert_array_equal(np.asarray(pool_tl[slot_idx]), np.asarray(pool0[slot_idx]))


@pytest.mark.parametrize("batch", [1, 8, 32, 64])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("state_dtype", [jnp.bfloat16, jnp.float32])
def test_ragged_kda_decode_serving_grid_parity(batch: int, dim: int, state_dtype):
    """Verify TileLang BV=16 (small batch) and BV=32 (large batch) parity vs XLA across B=1..64."""
    heads = 16 if batch >= 32 else 32
    num_slots = batch + 8
    inputs, slots = _make_inputs(
        seed=_SEED + batch * 19 + dim + (1 if state_dtype == jnp.float32 else 0),
        num_rows=batch,
        num_heads=heads,
        head_dim=dim,
        v_dim=dim,
        num_slots=num_slots,
        dtype=jnp.bfloat16,
        state_dtype=state_dtype,
        explicit_slots=True,
        mixed_valid=True,
        mixed_init=True,
        include_oob=True,
    )
    tl_fn = jax.jit(lambda *a: _tl("ragged_kda_decode")(*a, use_qk_l2norm=True))
    xla_fn = jax.jit(lambda *a: _xla("ragged_kda_decode")(*a, use_qk_l2norm=True))
    _assert_parity(tl_fn(*inputs), xla_fn(*inputs), inputs, slots, dtype=jnp.bfloat16, state_dtype=state_dtype)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("explicit_slots", [False, True])
def test_ragged_kda_decode_dtypes_l2norm_and_identity_slots(dtype, use_qk_l2norm: bool, explicit_slots: bool):
    """Verify bf16/fp16/fp32, use_qk_l2norm=True/False, identity slots, and mixed resets."""
    batch, heads, k_dim, v_dim = 8, 8, 64, 128
    inputs, slots = _make_inputs(
        seed=_SEED + 401 + (1 if use_qk_l2norm else 0) + (2 if explicit_slots else 0),
        num_rows=batch,
        num_heads=heads,
        head_dim=k_dim,
        v_dim=v_dim,
        num_slots=batch + 6,
        dtype=dtype,
        state_dtype=jnp.float32 if dtype == jnp.float16 else dtype,
        explicit_slots=explicit_slots,
        mixed_valid=True,
        mixed_init=explicit_slots,
        include_oob=explicit_slots,
    )
    st_dtype = jnp.float32 if dtype == jnp.float16 else dtype
    tl_fn = jax.jit(lambda *a: _tl("ragged_kda_decode")(*a, use_qk_l2norm=use_qk_l2norm))
    xla_fn = jax.jit(lambda *a: _xla("ragged_kda_decode")(*a, use_qk_l2norm=use_qk_l2norm))
    _assert_parity(tl_fn(*inputs), xla_fn(*inputs), inputs, slots, dtype=dtype, state_dtype=st_dtype)


def test_ragged_kda_decode_all_invalid_and_unaligned_dims():
    """Verify all-False valid mask, negative/OOB state_indices, and non-multiple-of-16 head dims."""
    batch, heads, k_dim, v_dim, num_slots = 6, 4, 24, 20, 10
    inputs, slots = _make_inputs(
        seed=_SEED + 613,
        num_rows=batch,
        num_heads=heads,
        head_dim=k_dim,
        v_dim=v_dim,
        num_slots=num_slots,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
        explicit_slots=True,
        mixed_valid=True,
        mixed_init=True,
        include_oob=True,
    )
    tl_fn = jax.jit(lambda *a: _tl("ragged_kda_decode")(*a, use_qk_l2norm=True))
    xla_fn = jax.jit(lambda *a: _xla("ragged_kda_decode")(*a, use_qk_l2norm=True))
    _assert_parity(tl_fn(*inputs), xla_fn(*inputs), inputs, slots, dtype=jnp.float32, state_dtype=jnp.float32)

    # All rows invalid: output must be exact zero, pool untouched bit-for-bit.
    q, k, v, b, g, st, si, _, hi = inputs
    all_false = jnp.zeros((batch,), dtype=jnp.bool_)
    out_tl, pool_tl = tl_fn(q, k, v, b, g, st, si, all_false, hi)
    np.testing.assert_array_equal(np.asarray(out_tl), 0.0)
    np.testing.assert_array_equal(np.asarray(pool_tl), np.asarray(st))


def test_ragged_kda_decode_public_op_gpu_default_dispatch():
    """Verify signature validation and GPU default dispatch to Platform.TILELANG."""
    assert kernel_registry.validate_signatures("ragged_kda_decode") is True
    op = RaggedKDADecode()
    impl_auto = op.get_impl(RaggedKDADecodeConfig(platform="auto"))
    impl_tl = kernel_registry.get("ragged_kda_decode", platform=Platform.TILELANG)
    assert impl_auto is impl_tl

    inputs, slots = _make_inputs(
        seed=_SEED + 997,
        num_rows=8,
        num_heads=16,
        head_dim=128,
        v_dim=128,
        num_slots=16,
        dtype=jnp.bfloat16,
        state_dtype=jnp.float32,
        explicit_slots=True,
        mixed_valid=True,
        mixed_init=True,
        include_oob=True,
    )
    out_auto = jax.jit(lambda *a: ragged_kda_decode(*a, use_qk_l2norm=True))(*inputs)
    out_xla = jax.jit(lambda *a: ragged_kda_decode(*a, use_qk_l2norm=True, platform="xla"))(*inputs)
    _assert_parity(out_auto, out_xla, inputs, slots, dtype=jnp.bfloat16, state_dtype=jnp.float32)
