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

"""Single-pass KDA recurrence with fused Q/K L2 norm and adaptive small-batch tiling."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from ....callib import triton_call


def dtype_code(dtype: tp.Any) -> int:
    """Map supported float dtypes to compact constexpr codes (0=f32, 1=bf16, 2=f16)."""
    dt = jnp.dtype(dtype)
    if dt == jnp.float32:
        return 0
    if dt == jnp.bfloat16:
        return 1
    if dt == jnp.float16:
        return 2
    raise ValueError(f"Unsupported Triton KDA dtype: {dt}")


@triton.jit
def _round_code(x, DTYPE_CODE: tl.constexpr):
    """Round an fp32 register value through a constexpr target float dtype."""
    if DTYPE_CODE == 1:
        return x.to(tl.bfloat16).to(tl.float32)
    if DTYPE_CODE == 2:
        return x.to(tl.float16).to(tl.float32)
    return x


@triton.jit
def _l2norm_1d(x, DTYPE_CODE: tl.constexpr):
    """Match XLA ``l2norm(x, eps=1e-6)`` including input-dtype rounding boundaries."""
    if DTYPE_CODE == 0:
        return x * (1.0 / tl.sqrt(tl.sum(x * x, axis=0) + 1e-6))
    sq = _round_code(x * x, DTYPE_CODE)
    total = _round_code(tl.sum(sq, axis=0), DTYPE_CODE)
    if DTYPE_CODE == 1:
        # Exact bfloat16 representation of 1e-6 (0x3586).
        den = _round_code(total + 9.98377799987793e-07, DTYPE_CODE)
    else:
        # Exact float16 representation of 1e-6 (17 * 2^-24).
        den = _round_code(total + 1.0132789611816406e-06, DTYPE_CODE)
    inv = _round_code(1.0 / tl.sqrt(den), DTYPE_CODE)
    return _round_code(x * inv, DTYPE_CODE)


@triton.jit
def _decode(
    Q,
    Key,
    Value,
    Beta,
    Decay,
    Pool,
    Indices,
    Valid,
    Initial,
    Out,
    NewPool,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    Q_DTYPE_CODE: tl.constexpr,
    K_DTYPE_CODE: tl.constexpr,
):
    rh = tl.program_id(0)
    row = rh // HEADS
    head = rh % HEADS
    cols = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    rh64 = rh.to(tl.int64)
    v_off = rh64 * V + cols.to(tl.int64)
    if Indices is None:
        slot = row
    else:
        slot = tl.load(Indices + row)
    invalid = (slot < 0) | (slot >= SLOTS)
    if Valid is not None:
        invalid = invalid | (tl.load(Valid + row) == 0)
    if invalid:
        tl.store(Out + v_off, 0.0, mask=cols < V)
        return

    channels = tl.arange(0, BLOCK_K)
    k_mask = channels < K
    k_off = rh64 * K + channels.to(tl.int64)
    q = tl.load(Q + k_off, mask=k_mask, other=0.0).to(tl.float32)
    key = tl.load(Key + k_off, mask=k_mask, other=0.0).to(tl.float32)
    if USE_QK_L2NORM:
        q = _l2norm_1d(q, Q_DTYPE_CODE)
        key = _l2norm_1d(key, K_DTYPE_CODE)
    q = q * SCALE
    g = tl.load(Decay + k_off, mask=k_mask, other=0.0).to(tl.float32)
    beta = tl.load(Beta + rh64).to(tl.float32)
    value = tl.load(Value + v_off, mask=cols < V, other=0.0).to(tl.float32)

    # Promote base pointer to int64 once (pool can exceed 2**31 elements), while
    # keeping intra-head [BLOCK_K, BLOCK_V] tile offsets in int32 (K * V <= 16384)
    # to halve address register pressure.
    base = (slot.to(tl.int64) * HEADS + head.to(tl.int64)) * (K * V)
    pool_ptr = NewPool + base
    offsets = channels[:, None] * V + cols[None, :]
    inside = k_mask[:, None] & (cols[None, :] < V)
    read = inside
    if Initial is not None:
        read = inside & (tl.load(Initial + row) != 0)
    # Read and write via the aliased NewPool pointer; keep readout in fp32.
    state = tl.load(pool_ptr + offsets, mask=read, other=0.0).to(tl.float32) * tl.exp(g)[:, None]
    delta = (value - tl.sum(state * key[:, None], axis=0)) * beta
    updated = state + key[:, None] * delta[None, :]
    result = tl.sum(updated * q[:, None], axis=0)
    tl.store(pool_ptr + offsets, updated.to(NewPool.dtype.element_ty), mask=inside)
    tl.store(Out + v_off, result, mask=cols < V)


@jax.named_scope("ejk_kda_decode")
def ragged_kda_decode_triton(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    recurrent_state: jax.Array,
    state_indices: jax.Array | None,
    valid: jax.Array | None,
    has_initial_state: jax.Array | None,
    *,
    use_qk_l2norm: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Alias the complete input pool; never allocate an uninitialized sparse output."""
    slots, heads, k, v = recurrent_state.shape
    rows = query.shape[0]
    if rows * heads <= 128:
        block_v = 16
    elif v <= 64:
        block_v = 64
    else:
        block_v = 32
    block_k = max(16, triton.next_power_of_2(k))
    num_warps = 2 if block_v == 16 else 4
    return triton_call(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        None if state_indices is None else state_indices.astype(jnp.int32),
        valid,
        has_initial_state,
        kernel=_decode,
        grid=(rows * heads, triton.cdiv(v, block_v)),
        out_shape=(
            jax.ShapeDtypeStruct(value.shape, jnp.float32),
            jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype),
        ),
        input_output_aliases={5: 1},
        name="ejkernel::triton::ragged_kda_decode",
        num_warps=num_warps,
        num_stages=1,
        SLOTS=slots,
        HEADS=heads,
        K=k,
        V=v,
        SCALE=k**-0.5,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        USE_QK_L2NORM=bool(use_qk_l2norm),
        Q_DTYPE_CODE=dtype_code(query.dtype),
        K_DTYPE_CODE=dtype_code(key.dtype),
    )


__all__ = ("_l2norm_1d", "_round_code", "dtype_code", "ragged_kda_decode_triton")
