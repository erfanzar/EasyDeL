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

"""Race-free fused Triton kernels for ``ragged_kda_conv_decode``.

Two execution paths eliminate full-pool conv copies while keeping SM utilization high:

- **Path 1 (``T * H >= 128``)**: One single Triton kernel with Grid ``(H, T)``
  aliasing all four pools ``(q_pool, k_pool, v_pool, recurrent_state)``. Each CTA
  owns a unique ``(h, t)`` and advancing tokens map to distinct slots, so no two
  CTAs ever touch the same ``(slot, h)`` in any pool.
- **Path 2 (``T * H < 128``, e.g. ``T=1, H=64``)**: Two race-free aliased kernels.
  Kernel 1 (``ejk_kda_conv_step``) aliases only ``(q_pool, k_pool, v_pool)`` with
  Grid ``(cdiv(max_dim, 128), 3, T)`` to saturate SMs during conv; Kernel 2
  (``ejk_kda_decode``) aliases only ``recurrent_state`` with ``BLOCK_V=16``
  (512 CTAs at ``T=1, H=64, V=128``).
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ....callib import triton_call
from ..._xla.ragged_kda._xla_impl import conv_compute_dtype
from ..ragged_kda_decode._triton_impl_fwd import _l2norm_1d, _round_code, dtype_code, ragged_kda_decode_triton

_SUPPORTED_ACTIVATION_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
_SUPPORTED_STATE_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))


def unsupported_reason(
    query: tp.Any,
    key: tp.Any,
    value: tp.Any,
    beta: tp.Any,
    decay: tp.Any,
    conv_weights: tp.Sequence[tp.Any],
    conv_pools: tp.Sequence[tp.Any],
    recurrent_state: tp.Any,
    conv_dtype: tp.Any,
) -> str | None:
    """Return a short reason if Triton ``ragged_kda_conv_decode`` cannot run this call, else ``None``."""
    num_tokens = int(query.shape[0])
    num_heads = int(beta.shape[-1])
    num_slots = int(recurrent_state.shape[0])
    if num_heads < 1 or num_tokens < 1 or num_slots < 1:
        return "Triton ragged_kda_conv_decode requires positive token, head and slot counts"
    head_dim = int(query.shape[-1]) // num_heads
    v_dim = int(value.shape[-1]) // num_heads
    if min(head_dim, v_dim) < 1 or max(head_dim, v_dim) > 128:
        return f"head dimensions ({head_dim}, {v_dim}) must be in [1, 128]"
    d_conv = int(conv_weights[0].shape[-1])
    if d_conv < 1 or d_conv > 8:
        return f"d_conv={d_conv} must be in [1, 8]"
    if num_slots >= 2**31 or num_tokens * num_heads >= 2**31:
        return "slot and token-head indices must fit in int32"
    if jnp.dtype(recurrent_state.dtype) not in _SUPPORTED_STATE_DTYPES:
        return f"recurrent_state dtype {jnp.dtype(recurrent_state.dtype).name} is not bfloat16 or float32"
    resolved_conv = jnp.dtype(conv_dtype)
    for arr_dtype in (
        query.dtype,
        key.dtype,
        value.dtype,
        beta.dtype,
        decay.dtype,
        *(w.dtype for w in conv_weights),
        *(p.dtype for p in conv_pools),
        resolved_conv,
    ):
        if jnp.dtype(arr_dtype) not in _SUPPORTED_ACTIVATION_DTYPES:
            return f"dtype {jnp.dtype(arr_dtype).name} is not bfloat16, float16 or float32"
    return None


@triton.jit
def _conv_step_2d(
    Stream,
    Weight,
    Pool,
    t_row_base,
    p_row_base,
    c,
    mask,
    keep,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    COMPUTE_CODE: tl.constexpr,
    CONV_DTYPE_CODE: tl.constexpr,
    ROUND_OUT: tl.constexpr,
):
    """Shift one conv window in place through the aliased ``Pool`` pointer and apply depthwise conv + SiLU.

    Reads all ``D_CONV - 1`` carried taps from ``Pool`` before forming ``new_win`` and
    storing back via the exact same ``Pool`` pointer, so LLVM alias analysis cannot
    reorder stores ahead of reads.
    """
    c64 = c.to(tl.int64)
    dc = tl.arange(0, PAD_DC)
    in_dc = dc < D_CONV
    old_mask = mask[:, None] & (dc[None, :] < D_CONV - 1) & keep
    old_offs = p_row_base + c64[:, None] * D_CONV + (dc[None, :] + 1).to(tl.int64)
    old_taps = tl.load(Pool + old_offs, mask=old_mask, other=0.0).to(tl.float32)
    x = tl.load(Stream + t_row_base + c64, mask=mask, other=0.0).to(tl.float32)
    new_win = tl.where(dc[None, :] == D_CONV - 1, x[:, None], old_taps)
    new_win = _round_code(new_win, COMPUTE_CODE)
    win_offs = p_row_base + c64[:, None] * D_CONV + dc[None, :].to(tl.int64)
    tl.store(Pool + win_offs, new_win.to(Pool.dtype.element_ty), mask=mask[:, None] & in_dc[None, :])
    w = tl.load(
        Weight + c64[:, None] * D_CONV + dc[None, :].to(tl.int64),
        mask=mask[:, None] & in_dc[None, :],
        other=0.0,
    ).to(tl.float32)
    # Match XLA's sequential left-to-right tap accumulation in registers after coalesced 2D loads.
    tap0 = tl.sum(tl.where(dc[None, :] == 0, new_win, 0.0), axis=1)
    w0 = tl.sum(tl.where(dc[None, :] == 0, w, 0.0), axis=1)
    mixed = tap0 * w0
    for j in tl.static_range(1, D_CONV):
        tap_j = tl.sum(tl.where(dc[None, :] == j, new_win, 0.0), axis=1)
        w_j = tl.sum(tl.where(dc[None, :] == j, w, 0.0), axis=1)
        mixed = mixed + tap_j * w_j
    # Match XLA GPU's exact jax.nn.silu lowering (div.approx.f32 + libdevice.exp: 0/1M ULPs).
    y = mixed / (1.0 + libdevice.exp(-mixed))
    if ROUND_OUT:
        y = _round_code(y, COMPUTE_CODE)
        if CONV_DTYPE_CODE != COMPUTE_CODE:
            y = _round_code(y, CONV_DTYPE_CODE)
    return tl.where(mask, y, 0.0)


@triton.jit
def _kda_conv_decode_fused(
    Q,
    Key,
    Value,
    Beta,
    Decay,
    QW,
    KW,
    VW,
    QPool,
    KPool,
    VPool,
    RecPool,
    Slots,
    Init,
    Out,
    NewQPool,
    NewKPool,
    NewVPool,
    NewRecPool,
    SLOTS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_V_TILES: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    Q_COMPUTE_CODE: tl.constexpr,
    K_COMPUTE_CODE: tl.constexpr,
    V_COMPUTE_CODE: tl.constexpr,
    CONV_DTYPE_CODE: tl.constexpr,
):
    """Path 1 fused kernel: Grid ``(HEADS, T)``, aliasing all four pools race-free."""
    h = tl.program_id(0)
    t = tl.program_id(1)
    t64 = t.to(tl.int64)
    h64 = h.to(tl.int64)
    out_base = (t64 * HEADS + h64) * V

    slot = tl.load(Slots + t)
    if (slot < 0) | (slot >= SLOTS):
        for v_tile in range(0, NUM_V_TILES):
            cols = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)
            tl.store(Out + out_base + cols.to(tl.int64), 0.0, mask=cols < V)
        return

    slot64 = slot.to(tl.int64)
    keep = tl.load(Init + t) != 0
    key_dim = HEADS * K
    val_dim = HEADS * V
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    ck = h * K + k_offs

    q_t_row = t64 * key_dim
    q_p_row = slot64 * key_dim * D_CONV
    q = _conv_step_2d(
        Q,
        QW,
        NewQPool,
        q_t_row,
        q_p_row,
        ck,
        k_mask,
        keep,
        D_CONV=D_CONV,
        PAD_DC=PAD_DC,
        COMPUTE_CODE=Q_COMPUTE_CODE,
        CONV_DTYPE_CODE=CONV_DTYPE_CODE,
        ROUND_OUT=USE_QK_L2NORM,
    )
    k = _conv_step_2d(
        Key,
        KW,
        NewKPool,
        q_t_row,
        q_p_row,
        ck,
        k_mask,
        keep,
        D_CONV=D_CONV,
        PAD_DC=PAD_DC,
        COMPUTE_CODE=K_COMPUTE_CODE,
        CONV_DTYPE_CODE=CONV_DTYPE_CODE,
        ROUND_OUT=True,
    )
    if USE_QK_L2NORM:
        q = _l2norm_1d(q, CONV_DTYPE_CODE)
        k = _l2norm_1d(k, CONV_DTYPE_CODE)
    q = q * SCALE

    beta = tl.load(Beta + t64 * HEADS + h64).to(tl.float32)
    g = tl.load(Decay + (t64 * HEADS + h64) * K + k_offs.to(tl.int64), mask=k_mask, other=0.0).to(tl.float32)
    eg = libdevice.exp(g)

    v_t_row = t64 * val_dim
    v_p_row = slot64 * val_dim * D_CONV
    rec_base = (slot64 * HEADS + h64) * (K * V)
    rec_ptr = NewRecPool + rec_base

    for v_tile in range(0, NUM_V_TILES):
        cols = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = cols < V
        cv = h * V + cols
        v = _conv_step_2d(
            Value,
            VW,
            NewVPool,
            v_t_row,
            v_p_row,
            cv,
            v_mask,
            keep,
            D_CONV=D_CONV,
            PAD_DC=PAD_DC,
            COMPUTE_CODE=V_COMPUTE_CODE,
            CONV_DTYPE_CODE=CONV_DTYPE_CODE,
            ROUND_OUT=True,
        )
        offsets = k_offs[:, None] * V + cols[None, :]
        inside = k_mask[:, None] & v_mask[None, :]
        read_rec = inside & keep
        state = tl.load(rec_ptr + offsets, mask=read_rec, other=0.0).to(tl.float32) * eg[:, None]
        delta = (v - tl.sum(state * k[:, None], axis=0)) * beta
        updated = state + k[:, None] * delta[None, :]
        o = tl.sum(updated * q[:, None], axis=0)
        tl.store(rec_ptr + offsets, updated.to(NewRecPool.dtype.element_ty), mask=inside)
        tl.store(Out + out_base + cols.to(tl.int64), o, mask=v_mask)


@triton.jit
def _kda_conv_step(
    Q,
    Key,
    Value,
    QW,
    KW,
    VW,
    QPool,
    KPool,
    VPool,
    Slots,
    Init,
    QOut,
    KOut,
    VOut,
    NewQPool,
    NewKPool,
    NewVPool,
    SLOTS: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VAL_DIM: tl.constexpr,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    BLOCK_C: tl.constexpr,
    Q_COMPUTE_CODE: tl.constexpr,
    K_COMPUTE_CODE: tl.constexpr,
    V_COMPUTE_CODE: tl.constexpr,
    CONV_DTYPE_CODE: tl.constexpr,
    ROUND_Q_OUT: tl.constexpr,
):
    """Path 2 Kernel 1: Grid ``(cdiv(max_dim, BLOCK_C), 3, T)``, aliasing only conv pools."""
    c_block = tl.program_id(0)
    stream_id = tl.program_id(1)
    t = tl.program_id(2)
    c0 = c_block * BLOCK_C
    c = c0 + tl.arange(0, BLOCK_C)
    c64 = c.to(tl.int64)
    t64 = t.to(tl.int64)

    slot = tl.load(Slots + t)
    invalid = (slot < 0) | (slot >= SLOTS)
    slot64 = slot.to(tl.int64)
    keep = tl.load(Init + t) != 0

    if stream_id == 0:
        if c0 < KEY_DIM:
            mask = c < KEY_DIM
            if invalid:
                zeros = tl.zeros([BLOCK_C], dtype=tl.float32).to(QOut.dtype.element_ty)
                tl.store(QOut + t64 * KEY_DIM + c64, zeros, mask=mask)
            else:
                y = _conv_step_2d(
                    Q,
                    QW,
                    NewQPool,
                    t64 * KEY_DIM,
                    slot64 * KEY_DIM * D_CONV,
                    c,
                    mask,
                    keep,
                    D_CONV=D_CONV,
                    PAD_DC=PAD_DC,
                    COMPUTE_CODE=Q_COMPUTE_CODE,
                    CONV_DTYPE_CODE=CONV_DTYPE_CODE,
                    ROUND_OUT=ROUND_Q_OUT,
                )
                tl.store(QOut + t64 * KEY_DIM + c64, y.to(QOut.dtype.element_ty), mask=mask)
    elif stream_id == 1:
        if c0 < KEY_DIM:
            mask = c < KEY_DIM
            if invalid:
                zeros = tl.zeros([BLOCK_C], dtype=tl.float32).to(KOut.dtype.element_ty)
                tl.store(KOut + t64 * KEY_DIM + c64, zeros, mask=mask)
            else:
                y = _conv_step_2d(
                    Key,
                    KW,
                    NewKPool,
                    t64 * KEY_DIM,
                    slot64 * KEY_DIM * D_CONV,
                    c,
                    mask,
                    keep,
                    D_CONV=D_CONV,
                    PAD_DC=PAD_DC,
                    COMPUTE_CODE=K_COMPUTE_CODE,
                    CONV_DTYPE_CODE=CONV_DTYPE_CODE,
                    ROUND_OUT=True,
                )
                tl.store(KOut + t64 * KEY_DIM + c64, y.to(KOut.dtype.element_ty), mask=mask)
    else:
        if c0 < VAL_DIM:
            mask = c < VAL_DIM
            if invalid:
                zeros = tl.zeros([BLOCK_C], dtype=tl.float32).to(VOut.dtype.element_ty)
                tl.store(VOut + t64 * VAL_DIM + c64, zeros, mask=mask)
            else:
                y = _conv_step_2d(
                    Value,
                    VW,
                    NewVPool,
                    t64 * VAL_DIM,
                    slot64 * VAL_DIM * D_CONV,
                    c,
                    mask,
                    keep,
                    D_CONV=D_CONV,
                    PAD_DC=PAD_DC,
                    COMPUTE_CODE=V_COMPUTE_CODE,
                    CONV_DTYPE_CODE=CONV_DTYPE_CODE,
                    ROUND_OUT=True,
                )
                tl.store(VOut + t64 * VAL_DIM + c64, y.to(VOut.dtype.element_ty), mask=mask)


@jax.named_scope("ejk_kda_conv_decode")
def _launch_fused(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    conv_weights: tuple[jax.Array, jax.Array, jax.Array],
    conv_pools: tuple[jax.Array, jax.Array, jax.Array],
    recurrent_state: jax.Array,
    slots: jax.Array,
    init: jax.Array,
    *,
    conv_dtype: jnp.dtype,
    use_qk_l2norm: bool,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    num_tokens = query.shape[0]
    num_slots, num_heads, head_dim, v_dim = recurrent_state.shape
    d_conv = conv_weights[0].shape[-1]
    pad_dc = max(2, triton.next_power_of_2(d_conv))
    block_k = max(16, triton.next_power_of_2(head_dim))
    block_v = 32 if v_dim > 32 else max(16, triton.next_power_of_2(v_dim))
    num_v_tiles = triton.cdiv(v_dim, block_v)
    qw, kw, vw = conv_weights
    qp, kp, vp = conv_pools

    out, new_qp, new_kp, new_vp, new_rec = triton_call(
        query,
        key,
        value,
        beta,
        decay,
        qw,
        kw,
        vw,
        qp,
        kp,
        vp,
        recurrent_state,
        slots,
        init,
        kernel=_kda_conv_decode_fused,
        grid=(num_heads, num_tokens),
        out_shape=(
            jax.ShapeDtypeStruct((num_tokens, num_heads, v_dim), jnp.float32),
            jax.ShapeDtypeStruct(qp.shape, qp.dtype),
            jax.ShapeDtypeStruct(kp.shape, kp.dtype),
            jax.ShapeDtypeStruct(vp.shape, vp.dtype),
            jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype),
        ),
        input_output_aliases={8: 1, 9: 2, 10: 3, 11: 4},
        name="ejkernel::triton::ragged_kda_conv_decode",
        num_warps=4,
        num_stages=1,
        SLOTS=num_slots,
        HEADS=num_heads,
        K=head_dim,
        V=v_dim,
        D_CONV=d_conv,
        PAD_DC=pad_dc,
        SCALE=head_dim**-0.5,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        NUM_V_TILES=num_v_tiles,
        USE_QK_L2NORM=bool(use_qk_l2norm),
        Q_COMPUTE_CODE=dtype_code(conv_compute_dtype(query.dtype, qp.dtype)),
        K_COMPUTE_CODE=dtype_code(conv_compute_dtype(key.dtype, kp.dtype)),
        V_COMPUTE_CODE=dtype_code(conv_compute_dtype(value.dtype, vp.dtype)),
        CONV_DTYPE_CODE=dtype_code(conv_dtype),
    )
    return out, (new_qp, new_kp, new_vp, new_rec)


@jax.named_scope("ejk_kda_conv_step")
def _launch_conv_step(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    conv_weights: tuple[jax.Array, jax.Array, jax.Array],
    conv_pools: tuple[jax.Array, jax.Array, jax.Array],
    slots: jax.Array,
    init: jax.Array,
    *,
    conv_dtype: jnp.dtype,
    use_qk_l2norm: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    num_tokens, key_dim = query.shape
    val_dim = value.shape[1]
    qw, kw, vw = conv_weights
    qp, kp, vp = conv_pools
    num_slots = qp.shape[0]
    d_conv = qw.shape[-1]
    pad_dc = max(2, triton.next_power_of_2(d_conv))
    block_c = 128
    # When use_qk_l2norm=False, XLA GPU fuses q's conv directly into the fp32 readout
    # (eliding q's f32->bf16->f32 cast), while materializing k and v in conv_dtype.
    q_out_dtype = conv_dtype if use_qk_l2norm else jnp.float32

    return triton_call(
        query,
        key,
        value,
        qw,
        kw,
        vw,
        qp,
        kp,
        vp,
        slots,
        init,
        kernel=_kda_conv_step,
        grid=(triton.cdiv(max(key_dim, val_dim), block_c), 3, num_tokens),
        out_shape=(
            jax.ShapeDtypeStruct(query.shape, q_out_dtype),
            jax.ShapeDtypeStruct(key.shape, conv_dtype),
            jax.ShapeDtypeStruct(value.shape, conv_dtype),
            jax.ShapeDtypeStruct(qp.shape, qp.dtype),
            jax.ShapeDtypeStruct(kp.shape, kp.dtype),
            jax.ShapeDtypeStruct(vp.shape, vp.dtype),
        ),
        input_output_aliases={6: 3, 7: 4, 8: 5},
        name="ejkernel::triton::ragged_kda_conv_step",
        num_warps=4,
        num_stages=1,
        SLOTS=num_slots,
        KEY_DIM=key_dim,
        VAL_DIM=val_dim,
        D_CONV=d_conv,
        PAD_DC=pad_dc,
        BLOCK_C=block_c,
        Q_COMPUTE_CODE=dtype_code(conv_compute_dtype(query.dtype, qp.dtype)),
        K_COMPUTE_CODE=dtype_code(conv_compute_dtype(key.dtype, kp.dtype)),
        V_COMPUTE_CODE=dtype_code(conv_compute_dtype(value.dtype, vp.dtype)),
        CONV_DTYPE_CODE=dtype_code(conv_dtype),
        ROUND_Q_OUT=bool(use_qk_l2norm),
    )


def ragged_kda_conv_decode_triton(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    conv_weights: tuple[jax.Array, jax.Array, jax.Array],
    conv_pools: tuple[jax.Array, jax.Array, jax.Array],
    recurrent_state: jax.Array,
    token_slots: jax.Array,
    token_init: jax.Array,
    *,
    conv_dtype: jnp.dtype,
    use_qk_l2norm: bool = True,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Dispatch Path 1 (1 fused kernel, ``T*H >= 128``) or Path 2 (2 aliased kernels, ``T*H < 128``)."""
    num_tokens = query.shape[0]
    _, num_heads, head_dim, v_dim = recurrent_state.shape
    slots = jnp.asarray(token_slots, dtype=jnp.int32)
    init = jnp.asarray(token_init, dtype=jnp.bool_)

    if num_tokens * num_heads >= 128:
        return _launch_fused(
            query,
            key,
            value,
            beta,
            decay,
            conv_weights,
            conv_pools,
            recurrent_state,
            slots,
            init,
            conv_dtype=conv_dtype,
            use_qk_l2norm=use_qk_l2norm,
        )

    q_out, k_out, v_out, new_qp, new_kp, new_vp = _launch_conv_step(
        query,
        key,
        value,
        conv_weights,
        conv_pools,
        slots,
        init,
        conv_dtype=conv_dtype,
        use_qk_l2norm=use_qk_l2norm,
    )
    with jax.named_scope("ejk_kda_conv_decode"):
        out, new_rec = ragged_kda_decode_triton(
            q_out.reshape(num_tokens, num_heads, head_dim),
            k_out.reshape(num_tokens, num_heads, head_dim),
            v_out.reshape(num_tokens, num_heads, v_dim),
            beta,
            decay,
            recurrent_state,
            slots,
            None,
            init,
            use_qk_l2norm=use_qk_l2norm,
        )
    return out, (new_qp, new_kp, new_vp, new_rec)


__all__ = ("ragged_kda_conv_decode_triton", "unsupported_reason")
