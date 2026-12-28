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

"""Fused grouped GDR decode and race-free fused Qwen4 GDN conv + decode Triton kernels.

Eliminates full-pool XLA conv copies via two race-free paths:

- **Path 1 (``B * H_k >= 128``)**: One single Triton kernel (``_packed_gdn_fused``)
  with Grid ``(H_k, B)`` aliasing both ``conv_pool`` and ``recurrent_pool``. Each
  CTA owns a unique ``(b, kh)`` and all ``RATIO = H_v // H_k`` value heads of that
  group, computing Q/K conv + SiLU + L2-norm once in registers and updating its
  disjoint channels/heads in place.
- **Path 2 (``B * H_k < 128``)**: Two tiny race-free aliased kernels. Kernel 1
  (``ejk_gdn_conv_step``) aliases only ``conv_pool`` with Grid ``(cdiv(conv_dim, 128), B)``;
  Kernel 2 (``ejk_packed_gdn``) aliases only ``recurrent_pool`` with Grid
  ``(V // 16, H_v, B)`` fusing L2-norm + gates + grouped recurrence.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ....callib import triton_call


@triton.jit
def _gdn_conv_step_2d(
    ConvInput,
    ConvWeight,
    ConvPool,
    t_row_base,
    p_row_base,
    c,
    mask,
    keep,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    """Shift one conv window in place via the aliased ``ConvPool`` pointer and run depthwise conv + optional SiLU.

    Both read and write use the same aliased ``ConvPool`` pointer with data-dependent
    ``new_win``, making compiler load/store reordering impossible. Keeps post-conv
    activations in fp32 to match XLA GPU's elided ``y.astype(c_dtype).astype(fp32)``.
    """
    c64 = c.to(tl.int64)
    dc = tl.arange(0, PAD_DC)
    in_dc = dc < D_CONV
    old_mask = mask[:, None] & (dc[None, :] < D_CONV - 1) & keep
    old_offs = p_row_base + c64[:, None] * D_CONV + (dc[None, :] + 1).to(tl.int64)
    old_taps = tl.load(ConvPool + old_offs, mask=old_mask, other=0.0).to(tl.float32)
    x = tl.load(ConvInput + t_row_base + c64, mask=mask, other=0.0).to(tl.float32)
    new_win = tl.where(dc[None, :] == D_CONV - 1, x[:, None], old_taps)
    win_offs = p_row_base + c64[:, None] * D_CONV + dc[None, :].to(tl.int64)
    tl.store(ConvPool + win_offs, new_win.to(ConvPool.dtype.element_ty), mask=mask[:, None] & in_dc[None, :])
    w = tl.load(
        ConvWeight + c64[:, None] * D_CONV + dc[None, :].to(tl.int64),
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
    if APPLY_SILU:
        # Match XLA GPU's exact jax.nn.silu lowering (div.approx.f32 + libdevice.exp: 0/1M ULPs).
        return mixed / (1.0 + libdevice.exp(-mixed))
    return mixed


@triton.jit
def _grouped_decode(
    Q,
    K,
    Value,
    Beta,
    Decay,
    State,
    Out,
    NewState,
    RATIO: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_DECAY: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    """Dense grouped GDR decode: one CTA owns all ``D`` rows of ``BV`` adjacent state columns."""
    pid = tl.program_id(0)
    tiles_per_head = V // BV
    vh = (pid // tiles_per_head).to(tl.int64)
    kh = vh // RATIO
    rows = tl.arange(0, D)
    cols = (pid % tiles_per_head) * BV + tl.arange(0, BV)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    offsets = (vh * D + rows64[:, None]) * V + cols64[None, :]

    q = tl.load(Q + kh * D + rows64).to(tl.float32)
    k = tl.load(K + kh * D + rows64).to(tl.float32)
    if USE_QK_L2NORM:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6))
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6))
    q = q * SCALE
    v = tl.load(Value + vh * V + cols64).to(tl.float32)
    beta = tl.load(Beta + vh).to(tl.float32)
    state = tl.load(State + offsets).to(tl.float32)
    if HAS_DECAY:
        state = state * tl.exp(tl.load(Decay + vh).to(tl.float32))

    memory = tl.sum(state * k[:, None], axis=0)
    delta = (v - memory) * beta
    updated = state + k[:, None] * delta[None, :]
    output = tl.sum(updated * q[:, None], axis=0)
    tl.store(NewState + offsets, updated)
    tl.store(Out + vh * V + cols64, output)


@triton.jit
def _packed_gdn_fused(
    ConvInput,
    BRaw,
    ARaw,
    ConvWeight,
    ConvPool,
    RecPool,
    ALog,
    DtBias,
    Slots,
    Init,
    Out,
    NewConvPool,
    NewRecPool,
    SLOTS: tl.constexpr,
    N_KQ: tl.constexpr,
    N_V: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    CONV_DIM: tl.constexpr,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    BV: tl.constexpr,
    NUM_V_TILES: tl.constexpr,
    SCALE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    """Path 1 fused packed GDN kernel: Grid ``(N_KQ, B)``, aliasing both pools race-free."""
    kh = tl.program_id(0)
    b = tl.program_id(1)
    b64 = b.to(tl.int64)
    slot = tl.load(Slots + b)

    if (slot < 0) | (slot >= SLOTS):
        for r in range(0, RATIO):
            vh64 = (kh * RATIO + r).to(tl.int64)
            out_head_base = (b64 * N_V + vh64) * V
            for vt in range(0, NUM_V_TILES):
                cols = vt * BV + tl.arange(0, BV)
                tl.store(Out + out_head_base + cols.to(tl.int64), 0.0)
        return

    slot64 = slot.to(tl.int64)
    keep = tl.load(Init + b) != 0
    key_dim = N_KQ * D
    conv_t_row = b64 * CONV_DIM
    conv_p_row = slot64 * CONV_DIM * D_CONV
    rows = tl.arange(0, D)
    rows64 = rows.to(tl.int64)

    cq = kh * D + rows
    ck = key_dim + kh * D + rows
    q = _gdn_conv_step_2d(
        ConvInput,
        ConvWeight,
        NewConvPool,
        conv_t_row,
        conv_p_row,
        cq,
        cq < CONV_DIM,
        keep,
        D_CONV=D_CONV,
        PAD_DC=PAD_DC,
        APPLY_SILU=APPLY_SILU,
    )
    k = _gdn_conv_step_2d(
        ConvInput,
        ConvWeight,
        NewConvPool,
        conv_t_row,
        conv_p_row,
        ck,
        ck < CONV_DIM,
        keep,
        D_CONV=D_CONV,
        PAD_DC=PAD_DC,
        APPLY_SILU=APPLY_SILU,
    )
    if USE_QK_L2NORM:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6))
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6))
    q = q * SCALE

    for r in range(0, RATIO):
        vh = kh * RATIO + r
        vh64 = vh.to(tl.int64)
        gate_off = b64 * N_V + vh64
        beta = 1.0 / (1.0 + libdevice.exp(-tl.load(BRaw + gate_off).to(tl.float32)))
        x_sp = tl.load(ARaw + gate_off).to(tl.float32) + tl.load(DtBias + vh64).to(tl.float32)
        softplus = tl.maximum(x_sp, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(x_sp)))
        exp_g = libdevice.exp(-libdevice.exp(tl.load(ALog + vh64).to(tl.float32)) * softplus)

        rec_head_base = (slot64 * N_V + vh64) * D * V
        out_head_base = (b64 * N_V + vh64) * V
        for vt in range(0, NUM_V_TILES):
            cols = vt * BV + tl.arange(0, BV)
            cols64 = cols.to(tl.int64)
            cv = 2 * key_dim + vh * V + cols
            v = _gdn_conv_step_2d(
                ConvInput,
                ConvWeight,
                NewConvPool,
                conv_t_row,
                conv_p_row,
                cv,
                cv < CONV_DIM,
                keep,
                D_CONV=D_CONV,
                PAD_DC=PAD_DC,
                APPLY_SILU=APPLY_SILU,
            )
            rec_off = rec_head_base + rows64[:, None] * V + cols64[None, :]
            state = tl.load(NewRecPool + rec_off, mask=keep, other=0.0).to(tl.float32) * exp_g
            memory = tl.sum(state * k[:, None], axis=0)
            delta = (v - memory) * beta
            updated = state + k[:, None] * delta[None, :]
            output = tl.sum(updated * q[:, None], axis=0)
            tl.store(NewRecPool + rec_off, updated)
            tl.store(Out + out_head_base + cols64, output)


@triton.jit
def _gdn_conv_step(
    ConvInput,
    ConvWeight,
    ConvPool,
    Slots,
    Init,
    PostConv,
    NewConvPool,
    SLOTS: tl.constexpr,
    CONV_DIM: tl.constexpr,
    D_CONV: tl.constexpr,
    PAD_DC: tl.constexpr,
    BLOCK_C: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    """Path 2 Kernel 1: Grid ``(cdiv(CONV_DIM, BLOCK_C), B)``, aliasing only ``conv_pool``."""
    c_block = tl.program_id(0)
    b = tl.program_id(1)
    c = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM
    c64 = c.to(tl.int64)
    b64 = b.to(tl.int64)
    slot = tl.load(Slots + b)

    if (slot < 0) | (slot >= SLOTS):
        zeros = tl.zeros([BLOCK_C], dtype=tl.float32).to(PostConv.dtype.element_ty)
        tl.store(PostConv + b64 * CONV_DIM + c64, zeros, mask=mask)
        return

    slot64 = slot.to(tl.int64)
    keep = tl.load(Init + b) != 0
    y = _gdn_conv_step_2d(
        ConvInput,
        ConvWeight,
        NewConvPool,
        b64 * CONV_DIM,
        slot64 * CONV_DIM * D_CONV,
        c,
        mask,
        keep,
        D_CONV=D_CONV,
        PAD_DC=PAD_DC,
        APPLY_SILU=APPLY_SILU,
    )
    tl.store(PostConv + b64 * CONV_DIM + c64, y.to(PostConv.dtype.element_ty), mask=mask)


@triton.jit
def _packed_gdn_from_conv(
    PostConv,
    BRaw,
    ARaw,
    RecPool,
    ALog,
    DtBias,
    Slots,
    Init,
    Out,
    NewRecPool,
    SLOTS: tl.constexpr,
    N_KQ: tl.constexpr,
    N_V: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    """Path 2 Kernel 2: Grid ``(V // BV, N_V, B)``, aliasing only ``recurrent_pool``."""
    vt = tl.program_id(0)
    vh = tl.program_id(1)
    b = tl.program_id(2)
    b64 = b.to(tl.int64)
    vh64 = vh.to(tl.int64)
    cols = vt * BV + tl.arange(0, BV)
    cols64 = cols.to(tl.int64)
    out_head_base = (b64 * N_V + vh64) * V

    slot = tl.load(Slots + b)
    if (slot < 0) | (slot >= SLOTS):
        tl.store(Out + out_head_base + cols64, 0.0)
        return

    slot64 = slot.to(tl.int64)
    keep = tl.load(Init + b) != 0
    kh64 = (vh // RATIO).to(tl.int64)
    key_dim = N_KQ * D
    rows = tl.arange(0, D)
    rows64 = rows.to(tl.int64)
    conv_row = b64 * CONV_DIM

    q = tl.load(PostConv + conv_row + kh64 * D + rows64).to(tl.float32)
    k = tl.load(PostConv + conv_row + key_dim + kh64 * D + rows64).to(tl.float32)
    if USE_QK_L2NORM:
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6))
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6))
    q = q * SCALE
    v = tl.load(PostConv + conv_row + 2 * key_dim + vh64 * V + cols64).to(tl.float32)

    gate_off = b64 * N_V + vh64
    beta = 1.0 / (1.0 + libdevice.exp(-tl.load(BRaw + gate_off).to(tl.float32)))
    x_sp = tl.load(ARaw + gate_off).to(tl.float32) + tl.load(DtBias + vh64).to(tl.float32)
    softplus = tl.maximum(x_sp, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(x_sp)))
    exp_g = libdevice.exp(-libdevice.exp(tl.load(ALog + vh64).to(tl.float32)) * softplus)

    rec_off = ((slot64 * N_V + vh64) * D + rows64[:, None]) * V + cols64[None, :]
    state = tl.load(NewRecPool + rec_off, mask=keep, other=0.0).to(tl.float32) * exp_g
    memory = tl.sum(state * k[:, None], axis=0)
    delta = (v - memory) * beta
    updated = state + k[:, None] * delta[None, :]
    output = tl.sum(updated * q[:, None], axis=0)
    tl.store(NewRecPool + rec_off, updated)
    tl.store(Out + out_head_base + cols64, output)


@jax.named_scope("ejk_grouped_gdr")
def fwd_triton_impl(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None,
    recurrent_state: jax.Array,
    *,
    use_qk_l2norm: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-token dense grouped decode with adaptive small-batch ``BLOCK_V``."""
    batch, k_heads, dim = query.shape
    _, value_heads, _, width = recurrent_state.shape
    block_v = 16 if batch * value_heads <= 256 else 32
    num_warps = 2 if block_v == 16 else 4
    return triton_call(
        query,
        key,
        value,
        beta,
        decay if decay is not None else beta,
        recurrent_state,
        kernel=_grouped_decode,
        out_shape=(
            jax.ShapeDtypeStruct((batch, value_heads, width), recurrent_state.dtype),
            jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype),
        ),
        name="ejkernel::triton::gated_delta_rule_grouped_decode",
        grid=(batch * value_heads * (width // block_v),),
        num_warps=num_warps,
        num_stages=1,
        RATIO=value_heads // k_heads,
        D=dim,
        V=width,
        BV=block_v,
        SCALE=dim**-0.5,
        HAS_DECAY=decay is not None,
        USE_QK_L2NORM=bool(use_qk_l2norm),
    )


@jax.named_scope("ejk_packed_gdn")
def _launch_packed_gdn_fused(
    conv_input: jax.Array,
    b_raw: jax.Array,
    a_raw: jax.Array,
    conv_weight: jax.Array,
    conv_pool: jax.Array,
    recurrent_pool: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    slots: jax.Array,
    init: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool,
    apply_silu: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    batch, conv_dim = conv_input.shape
    d_conv = conv_weight.shape[1]
    pad_dc = max(2, triton.next_power_of_2(d_conv))
    num_slots = min(conv_pool.shape[0], recurrent_pool.shape[0])
    block_v = 32
    return triton_call(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        A_log,
        dt_bias,
        slots,
        init,
        kernel=_packed_gdn_fused,
        out_shape=(
            jax.ShapeDtypeStruct((batch, n_v, d_v), jnp.float32),
            jax.ShapeDtypeStruct(conv_pool.shape, conv_pool.dtype),
            jax.ShapeDtypeStruct(recurrent_pool.shape, recurrent_pool.dtype),
        ),
        input_output_aliases={4: 1, 5: 2},
        name="ejkernel::triton::ragged_gdn_conv_decode",
        grid=(n_kq, batch),
        num_warps=4,
        num_stages=1,
        SLOTS=num_slots,
        N_KQ=n_kq,
        N_V=n_v,
        RATIO=n_v // n_kq,
        D=d_k,
        V=d_v,
        CONV_DIM=conv_dim,
        D_CONV=d_conv,
        PAD_DC=pad_dc,
        BV=block_v,
        NUM_V_TILES=d_v // block_v,
        SCALE=d_k**-0.5,
        USE_QK_L2NORM=bool(use_qk_l2norm),
        APPLY_SILU=bool(apply_silu),
    )


@jax.named_scope("ejk_gdn_conv_step")
def _launch_gdn_conv_step(
    conv_input: jax.Array,
    conv_weight: jax.Array,
    conv_pool: jax.Array,
    slots: jax.Array,
    init: jax.Array,
    *,
    num_slots: int,
    apply_silu: bool,
) -> tuple[jax.Array, jax.Array]:
    batch, conv_dim = conv_input.shape
    d_conv = conv_weight.shape[1]
    pad_dc = max(2, triton.next_power_of_2(d_conv))
    block_c = 128
    return triton_call(
        conv_input,
        conv_weight,
        conv_pool,
        slots,
        init,
        kernel=_gdn_conv_step,
        out_shape=(
            jax.ShapeDtypeStruct((batch, conv_dim), jnp.float32),
            jax.ShapeDtypeStruct(conv_pool.shape, conv_pool.dtype),
        ),
        input_output_aliases={2: 1},
        name="ejkernel::triton::ragged_gdn_conv_step",
        grid=(triton.cdiv(conv_dim, block_c), batch),
        num_warps=4,
        num_stages=1,
        SLOTS=num_slots,
        CONV_DIM=conv_dim,
        D_CONV=d_conv,
        PAD_DC=pad_dc,
        BLOCK_C=block_c,
        APPLY_SILU=bool(apply_silu),
    )


@jax.named_scope("ejk_packed_gdn")
def _launch_packed_gdn_from_conv(
    post_conv: jax.Array,
    b_raw: jax.Array,
    a_raw: jax.Array,
    recurrent_pool: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    slots: jax.Array,
    init: jax.Array,
    *,
    num_slots: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool,
) -> tuple[jax.Array, jax.Array]:
    batch, conv_dim = post_conv.shape
    block_v = 16
    return triton_call(
        post_conv,
        b_raw,
        a_raw,
        recurrent_pool,
        A_log,
        dt_bias,
        slots,
        init,
        kernel=_packed_gdn_from_conv,
        out_shape=(
            jax.ShapeDtypeStruct((batch, n_v, d_v), jnp.float32),
            jax.ShapeDtypeStruct(recurrent_pool.shape, recurrent_pool.dtype),
        ),
        input_output_aliases={3: 1},
        name="ejkernel::triton::ragged_gdn_conv_decode",
        grid=(d_v // block_v, n_v, batch),
        num_warps=2,
        num_stages=1,
        SLOTS=num_slots,
        N_KQ=n_kq,
        N_V=n_v,
        RATIO=n_v // n_kq,
        D=d_k,
        V=d_v,
        CONV_DIM=conv_dim,
        BV=block_v,
        SCALE=d_k**-0.5,
        USE_QK_L2NORM=bool(use_qk_l2norm),
    )


def packed_gdn_conv_decode_triton(
    conv_input: jax.Array,
    b_raw: jax.Array,
    a_raw: jax.Array,
    conv_weight: jax.Array,
    conv_pool: jax.Array,
    recurrent_pool: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    token_slots: jax.Array,
    token_init: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool,
    apply_silu: bool,
    c_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dispatch Path 1 (1 fused kernel, ``B*H_k >= 128``) or Path 2 (2 aliased kernels, ``B*H_k < 128``)."""
    del c_dtype  # XLA GPU elides y.astype(c_dtype).astype(fp32) inside the fused conv+recurrence.
    batch = conv_input.shape[0]
    b_2d = b_raw.reshape(batch, n_v)
    a_2d = a_raw.reshape(batch, n_v)
    slots = token_slots.astype(jnp.int32)
    init = token_init.astype(jnp.bool_)

    if batch * n_kq >= 128:
        return _launch_packed_gdn_fused(
            conv_input,
            b_2d,
            a_2d,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            slots,
            init,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
        )

    num_slots = min(conv_pool.shape[0], recurrent_pool.shape[0])
    post_conv, new_conv_pool = _launch_gdn_conv_step(
        conv_input,
        conv_weight,
        conv_pool,
        slots,
        init,
        num_slots=num_slots,
        apply_silu=apply_silu,
    )
    out, new_rec_pool = _launch_packed_gdn_from_conv(
        post_conv,
        b_2d,
        a_2d,
        recurrent_pool,
        A_log,
        dt_bias,
        slots,
        init,
        num_slots=num_slots,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        use_qk_l2norm=use_qk_l2norm,
    )
    return out, new_conv_pool, new_rec_pool


__all__ = ("fwd_triton_impl", "packed_gdn_conv_decode_triton")
