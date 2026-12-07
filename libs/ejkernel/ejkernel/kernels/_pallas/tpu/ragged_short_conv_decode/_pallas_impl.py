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

"""Pallas TPU kernel for single-token ragged short causal convolution decode.

Token-major grid ``(cores, steps)``: each grid step owns ``block_tokens``
consecutive rows of the packed decode stream ``x[T, C]``.  ``conv_state``
is aliased in place via ``input_output_aliases`` in its physical TPU layout
``[max_slots, d_conv, C]`` (zero-copy ``swapaxes(1, 2)`` when ``C % 128 == 0``),
and only the ``num_tokens`` active slots are DMAed in and out — reducing
state HBM traffic from ``O(max_slots)`` to ``O(T_active)``.

For each live token ``t`` (``0 <= token_slots[t] < max_slots`` and
``valid_mask[t]`` is True when provided):

1. Async-DMA ``conv_state[slot]`` (skipped when ``d_conv == 1``) into VMEM.
2. Shift the chronological window ``[old[1:], x[t]]`` in float32.
3. Compute the depthwise convolution over ``d_conv`` taps in ascending order
   ``0 .. d_conv - 1`` using static ``weight[C, d_conv]``, per-head
   ``dynamic_weight[T, H, d_conv]`` (streamed through SMEM), or their sum.
4. Apply optional ``bias[C]``, optional ``activation`` (``"silu"`` / ``"swish"``),
   optional ``residual_scale`` (scalar or ``[C]``: ``x + residual_scale * conv_out``),
   and optional scalar ``output_scale`` (``out * output_scale``).
5. Async-DMA the updated window back into ``conv_state[slot]``.

Inactive rows (``token_slots[t] < 0``, ``token_slots[t] >= max_slots``, or
``valid_mask[t] == False``) perform no state DMAs, leave ``conv_state``
untouched, and output zeros.
"""

from __future__ import annotations

import functools
import typing as tp
from typing import Literal

import jax
from jax import lax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array

_F32 = jnp.dtype(jnp.float32)
_SUPPORTED_FLOATS = (jnp.dtype(jnp.bfloat16), _F32)
_MAX_AUTO_BLOCK_TOKENS = 32
_MAX_EXPLICIT_BLOCK_TOKENS = 64


def _round_up(x: int, m: int) -> int:
    return -(-int(x) // m) * m


def _tile_bytes(rows: int, cols: int, dtype: tp.Any) -> int:
    """VMEM bytes of a ``[rows, cols]`` tile padded to TPU ``(8 * packing, 128)``."""
    itemsize = jnp.dtype(dtype).itemsize
    return _round_up(rows, 8 * max(1, 4 // itemsize)) * _round_up(cols, 128) * itemsize


def vmem_capacity_bytes() -> int:
    """VMEM capacity of one TensorCore (64 MiB off TPU)."""
    try:
        return int(pltpu.get_tpu_info().vmem_capacity_bytes)
    except Exception:  # pragma: no cover - only reached off TPU
        return 64 * 1024 * 1024


def tensor_cores() -> int:
    """TensorCores per chip for a ``"parallel"`` grid axis (1 off TPU)."""
    try:
        return max(1, int(pltpu.get_tpu_info().num_cores))
    except Exception:  # pragma: no cover - only reached off TPU
        return 1


def plan_blocks(
    num_tokens: int,
    per_token_bytes: int,
    fixed_bytes: int,
    *,
    budget_bytes: int,
    num_cores: int,
    requested: int = 0,
) -> tuple[int, int] | None:
    """Choose ``(cores, block_tokens)`` fitting the VMEM and DMA-semaphore budgets.

    Tokens split evenly over ``cores`` (falling back to 1 core).  Each block
    size ``bt`` evenly divides ``num_tokens // cores``, satisfies TPU bf16
    sublane alignment (``bt % 16 == 0`` or ``bt == num_tokens``), stays within
    the DMA semaphore cap, and fits ``fixed_bytes + bt * per_token_bytes <= budget_bytes``.

    Args:
        num_tokens: Packed token count ``T``.
        per_token_bytes: VMEM bytes required per token in a block.
        fixed_bytes: Block-size-independent VMEM bytes.
        budget_bytes: VMEM budget in bytes.
        num_cores: TensorCores per chip.
        requested: Explicit ``block_tokens`` override (``0`` for automatic).

    Returns:
        ``(cores, block_tokens)`` or ``None`` if no valid block fits.
    """
    if num_tokens <= 0:
        return None
    max_bt = _MAX_EXPLICIT_BLOCK_TOKENS if requested > 0 else _MAX_AUTO_BLOCK_TOKENS
    for cores in sorted({max(1, int(num_cores)), 1}, reverse=True):
        if num_tokens % cores:
            continue
        per_core = num_tokens // cores
        sizes = [int(requested)] if requested > 0 else range(min(per_core, max_bt), 0, -1)
        for bt in sizes:
            if bt <= 0 or bt > max_bt or per_core % bt or (bt % 16 and bt != num_tokens):
                continue
            if fixed_bytes + bt * per_token_bytes <= budget_bytes:
                return cores, bt
    return None


def block_plan(
    x: tp.Any,
    conv_state: tp.Any,
    *,
    has_weight: bool,
    has_bias: bool,
    has_res_scale: bool,
    num_cores: int = 0,
    block_tokens: int = 0,
) -> tuple[int, int, int] | None:
    """Return ``(cores, block_tokens, vmem_limit_bytes)`` or ``None`` if unsupported."""
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    d_conv = int(conv_state.shape[2])
    x_itemsize = jnp.dtype(x.dtype).itemsize

    per_token = (
        _tile_bytes(d_conv, channels, conv_state.dtype)
        + 2 * 4 * _round_up(channels, 128)  # sx + so (fp32)
        + 2 * 2 * _round_up(channels, 128) * x_itemsize  # double-buffered x_ref + out_ref
    )
    fixed = _tile_bytes(d_conv, channels, _F32)  # hist scratch
    if has_weight:
        fixed += 2 * _tile_bytes(d_conv, channels, _F32)
    if has_bias:
        fixed += 2 * _tile_bytes(1, channels, _F32)
    if has_res_scale:
        fixed += 2 * _tile_bytes(1, channels, _F32)

    capacity = vmem_capacity_bytes()
    plan = plan_blocks(
        num_tokens,
        per_token,
        fixed,
        budget_bytes=int(capacity * 0.6),
        num_cores=int(num_cores) or tensor_cores(),
        requested=int(block_tokens),
    )
    return None if plan is None else (*plan, int(capacity * 0.75))


def unsupported_reason(
    x: tp.Any,
    conv_state: tp.Any,
    weight: tp.Any | None,
    *,
    dynamic_weight: tp.Any | None = None,
    bias: tp.Any | None = None,
    residual_scale: tp.Any | None = None,
    block_tokens: int = 0,
) -> str | None:
    """Return a reason string if the Pallas TPU kernel cannot handle this call, else ``None``."""
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    max_slots = int(conv_state.shape[0])
    if num_tokens <= 0 or max_slots <= 0:
        return f"empty stream or state pool (num_tokens={num_tokens}, max_slots={max_slots})"
    if channels % 128 != 0:
        return f"channels ({channels}) must be a multiple of 128 for TPU Pallas"
    if dynamic_weight is not None:
        num_heads = int(dynamic_weight.shape[1])
        head_dim = channels // num_heads
        if head_dim % 128 != 0:
            return f"dynamic_weight head_dim ({head_dim}) must be a multiple of 128 for TPU Pallas"
    if jnp.dtype(x.dtype) not in _SUPPORTED_FLOATS:
        return f"unsupported x dtype {x.dtype} (expected bfloat16 or float32)"
    if jnp.dtype(conv_state.dtype) not in _SUPPORTED_FLOATS:
        return f"unsupported conv_state dtype {conv_state.dtype} (expected bfloat16 or float32)"
    if residual_scale is not None and not isinstance(residual_scale, (int, float)) and residual_scale.ndim == 0:
        return "0-D array residual_scale uses XLA fallback (pass a Python float for scalar Pallas scaling)"
    has_res_vec = residual_scale is not None and not isinstance(residual_scale, (int, float))
    plan = block_plan(
        x,
        conv_state,
        has_weight=weight is not None,
        has_bias=bias is not None,
        has_res_scale=has_res_vec,
        block_tokens=block_tokens,
    )
    if plan is None:
        return f"no valid VMEM/alignment block plan for num_tokens={num_tokens}, block_tokens={block_tokens}"
    return None


def _kernel(
    *refs,
    block_tokens: int,
    steps: int,
    channels: int,
    d_conv: int,
    num_heads: int,
    head_dim: int,
    pool_dtype: jnp.dtype,
    has_weight: bool,
    has_dyn: bool,
    has_bias: bool,
    has_res_vec: bool,
    res_scalar: float | None,
    out_scalar: float | None,
    apply_silu: bool,
):
    """Process one block of ``block_tokens`` tokens with per-slot async state DMAs."""
    it = iter(refs)
    slots_ref = next(it)
    x_ref = next(it)
    state_in_hbm = next(it)
    w_ref = next(it) if has_weight else None
    dw_ref = next(it) if has_dyn else None
    bias_ref = next(it) if has_bias else None
    res_ref = next(it) if has_res_vec else None
    out_ref = next(it)
    state_out_hbm = next(it)
    sx = next(it)
    so = next(it)
    wb = next(it)
    hist = next(it)
    sems = next(it)

    f32 = jnp.float32
    base = (pl.program_id(0) * steps + pl.program_id(1)) * block_tokens

    # Stage fp32 copies so dynamic 1-row reads/writes avoid bf16 sublane packing restrictions.
    sx[...] = x_ref[...].astype(f32)
    so[...] = jnp.zeros((block_tokens, channels), f32)

    w_f32 = w_ref[...] if has_weight else None
    bias_f32 = bias_ref[...] if has_bias else None
    res_f32 = res_ref[...] if has_res_vec else None

    if d_conv > 1:

        def issue_reads(j, carry):
            slot = slots_ref[base + j]
            live = slot >= 0
            safe_slot = jnp.maximum(slot, 0)

            @pl.when(live)
            def _start_read():
                pltpu.make_async_copy(state_in_hbm.at[safe_slot], wb.at[j], sems.at[j]).start()

            return carry

        lax.fori_loop(0, block_tokens, issue_reads, 0)

    def body(j, carry):
        slot = slots_ref[base + j]
        live = slot >= 0
        safe_slot = jnp.maximum(slot, 0)

        @pl.when(live)
        def _advance():
            if d_conv > 1:
                pltpu.make_async_copy(state_in_hbm.at[safe_slot], wb.at[j], sems.at[j]).wait()

            x_cur = sx[pl.ds(j, 1), :]  # [1, C] f32
            if d_conv > 1:
                old = wb[j].astype(f32)  # [d_conv, C] f32
                taps = [old[t : t + 1, :] for t in range(1, d_conv)] + [x_cur]
            else:
                taps = [x_cur]

            if has_dyn:
                head_outs = []
                for h in range(num_heads):
                    hs = slice(h * head_dim, (h + 1) * head_dim)
                    w0 = jnp.broadcast_to(dw_ref[j, h * d_conv], (1, head_dim))
                    if has_weight:
                        w0 = w0 + w_f32[0:1, hs]
                    acc_h = taps[0][:, hs] * w0
                    for t in range(1, d_conv):
                        wt = jnp.broadcast_to(dw_ref[j, h * d_conv + t], (1, head_dim))
                        if has_weight:
                            wt = wt + w_f32[t : t + 1, hs]
                        acc_h = acc_h + taps[t][:, hs] * wt
                    head_outs.append(acc_h)
                acc = jnp.concatenate(head_outs, axis=1) if num_heads > 1 else head_outs[0]
            else:
                acc = taps[0] * w_f32[0:1, :]
                for t in range(1, d_conv):
                    acc = acc + taps[t] * w_f32[t : t + 1, :]

            if has_bias:
                acc = acc + bias_f32
            if apply_silu:
                acc = jax.nn.silu(acc)
            if res_scalar is not None:
                acc = x_cur + jnp.float32(res_scalar) * acc
            elif has_res_vec:
                acc = x_cur + res_f32 * acc
            if out_scalar is not None:
                acc = acc * jnp.float32(out_scalar)

            so[pl.ds(j, 1), :] = acc

            for t in range(d_conv):
                hist[t : t + 1, :] = taps[t]
            wb[j] = hist[...].astype(pool_dtype)
            pltpu.make_async_copy(wb.at[j], state_out_hbm.at[safe_slot], sems.at[j]).start()

        return carry

    lax.fori_loop(0, block_tokens, body, 0)
    out_ref[...] = so[...].astype(out_ref.dtype)

    def drain_writes(j, carry):
        slot = slots_ref[base + j]
        live = slot >= 0
        safe_slot = jnp.maximum(slot, 0)

        @pl.when(live)
        def _wait_write():
            pltpu.make_async_copy(wb.at[j], state_out_hbm.at[safe_slot], sems.at[j]).wait()

        return carry

    lax.fori_loop(0, block_tokens, drain_writes, 0)


def ragged_short_conv_decode_pallas(
    x: Array,
    conv_state: Array,
    token_slots: Array,
    weight: Array | None = None,
    *,
    dynamic_weight: Array | None = None,
    bias: Array | None = None,
    residual_scale: Array | float | None = None,
    output_scale: float | None = None,
    valid_mask: Array | None = None,
    activation: Literal["silu", "swish"] | None = None,
    block_tokens: int = 0,
    num_cores: int = 0,
    interpret: bool = False,
) -> tuple[Array, Array]:
    """Execute single-token ragged short causal conv decode on TPU via Pallas.

    Args:
        x: Packed decode tokens ``[num_tokens, channels]``.
        conv_state: Rolling state pool ``[max_slots, channels, d_conv]``.
        token_slots: Target pool slot per token ``[num_tokens]``.
        weight: Optional static depthwise kernel ``[channels, d_conv]``
            (chronological order).
        dynamic_weight: Optional per-token per-head dynamic kernel
            ``[num_tokens, num_heads, d_conv]`` (chronological order).
        bias: Optional per-channel bias ``[channels]``.
        residual_scale: Optional residual scale (scalar or ``[channels]``
            vector) applied as ``x + residual_scale * conv_out``.
        output_scale: Optional scalar multiplier applied after any residual
            addition.
        valid_mask: Optional boolean mask ``[num_tokens]`` for active tokens.
        activation: Optional activation (``"silu"`` or ``"swish"``).
        block_tokens: Tokens per grid step (``0`` for automatic).
        num_cores: TensorCores to split across (``0`` for chip default).
        interpret: Run in TPU Pallas interpreter mode.

    Returns:
        Tuple ``(output, updated_conv_state)``.

    Raises:
        ValueError: If no valid VMEM block plan exists for the inputs.
    """
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])
    max_slots, _, d_conv = (int(d) for d in conv_state.shape)
    has_weight = weight is not None
    has_dyn = dynamic_weight is not None
    has_bias = bias is not None
    res_scalar = float(residual_scale) if isinstance(residual_scale, (int, float)) else None
    out_scalar = float(output_scale) if output_scale is not None else None
    has_res_vec = residual_scale is not None and res_scalar is None
    num_heads = int(dynamic_weight.shape[1]) if dynamic_weight is not None else 0
    head_dim = channels // num_heads if num_heads > 0 else 0
    pool_dtype = jnp.dtype(conv_state.dtype)
    f32 = jnp.float32

    plan = block_plan(
        x,
        conv_state,
        has_weight=has_weight,
        has_bias=has_bias,
        has_res_scale=has_res_vec,
        num_cores=num_cores,
        block_tokens=block_tokens,
    )
    if plan is None:
        raise ValueError(
            f"ragged_short_conv_decode: no block plan fits VMEM for num_tokens={num_tokens}, "
            f"channels={channels}, d_conv={d_conv}, block_tokens={block_tokens}."
        )
    cores, bt, vmem_limit = plan
    steps = num_tokens // (cores * bt)

    slots = jnp.asarray(token_slots, dtype=jnp.int32).reshape(-1)
    live = (slots >= 0) & (slots < max_slots)
    if valid_mask is not None:
        live = live & jnp.asarray(valid_mask, dtype=jnp.bool_).reshape(-1)
    eff_slots = jnp.where(live, slots, jnp.int32(-1))

    # Physical TPU layout: [max_slots, d_conv, channels] (zero-copy when channels % 128 == 0).
    state_view = jnp.swapaxes(conv_state, 1, 2)

    def tok_map(c, i, *_):
        return (c * steps + i, 0)

    def whole_2d(c, i, *_):
        return (0, 0)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bt, channels), tok_map),
        any_spec,
    ]
    call_args: list[Array] = [eff_slots, x, state_view]

    if weight is not None:
        in_specs.append(pl.BlockSpec((d_conv, channels), whole_2d))
        call_args.append(jnp.swapaxes(weight.astype(f32), 0, 1))
    if dynamic_weight is not None:
        in_specs.append(pl.BlockSpec((bt, num_heads * d_conv), tok_map, memory_space=pltpu.SMEM))
        call_args.append(dynamic_weight.astype(f32).reshape(num_tokens, num_heads * d_conv))
    if bias is not None:
        in_specs.append(pl.BlockSpec((1, channels), whole_2d))
        call_args.append(bias.astype(f32)[None, :])
    if has_res_vec:
        assert residual_scale is not None and not isinstance(residual_scale, (int, float))
        in_specs.append(pl.BlockSpec((1, channels), whole_2d))
        call_args.append(residual_scale.astype(f32)[None, :])

    kernel = functools.partial(
        _kernel,
        block_tokens=bt,
        steps=steps,
        channels=channels,
        d_conv=d_conv,
        num_heads=num_heads,
        head_dim=head_dim,
        pool_dtype=pool_dtype,
        has_weight=has_weight,
        has_dyn=has_dyn,
        has_bias=has_bias,
        has_res_vec=has_res_vec,
        res_scalar=res_scalar,
        out_scalar=out_scalar,
        apply_silu=activation in ("silu", "swish"),
    )

    # Operand indices: 0=eff_slots (scalar prefetch), 1=x, 2=state_view -> output 1 (aliased in place).
    out, new_state_view = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(cores, steps),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((bt, channels), tok_map),
                any_spec,
            ],
            scratch_shapes=[
                pltpu.VMEM((bt, channels), f32),
                pltpu.VMEM((bt, channels), f32),
                pltpu.VMEM((bt, d_conv, channels), pool_dtype),
                pltpu.VMEM((d_conv, channels), f32),
                pltpu.SemaphoreType.DMA((bt,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, channels), x.dtype),
            jax.ShapeDtypeStruct(state_view.shape, pool_dtype),
        ],
        input_output_aliases={2: 1},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"ejkernel_ragged_short_conv_decode_c{cores}_bt{bt}_d{d_conv}",
    )(*call_args)

    return out, jnp.swapaxes(new_state_view, 1, 2)


__all__ = (
    "block_plan",
    "plan_blocks",
    "ragged_short_conv_decode_pallas",
    "tensor_cores",
    "unsupported_reason",
    "vmem_capacity_bytes",
)
