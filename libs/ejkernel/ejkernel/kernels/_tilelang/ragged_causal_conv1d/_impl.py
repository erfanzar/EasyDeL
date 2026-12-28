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

"""JAX TVM-FFI glue for native TileLang ragged causal depthwise conv1d."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    make_ragged_conv1d_decode_prim_func,
    make_ragged_conv1d_fwd_prim_func,
    make_ragged_conv1d_state_update_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_INDIRECT_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})

_DECODE_PRIM_CACHE: dict[tuple, object] = {}
_DECODE_CACHE: dict[tuple, callable] = {}
_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_CACHE: dict[tuple, callable] = {}
_STATE_PRIM_CACHE: dict[tuple, object] = {}
_STATE_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pick_decode_block_c(conv_dim: int) -> int:
    if conv_dim >= 128:
        return 128
    if conv_dim >= 64:
        return 64
    return 32


def _pick_varlen_tile(num_tokens: int, conv_dim: int) -> tuple[int, int, int]:
    bc = 64 if conv_dim >= 64 else 32
    if num_tokens > 64:
        return 64, bc, 256
    if num_tokens > 16:
        return 16, bc, 256
    if num_tokens > 4:
        return 4, bc, 128
    return 1, bc, bc


def _get_decode_ffi(
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_bias: bool,
    apply_silu: bool,
    x_dtype,
    st_dtype,
    w_dtype,
    b_dtype,
):
    bc = _pick_decode_block_c(conv_dim)
    prim_key = (
        int(conv_dim),
        int(d_conv),
        bool(has_bias),
        bool(apply_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(st_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        int(bc),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _DECODE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DECODE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_conv1d_decode_prim_func(
                num_tokens=num_tokens,
                conv_dim=conv_dim,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                d_conv=d_conv,
                has_bias=has_bias,
                apply_silu=apply_silu,
                x_dtype=x_dtype,
                st_dtype=st_dtype,
                w_dtype=w_dtype,
                b_dtype=b_dtype,
                block_c=bc,
            )
            _DECODE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_tokens, conv_dim), x_dtype),
                jax.ShapeDtypeStruct((num_slots, conv_dim, d_conv), st_dtype),
            ),
            input_output_aliases={1: 1},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_CACHE[call_key] = ffi
        return ffi


def _get_fwd_ffi(
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_bias: bool,
    apply_silu: bool,
    x_dtype,
    st_dtype,
    w_dtype,
    b_dtype,
    skip_if_decode_only: bool = False,
):
    bt, bc, threads = _pick_varlen_tile(num_tokens, conv_dim)
    bsearch_steps = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    prim_key = (
        int(conv_dim),
        int(d_conv),
        bool(has_bias),
        bool(apply_silu),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(st_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(b_dtype)),
        int(bt),
        int(bc),
        int(threads),
        int(bsearch_steps),
        bool(skip_if_decode_only),
    )
    call_key = (prim_key, int(num_tokens))
    with _LOCK:
        cached = _FWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_conv1d_fwd_prim_func(
                num_tokens=num_tokens,
                conv_dim=conv_dim,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                d_conv=d_conv,
                has_bias=has_bias,
                apply_silu=apply_silu,
                x_dtype=x_dtype,
                st_dtype=st_dtype,
                w_dtype=w_dtype,
                b_dtype=b_dtype,
                block_t=bt,
                block_c=bc,
                threads=threads,
                skip_if_decode_only=bool(skip_if_decode_only),
            )
            _FWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_tokens, conv_dim), x_dtype),
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_CACHE[call_key] = ffi
        return ffi


def _get_state_ffi(
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    x_dtype,
    st_dtype,
    skip_if_decode_only: bool = False,
):
    bc = _pick_decode_block_c(conv_dim)
    prim_key = (
        int(conv_dim),
        int(d_conv),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(st_dtype)),
        int(bc),
        bool(skip_if_decode_only),
    )
    call_key = (prim_key, int(num_slots))
    with _LOCK:
        cached = _STATE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _STATE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_conv1d_state_update_prim_func(
                num_tokens=num_tokens,
                conv_dim=conv_dim,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                d_conv=d_conv,
                x_dtype=x_dtype,
                st_dtype=st_dtype,
                block_c=bc,
                skip_if_decode_only=bool(skip_if_decode_only),
            )
            _STATE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_slots, conv_dim, d_conv), st_dtype),
            input_output_aliases={1: 0},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_CACHE[call_key] = ffi
        return ffi


def ragged_causal_conv1d_tilelang(
    x: jax.Array,
    conv_state: jax.Array,
    kernel: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    *,
    d_conv: int,
    apply_silu: bool = True,
    bias: jax.Array | None = None,
    is_decode: bool = False,
    skip_if_decode_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Execute ragged causal depthwise conv1d natively via TileLang TVM-FFI.

    Supports an optional per-channel ``bias`` and a fused single-kernel
    ``is_decode=True`` fast path (used by ``ragged_ssm2`` as well as
    ``num_tokens == 1`` calls).

    Args:
        x: Packed input tokens, shape ``(num_tokens, conv_dim)``.
        conv_state: Rolling state pool, shape ``(num_slots, conv_dim, d_conv)``.
        kernel: Depthwise conv weights, shape ``(conv_dim, d_conv)``.
        query_start_loc: CSR cumulative offsets, shape ``(num_qsl_seqs + 1,)``.
        state_indices: Request-to-slot map, shape ``(num_requests,)``.
        distribution: Int32 triple ``(decode_end, prefill_end, num_valid_seqs)``.
        d_conv: Static convolution window size.
        apply_silu: Whether to fuse SiLU activation into the output.
        bias: Optional per-channel bias ``(conv_dim,)``.
        is_decode: If ``True``, caller guarantees each active request has at
            most 1 token so the single-launch fused decode kernel runs.

    Returns:
        Tuple ``(output, updated_conv_state)``.
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang ragged_causal_conv1d requires `tilelang` and `jax_tvm_ffi`.")

    if x.ndim != 2:
        raise ValueError(f"ragged_causal_conv1d expects 2D x [num_tokens, conv_dim], got {x.shape}.")
    num_tokens, conv_dim = (int(v) for v in x.shape)
    d_conv = int(d_conv)
    if d_conv < 1:
        raise ValueError(f"ragged_causal_conv1d requires d_conv >= 1, got {d_conv}.")
    if conv_state.ndim != 3 or int(conv_state.shape[1]) != conv_dim or int(conv_state.shape[2]) != d_conv:
        raise ValueError(
            f"ragged_causal_conv1d expects conv_state [num_slots, {conv_dim}, {d_conv}], got {conv_state.shape}."
        )
    if kernel.shape != (conv_dim, d_conv):
        raise ValueError(f"ragged_causal_conv1d expects kernel ({conv_dim}, {d_conv}), got {kernel.shape}.")
    if bias is not None and bias.shape != (conv_dim,):
        raise ValueError(f"ragged_causal_conv1d expects bias ({conv_dim},), got {bias.shape}.")

    if (
        jnp.dtype(x.dtype) not in _SUPPORTED_DTYPES
        or jnp.dtype(conv_state.dtype) not in _SUPPORTED_DTYPES
        or jnp.dtype(kernel.dtype) not in _SUPPORTED_DTYPES
        or (bias is not None and jnp.dtype(bias.dtype) not in _SUPPORTED_DTYPES)
    ):
        raise NotImplementedError("TileLang ragged_causal_conv1d supports float16/bfloat16/float32 tensors.")

    if num_tokens == 0 or conv_dim == 0:
        return x, conv_state

    num_slots = int(conv_state.shape[0])
    num_qsl_seqs = int(query_start_loc.shape[0]) - 1
    num_state_indices = int(state_indices.shape[0])
    if num_slots < 1 or num_qsl_seqs < 1:
        return jax.lax.broadcast(jnp.asarray(0, dtype=x.dtype), x.shape), conv_state

    has_bias = bias is not None
    bias_buf = bias if has_bias else jax.lax.broadcast(jnp.asarray(0, dtype=x.dtype), (1,))
    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    dist_i32 = distribution.astype(jnp.int32)

    if (not skip_if_decode_only) and (is_decode or num_tokens == 1):
        decode_ffi = _get_decode_ffi(
            num_tokens=num_tokens,
            conv_dim=conv_dim,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            d_conv=d_conv,
            has_bias=has_bias,
            apply_silu=bool(apply_silu),
            x_dtype=x.dtype,
            st_dtype=conv_state.dtype,
            w_dtype=kernel.dtype,
            b_dtype=bias_buf.dtype,
        )
        return decode_ffi(x, conv_state, kernel, bias_buf, qsl_i32, si_i32, dist_i32)

    fwd_ffi = _get_fwd_ffi(
        num_tokens=num_tokens,
        conv_dim=conv_dim,
        num_slots=num_slots,
        num_qsl_seqs=num_qsl_seqs,
        num_state_indices=num_state_indices,
        d_conv=d_conv,
        has_bias=has_bias,
        apply_silu=bool(apply_silu),
        x_dtype=x.dtype,
        st_dtype=conv_state.dtype,
        w_dtype=kernel.dtype,
        b_dtype=bias_buf.dtype,
        skip_if_decode_only=bool(skip_if_decode_only),
    )
    out = fwd_ffi(x, conv_state, kernel, bias_buf, qsl_i32, si_i32, dist_i32)

    state_ffi = _get_state_ffi(
        num_tokens=num_tokens,
        conv_dim=conv_dim,
        num_slots=num_slots,
        num_qsl_seqs=num_qsl_seqs,
        num_state_indices=num_state_indices,
        d_conv=d_conv,
        x_dtype=x.dtype,
        st_dtype=conv_state.dtype,
        skip_if_decode_only=bool(skip_if_decode_only),
    )
    updated_state = state_ffi(x, conv_state, qsl_i32, si_i32, dist_i32)
    return out, updated_state
