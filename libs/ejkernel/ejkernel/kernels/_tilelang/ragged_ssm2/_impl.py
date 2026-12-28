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

"""JAX TVM-FFI glue for native TileLang packed/ragged Mamba-2 (SSM-2)."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..ragged_causal_conv1d._impl import ragged_causal_conv1d_tilelang
from ._kernel import (
    make_ragged_mamba2_fused_decode_prim_func,
    make_ragged_rmsnorm_gated_prim_func,
    make_ragged_ssm2_conv1d_decode_prim_func,
    make_ragged_ssm2_decode_prim_func,
    make_ragged_zero_padding_prim_func,
    make_varlen_ssm2_build_chunks_prim_func,
    make_varlen_ssm2_chunk_cumsum_and_states_prim_func,
    make_varlen_ssm2_chunk_output_prim_func,
    make_varlen_ssm2_serial_prim_func,
    make_varlen_ssm2_state_passing_prim_func,
    resolve_ssm2_decode_schedule,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_MIN_TC_DIM = 16
_MAX_FUSED_DECODE_D_CONV = 8
_MAX_FUSED_DECODE_GROUP_SIZE = 2048
_LOW_BATCH_FUSED_DECODE_MIN_CTAS = 256
_HEAD_PARALLEL_MIN_REPEAT = 4
_HEAD_PARALLEL_MIN_SSM_STATE_SIZE = 64

_FUSED_DECODE_PRIM_CACHE: dict[tuple, object] = {}
_FUSED_DECODE_CACHE: dict[tuple, callable] = {}
_CONV1D_DECODE_PRIM_CACHE: dict[tuple, object] = {}
_CONV1D_DECODE_CACHE: dict[tuple, callable] = {}
_DECODE_PRIM_CACHE: dict[tuple, object] = {}
_DECODE_CACHE: dict[tuple, callable] = {}
_BUILD_CHUNKS_PRIM_CACHE: dict[tuple, object] = {}
_BUILD_CHUNKS_CACHE: dict[tuple, callable] = {}
_CHUNK_STATES_PRIM_CACHE: dict[tuple, object] = {}
_CHUNK_STATES_CACHE: dict[tuple, callable] = {}
_STATE_PASS_PRIM_CACHE: dict[tuple, object] = {}
_STATE_PASS_CACHE: dict[tuple, callable] = {}
_CHUNK_OUT_PRIM_CACHE: dict[tuple, object] = {}
_CHUNK_OUT_CACHE: dict[tuple, callable] = {}
_SERIAL_PRIM_CACHE: dict[tuple, object] = {}
_SERIAL_CACHE: dict[tuple, callable] = {}
_NORM_PRIM_CACHE: dict[tuple, object] = {}
_NORM_CACHE: dict[tuple, callable] = {}
_ZERO_PAD_PRIM_CACHE: dict[tuple, object] = {}
_ZERO_PAD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _max_virtual_chunks(num_tokens: int, num_qsl_seqs: int, chunk_size: int) -> int:
    """Return the exact tight upper bound on virtual chunks across all requests."""
    k_max = min(num_qsl_seqs, num_tokens)
    return max(1, k_max + (num_tokens - k_max) // chunk_size)


def _resolve_chunk_size(num_tokens: int, chunk_size: int) -> int:
    """Normalize chunk size to Tensor-Core-safe ``32`` or ``64``."""
    return 32 if (int(chunk_size) <= 32 or num_tokens <= 32) else 64


def _get_fused_decode_ffi(
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_conv_bias: bool,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    has_norm_weight: bool,
    has_gate: bool,
    norm_before_gate: bool,
    norm_eps: float,
    x_dtype,
    conv_state_dtype,
    conv_weight_dtype,
    conv_bias_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    gate_dtype,
    norm_weight_dtype,
    ssm_dtype,
    conv_weight_channel_last: bool = False,
    use_packed_proj: bool = False,
    proj_dim: int = 0,
    gate_offset: int = 0,
    conv_offset: int = 0,
    dt_offset: int = 0,
    prefer_128_threads: bool | None = None,
):
    bsearch_steps = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    eff_prefer_128_threads = (
        ((int(n_groups) * int(num_tokens)) >= 896) if prefer_128_threads is None else bool(prefer_128_threads)
    )
    swap_grid = int(num_tokens) > 65535
    prim_key = (
        int(num_heads),
        int(n_groups),
        int(head_dim),
        int(ssm_state_size),
        int(d_conv),
        bool(has_conv_bias),
        bool(has_dt_bias),
        bool(has_dt_limit),
        float(dt_min),
        float(dt_max),
        bool(has_norm_weight),
        bool(has_gate),
        bool(norm_before_gate),
        float(norm_eps),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(conv_state_dtype)),
        str(jnp.dtype(conv_weight_dtype)),
        str(jnp.dtype(conv_bias_dtype)),
        str(jnp.dtype(dt_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(d_dtype)),
        str(jnp.dtype(gate_dtype)),
        str(jnp.dtype(norm_weight_dtype)),
        str(jnp.dtype(ssm_dtype)),
        bool(conv_weight_channel_last),
        bool(use_packed_proj),
        int(proj_dim),
        int(gate_offset),
        int(conv_offset),
        int(dt_offset),
        int(bsearch_steps),
        bool(eff_prefer_128_threads),
        bool(swap_grid),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _FUSED_DECODE_CACHE.get(call_key)
        if cached is not None:
            return cached
        conv_dim = num_heads * head_dim + 2 * n_groups * ssm_state_size
        prim = _FUSED_DECODE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_mamba2_fused_decode_prim_func(
                num_tokens=num_tokens,
                num_heads=num_heads,
                n_groups=n_groups,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                d_conv=d_conv,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                has_conv_bias=has_conv_bias,
                has_dt_bias=has_dt_bias,
                has_dt_limit=has_dt_limit,
                dt_min=dt_min,
                dt_max=dt_max,
                has_norm_weight=has_norm_weight,
                has_gate=has_gate,
                norm_before_gate=norm_before_gate,
                norm_eps=norm_eps,
                x_dtype=x_dtype,
                conv_state_dtype=conv_state_dtype,
                conv_weight_dtype=conv_weight_dtype,
                conv_bias_dtype=conv_bias_dtype,
                dt_dtype=dt_dtype,
                dt_bias_dtype=dt_bias_dtype,
                a_dtype=a_dtype,
                d_dtype=d_dtype,
                gate_dtype=gate_dtype,
                norm_weight_dtype=norm_weight_dtype,
                ssm_dtype=ssm_dtype,
                conv_weight_channel_last=conv_weight_channel_last,
                use_packed_proj=use_packed_proj,
                proj_dim=proj_dim,
                gate_offset=gate_offset,
                conv_offset=conv_offset,
                dt_offset=dt_offset,
                prefer_128_threads=eff_prefer_128_threads,
                swap_grid=swap_grid,
            )
            _FUSED_DECODE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), x_dtype),
                jax.ShapeDtypeStruct((num_slots, conv_dim, d_conv), conv_state_dtype),
                jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, ssm_state_size), ssm_dtype),
            ),
            input_output_aliases={3: 1, 4: 2},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FUSED_DECODE_CACHE[call_key] = ffi
        return ffi


def _get_conv1d_decode_ffi(
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_conv_bias: bool,
    conv_weight_channel_last: bool,
    x_dtype,
    conv_state_dtype,
    conv_weight_dtype,
    conv_bias_dtype,
    in_dim: int | None = None,
    conv_offset: int = 0,
    conv_out_dtype=None,
):
    eff_in_dim = int(in_dim) if in_dim is not None else int(conv_dim)
    eff_conv_out_dtype = x_dtype if conv_out_dtype is None else conv_out_dtype
    if int(num_tokens) <= 4 and int(conv_dim) >= 64:
        bc = 64
    elif int(conv_dim) >= 128:
        bc = 128
    elif int(conv_dim) >= 64:
        bc = 64
    else:
        bc = 32
    bsearch_steps = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    swap_grid = int(num_tokens) > 65535
    prim_key = (
        int(conv_dim),
        int(d_conv),
        bool(has_conv_bias),
        bool(conv_weight_channel_last),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(conv_state_dtype)),
        str(jnp.dtype(conv_weight_dtype)),
        str(jnp.dtype(conv_bias_dtype)),
        eff_in_dim,
        int(conv_offset),
        str(jnp.dtype(eff_conv_out_dtype)),
        int(bc),
        int(bsearch_steps),
        bool(swap_grid),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _CONV1D_DECODE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CONV1D_DECODE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_ssm2_conv1d_decode_prim_func(
                num_tokens=num_tokens,
                conv_dim=conv_dim,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                d_conv=d_conv,
                has_conv_bias=has_conv_bias,
                conv_weight_channel_last=conv_weight_channel_last,
                x_dtype=x_dtype,
                conv_state_dtype=conv_state_dtype,
                conv_weight_dtype=conv_weight_dtype,
                conv_bias_dtype=conv_bias_dtype,
                in_dim=eff_in_dim,
                conv_offset=conv_offset,
                block_c=bc,
                conv_out_dtype=eff_conv_out_dtype,
                swap_grid=swap_grid,
            )
            _CONV1D_DECODE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_tokens, conv_dim), eff_conv_out_dtype),
                jax.ShapeDtypeStruct((num_slots, conv_dim, d_conv), conv_state_dtype),
            ),
            input_output_aliases={1: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CONV1D_DECODE_CACHE[call_key] = ffi
        return ffi


def _get_decode_ffi(
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    fuse_silu_gate: bool,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    gate_dtype,
    ssm_dtype,
    dt_in_dim: int | None = None,
    dt_offset: int = 0,
    gate_in_dim: int | None = None,
    gate_offset: int = 0,
    y_out_dtype=None,
    block_p: int | None = None,
    pipe_stages: int | None = None,
):
    eff_dt_in_dim = int(dt_in_dim) if dt_in_dim is not None else int(num_heads)
    eff_gate_in_dim = int(gate_in_dim) if gate_in_dim is not None else int(num_heads * head_dim)
    eff_y_out_dtype = x_dtype if y_out_dtype is None else y_out_dtype
    bsearch_steps = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    _, _, resolved_p_per_cta, _, resolved_pipe_stages = resolve_ssm2_decode_schedule(
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        ssm_dtype=ssm_dtype,
        block_p=block_p,
        pipe_stages=pipe_stages,
    )
    swap_grid = int(num_tokens) > 65535
    prim_key = (
        int(num_heads),
        int(n_groups),
        int(head_dim),
        int(ssm_state_size),
        bool(has_dt_bias),
        bool(has_dt_limit),
        float(dt_min),
        float(dt_max),
        bool(fuse_silu_gate),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(dt_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(d_dtype)),
        str(jnp.dtype(gate_dtype)),
        str(jnp.dtype(ssm_dtype)),
        eff_dt_in_dim,
        int(dt_offset),
        eff_gate_in_dim,
        int(gate_offset),
        str(jnp.dtype(eff_y_out_dtype)),
        int(bsearch_steps),
        int(resolved_p_per_cta),
        int(resolved_pipe_stages),
        bool(swap_grid),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _DECODE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DECODE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_ssm2_decode_prim_func(
                num_tokens=num_tokens,
                num_heads=num_heads,
                n_groups=n_groups,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                has_dt_bias=has_dt_bias,
                has_dt_limit=has_dt_limit,
                dt_min=dt_min,
                dt_max=dt_max,
                fuse_silu_gate=fuse_silu_gate,
                x_dtype=x_dtype,
                dt_dtype=dt_dtype,
                dt_bias_dtype=dt_bias_dtype,
                a_dtype=a_dtype,
                d_dtype=d_dtype,
                gate_dtype=gate_dtype,
                ssm_dtype=ssm_dtype,
                dt_in_dim=eff_dt_in_dim,
                dt_offset=dt_offset,
                gate_in_dim=eff_gate_in_dim,
                gate_offset=gate_offset,
                y_out_dtype=eff_y_out_dtype,
                block_p=resolved_p_per_cta,
                pipe_stages=resolved_pipe_stages,
                swap_grid=swap_grid,
            )
            _DECODE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), eff_y_out_dtype),
                jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, ssm_state_size), ssm_dtype),
            ),
            input_output_aliases={6: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECODE_CACHE[call_key] = ffi
        return ffi


def _get_build_chunks_ffi(
    num_tokens: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    chunk_size: int,
    max_chunks: int,
):
    prim_key = (int(chunk_size),)
    call_key = (prim_key, int(max_chunks), int(num_qsl_seqs))
    with _LOCK:
        cached = _BUILD_CHUNKS_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BUILD_CHUNKS_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_varlen_ssm2_build_chunks_prim_func(
                num_tokens=num_tokens,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                chunk_size=chunk_size,
                max_chunks=max_chunks,
            )
            _BUILD_CHUNKS_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((max_chunks, 4), jnp.int32),
                jax.ShapeDtypeStruct((num_qsl_seqs, 2), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BUILD_CHUNKS_CACHE[call_key] = ffi
        return ffi


def _get_chunk_states_ffi(
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    max_chunks: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    gemm_dtype=None,
):
    eff_gemm_dtype = x_dtype if gemm_dtype is None else gemm_dtype
    prim_key = (
        int(num_heads),
        int(n_groups),
        int(head_dim),
        int(ssm_state_size),
        int(chunk_size),
        bool(has_dt_bias),
        bool(has_dt_limit),
        float(dt_min),
        float(dt_max),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(dt_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(eff_gemm_dtype)),
    )
    call_key = (prim_key, int(max_chunks))
    with _LOCK:
        cached = _CHUNK_STATES_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CHUNK_STATES_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_varlen_ssm2_chunk_cumsum_and_states_prim_func(
                num_tokens=num_tokens,
                num_heads=num_heads,
                n_groups=n_groups,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                chunk_size=chunk_size,
                max_chunks=max_chunks,
                has_dt_bias=has_dt_bias,
                has_dt_limit=has_dt_limit,
                dt_min=dt_min,
                dt_max=dt_max,
                x_dtype=x_dtype,
                dt_dtype=dt_dtype,
                dt_bias_dtype=dt_bias_dtype,
                a_dtype=a_dtype,
                gemm_dtype=eff_gemm_dtype,
            )
            _CHUNK_STATES_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((max_chunks, num_heads, chunk_size), jnp.float32),
                jax.ShapeDtypeStruct((max_chunks, num_heads, chunk_size), jnp.float32),
                jax.ShapeDtypeStruct((max_chunks, num_heads, head_dim, ssm_state_size), jnp.float32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_STATES_CACHE[call_key] = ffi
        return ffi


def _get_state_passing_ffi(
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    chunk_size: int,
    max_chunks: int,
    ssm_dtype,
):
    swap_grid = int(num_qsl_seqs) > 65535
    prim_key = (
        int(num_heads),
        int(head_dim),
        int(ssm_state_size),
        int(chunk_size),
        bool(swap_grid),
        str(jnp.dtype(ssm_dtype)),
    )
    call_key = (prim_key, int(max_chunks), int(num_slots))
    with _LOCK:
        cached = _STATE_PASS_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _STATE_PASS_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_varlen_ssm2_state_passing_prim_func(
                num_heads=num_heads,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                chunk_size=chunk_size,
                max_chunks=max_chunks,
                ssm_dtype=ssm_dtype,
            )
            _STATE_PASS_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((max_chunks, num_heads, head_dim, ssm_state_size), jnp.float32),
                jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, ssm_state_size), ssm_dtype),
            ),
            input_output_aliases={0: 0, 2: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _STATE_PASS_CACHE[call_key] = ffi
        return ffi


def _get_chunk_output_ffi(
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    max_chunks: int,
    x_dtype,
    d_dtype,
    y_out_dtype=None,
    gemm_dtype=None,
):
    eff_y_out_dtype = x_dtype if y_out_dtype is None else y_out_dtype
    eff_gemm_dtype = x_dtype if gemm_dtype is None else gemm_dtype
    prim_key = (
        int(num_heads),
        int(n_groups),
        int(head_dim),
        int(ssm_state_size),
        int(chunk_size),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(d_dtype)),
        str(jnp.dtype(eff_y_out_dtype)),
        str(jnp.dtype(eff_gemm_dtype)),
    )
    call_key = (prim_key, int(num_tokens))
    with _LOCK:
        cached = _CHUNK_OUT_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CHUNK_OUT_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_varlen_ssm2_chunk_output_prim_func(
                num_tokens=num_tokens,
                num_heads=num_heads,
                n_groups=n_groups,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                chunk_size=chunk_size,
                max_chunks=max_chunks,
                x_dtype=x_dtype,
                d_dtype=d_dtype,
                y_out_dtype=eff_y_out_dtype,
                gemm_dtype=eff_gemm_dtype,
            )
            _CHUNK_OUT_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), eff_y_out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CHUNK_OUT_CACHE[call_key] = ffi
        return ffi


def _get_serial_ffi(
    num_tokens: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    has_dt_bias: bool,
    has_dt_limit: bool,
    dt_min: float,
    dt_max: float,
    x_dtype,
    dt_dtype,
    dt_bias_dtype,
    a_dtype,
    d_dtype,
    ssm_dtype,
    y_out_dtype=None,
):
    eff_y_out_dtype = x_dtype if y_out_dtype is None else y_out_dtype
    prim_key = (
        int(num_heads),
        int(n_groups),
        int(head_dim),
        int(ssm_state_size),
        bool(has_dt_bias),
        bool(has_dt_limit),
        float(dt_min),
        float(dt_max),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(dt_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(d_dtype)),
        str(jnp.dtype(ssm_dtype)),
        str(jnp.dtype(eff_y_out_dtype)),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _SERIAL_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SERIAL_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_varlen_ssm2_serial_prim_func(
                num_tokens=num_tokens,
                num_heads=num_heads,
                n_groups=n_groups,
                head_dim=head_dim,
                ssm_state_size=ssm_state_size,
                num_slots=num_slots,
                num_qsl_seqs=num_qsl_seqs,
                num_state_indices=num_state_indices,
                has_dt_bias=has_dt_bias,
                has_dt_limit=has_dt_limit,
                dt_min=dt_min,
                dt_max=dt_max,
                x_dtype=x_dtype,
                dt_dtype=dt_dtype,
                dt_bias_dtype=dt_bias_dtype,
                a_dtype=a_dtype,
                d_dtype=d_dtype,
                ssm_dtype=ssm_dtype,
                y_out_dtype=eff_y_out_dtype,
            )
            _SERIAL_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_tokens, num_heads * head_dim), eff_y_out_dtype),
                jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, ssm_state_size), ssm_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SERIAL_CACHE[call_key] = ffi
        return ffi


def _get_rmsnorm_gated_ffi(
    num_tokens: int,
    intermediate_size: int,
    num_qsl_seqs: int,
    norm_n_groups: int,
    norm_eps: float,
    has_norm_weight: bool,
    has_gate: bool,
    norm_before_gate: bool,
    x_dtype,
    gate_dtype,
    norm_weight_dtype,
    gate_in_dim: int | None = None,
    gate_offset: int = 0,
    y_in_dtype=None,
):
    eff_gate_in_dim = int(gate_in_dim) if gate_in_dim is not None else int(intermediate_size)
    eff_y_in_dtype = x_dtype if y_in_dtype is None else y_in_dtype
    swap_grid = int(num_tokens) > 65535
    prim_key = (
        int(intermediate_size),
        int(norm_n_groups),
        float(norm_eps),
        bool(has_norm_weight),
        bool(has_gate),
        bool(norm_before_gate),
        bool(swap_grid),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(gate_dtype)),
        str(jnp.dtype(norm_weight_dtype)),
        eff_gate_in_dim,
        int(gate_offset),
        str(jnp.dtype(eff_y_in_dtype)),
    )
    call_key = (prim_key, int(num_tokens))
    with _LOCK:
        cached = _NORM_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _NORM_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_rmsnorm_gated_prim_func(
                num_tokens=num_tokens,
                intermediate_size=intermediate_size,
                num_qsl_seqs=num_qsl_seqs,
                norm_n_groups=norm_n_groups,
                norm_eps=norm_eps,
                has_norm_weight=has_norm_weight,
                has_gate=has_gate,
                norm_before_gate=norm_before_gate,
                x_dtype=x_dtype,
                gate_dtype=gate_dtype,
                norm_weight_dtype=norm_weight_dtype,
                gate_in_dim=eff_gate_in_dim,
                gate_offset=gate_offset,
                y_in_dtype=eff_y_in_dtype,
                swap_grid=swap_grid,
            )
            _NORM_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_tokens, intermediate_size), x_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _NORM_CACHE[call_key] = ffi
        return ffi


def _get_zero_padding_ffi(
    num_tokens: int,
    intermediate_size: int,
    num_qsl_seqs: int,
    x_dtype,
):
    swap_grid = int(num_tokens) > 65535
    prim_key = (int(intermediate_size), bool(swap_grid), str(jnp.dtype(x_dtype)))
    call_key = (prim_key, int(num_tokens))
    with _LOCK:
        cached = _ZERO_PAD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _ZERO_PAD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_ragged_zero_padding_prim_func(
                num_tokens=num_tokens,
                intermediate_size=intermediate_size,
                num_qsl_seqs=num_qsl_seqs,
                x_dtype=x_dtype,
            )
            _ZERO_PAD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_tokens, intermediate_size), x_dtype),
            input_output_aliases={0: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ZERO_PAD_CACHE[call_key] = ffi
        return ffi


def ragged_ssm2_tilelang(
    conv_in: jax.Array | None,
    dt_raw: jax.Array | None,
    gate: jax.Array | None,
    conv_state: jax.Array,
    ssm_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    A_log: jax.Array,
    D: jax.Array,
    dt_bias: jax.Array | None,
    norm_weight: jax.Array | None,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    *,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int = 4,
    time_step_limit: tuple[float, float] | None = None,
    norm_eps: float = 1e-5,
    norm_n_groups: int | None = None,
    norm_before_gate: bool = False,
    is_decode: bool = False,
    chunk_size: int = 64,
    projected_in_proj: jax.Array | None = None,
    proj_offsets: tuple[int, int, int] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute packed/ragged Mamba-2 (SSM-2) inference natively via TileLang.

    Dispatches across three high-throughput GPU paths with zero JAX-side compute:

    * **Path 1A (``is_decode=True``, narrow groups ``H // G < 4`` or ``N < 64``
      with ``n_groups * num_tokens >= 256``):**
      mega-fused single-kernel decode (``make_ragged_mamba2_fused_decode_prim_func``
      with coalesced-SMEM ``ConvState`` staging, register-lean aligned-SMEM
      ``B``/``C``, 128-bit vectorized ``T.copy`` 3-stage cross-head pipelining,
      zero Stage-B CTA barriers, dual in-place state aliasing, coalesced
      ``(d_conv, conv_dim)`` weights, and zero-copy ``projected_in_proj`` reads).
    * **Path 1B (``is_decode=True``, wide multi-head groups ``H // G >= 4`` and
      ``N >= 64`` across all batch sizes, low-batch, or non-fused shapes):**
      high-occupancy head-parallel decode
      (coalesced-SMEM ``make_ragged_ssm2_conv1d_decode_prim_func`` -> 3-stage
      pipelined 128-bit vectorized ``make_ragged_ssm2_decode_prim_func`` with
      ``ceildiv(P, P_PER_CTA) * H * NT`` ultra-lean CTAs saturating all 148
      B300 SMs from ``B=1`` to ``B=128+`` with zero wave-tail quantization while
      keeping ``ConvOut``/``YOut`` L2-resident -> optional single-pass
      SMEM-cached ``make_ragged_rmsnorm_gated_prim_func``).
    * **Path 2 (``is_decode=False``):** ``ragged_causal_conv1d`` (with bias +
      SiLU + in-place ``conv_state``) -> virtual-chunk Tensor-Core SSD (or
      native GPU serial scan when ``head_dim < 16`` or ``ssm_state_size < 16``)
      -> fused grouped ``ragged_rmsnorm_gated`` / padding zeroing.

    Returns:
        Tuple ``(output, updated_conv_state, updated_ssm_state)``.
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang ragged_ssm2 requires `tilelang` and `jax_tvm_ffi`.")

    num_heads = int(A_log.shape[0])
    n_groups = int(n_groups)
    head_dim = int(head_dim)
    ssm_state_size = int(ssm_state_size)
    d_conv = int(d_conv)
    intermediate_size = num_heads * head_dim
    groups_state = n_groups * ssm_state_size
    conv_dim = intermediate_size + 2 * groups_state

    if n_groups <= 0 or num_heads % n_groups != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by positive n_groups ({n_groups}).")

    resolved_norm_groups = n_groups if norm_n_groups is None else int(norm_n_groups)
    if resolved_norm_groups <= 0 or intermediate_size % resolved_norm_groups != 0:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) must be divisible by norm_n_groups ({resolved_norm_groups})."
        )

    use_packed_proj = False
    proj_dim = 0
    gate_off = 0
    conv_off = 0
    dt_off = 0
    if projected_in_proj is not None:
        if projected_in_proj.ndim != 2:
            raise ValueError(f"projected_in_proj must be 2D [num_tokens, proj_dim], got {projected_in_proj.shape}.")
        num_tokens, proj_dim = (int(v) for v in projected_in_proj.shape)
        if proj_offsets is None:
            gate_off = 0
            conv_off = intermediate_size
            dt_off = intermediate_size + conv_dim
        else:
            gate_off, conv_off, dt_off = (int(v) for v in proj_offsets)
        if conv_off < 0 or conv_off + conv_dim > proj_dim:
            raise ValueError(f"conv_offset={conv_off} with conv_dim={conv_dim} out of bounds for proj_dim={proj_dim}.")
        if dt_off < 0 or dt_off + num_heads > proj_dim:
            raise ValueError(f"dt_offset={dt_off} with num_heads={num_heads} out of bounds for proj_dim={proj_dim}.")
        if gate_off >= 0 and gate_off + intermediate_size > proj_dim:
            raise ValueError(
                f"gate_offset={gate_off} with intermediate_size={intermediate_size} "
                f"out of bounds for proj_dim={proj_dim}."
            )
        if conv_in is None and dt_raw is None and gate is None:
            use_packed_proj = True
        else:
            if conv_in is None:
                conv_in = projected_in_proj[:, conv_off : conv_off + conv_dim]
            if dt_raw is None:
                dt_raw = projected_in_proj[:, dt_off : dt_off + num_heads]
            if gate is None and gate_off >= 0:
                gate = projected_in_proj[:, gate_off : gate_off + intermediate_size]
    else:
        if conv_in is None or dt_raw is None:
            raise ValueError("conv_in and dt_raw must be provided when projected_in_proj is None.")
        num_tokens, actual_conv_dim = (int(v) for v in conv_in.shape)
        if actual_conv_dim != conv_dim:
            raise ValueError(
                f"conv_in width ({actual_conv_dim}) != num_heads * head_dim + 2 * n_groups * ssm_state_size "
                f"({conv_dim})."
            )
        if int(dt_raw.shape[1]) != num_heads:
            raise ValueError(f"dt_raw width ({dt_raw.shape[1]}) != num_heads ({num_heads}).")

    if conv_weight.shape == (conv_dim, d_conv):
        conv_weight_channel_last = False
    elif conv_weight.shape == (d_conv, conv_dim):
        conv_weight_channel_last = True
    else:
        raise ValueError(
            f"conv_weight must have shape ({conv_dim}, {d_conv}) or ({d_conv}, {conv_dim}), got {conv_weight.shape}."
        )

    for arr in (
        conv_in,
        dt_raw,
        gate,
        projected_in_proj,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
    ):
        if arr is not None and jnp.dtype(arr.dtype) not in _SUPPORTED_DTYPES:
            raise NotImplementedError(f"TileLang ragged_ssm2 supports float16/bfloat16/float32, got {arr.dtype}.")

    base_x = projected_in_proj if use_packed_proj else conv_in
    if num_tokens == 0:
        return jax.lax.broadcast(jnp.asarray(0, dtype=base_x.dtype), (0, intermediate_size)), conv_state, ssm_state

    num_slots = int(ssm_state.shape[0])
    num_qsl_seqs = int(query_start_loc.shape[0]) - 1
    num_state_indices = int(state_indices.shape[0])
    if num_qsl_seqs < 1 or num_slots < 1:
        return (
            jax.lax.broadcast(jnp.asarray(0, dtype=base_x.dtype), (num_tokens, intermediate_size)),
            conv_state,
            ssm_state,
        )

    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    dist_i32 = distribution.astype(jnp.int32)

    has_conv_bias = conv_bias is not None
    has_dt_bias = dt_bias is not None
    dt_bias_buf = dt_bias if has_dt_bias else jax.lax.broadcast(jnp.asarray(0.0, dtype=jnp.float32), (1,))
    has_dt_limit = time_step_limit is not None
    dt_min = float(time_step_limit[0]) if has_dt_limit else 0.0
    dt_max = float(time_step_limit[1]) if has_dt_limit else 0.0
    has_norm_weight = norm_weight is not None
    has_gate = (gate_off >= 0) if use_packed_proj else (gate is not None)

    # Path 1A: Mega-fused single-kernel decode for narrow-group high-batch models
    # (repeat < 4 or N < 64, with n_groups * num_tokens >= 256).
    # Wide multi-head-per-group models (repeat >= 4 and N >= 64, e.g. Nemotron 3.5
    # H=64, G=8, P=64, N=128) ALWAYS route to head-parallel Path 1B: mega-fused
    # launches only G * B = 1,024 heavy CTAs (512 KiB state R+W per CTA) at B=128
    # suffering 2-wave tail quantization (~4.19 TB/s), whereas Path 1B launches
    # 16,384 ultra-lean 3-stage pipelined CTAs (32 KiB/CTA, ~111 CTAs/SM, zero wave
    # tail) with L2-resident ConvOut/YOut (~5.25 MB << B300 L2).
    repeat = num_heads // n_groups
    is_wide_group = (repeat >= _HEAD_PARALLEL_MIN_REPEAT) and (ssm_state_size >= _HEAD_PARALLEL_MIN_SSM_STATE_SIZE)
    can_use_fused_decode = (
        bool(is_decode)
        and (not is_wide_group)
        and (n_groups * num_tokens >= _LOW_BATCH_FUSED_DECODE_MIN_CTAS)
        and (not has_norm_weight or resolved_norm_groups == n_groups)
        and (num_heads % n_groups == 0)
        and (1 <= d_conv <= _MAX_FUSED_DECODE_D_CONV)
        and (ssm_state_size >= _MIN_TC_DIM)
        and (head_dim * repeat <= _MAX_FUSED_DECODE_GROUP_SIZE)
        and (conv_state.ndim == 3)
        and (int(conv_state.shape[0]) == num_slots)
        and (int(conv_state.shape[1]) == conv_dim)
        and (int(conv_state.shape[2]) == d_conv)
        and (not has_conv_bias or conv_bias.shape == (conv_dim,))
        and (use_packed_proj or not has_gate or gate.shape == (num_tokens, intermediate_size))
        and (not has_norm_weight or norm_weight.shape == (intermediate_size,))
    )
    if can_use_fused_decode:
        _zero_base = jnp.asarray(0, dtype=base_x.dtype)
        conv_bias_buf = conv_bias if has_conv_bias else jax.lax.broadcast(_zero_base, (1,))
        norm_weight_buf = norm_weight if has_norm_weight else jax.lax.broadcast(_zero_base, (1,))
        if use_packed_proj:
            _zero_proj = jnp.asarray(0, dtype=projected_in_proj.dtype)
            conv_in_arg = projected_in_proj
            dt_arg = jax.lax.broadcast(_zero_proj, (1, 1))
            gate_arg = jax.lax.broadcast(_zero_proj, (1, 1))
        else:
            conv_in_arg = conv_in
            dt_arg = dt_raw
            gate_arg = gate if has_gate else jax.lax.broadcast(jnp.asarray(0, dtype=conv_in.dtype), (1, 1))

        fused_decode_ffi = _get_fused_decode_ffi(
            num_tokens=num_tokens,
            num_heads=num_heads,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            d_conv=d_conv,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            has_conv_bias=has_conv_bias,
            has_dt_bias=has_dt_bias,
            has_dt_limit=has_dt_limit,
            dt_min=dt_min,
            dt_max=dt_max,
            has_norm_weight=has_norm_weight,
            has_gate=has_gate,
            norm_before_gate=bool(norm_before_gate),
            norm_eps=float(norm_eps),
            x_dtype=conv_in_arg.dtype,
            conv_state_dtype=conv_state.dtype,
            conv_weight_dtype=conv_weight.dtype,
            conv_bias_dtype=conv_bias_buf.dtype,
            dt_dtype=dt_arg.dtype,
            dt_bias_dtype=dt_bias_buf.dtype,
            a_dtype=A_log.dtype,
            d_dtype=D.dtype,
            gate_dtype=gate_arg.dtype,
            norm_weight_dtype=norm_weight_buf.dtype,
            ssm_dtype=ssm_state.dtype,
            conv_weight_channel_last=conv_weight_channel_last,
            use_packed_proj=use_packed_proj,
            proj_dim=proj_dim,
            gate_offset=gate_off if has_gate else 0,
            conv_offset=conv_off,
            dt_offset=dt_off,
        )
        return fused_decode_ffi(
            conv_in_arg,
            dt_arg,
            gate_arg,
            conv_state,
            ssm_state,
            conv_weight,
            conv_bias_buf,
            A_log,
            D,
            dt_bias_buf,
            norm_weight_buf,
            qsl_i32,
            si_i32,
            dist_i32,
        )

    # Path 1B: High-occupancy head-parallel decode (wide multi-head groups, low-batch, or non-fused shapes)
    if is_decode:
        conv_bias_buf = conv_bias if has_conv_bias else jax.lax.broadcast(jnp.asarray(0, dtype=base_x.dtype), (1,))
        conv_in_arg = projected_in_proj if use_packed_proj else conv_in
        conv_out_dtype = jnp.float32
        conv1d_decode_ffi = _get_conv1d_decode_ffi(
            num_tokens=num_tokens,
            conv_dim=conv_dim,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            d_conv=d_conv,
            has_conv_bias=has_conv_bias,
            conv_weight_channel_last=conv_weight_channel_last,
            x_dtype=conv_in_arg.dtype,
            conv_state_dtype=conv_state.dtype,
            conv_weight_dtype=conv_weight.dtype,
            conv_bias_dtype=conv_bias_buf.dtype,
            in_dim=proj_dim if use_packed_proj else conv_dim,
            conv_offset=conv_off if use_packed_proj else 0,
            conv_out_dtype=conv_out_dtype,
        )
        conv_out, updated_conv_state = conv1d_decode_ffi(
            conv_in_arg,
            conv_state,
            conv_weight,
            conv_bias_buf,
            qsl_i32,
            si_i32,
            dist_i32,
        )

        fuse_silu_gate = (not has_norm_weight) and has_gate
        dt_decode_buf = projected_in_proj if use_packed_proj else dt_raw
        if fuse_silu_gate:
            gate_decode_buf = projected_in_proj if use_packed_proj else gate
        else:
            gate_decode_buf = jax.lax.broadcast(jnp.asarray(0, dtype=base_x.dtype), (1, 1))

        decode_y_dtype = jnp.float32 if has_norm_weight else base_x.dtype
        decode_ffi = _get_decode_ffi(
            num_tokens=num_tokens,
            num_heads=num_heads,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            has_dt_bias=has_dt_bias,
            has_dt_limit=has_dt_limit,
            dt_min=dt_min,
            dt_max=dt_max,
            fuse_silu_gate=fuse_silu_gate,
            x_dtype=conv_out.dtype,
            dt_dtype=dt_decode_buf.dtype,
            dt_bias_dtype=dt_bias_buf.dtype,
            a_dtype=A_log.dtype,
            d_dtype=D.dtype,
            gate_dtype=gate_decode_buf.dtype,
            ssm_dtype=ssm_state.dtype,
            dt_in_dim=proj_dim if use_packed_proj else num_heads,
            dt_offset=dt_off if use_packed_proj else 0,
            gate_in_dim=(proj_dim if use_packed_proj else intermediate_size) if fuse_silu_gate else None,
            gate_offset=(gate_off if use_packed_proj else 0) if fuse_silu_gate else 0,
            y_out_dtype=decode_y_dtype,
        )
        y_out, updated_ssm_state = decode_ffi(
            conv_out,
            dt_decode_buf,
            dt_bias_buf,
            A_log,
            D,
            gate_decode_buf,
            ssm_state,
            qsl_i32,
            si_i32,
            dist_i32,
        )
        if not has_norm_weight:
            return y_out, updated_conv_state, updated_ssm_state

        if has_gate:
            gate_norm_buf = projected_in_proj if use_packed_proj else gate
        else:
            gate_norm_buf = jax.lax.broadcast(jnp.asarray(0, dtype=base_x.dtype), (1, 1))
        norm_ffi = _get_rmsnorm_gated_ffi(
            num_tokens=num_tokens,
            intermediate_size=intermediate_size,
            num_qsl_seqs=num_qsl_seqs,
            norm_n_groups=resolved_norm_groups,
            norm_eps=float(norm_eps),
            has_norm_weight=True,
            has_gate=has_gate,
            norm_before_gate=bool(norm_before_gate),
            x_dtype=base_x.dtype,
            gate_dtype=gate_norm_buf.dtype,
            norm_weight_dtype=norm_weight.dtype,
            gate_in_dim=(proj_dim if use_packed_proj else intermediate_size) if has_gate else None,
            gate_offset=(gate_off if use_packed_proj else 0) if has_gate else 0,
            y_in_dtype=y_out.dtype,
        )
        out = norm_ffi(y_out, gate_norm_buf, norm_weight, qsl_i32, dist_i32)
        return out, updated_conv_state, updated_ssm_state

    # Path 2: Varlen prefill / mixed batch
    if use_packed_proj:
        conv_in = projected_in_proj[:, conv_off : conv_off + conv_dim]
        dt_raw = projected_in_proj[:, dt_off : dt_off + num_heads]
        gate = projected_in_proj[:, gate_off : gate_off + intermediate_size] if has_gate else None
    conv_weight_cd = conv_weight.T if conv_weight_channel_last else conv_weight

    # Stage 0: Native TileLang ragged causal depthwise conv1d + bias + SiLU + in-place conv_state.
    # For bfloat16 with grouped RMSNormGated, keep conv_out in FP32 so downstream chunk_states /
    # chunk_output activate the 3-term BF16 Tensor-Core split (A_hi @ B_hi + A_hi @ B_lo + A_lo @ B_hi,
    # ~15-16 bit mantissa precision) and keep D*x in FP32, preventing RMSNorm amplification from
    # flipping bf16 rounding boundaries on large normalized outputs while staying on Tensor Cores.
    use_fp32_conv_out = has_norm_weight and (jnp.dtype(base_x.dtype) == jnp.dtype(jnp.bfloat16))
    conv_in_arg = conv_in.astype(jnp.float32) if use_fp32_conv_out else conv_in
    conv_out, updated_conv_state = ragged_causal_conv1d_tilelang(
        conv_in_arg,
        conv_state,
        conv_weight_cd,
        qsl_i32,
        si_i32,
        dist_i32,
        d_conv=d_conv,
        apply_silu=True,
        bias=conv_bias,
        is_decode=False,
    )

    # Path 2: Varlen Chunked Tensor-Core SSD (or native serial fallback for small dims)
    prefill_y_dtype = jnp.float32 if (has_norm_weight or has_gate) else base_x.dtype
    if head_dim >= _MIN_TC_DIM and ssm_state_size >= _MIN_TC_DIM:
        eff_chunk = _resolve_chunk_size(num_tokens, chunk_size)
        max_chunks = _max_virtual_chunks(num_tokens, num_qsl_seqs, eff_chunk)

        build_chunks_ffi = _get_build_chunks_ffi(
            num_tokens=num_tokens,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            chunk_size=eff_chunk,
            max_chunks=max_chunks,
        )
        bounds_i32 = jnp.asarray((num_tokens, num_slots), dtype=jnp.int32)
        chunk_meta, req_chunk_range = build_chunks_ffi(qsl_i32, si_i32, dist_i32, bounds_i32)

        chunk_states_ffi = _get_chunk_states_ffi(
            num_tokens=num_tokens,
            num_heads=num_heads,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            chunk_size=eff_chunk,
            max_chunks=max_chunks,
            has_dt_bias=has_dt_bias,
            has_dt_limit=has_dt_limit,
            dt_min=dt_min,
            dt_max=dt_max,
            x_dtype=conv_out.dtype,
            dt_dtype=dt_raw.dtype,
            dt_bias_dtype=dt_bias_buf.dtype,
            a_dtype=A_log.dtype,
            gemm_dtype=base_x.dtype,
        )
        dA_cumsum, dt_chunks, states = chunk_states_ffi(conv_out, dt_raw, dt_bias_buf, A_log, chunk_meta)

        state_pass_ffi = _get_state_passing_ffi(
            num_heads=num_heads,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            chunk_size=eff_chunk,
            max_chunks=max_chunks,
            ssm_dtype=ssm_state.dtype,
        )
        prev_states, updated_ssm_state = state_pass_ffi(states, dA_cumsum, ssm_state, req_chunk_range, si_i32)

        chunk_out_ffi = _get_chunk_output_ffi(
            num_tokens=num_tokens,
            num_heads=num_heads,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            chunk_size=eff_chunk,
            max_chunks=max_chunks,
            x_dtype=conv_out.dtype,
            d_dtype=D.dtype,
            y_out_dtype=prefill_y_dtype,
            gemm_dtype=base_x.dtype,
        )
        y_out = chunk_out_ffi(conv_out, D, dA_cumsum, dt_chunks, prev_states, chunk_meta)
    else:
        serial_ffi = _get_serial_ffi(
            num_tokens=num_tokens,
            num_heads=num_heads,
            n_groups=n_groups,
            head_dim=head_dim,
            ssm_state_size=ssm_state_size,
            num_slots=num_slots,
            num_qsl_seqs=num_qsl_seqs,
            num_state_indices=num_state_indices,
            has_dt_bias=has_dt_bias,
            has_dt_limit=has_dt_limit,
            dt_min=dt_min,
            dt_max=dt_max,
            x_dtype=conv_out.dtype,
            dt_dtype=dt_raw.dtype,
            dt_bias_dtype=dt_bias_buf.dtype,
            a_dtype=A_log.dtype,
            d_dtype=D.dtype,
            ssm_dtype=ssm_state.dtype,
            y_out_dtype=prefill_y_dtype,
        )
        y_out, updated_ssm_state = serial_ffi(
            conv_out,
            dt_raw,
            dt_bias_buf,
            A_log,
            D,
            ssm_state,
            qsl_i32,
            si_i32,
            dist_i32,
        )

    # Final stage: grouped RMSNormGated / SiLU gate + exact padding zeroing
    if has_norm_weight or has_gate:
        _zero_base = jnp.asarray(0, dtype=base_x.dtype)
        gate_buf = gate if has_gate else jax.lax.broadcast(_zero_base, (1, 1))
        nw_buf = norm_weight if has_norm_weight else jax.lax.broadcast(_zero_base, (1,))
        norm_ffi = _get_rmsnorm_gated_ffi(
            num_tokens=num_tokens,
            intermediate_size=intermediate_size,
            num_qsl_seqs=num_qsl_seqs,
            norm_n_groups=resolved_norm_groups,
            norm_eps=float(norm_eps),
            has_norm_weight=has_norm_weight,
            has_gate=has_gate,
            norm_before_gate=bool(norm_before_gate),
            x_dtype=base_x.dtype,
            gate_dtype=gate_buf.dtype,
            norm_weight_dtype=nw_buf.dtype,
            y_in_dtype=y_out.dtype,
        )
        out = norm_ffi(y_out, gate_buf, nw_buf, qsl_i32, dist_i32)
        return out, updated_conv_state, updated_ssm_state

    zero_pad_ffi = _get_zero_padding_ffi(
        num_tokens=num_tokens,
        intermediate_size=intermediate_size,
        num_qsl_seqs=num_qsl_seqs,
        x_dtype=y_out.dtype,
    )
    out = zero_pad_ffi(y_out, qsl_i32, dist_i32)
    return out, updated_conv_state, updated_ssm_state
