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

"""JAX TVM-FFI glue for Blackwell-SOTA direct-indexed TileLang MoE decode."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._xla.direct_moe_decode._xla_impl_fwd import validate_direct_moe_decode_shapes
from ._kernel import (
    GATED_ACTIVATIONS,
    make_moe_down_fused_combine_prim_func,
    make_moe_down_fused_single_prim_func,
    make_moe_down_reduce_combine_prim_func,
    make_moe_down_splitk_prim_func,
    make_moe_up_fused_act_prim_func,
    make_moe_up_reduce_act_prim_func,
    make_moe_up_splitk_prim_func,
    resolve_direct_moe_tile,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_VEC_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})

_TARGET_B300_CTAS = 148 * 4  # ~4 waves across all 148 Blackwell B300 SMs
_MAX_SPLIT_K = 16
_MAX_SPLIT_K_TRANSPOSED = 8

_UP_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_UP_FUSED_CACHE: dict[tuple, callable] = {}
_DOWN_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_DOWN_FUSED_CACHE: dict[tuple, callable] = {}
_DOWN_FUSED_COMBINE_PRIM_CACHE: dict[tuple, object] = {}
_DOWN_FUSED_COMBINE_CACHE: dict[tuple, callable] = {}
_UP_SPLITK_PRIM_CACHE: dict[tuple, object] = {}
_UP_SPLITK_CACHE: dict[tuple, callable] = {}
_UP_REDUCE_PRIM_CACHE: dict[tuple, object] = {}
_UP_REDUCE_CACHE: dict[tuple, callable] = {}
_DOWN_SPLITK_PRIM_CACHE: dict[tuple, object] = {}
_DOWN_SPLITK_CACHE: dict[tuple, callable] = {}
_DOWN_COMBINE_PRIM_CACHE: dict[tuple, object] = {}
_DOWN_COMBINE_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pipe_stages_for_splitk(
    k_in: int,
    split_k: int,
    *,
    transpose_weights: bool,
    use_vec_w: bool = False,
    use_int64: bool = False,
) -> int:
    if use_vec_w:
        # The register-direct 2-buffer ping-pong handles any dynamic eff_tiles in one cubin.
        return 0
    if use_int64:
        return 1
    bk = 128 if transpose_weights else 64
    k_tiles = (int(k_in) + bk - 1) // bk
    tiles_per_split = (k_tiles + int(split_k) - 1) // int(split_k)
    return 3 if tiles_per_split >= 3 else (2 if tiles_per_split >= 2 else 1)


def _resolve_split_k(
    tokens: int,
    k: int,
    k_in: int,
    n_out: int,
    *,
    transpose_weights: bool,
    requested: int | None,
    experts: int = 1,
    w_dtype=jnp.bfloat16,
    can_fuse: bool = False,
    n_cta_dim: int | None = None,
    weight_tensors: int = 1,
) -> int:
    """Resolve an HBM3e-saturating split-K factor targeting >= 4 B300 waves (~592 CTAs).

    Small-grid decode (``T * K * n_tiles < 592`` CTAs on 148 Blackwell B300 SMs,
    e.g. Nemotron 3.5 ``T=1`` shared ``K=1`` with 84/116 tiles or routed ``K=6``
    with 348/504 tiles) ALWAYS splits K to saturate 4-8 waves across all SMs,
    unlocking ~6.5-7.2 TB/s instead of SM-starved 0.75-1.96 TB/s. Once
    ``base_ctas >= 592`` (e.g. ``T >= 2`` routed or ``T >= 8`` shared), returns
    ``1`` so single-pass fused kernels eliminate partial traffic and launches.
    """
    _ = can_fuse, n_cta_dim, weight_tensors
    bn_s, bk_s, _, use_vec_split = resolve_direct_moe_tile(
        k=k,
        k_in=k_in,
        n_out=n_out,
        experts=experts,
        w_dtype=w_dtype,
        transpose_weights=transpose_weights,
    )

    if transpose_weights:
        bn, bk = 4, 128
    elif use_vec_split:
        bn, bk = bn_s, bk_s
    else:
        bn, bk = 128, 64

    k_tiles = max(1, (int(k_in) + bk - 1) // bk)

    if requested is not None:
        sk = max(1, int(requested))
        return min(sk, k_tiles)

    n_tiles = max(1, (int(n_out) + bn - 1) // bn)
    base_ctas = max(1, n_tiles * int(tokens) * int(k))
    if base_ctas >= _TARGET_B300_CTAS:
        return 1

    raw_sk = (_TARGET_B300_CTAS + base_ctas - 1) // base_ctas
    max_useful = max(1, k_tiles // 2) if k_tiles >= 2 else 1
    cap = _MAX_SPLIT_K_TRANSPOSED if transpose_weights else _MAX_SPLIT_K
    return max(1, min(cap, max_useful, raw_sk))


def _get_up_fused_ffi(
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    n_up: int,
    inter: int,
    activation: str,
    has_bias: bool,
    x_dtype,
    w_dtype,
    out_dtype,
    bias_dtype,
    *,
    act_limit: float | None = None,
    has_separate_gate: bool = False,
    has_gate_bias: bool = False,
    w_gate_dtype=None,
    gate_bias_dtype=None,
):
    bn, _, _, _ = resolve_direct_moe_tile(
        k=k,
        k_in=hidden,
        n_out=inter,
        experts=experts,
        w_dtype=w_dtype,
        transpose_weights=False,
        total_n_dim=n_up,
    )
    i_tiles = (int(inter) + bn - 1) // bn
    swap_grid = ((int(tokens) * int(k)) > 65535) or ((int(experts) == 1) and (i_tiles <= 65535))
    limit_key = float(act_limit) if activation == "clamped_swiglu" else None
    wg_dt = w_dtype if w_gate_dtype is None else w_gate_dtype
    gb_dt = bias_dtype if gate_bias_dtype is None else gate_bias_dtype
    prim_key = (
        int(hidden),
        int(k),
        int(experts),
        int(n_up),
        int(inter),
        str(activation),
        limit_key,
        bool(has_separate_gate),
        bool(has_gate_bias),
        bool(has_bias),
        bool(swap_grid),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(wg_dt)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(gb_dt)),
        str(jnp.dtype(bias_dtype)),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _UP_FUSED_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _UP_FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_up_fused_act_prim_func(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                n_up=n_up,
                inter=inter,
                activation=activation,
                has_bias=has_bias,
                x_dtype=x_dtype,
                w_dtype=w_dtype,
                out_dtype=out_dtype,
                bias_dtype=bias_dtype,
                act_limit=act_limit,
                has_separate_gate=has_separate_gate,
                has_gate_bias=has_gate_bias,
                w_gate_dtype=wg_dt,
                gate_bias_dtype=gb_dt,
            )
            _UP_FUSED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((tokens, k, inter), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _UP_FUSED_CACHE[call_key] = ffi
        return ffi


def _get_down_fused_ffi(
    tokens: int,
    hidden: int,
    experts: int,
    inter: int,
    has_bias: bool,
    inter_dtype,
    w_dtype,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    bn, _, _, _ = resolve_direct_moe_tile(
        k=1,
        k_in=inter,
        n_out=hidden,
        experts=experts,
        w_dtype=w_dtype,
        transpose_weights=False,
    )
    h_tiles = (int(hidden) + bn - 1) // bn
    swap_grid = (int(tokens) > 65535) or ((int(experts) == 1) and (h_tiles <= 65535))
    prim_key = (
        int(hidden),
        int(experts),
        int(inter),
        bool(has_bias),
        bool(swap_grid),
        str(jnp.dtype(inter_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(topk_weight_dtype)),
        str(jnp.dtype(bias_dtype)),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _DOWN_FUSED_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DOWN_FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_down_fused_single_prim_func(
                tokens=tokens,
                hidden=hidden,
                experts=experts,
                inter=inter,
                has_bias=has_bias,
                inter_dtype=inter_dtype,
                w_dtype=w_dtype,
                out_dtype=out_dtype,
                topk_weight_dtype=topk_weight_dtype,
                bias_dtype=bias_dtype,
            )
            _DOWN_FUSED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((tokens, hidden), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DOWN_FUSED_CACHE[call_key] = ffi
        return ffi


def _get_down_fused_combine_ffi(
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    inter: int,
    has_bias: bool,
    inter_dtype,
    w_dtype,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    swap_grid = int(tokens) > 65535
    prim_key = (
        int(hidden),
        int(k),
        int(experts),
        int(inter),
        bool(has_bias),
        bool(swap_grid),
        str(jnp.dtype(inter_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(topk_weight_dtype)),
        str(jnp.dtype(bias_dtype)),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _DOWN_FUSED_COMBINE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DOWN_FUSED_COMBINE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_down_fused_combine_prim_func(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                inter=inter,
                has_bias=has_bias,
                inter_dtype=inter_dtype,
                w_dtype=w_dtype,
                out_dtype=out_dtype,
                topk_weight_dtype=topk_weight_dtype,
                bias_dtype=bias_dtype,
            )
            _DOWN_FUSED_COMBINE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((tokens, hidden), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DOWN_FUSED_COMBINE_CACHE[call_key] = ffi
        return ffi


def _get_up_splitk_ffi(
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    n_up: int,
    split_k: int,
    x_dtype,
    w_dtype,
    transpose_weights: bool,
):
    bn_v, _, _, use_vec_w = resolve_direct_moe_tile(
        k=k,
        k_in=hidden,
        n_out=n_up,
        experts=experts,
        w_dtype=w_dtype,
        transpose_weights=bool(transpose_weights),
    )
    use_int64 = (int(experts) * int(hidden) * int(n_up)) >= 2_000_000_000
    pipe_stages = _pipe_stages_for_splitk(
        hidden,
        split_k,
        transpose_weights=bool(transpose_weights),
        use_vec_w=use_vec_w,
        use_int64=use_int64,
    )
    n_tiles = (int(n_up) + bn_v - 1) // bn_v if use_vec_w else 0
    swap_grid = ((int(tokens) * int(k)) > 65535) or (use_vec_w and (int(experts) == 1) and (n_tiles <= 65535))
    prim_key = (
        int(hidden),
        int(k),
        int(experts),
        int(n_up),
        int(pipe_stages),
        bool(swap_grid),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(w_dtype)),
        bool(transpose_weights),
    )
    call_key = (prim_key, int(tokens), int(split_k))
    with _LOCK:
        cached = _UP_SPLITK_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _UP_SPLITK_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_up_splitk_prim_func(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                n_up=n_up,
                split_k=split_k,
                x_dtype=x_dtype,
                w_dtype=w_dtype,
                transpose_weights=transpose_weights,
            )
            _UP_SPLITK_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((split_k, tokens, k, n_up), jnp.float32),
            pass_configs=_VEC_PASS_CONFIGS if use_vec_w else None,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _UP_SPLITK_CACHE[call_key] = ffi
        return ffi


def _get_up_reduce_ffi(
    tokens: int,
    k: int,
    experts: int,
    n_up: int,
    inter: int,
    split_k: int,
    activation: str,
    has_bias: bool,
    out_dtype,
    bias_dtype,
    *,
    act_limit: float | None = None,
    has_separate_gate: bool = False,
    has_gate_bias: bool = False,
    gate_bias_dtype=None,
):
    swap_grid = (int(tokens) * int(k)) > 65535
    limit_key = float(act_limit) if activation == "clamped_swiglu" else None
    gb_dt = bias_dtype if gate_bias_dtype is None else gate_bias_dtype
    prim_key = (
        int(k),
        int(experts),
        int(n_up),
        int(inter),
        str(activation),
        limit_key,
        bool(has_separate_gate),
        bool(has_gate_bias),
        bool(has_bias),
        bool(swap_grid),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(gb_dt)),
        str(jnp.dtype(bias_dtype)),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _UP_REDUCE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _UP_REDUCE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_up_reduce_act_prim_func(
                tokens=tokens,
                k=k,
                experts=experts,
                n_up=n_up,
                inter=inter,
                split_k=split_k,
                activation=activation,
                has_bias=has_bias,
                out_dtype=out_dtype,
                bias_dtype=bias_dtype,
                act_limit=act_limit,
                has_separate_gate=has_separate_gate,
                has_gate_bias=has_gate_bias,
                gate_bias_dtype=gb_dt,
            )
            _UP_REDUCE_PRIM_CACHE[prim_key] = prim
        use_vec_red = (int(inter) >= 128) and ((int(inter) % 128) == 0)
        out_spec = (
            jax.ShapeDtypeStruct((tokens, k, int(inter) // 4, 4), out_dtype)
            if use_vec_red
            else jax.ShapeDtypeStruct((tokens, k, inter), out_dtype)
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _UP_REDUCE_CACHE[call_key] = ffi
        return ffi


def _get_down_splitk_ffi(
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    inter: int,
    split_k: int,
    inter_dtype,
    w_dtype,
    transpose_weights: bool,
):
    bn_v, _, _, use_vec_w = resolve_direct_moe_tile(
        k=k,
        k_in=inter,
        n_out=hidden,
        experts=experts,
        w_dtype=w_dtype,
        transpose_weights=bool(transpose_weights),
    )
    use_int64 = (int(experts) * int(inter) * int(hidden)) >= 2_000_000_000
    pipe_stages = _pipe_stages_for_splitk(
        inter,
        split_k,
        transpose_weights=bool(transpose_weights),
        use_vec_w=use_vec_w,
        use_int64=use_int64,
    )
    h_tiles = (int(hidden) + bn_v - 1) // bn_v if use_vec_w else 0
    swap_grid = ((int(tokens) * int(k)) > 65535) or (use_vec_w and (int(experts) == 1) and (h_tiles <= 65535))
    prim_key = (
        int(hidden),
        int(k),
        int(experts),
        int(inter),
        int(pipe_stages),
        bool(swap_grid),
        str(jnp.dtype(inter_dtype)),
        str(jnp.dtype(w_dtype)),
        bool(transpose_weights),
    )
    call_key = (prim_key, int(tokens), int(split_k))
    with _LOCK:
        cached = _DOWN_SPLITK_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DOWN_SPLITK_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_down_splitk_prim_func(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                inter=inter,
                split_k=split_k,
                inter_dtype=inter_dtype,
                w_dtype=w_dtype,
                transpose_weights=transpose_weights,
            )
            _DOWN_SPLITK_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((split_k, tokens, k, hidden), jnp.float32),
            pass_configs=_VEC_PASS_CONFIGS if use_vec_w else None,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DOWN_SPLITK_CACHE[call_key] = ffi
        return ffi


def _get_down_combine_ffi(
    tokens: int,
    hidden: int,
    k: int,
    experts: int,
    split_k: int,
    has_bias: bool,
    out_dtype,
    topk_weight_dtype,
    bias_dtype,
):
    swap_grid = int(tokens) > 65535
    prim_key = (
        int(hidden),
        int(k),
        int(experts),
        bool(has_bias),
        bool(swap_grid),
        str(jnp.dtype(out_dtype)),
        str(jnp.dtype(topk_weight_dtype)),
        str(jnp.dtype(bias_dtype)),
    )
    call_key = (prim_key, int(tokens))
    with _LOCK:
        cached = _DOWN_COMBINE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DOWN_COMBINE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_moe_down_reduce_combine_prim_func(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                split_k=split_k,
                has_bias=has_bias,
                out_dtype=out_dtype,
                topk_weight_dtype=topk_weight_dtype,
                bias_dtype=bias_dtype,
            )
            _DOWN_COMBINE_PRIM_CACHE[prim_key] = prim
        use_vec_cmb = (int(hidden) >= 128) and ((int(hidden) % 128) == 0)
        out_spec = (
            jax.ShapeDtypeStruct((tokens, int(hidden) // 4, 4), out_dtype)
            if use_vec_cmb
            else jax.ShapeDtypeStruct((tokens, hidden), out_dtype)
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DOWN_COMBINE_CACHE[call_key] = ffi
        return ffi


def direct_moe_decode_tilelang(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    *,
    activation: str = "swiglu",
    act_limit: float | None = None,
    w_gate: jax.Array | None = None,
    w_gate_bias: jax.Array | None = None,
    w_up_bias: jax.Array | None = None,
    w_down_bias: jax.Array | None = None,
    transpose_weights: bool = False,
    split_k_up: int | None = None,
    split_k_down: int | None = None,
) -> jax.Array:
    """Execute direct-indexed MoE decode natively on GPU via 2-4 TileLang kernels."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("TileLang TVM-FFI support is unavailable for direct_moe_decode.")

    tokens, hidden, k, experts, n_up, inter, canonical = validate_direct_moe_decode_shapes(
        x,
        topk_ids,
        topk_weights,
        w_up,
        w_down,
        activation=activation,
        act_limit=act_limit,
        w_gate=w_gate,
        w_gate_bias=w_gate_bias,
        w_up_bias=w_up_bias,
        w_down_bias=w_down_bias,
        transpose_weights=transpose_weights,
    )
    if tokens == 0:
        return jnp.empty((0, hidden), dtype=x.dtype)

    for name, arr in (
        ("x", x),
        ("topk_weights", topk_weights),
        ("w_gate", w_gate),
        ("w_up", w_up),
        ("w_down", w_down),
        ("w_gate_bias", w_gate_bias),
        ("w_up_bias", w_up_bias),
        ("w_down_bias", w_down_bias),
    ):
        if arr is not None and jnp.dtype(arr.dtype) not in _SUPPORTED_DTYPES:
            raise EjkernelRuntimeError(
                f"tile-lang direct_moe_decode supports float16/bfloat16/float32, got {name}.dtype={arr.dtype}."
            )

    ids_i32 = topk_ids if jnp.dtype(topk_ids.dtype) == jnp.int32 else topk_ids.astype(jnp.int32)
    trans = bool(transpose_weights)
    has_separate_gate = w_gate is not None
    is_gated = canonical in GATED_ACTIVATIONS

    bn_u, bk_u, th_u, use_vec_up = resolve_direct_moe_tile(
        k=k,
        k_in=hidden,
        n_out=inter,
        experts=experts,
        w_dtype=w_up.dtype,
        transpose_weights=trans,
        total_n_dim=n_up,
    )
    if has_separate_gate:
        bn_g, bk_g, th_g, use_vec_gate = resolve_direct_moe_tile(
            k=k,
            k_in=hidden,
            n_out=inter,
            experts=experts,
            w_dtype=w_gate.dtype,
            transpose_weights=trans,
            total_n_dim=inter,
        )
        use_vec_up = use_vec_up and use_vec_gate and (bn_u, bk_u, th_u) == (bn_g, bk_g, th_g)
    bn_d, _, _, use_vec_down = resolve_direct_moe_tile(
        k=k,
        k_in=inter,
        n_out=hidden,
        experts=experts,
        w_dtype=w_down.dtype,
        transpose_weights=trans,
    )

    sk_up = _resolve_split_k(
        tokens,
        k,
        hidden,
        n_up,
        transpose_weights=trans,
        requested=split_k_up,
        experts=experts,
        w_dtype=w_up.dtype,
        can_fuse=(not trans) and use_vec_up,
        n_cta_dim=inter,
        weight_tensors=2 if has_separate_gate else 1,
    )
    sk_down = _resolve_split_k(
        tokens,
        k,
        inter,
        hidden,
        transpose_weights=trans,
        requested=split_k_down,
        experts=experts,
        w_dtype=w_down.dtype,
        can_fuse=(not trans) and (k == 1),
        n_cta_dim=hidden,
    )

    has_gate_bias = w_gate_bias is not None
    has_up_bias = w_up_bias is not None
    has_down_bias = w_down_bias is not None
    _zero_x = jnp.asarray(0, dtype=x.dtype)
    gate_bias_buf = w_gate_bias if has_gate_bias else jax.lax.broadcast(_zero_x, (1, 1))
    up_bias_buf = w_up_bias if has_up_bias else jax.lax.broadcast(_zero_x, (1, 1))
    down_bias_buf = w_down_bias if has_down_bias else jax.lax.broadcast(_zero_x, (1, 1))

    if sk_up == 1 and not trans and use_vec_up:
        up_fused_ffi = _get_up_fused_ffi(
            tokens=tokens,
            hidden=hidden,
            k=k,
            experts=experts,
            n_up=n_up,
            inter=inter,
            activation=canonical,
            has_bias=has_up_bias,
            x_dtype=x.dtype,
            w_dtype=w_up.dtype,
            out_dtype=x.dtype,
            bias_dtype=up_bias_buf.dtype,
            act_limit=act_limit,
            has_separate_gate=has_separate_gate,
            has_gate_bias=has_gate_bias,
            w_gate_dtype=w_gate.dtype if has_separate_gate else w_up.dtype,
            gate_bias_dtype=gate_bias_buf.dtype,
        )
        if is_gated:
            w_gate_buf = w_gate if has_separate_gate else jax.lax.broadcast(jnp.asarray(0, dtype=w_up.dtype), (1, 1, 1))
            inter_act = up_fused_ffi(x, ids_i32, w_gate_buf, w_up, gate_bias_buf, up_bias_buf)
        else:
            inter_act = up_fused_ffi(x, ids_i32, w_up, up_bias_buf)
    else:
        if has_separate_gate:
            gate_splitk_ffi = _get_up_splitk_ffi(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                n_up=inter,
                split_k=sk_up,
                x_dtype=x.dtype,
                w_dtype=w_gate.dtype,
                transpose_weights=trans,
            )
            up_splitk_ffi = _get_up_splitk_ffi(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                n_up=inter,
                split_k=sk_up,
                x_dtype=x.dtype,
                w_dtype=w_up.dtype,
                transpose_weights=trans,
            )
            partials_gate = gate_splitk_ffi(x, ids_i32, w_gate)
            partials_up = up_splitk_ffi(x, ids_i32, w_up)
        else:
            up_splitk_ffi = _get_up_splitk_ffi(
                tokens=tokens,
                hidden=hidden,
                k=k,
                experts=experts,
                n_up=n_up,
                split_k=sk_up,
                x_dtype=x.dtype,
                w_dtype=w_up.dtype,
                transpose_weights=trans,
            )
            partials_gate = up_splitk_ffi(x, ids_i32, w_up)
            partials_up = jax.lax.broadcast(jnp.asarray(0.0, dtype=jnp.float32), (1, 1, 1, 1))

        up_reduce_ffi = _get_up_reduce_ffi(
            tokens=tokens,
            k=k,
            experts=experts,
            n_up=n_up,
            inter=inter,
            split_k=sk_up,
            activation=canonical,
            has_bias=has_up_bias,
            out_dtype=x.dtype,
            bias_dtype=up_bias_buf.dtype,
            act_limit=act_limit,
            has_separate_gate=has_separate_gate,
            has_gate_bias=has_gate_bias,
            gate_bias_dtype=gate_bias_buf.dtype,
        )
        if inter >= 128 and (inter % 128) == 0:
            pg_vec = partials_gate.reshape(sk_up, tokens, k, n_up // 4, 4)
            pu_vec = (
                partials_up.reshape(sk_up, tokens, k, inter // 4, 4)
                if has_separate_gate
                else jax.lax.broadcast(jnp.asarray(0.0, dtype=jnp.float32), (1, 1, 1, 1, 1))
            )
            gb_vec = (
                gate_bias_buf.reshape(experts, inter // 4, 4)
                if (has_separate_gate and has_gate_bias)
                else jax.lax.broadcast(jnp.asarray(0, dtype=gate_bias_buf.dtype), (1, 1, 1))
            )
            ub_vec = (
                up_bias_buf.reshape(experts, n_up // 4, 4)
                if has_up_bias
                else jax.lax.broadcast(jnp.asarray(0, dtype=up_bias_buf.dtype), (1, 1, 1))
            )
            inter_act = up_reduce_ffi(pg_vec, pu_vec, ids_i32, gb_vec, ub_vec).reshape(tokens, k, inter)
        else:
            inter_act = up_reduce_ffi(partials_gate, partials_up, ids_i32, gate_bias_buf, up_bias_buf)

    if sk_down == 1 and k == 1 and not trans and use_vec_down:
        down_fused_ffi = _get_down_fused_ffi(
            tokens=tokens,
            hidden=hidden,
            experts=experts,
            inter=inter,
            has_bias=has_down_bias,
            inter_dtype=inter_act.dtype,
            w_dtype=w_down.dtype,
            out_dtype=x.dtype,
            topk_weight_dtype=topk_weights.dtype,
            bias_dtype=down_bias_buf.dtype,
        )
        return down_fused_ffi(inter_act, ids_i32, topk_weights, w_down, down_bias_buf)

    h_tiles_down = (hidden + bn_d - 1) // bn_d
    if sk_down == 1 and k > 1 and not trans and use_vec_down and (tokens * h_tiles_down >= _TARGET_B300_CTAS):
        down_fused_combine_ffi = _get_down_fused_combine_ffi(
            tokens=tokens,
            hidden=hidden,
            k=k,
            experts=experts,
            inter=inter,
            has_bias=has_down_bias,
            inter_dtype=inter_act.dtype,
            w_dtype=w_down.dtype,
            out_dtype=x.dtype,
            topk_weight_dtype=topk_weights.dtype,
            bias_dtype=down_bias_buf.dtype,
        )
        return down_fused_combine_ffi(inter_act, ids_i32, topk_weights, w_down, down_bias_buf)

    down_splitk_ffi = _get_down_splitk_ffi(
        tokens=tokens,
        hidden=hidden,
        k=k,
        experts=experts,
        inter=inter,
        split_k=sk_down,
        inter_dtype=inter_act.dtype,
        w_dtype=w_down.dtype,
        transpose_weights=trans,
    )
    partials_down = down_splitk_ffi(inter_act, ids_i32, w_down)

    down_combine_ffi = _get_down_combine_ffi(
        tokens=tokens,
        hidden=hidden,
        k=k,
        experts=experts,
        split_k=sk_down,
        has_bias=has_down_bias,
        out_dtype=x.dtype,
        topk_weight_dtype=topk_weights.dtype,
        bias_dtype=down_bias_buf.dtype,
    )
    if hidden >= 128 and (hidden % 128) == 0:
        pd_vec = partials_down.reshape(sk_down, tokens, k, hidden // 4, 4)
        db_vec = (
            down_bias_buf.reshape(experts, hidden // 4, 4)
            if has_down_bias
            else jax.lax.broadcast(jnp.asarray(0, dtype=down_bias_buf.dtype), (1, 1, 1))
        )
        return down_combine_ffi(pd_vec, ids_i32, topk_weights, db_vec).reshape(tokens, hidden)
    return down_combine_ffi(partials_down, ids_i32, topk_weights, down_bias_buf)


__all__ = ("direct_moe_decode_tilelang",)
