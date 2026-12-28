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

"""JAX TVM-FFI glue and two-level dynamic cubin caching for TileLang GDN decode kernels."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    make_decode_token_map_prim_func,
    make_gdn_conv_decode_fused_prim_func,
    make_gdn_conv_step_prim_func,
    make_gdn_packed_decode_vtiled_prim_func,
    make_grouped_decode_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_INDIRECT_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)})
# Use Path B (conv_step + vtiled, 256*B CTAs) up to B < 128 at n_kq=16 (and B < 256 at n_kq=8)
# so medium decode batches (B=32..64) avoid Path A's 16-24 sequential V-tile passes per CTA.
_FUSED_CONV_DECODE_MIN_WORK = 2048

_GROUPED_PRIM_CACHE: dict[tuple, object] = {}
_GROUPED_FFI_CACHE: dict[tuple, callable] = {}
_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_FUSED_FFI_CACHE: dict[tuple, callable] = {}
_CONV_PRIM_CACHE: dict[tuple, object] = {}
_CONV_FFI_CACHE: dict[tuple, callable] = {}
_VTILED_PRIM_CACHE: dict[tuple, object] = {}
_VTILED_FFI_CACHE: dict[tuple, callable] = {}
_TOKEN_MAP_PRIM_CACHE: dict[tuple, object] = {}
_TOKEN_MAP_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def grouped_decode_unsupported_reason(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None,
    recurrent_state: jax.Array,
) -> str | None:
    """Return a short reason if TileLang ``gated_delta_rule_grouped_decode`` cannot run, else ``None``."""
    batch, heads, dim = map(int, query.shape)
    ratio, width = map(int, value.shape[-2:])
    if batch < 1 or heads < 1 or ratio < 1:
        return "requires non-empty batch, heads, and expand_ratio"
    if min(dim, width) < 1 or max(dim, width) > 256:
        return f"head dims ({dim}, {width}) must be in [1, 256]"
    if batch * heads * ratio >= 2**31:
        return "batch * num_v_heads exceeds int32"
    for arr in (query, key, value, beta, decay, recurrent_state):
        if arr is not None and jnp.dtype(arr.dtype) not in _SUPPORTED_DTYPES:
            return f"unsupported dtype {jnp.dtype(arr.dtype).name}"
    return None


def conv_decode_unsupported_reason(
    conv_input: jax.Array,
    b_raw: jax.Array,
    a_raw: jax.Array,
    conv_weight: jax.Array,
    conv_pool: jax.Array,
    recurrent_pool: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_output_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> str | None:
    """Return a short reason if TileLang ``ragged_gdn_conv_decode`` cannot run, else ``None``."""
    num_tokens = int(conv_input.shape[0])
    num_conv_slots = int(conv_pool.shape[0])
    num_rec_slots = int(recurrent_pool.shape[0])
    num_slots = min(num_conv_slots, num_rec_slots)
    d_conv = int(conv_weight.shape[1])
    if num_tokens < 1 or num_slots < 1:
        return "empty tokens or slots"
    if num_conv_slots >= 2**31 or num_rec_slots >= 2**31:
        return "pool slot count exceeds int32"
    if min(d_k, d_v) < 1 or max(d_k, d_v) > 256:
        return f"head dims ({d_k}, {d_v}) must be in [1, 256]"
    if d_conv < 1 or d_conv > 16:
        return f"d_conv={d_conv} must be in [1, 16]"
    if num_tokens * n_v >= 2**31:
        return "num_tokens * n_v exceeds int32"
    for dt in (
        conv_input.dtype,
        b_raw.dtype,
        a_raw.dtype,
        conv_weight.dtype,
        conv_pool.dtype,
        recurrent_pool.dtype,
        A_log.dtype,
        dt_bias.dtype,
        conv_output_dtype,
        out_dtype,
    ):
        if jnp.dtype(dt) not in _SUPPORTED_DTYPES:
            return f"unsupported dtype {jnp.dtype(dt).name}"
    return None


def _get_grouped_decode_ffi(
    *,
    batch: int,
    num_k_heads: int,
    expand_ratio: int,
    head_dim: int,
    value_dim: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    has_decay: bool,
):
    b_int = int(batch)
    hk = int(num_k_heads)
    r = int(expand_ratio)
    hv = hk * r
    kd = int(head_dim)
    vd = int(value_dim)
    preferred_bv = 16 if (b_int * hv <= 1024) else 32
    swap_grid = b_int > 65535
    use_int64 = (b_int * hv * kd * vd) >= 2_000_000_000
    prim_key = (
        hk,
        r,
        kd,
        vd,
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        str(jnp.dtype(v_dtype)),
        str(jnp.dtype(beta_dtype)),
        str(jnp.dtype(decay_dtype)),
        str(jnp.dtype(state_dtype)),
        bool(has_decay),
        preferred_bv,
        swap_grid,
        use_int64,
    )
    call_key = (prim_key, b_int)
    with _LOCK:
        cached = _GROUPED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GROUPED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_grouped_decode_prim_func(
                num_k_heads=hk,
                expand_ratio=r,
                head_dim=kd,
                value_dim=vd,
                q_dtype=q_dtype,
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                beta_dtype=beta_dtype,
                decay_dtype=decay_dtype,
                state_dtype=state_dtype,
                has_decay=has_decay,
                preferred_bv=preferred_bv,
                swap_grid=swap_grid,
                use_int64_state_idx=use_int64,
            )
            _GROUPED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((b_int, hv, vd), state_dtype),
                jax.ShapeDtypeStruct((b_int, hv, kd, vd), state_dtype),
            ),
            input_output_aliases={5: 1},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GROUPED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_fused_conv_decode_ffi(
    *,
    num_tokens: int,
    num_conv_slots: int,
    num_rec_slots: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    d_conv: int,
    conv_in_dtype,
    b_dtype,
    a_dtype,
    weight_dtype,
    conv_pool_dtype,
    rec_pool_dtype,
    alog_dtype,
    dt_bias_dtype,
    conv_out_dtype,
    out_dtype,
    use_qk_l2norm: bool,
    apply_silu: bool,
    predicate_skip: bool = False,
):
    nt = int(num_tokens)
    ns_c = int(num_conv_slots)
    ns_r = int(num_rec_slots)
    hk = int(n_kq)
    hv = int(n_v)
    kd = int(d_k)
    vd = int(d_v)
    dc = int(d_conv)
    conv_dim = 2 * hk * kd + hv * vd
    swap_grid = nt > 65535
    use_int64_rec = (ns_r * hv * kd * vd) >= 2_000_000_000
    prim_key = (
        hk,
        hv,
        kd,
        vd,
        dc,
        swap_grid,
        use_int64_rec,
        str(jnp.dtype(conv_in_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(weight_dtype)),
        str(jnp.dtype(conv_pool_dtype)),
        str(jnp.dtype(rec_pool_dtype)),
        str(jnp.dtype(alog_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(conv_out_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(use_qk_l2norm),
        bool(apply_silu),
        bool(predicate_skip),
    )
    call_key = (prim_key, nt, ns_c, ns_r)
    with _LOCK:
        cached = _FUSED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gdn_conv_decode_fused_prim_func(
                n_kq=hk,
                n_v=hv,
                d_k=kd,
                d_v=vd,
                d_conv=dc,
                conv_in_dtype=conv_in_dtype,
                b_dtype=b_dtype,
                a_dtype=a_dtype,
                weight_dtype=weight_dtype,
                conv_pool_dtype=conv_pool_dtype,
                rec_pool_dtype=rec_pool_dtype,
                alog_dtype=alog_dtype,
                dt_bias_dtype=dt_bias_dtype,
                conv_out_dtype=conv_out_dtype,
                out_dtype=out_dtype,
                use_qk_l2norm=use_qk_l2norm,
                apply_silu=apply_silu,
                swap_grid=swap_grid,
                use_int64_rec_idx=use_int64_rec,
                predicate_skip=bool(predicate_skip),
            )
            _FUSED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, hv, vd), out_dtype),
                jax.ShapeDtypeStruct((ns_c, conv_dim, dc), conv_pool_dtype),
                jax.ShapeDtypeStruct((ns_r, hv, kd, vd), rec_pool_dtype),
            ),
            input_output_aliases={4: 1, 5: 2},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FUSED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_conv_step_ffi(
    *,
    num_tokens: int,
    num_conv_slots: int,
    conv_dim: int,
    d_conv: int,
    conv_in_dtype,
    weight_dtype,
    conv_pool_dtype,
    conv_out_dtype,
    apply_silu: bool,
    predicate_skip: bool = False,
):
    nt = int(num_tokens)
    ns_c = int(num_conv_slots)
    cdim = int(conv_dim)
    dc = int(d_conv)
    swap_grid = nt > 65535
    prim_key = (
        cdim,
        dc,
        swap_grid,
        str(jnp.dtype(conv_in_dtype)),
        str(jnp.dtype(weight_dtype)),
        str(jnp.dtype(conv_pool_dtype)),
        str(jnp.dtype(conv_out_dtype)),
        bool(apply_silu),
        bool(predicate_skip),
    )
    call_key = (prim_key, nt, ns_c)
    with _LOCK:
        cached = _CONV_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CONV_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gdn_conv_step_prim_func(
                conv_dim=cdim,
                d_conv=dc,
                conv_in_dtype=conv_in_dtype,
                weight_dtype=weight_dtype,
                conv_pool_dtype=conv_pool_dtype,
                conv_out_dtype=conv_out_dtype,
                apply_silu=apply_silu,
                swap_grid=swap_grid,
                predicate_skip=bool(predicate_skip),
            )
            _CONV_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, cdim), conv_out_dtype),
                jax.ShapeDtypeStruct((ns_c, cdim, dc), conv_pool_dtype),
            ),
            input_output_aliases={2: 1},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CONV_FFI_CACHE[call_key] = ffi
        return ffi


def _get_packed_decode_vtiled_ffi(
    *,
    num_tokens: int,
    num_rec_slots: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_out_dtype,
    b_dtype,
    a_dtype,
    rec_pool_dtype,
    alog_dtype,
    dt_bias_dtype,
    out_dtype,
    use_qk_l2norm: bool,
    predicate_skip: bool = False,
):
    nt = int(num_tokens)
    ns_r = int(num_rec_slots)
    hk = int(n_kq)
    hv = int(n_v)
    kd = int(d_k)
    vd = int(d_v)
    swap_grid = nt > 65535
    use_int64_rec = (ns_r * hv * kd * vd) >= 2_000_000_000
    prim_key = (
        hk,
        hv,
        kd,
        vd,
        swap_grid,
        use_int64_rec,
        str(jnp.dtype(conv_out_dtype)),
        str(jnp.dtype(b_dtype)),
        str(jnp.dtype(a_dtype)),
        str(jnp.dtype(rec_pool_dtype)),
        str(jnp.dtype(alog_dtype)),
        str(jnp.dtype(dt_bias_dtype)),
        str(jnp.dtype(out_dtype)),
        bool(use_qk_l2norm),
        bool(predicate_skip),
    )
    call_key = (prim_key, nt, ns_r)
    with _LOCK:
        cached = _VTILED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _VTILED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gdn_packed_decode_vtiled_prim_func(
                n_kq=hk,
                n_v=hv,
                d_k=kd,
                d_v=vd,
                conv_out_dtype=conv_out_dtype,
                b_dtype=b_dtype,
                a_dtype=a_dtype,
                rec_pool_dtype=rec_pool_dtype,
                alog_dtype=alog_dtype,
                dt_bias_dtype=dt_bias_dtype,
                out_dtype=out_dtype,
                use_qk_l2norm=use_qk_l2norm,
                swap_grid=swap_grid,
                use_int64_rec_idx=use_int64_rec,
                predicate_skip=bool(predicate_skip),
            )
            _VTILED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, hv, vd), out_dtype),
                jax.ShapeDtypeStruct((ns_r, hv, kd, vd), rec_pool_dtype),
            ),
            input_output_aliases={3: 1},
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _VTILED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_decode_token_map_ffi(
    *,
    num_tokens: int,
    num_requests: int,
    mask_initial_state: bool,
    force_decode: bool = False,
):
    nt = int(num_tokens)
    nr = int(num_requests)
    bsearch_steps = 16 if nr <= 32768 else max(1, (nr + 1).bit_length() + 1)
    prim_key = (bool(mask_initial_state), bsearch_steps, bool(force_decode))
    call_key = (prim_key, nt, nr)
    with _LOCK:
        cached = _TOKEN_MAP_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _TOKEN_MAP_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_decode_token_map_prim_func(
                mask_initial_state=bool(mask_initial_state),
                bsearch_steps=bsearch_steps,
                force_decode=bool(force_decode),
            )
            _TOKEN_MAP_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt,), jnp.int32),
                jax.ShapeDtypeStruct((nt,), jnp.int32),
            ),
            pass_configs=_INDIRECT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _TOKEN_MAP_FFI_CACHE[call_key] = ffi
        return ffi


def grouped_decode_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None,
    recurrent_state: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Run grouped GDR decode natively on GPU via Blackwell TileLang TVM-FFI."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang gated_delta_rule_grouped_decode requires `tilelang` + `jax_tvm_ffi`.")

    batch, num_k_heads, head_dim = map(int, query.shape)
    expand_ratio, value_dim = map(int, value.shape[-2:])
    has_decay = decay is not None
    decay_buf = decay if decay is not None else beta

    ffi = _get_grouped_decode_ffi(
        batch=batch,
        num_k_heads=num_k_heads,
        expand_ratio=expand_ratio,
        head_dim=head_dim,
        value_dim=value_dim,
        q_dtype=query.dtype,
        k_dtype=key.dtype,
        v_dtype=value.dtype,
        beta_dtype=beta.dtype,
        decay_dtype=decay_buf.dtype,
        state_dtype=recurrent_state.dtype,
        has_decay=has_decay,
    )
    return ffi(query, key, value, beta, decay_buf, recurrent_state)


def ragged_gdn_conv_decode_tilelang(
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
    conv_output_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run fused GDN conv + decode natively on GPU via Blackwell TileLang TVM-FFI."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_gdn_conv_decode requires `tilelang` + `jax_tvm_ffi`.")

    num_tokens, conv_dim = map(int, conv_input.shape)
    num_conv_slots = int(conv_pool.shape[0])
    num_rec_slots = int(recurrent_pool.shape[0])
    d_conv = int(conv_weight.shape[1])

    b_2d = b_raw.reshape(num_tokens, n_v)
    a_2d = a_raw.reshape(num_tokens, n_v)
    slots_i32 = token_slots.astype(jnp.int32)
    init_i32 = token_init.astype(jnp.int32)

    if num_tokens * n_kq >= _FUSED_CONV_DECODE_MIN_WORK:
        fused_ffi = _get_fused_conv_decode_ffi(
            num_tokens=num_tokens,
            num_conv_slots=num_conv_slots,
            num_rec_slots=num_rec_slots,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            d_conv=d_conv,
            conv_in_dtype=conv_input.dtype,
            b_dtype=b_2d.dtype,
            a_dtype=a_2d.dtype,
            weight_dtype=conv_weight.dtype,
            conv_pool_dtype=conv_pool.dtype,
            rec_pool_dtype=recurrent_pool.dtype,
            alog_dtype=A_log.dtype,
            dt_bias_dtype=dt_bias.dtype,
            conv_out_dtype=conv_output_dtype,
            out_dtype=out_dtype,
            use_qk_l2norm=bool(use_qk_l2norm),
            apply_silu=bool(apply_silu),
        )
        return fused_ffi(
            conv_input,
            b_2d,
            a_2d,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            slots_i32,
            init_i32,
        )

    eff_slots = min(num_conv_slots, num_rec_slots)
    bounds_i32 = jnp.asarray((eff_slots,), dtype=jnp.int32)

    conv_ffi = _get_conv_step_ffi(
        num_tokens=num_tokens,
        num_conv_slots=num_conv_slots,
        conv_dim=conv_dim,
        d_conv=d_conv,
        conv_in_dtype=conv_input.dtype,
        weight_dtype=conv_weight.dtype,
        conv_pool_dtype=conv_pool.dtype,
        conv_out_dtype=conv_output_dtype,
        apply_silu=bool(apply_silu),
    )
    post_conv, new_conv_pool = conv_ffi(conv_input, conv_weight, conv_pool, slots_i32, init_i32, bounds_i32)

    vtiled_ffi = _get_packed_decode_vtiled_ffi(
        num_tokens=num_tokens,
        num_rec_slots=num_rec_slots,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        conv_out_dtype=conv_output_dtype,
        b_dtype=b_2d.dtype,
        a_dtype=a_2d.dtype,
        rec_pool_dtype=recurrent_pool.dtype,
        alog_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
        out_dtype=out_dtype,
        use_qk_l2norm=bool(use_qk_l2norm),
    )
    out, new_rec_pool = vtiled_ffi(
        post_conv,
        b_2d,
        a_2d,
        recurrent_pool,
        A_log,
        dt_bias,
        slots_i32,
        init_i32,
        bounds_i32,
    )
    return out, new_conv_pool, new_rec_pool


def ragged_gdn_conv_decode_if_decode_tilelang(
    conv_input: jax.Array,
    b_raw: jax.Array,
    a_raw: jax.Array,
    conv_weight: jax.Array,
    conv_pool: jax.Array,
    recurrent_pool: jax.Array,
    A_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    has_initial_state: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool = True,
    apply_silu: bool = True,
    mask_initial_state: bool = False,
    conv_output_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    assume_decode_only: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run GPU-predicated fused Conv1D + GDN decode when ``distribution[0] == distribution[2]``.

    Executes entirely on GPU with zero ``jax.lax.cond`` / host D2H syncs:
    - If ``distribution[0] == distribution[2]`` (pure decode), updates
      ``conv_pool`` and ``recurrent_pool`` in place via ``input_output_aliases``
      and writes ``out [NT, n_v, d_v]``.
    - If ``distribution[0] != distribution[2]`` (mixed/prefill), early-exits
      in ~1 us leaving ``conv_pool`` and ``recurrent_pool`` completely untouched
      so downstream prefill conv + GDN kernels run directly on them.
    """
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_gdn_conv_decode requires `tilelang` + `jax_tvm_ffi`.")

    num_tokens, conv_dim = map(int, conv_input.shape)
    num_conv_slots = int(conv_pool.shape[0])
    num_rec_slots = int(recurrent_pool.shape[0])
    num_requests = int(state_indices.shape[0])
    d_conv = int(conv_weight.shape[1])

    b_2d = b_raw.reshape(num_tokens, n_v)
    a_2d = a_raw.reshape(num_tokens, n_v)
    qsl_i32 = query_start_loc.astype(jnp.int32)
    si_i32 = state_indices.astype(jnp.int32)
    dist_i32 = distribution.astype(jnp.int32)
    use_mask_init = bool(mask_initial_state and has_initial_state is not None)
    has_init_i32 = has_initial_state.astype(jnp.int32) if use_mask_init else si_i32
    eff_slots = min(num_conv_slots, num_rec_slots)
    bounds_i32 = jnp.asarray((eff_slots,), dtype=jnp.int32)

    force_decode = bool(assume_decode_only) or (num_tokens == 1)
    map_ffi = _get_decode_token_map_ffi(
        num_tokens=num_tokens,
        num_requests=num_requests,
        mask_initial_state=use_mask_init,
        force_decode=force_decode,
    )
    slots_i32, init_i32 = map_ffi(qsl_i32, si_i32, dist_i32, has_init_i32, bounds_i32)

    if num_tokens * n_kq >= _FUSED_CONV_DECODE_MIN_WORK:
        fused_ffi = _get_fused_conv_decode_ffi(
            num_tokens=num_tokens,
            num_conv_slots=num_conv_slots,
            num_rec_slots=num_rec_slots,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            d_conv=d_conv,
            conv_in_dtype=conv_input.dtype,
            b_dtype=b_2d.dtype,
            a_dtype=a_2d.dtype,
            weight_dtype=conv_weight.dtype,
            conv_pool_dtype=conv_pool.dtype,
            rec_pool_dtype=recurrent_pool.dtype,
            alog_dtype=A_log.dtype,
            dt_bias_dtype=dt_bias.dtype,
            conv_out_dtype=conv_output_dtype,
            out_dtype=out_dtype,
            use_qk_l2norm=bool(use_qk_l2norm),
            apply_silu=bool(apply_silu),
            predicate_skip=not force_decode,
        )
        return fused_ffi(
            conv_input,
            b_2d,
            a_2d,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            slots_i32,
            init_i32,
        )

    conv_ffi = _get_conv_step_ffi(
        num_tokens=num_tokens,
        num_conv_slots=num_conv_slots,
        conv_dim=conv_dim,
        d_conv=d_conv,
        conv_in_dtype=conv_input.dtype,
        weight_dtype=conv_weight.dtype,
        conv_pool_dtype=conv_pool.dtype,
        conv_out_dtype=conv_output_dtype,
        apply_silu=bool(apply_silu),
        predicate_skip=not force_decode,
    )
    post_conv, new_conv_pool = conv_ffi(conv_input, conv_weight, conv_pool, slots_i32, init_i32, bounds_i32)

    vtiled_ffi = _get_packed_decode_vtiled_ffi(
        num_tokens=num_tokens,
        num_rec_slots=num_rec_slots,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        conv_out_dtype=conv_output_dtype,
        b_dtype=b_2d.dtype,
        a_dtype=a_2d.dtype,
        rec_pool_dtype=recurrent_pool.dtype,
        alog_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
        out_dtype=out_dtype,
        use_qk_l2norm=bool(use_qk_l2norm),
        predicate_skip=not force_decode,
    )
    out, new_rec_pool = vtiled_ffi(
        post_conv,
        b_2d,
        a_2d,
        recurrent_pool,
        A_log,
        dt_bias,
        slots_i32,
        init_i32,
        bounds_i32,
    )
    return out, new_conv_pool, new_rec_pool


__all__ = (
    "conv_decode_unsupported_reason",
    "grouped_decode_tilelang",
    "grouped_decode_unsupported_reason",
    "ragged_gdn_conv_decode_if_decode_tilelang",
    "ragged_gdn_conv_decode_tilelang",
)
