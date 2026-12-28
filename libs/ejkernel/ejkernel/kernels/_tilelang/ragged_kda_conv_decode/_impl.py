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

"""JAX TVM-FFI glue and two-level dynamic cubin caching for TileLang ``ragged_kda_conv_decode``."""

from __future__ import annotations

import threading
import typing as tp

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._xla.ragged_kda._xla_impl import conv_compute_dtype
from ._kernel import (
    make_kda_conv_decode_fused_prim_func,
    make_kda_conv_step_prim_func,
    make_kda_decode_vtiled_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)})

_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_FUSED_FFI_CACHE: dict[tuple, callable] = {}
_CONV_PRIM_CACHE: dict[tuple, object] = {}
_CONV_FFI_CACHE: dict[tuple, callable] = {}
_VTILED_PRIM_CACHE: dict[tuple, object] = {}
_VTILED_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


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
    """Return a short reason if TileLang ``ragged_kda_conv_decode`` cannot run this call, else ``None``."""
    num_tokens = int(query.shape[0])
    num_heads = int(beta.shape[-1])
    num_slots = int(recurrent_state.shape[0])
    if num_heads < 1 or num_tokens < 1 or num_slots < 1:
        return "TileLang ragged_kda_conv_decode requires positive token, head and slot counts"
    head_dim = int(query.shape[-1]) // num_heads
    v_dim = int(value.shape[-1]) // num_heads
    if min(head_dim, v_dim) < 1 or max(head_dim, v_dim) > 256:
        return f"head dimensions ({head_dim}, {v_dim}) must be in [1, 256]"
    d_conv = int(conv_weights[0].shape[-1])
    if d_conv < 1 or d_conv > 16:
        return f"d_conv={d_conv} must be in [1, 16]"
    if num_slots >= 2**31 or num_tokens * num_heads >= 2**31:
        return "slot and token-head indices must fit in int32"
    resolved_conv = jnp.dtype(conv_dtype)
    for arr_dtype in (
        query.dtype,
        key.dtype,
        value.dtype,
        beta.dtype,
        decay.dtype,
        *(w.dtype for w in conv_weights),
        *(p.dtype for p in conv_pools),
        recurrent_state.dtype,
        resolved_conv,
    ):
        if jnp.dtype(arr_dtype) not in _SUPPORTED_DTYPES:
            return f"dtype {jnp.dtype(arr_dtype).name} is not bfloat16, float16 or float32"
    return None


def _get_fused_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    d_conv: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    qw_dtype,
    kw_dtype,
    vw_dtype,
    qp_dtype,
    kp_dtype,
    vp_dtype,
    state_dtype,
    q_compute_dtype,
    k_compute_dtype,
    v_compute_dtype,
    conv_dtype,
    use_qk_l2norm: bool,
):
    swap_grid = int(num_tokens) > 65535
    use_int64_rec_idx = (int(num_slots) * int(num_heads) * int(head_dim) * int(v_dim)) >= 2_000_000_000
    prim_key = (
        int(num_heads),
        int(head_dim),
        int(v_dim),
        int(d_conv),
        swap_grid,
        use_int64_rec_idx,
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        str(jnp.dtype(v_dtype)),
        str(jnp.dtype(beta_dtype)),
        str(jnp.dtype(decay_dtype)),
        str(jnp.dtype(qw_dtype)),
        str(jnp.dtype(kw_dtype)),
        str(jnp.dtype(vw_dtype)),
        str(jnp.dtype(qp_dtype)),
        str(jnp.dtype(kp_dtype)),
        str(jnp.dtype(vp_dtype)),
        str(jnp.dtype(state_dtype)),
        str(jnp.dtype(q_compute_dtype)),
        str(jnp.dtype(k_compute_dtype)),
        str(jnp.dtype(v_compute_dtype)),
        str(jnp.dtype(conv_dtype)),
        bool(use_qk_l2norm),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _FUSED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_kda_conv_decode_fused_prim_func(
                num_tokens=num_tokens,
                num_slots=num_slots,
                num_heads=num_heads,
                head_dim=head_dim,
                v_dim=v_dim,
                d_conv=d_conv,
                q_dtype=q_dtype,
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                beta_dtype=beta_dtype,
                decay_dtype=decay_dtype,
                qw_dtype=qw_dtype,
                kw_dtype=kw_dtype,
                vw_dtype=vw_dtype,
                qp_dtype=qp_dtype,
                kp_dtype=kp_dtype,
                vp_dtype=vp_dtype,
                state_dtype=state_dtype,
                q_compute_dtype=q_compute_dtype,
                k_compute_dtype=k_compute_dtype,
                v_compute_dtype=v_compute_dtype,
                conv_dtype=conv_dtype,
                use_qk_l2norm=use_qk_l2norm,
            )
            _FUSED_PRIM_CACHE[prim_key] = prim
        nt, ns, h, kd, vd, dc = (
            int(num_tokens),
            int(num_slots),
            int(num_heads),
            int(head_dim),
            int(v_dim),
            int(d_conv),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, h, vd), jnp.float32),
                jax.ShapeDtypeStruct((ns, h * kd, dc), qp_dtype),
                jax.ShapeDtypeStruct((ns, h * kd, dc), kp_dtype),
                jax.ShapeDtypeStruct((ns, h * vd, dc), vp_dtype),
                jax.ShapeDtypeStruct((ns, h, kd, vd), state_dtype),
            ),
            input_output_aliases={8: 1, 9: 2, 10: 3, 11: 4},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FUSED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_conv_step_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    key_dim: int,
    val_dim: int,
    d_conv: int,
    q_dtype,
    k_dtype,
    v_dtype,
    qw_dtype,
    kw_dtype,
    vw_dtype,
    qp_dtype,
    kp_dtype,
    vp_dtype,
    q_compute_dtype,
    k_compute_dtype,
    v_compute_dtype,
    conv_dtype,
):
    swap_grid = int(num_tokens) > 65535
    prim_key = (
        int(key_dim),
        int(val_dim),
        int(d_conv),
        swap_grid,
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        str(jnp.dtype(v_dtype)),
        str(jnp.dtype(qw_dtype)),
        str(jnp.dtype(kw_dtype)),
        str(jnp.dtype(vw_dtype)),
        str(jnp.dtype(qp_dtype)),
        str(jnp.dtype(kp_dtype)),
        str(jnp.dtype(vp_dtype)),
        str(jnp.dtype(q_compute_dtype)),
        str(jnp.dtype(k_compute_dtype)),
        str(jnp.dtype(v_compute_dtype)),
        str(jnp.dtype(conv_dtype)),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _CONV_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _CONV_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_kda_conv_step_prim_func(
                num_tokens=num_tokens,
                num_slots=num_slots,
                key_dim=key_dim,
                val_dim=val_dim,
                d_conv=d_conv,
                q_dtype=q_dtype,
                k_dtype=k_dtype,
                v_dtype=v_dtype,
                qw_dtype=qw_dtype,
                kw_dtype=kw_dtype,
                vw_dtype=vw_dtype,
                qp_dtype=qp_dtype,
                kp_dtype=kp_dtype,
                vp_dtype=vp_dtype,
                q_compute_dtype=q_compute_dtype,
                k_compute_dtype=k_compute_dtype,
                v_compute_dtype=v_compute_dtype,
                conv_dtype=conv_dtype,
            )
            _CONV_PRIM_CACHE[prim_key] = prim
        nt, ns, kdim, vdim, dc = int(num_tokens), int(num_slots), int(key_dim), int(val_dim), int(d_conv)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, kdim), conv_dtype),
                jax.ShapeDtypeStruct((nt, kdim), conv_dtype),
                jax.ShapeDtypeStruct((nt, vdim), conv_dtype),
                jax.ShapeDtypeStruct((ns, kdim, dc), qp_dtype),
                jax.ShapeDtypeStruct((ns, kdim, dc), kp_dtype),
                jax.ShapeDtypeStruct((ns, vdim, dc), vp_dtype),
            ),
            input_output_aliases={6: 3, 7: 4, 8: 5},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CONV_FFI_CACHE[call_key] = ffi
        return ffi


def _get_vtiled_decode_ffi(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    conv_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    use_qk_l2norm: bool,
):
    swap_grid = int(num_tokens) > 65535
    use_int64_rec_idx = (int(num_slots) * int(num_heads) * int(head_dim) * int(v_dim)) >= 2_000_000_000
    prim_key = (
        int(num_heads),
        int(head_dim),
        int(v_dim),
        swap_grid,
        use_int64_rec_idx,
        str(jnp.dtype(conv_dtype)),
        str(jnp.dtype(beta_dtype)),
        str(jnp.dtype(decay_dtype)),
        str(jnp.dtype(state_dtype)),
        bool(use_qk_l2norm),
    )
    call_key = (prim_key, int(num_tokens), int(num_slots))
    with _LOCK:
        cached = _VTILED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _VTILED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_kda_decode_vtiled_prim_func(
                num_tokens=num_tokens,
                num_slots=num_slots,
                num_heads=num_heads,
                head_dim=head_dim,
                v_dim=v_dim,
                conv_dtype=conv_dtype,
                beta_dtype=beta_dtype,
                decay_dtype=decay_dtype,
                state_dtype=state_dtype,
                use_qk_l2norm=use_qk_l2norm,
            )
            _VTILED_PRIM_CACHE[prim_key] = prim
        nt, ns, h, kd, vd = int(num_tokens), int(num_slots), int(num_heads), int(head_dim), int(v_dim)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((nt, h, vd), jnp.float32),
                jax.ShapeDtypeStruct((ns, h, kd, vd), state_dtype),
            ),
            input_output_aliases={5: 1},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _VTILED_FFI_CACHE[call_key] = ffi
        return ffi


def ragged_kda_conv_decode_tilelang(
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
    """Execute fused KDA conv + decode step via native Blackwell TileLang kernels."""
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_kda_conv_decode requires `tilelang` + `jax_tvm_ffi`.")

    num_tokens, key_dim = map(int, query.shape)
    val_dim = int(value.shape[1])
    num_slots, num_heads, head_dim, v_dim = map(int, recurrent_state.shape)
    qw, kw, vw = conv_weights
    qp, kp, vp = conv_pools
    d_conv = int(qw.shape[-1])

    slots_i32 = jnp.asarray(token_slots, dtype=jnp.int32)
    init_i32 = jnp.asarray(token_init, dtype=jnp.int32)
    q_comp = conv_compute_dtype(query.dtype, qp.dtype)
    k_comp = conv_compute_dtype(key.dtype, kp.dtype)
    v_comp = conv_compute_dtype(value.dtype, vp.dtype)
    resolved_conv = jnp.dtype(conv_dtype)

    # Threshold 512 keeps all 148 B300 SMs saturated with >= 3.5 CTAs/SM in Path A
    # (eliminating wave quantization at B=4..8, H=32), while smaller batches run
    # Path B's L2-resident V-tiled BV=16 kernel (256..4096 CTAs).
    if num_tokens * num_heads >= 512:
        fused_ffi = _get_fused_ffi(
            num_tokens=num_tokens,
            num_slots=num_slots,
            num_heads=num_heads,
            head_dim=head_dim,
            v_dim=v_dim,
            d_conv=d_conv,
            q_dtype=query.dtype,
            k_dtype=key.dtype,
            v_dtype=value.dtype,
            beta_dtype=beta.dtype,
            decay_dtype=decay.dtype,
            qw_dtype=qw.dtype,
            kw_dtype=kw.dtype,
            vw_dtype=vw.dtype,
            qp_dtype=qp.dtype,
            kp_dtype=kp.dtype,
            vp_dtype=vp.dtype,
            state_dtype=recurrent_state.dtype,
            q_compute_dtype=q_comp,
            k_compute_dtype=k_comp,
            v_compute_dtype=v_comp,
            conv_dtype=resolved_conv,
            use_qk_l2norm=bool(use_qk_l2norm),
        )
        out, new_qp, new_kp, new_vp, new_rec = fused_ffi(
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
            slots_i32,
            init_i32,
        )
        return out, (new_qp, new_kp, new_vp, new_rec)

    conv_ffi = _get_conv_step_ffi(
        num_tokens=num_tokens,
        num_slots=num_slots,
        key_dim=key_dim,
        val_dim=val_dim,
        d_conv=d_conv,
        q_dtype=query.dtype,
        k_dtype=key.dtype,
        v_dtype=value.dtype,
        qw_dtype=qw.dtype,
        kw_dtype=kw.dtype,
        vw_dtype=vw.dtype,
        qp_dtype=qp.dtype,
        kp_dtype=kp.dtype,
        vp_dtype=vp.dtype,
        q_compute_dtype=q_comp,
        k_compute_dtype=k_comp,
        v_compute_dtype=v_comp,
        conv_dtype=resolved_conv,
    )
    q_post, k_post, v_post, new_qp, new_kp, new_vp = conv_ffi(
        query,
        key,
        value,
        qw,
        kw,
        vw,
        qp,
        kp,
        vp,
        slots_i32,
        init_i32,
    )
    vtiled_ffi = _get_vtiled_decode_ffi(
        num_tokens=num_tokens,
        num_slots=num_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        v_dim=v_dim,
        conv_dtype=resolved_conv,
        beta_dtype=beta.dtype,
        decay_dtype=decay.dtype,
        state_dtype=recurrent_state.dtype,
        use_qk_l2norm=bool(use_qk_l2norm),
    )
    out, new_rec = vtiled_ffi(
        q_post.reshape(num_tokens, num_heads, head_dim),
        k_post.reshape(num_tokens, num_heads, head_dim),
        v_post.reshape(num_tokens, num_heads, v_dim),
        beta,
        decay,
        recurrent_state,
        slots_i32,
        init_i32,
    )
    return out, (new_qp, new_kp, new_vp, new_rec)


__all__ = (
    "_get_conv_step_ffi",
    "_get_fused_ffi",
    "_get_vtiled_decode_ffi",
    "ragged_kda_conv_decode_tilelang",
    "unsupported_reason",
)
