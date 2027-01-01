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

"""Thin JAX ``custom_vjp`` wrapper over unified SM100 TileLang core for KDA (``kda_chunk``)."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.kda_chunk._xla_impl import resolve_precision

from ..._registry import Backend, Platform, kernel_registry
from .._chunked_delta_sm100 import (
    get_sm100_bwd_dh_ffi,
    get_sm100_bwd_fused_ffi,
    get_sm100_chunk_out_ffi,
    get_sm100_init_ffi,
    get_sm100_local_run_ffi,
    get_sm100_state_rec_ffi,
    get_sm100_wy_prep_ffi,
    is_sm100_gpu,
)


def _can_use_sm100_kda(
    L: int,
    K: int,
    V: int,
    cs: int,
    return_chunk_states: bool,
    high_prec: bool,
    qkv_dtype,
    decay_lower_bound: float | None,
    pairwise: str,
) -> bool:
    if (not is_sm100_gpu()) or (not has_tilelang_ffi_support()):
        return False
    if high_prec or jnp.dtype(qkv_dtype) != jnp.dtype(jnp.bfloat16) or L <= 16 or K != 128 or V != 128:
        return False
    if pairwise == "dense" or (decay_lower_bound is not None and float(decay_lower_bound) < -2.4):
        return False
    return (cs % 64 == 0) if return_chunk_states else (cs >= 64)


@jax.custom_vjp
def _kda_init_state(q, v):
    B, H, L, K = q.shape
    return get_sm100_init_ffi(B, L, H, H, K, v.shape[-1], q.dtype, vector_gate=True)(q)


def _kda_init_state_fwd(q, v):
    return _kda_init_state(q, v), None


def _kda_init_state_bwd(residual, g):
    return None, None


_kda_init_state.defvjp(_kda_init_state_fwd, _kda_init_state_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11))
def _kda_chunk_core(
    q, k, v, beta, decay, initial_state, local_run, valid, cpo, use_qk_l2norm, use_seg, return_chunk_states
):
    outputs, _ = _kda_chunk_fwd(
        q, k, v, beta, decay, initial_state, local_run, valid, cpo, use_qk_l2norm, use_seg, return_chunk_states
    )
    return outputs


def _kda_chunk_fwd(
    q, k, v, beta, decay, initial_state, local_run, valid, cpo, use_qk_l2norm, use_seg, return_chunk_states
):
    B, H, L, _ = q.shape
    NC_out = (((L + 63) // 64) + cpo - 1) // cpo
    lr_p = local_run if use_seg else q
    val_p = valid if use_seg else q
    scale = 1.0 / math.sqrt(128)

    W, U, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv = get_sm100_wy_prep_ffi(
        B, L, H, H, scale, True, use_qk_l2norm, jnp.bfloat16, vector_gate=True, use_seg=use_seg
    )(q, k, v, beta, decay, lr_p, val_p)
    hf, prev_h, v_new_all, post_h = get_sm100_state_rec_ffi(
        B, L, H, H, True, jnp.bfloat16, vector_gate=True, cpo=cpo, emit_post_h=return_chunk_states, use_seg=use_seg
    )(W, U, K_hat, G_cs, local_run if use_seg else W, initial_state)
    out = get_sm100_chunk_out_ffi(B, L, H, H, True, jnp.bfloat16, vector_gate=True, use_seg=use_seg)(
        Q_hat, K_hat, G_cs, Attn_qk, prev_h, v_new_all, local_run if use_seg else Q_hat
    )

    W = jax.ad_checkpoint.checkpoint_name(W, "kda_fwd_wy")
    G_cs = jax.ad_checkpoint.checkpoint_name(G_cs, "kda_fwd_wy")
    T_mat = jax.ad_checkpoint.checkpoint_name(T_mat, "kda_fwd_wy")
    Attn_qk = jax.ad_checkpoint.checkpoint_name(Attn_qk, "kda_fwd_wy")
    Q_hat = jax.ad_checkpoint.checkpoint_name(Q_hat, "kda_fwd_wy")
    K_hat = jax.ad_checkpoint.checkpoint_name(K_hat, "kda_fwd_wy")
    Q_inv = jax.ad_checkpoint.checkpoint_name(Q_inv, "kda_fwd_wy")
    K_inv = jax.ad_checkpoint.checkpoint_name(K_inv, "kda_fwd_wy")
    out = jax.ad_checkpoint.checkpoint_name(out, "kda_fwd_out")
    prev_h = jax.ad_checkpoint.checkpoint_name(prev_h, "kda_fwd_prev_h")
    v_new_all = jax.ad_checkpoint.checkpoint_name(v_new_all, "kda_fwd_v_new")

    residual = (v, beta, W, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv, prev_h, v_new_all, local_run, valid)
    if return_chunk_states:
        return (out, hf, post_h.reshape(B, NC_out, H, 128, 128)), residual
    return (out, hf), residual


def _kda_chunk_bwd(cpo, use_qk_l2norm, use_seg, return_chunk_states, residual, g):
    v, beta, W, G_cs, T_mat, Attn_qk, Q_hat, K_hat, Q_inv, K_inv, prev_h, v_new_all, local_run, valid = residual
    B, H, L, _ = v.shape
    NC_out = (((L + 63) // 64) + cpo - 1) // cpo
    if return_chunk_states:
        g_out, g_hf, g_post = g
        d_post = g_post.astype(jnp.float32).reshape(B * NC_out, H, 128, 128)
    else:
        g_out, g_hf = g
        d_post = g_hf.astype(jnp.float32)
    d_o = g_out.astype(jnp.bfloat16)
    d_hf = g_hf.astype(jnp.float32)
    lr_f = local_run if use_seg else Q_hat
    val_f = valid if use_seg else Q_hat

    dH_all, dV_new_all, dh0 = get_sm100_bwd_dh_ffi(
        B, L, H, H, True, jnp.bfloat16, vector_gate=True, cpo=cpo, use_seg=use_seg, use_post_grad=return_chunk_states
    )(Q_hat, K_hat, W, G_cs, Attn_qk, lr_f, d_o, d_hf, d_post)
    dq, dk, dv, dbeta, ddecay = get_sm100_bwd_fused_ffi(
        B, L, H, H, 1.0 / math.sqrt(128), True, use_qk_l2norm, jnp.bfloat16, vector_gate=True, use_seg=use_seg
    )(v, beta, Q_hat, K_hat, Q_inv, K_inv, G_cs, T_mat, W, prev_h, dH_all, v_new_all, dV_new_all, d_o, lr_f, val_f)
    return dq, dk, dv, dbeta, ddecay, dh0, None, None


_kda_chunk_core.defvjp(_kda_chunk_fwd, _kda_chunk_bwd)


def kda_chunk_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    initial_state: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    continue_initial_state: bool = False,
    return_chunk_states: bool = False,
    precision: str = "highest",
    block_h: int = 1,
    backward: str = "pallas",
    bwd_reduce: str = "vpu",
    decay_lower_bound: float | None = None,
    pairwise: str = "auto",
) -> tuple[jax.Array, ...]:
    """Execute chunked KDA via SM100 TileLang on B300 (``K=V=128, bf16, default``), else XLA."""
    B, _H, L, K = query.shape
    V = value.shape[-1]
    qkv_dtype = jnp.result_type(query.dtype, key.dtype, value.dtype)
    high_prec = resolve_precision(precision) == lax.Precision.HIGHEST
    cs = int(chunk_size)

    if not _can_use_sm100_kda(L, K, V, cs, return_chunk_states, high_prec, qkv_dtype, decay_lower_bound, pairwise):
        xla_impl = kernel_registry.get("kda_chunk", platform=Platform.XLA, backend=Backend.ANY)
        return xla_impl(
            query,
            key,
            value,
            beta,
            decay,
            initial_state,
            segment_ids,
            chunk_size=cs,
            use_qk_l2norm=use_qk_l2norm,
            continue_initial_state=continue_initial_state,
            return_chunk_states=return_chunk_states,
            precision=precision,
            block_h=block_h,
            backward=backward,
            bwd_reduce=bwd_reduce,
            decay_lower_bound=decay_lower_bound,
            pairwise=pairwise,
        )

    q_in, k_in, v_in = query.astype(qkv_dtype), key.astype(qkv_dtype), value.astype(qkv_dtype)
    beta_in, decay_in = beta.astype(jnp.float32), decay.astype(jnp.float32)
    h0 = _kda_init_state(q_in, v_in) if initial_state is None else initial_state.astype(jnp.float32)

    use_seg = segment_ids is not None
    cpo = (cs // 64) if return_chunk_states else 1
    if use_seg:
        seg_arr = segment_ids.astype(jnp.int32)
        seg_len = int(seg_arr.shape[1])
        seg_in = seg_arr if seg_len > 0 else q_in[:, 0, :1, 0].astype(jnp.int32)
        local_run, valid = get_sm100_local_run_ffi(B, L, seg_len, continue_initial_state)(seg_in)
    else:
        local_run, valid = q_in, q_in

    return _kda_chunk_core(
        q_in,
        k_in,
        v_in,
        beta_in,
        decay_in,
        h0,
        local_run,
        valid,
        cpo,
        bool(use_qk_l2norm),
        use_seg,
        bool(return_chunk_states),
    )
