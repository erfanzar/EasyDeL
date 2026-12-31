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

"""Thin JAX ``custom_vjp`` wrapper over unified SM100 TileLang core for Gated Delta Rule."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from .._chunked_delta_sm100 import (
    get_sm100_bwd_dh_ffi,
    get_sm100_bwd_fused_ffi,
    get_sm100_chunk_out_ffi,
    get_sm100_init_ffi,
    get_sm100_reduce_qk_ffi,
    get_sm100_state_rec_ffi,
    get_sm100_wy_prep_ffi,
    is_sm100_gpu,
)


def _can_use_sm100_gdr(q, k, v, *, chunk_size: int, use_chunked: bool, seg_ids, use_phase1_dtype: bool) -> bool:
    if (not is_sm100_gpu()) or (not has_tilelang_ffi_support()):
        return False
    if (not use_chunked) or (seg_ids is not None) or use_phase1_dtype:
        return False
    _, S, _, Dq = q.shape
    return (
        S > 16
        and int(chunk_size) >= 64
        and Dq == 128
        and v.shape[3] == 128
        and jnp.dtype(q.dtype) == jnp.dtype(jnp.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    )


@jax.custom_vjp
def _gdr_init_state(q, v):
    B, S, Hq, Dq = q.shape
    return get_sm100_init_ffi(B, S, Hq, v.shape[2], Dq, v.shape[3], q.dtype, vector_gate=False)(q)


def _gdr_init_state_fwd(q, v):
    return _gdr_init_state(q, v), None


def _gdr_init_state_bwd(residual, g):
    return None, None


_gdr_init_state.defvjp(_gdr_init_state_fwd, _gdr_init_state_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8))
def _gdr_chunk_core(q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm):
    (o, hf), _ = _gdr_chunk_fwd(q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm)
    return o, hf


def _gdr_chunk_fwd(q, k, v, beta, decay_buf, initial_state, softmax_scale, use_decay, use_qk_l2norm):
    B, S, Hq, _ = q.shape
    Hv = v.shape[2]
    W, U, G_cs, T_mat, _aqk, Q_hat, K_hat, Q_inv, K_inv = get_sm100_wy_prep_ffi(
        B, S, Hq, Hv, softmax_scale, use_decay, use_qk_l2norm, q.dtype, vector_gate=False
    )(q, k, v, beta, decay_buf, q, q)
    hf, prev_h, v_new_all, _post_h = get_sm100_state_rec_ffi(B, S, Hq, Hv, use_decay, q.dtype, vector_gate=False)(
        W, U, K_hat, G_cs, W, initial_state
    )
    o = get_sm100_chunk_out_ffi(B, S, Hq, Hv, use_decay, q.dtype, vector_gate=False)(
        Q_hat, K_hat, G_cs, Q_hat, prev_h, v_new_all, Q_hat
    )

    W = jax.ad_checkpoint.checkpoint_name(W, "gdr_fwd_wy")
    G_cs = jax.ad_checkpoint.checkpoint_name(G_cs, "gdr_fwd_wy")
    T_mat = jax.ad_checkpoint.checkpoint_name(T_mat, "gdr_fwd_wy")
    K_hat = jax.ad_checkpoint.checkpoint_name(K_hat, "gdr_fwd_wy")
    Q_hat = jax.ad_checkpoint.checkpoint_name(Q_hat, "gdr_fwd_wy")
    Q_inv = jax.ad_checkpoint.checkpoint_name(Q_inv, "gdr_fwd_wy")
    K_inv = jax.ad_checkpoint.checkpoint_name(K_inv, "gdr_fwd_wy")
    o = jax.ad_checkpoint.checkpoint_name(o, "gdr_fwd_out")
    prev_h = jax.ad_checkpoint.checkpoint_name(prev_h, "gdr_fwd_prev_h")
    v_new_all = jax.ad_checkpoint.checkpoint_name(v_new_all, "gdr_fwd_v_new")
    return (o, hf), (v, beta, W, G_cs, T_mat, K_hat, Q_hat, Q_inv, K_inv, prev_h, v_new_all, Hq)


def _gdr_chunk_bwd(softmax_scale, use_decay, use_qk_l2norm, residual, g):
    v, beta, W, G_cs, T_mat, K_hat, Q_hat, Q_inv, K_inv, prev_h, v_new_all, Hq = residual
    g_o, g_hf = g
    B, S, Hv, _ = v.shape
    dtype = v.dtype
    d_o = g_o.astype(dtype)
    d_hf = g_hf.astype(jnp.float32)

    dH_all, dV_new_all, dh0 = get_sm100_bwd_dh_ffi(B, S, Hq, Hv, use_decay, dtype, vector_gate=False)(
        Q_hat, K_hat, W, G_cs, Q_hat, Q_hat, d_o, d_hf, d_hf
    )
    dq_exp, dk_exp, dv, dbeta, ddecay = get_sm100_bwd_fused_ffi(
        B, S, Hq, Hv, softmax_scale, use_decay, use_qk_l2norm, dtype, vector_gate=False
    )(v, beta, Q_hat, K_hat, Q_inv, K_inv, G_cs, T_mat, W, prev_h, dH_all, v_new_all, dV_new_all, d_o, Q_hat, Q_hat)

    if Hv != Hq:
        dq, dk = get_sm100_reduce_qk_ffi(B, S, Hq, Hv, 128, dtype)(dq_exp, dk_exp)
    else:
        dq, dk = dq_exp, dk_exp
    return dq, dk, dv, dbeta, (ddecay if use_decay else None), dh0


_gdr_chunk_core.defvjp(_gdr_chunk_fwd, _gdr_chunk_bwd)


def delta_rule_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    beta: jax.Array,
    decay: jax.Array | None = None,
    *,
    initial_state: jax.Array | None = None,
    softmax_scale: float | None = None,
    use_qk_l2norm: bool = True,
    chunk_size: int = 64,
    use_chunked: bool = True,
    use_input_dtype_phase1_outputs: bool = False,
    use_input_dtype_state: bool = False,
    seg_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute GDR via SM100 TileLang on B300 (``Dq=Dv=128``), cleanly falling back to XLA otherwise."""
    if not _can_use_sm100_gdr(
        query,
        key,
        value,
        chunk_size=chunk_size,
        use_chunked=use_chunked,
        seg_ids=seg_ids,
        use_phase1_dtype=use_input_dtype_phase1_outputs,
    ):
        xla_impl = kernel_registry.get("gated_delta_rule", platform=Platform.XLA, backend=Backend.ANY)
        return xla_impl(
            query,
            key,
            value,
            beta,
            decay,
            chunk_size=int(chunk_size),
            initial_state=initial_state,
            use_qk_l2norm=use_qk_l2norm,
            use_chunked=use_chunked,
            use_input_dtype_phase1_outputs=use_input_dtype_phase1_outputs,
            use_input_dtype_state=use_input_dtype_state,
            seg_ids=seg_ids,
        )

    _B, _S, Hq, Dq = query.shape
    Hv = value.shape[2]
    if Hv % Hq != 0:
        raise ValueError(f"gated_delta_rule requires Hv ({Hv}) to be a multiple of Hq ({Hq}).")
    scale = (1.0 / math.sqrt(Dq)) if softmax_scale is None else float(softmax_scale)
    h0 = _gdr_init_state(query, value) if initial_state is None else initial_state.astype(jnp.float32)
    beta_cast = beta.astype(query.dtype)
    decay_cast = (decay if decay is not None else beta).astype(query.dtype)

    out, final_state = _gdr_chunk_core(
        query, key, value, beta_cast, decay_cast, h0, scale, decay is not None, bool(use_qk_l2norm)
    )
    if use_input_dtype_state:
        final_state = final_state.astype(query.dtype)
    return out, final_state
