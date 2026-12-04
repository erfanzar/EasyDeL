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

"""Pallas TPU SplashAttention implementation of Dual-Stream Hybrid Attention.

Executes Stream 1 (global causal or shifted-causal KV) and Stream 2 (local
sliding-window causal KV of width ``sliding_window``) via two SplashAttention
Pallas kernels with ``save_residuals=True``, merged with an exact fp32
log-sum-exp normalization.

In the backward pass, a ``@jax.custom_vjp`` invokes ``_splash_attention_bwd``
on both streams with the *joint* ``(o_total, lse_total, do)``. Because
SplashAttention's backward computes ``P_ij = exp(S_ij - lse_i)`` and
``D_i = <dO_i, O_i>``, passing the joint ``(o_total, lse_total)`` reproduces
the exact joint softmax probabilities and baseline for both streams without
materializing any ``O(S^2)`` intermediates, then sums ``dQ = dQ_global + dQ_local``.

Shapes that do not satisfy SplashAttention's hardware alignment constraints
(e.g. ``q_len < 128``, ``q_len % 128 != 0``, ``head_dim % 128 != 0``, cached
decode with ``kv_len != q_len``, or explicit dense boolean masks) delegate
automatically to :func:`dual_stream_attention_xla`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._xla.dual_stream_attention._xla_impl_fwd import dual_stream_attention_xla
from ejkernel.ops import BwdParams, FwdParams

from ..blocksparse_attention import _kernel as splash_k
from ..blocksparse_attention import _masks as splash_m


def _supports_pallas_dual_splash(
    query: Array,
    k_global: Array,
    k_local: Array,
    global_mask: Array | None,
    local_mask: Array | None,
) -> bool:
    """Return True when inputs satisfy TPU SplashAttention alignment constraints."""
    _, num_q_heads, q_len, head_dim = query.shape
    num_kv_heads = k_global.shape[1]
    kv_g_len = k_global.shape[2]
    kv_l_len = k_local.shape[2]
    return (
        global_mask is None
        and local_mask is None
        and q_len >= 128
        and q_len % 128 == 0
        and head_dim % 128 == 0
        and kv_g_len == q_len
        and kv_l_len == q_len
        and num_q_heads % num_kv_heads == 0
    )


def _dual_stream_splash_core(
    query: Float[Array, "batch num_q_heads q_len head_dim"],
    k_global: Float[Array, "batch num_kv_heads kv_len head_dim"],
    v_global: Float[Array, "batch num_kv_heads kv_len head_dim"],
    k_local: Float[Array, "batch num_kv_heads kv_len head_dim"],
    v_local: Float[Array, "batch num_kv_heads kv_len head_dim"],
    g_q_seg: Int[Array, "batch q_len"] | None,
    g_kv_seg: Int[Array, "batch kv_len"] | None,
    l_q_seg: Int[Array, "batch q_len"] | None,
    l_kv_seg: Int[Array, "batch kv_len"] | None,
    *,
    softmax_scale: float | None,
    sliding_window: int,
    overlap: bool,
    fwd_params: FwdParams | None,
    bwd_params: BwdParams | None,
    q_sequences: np.ndarray | None = None,
    q_shard_idx: Array | int = 0,
    num_q_shards: int = 1,
    chunk_len: int | None = None,
) -> Float[Array, "batch num_q_heads q_len head_dim"]:
    """Shared TPU SplashAttention dual-stream core supporting both full-Q and zigzag Q-sharded execution."""
    bsz, loc_q_heads, q_len, head_dim = query.shape
    kv_len = k_global.shape[2]
    total_q_len = kv_len if q_sequences is None else int(q_sequences.shape[0])
    max_q_blk = q_len if chunk_len is None else min(q_len, int(chunk_len))
    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    out_dtype = query.dtype
    matmul_dtype = jnp.promote_types(query.dtype, k_global.dtype)
    win = int(sliding_window)

    q_in = query.astype(matmul_dtype)
    kg_in = k_global.astype(matmul_dtype)
    vg_in = v_global.astype(matmul_dtype)
    kl_in = k_local.astype(matmul_dtype)
    vl_in = v_local.astype(matmul_dtype)

    has_seg_ids = any(s is not None for s in (g_q_seg, g_kv_seg, l_q_seg, l_kv_seg))
    if has_seg_ids:
        gq_s = jnp.zeros((bsz, q_len), dtype=jnp.int32) if g_q_seg is None else g_q_seg.astype(jnp.int32)
        if g_kv_seg is None:
            if q_len != kv_len:
                raise ValueError("g_kv_seg must be provided when q_len != kv_len and segment IDs are active.")
            gkv_raw = gq_s
        else:
            gkv_raw = g_kv_seg.astype(jnp.int32)
        lq_s = gq_s if l_q_seg is None else l_q_seg.astype(jnp.int32)
        if l_kv_seg is None:
            lkv_raw = gkv_raw
        else:
            lkv_raw = l_kv_seg.astype(jnp.int32)
        # Padding tokens use negative segment IDs (e.g. -1); shift negative KV IDs to -2
        # so padded queries never match padded keys inside SplashAttention.
        gkv_s = jnp.where(gkv_raw < 0, jnp.asarray(-2, dtype=jnp.int32), gkv_raw)
        lkv_s = jnp.where(lkv_raw < 0, jnp.asarray(-2, dtype=jnp.int32), lkv_raw)
    else:
        gq_s = gkv_s = lq_s = lkv_s = None

    # Resolve global-stream SplashAttention block sizes (respecting fwd_params / bwd_params).
    # With scratch_shapes VMEM allocation, 1024x1024 fwd and 1024x512 bwd fit comfortably in
    # TPU's 16 MiB scoped VMEM even at head_dim=256 while cutting grid overhead ~2x-4x vs 512x512.
    default_fwd_q = 1024 if max_q_blk % 1024 == 0 else (512 if max_q_blk % 512 == 0 else 256)
    default_fwd_kv = 1024 if kv_len % 1024 == 0 else (512 if kv_len % 512 == 0 else 256)
    default_bwd_kv = min(default_fwd_kv, 512 if head_dim >= 256 else 1024)
    bq_g = splash_k._resolve_splash_q_block(getattr(fwd_params, "q_blocksize", None) or default_fwd_q, q_len, max_q_blk)
    bkv_g = splash_k._resolve_splash_q_block(getattr(fwd_params, "kv_blocksize", None) or default_fwd_kv, kv_len, kv_len)
    bq_bwd_g = splash_k._resolve_splash_q_block(
        getattr(bwd_params, "q_blocksize", None) or default_fwd_q, q_len, max_q_blk
    )
    bkv_bwd_g = splash_k._resolve_splash_q_block(
        getattr(bwd_params, "kv_blocksize", None) or default_bwd_kv, kv_len, kv_len
    )
    bs_g = splash_k.BlockSizes(
        block_q=bq_g,
        block_kv_compute=bkv_g,
        block_kv=bkv_g,
        block_q_dkv=bq_bwd_g,
        block_kv_dkv=bkv_bwd_g,
        block_kv_dkv_compute=bkv_bwd_g,
        block_q_dq=bq_bwd_g,
        block_kv_dq=bkv_bwd_g,
        use_fused_bwd_kernel=False,
    )

    # Local window uses tighter KV blocks so SplashAttention skips >99% of blocks at 32K.
    bkv_l_req = min(max(128, 1 << max(win - 1, 1).bit_length()), 512, kv_len)
    bkv_l = splash_k._resolve_splash_q_block(bkv_l_req, kv_len, kv_len)
    bq_l = splash_k._resolve_splash_q_block(min(512, max_q_blk), q_len, max_q_blk)
    bs_l = splash_k.BlockSizes(
        block_q=bq_l,
        block_kv_compute=bkv_l,
        block_kv=bkv_l,
        block_q_dkv=bq_l,
        block_kv_dkv=bkv_l,
        block_kv_dkv_compute=bkv_l,
        block_q_dq=bq_l,
        block_kv_dq=bkv_l,
        use_fused_bwd_kernel=False,
    )

    # Stream 1 mask: causal (overlap=True) or shifted causal q - k >= W (overlap=False).
    g_single = splash_m.CausalMask((total_q_len, kv_len), offset=0 if overlap else -win, q_sequence=q_sequences)
    g_mask = splash_m.MultiHeadMask([g_single for _ in range(loc_q_heads)])
    # Stream 2 mask: causal AND local window [q - (W - 1) .. q].
    # LocalMask with right_size=0 already enforces q >= k while staying a
    # _ComputableMask (analytical mask_function, zero HBM partial_mask_blocks).
    l_single = splash_m.LocalMask(
        (total_q_len, kv_len),
        window_size=(max(win - 1, 0), 0),
        offset=0,
        q_sequence=q_sequences,
    )
    l_mask = splash_m.MultiHeadMask([l_single for _ in range(loc_q_heads)])

    with jax.ensure_compile_time_eval():
        kern_g = splash_k.make_splash_mha(
            mask=g_mask, block_sizes=bs_g, save_residuals=True, head_shards=1, q_seq_shards=num_q_shards
        )
        kern_l = splash_k.make_splash_mha(
            mask=l_mask, block_sizes=bs_l, save_residuals=True, head_shards=1, q_seq_shards=num_q_shards
        )

    fwd_mi_g = splash_k.slice_mask_info_for_q_shard(kern_g.fwd_mask_info, q_shard_idx, num_q_shards)
    dq_mi_g = splash_k.slice_mask_info_for_q_shard(kern_g.dq_mask_info, q_shard_idx, num_q_shards)
    dkv_mi_g = splash_k.slice_mask_info_for_q_shard(kern_g.dkv_mask_info, q_shard_idx, num_q_shards)
    fwd_mi_l = splash_k.slice_mask_info_for_q_shard(kern_l.fwd_mask_info, q_shard_idx, num_q_shards)
    dq_mi_l = splash_k.slice_mask_info_for_q_shard(kern_l.dq_mask_info, q_shard_idx, num_q_shards)
    dkv_mi_l = splash_k.slice_mask_info_for_q_shard(kern_l.dkv_mask_info, q_shard_idx, num_q_shards)
    mask_val = splash_k.DEFAULT_MASK_VALUE
    mf_g = kern_g.kwargs.get("mask_function")
    mf_l = kern_l.kwargs.get("mask_function")
    mi_bundle = (fwd_mi_g, dq_mi_g, dkv_mi_g, fwd_mi_l, dq_mi_l, dkv_mi_l)

    def _merge_stream_outputs(o_g, lse_g, o_l, lse_l):
        valid_thresh = jnp.asarray(-1e20, dtype=jnp.float32)
        has_g = lse_g > valid_thresh
        has_l = lse_l > valid_thresh
        neg_inf = jnp.asarray(-jnp.inf, dtype=jnp.float32)
        lse_g_s = jnp.where(has_g, lse_g, neg_inf)
        lse_l_s = jnp.where(has_l, lse_l, neg_inf)
        lse_tot = jnp.logaddexp(lse_g_s, lse_l_s)
        has_any = has_g | has_l
        w_g = jnp.where(has_g, jnp.exp(jnp.where(has_g, lse_g_s - lse_tot, -100.0)), 0.0)
        w_l = jnp.where(has_l, jnp.exp(jnp.where(has_l, lse_l_s - lse_tot, -100.0)), 0.0)
        o_tot = (w_g[..., None] * o_g.astype(jnp.float32) + w_l[..., None] * o_l.astype(jnp.float32)).astype(
            matmul_dtype
        )
        lse_safe = jnp.where(has_any, lse_tot, jnp.asarray(0.0, dtype=jnp.float32))
        return o_tot, lse_safe

    def _run_stream_bwd(q_s, k_s, v_s, seg, lse_safe, do_b, di, bs, mf, dq_mi, dkv_mi):
        _, dk, dv = splash_k._splash_attention_bwd_dkv(
            q_s,
            k_s,
            v_s,
            seg,
            None,
            lse_safe,
            do_b,
            di,
            bq=bs.block_q_dkv,
            bkv=bs.block_kv_dkv,
            bkv_compute=bs.block_kv_dkv_compute,
            is_mqa=False,
            mask_info=dkv_mi,
            mask_value=mask_val,
            logits_soft_cap=None,
            use_fused_bwd_kernel=False,
            q_layout=bs.q_layout,
            k_layout=bs.k_layout,
            v_layout=bs.v_layout,
            mask_function=mf,
            interpret=False,
        )
        dq = splash_k._splash_attention_bwd_dq(
            q_s,
            k_s,
            v_s,
            seg,
            None,
            lse_safe,
            do_b,
            di,
            bq=bs.block_q_dq,
            bkv=bs.block_kv_dq,
            is_mqa=False,
            mask_info=dq_mi,
            mask_value=mask_val,
            logits_soft_cap=None,
            q_layout=bs.q_layout,
            k_layout=bs.k_layout,
            v_layout=bs.v_layout,
            mask_function=mf,
            interpret=False,
        )
        return dq, dk, dv

    if has_seg_ids:
        assert gq_s is not None and gkv_s is not None and lq_s is not None and lkv_s is not None

        def _single_fwd_seg(q_s, kg_s, vg_s, kl_s, vl_s, gq_b, gkv_b, lq_b, lkv_b, f_g, f_l):
            seg_g = splash_k.SegmentIds(gq_b, gkv_b)
            seg_l = splash_k.SegmentIds(lq_b, lkv_b)
            o_g, (lse_g,) = splash_k._splash_attention_forward(
                f_g, q_s, kg_s, vg_s, seg_g, None, mask_val, False, bs_g, None, True, mf_g, None, False
            )
            o_l, (lse_l,) = splash_k._splash_attention_forward(
                f_l, q_s, kl_s, vl_s, seg_l, None, mask_val, False, bs_l, None, True, mf_l, None, False
            )
            return _merge_stream_outputs(o_g, lse_g, o_l, lse_l)

        def _single_bwd_seg(
            q_s, kg_s, vg_s, kl_s, vl_s, gq_b, gkv_b, lq_b, lkv_b, o_tot, lse_safe, do_b, dqm_g, dkvm_g, dqm_l, dkvm_l
        ):
            seg_g = splash_k.SegmentIds(gq_b, gkv_b)
            seg_l = splash_k.SegmentIds(lq_b, lkv_b)
            # Compute D_i = <O_tot, dO> once and share across both streams.
            di = jnp.einsum("hsd,hsd->hs", o_tot.astype(jnp.float32), do_b.astype(jnp.float32))
            dq_g, dk_g, dv_g = _run_stream_bwd(q_s, kg_s, vg_s, seg_g, lse_safe, do_b, di, bs_g, mf_g, dqm_g, dkvm_g)
            dq_l, dk_l, dv_l = _run_stream_bwd(q_s, kl_s, vl_s, seg_l, lse_safe, do_b, di, bs_l, mf_l, dqm_l, dkvm_l)
            return dq_g + dq_l, dk_g, dv_g, dk_l, dv_l

        @jax.custom_vjp
        def _dual_vjp_seg(q_arg, kg_arg, vg_arg, kl_arg, vl_arg, gq_arg, gkv_arg, lq_arg, lkv_arg, mis):
            f_g, _, _, f_l, _, _ = mis
            q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
            o_tot, _ = jax.vmap(_single_fwd_seg, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None))(
                q_s, kg_arg, vg_arg, kl_arg, vl_arg, gq_arg, gkv_arg, lq_arg, lkv_arg, f_g, f_l
            )
            return o_tot

        def _dual_vjp_seg_fwd(q_arg, kg_arg, vg_arg, kl_arg, vl_arg, gq_arg, gkv_arg, lq_arg, lkv_arg, mis):
            f_g, dqm_g, dkvm_g, f_l, dqm_l, dkvm_l = mis
            q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
            o_tot, lse_safe = jax.vmap(_single_fwd_seg, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None))(
                q_s, kg_arg, vg_arg, kl_arg, vl_arg, gq_arg, gkv_arg, lq_arg, lkv_arg, f_g, f_l
            )
            return o_tot, (
                q_s,
                kg_arg,
                vg_arg,
                kl_arg,
                vl_arg,
                gq_arg,
                gkv_arg,
                lq_arg,
                lkv_arg,
                o_tot,
                lse_safe,
                dqm_g,
                dkvm_g,
                dqm_l,
                dkvm_l,
            )

        def _dual_vjp_seg_bwd(res, do):
            (
                q_s,
                kg_arg,
                vg_arg,
                kl_arg,
                vl_arg,
                gq_arg,
                gkv_arg,
                lq_arg,
                lkv_arg,
                o_tot,
                lse_safe,
                dqm_g,
                dkvm_g,
                dqm_l,
                dkvm_l,
            ) = res
            dq_s, dk_g, dv_g, dk_l, dv_l = jax.vmap(
                _single_bwd_seg,
                in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None),
            )(
                q_s,
                kg_arg,
                vg_arg,
                kl_arg,
                vl_arg,
                gq_arg,
                gkv_arg,
                lq_arg,
                lkv_arg,
                o_tot,
                lse_safe,
                do.astype(matmul_dtype),
                dqm_g,
                dkvm_g,
                dqm_l,
                dkvm_l,
            )
            dq = (dq_s * jnp.asarray(scale, dtype=dq_s.dtype)).astype(q_s.dtype)
            return (dq, dk_g, dv_g, dk_l, dv_l, None, None, None, None, None)

        _dual_vjp_seg.defvjp(_dual_vjp_seg_fwd, _dual_vjp_seg_bwd)
        return _dual_vjp_seg(q_in, kg_in, vg_in, kl_in, vl_in, gq_s, gkv_s, lq_s, lkv_s, mi_bundle).astype(out_dtype)

    def _single_fwd(q_s, kg_s, vg_s, kl_s, vl_s, f_g, f_l):
        o_g, (lse_g,) = splash_k._splash_attention_forward(
            f_g, q_s, kg_s, vg_s, None, None, mask_val, False, bs_g, None, True, mf_g, None, False
        )
        o_l, (lse_l,) = splash_k._splash_attention_forward(
            f_l, q_s, kl_s, vl_s, None, None, mask_val, False, bs_l, None, True, mf_l, None, False
        )
        return _merge_stream_outputs(o_g, lse_g, o_l, lse_l)

    def _single_bwd(q_s, kg_s, vg_s, kl_s, vl_s, o_tot, lse_safe, do_b, dqm_g, dkvm_g, dqm_l, dkvm_l):
        di = jnp.einsum("hsd,hsd->hs", o_tot.astype(jnp.float32), do_b.astype(jnp.float32))
        dq_g, dk_g, dv_g = _run_stream_bwd(q_s, kg_s, vg_s, None, lse_safe, do_b, di, bs_g, mf_g, dqm_g, dkvm_g)
        dq_l, dk_l, dv_l = _run_stream_bwd(q_s, kl_s, vl_s, None, lse_safe, do_b, di, bs_l, mf_l, dqm_l, dkvm_l)
        return dq_g + dq_l, dk_g, dv_g, dk_l, dv_l

    @jax.custom_vjp
    def _dual_vjp(q_arg, kg_arg, vg_arg, kl_arg, vl_arg, mis):
        f_g, _, _, f_l, _, _ = mis
        q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
        o_tot, _ = jax.vmap(_single_fwd, in_axes=(0, 0, 0, 0, 0, None, None))(
            q_s, kg_arg, vg_arg, kl_arg, vl_arg, f_g, f_l
        )
        return o_tot

    def _dual_vjp_fwd(q_arg, kg_arg, vg_arg, kl_arg, vl_arg, mis):
        f_g, dqm_g, dkvm_g, f_l, dqm_l, dkvm_l = mis
        q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
        o_tot, lse_safe = jax.vmap(_single_fwd, in_axes=(0, 0, 0, 0, 0, None, None))(
            q_s, kg_arg, vg_arg, kl_arg, vl_arg, f_g, f_l
        )
        return o_tot, (q_s, kg_arg, vg_arg, kl_arg, vl_arg, o_tot, lse_safe, dqm_g, dkvm_g, dqm_l, dkvm_l)

    def _dual_vjp_bwd(res, do):
        q_s, kg_arg, vg_arg, kl_arg, vl_arg, o_tot, lse_safe, dqm_g, dkvm_g, dqm_l, dkvm_l = res
        dq_s, dk_g, dv_g, dk_l, dv_l = jax.vmap(_single_bwd, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None))(
            q_s, kg_arg, vg_arg, kl_arg, vl_arg, o_tot, lse_safe, do.astype(matmul_dtype), dqm_g, dkvm_g, dqm_l, dkvm_l
        )
        dq = (dq_s * jnp.asarray(scale, dtype=dq_s.dtype)).astype(q_s.dtype)
        return (dq, dk_g, dv_g, dk_l, dv_l, None)

    _dual_vjp.defvjp(_dual_vjp_fwd, _dual_vjp_bwd)
    return _dual_vjp(q_in, kg_in, vg_in, kl_in, vl_in, mi_bundle).astype(out_dtype)


def dual_stream_attention_tpu_with_q_sequences(
    query: Float[Array, "batch num_q_heads q_len head_dim"],
    k_global: Float[Array, "batch num_kv_heads kv_len head_dim"],
    v_global: Float[Array, "batch num_kv_heads kv_len head_dim"],
    k_local: Float[Array, "batch num_kv_heads kv_len head_dim"],
    v_local: Float[Array, "batch num_kv_heads kv_len head_dim"],
    g_q_seg: Int[Array, "batch q_len"] | None = None,
    g_kv_seg: Int[Array, "batch kv_len"] | None = None,
    l_q_seg: Int[Array, "batch q_len"] | None = None,
    l_kv_seg: Int[Array, "batch kv_len"] | None = None,
    *,
    q_sequences: np.ndarray,
    q_shard_idx: Array | int,
    num_q_shards: int,
    chunk_len: int | None = None,
    softmax_scale: float | None = None,
    sliding_window: int = 128,
    overlap: bool = True,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
) -> Float[Array, "batch num_q_heads q_len head_dim"]:
    """Dual-Stream TPU SplashAttention for one zigzag Q-shard over full-length global+local KV."""
    return _dual_stream_splash_core(
        query=query,
        k_global=k_global,
        v_global=v_global,
        k_local=k_local,
        v_local=v_local,
        g_q_seg=g_q_seg,
        g_kv_seg=g_kv_seg,
        l_q_seg=l_q_seg,
        l_kv_seg=l_kv_seg,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        overlap=overlap,
        fwd_params=fwd_params,
        bwd_params=bwd_params,
        q_sequences=q_sequences,
        q_shard_idx=q_shard_idx,
        num_q_shards=num_q_shards,
        chunk_len=chunk_len,
    )


def dual_stream_attention_tpu(
    query: Float[Array, "batch num_q_heads q_len head_dim"],
    k_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
    v_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
    k_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
    v_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
    g_q_seg: Int[Array, "batch q_len"] | None = None,
    g_kv_seg: Int[Array, "batch kv_g_len"] | None = None,
    l_q_seg: Int[Array, "batch q_len"] | None = None,
    l_kv_seg: Int[Array, "batch kv_l_len"] | None = None,
    global_mask: Bool[Array, "batch mask_heads q_len kv_g_len"] | None = None,
    local_mask: Bool[Array, "batch mask_heads q_len kv_l_len"] | None = None,
    *,
    softmax_scale: float | None = None,
    sliding_window: int = 128,
    overlap: bool = True,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
    q_chunk_size: int = 512,
    kv_chunk_size: int = 1024,
) -> Float[Array, "batch num_q_heads q_len head_dim"]:
    """Dual-Stream Hybrid Attention using TPU Pallas SplashAttention + exact custom VJP."""
    if not _supports_pallas_dual_splash(query, k_global, k_local, global_mask, local_mask):
        return dual_stream_attention_xla(
            query=query,
            k_global=k_global,
            v_global=v_global,
            k_local=k_local,
            v_local=v_local,
            g_q_seg=g_q_seg,
            g_kv_seg=g_kv_seg,
            l_q_seg=l_q_seg,
            l_kv_seg=l_kv_seg,
            global_mask=global_mask,
            local_mask=local_mask,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            overlap=overlap,
            q_chunk_size=q_chunk_size,
            kv_chunk_size=kv_chunk_size,
        )

    return _dual_stream_splash_core(
        query=query,
        k_global=k_global,
        v_global=v_global,
        k_local=k_local,
        v_local=v_local,
        g_q_seg=g_q_seg,
        g_kv_seg=g_kv_seg,
        l_q_seg=l_q_seg,
        l_kv_seg=l_kv_seg,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        overlap=overlap,
        fwd_params=fwd_params,
        bwd_params=bwd_params,
    )
