# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Dual-Stream Hybrid Attention adapter over eJKernel ``dual_stream_attention``."""

from __future__ import annotations

import jax
from ejkernel.modules import DualStreamAttentionConfig
from ejkernel.modules import dual_stream_attention as _ejkernel_dual_stream_attention
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float, Int
from spectrax import with_sharding_constraint

from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from ._compressed_window_common import configured_platform, resolve_platform
from ._dense_common import BaseDenseAttentionOp, resolve_sp_tp_shard_axes


def _build_explicit_stream_masks(
    *,
    bsz: int,
    q_len: int,
    kv_g_len: int,
    kv_l_len: int,
    global_mask_info: MaskInfo | None,
    local_mask_info: MaskInfo | None,
    cache_end_pos: Int[Array, "batch"] | None,  # noqa: F821
    sliding_window: int,
    overlap: bool,
) -> tuple[Array, Array]:
    """Build explicit ``[B, 1|H, Q, K]`` boolean masks for cached decode or dense-mask inputs."""
    if cache_end_pos is not None:
        g_q_pos = getattr(global_mask_info, "q_positions", None) if global_mask_info is not None else None
        g_k_pos = getattr(global_mask_info, "kv_positions", None) if global_mask_info is not None else None
        if g_q_pos is None:
            g_q_pos = (cache_end_pos - q_len)[:, None] + jnp.arange(q_len, dtype=jnp.int32)[None, :]
        if g_k_pos is None:
            g_k_pos = jnp.broadcast_to(jnp.arange(kv_g_len, dtype=jnp.int32)[None, :], (bsz, kv_g_len))
    else:
        g_q_pos = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        g_k_pos = jnp.broadcast_to(jnp.arange(kv_g_len, dtype=jnp.int32)[None, :], (bsz, kv_g_len))
    rel_g = g_q_pos[:, :, None] - g_k_pos[:, None, :]

    if global_mask_info is not None:
        g_mask = global_mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
        g_causal_baked = bool(getattr(global_mask_info, "causal_mask_baked_in", False))
    else:
        g_mask = jnp.ones((bsz, 1, q_len, kv_g_len), dtype=jnp.bool_)
        g_causal_baked = False
    if not g_causal_baked:
        g_mask = g_mask & (rel_g >= 0)[:, None, :, :]
    if not overlap:
        g_mask = g_mask & (~((rel_g >= 0) & (rel_g < int(sliding_window))))[:, None, :, :]

    if local_mask_info is not None:
        l_mask = local_mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
        l_sw_baked = bool(getattr(local_mask_info, "sliding_window_baked_in", False))
    else:
        l_mask = jnp.ones((bsz, 1, q_len, kv_l_len), dtype=jnp.bool_)
        l_sw_baked = False
    if not l_sw_baked:
        l_q_pos = (
            getattr(local_mask_info, "q_positions", None)
            if (cache_end_pos is not None and local_mask_info is not None)
            else None
        )
        l_k_pos = (
            getattr(local_mask_info, "kv_positions", None)
            if (cache_end_pos is not None and local_mask_info is not None)
            else None
        )
        rel_l = (
            l_q_pos[:, :, None] - l_k_pos[:, None, :]
            if (l_q_pos is not None and l_k_pos is not None)
            else jnp.arange(q_len, dtype=jnp.int32)[None, :, None] - jnp.arange(kv_l_len, dtype=jnp.int32)[None, None, :]
        )
        l_mask = l_mask & ((rel_l >= 0) & (rel_l < int(sliding_window)))[:, None, :, :]
    return g_mask, l_mask


@OperationRegistry.register
class DualStreamAttn(BaseDenseAttentionOp):
    """Dual-Stream Hybrid Attention adapter registered under ``"dual_stream_attention"``."""

    impl_name = "dual_stream_attention"

    def _resolve_shard_map_kwargs(
        self,
        *,
        q_bhtd: Array,
        bsz: int,
        q_len: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        num_seg_operands: int,
        resolved_platform: str | None,
        can_use_seg_path: bool,
        pallas_eligible: bool,
    ):
        use_pallas = jax.default_backend() == "tpu" and resolved_platform != "xla" and pallas_eligible
        probe = resolve_sp_tp_shard_axes(
            self.metadata,
            ref_tensor=q_bhtd,
            bsz=bsz,
            q_len=q_len,
            kv_len=q_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            use_pallas=use_pallas,
            allow_sp=can_use_seg_path,
            extra_sp_ok=False,
        )
        if not can_use_seg_path:
            return {}, 1, probe.stage_mesh, None, probe.q_bthd_spec
        hybrid_pallas_ok = (
            use_pallas
            and probe.sp_size > 1
            and q_len % probe.sp_size == 0
            and (q_len // probe.sp_size) >= 128
            and (q_len // probe.sp_size) % 128 == 0
        )
        plan = (
            resolve_sp_tp_shard_axes(
                self.metadata,
                ref_tensor=q_bhtd,
                bsz=bsz,
                q_len=q_len,
                kv_len=q_len,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                use_pallas=use_pallas,
                allow_sp=True,
                extra_sp_ok=True,
            )
            if (hybrid_pallas_ok and (not probe.active or probe.use_sp_ax is None))
            else probe
        )
        if not plan.active:
            return {}, 1, plan.stage_mesh, None, plan.q_bthd_spec

        q_spec = Ps(plan.use_b_ax, plan.use_h_ax, plan.use_sp_ax, None)
        kv_spec = Ps(plan.use_b_ax, plan.use_kv_h_ax, plan.use_sp_ax, None)
        seg_spec = Ps(plan.use_b_ax, plan.use_sp_ax)
        in_specs = (q_spec, kv_spec, kv_spec, kv_spec, kv_spec) + (seg_spec,) * num_seg_operands
        return (
            dict(mesh=plan.jax_mesh, in_specs=in_specs, out_specs=q_spec),
            plan.kv_head_repeats,
            plan.stage_mesh,
            seg_spec,
            plan.q_bthd_spec,
        )

    @jax.named_scope("easydel-dual-stream-attention")
    def forward_native(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        k_global: Float[Array, "batch kv_g_len num_kv_heads head_dim"],
        v_global: Float[Array, "batch kv_g_len num_kv_heads head_dim"],
        k_local: Float[Array, "batch kv_l_len num_kv_heads head_dim"],
        v_local: Float[Array, "batch kv_l_len num_kv_heads head_dim"],
        global_mask_info: MaskInfo | None = None,
        local_mask_info: MaskInfo | None = None,
        cache_end_pos: Int[Array, "batch"] | None = None,  # noqa: F821
        softmax_scale: float | None = None,
        sliding_window: int = 128,
        overlap: bool = True,
        platform: str | None = None,
        **ignores,
    ) -> AttentionOutput:
        """Execute dual-stream attention over EasyDeL BTHD tensors."""
        del ignores
        bsz, q_len, num_q_heads, head_dim = query.shape
        kv_g_len, kv_l_len, num_kv_heads = k_global.shape[1], k_local.shape[1], k_global.shape[2]
        out_dtype = query.dtype

        resolved_platform = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            resolved_platform = "xla"
        op_cfg = self.metadata.get_operation_config("dual_stream_attention")
        cfg = op_cfg if isinstance(op_cfg, DualStreamAttentionConfig) else None

        q_bhtd, kg_bhtd, vg_bhtd, kl_bhtd, vl_bhtd = (
            t.transpose(0, 2, 1, 3) for t in (query, k_global, v_global, k_local, v_local)
        )
        can_use_seg_path = (
            cache_end_pos is None
            and kv_g_len == q_len
            and kv_l_len == q_len
            and (global_mask_info is None or getattr(global_mask_info, "_attention_mask", None) is None)
            and (local_mask_info is None or getattr(local_mask_info, "_attention_mask", None) is None)
        )

        g_q_seg = g_kv_seg = l_q_seg = l_kv_seg = global_mask = local_mask = None
        if can_use_seg_path:
            gq, gkv = global_mask_info.get_or_compute_segment_ids() if global_mask_info is not None else (None, None)
            lq, lkv = local_mask_info.get_or_compute_segment_ids() if local_mask_info is not None else (gq, gkv)
            if all(s is None or s.ndim == 2 for s in (gq, gkv, lq, lkv)):
                g_q_seg, g_kv_seg, l_q_seg, l_kv_seg = gq, gkv, lq, lkv
            else:
                can_use_seg_path = False

        if not can_use_seg_path:
            global_mask, local_mask = _build_explicit_stream_masks(
                bsz=bsz,
                q_len=q_len,
                kv_g_len=kv_g_len,
                kv_l_len=kv_l_len,
                global_mask_info=global_mask_info,
                local_mask_info=local_mask_info,
                cache_end_pos=cache_end_pos,
                sliding_window=int(sliding_window),
                overlap=bool(overlap),
            )

        pallas_eligible = (
            can_use_seg_path
            and q_len >= 128
            and q_len % 128 == 0
            and head_dim % 128 == 0
            and num_q_heads % num_kv_heads == 0
        )
        sharding_kwargs, kv_head_repeats, stage_mesh, seg_spec, out_bthd_spec = self._resolve_shard_map_kwargs(
            q_bhtd=q_bhtd,
            bsz=bsz,
            q_len=q_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_seg_operands=sum(s is not None for s in (g_q_seg, g_kv_seg, l_q_seg, l_kv_seg)),
            resolved_platform=resolved_platform,
            can_use_seg_path=can_use_seg_path,
            pallas_eligible=pallas_eligible,
        )
        if kv_head_repeats > 1:
            kg_bhtd, vg_bhtd, kl_bhtd, vl_bhtd = (
                jnp.repeat(t, kv_head_repeats, axis=1) for t in (kg_bhtd, vg_bhtd, kl_bhtd, vl_bhtd)
            )
        if sharding_kwargs and seg_spec is not None and stage_mesh is not None:

            def _align_seg(seg: Array | None) -> Array | None:
                if seg is None:
                    return None
                if seg.shape[0] == 1 and bsz > 1:
                    seg = jnp.broadcast_to(seg, (bsz, seg.shape[1]))
                return with_sharding_constraint(arr=seg, sharding=seg_spec, mesh=stage_mesh)

            g_q_seg, g_kv_seg, l_q_seg, l_kv_seg = (_align_seg(s) for s in (g_q_seg, g_kv_seg, l_q_seg, l_kv_seg))

        use_sequence_axis = (
            self.metadata.sequence_axis_name
            if (sharding_kwargs and sharding_kwargs["out_specs"][2] is not None)
            else None
        )
        out_bthd = (
            _ejkernel_dual_stream_attention(
                q_bhtd,
                kg_bhtd,
                vg_bhtd,
                kl_bhtd,
                vl_bhtd,
                g_q_seg,
                g_kv_seg,
                l_q_seg,
                l_kv_seg,
                global_mask,
                local_mask,
                softmax_scale=softmax_scale,
                sliding_window=int(sliding_window),
                overlap=bool(overlap),
                platform=resolved_platform,
                cfg=cfg,
                sequence_axis_name=use_sequence_axis,
                **sharding_kwargs,
            )
            .transpose(0, 2, 1, 3)
            .astype(out_dtype)
        )
        if stage_mesh is not None and out_bthd_spec is not None:
            out_bthd = with_sharding_constraint(arr=out_bthd, sharding=out_bthd_spec, mesh=stage_mesh)
        return AttentionOutput(attention_weights=None, attention_outputs=out_bthd)
