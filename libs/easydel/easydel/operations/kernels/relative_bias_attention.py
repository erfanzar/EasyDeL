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

"""Tiled Relative-Position-Bias + Per-Token-Sink Attention adapter over eJKernel."""

from __future__ import annotations

import typing as tp

import jax
from ejkernel.modules import RelativeBiasAttentionConfig
from ejkernel.modules import relative_bias_attention as _ejkernel_relative_bias_attention
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float, PRNGKeyArray
from spectrax import with_sharding_constraint

from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationRegistry
from ._compressed_window_common import configured_platform, resolve_platform
from ._dense_common import (
    BaseDenseAttentionOp,
    match_segment_length,
    resolve_sp_tp_shard_axes,
    segment_ids_2d,
)
from .vanilla_attention import VanillaAttn


def _match_position_length(positions: Array | None, target_length: int) -> Array | None:
    if positions is None:
        return None
    cur = int(positions.shape[-1])
    if cur == target_length:
        return positions.astype(jnp.int32)
    return positions[..., :target_length].astype(jnp.int32) if cur > target_length else None


def _sliding_window_fits_local_shard(
    sliding_window: int | tuple[int, int] | None, local_seq_len: int, *, causal: bool
) -> bool:
    if sliding_window is None or local_seq_len <= 0:
        return False
    if isinstance(sliding_window, int):
        if sliding_window < 0:
            return False
        w_left = w_right = max(int(sliding_window) - 1, 0)
    else:
        w_left, w_right = int(sliding_window[0]), int(sliding_window[1])
        if w_left < 0 or w_right < 0:
            return False
    if causal:
        w_right = 0
    return w_left <= local_seq_len and w_right <= local_seq_len


def _extract_mask_operands(
    mask_info: MaskInfo | None, *, q_len: int, kv_len: int, causal: bool, sliding_window: int | tuple[int, int] | None
):
    if mask_info is None:
        causal_eff = False if (causal and q_len == 1 and kv_len > 1) else bool(causal)
        return None, None, None, None, None, causal_eff, sliding_window

    causal_baked = bool(getattr(mask_info, "causal_mask_baked_in", False))
    sw_baked = bool(getattr(mask_info, "sliding_window_baked_in", False))
    padding_only = bool(getattr(mask_info, "padding_only", False))

    q_seg = segment_ids_2d(getattr(mask_info, "_q_segment_ids", None))
    kv_seg = segment_ids_2d(getattr(mask_info, "_kv_segment_ids", None))
    if q_seg is not None or kv_seg is not None:
        if q_seg is None:
            q_seg = match_segment_length(tp.cast("Array", kv_seg), q_len)
        if kv_seg is None:
            kv_seg = q_seg
        q_seg = match_segment_length(q_seg.astype(jnp.int32), q_len)
        kv_seg = match_segment_length(kv_seg.astype(jnp.int32), kv_len)

    q_pos = _match_position_length(getattr(mask_info, "q_positions", None), q_len)
    kv_pos = _match_position_length(getattr(mask_info, "kv_positions", None), kv_len)

    raw_mask = getattr(mask_info, "_attention_mask", None)
    if (
        raw_mask is not None
        and padding_only
        and not causal_baked
        and not sw_baked
        and q_seg is not None
        and kv_seg is not None
    ):
        raw_mask = None
    if raw_mask is not None:
        raw_mask = (raw_mask[:, :kv_len] if raw_mask.ndim == 2 else raw_mask[..., :q_len, :kv_len]).astype(jnp.bool_)

    causal_eff = False if causal_baked else bool(causal)
    if causal_eff and q_len == 1 and kv_len > 1 and q_pos is None and kv_pos is None:
        causal_eff = False
    return q_seg, kv_seg, q_pos, kv_pos, raw_mask, causal_eff, (None if sw_baked else sliding_window)


@OperationRegistry.register
class RelativeBiasAttn(BaseDenseAttentionOp):
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention registered as ``"relative_bias_attention"``."""

    impl_name = "relative_bias_attention"

    def _resolve_shard_map_kwargs(
        self,
        *,
        query: Array,
        bsz: int,
        q_len: int,
        kv_len: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rel_states: Array | None,
        rel_proj: Array | None,
        softmax_aux: Array | None,
        q_seg: Array | None,
        kv_seg: Array | None,
        q_pos: Array | None,
        kv_pos: Array | None,
        attention_mask: Array | None,
        causal: bool,
        sliding_window: int | tuple[int, int] | None,
        resolved_platform: str | None,
        pallas_eligible: bool,
    ):
        use_pallas = jax.default_backend() == "tpu" and resolved_platform != "xla" and pallas_eligible
        # Pre-check local_seq_len for halo SP using a quick probe via resolve_sp_tp_shard_axes.
        probe = resolve_sp_tp_shard_axes(
            self.metadata,
            ref_tensor=query,
            bsz=bsz,
            q_len=q_len,
            kv_len=kv_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            use_pallas=use_pallas,
            allow_sp=attention_mask is None,
            extra_sp_ok=False,
            check_ambient_manual=True,
        )
        local_seq_len = (q_len // probe.sp_size) if (probe.sp_size > 1 and q_len % probe.sp_size == 0) else 0
        halo_sp_ok = (
            probe.sp_size > 1
            and q_pos is None
            and kv_pos is None
            and _sliding_window_fits_local_shard(sliding_window, local_seq_len, causal=causal)
        )
        plan = (
            resolve_sp_tp_shard_axes(
                self.metadata,
                ref_tensor=query,
                bsz=bsz,
                q_len=q_len,
                kv_len=kv_len,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                use_pallas=use_pallas,
                allow_sp=attention_mask is None,
                extra_sp_ok=True,
                check_ambient_manual=True,
            )
            if (halo_sp_ok and not probe.active) or (halo_sp_ok and probe.use_sp_ax is None)
            else probe
        )
        inactive = ({}, 1, False, plan.stage_mesh, None, None, plan.q_bthd_spec)
        if not plan.active:
            return inactive

        use_kv_sp_ax = plan.use_sp_ax if (plan.use_sp_ax is not None and kv_len % plan.sp_size == 0) else None
        q_spec = Ps(plan.use_b_ax, plan.use_sp_ax, plan.use_h_ax, None)
        kv_spec = Ps(plan.use_b_ax, use_kv_sp_ax, plan.use_kv_h_ax, None)
        q_seg_spec = Ps(plan.use_b_ax, plan.use_sp_ax)
        kv_seg_spec = Ps(plan.use_b_ax, use_kv_sp_ax)

        extra_specs: list[Ps] = []
        repeat_aux_kv = False
        if rel_states is not None:
            extra_specs.append(
                Ps(
                    plan.use_b_ax if int(rel_states.shape[0]) == bsz else None,
                    plan.use_sp_ax if int(rel_states.shape[1]) == q_len else None,
                    plan.use_h_ax if int(rel_states.shape[2]) == num_q_heads else None,
                    None,
                )
            )
        if rel_proj is not None:
            extra_specs.append(Ps(None, None))
        if softmax_aux is not None:
            if softmax_aux.ndim in (2, 3, 4):
                sh = int(softmax_aux.shape[0] if softmax_aux.ndim == 2 else softmax_aux.shape[2])
                if sh == num_q_heads:
                    sh_ax = plan.use_h_ax
                elif sh == num_kv_heads:
                    sh_ax = plan.use_kv_h_ax
                    repeat_aux_kv = plan.kv_head_repeats > 1
                elif sh == 1:
                    sh_ax = None
                else:
                    return inactive
                if softmax_aux.ndim == 2:
                    extra_specs.append(Ps(sh_ax, None))
                else:
                    sb_ax = plan.use_b_ax if int(softmax_aux.shape[0]) == bsz else None
                    sq_ax = plan.use_sp_ax if int(softmax_aux.shape[1]) == q_len else None
                    extra_specs.append(
                        Ps(sb_ax, sq_ax, sh_ax, None) if softmax_aux.ndim == 4 else Ps(sb_ax, sq_ax, sh_ax)
                    )
            elif softmax_aux.ndim == 1:
                extra_specs.append(Ps(plan.use_h_ax if int(softmax_aux.shape[0]) == num_q_heads else None))
            else:
                return inactive

        for arr, spec in ((q_seg, q_seg_spec), (kv_seg, kv_seg_spec), (q_pos, q_seg_spec), (kv_pos, kv_seg_spec)):
            if arr is not None:
                extra_specs.append(spec)
        if attention_mask is not None:
            mb_ax = plan.use_b_ax if int(attention_mask.shape[0]) == bsz else None
            if attention_mask.ndim == 2:
                extra_specs.append(Ps(mb_ax, None))
            elif attention_mask.ndim == 3:
                extra_specs.append(Ps(mb_ax, None, None))
            elif attention_mask.ndim == 4:
                mh_ax = plan.use_h_ax if int(attention_mask.shape[1]) == num_q_heads else None
                extra_specs.append(Ps(mb_ax, mh_ax, None, None))
            else:
                return inactive

        return (
            dict(mesh=plan.jax_mesh, in_specs=(q_spec, kv_spec, kv_spec, *extra_specs), out_specs=q_spec),
            plan.kv_head_repeats,
            repeat_aux_kv,
            plan.stage_mesh,
            q_seg_spec,
            kv_seg_spec,
            plan.q_bthd_spec,
        )

    def _forward_vanilla_diagnostic(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        rel_states: Array | None,
        rel_proj: Array | None,
        softmax_aux: Array | None,
        mask_info: MaskInfo | None,
        softmax_scale: float | None,
        causal: bool,
        sliding_window: int | tuple[int, int] | None,
        precision: jax.lax.PrecisionLike,
        deterministic: bool,
        dropout_rng: PRNGKeyArray | None,
        dropout_prob: float,
        compute_dtype: jnp.dtype | None,
    ) -> AttentionOutput:
        bsz, q_len, num_q_heads, _ = query.shape
        kv_len = int(key.shape[1])
        diag_precision = jax.lax.Precision.HIGHEST if (precision is None and query.dtype == jnp.float32) else precision

        bias: Array | None = None
        if rel_states is not None and rel_proj is not None:
            q_pos = getattr(mask_info, "q_positions", None) if mask_info is not None else None
            kv_pos = getattr(mask_info, "kv_positions", None) if mask_info is not None else None
            if q_pos is None:
                q_pos = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
            if kv_pos is None:
                kv_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (bsz, kv_len))
            dist = q_pos[:, :, None] - kv_pos[:, None, :]
            rel_extent = int(rel_proj.shape[1])
            rel_logits = jnp.swapaxes(
                jnp.matmul(rel_states, rel_proj.astype(rel_states.dtype), precision=diag_precision), 1, 2
            )
            gather_idx = jnp.broadcast_to(
                jnp.clip(dist, 0, rel_extent - 1)[:, None, :, :], (bsz, num_q_heads, q_len, kv_len)
            )
            gathered = jnp.take_along_axis(rel_logits, gather_idx, axis=-1)
            bias = jnp.where(
                ((dist >= 0) & (dist < rel_extent))[:, None, :, :], gathered, jnp.zeros((), dtype=gathered.dtype)
            )

        vanilla_aux = softmax_aux
        if vanilla_aux is not None:
            if vanilla_aux.ndim == 3:
                vanilla_aux = jnp.swapaxes(vanilla_aux, 1, 2)[..., None]
            elif vanilla_aux.ndim == 4:
                vanilla_aux = jnp.swapaxes(vanilla_aux, 1, 2)

        return VanillaAttn(self.metadata)(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            bias=bias,
            deterministic=deterministic,
            dropout_rng=dropout_rng,
            softmax_aux=vanilla_aux,
            softmax_scale=softmax_scale,
            dropout_prob=dropout_prob,
            causal=causal,
            sliding_window=sliding_window,
            precision=diag_precision,
            compute_dtype=compute_dtype,
        )

    @jax.named_scope("easydel-relative-bias-attention")
    def forward_native(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Array | None = None,
        mask_info: MaskInfo | None = None,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: str | None = None,
        output_attentions: bool = False,
        deterministic: bool = True,
        dropout_rng: PRNGKeyArray | None = None,
        dropout_prob: float = 0.0,
        compute_dtype: jnp.dtype | None = None,
        **ignores,
    ) -> AttentionOutput:
        """Execute tiled relative-position-bias + per-token-sink attention over BTHD tensors."""
        del ignores
        if output_attentions or (dropout_prob > 0.0 and not deterministic):
            return self._forward_vanilla_diagnostic(
                query=query,
                key=key,
                value=value,
                rel_states=rel_states,
                rel_proj=rel_proj,
                softmax_aux=softmax_aux,
                mask_info=mask_info,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                precision=precision,
                deterministic=deterministic,
                dropout_rng=dropout_rng,
                dropout_prob=dropout_prob,
                compute_dtype=compute_dtype,
            )
        bsz, q_len, num_q_heads, head_dim = query.shape
        kv_len, num_kv_heads, v_dim = int(key.shape[1]), int(key.shape[2]), int(value.shape[3])
        out_dtype = query.dtype

        resolved_platform = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            resolved_platform = "xla"

        op_cfg = self.metadata.get_operation_config("relative_bias_attention")
        cfg = (
            op_cfg
            if isinstance(op_cfg, RelativeBiasAttentionConfig)
            else (RelativeBiasAttentionConfig.from_dict(op_cfg) if isinstance(op_cfg, dict) else None)
        )

        q_seg, kv_seg, q_pos, kv_pos, attention_mask, causal_eff, sliding_window_eff = _extract_mask_operands(
            mask_info, q_len=q_len, kv_len=kv_len, causal=causal, sliding_window=sliding_window
        )
        pallas_eligible = (
            causal_eff
            and attention_mask is None
            and q_pos is None
            and kv_pos is None
            and q_len == kv_len
            and q_len >= 128
            and head_dim == v_dim
            and num_q_heads % num_kv_heads == 0
            and (rel_states is None) == (rel_proj is None)
        )
        sharding_kwargs, kv_head_repeats, repeat_aux_kv, stage_mesh, q_seg_spec, kv_seg_spec, out_bthd_spec = (
            self._resolve_shard_map_kwargs(
                query=query,
                bsz=bsz,
                q_len=q_len,
                kv_len=kv_len,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rel_states=rel_states,
                rel_proj=rel_proj,
                softmax_aux=softmax_aux,
                q_seg=q_seg,
                kv_seg=kv_seg,
                q_pos=q_pos,
                kv_pos=kv_pos,
                attention_mask=attention_mask,
                causal=causal_eff,
                sliding_window=sliding_window_eff,
                resolved_platform=resolved_platform,
                pallas_eligible=pallas_eligible,
            )
        )

        if kv_head_repeats > 1:
            key = jnp.repeat(key, kv_head_repeats, axis=2)
            value = jnp.repeat(value, kv_head_repeats, axis=2)
            if repeat_aux_kv and softmax_aux is not None:
                softmax_aux = jnp.repeat(softmax_aux, kv_head_repeats, axis=0 if softmax_aux.ndim == 2 else 2)

        if sharding_kwargs and stage_mesh is not None:

            def _align_2d(arr: Array | None, spec: Ps | None) -> Array | None:
                if arr is None or spec is None:
                    return arr
                if int(arr.shape[0]) == 1 and bsz > 1:
                    arr = jnp.broadcast_to(arr, (bsz, arr.shape[1]))
                return with_sharding_constraint(arr=arr, sharding=spec, mesh=stage_mesh)

            q_seg = _align_2d(q_seg, q_seg_spec)
            kv_seg = _align_2d(kv_seg, kv_seg_spec)
            q_pos = _align_2d(q_pos, q_seg_spec)
            kv_pos = _align_2d(kv_pos, kv_seg_spec)

        use_sequence_axis = (
            self.metadata.sequence_axis_name
            if (sharding_kwargs and sharding_kwargs["out_specs"][1] is not None)
            else None
        )
        out = _ejkernel_relative_bias_attention(
            query,
            key,
            value,
            rel_states,
            rel_proj,
            softmax_aux,
            q_seg,
            kv_seg,
            q_pos,
            kv_pos,
            attention_mask,
            softmax_scale=softmax_scale,
            causal=causal_eff,
            sliding_window=sliding_window_eff,
            precision=precision,
            platform=resolved_platform,
            cfg=cfg,
            sequence_axis_name=use_sequence_axis,
            **sharding_kwargs,
        ).astype(out_dtype)
        if stage_mesh is not None and out_bthd_spec is not None:
            out = with_sharding_constraint(arr=out, sharding=out_bthd_spec, mesh=stage_mesh)
        return AttentionOutput(attention_weights=None, attention_outputs=out)
