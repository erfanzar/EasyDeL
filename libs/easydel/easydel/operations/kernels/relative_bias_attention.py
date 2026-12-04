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

"""EasyDeL operation adapter for Tiled Relative-Position-Bias + Per-Token-Sink Attention.

Thin :class:`~easydel.operations.OperationImpl` over eJKernel's public
:func:`ejkernel.modules.relative_bias_attention` operation — used by
Inkling 2 sliding and full attention layers to fuse bounded low-rank backward
relative position bias and per-token attention sinks without ever materializing
``[B, H, Q, K]`` or ``[B, H, Q, rel_extent]`` tensors.

Responsibilities owned by this adapter:
    - ``MaskInfo`` extraction without calling ``get_or_compute_attention_mask()``
      on segment-only masks (zero ``O(L^2)`` mask materialization at long context),
      while forwarding explicit ``q_positions``, ``kv_positions``, and cached
      ``attention_mask`` tensors on cached prefill/decode steps.
    - Honoring ``causal_mask_baked_in``, ``sliding_window_baked_in``,
      ``FORCE_NATIVE_RUNTIME=1``, and ``OperationMetadata`` operation configs.
    - Multi-chip ``shard_map`` sharding over ``(batch, sequence, head)`` axes
      with ``sequence_axis_name`` forwarded to eJKernel's sequence-parallel
      path (neighbor halo exchange for sliding-window layers, Ulysses
      ``all_to_all`` fallback for full attention or wider windows) when
      ``sp > 1``.
"""

from __future__ import annotations

import math
import typing as tp

import jax
from ejkernel.modules import RelativeBiasAttentionConfig
from ejkernel.modules import relative_bias_attention as _ejkernel_relative_bias_attention
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float, PRNGKeyArray
from spectrax import common_types, with_sharding_constraint

from easydel.caching import TransformerCacheView
from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import (
    CacheType,
    ExecutionMode,
    MetadataField,
    OperationRequirements,
    RequirementsBuilder,
)
from ._compressed_window_common import configured_platform, resolve_platform
from .vanilla_attention import VanillaAttn


def _segment_ids_2d(segment_ids: Array | None) -> Array | None:
    """Normalize optional 2-D/3-D segment IDs to 2-D ``[batch, seq_len]``."""
    if segment_ids is None:
        return None
    if segment_ids.ndim == 3:
        return segment_ids[:, 0, :]
    return segment_ids


def _match_segment_length(segment_ids: Array, target_length: int) -> Array:
    """Slice or ``-1``-pad ``[batch, len]`` segment IDs to ``target_length``."""
    cur_len = int(segment_ids.shape[-1])
    if cur_len == target_length:
        return segment_ids
    if cur_len > target_length:
        return segment_ids[..., :target_length]
    pad = jnp.full((*segment_ids.shape[:-1], target_length - cur_len), -1, dtype=segment_ids.dtype)
    return jnp.concatenate([segment_ids, pad], axis=-1)


def _match_position_length(positions: Array | None, target_length: int) -> Array | None:
    """Slice optional ``[batch, len]`` positions to ``target_length`` when longer."""
    if positions is None:
        return None
    if int(positions.shape[-1]) == target_length:
        return positions.astype(jnp.int32)
    if int(positions.shape[-1]) > target_length:
        return positions[..., :target_length].astype(jnp.int32)
    return None


def _sliding_window_fits_local_shard(
    sliding_window: int | tuple[int, int] | None,
    local_seq_len: int,
    *,
    causal: bool,
) -> bool:
    """Return whether ``sliding_window`` can be served by a single neighbor halo exchange."""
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
    mask_info: MaskInfo | None,
    *,
    q_len: int,
    kv_len: int,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
) -> tuple[Array | None, Array | None, Array | None, Array | None, Array | None, bool, int | tuple[int, int] | None]:
    """Extract segment IDs, positions, optional explicit mask, and effective mask flags without O(L^2) expansion."""
    if mask_info is None:
        causal_eff = False if (causal and q_len == 1 and kv_len > 1) else bool(causal)
        return None, None, None, None, None, causal_eff, sliding_window

    causal_baked = bool(getattr(mask_info, "causal_mask_baked_in", False))
    sw_baked = bool(getattr(mask_info, "sliding_window_baked_in", False))
    padding_only = bool(getattr(mask_info, "padding_only", False))

    q_seg = _segment_ids_2d(getattr(mask_info, "_q_segment_ids", None))
    kv_seg = _segment_ids_2d(getattr(mask_info, "_kv_segment_ids", None))
    if q_seg is not None or kv_seg is not None:
        if q_seg is None:
            q_seg = _match_segment_length(tp.cast("Array", kv_seg), q_len)
        if kv_seg is None:
            kv_seg = q_seg
        q_seg = _match_segment_length(q_seg.astype(jnp.int32), q_len)
        kv_seg = _match_segment_length(kv_seg.astype(jnp.int32), kv_len)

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
        # Padding-only MaskInfo carries exact validity in (q_seg, kv_seg); avoid the dense O(L^2) bool mask.
        raw_mask = None
    if raw_mask is not None:
        if raw_mask.ndim == 2:
            raw_mask = raw_mask[:, :kv_len].astype(jnp.bool_)
        else:
            raw_mask = raw_mask[..., :q_len, :kv_len].astype(jnp.bool_)

    causal_eff = False if causal_baked else bool(causal)
    if causal_eff and q_len == 1 and kv_len > 1 and q_pos is None and kv_pos is None:
        causal_eff = False
    sliding_window_eff = None if sw_baked else sliding_window
    return q_seg, kv_seg, q_pos, kv_pos, raw_mask, causal_eff, sliding_window_eff


@OperationRegistry.register
class RelativeBiasAttn(OperationImpl):
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention.

    Registered under ``"relative_bias_attention"``. Accepts EasyDeL BTHD tensors
    and delegates to :func:`ejkernel.modules.relative_bias_attention` (TPU
    Pallas near-window relative-bias + far SplashAttention kernel, or blocked
    online-softmax XLA fallback).
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str, ...]:
        """Return the operation registry key."""
        return "relative_bias_attention"

    @classmethod
    def get_requirements(cls, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationRequirements:
        """Declare operation metadata and cache requirements."""
        del mode
        return (
            RequirementsBuilder("relative_bias_attention")
            .require_metadata(MetadataField.basic())
            .support_cache(CacheType.TRANSFORMER | CacheType.HYBRID)
            .use_cache_view(TransformerCacheView)
            .build()
        )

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
    ) -> tuple[dict[str, tp.Any], int, bool, tp.Any, Ps | None, Ps | None, Ps | None]:
        """Build ``shard_map`` kwargs for TPU Pallas and/or SP (halo exchange or Ulysses) execution.

        Returns:
            A 7-tuple ``(sharding_kwargs, kv_head_repeats, repeat_aux_kv, stage_mesh,
            q_seg_spec, kv_seg_spec, out_bthd_spec)``.
        """
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            return {}, 1, False, None, None, None, None

        mesh = self.metadata.mesh
        stage_mesh = resolve_stage_mesh(mesh, arr=query) if mesh is not None else None
        jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
        if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
            return {}, 1, False, stage_mesh, None, None, None

        resolver = self.metadata.runtime_sharding_resolver.with_mesh(stage_mesh)
        q_bthd_spec = resolver.resolve(
            dynamic_axes=common_types.AttnQSharding,
            shape=(bsz, q_len, num_q_heads, head_dim),
        )
        b_ax = q_bthd_spec[0] if len(q_bthd_spec) == 4 else None
        sp_ax = q_bthd_spec[1] if len(q_bthd_spec) == 4 else None
        h_q_ax = q_bthd_spec[2] if len(q_bthd_spec) == 4 else None

        sp_size = int(mesh_axis_size(stage_mesh, sp_ax))
        b_size = int(mesh_axis_size(stage_mesh, b_ax))
        h_size = int(mesh_axis_size(stage_mesh, h_q_ax))

        use_pallas = jax.default_backend() == "tpu" and resolved_platform != "xla" and pallas_eligible
        if not use_pallas and sp_size <= 1:
            return {}, 1, False, stage_mesh, None, None, q_bthd_spec

        use_b_ax = b_ax if (b_size > 1 and bsz % b_size == 0) else None
        use_h_ax = h_q_ax if (h_size > 1 and num_q_heads % h_size == 0) else None
        h_eff = h_size if use_h_ax is not None else 1

        seq_axis_name = self.metadata.sequence_axis_name
        sp_matches_seq = seq_axis_name is not None and (
            sp_ax == seq_axis_name or (isinstance(sp_ax, tuple) and len(sp_ax) == 1 and sp_ax[0] == seq_axis_name)
        )
        local_seq_len = (q_len // sp_size) if (sp_size > 1 and q_len % sp_size == 0) else 0
        halo_sp_ok = (
            sp_size > 1
            and q_pos is None
            and kv_pos is None
            and _sliding_window_fits_local_shard(sliding_window, local_seq_len, causal=causal)
        )
        pure_ulysses_ok = (num_q_heads % (h_eff * sp_size) == 0) if sp_size > 1 else False
        use_sp_ax = (
            seq_axis_name
            if (
                sp_size > 1
                and sp_matches_seq
                and q_len == kv_len
                and q_len % sp_size == 0
                and attention_mask is None
                and (halo_sp_ok or pure_ulysses_ok)
            )
            else None
        )
        if sp_size > 1 and use_sp_ax is None and not use_pallas:
            return {}, 1, False, stage_mesh, None, None, q_bthd_spec
        if use_b_ax is None and use_h_ax is None and use_sp_ax is None:
            return {}, 1, False, stage_mesh, None, None, q_bthd_spec

        kv_head_repeats = 1
        if h_eff > 1 and num_kv_heads > 1 and num_kv_heads % h_eff != 0:
            reps = h_eff // math.gcd(num_kv_heads, h_eff)
            if num_q_heads % (num_kv_heads * reps) == 0:
                kv_head_repeats = reps
            else:
                return {}, 1, False, stage_mesh, None, None, q_bthd_spec
        kv_heads_eff = num_kv_heads * kv_head_repeats
        use_kv_h_ax = use_h_ax if (use_h_ax is not None and kv_heads_eff % h_eff == 0) else None
        local_q_heads = num_q_heads // h_eff
        local_kv_heads = kv_heads_eff // (h_eff if use_kv_h_ax is not None else 1)
        if local_q_heads % local_kv_heads != 0:
            return {}, 1, False, stage_mesh, None, None, q_bthd_spec

        use_kv_sp_ax = use_sp_ax if (use_sp_ax is not None and kv_len % sp_size == 0) else None
        q_spec = Ps(use_b_ax, use_sp_ax, use_h_ax, None)
        kv_spec = Ps(use_b_ax, use_kv_sp_ax, use_kv_h_ax, None)
        q_seg_spec = Ps(use_b_ax, use_sp_ax)
        kv_seg_spec = Ps(use_b_ax, use_kv_sp_ax)

        extra_specs: list[Ps] = []
        repeat_aux_kv = False

        if rel_states is not None:
            rs_b_ax = use_b_ax if int(rel_states.shape[0]) == bsz else None
            rs_s_ax = use_sp_ax if int(rel_states.shape[1]) == q_len else None
            rs_h_ax = use_h_ax if int(rel_states.shape[2]) == num_q_heads else None
            extra_specs.append(Ps(rs_b_ax, rs_s_ax, rs_h_ax, None))

        if rel_proj is not None:
            extra_specs.append(Ps(None, None))

        if softmax_aux is not None:
            if softmax_aux.ndim in (3, 4):
                sb, sq, sh = int(softmax_aux.shape[0]), int(softmax_aux.shape[1]), int(softmax_aux.shape[2])
                sb_ax = use_b_ax if sb == bsz else None
                sq_ax = use_sp_ax if sq == q_len else None
                if sh == num_q_heads:
                    sh_ax = use_h_ax
                elif sh == num_kv_heads:
                    sh_ax = use_kv_h_ax
                    repeat_aux_kv = kv_head_repeats > 1
                elif sh == 1:
                    sh_ax = None
                else:
                    return {}, 1, False, stage_mesh, None, None, q_bthd_spec
                extra_specs.append(Ps(sb_ax, sq_ax, sh_ax, None) if softmax_aux.ndim == 4 else Ps(sb_ax, sq_ax, sh_ax))
            elif softmax_aux.ndim == 2:
                sh = int(softmax_aux.shape[0])
                if sh == num_q_heads:
                    sh_ax = use_h_ax
                elif sh == num_kv_heads:
                    sh_ax = use_kv_h_ax
                    repeat_aux_kv = kv_head_repeats > 1
                elif sh == 1:
                    sh_ax = None
                else:
                    return {}, 1, False, stage_mesh, None, None, q_bthd_spec
                extra_specs.append(Ps(sh_ax, None))
            elif softmax_aux.ndim == 1:
                sh = int(softmax_aux.shape[0])
                sh_ax = use_h_ax if sh == num_q_heads else None
                extra_specs.append(Ps(sh_ax))
            else:
                return {}, 1, False, stage_mesh, None, None, q_bthd_spec

        if q_seg is not None:
            extra_specs.append(q_seg_spec)
        if kv_seg is not None:
            extra_specs.append(kv_seg_spec)
        if q_pos is not None:
            extra_specs.append(q_seg_spec)
        if kv_pos is not None:
            extra_specs.append(kv_seg_spec)
        if attention_mask is not None:
            mb_ax = use_b_ax if int(attention_mask.shape[0]) == bsz else None
            if attention_mask.ndim == 2:
                extra_specs.append(Ps(mb_ax, None))
            elif attention_mask.ndim == 3:
                extra_specs.append(Ps(mb_ax, None, None))
            elif attention_mask.ndim == 4:
                mh_ax = use_h_ax if int(attention_mask.shape[1]) == num_q_heads else None
                extra_specs.append(Ps(mb_ax, mh_ax, None, None))
            else:
                return {}, 1, False, stage_mesh, None, None, q_bthd_spec

        in_specs = (q_spec, kv_spec, kv_spec, *extra_specs)
        return (
            dict(mesh=jax_mesh, in_specs=in_specs, out_specs=q_spec),
            kv_head_repeats,
            repeat_aux_kv,
            stage_mesh,
            q_seg_spec,
            kv_seg_spec,
            q_bthd_spec,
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
        """Delegate diagnostic ``output_attentions=True`` or active-dropout passes to :class:`VanillaAttn`."""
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
            rel_logits = jnp.matmul(rel_states, rel_proj.astype(rel_states.dtype), precision=diag_precision)
            rel_logits = jnp.swapaxes(rel_logits, 1, 2)  # [B, Hq, Q, R]
            gather_idx = jnp.clip(dist, 0, rel_extent - 1)[:, None, :, :]
            gather_idx = jnp.broadcast_to(gather_idx, (bsz, num_q_heads, q_len, kv_len))
            gathered = jnp.take_along_axis(rel_logits, gather_idx, axis=-1)
            in_range = ((dist >= 0) & (dist < rel_extent))[:, None, :, :]
            bias = jnp.where(in_range, gathered, jnp.zeros((), dtype=gathered.dtype))

        vanilla_aux = softmax_aux
        if vanilla_aux is not None:
            if vanilla_aux.ndim == 3:
                vanilla_aux = jnp.swapaxes(vanilla_aux, 1, 2)[..., None]
            elif vanilla_aux.ndim == 4:
                vanilla_aux = jnp.swapaxes(vanilla_aux, 1, 2)

        vanilla_op = VanillaAttn(self.metadata)
        return vanilla_op(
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
        """Execute tiled relative-position-bias + per-token-sink attention over BTHD tensors.

        Args:
            query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
            key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
            value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
            rel_states: Optional low-rank relative states
                ``[batch, q_len, num_q_heads, d_rel]``.
            rel_proj: Optional relative projection weights ``[d_rel, rel_extent]``.
            softmax_aux: Optional attention sinks (1-D ``[ns]`` / ``[H]``,
                2-D ``[H|Hkv|1, ns]``, 3-D ``[B|1, Q|1, H|Hkv|1]``, or
                4-D ``[B|1, Q|1, H|Hkv|1, ns]``).
            mask_info: Optional :class:`~ejkernel.types.MaskInfo` carrying
                segment IDs, positions, and/or explicit masks.
            softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
            causal: Apply causal masking unless already baked into ``mask_info``.
            sliding_window: Optional sliding window size (int ``W`` = HF window
                size, or ``(left, right)`` tuple) unless already baked into
                ``mask_info``.
            precision: Optional JAX matmul precision override.
            platform: Optional per-call platform override (``"pallas"`` / ``"xla"``).
            output_attentions: If ``True``, delegates to :class:`VanillaAttn` to
                return explicit attention weights.
            deterministic: When ``False`` and ``dropout_prob > 0``, applies
                attention-weight dropout via :class:`VanillaAttn`.
            dropout_rng: Optional PRNG key for attention dropout.
            dropout_prob: Attention dropout probability.
            compute_dtype: Optional compute dtype forwarded to the diagnostic
                vanilla path.

        Returns:
            :class:`AttentionOutput` with ``attention_outputs`` of shape
            ``[batch, q_len, num_q_heads, vhead_dim]`` in ``query.dtype``.
        """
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
        kv_len = int(key.shape[1])
        num_kv_heads = int(key.shape[2])
        v_dim = int(value.shape[3])
        out_dtype = query.dtype

        resolved_platform = resolve_platform(platform, configured_platform(self.metadata, self.get_impl_name()))
        if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
            resolved_platform = "xla"

        op_cfg = self.metadata.get_operation_config("relative_bias_attention")
        if isinstance(op_cfg, RelativeBiasAttentionConfig):
            cfg = op_cfg
        elif isinstance(op_cfg, dict):
            cfg = RelativeBiasAttentionConfig.from_dict(op_cfg)
        else:
            cfg = None

        q_seg, kv_seg, q_pos, kv_pos, attention_mask, causal_eff, sliding_window_eff = _extract_mask_operands(
            mask_info,
            q_len=q_len,
            kv_len=kv_len,
            causal=causal,
            sliding_window=sliding_window,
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

        (
            sharding_kwargs,
            kv_head_repeats,
            repeat_aux_kv,
            stage_mesh,
            q_seg_spec,
            kv_seg_spec,
            out_bthd_spec,
        ) = self._resolve_shard_map_kwargs(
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

        if kv_head_repeats > 1:
            key = jnp.repeat(key, kv_head_repeats, axis=2)
            value = jnp.repeat(value, kv_head_repeats, axis=2)
            if repeat_aux_kv and softmax_aux is not None:
                repeat_axis = 0 if softmax_aux.ndim == 2 else 2
                softmax_aux = jnp.repeat(softmax_aux, kv_head_repeats, axis=repeat_axis)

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
        )
        out = out.astype(out_dtype)
        if stage_mesh is not None and out_bthd_spec is not None:
            out = with_sharding_constraint(arr=out, sharding=out_bthd_spec, mesh=stage_mesh)
        return AttentionOutput(
            attention_weights=None,
            attention_outputs=out,
        )

    def forward_tpu(self, *args, **kwargs) -> AttentionOutput:
        """TPU forward pass (Pallas near-window + far SplashAttention); delegates to :meth:`forward_native`."""
        return self.forward_native(*args, **kwargs)

    def forward_gpu(self, *args, **kwargs) -> AttentionOutput:
        """GPU forward pass; delegates to :meth:`forward_native`."""
        return self.forward_native(*args, **kwargs)

    def forward_cpu(self, *args, **kwargs) -> AttentionOutput:
        """CPU forward pass (XLA fallback); delegates to :meth:`forward_native`."""
        return self.forward_native(*args, **kwargs)

    def forward_cuda(self, *args, **kwargs) -> AttentionOutput:
        """CUDA forward pass; delegates to :meth:`forward_gpu`."""
        return self.forward_gpu(*args, **kwargs)

    def forward_rocm(self, *args, **kwargs) -> AttentionOutput:
        """ROCm forward pass; delegates to :meth:`forward_gpu`."""
        return self.forward_gpu(*args, **kwargs)

    def __call__(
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
        """Dispatch relative-bias attention via :class:`~easydel.operations.OperationImpl`."""
        return super().__call__(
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
            platform=platform,
            output_attentions=output_attentions,
            deterministic=deterministic,
            dropout_rng=dropout_rng,
            dropout_prob=dropout_prob,
            compute_dtype=compute_dtype,
            **ignores,
        )
