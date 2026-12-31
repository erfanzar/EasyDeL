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

"""Shared dense-attention base class, Ulysses-SP / sharding planning, and mask utilities."""

from __future__ import annotations

import dataclasses
import math
import typing as tp

import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array
from spectrax import common_types, with_sharding_constraint

from easydel.caching import TransformerCacheView
from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh

from .._operation_impl import OperationImpl, axis_entry_shard_factor
from .._operation_meta import AttnShardingRules, normalize_head_sinks
from ..requirements import CacheType, MetadataField
from ._mask_info import align_mask_info_to_qkv_specs, constrain_mask_info_to_qkv_specs

__all__ = (
    "BaseDenseAttentionOp",
    "DenseAttentionPlan",
    "SpTpAxisPlan",
    "cfg_field_str",
    "match_segment_length",
    "positions_or_range",
    "resolve_sp_tp_shard_axes",
    "segment_ids_2d",
    "sp_axis_matches",
)


def segment_ids_2d(segment_ids: Array | None) -> Array | None:
    """Normalize optional 2-D/3-D segment IDs to 2-D ``[batch, seq_len]``."""
    if segment_ids is None:
        return None
    return segment_ids[:, 0, :] if segment_ids.ndim == 3 else segment_ids


def match_segment_length(segment_ids: Array, target_length: int) -> Array:
    """Slice or ``-1``-pad ``[..., len]`` segment IDs to ``target_length``."""
    cur_len = int(segment_ids.shape[-1])
    if cur_len == target_length:
        return segment_ids
    if cur_len > target_length:
        return segment_ids[..., :target_length]
    pad = jnp.full((*segment_ids.shape[:-1], target_length - cur_len), -1, dtype=segment_ids.dtype)
    return jnp.concatenate([segment_ids, pad], axis=-1)


def positions_or_range(positions: Array | None, batch_size: int, seq_len: int) -> Array:
    """Return ``positions`` sliced to ``seq_len``, or a broadcast ``0..seq_len-1`` range."""
    if positions is not None:
        sliced = positions[..., :seq_len]
        if sliced.shape[-1] == seq_len:
            return sliced
    return jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))


def cfg_field_str(cfg: tp.Any, name: str, default: str = "auto") -> str:
    """Read a lowercase string config field from a dict, dataclass, or enum."""
    if cfg is None:
        return default
    raw = cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default)
    return str(getattr(raw, "value", raw)).lower()


def sp_axis_matches(entry: tp.Any, seq_axis_name: str | None) -> bool:
    """Return True if PartitionSpec ``entry`` refers exclusively to ``seq_axis_name``."""
    if seq_axis_name is None:
        return False
    return entry == seq_axis_name or (isinstance(entry, tuple) and len(entry) == 1 and entry[0] == seq_axis_name)


@dataclasses.dataclass(slots=True)
class DenseAttentionPlan:
    """Prepared tensors, specs, and flags produced by :meth:`BaseDenseAttentionOp.prepare_dense_attention`."""

    query: Array
    key: Array
    value: Array
    softmax_aux: Array | None
    per_head_sinks: bool
    mask_info: tp.Any
    model_mode: tp.Any
    is_decode_mode: bool
    causal: bool
    softmax_scale: float
    dtype: jnp.dtype
    shardings: AttnShardingRules
    query_sharding: Ps | None
    key_sharding: Ps | None
    value_sharding: Ps | None
    softmax_aux_sharding: Ps | None
    output_sharding: Ps | None
    sp_active: bool


@dataclasses.dataclass(slots=True)
class SpTpAxisPlan:
    """Resolved batch/head/sequence shard axes for custom multi-operand attention ops."""

    stage_mesh: tp.Any
    jax_mesh: tp.Any
    q_bthd_spec: Ps | None
    use_b_ax: tp.Any = None
    use_h_ax: tp.Any = None
    use_kv_h_ax: tp.Any = None
    use_sp_ax: tp.Any = None
    sp_size: int = 1
    kv_head_repeats: int = 1
    active: bool = False


def resolve_sp_tp_shard_axes(
    metadata: tp.Any,
    *,
    ref_tensor: Array,
    bsz: int,
    q_len: int,
    kv_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    use_pallas: bool,
    allow_sp: bool = True,
    extra_sp_ok: bool = False,
    check_ambient_manual: bool = False,
) -> SpTpAxisPlan:
    """Resolve ``(batch, head, kv_head, sequence)`` shard axes and GQA KV repeat factor."""
    if check_ambient_manual:
        ambient = jax.sharding.get_abstract_mesh()
        if not ambient.empty and ambient.manual_axes:
            return SpTpAxisPlan(None, None, None)

    mesh = metadata.mesh
    stage_mesh = resolve_stage_mesh(mesh, arr=ref_tensor) if mesh is not None else None
    jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
    if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
        return SpTpAxisPlan(stage_mesh, jax_mesh, None)

    resolver = metadata.runtime_sharding_resolver.with_mesh(stage_mesh)
    q_bthd_spec = resolver.resolve(dynamic_axes=common_types.AttnQSharding, shape=(bsz, q_len, num_q_heads, head_dim))
    b_ax, sp_ax, h_q_ax = (
        (q_bthd_spec[0], q_bthd_spec[1], q_bthd_spec[2]) if len(q_bthd_spec) == 4 else (None, None, None)
    )

    sp_size = int(mesh_axis_size(stage_mesh, sp_ax))
    b_size = int(mesh_axis_size(stage_mesh, b_ax))
    h_size = int(mesh_axis_size(stage_mesh, h_q_ax))
    inactive = SpTpAxisPlan(stage_mesh, jax_mesh, q_bthd_spec, sp_size=sp_size)

    if not use_pallas and sp_size <= 1:
        return inactive

    use_b_ax = b_ax if (b_size > 1 and bsz % b_size == 0) else None
    use_h_ax = h_q_ax if (h_size > 1 and num_q_heads % h_size == 0) else None
    h_eff = h_size if use_h_ax is not None else 1

    seq_axis_name = metadata.sequence_axis_name
    pure_ulysses_ok = (num_q_heads % (h_eff * sp_size) == 0) if sp_size > 1 else False
    use_sp_ax = (
        seq_axis_name
        if (
            allow_sp
            and sp_size > 1
            and sp_axis_matches(sp_ax, seq_axis_name)
            and q_len == kv_len
            and q_len % sp_size == 0
            and (pure_ulysses_ok or extra_sp_ok)
        )
        else None
    )
    if (sp_size > 1 and use_sp_ax is None and not use_pallas) or (
        use_b_ax is None and use_h_ax is None and use_sp_ax is None
    ):
        return inactive

    kv_head_repeats = 1
    if h_eff > 1 and num_kv_heads > 1 and num_kv_heads % h_eff != 0:
        reps = h_eff // math.gcd(num_kv_heads, h_eff)
        if num_q_heads % (num_kv_heads * reps) != 0:
            return inactive
        kv_head_repeats = reps
    kv_heads_eff = num_kv_heads * kv_head_repeats
    use_kv_h_ax = use_h_ax if (use_h_ax is not None and kv_heads_eff % h_eff == 0) else None
    local_q_heads = num_q_heads // h_eff
    local_kv_heads = kv_heads_eff // (h_eff if use_kv_h_ax is not None else 1)
    if local_q_heads % local_kv_heads != 0:
        return inactive

    return SpTpAxisPlan(
        stage_mesh=stage_mesh,
        jax_mesh=jax_mesh,
        q_bthd_spec=q_bthd_spec,
        use_b_ax=use_b_ax,
        use_h_ax=use_h_ax,
        use_kv_h_ax=use_kv_h_ax,
        use_sp_ax=use_sp_ax,
        sp_size=sp_size,
        kv_head_repeats=kv_head_repeats,
        active=True,
    )


class BaseDenseAttentionOp(OperationImpl):
    """Shared base for dense Transformer-cache attention operators."""

    required_metadata = MetadataField.basic()
    supported_cache = CacheType.TRANSFORMER | CacheType.HYBRID
    cache_view_class = TransformerCacheView

    def prepare_dense_attention(
        self,
        query: Array,
        key: Array,
        value: Array,
        *,
        layout: tp.Literal["bthd", "bhtd"] = "bthd",
        softmax_scale: float | None = None,
        causal: bool = False,
        softmax_aux: Array | None = None,
        mask_info: tp.Any = None,
        qkv_mni_sharding: bool = False,
        per_head_2d_sinks: bool = False,
        disambiguate_shared_sinks: bool = True,
        allow_sp: bool = False,
        sp_eligibility_fn: tp.Callable[[int, int, int, int], bool] | None = None,
        constrain_mask: bool = True,
        dtype: jnp.dtype | None = None,
    ) -> DenseAttentionPlan:
        """Prepare dtype-cast QKV, normalized sinks, GQA-repaired specs, and aligned ``MaskInfo``."""
        head_dim = query.shape[-1]
        scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
        eff_dtype = dtype if dtype is not None else getattr(self.metadata, "runtime_dtype", query.dtype)
        model_mode = self.get_mode(query=query, BTHD=True)
        is_decode_mode = model_mode == common_types.MODE_DECODE
        causal_computed = causal and not is_decode_mode

        num_q_heads, num_kv_heads = query.shape[2], key.shape[2]
        norm_aux, per_head_sinks = normalize_head_sinks(
            softmax_aux,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            per_head_2d=per_head_2d_sinks,
            disambiguate_shared=disambiguate_shared_sinks,
            head_shard_factor=self.metadata.head_shard_factor(model_mode, num_q_heads)
            if disambiguate_shared_sinks
            else 1,
        )
        shardings = self.metadata.get_shardings(
            mode=model_mode,
            layout=layout,
            qkv_mni_sharding=qkv_mni_sharding,
            softmax_aux=norm_aux,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
        )

        if layout == "bhtd":
            q_arr = query.transpose(0, 2, 1, 3).astype(eff_dtype)
            k_arr = key.transpose(0, 2, 1, 3).astype(eff_dtype)
            v_arr = value.transpose(0, 2, 1, 3).astype(eff_dtype)
            head_axis, seq_axis, non_sp_preserved = 1, 2, [0, 1]
        else:
            q_arr = query.astype(eff_dtype)
            k_arr = key.astype(eff_dtype)
            v_arr = value.astype(eff_dtype)
            head_axis, seq_axis, non_sp_preserved = 2, 1, [0, 2]

        qkv_preserved = [0, 1, 2] if allow_sp else non_sp_preserved
        query_sharding = self.create_stable_sharding(shardings.query, tensor=q_arr, preserved_indices=qkv_preserved)
        k_arr, v_arr = self.expand_kv_heads_for_shard(
            k_arr, v_arr, head_axis=head_axis, query_sharding=query_sharding, query_head_axis=head_axis
        )

        sp_factor = 1
        if qkv_preserved == [0, 1, 2] and self.metadata.mesh is not None and query_sharding is not None:
            seq_entry = query_sharding[seq_axis] if len(query_sharding) > seq_axis else None
            sp_factor = axis_entry_shard_factor(self.metadata.mesh, seq_entry)
            if sp_factor > 1:
                tp_entry = query_sharding[head_axis] if len(query_sharding) > head_axis else None
                tp_factor = axis_entry_shard_factor(self.metadata.mesh, tp_entry)
                local_q = q_arr.shape[head_axis] // tp_factor
                local_kv = (
                    k_arr.shape[head_axis] // tp_factor
                    if k_arr.shape[head_axis] % tp_factor == 0
                    else k_arr.shape[head_axis]
                )
                ok = (
                    sp_axis_matches(seq_entry, self.metadata.sequence_axis_name)
                    and q_arr.shape[head_axis] % tp_factor == 0
                    and local_kv > 0
                    and local_q % local_kv == 0
                    and (sp_eligibility_fn(sp_factor, tp_factor, local_q, local_kv) if sp_eligibility_fn else True)
                )
                if not ok:
                    qkv_preserved = non_sp_preserved
                    sp_factor = 1
                    query_sharding = self.create_stable_sharding(
                        shardings.query, tensor=q_arr, preserved_indices=qkv_preserved
                    )

        key_sharding = self.create_stable_sharding(shardings.key, tensor=k_arr, preserved_indices=qkv_preserved)
        value_sharding = self.create_stable_sharding(shardings.value, tensor=v_arr, preserved_indices=qkv_preserved)
        aux_spec = shardings.softmax_aux
        if norm_aux is not None and not per_head_sinks and not disambiguate_shared_sinks:
            aux_spec = Ps(*([None] * norm_aux.ndim))
        softmax_aux_sharding = self.create_stable_sharding(aux_spec, dep=norm_aux, tensor=norm_aux)
        output_sharding = self.create_stable_sharding(shardings.output, tensor=q_arr, preserved_indices=qkv_preserved)

        aligned_mask = align_mask_info_to_qkv_specs(
            mask_info, query_spec=query_sharding, key_spec=key_sharding, layout=layout
        )
        if constrain_mask:
            aligned_mask = constrain_mask_info_to_qkv_specs(
                aligned_mask, mesh=self.metadata.mesh, query_spec=query_sharding, key_spec=key_sharding, layout=layout
            )

        return DenseAttentionPlan(
            query=q_arr,
            key=k_arr,
            value=v_arr,
            softmax_aux=norm_aux,
            per_head_sinks=per_head_sinks,
            mask_info=aligned_mask,
            model_mode=model_mode,
            is_decode_mode=is_decode_mode,
            causal=causal_computed,
            softmax_scale=scale,
            dtype=eff_dtype,
            shardings=shardings,
            query_sharding=query_sharding,
            key_sharding=key_sharding,
            value_sharding=value_sharding,
            softmax_aux_sharding=softmax_aux_sharding,
            output_sharding=output_sharding,
            sp_active=(qkv_preserved == [0, 1, 2] and sp_factor > 1),
        )

    def constrain_bthd_output(self, outputs: Array, shardings: AttnShardingRules, *, from_bhtd: bool = False) -> Array:
        """Optionally transpose BHTD->BTHD and apply output sharding constraint."""
        if from_bhtd:
            outputs = outputs.transpose(0, 2, 1, 3)
            if self.metadata.mesh is not None and shardings.output is not None and len(shardings.output) == 4:
                bthd_spec = self.create_stable_sharding(
                    Ps(shardings.output[0], shardings.output[2], shardings.output[1], shardings.output[3]),
                    tensor=outputs,
                )
                if bthd_spec is not None:
                    return with_sharding_constraint(arr=outputs, sharding=bthd_spec, mesh=self.metadata.mesh)
            return outputs
        return with_sharding_constraint(arr=outputs, sharding=shardings.output, mesh=self.metadata.mesh)
