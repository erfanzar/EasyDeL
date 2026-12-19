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

"""Standard transformer dense and sliding-window KV-cache implementation."""

from __future__ import annotations

import typing as tp
from enum import Enum

import jax
from eformer.jaximus import ImplicitArray, register
from eformer.pytree import auto_pytree, field
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
from jax.extend.core import Primitive
from jax.sharding import NamedSharding as Ns
from jaxtyping import Array as JAXArray
from jaxtyping import Float, Int
from spectrax import PartitionManager, apply_logical_sharding, common_types

from easydel.infra.sequence_packing import visible_interval_runs
from easydel.infra.sharding import (
    MeshLike,
    RuntimeShardingResolver,
    coerce_runtime_sharding_resolver,
    resolve_stage_cache_mesh,
    sanitize_sharding_axes_for_shape,
)

from .._abstracts import (
    BaseCache,
    BaseCacheConfig,
    BaseCacheView,
    BaseRunTimeMetadata,
    OperationsMetadata,
    unwrap_metadata,
    zero_fields,
)

if tp.TYPE_CHECKING:
    from easydel.caching.hybrid import HybridMetadata
    from easydel.layers.quantization._quants import EasyQuantizer
else:
    EasyQuantizer = object
    HybridMetadata = object

NOT_GIVEN = common_types.NOT_GIVEN
RUNTIME_MODE_TYPES = common_types.RUNTIME_MODE_TYPES
BATCH = common_types.BATCH
QUERY_LENGTH = common_types.QUERY_LENGTH
KV_LENGTH = common_types.KV_LENGTH
HEAD = common_types.HEAD
KV_HEAD = common_types.KV_HEAD
HEAD_DIM = common_types.HEAD_DIM
KV_HEAD_DIM = common_types.KV_HEAD_DIM
BIAS_HEAD_SEQ = common_types.BIAS_HEAD_SEQ
BIAS_KV_SEQ = common_types.BIAS_KV_SEQ
MODE_PREFILL = common_types.MODE_PREFILL


def _maybe_materialize(x: JAXArray | ImplicitArray | None) -> JAXArray:
    """Materialize an ``ImplicitArray`` or return a concrete ``JAXArray``."""
    if x is None:
        raise ValueError("Cannot materialize None")
    if isinstance(x, ImplicitArray):
        result = x.materialize()
        if result is None:
            raise RuntimeError("ImplicitArray.materialize() returned None")
        return result
    return x


@auto_pytree
class AttnMaskDetail:
    """Configuration for attention masking patterns (full, sliding, chunked)."""

    mask_type: str | Enum = field(pytree_node=False)
    size: int = field(pytree_node=False)
    offset: int | None = field(pytree_node=False, default=None)
    chunks: int | None = field(pytree_node=False, default=None)
    bricks: int | None = field(pytree_node=False, default=None)


def _expand_mask_kv_dim(
    mask_info: MaskInfo,
    target_kv_len: int,
    cache_position: jnp.ndarray,
    query_len: int,
) -> MaskInfo:
    """Pad ``mask_info`` along the KV axis up to ``target_kv_len``, preserving padding/segment masking."""
    del cache_position, query_len
    current_kv_len = mask_info.kv_len
    if current_kv_len is not None and current_kv_len >= target_kv_len:
        return mask_info
    pad_k = target_kv_len - current_kv_len
    attn = jnp.pad(
        mask_info.get_or_compute_attention_mask(dtype=jnp.bool_),
        ((0, 0), (0, 0), (0, 0), (0, pad_k)),
        constant_values=True,
    )
    kv_seg = getattr(mask_info, "_kv_segment_ids", None)
    if kv_seg is not None and kv_seg.shape[-1] == current_kv_len:
        kv_seg = jnp.pad(jnp.asarray(kv_seg, dtype=jnp.int32), ((0, 0), (0, pad_k)), constant_values=0)
    return mask_info.replace(attention_mask=attn, kv_segment_ids=kv_seg)


def _recover_pairwise_segment_ids(
    mask_info: MaskInfo,
    write_index: jnp.ndarray,
    cached_segment_ids: jnp.ndarray | None,
    *,
    sliding: bool,
) -> MaskInfo:
    """Recover packed segment ownership from a square query-local pairwise mask when labels are padding-only."""
    mask_info = mask_info.replace()
    attn = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
    if attn.shape[-2] != attn.shape[-1]:
        return mask_info
    q_segments, kv_segments = mask_info.get_or_compute_segment_ids()
    padding_labels = jnp.all(q_segments <= 0, axis=-1) & jnp.all(kv_segments <= 0, axis=-1)
    pairwise = jnp.any(attn, axis=1)
    valid_keys = jnp.any(pairwise, axis=-2)
    recovered, first_visible_key = visible_interval_runs(pairwise)
    continuation = label_origin = jnp.zeros_like(write_index)
    if cached_segment_ids is not None:
        width = cached_segment_ids.shape[-1]
        last = jnp.minimum(write_index, width) - 1 if sliding else write_index - 1
        continuation = jnp.take_along_axis(cached_segment_ids, jnp.clip(last, 0, width - 1)[:, None], axis=-1)[:, 0]
        continuation = jnp.where(write_index > 0, jnp.maximum(continuation, 0), 0)
        label_origin = jnp.maximum(jnp.max(cached_segment_ids, axis=-1), continuation)
    recovered = jnp.where(recovered == 0, continuation[:, None], recovered + label_origin[:, None])
    recovered = jnp.where(valid_keys, recovered, -1)
    recovered_queries = jnp.where(
        jnp.any(pairwise, axis=-1), jnp.take_along_axis(recovered, first_visible_key, axis=-1), -1
    )
    return mask_info.replace(
        _q_segment_ids=jnp.where(padding_labels[:, None], recovered_queries, q_segments),
        _kv_segment_ids=jnp.where(padding_labels[:, None], recovered, kv_segments),
    )


def _align_postpadded_mask(
    mask_info: MaskInfo,
    target_kv_len: int,
    write_index: jnp.ndarray,
    new_lengths: jnp.ndarray,
    query_len: int,
    *,
    sliding: bool,
    cached_segment_ids: jnp.ndarray | None = None,
    first_position: jnp.ndarray | None = None,
    causal: bool = True,
) -> MaskInfo:
    """Align an incoming query-local or absolute mask to persistent or attention-time KV coordinates."""
    attn = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
    local = attn.shape[-1] == query_len
    query_start = jnp.clip(write_index, 0, max(attn.shape[-2] - query_len, 0))
    attn = jax.vmap(lambda x, start: lax.dynamic_slice_in_dim(x, start, query_len, axis=1))(attn, query_start)
    end = write_index + new_lengths
    first = (
        first_position
        if first_position is not None
        else (jnp.maximum(end - target_kv_len, 0) if sliding else jnp.zeros_like(end))
    )
    positions = first[:, None] + jnp.arange(target_kv_len, dtype=write_index.dtype)[None, :]
    source_columns = positions - write_index[:, None] if local else positions
    columns_in_mask = (source_columns >= 0) & (source_columns < attn.shape[-1])
    columns = jnp.clip(source_columns, 0, attn.shape[-1] - 1)
    aligned = jnp.take_along_axis(attn, columns[:, None, None, :], axis=-1) & columns_in_mask[:, None, None, :]
    if local:
        historical = positions < write_index[:, None]
        aligned = jnp.where(historical[:, None, None, :], jnp.any(attn, axis=-1, keepdims=True), aligned)
        if causal:
            query_positions = write_index[:, None] + jnp.arange(query_len, dtype=write_index.dtype)[None, :]
            aligned = aligned & (positions[:, None, None, :] <= query_positions[:, None, :, None])
    aligned = aligned & (positions < end[:, None])[:, None, None, :]

    def slice_queries(x):
        if x is None:
            return None
        return jax.vmap(lambda row, start: lax.dynamic_slice_in_dim(row, start, query_len, axis=0))(x, query_start)

    q_segments, kv_segments = mask_info.get_or_compute_segment_ids()
    q_segments = slice_queries(q_segments)
    translated_segments = jnp.where(columns_in_mask, jnp.take_along_axis(kv_segments, columns, axis=-1), -1)
    if local:
        if cached_segment_ids is None:
            historical_segments = jnp.broadcast_to(kv_segments[:, :1], positions.shape)
        else:
            old_width = cached_segment_ids.shape[-1]
            old_first = jnp.maximum(write_index - old_width, 0) if sliding else jnp.zeros_like(write_index)
            old_columns = jnp.clip(positions - old_first[:, None], 0, old_width - 1)
            historical_segments = jnp.take_along_axis(cached_segment_ids, old_columns, axis=-1)
        translated_segments = jnp.where(positions < write_index[:, None], historical_segments, translated_segments)
        same_segment = (q_segments[:, :, None] == translated_segments[:, None, :]) & (q_segments[:, :, None] >= 0)
        aligned = aligned & same_segment[:, None, :, :]
    kv_segments = jnp.where(positions < end[:, None], translated_segments, -1)
    return mask_info.replace(
        attention_mask=aligned,
        _q_segment_ids=q_segments,
        _kv_segment_ids=kv_segments,
        q_positions=slice_queries(mask_info.q_positions),
        kv_positions=positions if mask_info.kv_positions is not None else None,
        causal_mask_baked_in=(local and causal) or mask_info.causal_mask_baked_in,
    )


def _append_cache_rows(old, new, indexes, lengths, *, sliding: bool):
    """Write per-row valid tokens into persistent KV or auxiliary storage."""

    @jax.vmap
    def append(row, tokens, index, length):
        width = row.shape[0]
        if not sliding:
            offsets = jnp.arange(tokens.shape[0], dtype=index.dtype)
            positions = index + offsets
            valid = (offsets < length) & (positions >= 0) & (positions < width)
            return row.at[jnp.where(valid, positions, width)].set(tokens.astype(row.dtype), mode="drop")
        end = index + length
        positions = jnp.maximum(end - width, 0) + jnp.arange(width)
        old_rows = jnp.clip(positions - jnp.maximum(index - width, 0), 0, width - 1)
        new_rows = jnp.clip(positions - index, 0, tokens.shape[0] - 1)
        bcast = (width,) + (1,) * (row.ndim - 1)
        res = jnp.where((positions < index).reshape(bcast), row[old_rows], tokens[new_rows])
        return jnp.where((positions < end).reshape(bcast), res, 0).astype(row.dtype)

    return append(old, new, indexes, lengths)


def _attention_cache_rows(old, new, indexes, lengths):
    """Return the old trailing window concatenated with all current rows for block sliding attention."""
    width = old.shape[1]
    attn_width = width + new.shape[1]

    @jax.vmap
    def rows(row, tokens, index, length):
        first = jnp.maximum(index - width, 0)
        positions = first + jnp.arange(attn_width)
        old_rows = jnp.clip(positions - first, 0, width - 1)
        new_rows = jnp.clip(positions - index, 0, tokens.shape[0] - 1)
        bcast = (attn_width,) + (1,) * (row.ndim - 1)
        res = jnp.where((positions < index).reshape(bcast), row[old_rows], tokens[new_rows])
        return jnp.where((positions < index + length).reshape(bcast), res, 0)

    return rows(old, new, indexes, lengths)


def _append_cache_mask(mask_info, width, indexes, lengths, starts, segment_ids, query_len, *, sliding_window, causal):
    """Align ownership, padding, and sliding windows for both KV and auxiliary states."""
    local = mask_info.kv_len == query_len
    incoming = _recover_pairwise_segment_ids(
        mask_info,
        indexes if local else jnp.zeros_like(indexes),
        segment_ids if local else None,
        sliding=sliding_window is not None,
    )
    aligned = _align_postpadded_mask(
        incoming,
        width,
        indexes,
        lengths,
        query_len,
        sliding=sliding_window is not None,
        cached_segment_ids=segment_ids,
        causal=causal,
    )
    stored_segments = aligned.get_or_compute_segment_ids()[1]
    first = jnp.zeros_like(indexes)
    if sliding_window is not None:
        first = jnp.maximum(indexes + lengths - width, 0)
        if query_len > 1:
            first = jnp.maximum(indexes - width, 0)
            aligned = _align_postpadded_mask(
                incoming,
                width + query_len,
                indexes,
                lengths,
                query_len,
                sliding=True,
                cached_segment_ids=segment_ids,
                first_position=first,
                causal=causal,
            )
    attn = aligned.get_or_compute_attention_mask(dtype=jnp.bool_)
    kv_positions = first[:, None] + jnp.arange(attn.shape[-1], dtype=jnp.int32)[None, :]
    query_positions = indexes[:, None] + jnp.arange(query_len)[None, :]
    attn = attn & (kv_positions >= starts[:, None])[:, None, None, :]
    if sliding_window is not None:
        relative = kv_positions[:, None, :] - query_positions[:, :, None]
        window = (relative > -sliding_window) & (relative <= 0 if causal else relative < sliding_window)
        attn = attn & window[:, None, :, :]
        aligned = aligned.replace(
            sliding_window_baked_in=True, causal_mask_baked_in=causal or aligned.causal_mask_baked_in
        )
    return aligned.replace(attention_mask=attn, q_positions=query_positions, kv_positions=kv_positions), stored_segments


def _append_metadata(indexes, starts, mask_info, query_len, cache_metadata):
    """Resolve write offsets, prompt starts, and valid incoming token lengths."""
    metadata = unwrap_metadata(cache_metadata, "transformer")
    write_index = jnp.asarray(
        indexes if metadata is None or metadata.indexes is None else metadata.indexes, dtype=indexes.dtype
    )
    starts = jnp.asarray(starts if metadata is None or metadata.starts is None else metadata.starts, dtype=indexes.dtype)
    lengths = jnp.full_like(write_index, query_len)
    if metadata is not None and metadata.postpadded:
        valid_keys = jnp.any(mask_info.replace().get_or_compute_attention_mask(dtype=jnp.bool_), axis=(1, 2))
        offsets = jnp.arange(query_len, dtype=jnp.int32)[None, :]
        if valid_keys.shape[-1] != query_len:
            offsets = offsets + write_index[:, None]
        lengths = jnp.sum(
            jnp.take_along_axis(valid_keys, offsets, axis=1, mode="fill", fill_value=False), axis=-1, dtype=indexes.dtype
        )
    return write_index, starts, lengths


@register("dynamic_update_slice")
def _(primitive: Primitive, operand: ImplicitArray, update: tp.Any, *args, **kwargs) -> JAXArray:
    return primitive.bind(operand.materialize(), update, *args)


@register("dynamic_update_slice")
def _(primitive: Primitive, operand: tp.Any, update: ImplicitArray, *args, **kwargs) -> JAXArray:
    return primitive.bind(operand, update.materialize(), *args)


@register("dynamic_update_slice")
def _(primitive: Primitive, operand: ImplicitArray, update: ImplicitArray, *args, **kwargs) -> JAXArray:
    return primitive.bind(operand.materialize(), update.materialize(), *args)


@auto_pytree
class TransformerCacheConfig(BaseCacheConfig):
    """Static configuration for standard dense/sliding-window transformer KV caches."""

    batch_size: int = field(pytree_node=False)
    sequence_length: int = field(pytree_node=False)
    num_hidden_layers: int = field(pytree_node=False)
    pad_token_id: int = field(pytree_node=False)
    num_heads: int | None = field(pytree_node=False)
    head_dim: int | None = field(pytree_node=False)
    key_heads: int | None = field(pytree_node=False)
    value_heads: int | None = field(pytree_node=False)
    key_dim: int | None = field(pytree_node=False)
    value_dim: int | None = field(pytree_node=False)
    sliding_window: int | None = field(pytree_node=False)
    update_causal_mask: bool = field(pytree_node=False)
    create_attention_bias: bool = field(pytree_node=False)
    auxiliary_dim: int | None = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        batch_size: int,
        sequence_length: int,
        num_hidden_layers: int,
        pad_token_id: int = -100,
        num_heads: int | None = None,
        head_dim: int | None = None,
        key_heads: int | None = None,
        value_heads: int | None = None,
        key_dim: int | None = None,
        value_dim: int | None = None,
        update_causal_mask: bool = True,
        create_attention_bias: bool = True,
        sliding_window: int | None = None,
        auxiliary_dim: int | None = None,
    ) -> TransformerCacheConfig:
        """Validate dimensions and construct a :class:`TransformerCacheConfig`."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if auxiliary_dim is not None and auxiliary_dim <= 0:
            raise ValueError("auxiliary_dim must be positive when specified")
        if head_dim is not None:
            key_dim, value_dim = key_dim or head_dim, value_dim or head_dim
        elif key_dim is None or value_dim is None:
            raise ValueError("Either head_dim or both key_dim and value_dim must be specified")
        if num_heads is not None:
            key_heads, value_heads = key_heads or num_heads, value_heads or num_heads
        elif key_heads is None or value_heads is None:
            raise ValueError("Either num_heads or both key_heads and value_heads must be specified")
        return cls(
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_hidden_layers=num_hidden_layers,
            pad_token_id=pad_token_id,
            num_heads=num_heads,
            head_dim=head_dim,
            key_heads=key_heads,
            value_heads=value_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            update_causal_mask=update_causal_mask,
            create_attention_bias=create_attention_bias,
            sliding_window=sliding_window,
            auxiliary_dim=auxiliary_dim,
        )


@auto_pytree(frozen=False)
class TransformerCacheView(BaseCacheView):
    """Single-layer transformer KV-cache view with optional sliding-window and auxiliary indexer state."""

    key: Float[JAXArray, "batch seq_len num_key_heads key_dim"] | ImplicitArray | None
    value: Float[JAXArray, "batch seq_len num_value_heads value_dim"] | ImplicitArray | None
    indexes: Int[JAXArray, "batch"] | ImplicitArray  # noqa: F821
    starts: Int[JAXArray, "batch"] | ImplicitArray  # noqa: F821
    metadata: TransformerCacheConfig
    maximum_sequence_length: int = field(pytree_node=False)
    layer_index: int | None = field(pytree_node=False, default=None)
    masking_details: AttnMaskDetail | None = field(pytree_node=False, default=None)
    kv_sharding_axes: tuple[object | None, ...] = field(
        pytree_node=False, default_factory=lambda: (BATCH, KV_LENGTH, KV_HEAD, KV_HEAD_DIM)
    )
    batch_sharding_axes: tuple[object | None, ...] = field(pytree_node=False, default_factory=lambda: (BATCH,))
    segment_ids: Int[JAXArray, "batch seq_len"] | None = None
    auxiliary_state: Float[JAXArray, "batch seq_len auxiliary_dim"] | None = None

    def _sliding_window(self) -> int | None:
        from easydel.infra.utils import AttnMaskType

        md = self.masking_details
        return md.size if md is not None and md.mask_type == AttnMaskType.SLIDING else None

    @classmethod
    def init(
        cls,
        config: TransformerCacheConfig,
        layer_index: int | None = None,
        *,
        mesh: MeshLike | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        runtime_sharding_resolver: RuntimeShardingResolver | PartitionManager | None = None,
        partition_manager: RuntimeShardingResolver | PartitionManager | None = None,
        quantizer: EasyQuantizer | None = None,
        masking_details: AttnMaskDetail | None = None,
        starts: Int[JAXArray, "batch"] | None = None,  # noqa: F821
    ):
        """Allocate sharded KV, index, segment, and optional auxiliary buffers for one layer."""
        from easydel.infra.utils import AttnMaskType
        from easydel.layers.quantization._quants import EasyQuantizer as EQ

        quantizer = EQ(quantization_config=None) if quantizer is None else quantizer
        mesh = resolve_stage_cache_mesh(mesh)
        resolver = coerce_runtime_sharding_resolver(
            runtime_sharding_resolver if runtime_sharding_resolver is not None else partition_manager, mesh=mesh
        )
        with jax.named_scope("easydel-transformer-cacheview-init"):
            seq_len = (
                min(masking_details.size, config.sequence_length)
                if masking_details is not None
                and masking_details.mask_type == AttnMaskType.SLIDING
                and masking_details.size is not None
                else config.sequence_length
            )
            kshape = (config.batch_size, seq_len, config.key_heads, config.key_dim)
            vshape = (config.batch_size, seq_len, config.value_heads, config.value_dim)
            raw_kv_axes: list[object | None] = [BATCH, KV_LENGTH, KV_HEAD, KV_HEAD_DIM]
            safe_k = sanitize_sharding_axes_for_shape(
                mesh=mesh, runtime_sharding_resolver=resolver, axes=raw_kv_axes, mode=MODE_PREFILL, shape=kshape
            )
            safe_v = sanitize_sharding_axes_for_shape(
                mesh=mesh, runtime_sharding_resolver=resolver, axes=raw_kv_axes, mode=MODE_PREFILL, shape=vshape
            )
            kv_axes = [
                ax if (safe_k[i] is not None and safe_v[i] is not None) else None for i, ax in enumerate(raw_kv_axes)
            ]
            batch_safe = sanitize_sharding_axes_for_shape(
                mesh=mesh,
                runtime_sharding_resolver=resolver,
                axes=[BATCH],
                mode=MODE_PREFILL,
                shape=(config.batch_size,),
            )
            batch_axes: list[object | None] = [BATCH] if batch_safe[0] is not None else [None]

            k_sharding = Ns(mesh, resolver.resolve(axes=kv_axes, mode=MODE_PREFILL, shape=kshape))
            v_sharding = Ns(mesh, resolver.resolve(axes=kv_axes, mode=MODE_PREFILL, shape=vshape))
            i_sharding = Ns(mesh, resolver.resolve(axes=batch_axes, mode=MODE_PREFILL, shape=(config.batch_size,)))
            starts_arr = jnp.zeros((config.batch_size,), dtype=jnp.int32) if starts is None else starts
            starts_arr = apply_logical_sharding(
                starts_arr, axes=batch_axes, mode=MODE_PREFILL, partition_manager=resolver
            )
            return cls(
                key=quantizer(jnp.zeros(shape=kshape, dtype=dtype, device=k_sharding)),
                value=quantizer(jnp.zeros(shape=vshape, dtype=dtype, device=v_sharding)),
                indexes=jnp.zeros((config.batch_size,), dtype=jnp.int32, device=i_sharding),
                starts=starts_arr,
                metadata=config,
                layer_index=layer_index,
                masking_details=masking_details,
                maximum_sequence_length=config.sequence_length,
                kv_sharding_axes=tuple(kv_axes),
                batch_sharding_axes=tuple(batch_axes),
                segment_ids=apply_logical_sharding(
                    jnp.full(kshape[:2], -1, dtype=jnp.int32),
                    axes=kv_axes[:2],
                    mode=MODE_PREFILL,
                    partition_manager=resolver,
                ),
                auxiliary_state=None
                if config.auxiliary_dim is None
                else apply_logical_sharding(
                    jnp.zeros((*kshape[:2], config.auxiliary_dim), dtype=jnp.float32),
                    axes=(*kv_axes[:2], None),
                    mode=MODE_PREFILL,
                    partition_manager=resolver,
                ),
            )

    def reset(self) -> TransformerCacheView:
        """Zero KV, position, and auxiliary buffers and mark segment IDs invalid (-1)."""
        return zero_fields(
            self, ("key", "value", "indexes", "starts", "auxiliary_state"), neg_one_names=("segment_ids",)
        )

    def read_auxiliary(self) -> JAXArray | None:
        """Return the fixed-capacity auxiliary state tensor, or ``None`` if not allocated."""
        return self.auxiliary_state

    def update_auxiliary(
        self,
        new_states: JAXArray,
        mask_info: MaskInfo,
        cache_metadata: TransformerMetadata | OperationsMetadata | HybridMetadata | None = None,
        *,
        causal: bool = True,
        mode: common_types.RUNTIME_MODE_TYPES = MODE_PREFILL,
        runtime_sharding_resolver: RuntimeShardingResolver | PartitionManager | None = None,
        partition_manager: RuntimeShardingResolver | PartitionManager | None = None,
    ) -> tuple[JAXArray, MaskInfo, TransformerCacheView]:
        """Append indexer features before the matching KV append without advancing KV cursors."""
        old = self.auxiliary_state
        if old is None:
            raise ValueError("Request auxiliary_dim in TransformerCacheConfig before decoding")
        if new_states.ndim != 3 or new_states.shape[0] != old.shape[0] or new_states.shape[2] != old.shape[2]:
            raise ValueError("new_states must have shape [cache batch, query_len, auxiliary_dim]")
        if self.key is None or old.shape[:2] != self.key.shape[:2]:
            raise ValueError("auxiliary storage must have the same batch and capacity as KV")
        indexes, starts, lengths = _append_metadata(
            self.indexes, self.starts, mask_info, new_states.shape[1], cache_metadata
        )
        sliding_window = self._sliding_window()
        stored = _append_cache_rows(old, new_states, indexes, lengths, sliding=sliding_window is not None)
        attention = (
            _attention_cache_rows(old, new_states, indexes, lengths)
            if sliding_window is not None and new_states.shape[1] > 1
            else stored
        )
        aligned_mask, _ = _append_cache_mask(
            mask_info,
            old.shape[1],
            indexes,
            lengths,
            starts,
            self.segment_ids,
            new_states.shape[1],
            sliding_window=sliding_window,
            causal=causal,
        )
        resolver = coerce_runtime_sharding_resolver(
            runtime_sharding_resolver if runtime_sharding_resolver is not None else partition_manager
        )
        axes = (*self.kv_sharding_axes[:2], None)
        return (
            apply_logical_sharding(attention, axes=axes, mode=mode, partition_manager=resolver),
            aligned_mask,
            self.replace(
                auxiliary_state=apply_logical_sharding(stored, axes=axes, mode=mode, partition_manager=resolver)
            ),
        )

    @jax.named_scope("easydel-transformer-cacheview-concatenate-to-cache")
    def concatenate_to_cache(
        self,
        query: Float[JAXArray, "batch query_len num_heads head_dim"],
        key: Float[JAXArray, "batch query_len num_key_heads key_dim"],
        value: Float[JAXArray, "batch query_len num_value_heads value_dim"],
        mode: common_types.RUNTIME_MODE_TYPES,
        quantizer: EasyQuantizer,
        cache_metadata: TransformerMetadata | OperationsMetadata | HybridMetadata | None,
        mask_info: MaskInfo,
        runtime_sharding_resolver: RuntimeShardingResolver | PartitionManager | None = None,
        partition_manager: RuntimeShardingResolver | PartitionManager | None = None,
        causal: bool = True,
    ) -> tuple[
        Float[JAXArray, "batch seq_len num_key_heads key_dim"],
        Float[JAXArray, "batch seq_len num_value_heads value_dim"],
        MaskInfo,
        TransformerCacheView,
        AttnMaskDetail | None,
    ]:
        """Functionally insert new K/V tokens, align masks/segments, and advance position cursors."""
        runtime_dtype = query.dtype
        q_len = query.shape[1]
        write_index, starts, new_lengths = _append_metadata(self.indexes, self.starts, mask_info, q_len, cache_metadata)
        resolver = coerce_runtime_sharding_resolver(
            runtime_sharding_resolver if runtime_sharding_resolver is not None else partition_manager
        )
        statics = dict(mode=mode, partition_manager=resolver)
        kv_axes = getattr(self, "kv_sharding_axes", (BATCH, KV_LENGTH, KV_HEAD, KV_HEAD_DIM))
        batch_axes = getattr(self, "batch_sharding_axes", (BATCH,))

        def _kv_shard(x):
            return tp.cast(JAXArray, apply_logical_sharding(x, axes=kv_axes, **statics))

        sliding_window = self._sliding_window()
        old_k, old_v = _maybe_materialize(self.key), _maybe_materialize(self.value)
        k_upd = _append_cache_rows(old_k, key, write_index, new_lengths, sliding=sliding_window is not None)
        v_upd = _append_cache_rows(old_v, value, write_index, new_lengths, sliding=sliding_window is not None)
        mask_info, seg_upd = _append_cache_mask(
            mask_info,
            self.key.shape[1],
            write_index,
            new_lengths,
            starts,
            self.segment_ids,
            q_len,
            sliding_window=sliding_window,
            causal=causal,
        )
        attn_k, attn_v = (
            (
                _attention_cache_rows(old_k, key, write_index, new_lengths),
                _attention_cache_rows(old_v, value, write_index, new_lengths),
            )
            if sliding_window is not None and q_len > 1
            else (k_upd, v_upd)
        )
        return (
            _kv_shard(attn_k).astype(runtime_dtype),
            _kv_shard(attn_v).astype(runtime_dtype),
            mask_info,
            self.replace(
                key=quantizer(_kv_shard(k_upd)),
                value=quantizer(_kv_shard(v_upd)),
                indexes=apply_logical_sharding(write_index + new_lengths, axes=batch_axes, **statics),
                starts=apply_logical_sharding(starts, axes=batch_axes, **statics),
                segment_ids=apply_logical_sharding(seg_upd, axes=self.kv_sharding_axes[:2], **statics),
            ),
            self.masking_details,
        )

    def __repr__(self):
        k = getattr(self.key, "shape", self.key)
        v = getattr(self.value, "shape", self.value)
        return f"{self.__class__.__name__}(key={k}, value={v}, layer_index={self.layer_index})"

    @property
    def is_empty(self) -> bool:
        return self.key is None

    __str__ = __repr__


@auto_pytree
class TransformerCache(BaseCache):
    """Multi-layer transformer KV-cache container."""

    views: list[TransformerCacheView | None]

    @classmethod
    def init_cache(
        cls,
        mesh: MeshLike,
        config: TransformerCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver | PartitionManager | None = None,
        partition_manager: RuntimeShardingResolver | PartitionManager | None = None,
        dtype: jnp.dtype | None = None,
        starts: Int[JAXArray, "batch"] | None = None,  # noqa: F821
        quantizer: EasyQuantizer | None = None,
        mask_type_details: dict[int, AttnMaskDetail] | None = None,
    ):
        """Initialize views for every transformer layer."""
        from easydel.layers.quantization._quants import EasyQuantizer

        quantizer = quantizer or EasyQuantizer(quantization_config=None)
        dtype = jnp.bfloat16 if dtype is None else dtype
        resolver = coerce_runtime_sharding_resolver(
            runtime_sharding_resolver if runtime_sharding_resolver is not None else partition_manager, mesh=mesh
        )
        with mesh:
            return cls(
                views=[
                    TransformerCacheView.init(
                        config=config,
                        layer_index=i,
                        mesh=mesh,
                        dtype=dtype,
                        starts=starts,
                        quantizer=quantizer,
                        masking_details=mask_type_details.get(i) if mask_type_details is not None else None,
                        runtime_sharding_resolver=resolver,
                    )
                    for i in range(config.num_hidden_layers)
                ]
            )


@auto_pytree
class TransformerMetadata(BaseRunTimeMetadata):
    """Runtime metadata for transformer KV-cache updates."""

    postpadded: bool = field(pytree_node=False, default=False)
    starts: Int[JAXArray, "batch"] | None = None  # noqa: F821
    indexes: Int[JAXArray, "batch"] | None = None  # noqa: F821
