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

"""QSA (Qwen Sparse Attention) and PLE (Per-Layer Embedding) cache views and helpers."""

from __future__ import annotations

import dataclasses as _dc
import typing as tp

from eformer.pytree import auto_pytree
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import with_sharding_constraint
from spectrax.common_types import EMPTY, MODE_PREFILL

from easydel.axis import ATTN_DP
from easydel.infra.sharding import resolve_stage_cache_mesh

from .._abstracts import zero_fields
from ..hybrid import HybridCache, HybridCacheConfig, HybridCacheView
from ..ragged_page import RaggedPagesCacheConfig, RaggedPagesCacheView, RaggedPagesMetadata
from ..recurrent import RecurrentCacheConfig, RecurrentCacheView
from ..transformer import TransformerCacheConfig, TransformerCacheView
from ..unified_attention import UnifiedAttentionCacheView

DEFAULT_QSA_FULL_LAYER_TYPES: tuple[str, ...] = ("qwen_sparse_attention", "indexed_attention")
_QSA_DENSE_FIELDS = (
    "indexer_key",
    "indexer_visible",
    "mrope_positions",
    "indexer_block_keys",
    "indexer_blocks_complete",
)
_QSA_PAGED_FIELDS = ("kv_pages", "indexer_key_pages", "mrope_position_pages", "indexer_block_pages")


def _resolve_ple_sharding(
    conv_state: Array | None,
    config: tp.Any,
    partition_specs: PartitionSpec | NamedSharding | None,
    ndim: int,
) -> PartitionSpec | NamedSharding:
    conv_sharding = getattr(conv_state, "sharding", None)
    mesh = conv_sharding.mesh if isinstance(conv_sharding, NamedSharding) else None
    if isinstance(partition_specs, NamedSharding):
        mesh = partition_specs.mesh
        batch_axis = partition_specs.spec[0] if len(partition_specs.spec) else None
    elif isinstance(partition_specs, PartitionSpec):
        batch_axis = partition_specs[0] if len(partition_specs) else None
    elif isinstance(conv_sharding, NamedSharding):
        batch_axis = conv_sharding.spec[0] if len(conv_sharding.spec) else None
    else:
        paxis = getattr(config, "partition_axis", None)
        batch_axis = paxis.batch_axis if paxis is not None else None
    spec = PartitionSpec(batch_axis, *([None] * (ndim - 1)))
    return NamedSharding(mesh, spec) if mesh is not None else spec


def _allocate_ple_buffers(
    config: tp.Any,
    conv_state: Array | None,
    *,
    with_ple: bool = False,
    ple_conv_dim: int = 0,
    ple_conv_state_len: int = 0,
    ple_context_len: int = 0,
    partition_specs: PartitionSpec | NamedSharding | None = None,
) -> tuple[Array | None, Array | None, Array | None]:
    with_ple = with_ple or bool(getattr(config, "ple_enabled", False) or getattr(config, "qwen4_with_ple", False))
    if not with_ple:
        return None, None, None
    ple_conv_dim = ple_conv_dim or int(getattr(config, "ple_conv_dim", 0) or getattr(config, "qwen4_ple_conv_dim", 0))
    ple_conv_state_len = ple_conv_state_len or int(
        getattr(config, "ple_conv_state_len", 0) or getattr(config, "qwen4_ple_conv_state_len", 0)
    )
    ple_context_len = ple_context_len or int(
        getattr(config, "ple_context_len", 0) or getattr(config, "qwen4_ple_context_len", 0)
    )
    conv_sharding = _resolve_ple_sharding(conv_state, config, partition_specs, ndim=3)
    ctx_sharding = _resolve_ple_sharding(conv_state, config, partition_specs, ndim=2)
    return (
        tp.cast(
            Array,
            with_sharding_constraint(
                arr=jnp.zeros((config.batch_size, ple_conv_dim, ple_conv_state_len), dtype=jnp.float32),
                sharding=conv_sharding,
            ),
        ),
        tp.cast(
            Array,
            with_sharding_constraint(
                arr=jnp.zeros((config.batch_size, ple_context_len), dtype=jnp.int32), sharding=ctx_sharding
            ),
        ),
        tp.cast(
            Array,
            with_sharding_constraint(
                arr=jnp.full((config.batch_size, ple_context_len), -1, dtype=jnp.int32), sharding=ctx_sharding
            ),
        ),
    )


def _resolve_qsa_enabled(text_config: tp.Any) -> bool:
    if (qsa := getattr(text_config, "qsa_enabled", None)) is not None:
        return bool(qsa)
    return getattr(text_config, "indexer_n_heads", None) is not None


def _resolve_ple_indices_0based(text_config: tp.Any) -> dict[int, int]:
    if (ple_indices := getattr(text_config, "ple_layer_indices_0based", None)) is not None:
        return dict(ple_indices)
    return {int(layer_id) - 1: idx for idx, layer_id in enumerate(getattr(text_config, "ple_layer_ids", None) or ())}


@auto_pytree
class QSACacheView(TransformerCacheView):
    """Dense KV cache view extended with raw QSA indexer keys, visibility, mRoPE history, and block keys."""

    indexer_key: Float[Array, "batch seq idx_dim"] | None = None
    indexer_visible: Bool[Array, "batch seq"] | None = None
    mrope_positions: Int[Array, "batch 3 seq"] | None = None
    indexer_block_keys: Float[Array, "batch blocks idx_dim"] | None = None
    indexer_blocks_complete: Bool[Array, "batch blocks"] | None = None

    def reset(self) -> QSACacheView:
        return zero_fields(super().reset(), _QSA_DENSE_FIELDS)

    @classmethod
    def init(
        cls,
        config: TransformerCacheConfig,
        indexer_head_dim: int,
        layer_index: int | None = None,
        *,
        indexer_max_blocks: int = 0,
        dtype: jnp.dtype = jnp.bfloat16,
        **view_kwargs,
    ) -> QSACacheView:
        """Allocate KV buffers alongside QSA indexer sidecars."""
        base = TransformerCacheView.init(config, layer_index=layer_index, dtype=dtype, **view_kwargs)
        fields = {f.name: getattr(base, f.name) for f in _dc.fields(TransformerCacheView)}
        batch, seq, max_blocks = config.batch_size, config.sequence_length, max(int(indexer_max_blocks), 1)
        sidecar_2d = sidecar_3d = None
        if isinstance(base_sharding := getattr(base.indexes, "sharding", None), NamedSharding):
            batch_axis = base_sharding.spec[0] if len(base_sharding.spec) else None
            sidecar_2d = NamedSharding(base_sharding.mesh, PartitionSpec(batch_axis, None))
            sidecar_3d = NamedSharding(base_sharding.mesh, PartitionSpec(batch_axis, None, None))
        return cls(
            **fields,
            indexer_key=jnp.zeros((batch, seq, indexer_head_dim), dtype=dtype, device=sidecar_3d),
            indexer_visible=jnp.zeros((batch, seq), jnp.bool_, device=sidecar_2d),
            mrope_positions=jnp.zeros((batch, 3, seq), jnp.int32, device=sidecar_3d),
            indexer_block_keys=jnp.zeros((batch, max_blocks, indexer_head_dim), dtype=dtype, device=sidecar_3d),
            indexer_blocks_complete=jnp.zeros((batch, max_blocks), jnp.bool_, device=sidecar_2d),
        )


@auto_pytree
class PagedQSACacheView(RaggedPagesCacheView):
    """Paged KV view carrying physical-page-aligned QSA indexer and mRoPE history sidecars."""

    indexer_key_pages: Float[Array, "num_pages page_size index_dim"] | None = None
    mrope_position_pages: Int[Array, "num_pages page_size 3"] | None = None
    indexer_block_pages: Float[Array, "num_pages blocks_per_page index_dim"] | None = None

    @classmethod
    def extra_replicated_page_bytes_per_layer(
        cls,
        text_config: tp.Any,
        *,
        page_size: int,
        kvdtype: jnp.dtype,
        is_tpu: bool = False,
    ) -> int:
        """Return per-chip physical bytes/page for QSA's TP-replicated sidecar page arrays."""
        index_dim = int(
            getattr(text_config, "indexer_head_dim", 0)
            or getattr(text_config, "qsa_indexer_head_dim", 0)
            or getattr(text_config, "qwen4_indexer_head_dim", 0)
            or 0
        )
        if index_dim <= 0 or page_size <= 0:
            return 0
        compress_ratio = max(
            1,
            int(
                getattr(text_config, "indexer_compress_ratio", 0)
                or getattr(text_config, "qsa_indexer_compress_ratio", 0)
                or getattr(text_config, "qwen4_indexer_compress_ratio", 0)
                or 1
            ),
        )
        blocks_per_page = max(1, int(page_size) // compress_ratio)

        def _tile(d0: int, d1: int, elem_bytes: int) -> int:
            if is_tpu:
                d0, d1 = ((d0 + 7) // 8) * 8, ((d1 + 127) // 128) * 128
            return d0 * d1 * elem_bytes

        return (
            _tile(int(page_size), index_dim, jnp.dtype(kvdtype).itemsize)
            + _tile(int(page_size), 3, 4)
            + _tile(blocks_per_page, index_dim, 4)
        )

    @classmethod
    def init(
        cls,
        config: RaggedPagesCacheConfig,
        layer_index: int | None = None,
        *,
        mesh=None,
        runtime_sharding_resolver=None,
        quantizer=None,
    ) -> PagedQSACacheView:
        """Allocate paged KV storage alongside page-aligned QSA indexer sidecars."""
        base = RaggedPagesCacheView.init(
            config,
            layer_index=layer_index,
            mesh=mesh,
            runtime_sharding_resolver=runtime_sharding_resolver,
            quantizer=quantizer,
        )
        fields = {f.name: getattr(base, f.name) for f in _dc.fields(RaggedPagesCacheView)}
        index_dim = int(getattr(config, "qsa_indexer_head_dim", 0) or getattr(config, "qwen4_indexer_head_dim", 0))
        if index_dim <= 0:
            raise ValueError("Paged QSA cache config is missing qsa_indexer_head_dim / qwen4_indexer_head_dim")
        compress_ratio = int(
            getattr(config, "qsa_indexer_compress_ratio", 0) or getattr(config, "qwen4_indexer_compress_ratio", 0) or 1
        )
        if config.page_size < compress_ratio or config.page_size % compress_ratio != 0:
            raise ValueError(
                f"PagedQSACacheView requires page_size ({config.page_size}) >= compress_ratio ({compress_ratio}) "
                "and divisible by compress_ratio."
            )
        key_dtype = getattr(config, "kvdtype", None) or getattr(base.kv_pages, "dtype", None) or jnp.bfloat16

        sidecar_sharding = None
        if isinstance(base_sharding := getattr(base.kv_pages, "sharding", None), NamedSharding):
            page_axis = base_sharding.spec[0] if len(base_sharding.spec) else None
            sidecar_sharding = NamedSharding(base_sharding.mesh, PartitionSpec(page_axis, None, None))
        elif (stage_mesh := resolve_stage_cache_mesh(mesh)) is not None:
            resolver = getattr(base, "runtime_sharding_resolver", None)
            spec = (
                resolver.resolve([ATTN_DP, EMPTY, EMPTY], mode=MODE_PREFILL)
                if getattr(config, "data_parallel_size", 1) > 1 and resolver is not None
                else PartitionSpec(None, None, None)
            )
            sidecar_sharding = NamedSharding(stage_mesh, spec)

        return cls(
            **fields,
            indexer_key_pages=jnp.zeros(
                (config.num_pages, config.page_size, index_dim), dtype=key_dtype, device=sidecar_sharding
            ),
            mrope_position_pages=jnp.zeros(
                (config.num_pages, config.page_size, 3), dtype=jnp.int32, device=sidecar_sharding
            ),
            indexer_block_pages=jnp.zeros(
                (config.num_pages, max(1, config.page_size // compress_ratio), index_dim),
                dtype=jnp.float32,
                device=sidecar_sharding,
            ),
        )

    def reset(self) -> PagedQSACacheView:
        return zero_fields(self, _QSA_PAGED_FIELDS)


def paged_qsa_token_map(
    cache_metadata: RaggedPagesMetadata,
    total_tokens: int,
    num_pages: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Map packed current tokens to ``(row, logical, physical_page, page_offset, valid)``."""
    from easydel.layers.compressed_window import packed_row_of_token

    if cache_metadata.query_start_loc.ndim > 1:
        raise NotImplementedError(
            "Rank-major SPMD DP (query_start_loc.ndim > 1) is not yet supported for paged QSA caches."
        )
    qsl = cache_metadata.query_start_loc.astype(jnp.int32).reshape(-1)
    num_rows = qsl.shape[0] - 1
    token_idx = jnp.arange(total_tokens, dtype=jnp.int32)
    row = packed_row_of_token(qsl, token_idx)
    live_rows = jnp.clip(cache_metadata.num_seqs.reshape(-1)[0].astype(jnp.int32), 0, num_rows)
    valid = token_idx < jnp.take(qsl, live_rows)
    old_len = cache_metadata.context_lens.astype(jnp.int32)[:num_rows] - (qsl[1:] - qsl[:-1])
    logical = jnp.take(old_len, row) + token_idx - jnp.take(qsl, row)
    page_size = int(cache_metadata.page_size)
    tables = cache_metadata.pages_tables.reshape(num_rows, -1)
    physical_page = jnp.where(valid, tables[row, jnp.clip(logical // page_size, 0, tables.shape[1] - 1)], num_pages)
    return row, logical, physical_page, logical % page_size, valid


@auto_pytree
class PLELinearCacheView(HybridCacheView):
    """Hybrid linear-attention view extended with dilated PLE conv and n-gram token/segment context."""

    ple_conv_state: Float[Array, "batch channels state_len"] | None = None
    ple_token_context: Int[Array, "batch ctx"] | None = None
    ple_segment_context: Int[Array, "batch ctx"] | None = None

    def reset(self) -> PLELinearCacheView:
        return zero_fields(
            super().reset(), ("ple_conv_state", "ple_token_context"), neg_one_names=("ple_segment_context",)
        )

    @classmethod
    def init(
        cls,
        config: HybridCacheConfig,
        layer_index: int | None = None,
        *,
        with_ple: bool = False,
        ple_conv_dim: int = 0,
        ple_conv_state_len: int = 0,
        ple_context_len: int = 0,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs: PartitionSpec | NamedSharding | None = None,
    ) -> PLELinearCacheView:
        view = HybridCacheView.init(config, layer_index, dtype=dtype, partition_specs=partition_specs)
        fields = {f.name: getattr(view, f.name) for f in _dc.fields(HybridCacheView)}
        ple_conv, ple_tok, ple_seg = _allocate_ple_buffers(
            config,
            view.conv_state,
            with_ple=with_ple,
            ple_conv_dim=ple_conv_dim,
            ple_conv_state_len=ple_conv_state_len,
            ple_context_len=ple_context_len,
            partition_specs=partition_specs,
        )
        return cls(**fields, ple_conv_state=ple_conv, ple_token_context=ple_tok, ple_segment_context=ple_seg)


@auto_pytree
class PLEOperationsLinearView(RecurrentCacheView):
    """eSurge recurrent cache view carrying PLE continuation state across continuous-batching slots."""

    ple_conv_state: Float[Array, "batch channels state_len"] | None = None
    ple_token_context: Int[Array, "batch ctx"] | None = None
    ple_segment_context: Int[Array, "batch ctx"] | None = None

    def reset(self) -> PLEOperationsLinearView:
        return zero_fields(
            self,
            ("conv_state", "recurrent_state", "positions", "seqlen_offset", "ple_conv_state", "ple_token_context"),
            neg_one_names=("ple_segment_context",),
        )

    @classmethod
    def init(
        cls,
        config: RecurrentCacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs: PartitionSpec | NamedSharding | None = None,
    ) -> PLEOperationsLinearView:
        view = RecurrentCacheView.init(config, layer_index, dtype=dtype, partition_specs=partition_specs)
        fields = {f.name: getattr(view, f.name) for f in _dc.fields(RecurrentCacheView)}
        ple_conv, ple_tok, ple_seg = _allocate_ple_buffers(config, view.conv_state, partition_specs=partition_specs)
        return cls(**fields, ple_conv_state=ple_conv, ple_token_context=ple_tok, ple_segment_context=ple_seg)


class QSAHybridCache(HybridCache):
    """Heterogeneous per-layer cache combining :class:`QSACacheView` and :class:`PLELinearCacheView`."""

    @classmethod
    def init_cache(
        cls,
        *,
        transformer_config: TransformerCacheConfig,
        hybrid_config: HybridCacheConfig,
        qsa_layers: tuple[int, ...],
        indexer_head_dim: int,
        indexer_max_blocks: int = 0,
        ple_layers: tuple[int, ...],
        ple_conv_dim: int,
        ple_conv_state_len: int,
        ple_context_len: int,
        dtype: jnp.dtype = jnp.bfloat16,
        recurrent_dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | NamedSharding | None = None,
        **view_kwargs,
    ) -> QSAHybridCache:
        return cls(
            views=[
                QSACacheView.init(
                    transformer_config,
                    indexer_head_dim,
                    layer_index=i,
                    indexer_max_blocks=indexer_max_blocks,
                    dtype=dtype,
                    **view_kwargs,
                )
                if i in qsa_layers
                else PLELinearCacheView.init(
                    hybrid_config,
                    layer_index=i,
                    with_ple=i in ple_layers,
                    ple_conv_dim=ple_conv_dim,
                    ple_conv_state_len=ple_conv_state_len,
                    ple_context_len=ple_context_len,
                    dtype=recurrent_dtype or dtype,
                    partition_specs=partition_specs,
                )
                for i in range(transformer_config.num_hidden_layers)
            ]
        )


def adapt_qsa_ple_operations_cache_views(
    text_config: tp.Any,
    views: dict[int, tp.Any],
    *,
    full_layer_types: tp.Collection[str] = DEFAULT_QSA_FULL_LAYER_TYPES,
) -> dict[int, tp.Any]:
    """Switch operation-selected view classes to :class:`PagedQSACacheView` and :class:`PLEOperationsLinearView`."""
    qsa_enabled = _resolve_qsa_enabled(text_config)
    ple_indices = _resolve_ple_indices_0based(text_config)
    for idx, layer_type in enumerate(text_config.layer_types):
        view = views.get(idx)
        if qsa_enabled and layer_type in full_layer_types and isinstance(view, type):
            if issubclass(view, RaggedPagesCacheView):
                views[idx] = PagedQSACacheView
                continue
            if issubclass(view, UnifiedAttentionCacheView):
                raise NotImplementedError(
                    "QSA serving currently requires ragged-page attention; "
                    "unified/GPU paged caches do not preserve QSA indexer history"
                )
        if idx in ple_indices:
            views[idx] = PLEOperationsLinearView
    return views


def attach_qsa_ple_operations_cache_configs(
    text_config: tp.Any,
    configs: tp.Sequence[tp.Any] | tp.Mapping[int, tp.Any],
    *,
    full_layer_types: tp.Collection[str] = DEFAULT_QSA_FULL_LAYER_TYPES,
) -> tp.Sequence[tp.Any] | tp.Mapping[int, tp.Any]:
    """Attach QSA and PLE allocation attributes (and legacy ``qwen4_*`` aliases) to operation cache configs."""
    qsa_enabled = _resolve_qsa_enabled(text_config)
    ple_indices = _resolve_ple_indices_0based(text_config)
    is_mapping = isinstance(configs, tp.Mapping)
    for idx, layer_type in enumerate(text_config.layer_types):
        cfg = configs.get(idx) if is_mapping else (configs[idx] if idx < len(configs) else None)
        if cfg is None:
            continue
        if qsa_enabled and layer_type in full_layer_types:
            for prefix in ("qsa_", "qwen4_"):
                object.__setattr__(cfg, f"{prefix}indexer_head_dim", text_config.indexer_head_dim)
                object.__setattr__(cfg, f"{prefix}indexer_compress_ratio", text_config.indexer_compress_ratio)
        if idx in ple_indices:
            ple_conv_dim = text_config.hidden_size * text_config.hc_count
            ple_conv_state_len = (text_config.ple_conv_kernel_size - 1) * text_config.ngram_size
            ple_context_len = text_config.ngram_size - 1
            object.__setattr__(cfg, "ple_enabled", True)
            object.__setattr__(cfg, "qwen4_with_ple", True)
            for prefix in ("", "qwen4_"):
                object.__setattr__(cfg, f"{prefix}ple_conv_dim", ple_conv_dim)
                object.__setattr__(cfg, f"{prefix}ple_conv_state_len", ple_conv_state_len)
                object.__setattr__(cfg, f"{prefix}ple_context_len", ple_context_len)
    return configs


__all__ = (
    "DEFAULT_QSA_FULL_LAYER_TYPES",
    "PLELinearCacheView",
    "PLEOperationsLinearView",
    "PagedQSACacheView",
    "QSACacheView",
    "QSAHybridCache",
    "adapt_qsa_ple_operations_cache_views",
    "attach_qsa_ple_operations_cache_configs",
    "paged_qsa_token_map",
)
