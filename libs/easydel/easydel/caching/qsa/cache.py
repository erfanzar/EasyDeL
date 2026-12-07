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

"""QSA (Qwen Sparse Attention) and PLE (Per-Layer Embedding) cache views and helpers.

Provides shared cache views for hybrid GatedDeltaNet + QSA models (such as
``qwen4_exp`` and ``qwen4_moe``):

- :class:`QSACacheView`: Dense KV cache view extended with raw indexer keys,
  padding visibility, mRoPE position history, and compressed block keys.
- :class:`PagedQSACacheView`: Physical-page-aligned paged KV view carrying QSA
  indexer sidecars on the same page table as ``kv_pages``.
- :class:`PLELinearCacheView`: Hybrid linear-attention view extended with
  dilated PLE convolution state and trailing n-gram token/segment context.
- :class:`PLEOperationsLinearView`: eSurge recurrent cache view carrying PLE
  continuation state across continuous-batching slot operations.
- :class:`QSAHybridCache`: Heterogeneous per-layer cache combining QSA and
  PLE-capable linear views.
"""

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

from ..hybrid import HybridCache, HybridCacheConfig, HybridCacheView
from ..ragged_page import RaggedPagesCacheConfig, RaggedPagesCacheView, RaggedPagesMetadata
from ..recurrent import RecurrentCacheConfig, RecurrentCacheView
from ..transformer import TransformerCacheConfig, TransformerCacheView
from ..unified_attention import UnifiedAttentionCacheView

DEFAULT_QSA_FULL_LAYER_TYPES: tuple[str, ...] = ("qwen_sparse_attention", "indexed_attention")


def _resolve_ple_sharding(
    conv_state: Array | None,
    config: tp.Any,
    partition_specs: PartitionSpec | NamedSharding | None,
    ndim: int,
) -> PartitionSpec | NamedSharding:
    """Resolve batch-axis sharding for a PLE sidecar buffer of rank ``ndim``.

    Honors explicit ``partition_specs`` when provided, otherwise matches the
    batch-axis sharding (and mesh) of ``conv_state`` when ``conv_state`` carries
    a :class:`NamedSharding`, falling back to ``config.partition_axis.batch_axis``.
    """
    conv_sharding = getattr(conv_state, "sharding", None)
    conv_mesh = conv_sharding.mesh if isinstance(conv_sharding, NamedSharding) else None

    mesh = conv_mesh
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
    if mesh is not None:
        return NamedSharding(mesh, spec)
    return spec


def _allocate_ple_buffers(
    config: tp.Any,
    conv_state: Array | None,
    *,
    with_ple: bool,
    ple_conv_dim: int,
    ple_conv_state_len: int,
    ple_context_len: int,
    partition_specs: PartitionSpec | NamedSharding | None,
) -> tuple[Array | None, Array | None, Array | None]:
    """Allocate and shard PLE continuation buffers when ``with_ple`` is enabled."""
    if not with_ple:
        return None, None, None

    conv_sharding = _resolve_ple_sharding(conv_state, config, partition_specs, ndim=3)
    ctx_sharding = _resolve_ple_sharding(conv_state, config, partition_specs, ndim=2)

    ple_conv_state = tp.cast(
        Array,
        with_sharding_constraint(
            arr=jnp.zeros((config.batch_size, ple_conv_dim, ple_conv_state_len), dtype=jnp.float32),
            sharding=conv_sharding,
        ),
    )
    ple_token_context = tp.cast(
        Array,
        with_sharding_constraint(
            arr=jnp.zeros((config.batch_size, ple_context_len), dtype=jnp.int32),
            sharding=ctx_sharding,
        ),
    )
    ple_segment_context = tp.cast(
        Array,
        with_sharding_constraint(
            arr=jnp.full((config.batch_size, ple_context_len), -1, dtype=jnp.int32),
            sharding=ctx_sharding,
        ),
    )
    return ple_conv_state, ple_token_context, ple_segment_context


def _resolve_qsa_enabled(text_config: tp.Any) -> bool:
    """Return whether ``text_config`` enables QSA block top-k indexing."""
    qsa_enabled = getattr(text_config, "qsa_enabled", None)
    if qsa_enabled is not None:
        return bool(qsa_enabled)
    return getattr(text_config, "indexer_n_heads", None) is not None


def _resolve_ple_indices_0based(text_config: tp.Any) -> dict[int, int]:
    """Return the 0-based decoder layer index mapping for PLE layers."""
    ple_indices = getattr(text_config, "ple_layer_indices_0based", None)
    if ple_indices is not None:
        return dict(ple_indices)
    ple_ids = getattr(text_config, "ple_layer_ids", None) or ()
    return {int(layer_id) - 1: idx for idx, layer_id in enumerate(ple_ids)}


@auto_pytree
class QSACacheView(TransformerCacheView):
    """KV cache view for QSA layers, extended with indexer state.

    Attributes:
        indexer_key: Raw (unnormed, unroped) indexer keys ``[B, S, idx_dim]``;
            compression happens at selection time, so the cache holds the
            per-token keys verbatim.
        indexer_visible: Padding-visibility history ``[B, S]``.
        mrope_positions: mRoPE position history ``[B, 3, S]`` (block keys are
            roped at block-start positions during selection, which needs the
            full history for vision-containing prefixes).
        indexer_block_keys: Cached compressed block keys ``[B, blocks, idx_dim]``.
        indexer_blocks_complete: Boolean flags for completed blocks ``[B, blocks]``.
    """

    indexer_key: Float[Array, "batch seq idx_dim"] | None = None
    indexer_visible: Bool[Array, "batch seq"] | None = None
    mrope_positions: Int[Array, "batch 3 seq"] | None = None
    indexer_block_keys: Float[Array, "batch blocks idx_dim"] | None = None
    indexer_blocks_complete: Bool[Array, "batch blocks"] | None = None

    def reset(self) -> QSACacheView:
        """Clear KV and every QSA sidecar when reusing the cache."""
        view = super().reset()
        return view.replace(
            **{
                name: None if getattr(self, name) is None else jnp.zeros_like(getattr(self, name))
                for name in (
                    "indexer_key",
                    "indexer_visible",
                    "mrope_positions",
                    "indexer_block_keys",
                    "indexer_blocks_complete",
                )
            }
        )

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
        """Allocate the KV cache plus the QSA indexer sidecar buffers.

        Args:
            config: Standard transformer cache configuration.
            indexer_head_dim: Width of each indexer key vector.
            layer_index: Decoder layer index.
            indexer_max_blocks: Maximum number of compressed indexer blocks to preallocate.
            dtype: Storage dtype for KV and indexer key tensors.
            **view_kwargs: Forwarded to :meth:`TransformerCacheView.init`.

        Returns:
            Initialized :class:`QSACacheView`.
        """
        base = TransformerCacheView.init(config, layer_index=layer_index, dtype=dtype, **view_kwargs)
        fields = {f.name: getattr(base, f.name) for f in _dc.fields(TransformerCacheView)}
        batch, seq = config.batch_size, config.sequence_length
        max_blocks = max(int(indexer_max_blocks), 1)

        base_sharding = getattr(base.indexes, "sharding", None)
        sidecar_2d = None
        sidecar_3d = None
        if isinstance(base_sharding, NamedSharding):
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
    """Paged KV view with physical-page-aligned raw QSA indexer history.

    Attributes:
        indexer_key_pages: Raw per-token indexer keys ``[num_pages, page_size, index_dim]``.
        mrope_position_pages: Per-token 3D mRoPE positions ``[num_pages, page_size, 3]``.
        indexer_block_pages: Completed compressed block keys
            ``[num_pages, page_size // compress_ratio, index_dim]`` in float32.
    """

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
        """Return per-chip physical bytes/page for QSA's replicated sidecar arrays.

        :meth:`init` allocates three page-aligned buffers per QSA layer with
        ``PartitionSpec(page_axis, None, None)`` (sharded across DP, replicated
        across TP): ``indexer_key_pages`` ``[num_pages, page_size, index_dim]``
        in ``kvdtype``, ``mrope_position_pages`` ``[num_pages, page_size, 3]``
        in ``int32``, and ``indexer_block_pages``
        ``[num_pages, page_size // compress_ratio, index_dim]`` in ``float32``.
        On TPU, XLA pads the two minor dimensions to ``(8, 128)`` tiles (notably
        expanding ``mrope_position_pages``'s width-3 minor dim to 128 lanes).
        """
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
        key_bytes = jnp.dtype(kvdtype).itemsize

        def _tile_bytes(d0: int, d1: int, elem_bytes: int) -> int:
            if is_tpu:
                d0 = ((d0 + 7) // 8) * 8
                d1 = ((d1 + 127) // 128) * 128
            return d0 * d1 * elem_bytes

        return (
            _tile_bytes(int(page_size), index_dim, key_bytes)
            + _tile_bytes(int(page_size), 3, 4)
            + _tile_bytes(blocks_per_page, index_dim, 4)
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
        """Allocate paged KV storage alongside page-aligned QSA indexer sidecars.

        Args:
            config: Ragged-pages cache configuration annotated with
                ``qsa_indexer_head_dim`` (or legacy ``qwen4_indexer_head_dim``)
                and optional ``qsa_indexer_compress_ratio`` (or legacy
                ``qwen4_indexer_compress_ratio``).
            layer_index: Decoder layer index.
            mesh: Optional JAX/SpectraX device mesh.
            runtime_sharding_resolver: Optional runtime sharding resolver.
            quantizer: Optional KV cache quantizer.

        Returns:
            Initialized :class:`PagedQSACacheView`.

        Raises:
            ValueError: If ``config`` does not specify a positive indexer head dimension.
        """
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
        # Older direct view callers annotate only the index width. Reserve a
        # per-token block slot in that case; model-built configs still use the
        # exact compression ratio supplied by init_operations_cache_config.
        compress_ratio = int(
            getattr(config, "qsa_indexer_compress_ratio", 0) or getattr(config, "qwen4_indexer_compress_ratio", 0) or 1
        )
        key_dtype = getattr(config, "kvdtype", None)
        if key_dtype is None:
            key_dtype = getattr(base.kv_pages, "dtype", None) or jnp.bfloat16

        base_sharding = getattr(base.kv_pages, "sharding", None)
        sidecar_sharding = None
        if isinstance(base_sharding, NamedSharding):
            page_axis = base_sharding.spec[0] if len(base_sharding.spec) else None
            sidecar_sharding = NamedSharding(base_sharding.mesh, PartitionSpec(page_axis, None, None))
        else:
            stage_mesh = resolve_stage_cache_mesh(mesh)
            if stage_mesh is not None:
                resolver = getattr(base, "runtime_sharding_resolver", None)
                sidecar_spec = (
                    resolver.resolve([ATTN_DP, EMPTY, EMPTY], mode=MODE_PREFILL)
                    if getattr(config, "data_parallel_size", 1) > 1 and resolver is not None
                    else PartitionSpec(None, None, None)
                )
                sidecar_sharding = NamedSharding(stage_mesh, sidecar_spec)
        if config.page_size < compress_ratio or config.page_size % compress_ratio != 0:
            raise ValueError(
                f"PagedQSACacheView requires page_size ({config.page_size}) >= compress_ratio ({compress_ratio}) "
                "and divisible by compress_ratio."
            )
        return cls(
            **fields,
            indexer_key_pages=jnp.zeros(
                (config.num_pages, config.page_size, index_dim),
                dtype=key_dtype,
                device=sidecar_sharding,
            ),
            mrope_position_pages=jnp.zeros(
                (config.num_pages, config.page_size, 3),
                dtype=jnp.int32,
                device=sidecar_sharding,
            ),
            indexer_block_pages=jnp.zeros(
                (
                    config.num_pages,
                    max(1, config.page_size // compress_ratio),
                    index_dim,
                ),
                dtype=jnp.float32,
                device=sidecar_sharding,
            ),
        )

    def reset(self) -> PagedQSACacheView:
        """Return this cache view with its KV and QSA indexer pages zeroed."""
        return self.replace(
            kv_pages=jnp.zeros_like(self.kv_pages),
            indexer_key_pages=None if self.indexer_key_pages is None else jnp.zeros_like(self.indexer_key_pages),
            mrope_position_pages=(
                None if self.mrope_position_pages is None else jnp.zeros_like(self.mrope_position_pages)
            ),
            indexer_block_pages=(None if self.indexer_block_pages is None else jnp.zeros_like(self.indexer_block_pages)),
        )


def paged_qsa_token_map(
    cache_metadata: RaggedPagesMetadata,
    total_tokens: int,
    num_pages: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Map packed current tokens to request rows and physical page slots.

    Args:
        cache_metadata: Runtime ragged-page metadata describing the scheduled batch.
        total_tokens: Padded packed token count for this step.
        num_pages: Total number of physical pages in the page pool; out-of-range
            padding tokens map to ``num_pages`` as a drop slot.

    Returns:
        Tuple ``(row, logical, physical_page, page_offset, valid)`` of 1-D arrays
        of length ``total_tokens``.
    """
    # Lazy import: easydel.layers.compressed_window imports easydel.operations -> easydel.caching.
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
    scheduled = qsl[1:] - qsl[:-1]
    old_len = cache_metadata.context_lens.astype(jnp.int32)[:num_rows] - scheduled
    logical = jnp.take(old_len, row) + token_idx - jnp.take(qsl, row)
    page_size = int(cache_metadata.page_size)
    logical_page = logical // page_size
    page_offset = logical % page_size
    tables = cache_metadata.pages_tables.reshape(num_rows, -1)
    physical_page = tables[row, jnp.clip(logical_page, 0, tables.shape[1] - 1)]
    physical_page = jnp.where(valid, physical_page, num_pages)
    return row, logical, physical_page, page_offset, valid


@auto_pytree
class PLELinearCacheView(HybridCacheView):
    """Linear-attention (GDN) cache view extended with PLE state on PLE layers.

    Attributes:
        ple_conv_state: Dilated PLE conv input window ``[B, C, state_len]``.
        ple_token_context: Last ``ngram_size - 1`` token ids ``[B, ctx]``.
        ple_segment_context: Segment labels for ``ple_token_context`` ``[B, ctx]``
            (``-1`` marks cleared/invalid history).
    """

    ple_conv_state: Float[Array, "batch channels state_len"] | None = None
    ple_token_context: Int[Array, "batch ctx"] | None = None
    ple_segment_context: Int[Array, "batch ctx"] | None = None

    def reset(self) -> PLELinearCacheView:
        """Reset recurrent state and invalidate all carried PLE history."""
        return (
            super()
            .reset()
            .replace(
                ple_conv_state=None if self.ple_conv_state is None else jnp.zeros_like(self.ple_conv_state),
                ple_token_context=None if self.ple_token_context is None else jnp.zeros_like(self.ple_token_context),
                ple_segment_context=(
                    None if self.ple_segment_context is None else jnp.full_like(self.ple_segment_context, -1)
                ),
            )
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
        """Allocate the linear-attention conv/recurrent state plus PLE state when enabled.

        Args:
            config: Hybrid cache configuration.
            layer_index: Decoder layer index.
            with_ple: Whether this layer carries PLE continuation buffers.
            ple_conv_dim: Channel width of the dilated PLE convolution.
            ple_conv_state_len: Carried PLE convolution window length.
            ple_context_len: Carried n-gram token context length (``ngram_size - 1``).
            dtype: Storage dtype for the GDN conv/recurrent buffers.
            partition_specs: Optional sharding specification applied to the
                allocated tensors (matching ``conv_state`` batch sharding when omitted).

        Returns:
            Initialized :class:`PLELinearCacheView`.
        """
        with_ple = (
            with_ple or bool(getattr(config, "ple_enabled", False)) or bool(getattr(config, "qwen4_with_ple", False))
        )
        ple_conv_dim = (
            ple_conv_dim or int(getattr(config, "ple_conv_dim", 0)) or int(getattr(config, "qwen4_ple_conv_dim", 0))
        )
        ple_conv_state_len = (
            ple_conv_state_len
            or int(getattr(config, "ple_conv_state_len", 0))
            or int(getattr(config, "qwen4_ple_conv_state_len", 0))
        )
        ple_context_len = (
            ple_context_len
            or int(getattr(config, "ple_context_len", 0))
            or int(getattr(config, "qwen4_ple_context_len", 0))
        )
        view = HybridCacheView.init(config, layer_index, dtype=dtype, partition_specs=partition_specs)
        fields = {f.name: getattr(view, f.name) for f in _dc.fields(HybridCacheView)}
        ple_conv_state, ple_token_context, ple_segment_context = _allocate_ple_buffers(
            config,
            view.conv_state,
            with_ple=with_ple,
            ple_conv_dim=ple_conv_dim,
            ple_conv_state_len=ple_conv_state_len,
            ple_context_len=ple_context_len,
            partition_specs=partition_specs,
        )
        return cls(
            **fields,
            ple_conv_state=ple_conv_state,
            ple_token_context=ple_token_context,
            ple_segment_context=ple_segment_context,
        )


@auto_pytree
class PLEOperationsLinearView(RecurrentCacheView):
    """eSurge recurrent cache view carrying PLE continuation state.

    Attributes:
        ple_conv_state: Dilated PLE conv input window ``[B, C, state_len]``.
        ple_token_context: Last ``ngram_size - 1`` token ids ``[B, ctx]``.
        ple_segment_context: Segment labels for ``ple_token_context`` ``[B, ctx]``
            (``-1`` marks cleared/invalid history).
    """

    ple_conv_state: Float[Array, "batch channels state_len"] | None = None
    ple_token_context: Int[Array, "batch ctx"] | None = None
    ple_segment_context: Int[Array, "batch ctx"] | None = None

    def reset(self) -> PLEOperationsLinearView:
        """Preserve the subclass view while clearing recurrent and PLE state."""
        return self.replace(
            conv_state=None if self.conv_state is None else jnp.zeros_like(self.conv_state),
            recurrent_state=None if self.recurrent_state is None else jnp.zeros_like(self.recurrent_state),
            positions=jnp.zeros_like(self.positions),
            seqlen_offset=jnp.zeros_like(self.seqlen_offset),
            ple_conv_state=None if self.ple_conv_state is None else jnp.zeros_like(self.ple_conv_state),
            ple_token_context=None if self.ple_token_context is None else jnp.zeros_like(self.ple_token_context),
            ple_segment_context=(
                None if self.ple_segment_context is None else jnp.full_like(self.ple_segment_context, -1)
            ),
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
        """Allocate recurrent state plus batch-sharded PLE continuation buffers.

        Args:
            config: Recurrent cache configuration annotated with ``ple_*`` or
                legacy ``qwen4_*`` PLE dimensions.
            layer_index: Decoder layer index.
            dtype: Storage dtype for the GDN conv/recurrent buffers.
            partition_specs: Optional sharding specification honored by both
                the recurrent state and PLE sidecar buffers.

        Returns:
            Initialized :class:`PLEOperationsLinearView`.
        """
        view = RecurrentCacheView.init(config, layer_index, dtype=dtype, partition_specs=partition_specs)
        fields = {f.name: getattr(view, f.name) for f in _dc.fields(RecurrentCacheView)}
        with_ple = bool(getattr(config, "ple_enabled", False) or getattr(config, "qwen4_with_ple", False))
        conv_dim = int(getattr(config, "ple_conv_dim", 0) or getattr(config, "qwen4_ple_conv_dim", 0))
        state_len = int(getattr(config, "ple_conv_state_len", 0) or getattr(config, "qwen4_ple_conv_state_len", 0))
        context_len = int(getattr(config, "ple_context_len", 0) or getattr(config, "qwen4_ple_context_len", 0))
        ple_conv_state, ple_token_context, ple_segment_context = _allocate_ple_buffers(
            config,
            view.conv_state,
            with_ple=with_ple,
            ple_conv_dim=conv_dim,
            ple_conv_state_len=state_len,
            ple_context_len=context_len,
            partition_specs=partition_specs,
        )
        return cls(
            **fields,
            ple_conv_state=ple_conv_state,
            ple_token_context=ple_token_context,
            ple_segment_context=ple_segment_context,
        )


class QSAHybridCache(HybridCache):
    """Heterogeneous per-layer cache: QSA views + linear (GDN/PLE) views."""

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
        """Allocate one cache view per decoder layer by layer kind.

        Args:
            transformer_config: Transformer cache config for QSA full-attention layers.
            hybrid_config: Hybrid cache config for linear-attention layers.
            qsa_layers: 0-indexed decoder layers that use QSA full attention.
            indexer_head_dim: Indexer key width on QSA layers.
            indexer_max_blocks: Maximum preallocated compressed block count per QSA layer.
            ple_layers: 0-indexed decoder layers that carry PLE state.
            ple_conv_dim: Channel width of the PLE dilated convolution.
            ple_conv_state_len: Carried PLE conv window length.
            ple_context_len: Carried n-gram token context length.
            dtype: Storage dtype for QSA KV/indexer buffers.
            recurrent_dtype: Optional storage dtype override for linear-attention layers.
            partition_specs: Optional sharding spec forwarded to :class:`PLELinearCacheView`.
            **view_kwargs: Forwarded to :meth:`QSACacheView.init`.

        Returns:
            Initialized :class:`QSAHybridCache`.
        """
        views = []
        for i in range(transformer_config.num_hidden_layers):
            if i in qsa_layers:
                views.append(
                    QSACacheView.init(
                        transformer_config,
                        indexer_head_dim,
                        layer_index=i,
                        indexer_max_blocks=indexer_max_blocks,
                        dtype=dtype,
                        **view_kwargs,
                    )
                )
            else:
                views.append(
                    PLELinearCacheView.init(
                        hybrid_config,
                        layer_index=i,
                        with_ple=i in ple_layers,
                        ple_conv_dim=ple_conv_dim,
                        ple_conv_state_len=ple_conv_state_len,
                        ple_context_len=ple_context_len,
                        dtype=recurrent_dtype or dtype,
                        partition_specs=partition_specs,
                    )
                )
        return cls(views=views)


def adapt_qsa_ple_operations_cache_views(
    text_config: tp.Any,
    views: dict[int, tp.Any],
    *,
    full_layer_types: tp.Collection[str] = DEFAULT_QSA_FULL_LAYER_TYPES,
) -> dict[int, tp.Any]:
    """Adapt operation-selected cache view classes to QSA and PLE state layouts.

    Args:
        text_config: Model text configuration exposing ``layer_types`` and optional
            QSA/PLE fields.
        views: Mapping from 0-indexed decoder layer to cache view class.
        full_layer_types: Layer type names that use QSA sparse full attention.
            Defaults to ``("qwen_sparse_attention", "indexed_attention")``.

    Returns:
        Updated ``views`` mapping with QSA layers switched to
        :class:`PagedQSACacheView` and PLE layers switched to
        :class:`PLEOperationsLinearView`.

    Raises:
        NotImplementedError: When a QSA layer is paired with
            :class:`UnifiedAttentionCacheView`.
    """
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
    """Attach QSA and PLE allocation dimensions to operation cache configs.

    Sets both generic ``qsa_*`` / ``ple_*`` attributes and backward-compatible
    ``qwen4_*`` aliases so existing callers continue working unchanged.

    Args:
        text_config: Model text configuration exposing ``layer_types`` and
            QSA/PLE dimensions.
        configs: Per-layer cache configs (sequence or index-keyed mapping).
        full_layer_types: Layer type names that use QSA sparse full attention.
            Defaults to ``("qwen_sparse_attention", "indexed_attention")``.

    Returns:
        The mutated ``configs`` collection.
    """
    qsa_enabled = _resolve_qsa_enabled(text_config)
    ple_indices = _resolve_ple_indices_0based(text_config)
    is_mapping = isinstance(configs, tp.Mapping)
    for idx, layer_type in enumerate(text_config.layer_types):
        cfg = configs.get(idx) if is_mapping else (configs[idx] if idx < len(configs) else None)
        if cfg is None:
            continue
        if qsa_enabled and layer_type in full_layer_types:
            object.__setattr__(cfg, "qsa_indexer_head_dim", text_config.indexer_head_dim)
            object.__setattr__(cfg, "qsa_indexer_compress_ratio", text_config.indexer_compress_ratio)
            object.__setattr__(cfg, "qwen4_indexer_head_dim", text_config.indexer_head_dim)
            object.__setattr__(cfg, "qwen4_indexer_compress_ratio", text_config.indexer_compress_ratio)
        if idx in ple_indices:
            ple_conv_dim = text_config.hidden_size * text_config.hc_count
            ple_conv_state_len = (text_config.ple_conv_kernel_size - 1) * text_config.ngram_size
            ple_context_len = text_config.ngram_size - 1
            object.__setattr__(cfg, "ple_enabled", True)
            object.__setattr__(cfg, "ple_conv_dim", ple_conv_dim)
            object.__setattr__(cfg, "ple_conv_state_len", ple_conv_state_len)
            object.__setattr__(cfg, "ple_context_len", ple_context_len)
            object.__setattr__(cfg, "qwen4_with_ple", True)
            object.__setattr__(cfg, "qwen4_ple_conv_dim", ple_conv_dim)
            object.__setattr__(cfg, "qwen4_ple_conv_state_len", ple_conv_state_len)
            object.__setattr__(cfg, "qwen4_ple_context_len", ple_context_len)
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
