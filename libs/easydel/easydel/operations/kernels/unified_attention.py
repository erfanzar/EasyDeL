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

"""serving-style Unified (paged) Attention for ragged-query continuous batching.

This module exposes :class:`UnifiedAttn`, an :class:`OperationImpl` that
wraps ejkernel's Triton implementation of paged unified attention
kernel: a single fused kernel that consumes ragged queries packed into a
``[total_tokens, num_q_heads, head_dim]`` buffer, reads K/V from a paged
cache addressed via ``pages_tables``, and emits one output row per query
token.

Capabilities and constraints:

* GPU-only: the kernel is causal-only and Triton-backed. Non-GPU backends
  raise :class:`NotImplementedError`.
* Cache *updates* are not the responsibility of this op; the KV cache must
  already contain the current step's K/V for the new query tokens. Updates
  happen earlier via :meth:`UnifiedAttentionCacheView.concatenate_to_cache`.
* When the cache reports ``data_parallel_size > 1`` and
  ``EASYDEL_ENABLE_DP_LOCAL_PAGE_PATH`` is enabled, the op runs under
  ``shard_map`` with DP-local page slicing: each DP shard sees its own
  rows and translates block-table IDs into per-shard pages, then a
  ``psum`` reduces over the data-parallel axis to recover the full output.
* Sliding-window, logits soft-cap, and sink-token (``softmax_aux``) features
  are forwarded into the Triton kernel as configured by
  ``UnifiedAttentionConfig``.
"""

from __future__ import annotations

import jax
from ejkernel.modules import UnifiedAttentionConfig, unified_attention  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import OperationsMetadata, RaggedPagesMetadata, unwrap_metadata
from easydel.caching.unified_attention import UnifiedAttentionCacheView
from easydel.infra.sharding import axis_index, mesh_axis_size, normalize_axis_names
from easydel.utils.helpers import check_bool_flag

from .._attention_outputs import AttentionOutput
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, ExecutionMode, MetadataField, OperationRequirements, RequirementsBuilder
from ._paged_common import ENABLE_DP_LOCAL_PAGE_PATH, dp_page_axis

# Alias for callers importing the private helper under its adapter-local name.
_dp_page_axis = dp_page_axis


@OperationRegistry.register
class UnifiedAttn(OperationImpl):
    """serving-style unified (paged) attention over ragged queries on GPU.

    Executes ejkernel's Triton ``unified_attention`` kernel against
    ``[total_tokens, num_q_heads, head_dim]`` ragged queries and a paged
    KV cache (separate ``key_cache`` / ``value_cache`` page pools as
    described by :class:`UnifiedAttentionCacheView`). Designed for
    serving paths that mix prefill and decode in one batch and rely on
    ``query_start_loc`` plus ``pages_tables`` to address the live KV
    pages.

    The op is causal-only, GPU-only, and intentionally read-only with
    respect to the cache: callers populate K/V pages via
    :meth:`UnifiedAttentionCacheView.concatenate_to_cache` before
    invoking this operation. When the cache reports
    ``data_parallel_size > 1``, the op runs under ``shard_map`` with
    DP-local page slicing (see :func:`_dp_page_axis`), translating
    block-table ids into per-shard local ids and reducing the per-shard
    output via ``psum``.

    Attributes:
        metadata (OperationMetadata): Operator-level configuration
            (runtime dtype, mesh, sharding resolver, op-config dict).
            Per-batch paging information (context lengths, page tables,
            query start locations) is supplied by the
            ``cache_metadata`` argument to :meth:`forward_native` rather
            than living on the instance.
    """

    @classmethod
    def get_impl_name(cls) -> str | tuple[str]:
        """
        Returns the registered name for this attention implementation.

        Returns:
            str | tuple[str]: The name "unified_attention".
        """
        return "unified_attention"

    @classmethod
    def get_requirements(cls, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationRequirements:
        """
        Returns the operation requirements for UnifiedAttention.

        Specifies the required and optional metadata fields, supported cache types,
        and cache view types needed for this operation to function correctly.

        Args:
            mode: The execution mode (PREFILL, DECODE, or MIXED). Defaults to MIXED.

        Returns:
            OperationRequirements: Requirements specification including:
                - Required metadata: SEQ_LENS, CONTEXT_LENS, POSITIONS, QUERY_START_LOC,
                  PAGES_TABLES, SLOT_MAPPING
                - Optional metadata: LOGITS_INDICES
                - Supported cache type: RAGGED_PAGES
                - Cache view type: UnifiedAttentionCacheView
        """
        return (
            RequirementsBuilder("unified_attention")
            .require_metadata(
                MetadataField.SEQ_LENS
                | MetadataField.CONTEXT_LENS
                | MetadataField.POSITIONS
                | MetadataField.QUERY_START_LOC
                | MetadataField.PAGES_TABLES
                | MetadataField.SLOT_MAPPING
            )
            .optional_metadata(MetadataField.LOGITS_INDICES)
            .support_cache(CacheType.RAGGED_PAGES)
            .use_cache_view(UnifiedAttentionCacheView)
            .build()
        )

    def forward_native(
        self,
        query: Float[Array, "... num_q_heads head_dim"],
        cache_view: UnifiedAttentionCacheView | None,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | None = None,
        logits_soft_cap: float | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        **ignore,
    ) -> AttentionOutput:
        """
        Native forward pass for unified paged attention using Triton kernels.

        This implementation handles attention with a paged KV cache stored in non-contiguous
        memory pages. It uses the `unified_attention` Triton kernel which efficiently processes
        variable-length sequences with page table lookups in a ragged format.

        The method automatically handles query tensor reshaping from 4D [batch, seq_len, num_heads, head_dim]
        to ragged 3D format [total_tokens, num_heads, head_dim] for kernel processing, then
        restores the original shape in the output.

        Args:
            query: Query tensor [..., num_q_heads, head_dim]. Can be 3D [total_tokens, num_q_heads, head_dim]
                in ragged format, or 4D [batch, seq_len, num_q_heads, head_dim].
                If 4D, will be reshaped to ragged format internally.
            cache_view: Unified attention cache view containing:
                - key_cache: Paged key tensors [num_pages, page_size, num_kv_heads, head_dim].
                - value_cache: Paged value tensors [num_pages, page_size, num_kv_heads, head_dim].
            cache_metadata: Metadata for paged cache, either RaggedPagesMetadata or OperationsMetadata
                (will be unwrapped to RaggedPagesMetadata). Includes:
                - context_lens: Length of each sequence [num_seqs].
                - pages_tables: Page table for cache access [num_seqs, max_pages].
                - query_start_loc: Starting index for each sequence [num_seqs + 1].
            softmax_scale: Scaling factor for attention logits. Defaults to 1/sqrt(head_dim) if None.
            causal: Whether to apply causal masking. Defaults to True.
            sliding_window: Sliding window size for local attention. If None, uses full attention.
            logits_soft_cap: Soft capping value for attention logits to prevent extreme values. Optional.
            softmax_aux: Auxiliary softmax tensor for sink tokens. Can be:
                - [num_kv_heads, num_sinks]: Per-head sink tokens.
                - [num_sinks]: Shared sink tokens across heads.
                - None: No sink tokens.
            **ignore: Additional ignored keyword arguments.

        Returns:
            AttentionOutput: Contains:
                - attention_outputs: Attention output tensor matching input query shape.
                - attention_weights: None (not computed).
                - cache_view: Updated cache view (unchanged for this operation).

        Raises:
            NotImplementedError: If the JAX backend is not GPU (Triton kernels require GPU).
            ValueError: If cache_view is None.

        Note:
            - This operation requires a GPU backend with Triton support.
            - The KV cache must already contain the current step's K/V values for query tokens.
            - Cache updates are handled separately via `cache_view.concatenate_to_cache()`.
        """
        if not ignore.get("normalize_output", True) or (
            ignore.get("dropout_prob", 0.0) > 0 and not ignore.get("deterministic", True)
        ):
            return OperationRegistry.create("paged_attention_reference", self.metadata)(
                query=query,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                softmax_aux=softmax_aux,
                **ignore,
            )
        force_xla = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        cfg = self.metadata.get_operation_config("unified_attention")
        cfg_platform = None
        if cfg is not None:
            cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else getattr(cfg, "platform", None)
        resolved_platform = "xla" if force_xla else (cfg_platform or "auto")
        if resolved_platform != "xla" and jax.default_backend() != "gpu":
            raise NotImplementedError("UnifiedAttn currently requires a GPU backend (Triton).")

        if cache_view is None:
            raise ValueError("UnifiedAttn requires `cache_view` (paged KV cache).")

        # Unwrap OperationsMetadata -> RaggedPagesMetadata (reuses the same runtime fields).
        cache_metadata = unwrap_metadata(cache_metadata, "ragged")
        kv_pages = cache_view.key_cache
        resolver = self.metadata.runtime_sharding_resolver.with_mesh(self.metadata.mesh)
        resolve = resolver.resolve

        sinks_axis = None

        if softmax_aux is not None:
            sinks_axis = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)
            softmax_aux = softmax_aux.astype("f4")

        query_in = query
        orig_is_4d = query_in.ndim == 4
        batch: int = 0
        seqlen: int = 0
        num_heads: int = 0
        head_dim: int = 0
        if orig_is_4d:
            batch, seqlen, num_heads, head_dim = query_in.shape
        query_ragged = query_in.reshape(-1, *query_in.shape[-2:])
        qaxes = resolve(axes=[ct.EMPTY, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query_ragged.shape)

        page_axis = dp_page_axis(cache_view)
        kv_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, ct.KV_HEAD, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=kv_pages.shape,
        )
        page_axis_names = normalize_axis_names(kv_pages_spec[0] if len(kv_pages_spec) > 0 else None)
        page_axis_size = mesh_axis_size(self.metadata.mesh, page_axis_names)
        kv_pages_spec_replicated = resolve(
            axes=[ct.EMPTY, ct.EMPTY, ct.KV_HEAD, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=kv_pages.shape,
        )

        if cfg is None:
            cfg = UnifiedAttentionConfig(
                num_warps=8,
                num_stages=2,
                num_par_softmax_segments=4,
                seq_threshold_3d=64,
            )
        common_kwargs = dict(
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            platform=resolved_platform,
            cfg=cfg,
        )
        can_use_dp_local = (
            ENABLE_DP_LOCAL_PAGE_PATH
            and page_axis == ATTN_DP
            and page_axis_size > 1
            and len(page_axis_names) > 0
            and int(cache_metadata.context_lens.shape[0]) % page_axis_size == 0
            and int(cache_metadata.pages_tables.shape[0]) % page_axis_size == 0
        )
        if can_use_dp_local:
            rows_per_shard = int(cache_metadata.context_lens.shape[0]) // page_axis_size

            @jax.shard_map(  # pyright: ignore[reportUntypedFunctionDecorator]
                mesh=self.metadata.mesh,
                in_specs=(qaxes, kv_pages_spec, kv_pages_spec, Ps(), Ps(), Ps(), None, None, sinks_axis),
                out_specs=qaxes,
                check_vma=False,
            )
            def _mapped(
                local_query,
                local_key_cache,
                local_value_cache,
                full_context_lens,
                full_pages_tables,
                full_query_start_loc,
                local_alibi_slopes,
                local_qq_bias,
                local_softmax_aux,
            ):
                shard_idx = axis_index(page_axis_names)
                row_start = shard_idx * jnp.int32(rows_per_shard)
                local_context_lens = jax.lax.dynamic_slice_in_dim(
                    full_context_lens,
                    start_index=row_start,
                    slice_size=rows_per_shard,
                    axis=0,
                )
                local_block_tables = jax.lax.dynamic_slice_in_dim(
                    full_pages_tables,
                    start_index=row_start,
                    slice_size=rows_per_shard,
                    axis=0,
                )
                local_query_start_loc = jax.lax.dynamic_slice_in_dim(
                    full_query_start_loc,
                    start_index=row_start,
                    slice_size=rows_per_shard + 1,
                    axis=0,
                )

                local_num_pages = jnp.int32(local_key_cache.shape[0])
                page_offset = shard_idx * local_num_pages
                local_block_tables = local_block_tables - page_offset

                # unified_attention expects query_start_loc[0] == 0. Rotate packed
                # tokens so this shard's query span starts at index zero.
                q_base = local_query_start_loc[0].astype(jnp.int32)
                total_tokens = jnp.int32(local_query.shape[0])
                token_ids = jnp.arange(local_query.shape[0], dtype=jnp.int32)
                rotate_idx = (token_ids + q_base) % total_tokens
                query_rotated = local_query[rotate_idx]
                query_start_loc_rotated = (local_query_start_loc - q_base).astype(jnp.int32)
                local_token_count = query_start_loc_rotated[-1]

                local_output = unified_attention(
                    query_rotated.astype(self.metadata.runtime_dtype),
                    local_key_cache,
                    local_value_cache,
                    local_context_lens.astype(jnp.int32),
                    local_block_tables.astype(jnp.int32),
                    query_start_loc_rotated,
                    local_alibi_slopes,
                    local_qq_bias,
                    local_softmax_aux,
                    **common_kwargs,
                )

                # Zero tokens that do not belong to this DP-local request slice.
                local_mask_rot = token_ids < local_token_count
                local_output = jnp.where(
                    local_mask_rot[:, None, None],
                    local_output,
                    jnp.zeros_like(local_output),
                )
                unrotate_idx = (token_ids - q_base) % total_tokens
                local_output = local_output[unrotate_idx]

                if len(page_axis_names) == 1:
                    return jax.lax.psum(local_output.astype(jnp.float32), page_axis_names[0]).astype(local_output.dtype)
                return jax.lax.psum(local_output.astype(jnp.float32), tuple(page_axis_names)).astype(local_output.dtype)

            out = _mapped(
                query_ragged,
                cache_view.key_cache,
                cache_view.value_cache,
                cache_metadata.context_lens.astype(jnp.int32),
                cache_metadata.pages_tables.astype(jnp.int32),
                cache_metadata.query_start_loc.astype(jnp.int32),
                None,
                None,
                softmax_aux,
            )
        else:
            out = unified_attention(
                query_ragged.astype(self.metadata.runtime_dtype),
                cache_view.key_cache,
                cache_view.value_cache,
                cache_metadata.context_lens.astype(jnp.int32),
                cache_metadata.pages_tables.astype(jnp.int32),
                cache_metadata.query_start_loc.astype(jnp.int32),
                None,
                None,
                softmax_aux,
                in_specs=(
                    qaxes,
                    kv_pages_spec_replicated,
                    kv_pages_spec_replicated,
                    Ps(),
                    Ps(),
                    Ps(),
                    None,
                    None,
                    sinks_axis,
                ),
                out_specs=qaxes,
                mesh=self.metadata.mesh,
                **common_kwargs,
            )

        if orig_is_4d:
            out = out.reshape(batch, seqlen, num_heads, head_dim)

        return AttentionOutput(attention_weights=None, attention_outputs=out, cache_view=cache_view)
