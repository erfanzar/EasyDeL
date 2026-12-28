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

"""Ragged Paged Attention implementations (reference, v2, v3, and TurboQuant)."""

from functools import partial

import jax
from ejkernel.loggings import get_logger
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    ragged_page_attention_v2,
    ragged_page_attention_v3,
    reduce_sinks_to_heads,
)
from ejkernel.quantization.turboquant import (
    turboquant_compress_keys,
    turboquant_compress_values,
    turboquant_dequantize_values,
    unpack_signs,
)
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, DTypeLike, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import RaggedPagesCacheView, RaggedPagesMetadata, UnifiedAttentionCacheView, unwrap_metadata
from easydel.caching.mla_ragged_page import MLARaggedPagesCacheView
from easydel.caching.ragged_page.cache import HEAD_DIM_ALIGNMENT, align_to_multiple, kv_pair_shares_head_dim_axis
from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheView

from .._attention_outputs import AttentionOutput
from .._base_operation import OperationCapabilities
from .._operation_impl import OperationImpl, OperationRegistry
from ..requirements import CacheType, MetadataField
from ._paged_common import (
    ENABLE_DP_LOCAL_PAGE_PATH as ENABLE_DP_LOCAL_PAGE_PATH,
)
from ._paged_common import (
    RAGGED_V2_METADATA,
    RAGGED_V3_METADATA,
    BaseRaggedPagedAttn,
    cast_kv_to_cache_dtype,
    default_tpu_rpa_v3_cfg,
    dp_page_axis,
    kv_axis,
    prepare_ragged_paged_plan,
    reduce_dp_local_tokens,
    repeat_kv_heads_to_cache_width,
    request_distribution_bounds,
    resolve_ragged_platform,
    runtime_sharding_resolver,
    slice_dp_local_ragged_batch,
    tpu_mixed_request_distribution,
)

logger = get_logger(__name__)

# Backward-compatible private helper aliases.
_request_distribution_bounds = request_distribution_bounds
_default_tpu_rpa_v3_cfg = default_tpu_rpa_v3_cfg
_tpu_mixed_request_distribution = tpu_mixed_request_distribution
_dp_page_axis = dp_page_axis
_kv_axis = kv_axis
_repeat_kv_heads_to_cache_width = repeat_kv_heads_to_cache_width
_runtime_sharding_resolver = runtime_sharding_resolver


@OperationRegistry.register
class PagedReferenceAttn(OperationImpl):
    """Paged-cache reference adapter supporting dropout, unnormalized output, ring, MLA, and TurboQuant."""

    impl_name = "paged_attention_reference"
    capabilities = OperationCapabilities(supports_chunked_local_attention=True, preserves_none_precision=True)
    required_metadata = (
        MetadataField.basic() | MetadataField.CONTEXT_LENS | MetadataField.QUERY_START_LOC | MetadataField.PAGES_TABLES
    )
    optional_metadata = MetadataField.SLOT_MAPPING | MetadataField.REQUEST_DISTRIBUTION
    supported_cache = CacheType.RAGGED_PAGES
    cache_view_class = None

    def forward_native(
        self,
        query,
        key=None,
        value=None,
        cache_view=None,
        cache_metadata=None,
        softmax_scale=None,
        logits_soft_cap=None,
        sliding_window=None,
        softmax_aux=None,
        deterministic=True,
        dropout_rng=None,
        dropout_prob=0.0,
        normalize_output=True,
        causal=True,
        precision=None,
        compute_dtype=None,
        dense_impl="vanilla",
        chunk_size=None,
        bias=None,
        mask_info=None,
        alibi_slopes=None,
        queries_nope=None,
        queries_pe=None,
        keys_values=None,
        keys_pe=None,
        **ignore,
    ):
        """Update paged KV and attend within each scheduled request."""
        mla_pages = isinstance(cache_view, MLARaggedPagesCacheView)
        if mla_pages:
            latent_dim = cache_view.metadata.kv_lora_rank
            rope_dim = cache_view.metadata.qk_rope_head_dim
            rope_offset = align_to_multiple(latent_dim, HEAD_DIM_ALIGNMENT)
            if queries_nope is not None or queries_pe is not None:
                if queries_nope is None or queries_pe is None:
                    raise ValueError("MLA requires both queries_nope and queries_pe.")
                query = jnp.concatenate((queries_nope, queries_pe), axis=-1)
            if query.shape[-1] != latent_dim + rope_dim:
                raise ValueError("MLA queries must contain the latent and RoPE dimensions.")
            if keys_values is not None or keys_pe is not None:
                if keys_values is None or keys_pe is None:
                    raise ValueError("MLA requires both keys_values and keys_pe for cache updates.")
                latent = keys_values.reshape(-1, latent_dim)
                positional = keys_pe.reshape(query.size // (query.shape[-2] * query.shape[-1]), rope_dim)
                key = jnp.concatenate((latent, positional), axis=-1)[:, None, :]
                value = latent[:, None, :]
            elif key is not None and value is not None:
                value = key[..., :latent_dim]
        if not isinstance(cache_view, (RaggedPagesCacheView, UnifiedAttentionCacheView)):
            raise TypeError("PagedReferenceAttn requires a ragged-pages or unified-attention cache view.")
        if not 0.0 <= dropout_prob < 1.0:
            raise ValueError("dropout_prob must be in [0, 1).")
        if not deterministic and dropout_prob > 0 and dropout_rng is None:
            raise ValueError("dropout_rng is required for attention-weight dropout.")
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        runtime = unwrap_metadata(cache_metadata, "ragged")
        if hasattr(runtime, "for_layer"):
            runtime = runtime.for_layer(cache_view.layer_index)
        if runtime is None:
            raise ValueError("PagedReferenceAttn requires paged runtime metadata.")
        q = query.reshape(-1, *query.shape[-2:])
        if (key is None) != (value is None):
            raise ValueError("Provide both key and value, or neither for a populated-cache read.")
        update_cache = key is not None
        split_pages = isinstance(cache_view, UnifiedAttentionCacheView)
        compressed_pages = isinstance(cache_view, TurboQuantRaggedPagesCacheView)
        if update_cache:
            k = key.reshape(-1, *key.shape[-2:])
            v = value.reshape(-1, *value.shape[-2:])
            if not (q.shape[0] == k.shape[0] == v.shape[0]) or k.shape[1] != v.shape[1]:
                raise ValueError("Paged Q/K/V must describe the same packed tokens and matching KV-head counts.")
            if mla_pages:
                if k.shape[1:] != (1, latent_dim + rope_dim) or v.shape[1:] != (1, latent_dim):
                    raise ValueError("MLA cache updates require one shared latent/RoPE row per token.")
            else:
                k, v = repeat_kv_heads_to_cache_width(k, v, cache_view)
            num_kv_heads, key_dim, value_dim = k.shape[1], k.shape[-1], v.shape[-1]
        else:
            num_kv_heads = 1 if mla_pages else int(cache_view.metadata.num_kv_heads)
            key_dim = query.shape[-1]
            value_dim = (
                latent_dim
                if mla_pages
                else cache_view.value_cache.shape[-1]
                if split_pages
                else int(cache_view.metadata.v_headdim)
            )
        if compressed_pages and (key_dim != cache_view.metadata.k_headdim or value_dim != cache_view.metadata.v_headdim):
            raise ValueError("TurboQuant KV head dimensions must match the cache configuration.")
        output_dtype = compute_dtype or self.metadata.runtime_dtype or query.dtype
        starts = runtime.query_start_loc
        contexts = runtime.context_lens.reshape(-1)
        num_requests = contexts.shape[0]
        if num_requests == 0 or q.shape[0] == 0:
            return AttentionOutput(
                attention_outputs=jnp.zeros((*query.shape[:-1], value_dim), dtype=output_dtype),
                attention_weights=None,
                cache_view=cache_view,
            )
        tables = runtime.pages_tables.reshape(num_requests, -1)
        if starts.ndim == 2:
            ranks, boundaries = starts.shape
            if ranks * (boundaries - 1) != num_requests or q.shape[0] % ranks:
                raise ValueError("Rank-major boundaries must match request rows and equal rank token capacities.")
            rank_offsets = jnp.arange(ranks, dtype=starts.dtype)[:, None] * (q.shape[0] // ranks)
            request_starts = (starts[:, :-1] + rank_offsets).reshape(-1)
            request_ends = (starts[:, 1:] + rank_offsets).reshape(-1)
        else:
            starts = starts.reshape(-1)
            if starts.shape[0] != num_requests + 1:
                raise ValueError("query_start_loc must contain one boundary per request plus the final boundary.")
            request_starts, request_ends = starts[:-1], starts[1:]
        scheduled = request_ends - request_starts
        token_ids = jnp.arange(q.shape[0], dtype=jnp.int32)
        rows = jnp.minimum(jnp.searchsorted(request_ends, token_ids, side="right"), num_requests - 1)
        positions = contexts[rows] - scheduled[rows] + token_ids - request_starts[rows]
        active_tokens = (
            (token_ids >= request_starts[rows])
            & (token_ids < request_ends[rows])
            & (scheduled[rows] > 0)
            & (positions >= 0)
        )
        paired_dim = (
            not split_pages
            and not compressed_pages
            and not mla_pages
            and cache_view.metadata.is_v3
            and kv_pair_shares_head_dim_axis(key_dim)
        )
        if compressed_pages:
            num_pages, page_size = cache_view.key_indices_pages.shape[:2]
            constants = cache_view.constants
        else:
            if mla_pages:
                pages = cache_view.flattened_kv_pages()
                flat = pages.reshape(pages.shape[0], -1, pages.shape[-1])
                key_pages = flat[:, : cache_view.metadata.page_size, None, :]
                value_pages = key_pages[..., :latent_dim]
            elif split_pages:
                key_pages, value_pages = cache_view.key_cache, cache_view.value_cache
            else:
                flat = cache_view.flattened_kv_pages()
                key_pages = flat[..., :key_dim] if paired_dim else flat[:, :, 0::2, :key_dim]
                value_pages = flat[..., key_dim : key_dim + value_dim] if paired_dim else flat[:, :, 1::2, :value_dim]
            num_pages, page_size = key_pages.shape[:2]
        logical_pages = positions // page_size
        in_table = (logical_pages >= 0) & (logical_pages < tables.shape[1])
        physical_pages = tables[rows, jnp.clip(logical_pages, 0, tables.shape[1] - 1)]
        active_tokens &= in_table & (physical_pages >= 0) & (physical_pages < num_pages)
        destinations = jnp.where(active_tokens, physical_pages, num_pages)
        offsets = positions % page_size
        if update_cache and compressed_pages:
            compressed = (
                *turboquant_compress_keys(
                    k, constants.rotation_matrix, constants.key_codebook, constants.qjl_projection
                ),
                *turboquant_compress_values(v, constants.rotation_matrix, constants.value_codebook),
            )
            names = (
                "key_indices_pages",
                "key_signs_pages",
                "key_norms_pages",
                "value_indices_pages",
                "value_norms_pages",
            )
            cache_view = cache_view.replace(
                **{
                    name: getattr(cache_view, name)
                    .at[destinations, offsets]
                    .set(data.astype(getattr(cache_view, name).dtype), mode="drop")
                    for name, data in zip(names, compressed, strict=True)
                }
            )
        elif update_cache and mla_pages:
            flat = flat.at[destinations, offsets, :latent_dim].set(v[:, 0].astype(flat.dtype), mode="drop")
            flat = flat.at[destinations, offsets, rope_offset : rope_offset + rope_dim].set(
                k[:, 0, latent_dim:].astype(flat.dtype), mode="drop"
            )
            cache_view = cache_view.replace(kv_pages=flat.reshape(cache_view.kv_pages.shape))
            key_pages = flat[:, :page_size, None, :]
            value_pages = key_pages[..., :latent_dim]
        elif update_cache and split_pages:
            key_pages = key_pages.at[destinations, offsets].set(k.astype(key_pages.dtype), mode="drop")
            value_pages = value_pages.at[destinations, offsets].set(v.astype(value_pages.dtype), mode="drop")
            cache_view = cache_view.replace(key_cache=key_pages, value_cache=value_pages)
        elif update_cache:
            combined = (
                jnp.concatenate((k, v), axis=-1)
                if paired_dim
                else jnp.stack((k, v), axis=2).reshape(k.shape[0], 2 * k.shape[1], k.shape[-1])
            )
            flat = flat.at[destinations, offsets, : combined.shape[1], : combined.shape[2]].set(
                combined.astype(flat.dtype), mode="drop"
            )
            cache_view = cache_view.replace(kv_pages=flat.reshape(cache_view.kv_pages.shape))
            key_pages = flat[..., :key_dim] if paired_dim else flat[:, :, 0::2, :key_dim]
            value_pages = flat[..., key_dim : key_dim + value_dim] if paired_dim else flat[:, :, 1::2, :value_dim]
        if not compressed_pages:
            key_pages, value_pages = key_pages[:, :, :num_kv_heads], value_pages[:, :, :num_kv_heads]
        dense_name = "vanilla" if (not normalize_output or (not deterministic and dropout_prob > 0)) else dense_impl
        dense = OperationRegistry.create(dense_name, self.metadata)
        kv_positions = jnp.arange(tables.shape[1] * page_size, dtype=jnp.int32)
        initial = jnp.zeros((q.shape[0], q.shape[1], value_dim), dtype=output_dtype)
        supplied_mask = None if mask_info is None else getattr(mask_info, "_attention_mask", None)
        q_segments = None if mask_info is None else getattr(mask_info, "_q_segment_ids", None)
        kv_segments = None if mask_info is None else getattr(mask_info, "_kv_segment_ids", None)
        if q_segments is not None or kv_segments is not None:
            if q_segments is not None and q_segments.ndim == 3 and q_segments.shape[-1] == 1:
                q_segments = q_segments[..., 0]
            if kv_segments is not None and kv_segments.ndim == 3 and kv_segments.shape[-1] == 1:
                kv_segments = kv_segments[..., 0]
            if q_segments is None:
                q_segments = kv_segments[..., : query.shape[-3]]
            if kv_segments is None:
                kv_segments = q_segments
            segment_mask = (
                (q_segments[:, :, None] >= 0)
                & (kv_segments[:, None, :] >= 0)
                & (q_segments[:, :, None] == kv_segments[:, None, :])
            )[:, None, :, :]
        else:
            segment_mask = None
        if alibi_slopes is not None and alibi_slopes.shape != (q.shape[1],):
            raise ValueError(f"alibi_slopes must have shape ({q.shape[1]},).")

        def request_pairwise(tensor, row, *, is_mask=False):
            if tensor is None:
                return None
            if tensor.ndim == 2:
                tensor = tensor[:, None, None, :] if is_mask else tensor[None, None, :, :]
            elif tensor.ndim == 3:
                tensor = tensor[:, None, :, :] if is_mask else tensor[None, :, :, :]
            if tensor.ndim != 4:
                raise ValueError("Paged mask/bias must be broadcastable BHQK tensors.")
            if (
                query.ndim == 4
                and query.shape[0] > 1
                and tensor.shape[0] in (1, query.shape[0])
                and tensor.shape[-2] in (1, query.shape[1])
            ):
                tensor = jnp.broadcast_to(tensor, (query.shape[0], tensor.shape[1], query.shape[1], tensor.shape[-1]))
                tensor = tensor.transpose(1, 0, 2, 3).reshape(1, tensor.shape[1], q.shape[0], tensor.shape[-1])
            elif tensor.shape[0] != 1:
                if tensor.shape[0] != num_requests:
                    raise ValueError("Paged mask/bias batch must match query batches or request rows.")
                tensor = jax.lax.dynamic_slice_in_dim(tensor, row, 1, axis=0)
                if tensor.shape[-2] not in (1, q.shape[0]):
                    local_rows = jnp.clip(token_ids - request_starts[row], 0, tensor.shape[-2] - 1)
                    tensor = jnp.take(tensor, local_rows, axis=-2)
            tensor = tensor[..., : q.shape[0], : kv_positions.shape[0]]
            if tensor.shape[-1] not in (1, kv_positions.shape[0]) and tensor.shape[-1] < kv_positions.shape[0]:
                tensor = jnp.pad(tensor, ((0, 0), (0, 0), (0, 0), (0, kv_positions.shape[0] - tensor.shape[-1])))
            return tensor

        def attend_request(row, outputs):
            page_ids = tables[row]
            page_valid = (page_ids >= 0) & (page_ids < num_pages)
            ids = jnp.clip(page_ids, 0, num_pages - 1)
            if compressed_pages:
                norms = cache_view.key_norms_pages[ids].astype(jnp.float32)
                keys = turboquant_dequantize_values(
                    cache_view.key_indices_pages[ids], norms[..., 0], constants.key_codebook, constants.rotation_matrix
                )
                signs = unpack_signs(cache_view.key_signs_pages[ids])
                factor = jnp.sqrt(jnp.float32(jnp.pi / 2)) / jnp.float32(constants.qjl_dim)
                correction = (signs @ constants.qjl_projection) @ constants.rotation_matrix
                keys = (keys + correction * (norms[..., 1] * factor)[..., None]).reshape(1, -1, num_kv_heads, key_dim)
                values = turboquant_dequantize_values(
                    cache_view.value_indices_pages[ids],
                    cache_view.value_norms_pages[ids],
                    constants.value_codebook,
                    constants.rotation_matrix,
                ).reshape(1, -1, num_kv_heads, value_dim)
            elif mla_pages:
                stored = key_pages[ids].reshape(1, -1, 1, flat.shape[-1])
                values = stored[..., :latent_dim]
                keys = jnp.concatenate((values, stored[..., rope_offset : rope_offset + rope_dim]), axis=-1)
            else:
                keys = key_pages[ids].reshape(1, -1, num_kv_heads, key_dim)
                values = value_pages[ids].reshape(1, -1, num_kv_heads, value_dim)
            query_valid = active_tokens & (rows == row)
            valid_kv = (kv_positions < contexts[row]) & jnp.repeat(page_valid, page_size)
            keys = jnp.where(valid_kv[None, :, None, None], keys, 0.0)
            values = jnp.where(valid_kv[None, :, None, None], values, 0.0)
            request_queries = jnp.where(query_valid[:, None, None], q, 0.0)[None, ...]
            visible = query_valid[:, None] & valid_kv[None, :]
            if causal:
                visible &= kv_positions[None, :] <= positions[:, None]
            if sliding_window is not None:
                left, right = sliding_window if isinstance(sliding_window, tuple) else (max(sliding_window - 1, 0),) * 2
                visible &= (kv_positions[None, :] >= positions[:, None] - left) & (
                    kv_positions[None, :] <= positions[:, None] + right
                )
            if chunk_size is not None:
                visible &= kv_positions[None, :] // chunk_size == positions[:, None] // chunk_size
            visibility = visible[None, None, :, :]
            extra_mask = request_pairwise(supplied_mask, row, is_mask=True)
            if extra_mask is not None:
                visibility = visibility & extra_mask.astype(jnp.bool_)
            document_mask = request_pairwise(segment_mask, row, is_mask=True)
            if document_mask is not None:
                visibility = visibility & document_mask
            request_bias = request_pairwise(bias, row)
            if alibi_slopes is not None:
                alibi_bias = alibi_slopes[None, :, None, None].astype(jnp.float32) * kv_positions[None, None, None, :]
                request_bias = alibi_bias if request_bias is None else request_bias + alibi_bias
            request_mask = MaskInfo(
                _attention_mask=visibility,
                q_positions=positions[None, :],
                kv_positions=kv_positions[None, :],
                causal_mask_baked_in=True,
                sliding_window_baked_in=True,
            )
            request_key = None if dropout_rng is None else jax.random.fold_in(dropout_rng, row)
            result = dense(
                query=request_queries,
                key=keys,
                value=values,
                mask_info=request_mask,
                bias=request_bias,
                causal=False,
                sliding_window=None,
                softmax_scale=softmax_scale,
                softmax_aux=softmax_aux,
                logits_soft_cap=logits_soft_cap,
                deterministic=deterministic,
                dropout_prob=dropout_prob,
                dropout_rng=request_key,
                normalize_output=normalize_output,
                precision=precision,
                compute_dtype=compute_dtype,
            )
            return jnp.where(query_valid[:, None, None], result.attention_outputs[0].astype(output_dtype), outputs)

        outputs = jax.lax.fori_loop(
            0,
            num_requests,
            lambda row, acc: jax.lax.cond(scheduled[row] > 0, lambda r: attend_request(row, r), lambda r: r, acc),
            initial,
        )
        return AttentionOutput(
            attention_outputs=outputs.reshape(*query.shape[:-1], value_dim),
            attention_weights=None,
            cache_view=cache_view,
        )


class _RaggedPageAttn(BaseRaggedPagedAttn):
    """Common base for ragged paged-attention operators (v2 / v3)."""

    def forward_v2(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        cache_view: RaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        compute_dtype: DTypeLike | None = jnp.bfloat16,
        optimized: bool = False,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        mask_value: float | None = None,
        vmem_limit_bytes: int | None = None,
        chunk_size: int | None = None,
        alibi_slopes: Float[Array, "num_q_heads"] | None = None,  # noqa
        **ignore,
    ) -> AttentionOutput:
        """V2 ragged paged attention (read-only over cached KV pages)."""
        if chunk_size is not None or alibi_slopes is not None:
            raise NotImplementedError("chunked local attention and ALiBi require ragged_page_attention_v3.")
        if isinstance(cache_view, TurboQuantRaggedPagesCacheView):
            return self._forward_v2_turboquant(
                query,
                cache_view,
                cache_metadata,
                softmax_scale=softmax_scale,
                logits_soft_cap=logits_soft_cap,
                sliding_window=sliding_window,
                softmax_aux=softmax_aux,
            )
        kv_pages = cache_view.kv_pages
        resolve = runtime_sharding_resolver(self.metadata, cache_view).resolve
        num_seqs_flat = cache_metadata.num_seqs.reshape(-1)
        page_axis = dp_page_axis(cache_view)
        kv_page_axis = kv_axis(cache_view, ct.HEAD)
        qaxes = resolve(axes=[ct.EMPTY, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)

        aux_spec = PartitionSpec(None)
        if softmax_aux is not None:
            softmax_aux = reduce_sinks_to_heads(softmax_aux, query.shape[1], kv_pages.shape[2] // 2)
            aux_spec = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)

        platform = resolve_ragged_platform(self.metadata)
        cfg = self.metadata.get_operation_config("ragged_page_attention_v2")
        if platform == "pallas" and query.shape[-1] not in (128, 256):
            platform = "xla"

        output = ragged_page_attention_v2(
            query,
            kv_pages,
            cache_metadata.context_lens,
            cache_metadata.pages_tables,
            cache_metadata.query_start_loc,
            num_seqs_flat,
            softmax_aux,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            vmem_limit_bytes=vmem_limit_bytes,
            optimized=optimized,
            compute_dtype=jnp.bfloat16 if compute_dtype is None else compute_dtype,
            mask_value=mask_value,
            sliding_window=sliding_window,
            cfg=cfg,
            platform=platform,
            in_specs=(
                qaxes,
                resolve(axes=[page_axis, ct.EMPTY, kv_page_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape),
                Ps(),
                Ps(),
                Ps(),
                Ps(),
                aux_spec,
            ),
            out_specs=qaxes,
            mesh=self.metadata.mesh,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=output)

    def _forward_v2_turboquant(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        cache_view: "TurboQuantRaggedPagesCacheView",
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,  # noqa
        vmem_limit_bytes: int | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Forward pass for V2 (read-only) with TurboQuant-compressed KV cache."""
        from ejkernel.modules.operations.ragged_page_attention_v2_turboquant import (
            ragged_page_attention_v2_turboquant as rpa_v2_tq,
        )

        constants = cache_view.constants
        tq_config = cache_view.metadata.turboquant_config
        resolve = runtime_sharding_resolver(self.metadata, cache_view).resolve
        page_axis = dp_page_axis(cache_view)
        kv_token_axis = kv_axis(cache_view, ct.KV_HEAD)

        qaxes = resolve(axes=[ct.EMPTY, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)
        pages_4d_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_token_axis, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=cache_view.key_indices_pages.shape,
        )
        pages_3d_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_token_axis],
            mode=ct.MODE_PREFILL,
            shape=cache_view.value_norms_pages.shape,
        )
        sinks_axis = (
            resolve(axes=[ct.EMPTY], mode=ct.MODE_PREFILL, shape=softmax_aux.shape) if softmax_aux is not None else None
        )

        output = rpa_v2_tq(
            query,
            cache_view.key_indices_pages,
            cache_view.key_signs_pages,
            cache_view.key_norms_pages,
            cache_view.value_indices_pages,
            cache_view.value_norms_pages,
            cache_metadata.context_lens,
            cache_metadata.pages_tables,
            cache_metadata.query_start_loc,
            cache_metadata.num_seqs.reshape(-1),
            constants.rotation_matrix,
            constants.qjl_projection,
            constants.key_codebook,
            constants.value_codebook,
            softmax_aux,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            sliding_window=sliding_window,
            bits=tq_config.bits,
            qjl_dim=constants.qjl_dim,
            platform=resolve_ragged_platform(self.metadata),
            mesh=self.metadata.mesh,
            in_specs=(
                qaxes,
                pages_4d_spec,
                pages_4d_spec,
                pages_4d_spec,
                pages_4d_spec,
                pages_3d_spec,
                *(Ps(),) * 8,
                sinks_axis,
            ),
            out_specs=qaxes,
        )
        return AttentionOutput(attention_weights=None, attention_outputs=output)

    def forward_v3(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        cache_view: RaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        chunk_size: int | None = None,
        alibi_slopes: Float[Array, "num_q_heads"] | None = None,  # noqa
        **ignore,
    ) -> AttentionOutput:
        """V3 ragged paged attention with cache-update support."""
        if isinstance(cache_view, TurboQuantRaggedPagesCacheView):
            if chunk_size is not None or alibi_slopes is not None:
                raise NotImplementedError(
                    "chunked local attention and ALiBi are not supported with a TurboQuant ragged cache."
                )
            return self._forward_v3_turboquant(
                query,
                key,
                value,
                cache_view,
                cache_metadata,
                softmax_scale=softmax_scale,
                logits_soft_cap=logits_soft_cap,
                sliding_window=sliding_window,
                **ignore,
            )
        return self._forward_v3_standard(
            query,
            key,
            value,
            cache_view,
            cache_metadata,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            sliding_window=sliding_window,
            chunk_size=chunk_size,
            alibi_slopes=alibi_slopes,
            **ignore,
        )

    def _forward_v3_turboquant(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        cache_view: TurboQuantRaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,  # noqa
        vmem_limit_bytes: int | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Forward pass using TurboQuant-compressed KV cache via module operation."""
        from ejkernel.modules import ragged_page_attention_v3_turboquant

        constants = cache_view.constants
        tq_config = cache_view.metadata.turboquant_config
        request_distribution = cache_metadata.request_distribution
        resolve = runtime_sharding_resolver(self.metadata, cache_view).resolve
        if getattr(request_distribution, "ndim", 0) == 2:
            raise NotImplementedError("Rank-major DP request_distribution is not supported for TurboQuant v3.")
        page_axis = dp_page_axis(cache_view)
        kv_head_axis = kv_axis(cache_view, ct.KV_HEAD)

        sinks_axis = None
        if softmax_aux is not None:
            sinks_axis = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)
            softmax_aux = softmax_aux.astype("f4")

        qaxes = resolve(axes=[ct.EMPTY, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)
        kvaxes = resolve(axes=[ct.EMPTY, kv_head_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=key.shape)
        pages_4d_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_head_axis, ct.EMPTY],
            mode=ct.MODE_PREFILL,
            shape=cache_view.key_indices_pages.shape,
        )
        pages_3d_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_head_axis],
            mode=ct.MODE_PREFILL,
            shape=cache_view.value_norms_pages.shape,
        )

        result = ragged_page_attention_v3_turboquant(
            query,
            key,
            value,
            cache_view.key_indices_pages,
            cache_view.key_signs_pages,
            cache_view.key_norms_pages,
            cache_view.value_indices_pages,
            cache_view.value_norms_pages,
            cache_metadata.context_lens,
            cache_metadata.pages_tables.reshape(-1),
            cache_metadata.query_start_loc,
            request_distribution,
            constants.rotation_matrix,
            constants.qjl_projection,
            constants.key_codebook,
            constants.value_codebook,
            softmax_aux,
            mesh=self.metadata.mesh,
            in_specs=(
                qaxes,
                kvaxes,
                kvaxes,
                pages_4d_spec,
                pages_4d_spec,
                pages_4d_spec,
                pages_4d_spec,
                pages_3d_spec,
                *(Ps(),) * 8,
                sinks_axis,
            ),
            out_specs=(qaxes, pages_4d_spec, pages_4d_spec, pages_4d_spec, pages_4d_spec, pages_3d_spec),
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            sliding_window=sliding_window,
            bits=tq_config.bits,
            qjl_dim=constants.qjl_dim,
            cfg=self.metadata.get_operation_config("ragged_page_attention_v3_turboquant"),
            platform=(
                resolve_ragged_platform(self.metadata, "ragged_page_attention_v3_turboquant")
                if jax.default_backend() == "gpu"
                else "xla"
            ),
        )
        (
            output,
            cache_view.key_indices_pages,
            cache_view.key_signs_pages,
            cache_view.key_norms_pages,
            cache_view.value_indices_pages,
            cache_view.value_norms_pages,
        ) = result
        return AttentionOutput(attention_weights=None, attention_outputs=output, cache_view=cache_view)

    def _forward_v3_standard(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        cache_view: RaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_sinks"] | Float[Array, "num_heads num_sinks"] | None = None,  # noqa
        vmem_limit_bytes: int | None = None,
        chunk_size: int | None = None,
        alibi_slopes: Float[Array, "num_q_heads"] | None = None,  # noqa
        **ignore,
    ) -> AttentionOutput:
        """V3 ragged paged attention over a standard (non-TurboQuant) cache."""
        kv_pages = cache_view.kv_pages
        num_model_kv_heads = key.shape[1]
        key, value = repeat_kv_heads_to_cache_width(key, value, cache_view)
        key, value = cast_kv_to_cache_dtype(key, value, kv_pages, warn_downcast=True)

        resolve = runtime_sharding_resolver(self.metadata, cache_view).resolve
        request_distribution = cache_metadata.request_distribution
        use_rank_major_dp = getattr(request_distribution, "ndim", 0) == 2
        page_axis = dp_page_axis(cache_view)
        kv_token_axis = kv_axis(cache_view, ct.KV_HEAD)
        kv_page_axis = kv_axis(cache_view, ct.HEAD)
        q_token_axis = ATTN_DP if use_rank_major_dp else ct.EMPTY

        sinks_axis = None
        if softmax_aux is not None:
            softmax_aux = reduce_sinks_to_heads(softmax_aux, query.shape[1], num_model_kv_heads)
            sinks_axis = resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=softmax_aux.shape)
        alibi_args, alibi_specs = (), ()
        if alibi_slopes is not None:
            alibi_slopes = alibi_slopes.astype("f4")
            alibi_args = (alibi_slopes,)
            alibi_specs = (resolve(axes=[ct.HEAD], mode=ct.MODE_PREFILL, shape=alibi_slopes.shape),)

        qaxes = resolve(axes=[q_token_axis, ct.HEAD, ct.EMPTY], mode=ct.MODE_PREFILL, shape=query.shape)
        kvaxes = resolve(axes=[q_token_axis, kv_token_axis, ct.EMPTY], mode=ct.MODE_PREFILL, shape=key.shape)
        kv_pages_spec = resolve(
            axes=[page_axis, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )
        kv_pages_spec_replicated = resolve(
            axes=[ct.EMPTY, ct.EMPTY, kv_page_axis, ct.EMPTY, ct.EMPTY], mode=ct.MODE_PREFILL, shape=kv_pages.shape
        )

        platform = resolve_ragged_platform(self.metadata)
        cfg = self.metadata.get_operation_config("ragged_page_attention_v3")
        if not self.autotune:
            cfg = default_tpu_rpa_v3_cfg(
                cfg,
                query=query,
                key=key,
                kv_pages=kv_pages,
                context_lens=cache_metadata.context_lens,
                pages_tables=cache_metadata.pages_tables,
            )
        common_call_kwargs = dict(
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            vmem_limit_bytes=vmem_limit_bytes,
            sliding_window=sliding_window,
            chunk_size=chunk_size,
            cfg=cfg,
            platform=platform,
        )
        plan = prepare_ragged_paged_plan(
            mesh=self.metadata.mesh,
            kv_pages_spec=kv_pages_spec,
            page_axis=page_axis,
            context_lens=cache_metadata.context_lens,
            use_rank_major_dp=use_rank_major_dp,
            op_label="ragged attention",
        )
        if plan.can_use_dp_local:
            max_pages_per_req = int(cache_metadata.pages_tables.shape[1])

            @partial(
                jax.shard_map,
                mesh=self.metadata.mesh,
                in_specs=(qaxes, kvaxes, kvaxes, kv_pages_spec, Ps(), Ps(), Ps(), Ps(), sinks_axis, *alibi_specs),
                out_specs=(qaxes, kv_pages_spec),
                check_vma=False,
            )
            def _mapped(
                local_query,
                local_key,
                local_value,
                local_kv_pages,
                full_context_lens,
                full_pages_tables,
                full_query_start_loc,
                full_distribution,
                local_softmax_aux,
                *local_alibi,
            ):
                _, _, local_context_lens, local_block_tables, local_query_start_loc, local_distribution = (
                    slice_dp_local_ragged_batch(
                        plan.page_axis_names,
                        full_context_lens,
                        full_pages_tables,
                        full_query_start_loc,
                        full_distribution,
                        rows_per_shard=plan.rows_per_shard,
                        max_pages_per_req=max_pages_per_req,
                        local_num_pages=jnp.int32(local_kv_pages.shape[0]),
                        use_rank_major_dp=use_rank_major_dp,
                    )
                )
                local_output, local_kv_pages = ragged_page_attention_v3(
                    local_query,
                    local_key,
                    local_value,
                    local_kv_pages,
                    local_context_lens,
                    local_block_tables,
                    local_query_start_loc,
                    tpu_mixed_request_distribution(local_distribution, cfg),
                    local_softmax_aux,
                    alibi_slopes=local_alibi[0] if local_alibi else None,
                    **common_call_kwargs,
                )
                if use_rank_major_dp:
                    return local_output, local_kv_pages
                output = reduce_dp_local_tokens(
                    local_output,
                    local_query_start_loc,
                    local_distribution[2],
                    rows_per_shard=plan.rows_per_shard,
                    page_axis_names=plan.page_axis_names,
                )
                return output, local_kv_pages

            output, kv_pages = _mapped(
                query,
                key,
                value,
                kv_pages,
                cache_metadata.context_lens,
                cache_metadata.pages_tables,
                cache_metadata.query_start_loc,
                request_distribution,
                softmax_aux,
                *alibi_args,
            )
        else:
            output, kv_pages = ragged_page_attention_v3(
                query,
                key,
                value,
                kv_pages,
                cache_metadata.context_lens,
                cache_metadata.pages_tables.reshape(-1),
                cache_metadata.query_start_loc,
                tpu_mixed_request_distribution(request_distribution, cfg),
                softmax_aux,
                alibi_slopes=alibi_slopes,
                in_specs=(
                    qaxes,
                    kvaxes,
                    kvaxes,
                    kv_pages_spec_replicated,
                    Ps(),
                    Ps(),
                    Ps(),
                    Ps(),
                    sinks_axis,
                    *alibi_specs,
                ),
                out_specs=(qaxes, kv_pages_spec_replicated),
                mesh=self.metadata.mesh,
                **common_call_kwargs,
            )
        cache_view.kv_pages = kv_pages
        return AttentionOutput(attention_weights=None, attention_outputs=output, cache_view=cache_view)

    def forward_native(
        self,
        query: Float[Array, "total_tokens num_q_heads head_dim"],
        key: Float[Array, "total_tokens num_kv_heads head_dim"],
        value: Float[Array, "total_tokens num_kv_heads head_dim"],
        cache_view: RaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        vmem_limit_bytes: int | None = None,
        mask_value: float | None = None,
        compute_dtype: DTypeLike = jnp.bfloat16,
        optimized: bool = False,
        **ignore,
    ):
        """Dispatch ragged paged attention to reference (dropout/unnormalized), v3, or v2."""
        if not ignore.get("normalize_output", True) or (
            ignore.get("dropout_prob", 0.0) > 0 and not ignore.get("deterministic", True)
        ):
            return OperationRegistry.create("paged_attention_reference", self.metadata)(
                query=query,
                key=key,
                value=value,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                softmax_scale=softmax_scale,
                logits_soft_cap=logits_soft_cap,
                sliding_window=sliding_window,
                softmax_aux=softmax_aux,
                compute_dtype=compute_dtype,
                **ignore,
            )
        fn = self.forward_v3 if self.get_impl_name() == "ragged_page_attention_v3" else self.forward_v2
        return fn(
            query=query,
            key=key,
            value=value,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            vmem_limit_bytes=vmem_limit_bytes,
            optimized=optimized,
            compute_dtype=compute_dtype,
            softmax_aux=softmax_aux,
            mask_value=mask_value,
            sliding_window=sliding_window,
            **ignore,
        )

    def __call__(
        self,
        query: Float[Array, "batch tokens num_heads head_dim"],
        key: Float[Array, "batch tokens num_kv_heads head_dim"],
        value: Float[Array, "batch tokens num_kv_heads head_dim"],
        cache_view: RaggedPagesCacheView,
        cache_metadata: RaggedPagesMetadata,
        softmax_scale: float | None = None,
        logits_soft_cap: float | None = None,
        compute_dtype: DTypeLike = jnp.bfloat16,
        optimized: bool = False,
        sliding_window: int | None = None,
        softmax_aux: Float[Array, "num_kv_heads num_sinks"] | Float[Array, "num_sinks"] | None = None,  # noqa
        mask_value: float | None = None,
        vmem_limit_bytes: int | None = None,
        **ignore,
    ) -> AttentionOutput:
        """Accept either 3-D ragged ``[T, H, D]`` or 4-D ``[B, T, H, D]`` inputs."""
        is_4d = query.ndim == 4
        orig_shape = query.shape
        use_reference = not ignore.get("normalize_output", True) or (
            ignore.get("dropout_prob", 0.0) > 0 and not ignore.get("deterministic", True)
        )
        output: AttentionOutput = super().__call__(
            query=query if use_reference else query.reshape(-1, *query.shape[-2:]),
            key=key if use_reference else key.reshape(-1, *key.shape[-2:]),
            value=value if use_reference else value.reshape(-1, *value.shape[-2:]),
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            softmax_scale=softmax_scale,
            logits_soft_cap=logits_soft_cap,
            vmem_limit_bytes=vmem_limit_bytes,
            optimized=optimized,
            compute_dtype=compute_dtype,
            softmax_aux=softmax_aux,
            mask_value=mask_value,
            sliding_window=sliding_window,
            **ignore,
        )
        if is_4d:
            output.attention_outputs = output.attention_outputs.reshape(orig_shape)
        return output


@OperationRegistry.register
class RaggedPageAttnV2(_RaggedPageAttn):
    """Ragged paged attention using serving-style slot mappings (read-only over cache)."""

    impl_name = "ragged_page_attention_v2"
    required_metadata = RAGGED_V2_METADATA
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RAGGED_PAGES
    cache_view_class = RaggedPagesCacheView


@OperationRegistry.register
class RaggedPageAttnV3(_RaggedPageAttn):
    """Ragged paged attention with cache-update support and request-distribution dispatch."""

    impl_name = "ragged_page_attention_v3"
    capabilities = OperationCapabilities(supports_chunked_local_attention=True)
    required_metadata = RAGGED_V3_METADATA
    optional_metadata = MetadataField.LOGITS_INDICES
    supported_cache = CacheType.RAGGED_PAGES
    cache_view_class = RaggedPagesCacheView
