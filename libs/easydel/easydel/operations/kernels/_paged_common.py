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

"""Shared page-axis, DP-local shard-map, and ragged paged-attention utilities.

The operation framework owns ``dp_page_axis`` and the single import-time read of
``EASYDEL_ENABLE_DP_LOCAL_PAGE_PATH``; this module re-exports them and provides
the common planning, view/metadata unwrapping, block-table localization, and
DP-token reduction helpers shared across all ragged/paged attention adapters.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
from ejkernel.loggings import get_logger
from ejkernel.modules.operations.configs import RaggedPageAttentionv3Config
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Float
from spectrax import common_types as ct

from easydel.axis import ATTN_DP
from easydel.caching import ParallelHybridCacheView, RaggedPagesCacheView, RaggedPagesMetadata, unwrap_metadata
from easydel.infra.sharding import axis_index, mesh_axis_size, normalize_axis_names
from easydel.utils.helpers import check_bool_flag

from .._operation_impl import ENABLE_DP_LOCAL_PAGE_PATH, OperationImpl, OperationMetadata, dp_page_axis
from ..requirements import MetadataField
from ._compressed_window_common import configured_platform, resolve_platform

logger = get_logger(__name__)

RAGGED_COMMON_METADATA = (
    MetadataField.SEQ_LENS
    | MetadataField.CONTEXT_LENS
    | MetadataField.POSITIONS
    | MetadataField.QUERY_START_LOC
    | MetadataField.PAGES_TABLES
)
RAGGED_V2_METADATA = RAGGED_COMMON_METADATA | MetadataField.SLOT_MAPPING
RAGGED_V3_METADATA = RAGGED_COMMON_METADATA | MetadataField.REQUEST_DISTRIBUTION

__all__ = [
    "ENABLE_DP_LOCAL_PAGE_PATH",
    "RAGGED_COMMON_METADATA",
    "RAGGED_V2_METADATA",
    "RAGGED_V3_METADATA",
    "BaseRaggedPagedAttn",
    "RaggedPagedPlan",
    "cast_kv_to_cache_dtype",
    "cfg_value",
    "default_tpu_rpa_v3_cfg",
    "dp_page_axis",
    "dp_psum",
    "kv_axis",
    "localize_dp_block_tables",
    "prepare_ragged_paged_plan",
    "reduce_dp_local_tokens",
    "repeat_kv_heads_to_cache_width",
    "request_distribution_bounds",
    "resolve_distribution",
    "resolve_layer_ragged_metadata",
    "resolve_ragged_platform",
    "runtime_sharding_resolver",
    "slice_dp_local_ragged_batch",
    "tpu_mixed_request_distribution",
    "unwrap_ragged_view",
]


def cfg_value(cfg, name: str):
    """Look up an attribute or key on a dual-shape (dict/dataclass) config."""
    if cfg is None:
        return None
    return cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)


def request_distribution_bounds(scheduled: jax.Array, context_lens: jax.Array) -> jax.Array:
    """Build the request distribution ``[decode_end, prefill_end, total]``."""
    scheduled = jnp.asarray(scheduled, dtype=jnp.int32)
    context_lens = jnp.asarray(context_lens, dtype=jnp.int32)

    has_tokens = scheduled > 0
    total = jnp.sum(has_tokens).astype(jnp.int32)
    is_decode = (scheduled == 1) & (context_lens > 1) & has_tokens
    decode = jnp.sum(is_decode).astype(jnp.int32)
    prefill_count = jnp.sum(has_tokens & (~is_decode)).astype(jnp.int32)
    return jnp.stack((decode, decode + prefill_count, total)).astype(jnp.int32)


def resolve_distribution(cache_metadata: RaggedPagesMetadata) -> jax.Array:
    """Return ``cache_metadata.request_distribution`` or infer it from query boundaries."""
    if cache_metadata.request_distribution is not None:
        return jnp.asarray(cache_metadata.request_distribution, dtype=jnp.int32)
    context_lens = jnp.asarray(cache_metadata.context_lens, dtype=jnp.int32)
    query_start_loc = jnp.asarray(cache_metadata.query_start_loc, dtype=jnp.int32)
    return request_distribution_bounds(query_start_loc[1:] - query_start_loc[:-1], context_lens)


def unwrap_ragged_view(
    view: RaggedPagesCacheView | ParallelHybridCacheView,
    op_name: str,
) -> tuple[ParallelHybridCacheView | None, RaggedPagesCacheView]:
    """Unwrap a ``ParallelHybridCacheView`` to its ``RaggedPagesCacheView``."""
    wrapper = view if isinstance(view, ParallelHybridCacheView) else None
    kv_view = view.transformer if wrapper is not None else view
    if not isinstance(kv_view, RaggedPagesCacheView):
        raise TypeError(
            f"{op_name} requires RaggedPagesCacheView or ParallelHybridCacheView, got {type(kv_view).__name__}."
        )
    return wrapper, kv_view


def resolve_layer_ragged_metadata(
    cache_metadata,
    cache_view: RaggedPagesCacheView,
    op_name: str,
) -> RaggedPagesMetadata:
    """Unwrap and resolve per-layer group metadata for a ragged page cache view."""
    meta = unwrap_metadata(cache_metadata, "ragged")
    if meta is None:
        meta = cache_metadata
    if hasattr(meta, "for_layer"):
        meta = meta.for_layer(cache_view.layer_index)
    if not isinstance(meta, RaggedPagesMetadata):
        raise TypeError(f"{op_name} requires RaggedPagesMetadata, got {type(meta).__name__}.")
    return meta


def kv_axis(cache_view: RaggedPagesCacheView, sharded_axis: str):
    """Return ``sharded_axis`` only when the cache keeps a sharded KV-head axis."""
    kv_head_shards = max(1, int(getattr(cache_view.metadata, "kv_head_shards", 1)))
    return sharded_axis if kv_head_shards > 1 else ct.EMPTY


def repeat_kv_heads_to_cache_width(
    key: Float[Array, "total_tokens num_kv_heads head_dim"],
    value: Float[Array, "total_tokens num_kv_heads head_dim"],
    cache_view: RaggedPagesCacheView,
):
    """Repeat GQA/MQA KV heads to match a padded TP-sharded cache width."""
    target_num_kv_heads = int(getattr(cache_view.metadata, "num_kv_heads", key.shape[1]))
    source_num_kv_heads = int(key.shape[1])
    if target_num_kv_heads == source_num_kv_heads:
        return key, value
    if target_num_kv_heads < source_num_kv_heads or target_num_kv_heads % source_num_kv_heads != 0:
        raise ValueError(
            "Ragged-page KV cache width is incompatible with the model KV heads: "
            f"cache num_kv_heads={target_num_kv_heads}, tensor num_kv_heads={source_num_kv_heads}."
        )
    repeat_factor = target_num_kv_heads // source_num_kv_heads
    return jnp.repeat(key, repeat_factor, axis=1), jnp.repeat(value, repeat_factor, axis=1)


def cast_kv_to_cache_dtype(key: Array, value: Array, kv_pages: Array, *, warn_downcast: bool = False):
    """Cast key/value tensors to ``kv_pages.dtype`` when they differ."""
    kv_cache_dtype = getattr(kv_pages, "dtype", None)
    if kv_cache_dtype is not None and (key.dtype != kv_cache_dtype or value.dtype != kv_cache_dtype):
        if warn_downcast and jnp.dtype(kv_cache_dtype).itemsize < max(
            jnp.dtype(key.dtype).itemsize, jnp.dtype(value.dtype).itemsize
        ):
            logger.warning(
                "Casting key/value from %s to lower-precision KV cache dtype %s; this may reduce numerical fidelity.",
                key.dtype,
                kv_cache_dtype,
            )
        key = key.astype(kv_cache_dtype)
        value = value.astype(kv_cache_dtype)
    return key, value


def runtime_sharding_resolver(metadata, cache_view):
    """Resolve the sharding resolver from op metadata or the active cache view."""
    resolver = (
        getattr(metadata, "runtime_sharding_resolver", None)
        or getattr(cache_view, "runtime_sharding_resolver", None)
        or getattr(metadata, "partition_manager", None)
        or getattr(cache_view, "partition_manager", None)
    )
    if resolver is None:
        raise AttributeError("Ragged page attention requires a runtime sharding resolver or partition manager.")
    mesh = getattr(metadata, "mesh", None)
    return resolver.with_mesh(mesh) if hasattr(resolver, "with_mesh") else resolver


def resolve_ragged_platform(
    metadata,
    impl_name: str | tuple[str, ...] | None = None,
    platform: str | None = None,
    *,
    tpu_default: str = "pallas",
    other_default: str = "auto",
) -> str:
    """Resolve execution platform honoring ``FORCE_NATIVE_RUNTIME`` and op configs."""
    resolved = (
        resolve_platform(platform, configured_platform(metadata, impl_name)) if impl_name is not None else platform
    )
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "xla"
    if resolved is not None:
        return resolved
    return tpu_default if jax.default_backend() == "tpu" else other_default


def _next_power_of_2(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def _tpu_version() -> int:
    """Detect the major TPU generation of local devices, or ``-1`` if non-TPU."""
    try:
        kind = jax.devices()[0].device_kind
    except Exception:
        return -1
    if "TPU" not in kind:
        return -1
    kind = kind.removesuffix(" lite")
    if kind.endswith(("p", "e")):
        kind = kind[:-1]
    if kind == "TPU7x":
        return 7
    return int(kind[-1]) if kind.startswith("TPU v") else -1


def default_tpu_rpa_v3_cfg(
    cfg,
    *,
    query: Array,
    key: Array,
    kv_pages: Array,
    context_lens: Array,
    pages_tables: Array,
):
    """Choose serving-style TPU RPA block geometry when no user override exists."""
    if jax.default_backend() != "tpu":
        return cfg
    if cfg_value(cfg, "num_kv_pages_per_block") is not None or cfg_value(cfg, "num_queries_per_block") is not None:
        return cfg
    try:
        actual_num_q_heads = int(query.shape[1])
        actual_num_kv_heads = int(key.shape[1])
        page_size = int(kv_pages.shape[1])
        max_num_tokens = int(query.shape[0])
        max_num_seqs = int(context_lens.shape[0])
        block_table_size = int(pages_tables.size)
    except (AttributeError, IndexError, TypeError, ValueError):
        return cfg
    if (
        actual_num_q_heads <= 0
        or actual_num_kv_heads <= 0
        or page_size <= 0
        or max_num_tokens <= 0
        or max_num_seqs <= 0
        or block_table_size % max_num_seqs != 0
    ):
        return cfg

    pages_per_seq = block_table_size // max_num_seqs
    max_q = _next_power_of_2(max_num_tokens)
    max_kv = pages_per_seq * page_size
    q_heads_per_kv = _next_power_of_2(actual_num_q_heads // actual_num_kv_heads)
    try:
        head_dim = int(query.shape[2])
    except (IndexError, TypeError, ValueError):
        head_dim = 128
    head_dim_factor = max(1, head_dim // 128)

    match _tpu_version():
        case 5:
            block_q = min((1024 // head_dim_factor) // q_heads_per_kv, max_q // 2)
            block_kv_tokens = min(1024 // head_dim_factor, max_kv)
        case 6:
            if q_heads_per_kv <= 4 and max_num_tokens >= 1024:
                block_q = min(256, max(1, max_q // 2))
                block_kv_tokens = min(1024, max_kv)
            else:
                q_cap = (
                    (64 if max_num_tokens >= 512 else 32) if head_dim >= 512 else (128 if max_num_tokens >= 512 else 64)
                )
                block_q = min(q_cap, max(1, max_q // 2))
                block_kv_tokens = min(512 if max_num_tokens >= 256 else 1024, max_kv)
        case 7:
            block_q = min((2048 // head_dim_factor) // q_heads_per_kv, max_q // 2)
            block_kv_tokens = min(2048 // head_dim_factor, max_kv // 2)
        case _:
            return cfg

    aligned_kv = ((max(1, int(block_kv_tokens)) + page_size - 1) // page_size) * page_size
    return RaggedPageAttentionv3Config(
        chunk_prefill_size=cfg_value(cfg, "chunk_prefill_size"),
        num_kv_pages_per_block=max(1, aligned_kv // page_size),
        num_queries_per_block=max(1, int(block_q)),
        num_warps=cfg_value(cfg, "num_warps") or 4,
        num_stages=cfg_value(cfg, "num_stages") or 1,
        platform=cfg_value(cfg, "platform") or "auto",
        backend=cfg_value(cfg, "backend") or "any",
    )


def tpu_mixed_request_distribution(request_distribution: Array, cfg) -> Array:
    """Remap ``[decode_end, prefill_end, total]`` to mixed TPU RPA convention when appropriate."""
    if jax.default_backend() != "tpu" or cfg_value(cfg, "chunk_prefill_size") is not None:
        return request_distribution
    return jnp.stack((request_distribution[0], request_distribution[0], request_distribution[2])).astype(
        request_distribution.dtype
    )


@dataclass(frozen=True)
class RaggedPagedPlan:
    """DP-local vs replicated execution plan for ragged/paged attention."""

    page_axis_names: tuple[str, ...]
    page_axis_size: int
    can_use_dp_local: bool
    use_rank_major_dp: bool
    rows_per_shard: int


def prepare_ragged_paged_plan(
    *,
    mesh,
    kv_pages_spec: Ps,
    page_axis,
    context_lens: Array,
    use_rank_major_dp: bool = False,
    op_label: str = "ragged attention",
    extra_dp_ok: bool = True,
    mesh_axis_size_fn=None,
) -> RaggedPagedPlan:
    """Determine whether DP-local page slicing applies and compute per-shard row counts."""
    page_axis_names = normalize_axis_names(kv_pages_spec[0] if len(kv_pages_spec) > 0 else None)
    size_fn = mesh_axis_size if mesh_axis_size_fn is None else mesh_axis_size_fn
    page_axis_size = size_fn(mesh, page_axis_names)
    can_use_dp_local = (
        ENABLE_DP_LOCAL_PAGE_PATH
        and page_axis == ATTN_DP
        and page_axis_size > 1
        and len(page_axis_names) > 0
        and extra_dp_ok
        and int(context_lens.shape[0]) % page_axis_size == 0
    )
    if use_rank_major_dp and not can_use_dp_local:
        raise ValueError(f"Rank-major DP {op_label} requires the DP-local page path.")
    rows_per_shard = int(context_lens.shape[0]) // page_axis_size if can_use_dp_local else int(context_lens.shape[0])
    return RaggedPagedPlan(
        page_axis_names=page_axis_names,
        page_axis_size=page_axis_size,
        can_use_dp_local=can_use_dp_local,
        use_rank_major_dp=use_rank_major_dp,
        rows_per_shard=rows_per_shard,
    )


def localize_dp_block_tables(
    full_pages_tables: Array,
    shard_idx: Array,
    row_start: Array,
    *,
    rows_per_shard: int,
    max_pages_per_req: int,
    local_num_pages: Array,
    flatten: bool = True,
    clip: bool = True,
) -> Array:
    """Slice per-DP-shard page tables and shift global page IDs into shard-local indices."""
    local_tables = jax.lax.dynamic_slice_in_dim(full_pages_tables, row_start, rows_per_shard, axis=0)
    if flatten:
        local_tables = local_tables.reshape((rows_per_shard * max_pages_per_req,))
    local_tables = local_tables - shard_idx * local_num_pages
    if clip:
        local_tables = jnp.clip(local_tables, 0, local_num_pages - 1)
    return local_tables


def slice_dp_local_ragged_batch(
    page_axis_names: tuple[str, ...],
    full_context_lens: Array,
    full_pages_tables: Array,
    full_query_start_loc: Array,
    full_distribution: Array,
    *,
    rows_per_shard: int,
    max_pages_per_req: int,
    local_num_pages: Array,
    use_rank_major_dp: bool,
):
    """Slice and localize ragged metadata for the active DP shard inside ``shard_map``."""
    shard_idx = axis_index(page_axis_names)
    row_start = shard_idx * jnp.int32(rows_per_shard)
    local_context_lens = jax.lax.dynamic_slice_in_dim(full_context_lens, row_start, rows_per_shard, axis=0)
    local_block_tables = localize_dp_block_tables(
        full_pages_tables,
        shard_idx,
        row_start,
        rows_per_shard=rows_per_shard,
        max_pages_per_req=max_pages_per_req,
        local_num_pages=local_num_pages,
    )
    if use_rank_major_dp:
        local_query_start_loc = full_query_start_loc[shard_idx]
        local_distribution = full_distribution[shard_idx]
    else:
        local_query_start_loc = jax.lax.dynamic_slice_in_dim(full_query_start_loc, row_start, rows_per_shard + 1, axis=0)
        local_distribution = request_distribution_bounds(
            local_query_start_loc[1:] - local_query_start_loc[:-1],
            local_context_lens,
        )
    return shard_idx, row_start, local_context_lens, local_block_tables, local_query_start_loc, local_distribution


def dp_psum(local_output: Array, page_axis_names: tuple[str, ...]) -> Array:
    """Reduce masked DP-shard token outputs in float32 across ``page_axis_names``."""
    axis_spec = page_axis_names[0] if len(page_axis_names) == 1 else tuple(page_axis_names)
    return jax.lax.psum(local_output.astype(jnp.float32), axis_spec).astype(local_output.dtype)


def reduce_dp_local_tokens(
    local_output: Array,
    local_query_start_loc: Array,
    local_total: Array,
    *,
    rows_per_shard: int,
    page_axis_names: tuple[str, ...],
) -> Array:
    """Mask tokens belonging to this DP shard's active rows and psum across DP shards."""
    row_ids = jnp.arange(rows_per_shard, dtype=jnp.int32)[:, None]
    token_ids = jnp.arange(local_output.shape[0], dtype=jnp.int32)[None, :]
    active_rows = row_ids < local_total
    local_token_mask = jnp.any(
        active_rows & (token_ids >= local_query_start_loc[:-1, None]) & (token_ids < local_query_start_loc[1:, None]),
        axis=0,
    )
    masked = jnp.where(local_token_mask[:, None, None], local_output, jnp.zeros_like(local_output))
    return dp_psum(masked, page_axis_names)


class BaseRaggedPagedAttn(OperationImpl):
    """Shared base for ragged paged-attention operators with optional autotuning."""

    def __init__(self, metadata: OperationMetadata, *, autotune: bool = True) -> None:
        super().__init__(metadata)
        self.autotune = autotune
