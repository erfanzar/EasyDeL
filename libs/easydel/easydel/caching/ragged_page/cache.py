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

"""Ragged/paged KV-cache implementation for efficient memory management.

This module provides a paged attention KV-cache implementation that supports
efficient memory management through page-based allocation. The cache divides
the key-value storage into fixed-size pages, enabling:

- Better memory utilization through page-level allocation
- Support for variable-length sequences without padding waste
- Efficient batch processing with mixed sequence lengths
- Hardware-accelerated cache updates on TPU

Key Components:
    - RaggedPagesCacheConfig: Configuration for paged cache dimensions and layout
    - RaggedPagesCacheView: Per-layer view into the shared page pool
    - RaggedPagesCache: Complete multi-layer cache container
    - RaggedPagesMetadata: Runtime metadata for paged attention operations

Versions:
    - v3: New format with packed KV heads and improved memory layout
    - v2: Legacy format with slot-mapping-based updates

Example:
    >>> config = RaggedPagesCacheConfig.create(
    ...     mesh=mesh,
    ...     runtime_sharding_resolver=pm,
    ...     kvdtype=jnp.bfloat16,
    ...     num_hidden_layers=32,
    ...     num_kv_heads=8,
    ...     max_model_length=8192,
    ...     kv_head_dim_size=128,
    ...     page_size=128
    ... )
    >>> cache = RaggedPagesCache.init_cache(mesh, config, pm)
"""

from __future__ import annotations

import dataclasses
import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.jaximus import ImplicitArray
from eformer.loggings import get_logger
from eformer.mpric import DTYPE_TO_STRING_MAP
from eformer.pytree import auto_pytree, field
from ejkernel.callib import cdiv
from jax.sharding import NamedSharding as Ns
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis, common_types

from easydel.axis import ATTN_DP, resolve_attention_data_parallel_axis
from easydel.infra.sharding import (
    MeshLike,
    RuntimeShardingResolver,
    coerce_runtime_sharding_resolver,
    mesh_axis_size,
    mesh_matches,
    resolve_stage_cache_mesh,
)
from easydel.utils.helpers import check_bool_flag

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, OperationsMetadata, unwrap_metadata
from ..budget import compute_paged_cache_budget, mesh_process_indices, min_across_processes
from .utils import kv_cache_update, kv_cache_update_jax

if tp.TYPE_CHECKING:
    from easydel.layers.quantization._quants import EasyQuantizer
else:
    EasyQuantizer = object

EMPTY = common_types.EMPTY
KV_HEAD = common_types.KV_HEAD
MODE_PREFILL = common_types.MODE_PREFILL

logger = get_logger(__name__)

PERMITTED_KV_KERNELS = check_bool_flag("PERMITTED_KV_KERNELS")

# Padding multiple for the per-head dimension. Aligns to 128 to satisfy the
# Pallas/TPU tile shape used by the ragged-page kernels.
HEAD_DIM_ALIGNMENT = 128
# Head dim whose ragged-page kernel concatenates the key/value pair into the
# head-dim axis (64 + 64 == 128) instead of interleaving it on the head axis.
# See `kv_pair_shares_head_dim_axis`.
KV_PAIRED_HEAD_DIM = 64
# Processing-window size used when batching cache-update slices. 16 MiB keeps
# the inner buffer in HBM-friendly territory across page sizes.
KV_UPDATE_WINDOW_BYTES = 16 * 1024 * 1024
# Hard cap on slices per processing page; matches the kernel's loop unroll budget.
MAX_SLICES_PER_UPDATE_PAGE = 64


def previous_power_of_2(n: int) -> int:
    """Find the largest power of 2 less than or equal to n.

    Args:
        n: Input integer.

    Returns:
        int: Largest power of 2 <= n, or 0 if n <= 0.
    """
    if n <= 0:
        return 0
    return 1 << (n.bit_length() - 1)


def get_num_slices_per_kv_cache_update_page(page_size_bytes: int, *, allow_oversized_page: bool = False) -> int:
    """Calculate the number of update slices per processing page.

    Determines how many cache update slices fit in a 16MB processing
    page, capped at 64 for efficiency.

    Args:
        page_size_bytes: Positive size of one KV cache page in bytes.
        allow_oversized_page: Use one slice when a page exceeds the processing
            window. Unified attention supports this; ragged kernels require
            the default strict window bound.

    Returns:
        int: Number of slices per processing page (power of 2, max 64).

    Raises:
        ValueError: If page_size_bytes is non-positive, or exceeds the window
            while allow_oversized_page is False.
    """
    if page_size_bytes <= 0:
        raise ValueError("page_size_bytes must be positive")
    num_slices_per_page = KV_UPDATE_WINDOW_BYTES // page_size_bytes
    if num_slices_per_page <= 0:
        if allow_oversized_page:
            return 1
        raise ValueError("Number of slices should be positive")
    num_slices_per_page = previous_power_of_2(num_slices_per_page)
    if num_slices_per_page > MAX_SLICES_PER_UPDATE_PAGE:
        num_slices_per_page = MAX_SLICES_PER_UPDATE_PAGE
    return num_slices_per_page


def get_dtype_packing(dtype: jnp.dtype) -> int:
    """Get the packing factor for a dtype (elements per 32 bits).

    Args:
        dtype: JAX/NumPy dtype to analyze.

    Returns:
        int: Number of elements that fit in 32 bits.

    Raises:
        ValueError: If bit width doesn't divide 32 evenly.
    """
    bits = jnp.finfo(dtype).bits
    if 32 % bits != 0:
        raise ValueError(f"The bit width must be divisible by 32, but got bits={bits}, dtype={dtype}")
    return 32 // bits


def align_to_multiple(value: int, multiple: int) -> int:
    """Align a value up to the nearest multiple.

    Args:
        value: Value to align.
        multiple: Alignment boundary.

    Returns:
        int: Smallest multiple of `multiple` >= `value`.
    """
    return cdiv(value, multiple) * multiple


def kv_pair_shares_head_dim_axis(k_headdim: int) -> bool:
    """Whether K and V share the storage head-dim axis for ``k_headdim``.

    ejkernel dispatches ``ragged_page_attention_v3`` on the *query* head dim, and
    ``head_dim == 64`` routes to a kernel with its own page layout. Its canonical
    shape helper (``_pallas_impl_fwd_h64.get_kv_cache_shape``) returns::

        (pages, page_size, align_to(num_kv_heads, packing) // packing, packing, 128)

    -- keys and values are concatenated into the 128-wide last axis (64 + 64),
    so the head axis carries ``num_kv_heads``. Every other head dim uses the
    ``_pallas_impl_fwd`` layout, which interleaves the pair on the *head* axis
    (``num_kv_heads * 2``) and pads the head dim to :data:`HEAD_DIM_ALIGNMENT`.

    Applying the K/V factor of two on both axes allocates twice the KV bytes and
    the kernel rejects the shape, so the head axis must skip the doubling exactly
    when the head-dim axis already carries the pair.

    Args:
        k_headdim: Per-head key dimension.

    Returns:
        ``True`` when the pair is concatenated into the head-dim axis.
    """
    return int(k_headdim) == KV_PAIRED_HEAD_DIM


def _storage_num_combined_kv_heads_for_dtype(num_kv_heads: int, k_headdim: int, kvdtype: jnp.dtype) -> int:
    """Return the packed width of the storage KV-head axis for a cache dtype.

    The axis width is a multiple of the dtype packing factor. It counts K and V
    separately only when they are *not* already concatenated inside the head-dim
    axis (see :func:`kv_pair_shares_head_dim_axis`).

    Args:
        num_kv_heads: Number of distinct KV heads (per-layer).
        k_headdim: Per-head dimension, which decides whether the head-dim axis
            already carries the key/value pair.
        kvdtype: KV cache storage dtype.

    Returns:
        The padded number of KV head slots for ``kvdtype``.
    """
    packing = get_dtype_packing(kvdtype)
    if kv_pair_shares_head_dim_axis(k_headdim):
        return align_to_multiple(num_kv_heads, packing)
    return align_to_multiple(num_kv_heads * 2, packing)


def canonicalize_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Normalize dtype objects, classes, and strings to a cache storage dtype.

    Args:
        dtype: A NumPy/JAX dtype, dtype class, or string accepted by ``jnp.dtype``.

    Returns:
        The canonical ``jnp.dtype`` instance for ``dtype``.
    """
    return jnp.dtype(dtype)


def dtype_to_string(dtype: jnp.dtype) -> str:
    """Convert a dtype to the stable cache-config string representation.

    Args:
        dtype: Any value acceptable to ``canonicalize_dtype``.

    Returns:
        The canonical eformer dtype string, falling back to ``str(jnp.dtype(...))``
        when the dtype is not in the lookup table.
    """
    dtype = canonicalize_dtype(dtype)
    return DTYPE_TO_STRING_MAP.get(dtype, str(jnp.dtype(dtype)))


def _select_compatible_v3_kv_cache_dtype(
    kvdtype: jnp.dtype,
    *,
    num_kv_heads: int,
    k_headdim: int,
    kv_head_shards: int,
) -> jnp.dtype:
    """Upcast packed v3 cache storage when TP sharding would otherwise be invalid.

    The v3 ragged-page layout packs combined KV heads into 32-bit storage
    groups. When the configured KV-head sharding does not evenly divide the
    storage groups, or when a shard would receive an odd number of combined
    K/V slots, attention can't be split cleanly. This helper picks the
    smallest larger dtype (bfloat16, then float32) whose packed groups divide
    by ``kv_head_shards`` and preserve whole K/V pairs on every shard.

    Args:
        kvdtype: Requested KV cache dtype.
        num_kv_heads: Distinct KV heads per layer.
        k_headdim: Per-head dimension (forwarded for layout symmetry).
        kv_head_shards: Number of TP shards across the KV-head axis.

    Returns:
        ``kvdtype`` if it already divides cleanly, otherwise an upcast dtype.
    """
    kvdtype = canonicalize_dtype(kvdtype)
    if kv_head_shards <= 1:
        return kvdtype

    def _layout_stats(dtype: jnp.dtype) -> tuple[int, int]:
        """Return global storage groups and local combined KV slots.

        Args:
            dtype: Candidate KV storage dtype.

        Returns:
            Pair of ``(storage_groups, local_combined_slots)``. The local value
            is ``0`` when the storage groups do not divide evenly across shards.
        """
        packing = get_dtype_packing(dtype)
        storage_groups = _storage_num_combined_kv_heads_for_dtype(num_kv_heads, k_headdim, dtype) // packing
        if storage_groups % kv_head_shards != 0:
            return storage_groups, 0
        return storage_groups, (storage_groups // kv_head_shards) * packing

    def _can_shard(dtype: jnp.dtype) -> tuple[bool, int, int]:
        """Test whether ``dtype`` admits a clean v3 KV-head shard split.

        Args:
            dtype: Candidate KV storage dtype.

        Returns:
            Tuple of ``(can_shard, storage_groups, local_combined_slots)``.
            ``can_shard`` is ``True`` when each shard receives an even number
            of combined K/V slots (so whole K/V pairs survive sharding).
        """
        storage_groups, local_combined_slots = _layout_stats(dtype)
        return local_combined_slots > 0 and local_combined_slots % 2 == 0, storage_groups, local_combined_slots

    can_shard, storage_groups, _local_combined_slots = _can_shard(kvdtype)
    if can_shard:
        return kvdtype

    for candidate_dtype in (jnp.bfloat16, jnp.float32):
        if candidate_dtype == kvdtype:
            continue
        candidate_ok, _candidate_groups, _candidate_local_combined_slots = _can_shard(candidate_dtype)
        if candidate_ok:
            logger.warning(
                "Upcasting ragged-page v3 KV cache dtype from %s to %s because "
                "packed storage groups (%d) cannot be split into whole K/V pairs "
                "across kv_head shards (%d).",
                dtype_to_string(kvdtype),
                dtype_to_string(candidate_dtype),
                storage_groups,
                kv_head_shards,
            )
            return canonicalize_dtype(candidate_dtype)

    raise ValueError(
        "Ragged-page v3 KV cache layout is incompatible with the current kv_head sharding. "
        f"got kvdtype={dtype_to_string(kvdtype)}, "
        f"num_kv_heads={num_kv_heads}, k_headdim={k_headdim}, kv_head_shards={kv_head_shards}."
    )


def resolve_ragged_cache_layout(
    kvdtype: jnp.dtype,
    *,
    version: str,
    num_kv_heads: int,
    k_headdim: int,
    kv_head_shards: int,
) -> tuple[jnp.dtype, int]:
    """Resolve cache dtype and effective KV-head shard count for ragged caches.

    Determines whether the requested ``kv_head_shards`` partitioning is
    realisable for the chosen ragged-page version. When sharding is feasible,
    the function may upcast ``kvdtype`` (v3) or simply pass through (v2);
    otherwise it falls back to replication and emits a warning.

    Args:
        kvdtype: Requested KV cache dtype.
        version: Ragged-page format version, ``"v2"`` or ``"v3"``.
        num_kv_heads: Number of distinct KV heads per layer.
        k_headdim: Per-head dimension.
        kv_head_shards: Mesh shard count requested for the KV-head axis.

    Returns:
        A pair ``(dtype, effective_shards)`` where ``dtype`` is the dtype that
        should actually be allocated and ``effective_shards`` is ``1`` when
        replication was chosen.
    """
    kvdtype = canonicalize_dtype(kvdtype)
    kv_head_shards = max(1, int(kv_head_shards))

    if kv_head_shards <= 1:
        return kvdtype, 1

    if version == "v3":
        try:
            resolved_dtype = _select_compatible_v3_kv_cache_dtype(
                kvdtype,
                num_kv_heads=int(num_kv_heads),
                k_headdim=int(k_headdim),
                kv_head_shards=kv_head_shards,
            )
            if resolved_dtype != kvdtype and jnp.finfo(kvdtype).bits < jnp.finfo(resolved_dtype).bits:
                logger.warning(
                    "Replicating ragged-page v3 KV cache across the kv-head axis to preserve requested "
                    "dtype %s; sharding across %s KV-head shards would widen storage to %s.",
                    dtype_to_string(kvdtype),
                    kv_head_shards,
                    dtype_to_string(resolved_dtype),
                )
                return kvdtype, 1
            return resolved_dtype, kv_head_shards
        except ValueError:
            logger.warning(
                "Replicating ragged-page v3 KV cache across the kv-head axis because "
                "num_kv_heads=%s and k_headdim=%s cannot be sharded across %s kv-head shards.",
                num_kv_heads,
                k_headdim,
                kv_head_shards,
            )
            return kvdtype, 1

    if version == "v2" and int(num_kv_heads) % kv_head_shards != 0:
        logger.warning(
            "Replicating ragged-page v2 KV cache across the kv-head axis because "
            "num_kv_heads=%s cannot be split across %s kv-head shards.",
            num_kv_heads,
            kv_head_shards,
        )
        return kvdtype, 1

    return kvdtype, kv_head_shards


def resolve_v3_kv_head_layout(
    kvdtype: jnp.dtype,
    *,
    logical_num_kv_heads: int,
    k_headdim: int,
    physical_kv_head_shards: int,
) -> tuple[jnp.dtype, int, int]:
    """Resolve v3 storage dtype, sharding degree, and physical KV-head width.

    KV-head padding exists only to make a sharded cache divisible by TP.  If
    dtype packing later forces the cache to replicate, keeping that padding
    changes the model's GQA ratio (for example Qwen's 24 query heads and two
    KV heads become 24:4). Restore the logical width on replicated storage.

    Args:
        kvdtype: Requested KV cache storage dtype.
        logical_num_kv_heads: Model's unpadded number of KV heads.
        k_headdim: Per-head key dimension.
        physical_kv_head_shards: Requested mesh shard count for the KV-head axis.

    Returns:
        Storage dtype, effective shard count, and physical number of KV heads.
    """
    padded_num_kv_heads = _pad_v3_kv_heads_to_shards(logical_num_kv_heads, physical_kv_head_shards)
    resolved_dtype, effective_shards = resolve_ragged_cache_layout(
        kvdtype,
        version="v3",
        num_kv_heads=padded_num_kv_heads,
        k_headdim=k_headdim,
        kv_head_shards=physical_kv_head_shards,
    )
    storage_num_kv_heads = logical_num_kv_heads if effective_shards == 1 else padded_num_kv_heads
    return resolved_dtype, effective_shards, storage_num_kv_heads


def _pad_v3_kv_heads_to_shards(num_kv_heads: int, kv_head_shards: int) -> int:
    """Return the serving-style padded KV-head count for TP cache sharding.

    TPU TP meshes can be wider than the model's GQA/MQA KV-head count. In that
    case a v3 packed cache with the raw head count may be impossible to shard,
    so older EasyDeL code replicated the whole cache across TP. The sharded serving path instead
    repeats KV heads up to the TP width before the paged-attention shard map.
    This helper mirrors that behavior for the static cache shape.

    Args:
        num_kv_heads: Logical KV-head count for the layer.
        kv_head_shards: Mesh shard count requested for the KV-head axis.

    Returns:
        The padded KV-head count: ``kv_head_shards`` when the original count
        evenly divides it (so we can repeat heads up to the TP width), otherwise
        the original ``num_kv_heads`` (no safe padding possible).
    """
    num_kv_heads = int(num_kv_heads)
    kv_head_shards = max(1, int(kv_head_shards))
    if kv_head_shards <= 1 or num_kv_heads >= kv_head_shards:
        return num_kv_heads
    if kv_head_shards % num_kv_heads != 0:
        return num_kv_heads
    return kv_head_shards


# Preserve existing imports while exposing cache geometry as a public contract.
_canonicalize_dtype = canonicalize_dtype
_dtype_to_string = dtype_to_string
_resolve_ragged_cache_layout = resolve_ragged_cache_layout
_resolve_v3_kv_head_layout = resolve_v3_kv_head_layout


def get_page_size_bytes(
    page_size: int,
    num_kv_heads: int,
    head_size: int,
    kv_cache_dtype: jnp.dtype,
) -> int:
    """Calculate the size in bytes of one page of the KV cache.

    Accounts for alignment requirements and dtype packing to compute
    the actual memory footprint of a single cache page.

    Args:
        page_size: Number of tokens per page.
        num_kv_heads: Number of key-value heads.
        head_size: Dimension of each head.
        kv_cache_dtype: Data type for cache storage.

    Returns:
        int: Size of one page in bytes.
    """
    padded_head_size = cdiv(head_size, HEAD_DIM_ALIGNMENT) * HEAD_DIM_ALIGNMENT
    # When the padded head dim already carries the key/value pair, counting K and
    # V again on the head axis doubles the reported page size and halves the page
    # pool that fits in HBM.
    num_combined_kv_heads = num_kv_heads if kv_pair_shares_head_dim_axis(head_size) else num_kv_heads * 2
    packing = get_dtype_packing(kv_cache_dtype)
    num_combined_kv_heads = cdiv(num_combined_kv_heads, packing) * packing
    kv_cache_dtype_bits = jnp.finfo(kv_cache_dtype).bits
    return page_size * num_combined_kv_heads * padded_head_size * kv_cache_dtype_bits // 8


def per_device_hbm_budget_bytes(
    util: float = 0.9,
    mode: str = "free",
    safety_margin: int = 256 << 20,
    mesh: tp.Any = None,
    largest_allocation_share: float = 1.0,
    reserved_bytes: int = 0,
) -> int:
    """Calculate available HBM budget per device for cache allocation.

    Queries device memory statistics and computes usable memory based
    on utilization target and safety margin. The budget is the free memory, not one free block: a pool made of
    several arrays only needs each array to fit in a free block. In ``"free"`` mode, when the largest free block
    is substantially smaller than total free memory, the largest array (holding ``largest_allocation_share`` of
    the pool) is checked against it; nearly unfragmented memory keeps the old single-block pool bound.

    Args:
        util: Target utilization fraction (0.0 to 1.0). Default: 0.9.
        mode: Calculation mode:
            - "free": Use fraction of currently free memory
            - "total": Use fraction of total memory minus current usage
        safety_margin: Reserved bytes to keep free. Default: 256MB.
        mesh: Mesh the cache is sharded over. The processes owning its devices agree on one budget (every process
            when its devices cannot be read); a mesh of this process's own devices needs no agreement. ``None``
            keeps this process's own budget without any agreement, so a caller that runs on only some processes
            never waits for the others.
        largest_allocation_share: Fraction of the pool held by its largest single array, in ``(0, 1]``: ``1 /
            num_layers`` for one equal array per layer, ``1.0`` for a pool allocated as one array.

    Returns:
        int: Available bytes for cache allocation per device: the minimum over this process's devices and, when
            ``mesh`` spans several processes, over those processes, so all of them size identical cache pools
            (see :func:`easydel.caching.budget.min_across_processes`). Returns 4GB as fallback if device stats
            unavailable.

    Raises:
        ValueError: If ``largest_allocation_share`` is not in ``(0, 1]``.
    """
    share = float(largest_allocation_share)
    if not 0.0 < share <= 1.0:
        raise ValueError(f"largest_allocation_share must be in (0, 1], got {largest_allocation_share}")
    reserved = max(0, int(reserved_bytes))
    budgets = []
    for d in jax.local_devices():
        try:
            s = d.memory_stats()
        except Exception:
            continue
        if not s:
            continue
        limit = s.get("bytes_limit") or s.get("bytes_reservable_limit") or s.get("bytes_total")
        used_in_use = s.get("bytes_in_use", 0)
        used_reserved = s.get("bytes_reserved", 0)
        used = max(used_in_use, used_reserved)
        if limit is None:
            continue

        free = max(0, int(limit) - int(used) - reserved)
        if mode == "free":
            usable = max(0, int(free * float(util)) - safety_margin)
            largest_free = s.get("largest_free_block_bytes")
            if largest_free is not None:
                eff_largest = max(0, int(largest_free) - reserved)
                block = max(0, int(eff_largest * float(util)) - safety_margin)
                if share < 1.0 and block * 5 < usable * 4:
                    usable = min(usable, int(block / share))
                else:
                    # Nearly unfragmented HBM keeps the old pool bound; only real fragmentation opts into
                    # the per-layer budget, so the fix cannot change serving shapes on healthy devices.
                    usable = min(usable, block)
        else:
            usable = max(0, int(int(limit) * float(util)) - int(used) - reserved - safety_margin)
        budgets.append(usable)

    local_budget = min(budgets) if budgets else max(0, 4 * (1024**3) - reserved)
    if mesh is None:
        return local_budget
    return min_across_processes(
        local_budget, what="per-device HBM cache budget", participants=mesh_process_indices(mesh)
    )


@auto_pytree
class RaggedPagesCacheConfig(BaseCacheConfig):
    """Configuration for the Paged Attention KV cache.

    This class stores static configuration details required to initialize and manage
    a paged KV cache, including dimensions, page sizes, memory layout, and resource
    utilization hints. It inherits from `BaseCacheConfig`.

    The paged cache divides KV storage into fixed-size pages that can be allocated
    and deallocated independently, enabling efficient memory management for
    variable-length sequences.

    Attributes:
        num_hidden_layers (int): Number of transformer layers in the model.
        max_model_length (int): Maximum sequence length the model supports.
        num_kv_heads (int): Number of key-value attention heads.
        k_headdim (int): Dimension of key heads.
        v_headdim (int): Dimension of value heads.
        hbm_utilization (float): Target HBM utilization fraction. Default: 0.9.
        data_parallel_size (int): Mesh ``dp`` axis size used for KV page
            sharding metadata.
        kv_head_shards (int): Effective mesh shard count used for the cache's
            KV-head axis. Falls back to ``1`` when the cache must replicate KV
            groups instead of sharding them.
        page_size (int): Number of tokens per cache page. Default: 128.
        num_pages (int): Total number of pages allocated. Computed automatically.
        max_num_pages_per_req (int): Maximum pages per request. Computed from
            max_model_length / page_size.
        num_slices_per_kv_cache_update_page (int): Update slices per page for v2.
        max_num_tokens (int): Maximum tokens for batch processing.
        max_num_reqs (int): Maximum concurrent requests.
        version (str): Cache format version ("v2" or "v3").
        _kvdtype_str (str): String representation of KV cache dtype.

    Example:
        >>> config = RaggedPagesCacheConfig.create(
        ...     mesh=mesh,
        ...     runtime_sharding_resolver=pm,
        ...     kvdtype=jnp.bfloat16,
        ...     num_hidden_layers=32,
        ...     num_kv_heads=8,
        ...     max_model_length=8192,
        ...     kv_head_dim_size=128
        ... )
    """

    num_hidden_layers: int = field(pytree_node=False)
    max_model_length: int = field(pytree_node=False)
    num_kv_heads: int = field(pytree_node=False)
    k_headdim: int = field(pytree_node=False)
    v_headdim: int = field(pytree_node=False)
    logical_num_kv_heads: int = field(pytree_node=False, default=-1)
    hbm_utilization: float = field(pytree_node=False, default=0.9)
    data_parallel_size: int = field(pytree_node=False, default=1)
    kv_head_shards: int = field(pytree_node=False, default=1)
    page_size: int = field(pytree_node=False, default=128)
    num_pages: int = field(pytree_node=False, default=-1)
    max_num_pages_per_req: int = field(pytree_node=False, default=-1)
    num_slices_per_kv_cache_update_page: int = field(pytree_node=False, default=-1)
    max_num_tokens: int = field(pytree_node=False, default=-1)
    max_num_reqs: int = field(pytree_node=False, default=-1)
    window_aware_max_num_seqs: int = field(pytree_node=False, default=-1)
    window_aware_pages_per_request: int = field(pytree_node=False, default=-1)
    window_aware_max_num_batched_tokens: int = field(pytree_node=False, default=-1)

    version: str | tp.Literal["v3", "v2"] = field(pytree_node=False, default="v3")

    _kvdtype_str: str = field(pytree_node=False, default="bf16")
    _mixed_layer_configs: dict[int, tp.Any] | None = field(pytree_node=False, default=None)

    @staticmethod
    def _compute_free_hbm(
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        hbm_utilization: float,
        kv_head_shards: int | None = None,
        largest_allocation_share: float = 1.0,
        reserved_bytes_per_device: int = 0,
    ):
        """Compute available HBM for cache allocation across mesh.

        Args:
            mesh: JAX device mesh.
            runtime_sharding_resolver: Partition manager with axis configuration.
            hbm_utilization: Target memory utilization fraction.
            kv_head_shards: Effective KV-head shard count to scale by. When
                ``None``, the physical mesh axis size is used instead.
            largest_allocation_share: Fraction of the pool held by its largest single array (see
                :func:`per_device_hbm_budget_bytes`).

        Returns:
            int: Available bytes used for KV page-pool sizing, scaled by
                both KV-head and data-parallel page-axis factors.
        """
        physical_kv_head_axis = runtime_sharding_resolver.paxis.kv_head_axis
        physical_kv_head_size = mesh_axis_size(mesh, physical_kv_head_axis)
        kv_head_size = physical_kv_head_size if kv_head_shards is None else max(1, int(kv_head_shards))
        budget = per_device_hbm_budget_bytes(
            hbm_utilization,
            mode="free",
            mesh=mesh,
            largest_allocation_share=largest_allocation_share,
            reserved_bytes=reserved_bytes_per_device,
        )
        page_axis_size = mesh_axis_size(
            mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver, mode=MODE_PREFILL)
        )
        available_alloc = budget * kv_head_size * page_axis_size
        effective_kv_head_axis = physical_kv_head_axis if kv_head_size > 1 else "replicated"
        logger.info(
            "physical_kv_head_axis=%r effective_kv_head_axis=%r physical_kv_head_size=%s "
            "effective_kv_head_size=%s page_axis_size=%s budget=%s available_alloc=%s hbm_utilization=%s",
            physical_kv_head_axis,
            effective_kv_head_axis,
            physical_kv_head_size,
            kv_head_size,
            page_axis_size,
            budget,
            available_alloc,
            hbm_utilization,
        )
        return available_alloc

    @classmethod
    def create(
        cls,
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        kvdtype: jnp.dtype,
        num_hidden_layers: int,
        num_kv_heads: int,
        max_model_length: int,
        kv_head_dim_size: int | None = None,
        k_headdim: int | None = None,
        v_headdim: int | None = None,
        hbm_utilization: float = 0.9,
        page_size: int = 128,
        version: tp.Literal["v3", "v2"] = "v3",
        max_cache_tokens: int | None = None,
        extra_replicated_page_bytes_per_layer: int = 0,
        reserved_bytes_per_device: int = 0,
    ) -> RaggedPagesCacheConfig:
        """Create a RaggedPagesCacheConfig with automatic capacity calculation.

        Computes the number of pages that can fit in available HBM based on
        device memory statistics and the specified utilization target.

        Args:
            mesh: JAX device mesh for distributed execution.
            runtime_sharding_resolver: Manager for tensor partitioning/sharding.
            kvdtype: Data type for KV cache storage (e.g., jnp.bfloat16).
            num_hidden_layers: Number of transformer layers.
            num_kv_heads: Number of key-value attention heads.
            max_model_length: Maximum supported sequence length.
            kv_head_dim_size: Shared dimension for K and V heads. Optional if
                k_headdim and v_headdim are provided.
            k_headdim: Key head dimension. Defaults to kv_head_dim_size.
            v_headdim: Value head dimension. Defaults to kv_head_dim_size.
            hbm_utilization: Target HBM utilization (0.0-1.0). Default: 0.9.
            page_size: Tokens per cache page. Default: 128.
            version: Cache format ("v2" or "v3"). Default: "v3".
            max_cache_tokens: Optional hard ceiling on the total tokens the
                page pool may hold (``num_pages * page_size``). The final page
                count is ``min(hbm_utilization-derived, this)`` so a generous
                ``hbm_utilization`` cannot allocate a 1M-token cache when the
                run only needs (e.g.) 64k. ``None`` keeps pure HBM sizing.
            extra_replicated_page_bytes_per_layer: Per-chip physical bytes per
                page per layer for view-specific sidecar buffers that are
                sharded along ``page_axis`` (DP) but replicated across
                ``kv_head_axis`` (TP), such as :class:`PagedQSACacheView`
                indexer and mRoPE history pages. Defaults to ``0``.

        Returns:
            RaggedPagesCacheConfig: Configured cache metadata.

        Raises:
            ValueError: If required dimensions are non-positive.
            ValueError: If head dimensions are not provided.
        """
        if k_headdim is None:
            if kv_head_dim_size is None:
                raise ValueError("Either `k_headdim` or `kv_head_dim_size` must be provided")
            k_headdim = kv_head_dim_size
        if v_headdim is None:
            if kv_head_dim_size is None:
                raise ValueError("Either `v_headdim` or `kv_head_dim_size` must be provided")
            v_headdim = kv_head_dim_size
        if num_hidden_layers <= 0:
            raise ValueError("`num_hidden_layers` must be positive")
        if num_kv_heads <= 0:
            raise ValueError("`num_kv_heads` must be positive")
        if kv_head_dim_size is None:
            kv_head_dim_size = k_headdim
        if kv_head_dim_size <= 0:
            raise ValueError("`kv_head_dim_size` must be positive")
        data_parallel_size = mesh_axis_size(
            mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver, mode=MODE_PREFILL)
        )
        physical_kv_head_size = mesh_axis_size(mesh, runtime_sharding_resolver.paxis.kv_head_axis)
        kvdtype = canonicalize_dtype(kvdtype)
        logical_num_kv_heads = int(num_kv_heads)
        if version == "v3":
            kvdtype, effective_kv_head_shards, storage_num_kv_heads = resolve_v3_kv_head_layout(
                kvdtype,
                logical_num_kv_heads=logical_num_kv_heads,
                k_headdim=k_headdim,
                physical_kv_head_shards=physical_kv_head_size,
            )
            if storage_num_kv_heads != logical_num_kv_heads:
                logger.info(
                    "Padding ragged-page v3 KV heads from %s to %s to shard the cache across %s TP KV-head shards.",
                    logical_num_kv_heads,
                    storage_num_kv_heads,
                    physical_kv_head_size,
                )
            num_kv_heads = storage_num_kv_heads
        else:
            kvdtype, effective_kv_head_shards = resolve_ragged_cache_layout(
                kvdtype,
                version=version,
                num_kv_heads=num_kv_heads,
                k_headdim=k_headdim,
                kv_head_shards=physical_kv_head_size,
            )
        if data_parallel_size > 1:
            logger.info(f"Scaling KV page budget by data-parallel page axis: {data_parallel_size=}.")
        free = cls._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=runtime_sharding_resolver,
            hbm_utilization=hbm_utilization,
            kv_head_shards=effective_kv_head_shards,
            # init_cache allocates one equal page array per layer (RaggedPagesCacheView.init).
            largest_allocation_share=1.0 / max(1, int(num_hidden_layers)),
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        if version == "v3":
            # Budget the bytes of the *allocated* v3 layout (see ``get_shape_and_axes``): the packed combined-KV
            # head axis times the aligned head dim. ``get_page_size_bytes`` shares that layout logic, including the
            # head_dim==64 case where K/V already share the head-dim axis and must not be doubled again.
            kv_page_bytes_per_layer = get_page_size_bytes(
                page_size=page_size,
                num_kv_heads=num_kv_heads,
                head_size=k_headdim,
                kv_cache_dtype=kvdtype,
            )
        else:
            bytes_av = jnp.finfo(kvdtype).bits // 8
            kv_page_bytes_per_layer = 2 * page_size * num_kv_heads * k_headdim * bytes_av
        # ``free`` is scaled by ``effective_kv_head_shards * data_parallel_size``;
        # sidecar buffers replicated across ``kv_head_axis`` therefore consume
        # ``effective_kv_head_shards`` times their per-chip bytes in this budget space.
        replicated_sidecar_bytes = max(0, int(extra_replicated_page_bytes_per_layer))
        page_bytes_per_layer = kv_page_bytes_per_layer + replicated_sidecar_bytes * effective_kv_head_shards
        page_bytes = num_hidden_layers * page_bytes_per_layer
        budget = compute_paged_cache_budget(
            {idx: page_bytes_per_layer for idx in range(num_hidden_layers)},
            available_bytes=free,
            page_size=page_size,
            data_parallel_size=data_parallel_size,
            max_cache_tokens=max_cache_tokens,
        )
        num_pages = budget.num_pages
        logger.info(
            f"Creating PagesCacheConfig with {num_pages=} {page_bytes=} "
            f"sequence_capacity={int((num_pages * page_size) / 1000)}K"
        )
        if version not in ["v3", "v2"]:
            raise ValueError(f"got unknown version {version} it should be v3/v2.")
        return cls(
            num_hidden_layers=num_hidden_layers,
            max_model_length=max_model_length,
            num_kv_heads=num_kv_heads,
            logical_num_kv_heads=logical_num_kv_heads,
            k_headdim=k_headdim,
            v_headdim=v_headdim,
            hbm_utilization=hbm_utilization,
            data_parallel_size=data_parallel_size,
            kv_head_shards=effective_kv_head_shards,
            page_size=page_size,
            num_pages=num_pages,
            max_num_pages_per_req=cdiv(max_model_length, page_size),
            num_slices_per_kv_cache_update_page=get_num_slices_per_kv_cache_update_page(
                get_page_size_bytes(
                    page_size=page_size,
                    num_kv_heads=num_kv_heads,
                    head_size=k_headdim,
                    kv_cache_dtype=kvdtype,
                )
            ),
            version=version,
            _kvdtype_str=dtype_to_string(kvdtype),
        )

    @property
    def kvdtype(self) -> jnp.dtype:
        """Get the JAX dtype for KV cache storage.

        Returns:
            jnp.dtype: The data type (e.g., jnp.bfloat16).
        """
        from eformer.mpric import STRING_TO_DTYPE_MAP

        return STRING_TO_DTYPE_MAP[self._kvdtype_str]

    @property
    def kv_head_packing(self) -> int:
        """Get the packing factor for KV heads (elements per 32 bits).

        Returns:
            int: Number of dtype elements that pack into 32 bits.
        """
        return get_dtype_packing(self.kvdtype)

    @property
    def storage_num_combined_kv_heads(self) -> int:
        """Get aligned combined KV head count for storage.

        Accounts for packing alignment requirements based on head dimension.

        Returns:
            int: Aligned number of combined K+V heads.
        """
        return _storage_num_combined_kv_heads_for_dtype(self.num_kv_heads, self.k_headdim, self.kvdtype)

    @property
    def storage_num_kv_groups(self) -> int:
        """Get number of KV groups after packing.

        Returns:
            int: Number of packed KV groups.
        """
        return self.storage_num_combined_kv_heads // self.kv_head_packing

    @property
    def storage_head_dim(self) -> int:
        """Get aligned head dimension for storage.

        Returns:
            int: Head dimension aligned to ``HEAD_DIM_ALIGNMENT``.
        """
        if self.k_headdim == 64:
            return HEAD_DIM_ALIGNMENT
        return align_to_multiple(self.k_headdim, HEAD_DIM_ALIGNMENT)

    def get_padded_num_slices(
        self,
        num_tokens: int | None = None,
        max_num_reqs: int | None = None,
    ) -> int:
        """Calculate padded slice count for v2 slot mapping.

        Computes a padded slice count that aligns to the slices-per-page
        boundary for efficient cache updates.

        Args:
            num_tokens: Token count for batch. Defaults to max_num_tokens
                or max_model_length.
            max_num_reqs: Maximum requests. Defaults to max_num_reqs or
                computed max.

        Returns:
            int: Padded slice count aligned to update page boundary.
        """
        if num_tokens is None or num_tokens <= 0:
            num_tokens = self.max_num_tokens if self.max_num_tokens > 0 else self.max_model_length
        if max_num_reqs is None or max_num_reqs <= 0:
            max_num_reqs = self.max_num_reqs if self.max_num_reqs > 0 else self.get_max_num_seqs()
        padded_num_slices = 2 * max_num_reqs + num_tokens // self.page_size
        padded_num_slices = min(padded_num_slices, num_tokens)
        padded_num_slices = (
            (padded_num_slices + self.num_slices_per_kv_cache_update_page - 1)
            // self.num_slices_per_kv_cache_update_page
            * self.num_slices_per_kv_cache_update_page
        )
        return padded_num_slices

    def get_max_num_seqs(self) -> int:
        """Estimate maximum concurrent sequences based on page budget.

        Uses a heuristic based on page requirements per max-length sequence.

        Returns:
            int: Estimated maximum concurrent sequences.
        """
        if self.window_aware_max_num_seqs > 0:
            return int(self.window_aware_max_num_seqs)

        num_page_per_req = cdiv(self.max_model_length, self.page_size)
        per_rank_cap = 1024 * 1024 // 2 // num_page_per_req // 4
        return per_rank_cap * max(1, int(getattr(self, "data_parallel_size", 1) or 1))

    def get_shape_and_axes(self):
        """Get KV pages tensor shape and sharding axes for this version.

        Returns shapes and partition axes appropriate for v2 or v3 format.

        Returns:
            tuple: Pair of (kv_pages_shape, axes) where:
                - kv_pages_shape: Tuple of dimensions
                - axes: List of partition axis types for sharding

        Raises:
            ValueError: If version is unknown.
        """
        page_axis = ATTN_DP if self.data_parallel_size > 1 else common_types.EMPTY
        kv_head_axis = common_types.HEAD if self.kv_head_shards > 1 else common_types.EMPTY
        if self.version == "v3":
            kv_pages_shape = (
                self.num_pages,
                self.page_size,
                self.storage_num_kv_groups,
                self.kv_head_packing,
                self.storage_head_dim,
            )
            axes = [page_axis, common_types.EMPTY, kv_head_axis, common_types.EMPTY, common_types.EMPTY]
        elif self.version == "v2":
            kv_pages_shape = (
                self.num_pages,
                self.page_size,
                self.num_kv_heads * 2,
                self.k_headdim,
            )
            axes = [page_axis, common_types.EMPTY, kv_head_axis, common_types.EMPTY]
        else:
            raise ValueError(f"got unknown version {self.version} it should be v3/v2.")
        return kv_pages_shape, axes

    @property
    def is_v3(self) -> bool:
        """Check if using v3 cache format.

        Returns:
            bool: True if version is "v3".
        """
        return self.version == "v3"

    @property
    def is_v2(self) -> bool:
        """Check if using v2 cache format.

        Returns:
            bool: True if version is "v2".
        """
        return self.version == "v2"


@auto_pytree
class RaggedPagesCacheView(BaseCacheView):
    """Per-layer view of the Paged Attention KV cache.

    Holds references to the physical key/value pages allocated for one
    transformer layer and the associated metadata, and provides the write
    path used during prefill/decode to land new KV pairs into the correct
    pages based on runtime metadata. Inherits from :class:`BaseCacheView`.

    Attributes:
        metadata (RaggedPagesCacheConfig): Static configuration metadata for
            the entire paged cache (shared across all layer views).
        layer_index (int): Index of the transformer layer this view
            corresponds to.
        kv_pages (cx.Array | ImplicitArray): Tensor holding all KV pages
            for this layer. Shape for v3:
            ``(num_pages, page_size, storage_groups, packing, head_dim)``;
            for v2: ``(num_pages, page_size, num_kv_heads*2, head_dim)``.
            May be an ``ImplicitArray`` when quantization is enabled.
        runtime_sharding_resolver (RuntimeShardingResolver): Resolver used to
            recover sharding axes during in-place page updates.
    """

    metadata: RaggedPagesCacheConfig
    layer_index: int = field(pytree_node=False)

    kv_pages: (
        Float[Array, "num_pages page_size storage_groups packing head_dim"]
        | Float[Array, "num_pages page_size kv_head_combined head_dim"]
        | ImplicitArray
    )
    runtime_sharding_resolver: RuntimeShardingResolver = field(
        pytree_node=False,
        default_factory=lambda: coerce_runtime_sharding_resolver(PartitionAxis()),
    )

    @classmethod
    def extra_replicated_page_bytes_per_layer(
        cls,
        text_config: tp.Any,
        *,
        page_size: int,
        kvdtype: jnp.dtype,
        is_tpu: bool = False,
    ) -> int:
        """Return extra per-chip bytes/page/layer for sidecars replicated across ``kv_head_axis``.

        Subclasses that allocate additional page-aligned sidecar tensors
        replicated across the KV-head (TP) axis (while still sharded across the
        page/DP axis) override this hook so :meth:`RaggedPagesCacheConfig.create`
        budgets them accurately.
        """
        del text_config, page_size, kvdtype, is_tpu
        return 0

    @classmethod
    def init(
        cls,
        config: RaggedPagesCacheConfig,
        layer_index: int | None = None,
        *,
        mesh: MeshLike | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        quantizer: "EasyQuantizer | None" = None,
    ) -> "RaggedPagesCacheView":
        """Initialize a RaggedPagesCacheView from a cache config.

        Creates cache tensors for ragged page attention with shared
        page pool across layers.

        Args:
            config: RaggedPagesCacheConfig with cache dimensions.
            layer_index: Index of this layer in the model.
            mesh: JAX device mesh for sharding.
            runtime_sharding_resolver: Partition manager for sharding.
            quantizer: Quantization configuration.

        Returns:
            RaggedPagesCacheView: Initialized cache view.
        """
        from easydel.layers.quantization._quants import EasyQuantizer as EQ

        if quantizer is None:
            quantizer = EQ(quantization_config=None)
        mesh = resolve_stage_cache_mesh(mesh)
        runtime_sharding_resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)

        kv_pages_shape, axes = config.get_shape_and_axes()
        kv_pages_sharding = runtime_sharding_resolver.resolve(
            axes=axes, mode=common_types.MODE_PREFILL, shape=kv_pages_shape
        )
        kv_pages_sharding = Ns(mesh=mesh, spec=kv_pages_sharding)
        with jax.named_scope("easydel-paged-attention-cache-init"):
            kv_pages = quantizer(jnp.zeros(shape=kv_pages_shape, dtype=config.kvdtype, device=kv_pages_sharding))
        kv_mesh = getattr(getattr(kv_pages, "sharding", None), "mesh", None)
        if kv_mesh is not None and not mesh_matches(kv_mesh, mesh):
            logger.warning(
                "Ragged KV cache layer %s initialized on a mesh that does not match its stage mesh: "
                "kv_mesh_axes=%s stage_mesh_axes=%s kv_shape=%s",
                layer_index,
                getattr(kv_mesh, "axis_names", None),
                getattr(mesh, "axis_names", None),
                kv_pages_shape,
            )

        return cls(
            metadata=config,
            layer_index=layer_index or 0,
            kv_pages=kv_pages,
            runtime_sharding_resolver=runtime_sharding_resolver,
        )

    def reset(self) -> "RaggedPagesCacheView":
        """Return this cache view with its KV page storage zeroed."""
        return self.replace(kv_pages=jnp.zeros_like(self.kv_pages))

    def concatenate_to_cache(
        self,
        key: Float[Array, "batch seq_len num_key_heads head_dim"],
        value: Float[Array, "batch seq_len num_value_heads head_dim"],
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    ) -> RaggedPagesCacheView:
        """Update cache pages with new key-value pairs.

        Writes new KV pairs into the appropriate cache pages based on the
        runtime metadata (slot mapping for v2, direct write for v3).

        For v2 format, uses either TPU-optimized Pallas kernels or pure JAX
        implementation depending on backend and head dimension.

        Args:
            key: New key states to cache.
                Shape: [batch, seq_len, num_kv_heads, head_dim]
            value: New value states to cache.
                Shape: [batch, seq_len, num_kv_heads, head_dim]
            cache_metadata: Runtime metadata containing slot mapping and
                update slice information.

        Returns:
            RaggedPagesCacheView: Updated cache view with new KV pairs.
        """
        cache_metadata = unwrap_metadata(cache_metadata, "ragged")
        if hasattr(cache_metadata, "for_layer"):
            cache_metadata = cache_metadata.for_layer(self.layer_index)

        if self.metadata.is_v2:
            num_kv_heads = key.shape[2]
            head_size = key.shape[3]
            key = key.reshape(-1, num_kv_heads, head_size).astype(self.kv_pages.dtype)
            value = value.reshape(-1, num_kv_heads, head_size).astype(self.kv_pages.dtype)
            data_parallel_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1)))
            use_kernel = jax.default_backend() == "tpu" and PERMITTED_KV_KERNELS
            if head_size != 128 and use_kernel:
                use_kernel = False
                use_shardmap = True
            else:
                use_shardmap = use_kernel
            if data_parallel_size > 1:
                # DP-sharded page buffers require per-shard slot localization.
                # Keep shard_map enabled so each shard can derive its own page index.
                use_shardmap = True

            data_parallel_axis = resolve_attention_data_parallel_axis(self.runtime_sharding_resolver, mode=MODE_PREFILL)

            def _update_fn(
                kv: Float[Array, "num_tokens num_kv_heads_x2 head_dim"],
                slots: Int[Array, "num_tokens"],  # noqa: F821
                pages: Float[Array, "num_pages page_size num_kv_heads_x2 head_dim"],
                num_update_slices: Int[Array, ""],
            ) -> Float[Array, "num_pages page_size num_kv_heads_x2 head_dim"]:
                """Insert ``kv`` into ``pages`` according to ``slots``.

                Picks between the Pallas TPU kernel and the pure-JAX reference
                implementation based on backend, head size, and DP sharding.

                Args:
                    kv: Concatenated key/value tokens to write.
                    slots: Flat slot indices describing the destination cells.
                    pages: Target page buffer (will be returned updated).
                    num_update_slices: Number of valid update slices in ``slots``.

                Returns:
                    The page buffer with the new KV pairs written in place of
                    the slots indicated by ``slot_mapping``.
                """
                orgshape = pages.shape
                pages = pages.reshape(-1, *orgshape[2:])
                page_shard_index = jnp.int32(0)
                if data_parallel_size > 1 and use_shardmap:
                    if isinstance(data_parallel_axis, tuple | list):
                        axes = tuple(str(ax) for ax in data_parallel_axis if ax)
                        if len(axes) > 0:
                            page_shard_index = jax.lax.axis_index(axes[0]).astype(jnp.int32)
                            for axis_name in axes[1:]:
                                axis_size = jax.lax.psum(jnp.int32(1), axis_name)
                                page_shard_index = page_shard_index * axis_size + jax.lax.axis_index(axis_name)
                    else:
                        page_shard_index = jax.lax.axis_index(data_parallel_axis).astype(jnp.int32)
                if use_kernel:
                    pages = kv_cache_update(
                        kv,
                        slots,
                        pages,
                        num_update_slices,
                        page_size=cache_metadata.page_size,
                        slices_per_processing_page=cache_metadata.num_slices_per_kv_cache_update_page,
                        page_shard_index=page_shard_index,
                    )
                else:
                    pages = kv_cache_update_jax(
                        kv,
                        slots,
                        pages,
                        num_update_slices,
                        page_size=cache_metadata.page_size,
                        page_shard_index=page_shard_index,
                    )
                return pages.reshape(*orgshape)

            if use_shardmap:
                resolve = self.runtime_sharding_resolver.resolve
                page_axis = ATTN_DP if data_parallel_size > 1 else EMPTY
                kv_head_axis = common_types.HEAD if self.metadata.kv_head_shards > 1 else EMPTY
                _update_fn = jax.shard_map(
                    _update_fn,
                    in_specs=(
                        resolve([EMPTY, kv_head_axis, EMPTY], mode=MODE_PREFILL),
                        resolve([EMPTY, EMPTY], mode=MODE_PREFILL),
                        resolve([page_axis, EMPTY, kv_head_axis, EMPTY], mode=MODE_PREFILL),
                        resolve([EMPTY], mode=MODE_PREFILL),
                    ),
                    out_specs=resolve([page_axis, EMPTY, kv_head_axis, EMPTY], mode=MODE_PREFILL),
                    mesh=resolve_stage_cache_mesh(self.runtime_sharding_resolver.mesh, arr=self.kv_pages),
                    check_vma=False,
                )

            kvs = jnp.stack([key, value], axis=2).reshape(-1, num_kv_heads * 2, head_size)
            kv_pages = _update_fn(kvs, cache_metadata.slot_mapping, self.kv_pages, cache_metadata.num_kv_update_slices)
            return self.replace(kv_pages=kv_pages)
        return self

    def flattened_kv_pages(
        self,
    ) -> Float[Array, "num_pages page_size num_kv_heads_x2 head_dim"] | ImplicitArray:
        """Get KV pages in flattened format with interleaved K and V.

        Converts the internal storage format to a standard 4D tensor with
        keys and values interleaved in the head dimension.

        Returns:
            Array: Flattened KV pages.
                Shape: [num_pages, page_size, num_kv_heads * 2, head_dim]
        """
        if self.metadata.is_v2:
            return self.kv_pages
        pages = self.kv_pages
        if isinstance(pages, ImplicitArray):
            pages = pages.materialize()
        shape = pages.shape
        return pages.reshape(shape[0], shape[1], shape[2] * shape[3], shape[4])

    @property
    def key_pages(self) -> Float[Array, "num_pages page_size num_kv_heads head_dim"]:
        """Extract key pages from interleaved KV storage.

        Returns:
            Array: Key-only pages (even indices from interleaved storage).
                Shape: [num_pages, page_size, num_kv_heads, head_dim]
        """
        flat = self.flattened_kv_pages()
        if self.metadata.is_v3 and kv_pair_shares_head_dim_axis(self.metadata.k_headdim):
            return flat[..., : self.metadata.k_headdim]
        return flat[:, :, 0::2, :]

    @property
    def value_pages(self) -> Float[Array, "num_pages page_size num_kv_heads head_dim"]:
        """Extract value pages from interleaved KV storage.

        Returns:
            Array: Value-only pages (odd indices from interleaved storage).
                Shape: [num_pages, page_size, num_kv_heads, head_dim]
        """
        flat = self.flattened_kv_pages()
        if self.metadata.is_v3 and kv_pair_shares_head_dim_axis(self.metadata.k_headdim):
            return flat[..., self.metadata.k_headdim : self.metadata.k_headdim + self.metadata.v_headdim]
        return flat[:, :, 1::2, :]

    def __repr__(self) -> str:
        """Return a short ``repr`` showing layer index and KV page shape.

        Returns:
            A human-readable representation of the cache view.
        """
        return f"{self.__class__.__name__}(layer_index={self.layer_index}, kv_shape={self.key_pages.shape})"

    __str__ = __repr__


@auto_pytree
class RaggedPagesCache(BaseCache):
    """Multi-layer container for the Paged Attention KV cache.

    Holds one :class:`RaggedPagesCacheView` per transformer layer plus
    convenience methods for serialization and inter-cache slot copies.
    Inherits from :class:`BaseCache`.

    Attributes:
        views (list[RaggedPagesCacheView | None]): Ordered per-layer cache
            views. ``None`` entries represent layers whose page buffers have
            not yet been allocated.
    """

    views: list[RaggedPagesCacheView | None]

    @property
    def metadata(self) -> RaggedPagesCacheConfig | None:
        """Return the cache configuration shared by all layer views.

        Returns:
            The :class:`RaggedPagesCacheConfig` from the last view, or ``None``
            when the cache has not been populated.
        """
        if self.views[-1] is None:
            return None
        return self.views[-1].metadata

    @classmethod
    def init_cache(
        cls,
        mesh: MeshLike,
        config: RaggedPagesCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver,
        quantizer: EasyQuantizer | None = None,
    ) -> RaggedPagesCache:
        """Initialize the entire ``RaggedPagesCache`` for all layers.

        Creates a :class:`RaggedPagesCacheView` for each layer specified in
        ``config`` by delegating to :meth:`RaggedPagesCacheView.init` under a
        per-layer ``spx.assign_stage`` scope so that staged sharding hints can
        differ per layer.

        Args:
            mesh: JAX device mesh used for cache placement and sharding.
            config: Static configuration for the cache.
            runtime_sharding_resolver: Manager that resolves logical sharding
                axes into ``PartitionSpec`` values.
            quantizer: Optional quantizer to apply to the per-layer page
                tensors. Defaults to ``None`` (no quantization).

        Returns:
            RaggedPagesCache: Cache object with one initialized view per
            transformer layer.
        """
        views = []
        for i in range(config.num_hidden_layers):
            with spx.assign_stage(total=config.num_hidden_layers, current=i):
                views.append(
                    RaggedPagesCacheView.init(
                        config=config,
                        layer_index=i,
                        mesh=mesh,
                        runtime_sharding_resolver=runtime_sharding_resolver,
                        quantizer=quantizer,
                    )
                )
        return cls(views=views)

    @classmethod
    def init_empty(cls, num_hidden_layers: tp.Any, *args, **kwargs) -> RaggedPagesCache:
        """Create a container with ``None`` placeholders for each layer.

        The physical KV-page buffer is still allocated up front through
        :meth:`init_cache`; this skeleton only mirrors the
        :meth:`TransformerCache.init_empty` contract so model code can build a
        cache shell before the engine installs real views.

        Args:
            num_hidden_layers: Number of layer slots. For backward compatibility an
                object exposing a ``num_hidden_layers`` attribute (a model config)
                is also accepted.
            *args: Ignored.
            **kwargs: Ignored.

        Returns:
            An instance of ``cls`` holding ``num_hidden_layers`` ``None`` views.
        """
        if not isinstance(num_hidden_layers, int):
            num_hidden_layers = getattr(num_hidden_layers, "num_hidden_layers", num_hidden_layers)
        return cls(views=[None for _ in range(int(num_hidden_layers))])

    def __repr__(self) -> str:
        """Return a one-block summary identifying the page buffer and layer count.

        Inspects the last view to read the shared ``kv_pages`` shape. If
        the buffer hasn't been allocated yet (``shape`` access raises) the
        repr falls back to ``"Uninitialized"`` so debugging output stays
        useful even before the first ``init_cache`` call.

        Returns:
            str: Human-readable one-block summary including the KV-page
            tensor shape and the number of layer views.
        """
        idx = self.views[-1]
        try:
            kv_shape = idx.kv_pages.shape
        except AttributeError:
            kv_shape = "Uninitialized"
        return f"{self.__class__.__name__}(\n  kv_pages={kv_shape},\n  num_layers={len(self.views)},\n)"

    def to_pure(self) -> tuple[list[dict[str, tp.Any]], RaggedPagesCacheConfig | None]:
        """Convert cache to pure Python data for serialization.

        Returns:
            Tuple of (cache_data, metadata) where cache_data is a list of dicts
            containing serialized view data and metadata is the shared RaggedPagesCacheConfig.
        """
        cache_data: list[dict[str, tp.Any]] = []
        metadata: RaggedPagesCacheConfig | None = None

        for view in self.views:
            if view is None:
                cache_data.append({"is_none": True})
            else:
                if metadata is None:
                    metadata = view.metadata
                base_fields = {"metadata", "layer_index", "kv_pages", "runtime_sharding_resolver"}
                extra_fields = {
                    f.name: getattr(view, f.name) for f in dataclasses.fields(view) if f.name not in base_fields
                }
                cache_data.append(
                    {
                        "is_none": False,
                        "kv_pages": view.kv_pages,
                        "layer_index": view.layer_index,
                        "view_class": type(view),
                        "extra_fields": extra_fields,
                    }
                )

        return cache_data, metadata

    @classmethod
    def from_pure(
        cls,
        cache_data: list[dict[str, tp.Any]],
        metadata: RaggedPagesCacheConfig | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
    ) -> "RaggedPagesCache":
        """Reconstruct cache from pure Python data.

        Args:
            cache_data: List of dicts containing serialized view data.
            metadata: Shared RaggedPagesCacheConfig for reconstruction.
            runtime_sharding_resolver: Optional partition manager for sharding.

        Returns:
            Reconstructed RaggedPagesCache instance.
        """
        views: list[RaggedPagesCacheView] = []
        pm = coerce_runtime_sharding_resolver(runtime_sharding_resolver)

        for layer_data in cache_data:
            if layer_data.get("is_none", False):
                views.append(None)
                continue
            else:
                view_class = layer_data.get("view_class", RaggedPagesCacheView)
                view = view_class(
                    kv_pages=layer_data["kv_pages"],
                    metadata=metadata,
                    layer_index=layer_data.get("layer_index", 0),
                    runtime_sharding_resolver=pm,
                    **layer_data.get("extra_fields", {}),
                )
                views.append(view)

        return cls(views=views)

    def insert(
        self,
        other: "RaggedPagesCache",
        slot: int,
    ) -> "RaggedPagesCache":
        """Insert another cache's pages at a specific slot offset.

        Note: For RaggedPagesCache, this operation is more nuanced due to
        the paged structure. This implementation copies pages from the
        other cache into this cache at specified page offsets.

        Args:
            other: Source RaggedPagesCache to copy from.
            slot: Page offset to insert at.

        Returns:
            New RaggedPagesCache with the inserted pages.
        """
        new_views: list[RaggedPagesCacheView | None] = []

        for self_view, other_view in zip(self.views, other.views, strict=False):
            if self_view is None or other_view is None:
                new_views.append(self_view)
            else:
                # For paged attention, we insert at the page level
                # This assumes slot is a page index
                new_kv_pages = jax.lax.dynamic_update_slice(
                    self_view.kv_pages,
                    other_view.kv_pages,
                    (slot, 0, 0, 0, 0) if self_view.kv_pages.ndim == 5 else (slot, 0, 0, 0),
                )

                updates: dict[str, tp.Any] = {"kv_pages": new_kv_pages}
                base_fields = {"metadata", "layer_index", "kv_pages", "runtime_sharding_resolver"}
                for cache_field in dataclasses.fields(self_view):
                    if cache_field.name in base_fields:
                        continue
                    target = getattr(self_view, cache_field.name)
                    source = getattr(other_view, cache_field.name, None)
                    if (
                        isinstance(target, jax.Array)
                        and isinstance(source, jax.Array)
                        and target.ndim > 0
                        and source.ndim == target.ndim
                        and target.shape[1:] == source.shape[1:]
                    ):
                        updates[cache_field.name] = jax.lax.dynamic_update_slice(
                            target, source, (slot,) + (0,) * (target.ndim - 1)
                        )
                new_views.append(self_view.replace(**updates))

        return RaggedPagesCache(views=new_views)

    __str__ = __repr__


@auto_pytree(max_print_length=3000)
class RaggedPagesMetadata:
    """Runtime metadata for paged attention operations.

    Contains the dynamic information needed during attention computation,
    including page tables, sequence lengths, and cache update mappings.

    This metadata is passed to attention kernels along with the cache
    views to enable correct KV lookup and update operations.

    Attributes:
        pages_tables (Array): Page table mapping requests to physical pages.
            Shape: [max_num_reqs, max_pages_per_req]
        context_lens (Array): Context length (total tokens) per request.
            Shape: [max_num_reqs]
        query_start_loc (Array): Cumulative query start positions.
            Shape: [max_num_reqs + 1]
        num_seqs (Array): Number of active sequences.
            Shape: [max_num_reqs] or scalar
        slot_mapping (Array, optional): v2-style slot mapping for updates.
            Shape: [3, num_slices] containing (cache_pos, new_pos, length)
        position_ids (Array, optional): Position IDs for tokens.
            Shape: [num_tokens]
        request_distribution (Array, optional): v3 distribution bounds.
            Shape: [3] containing [decode_end, prefill_end, total_count]
        recurrent_state_indices (Array, optional): Physical recurrent-state
            slot ids aligned with request rows: the base slot ``g`` of the
            row's group of ``W`` slots. Rank-major DP passes this as
            [dp, rows_per_dp] with rank-local slots.
        recurrent_commit_lens (Array, optional): Per row, the tokens whose
            state is certain (``c``): the row length for ordinary rows, the
            real-token count (>= 1) for speculative verify rows. The row
            writes the state after token ``c - 1 + j`` into slot ``g + j``
            for ``j = 0 .. lens - c``. ``None`` means ``c = lens`` for every
            row. Same layout as ``recurrent_state_indices``.
        recurrent_read_offset (Array, optional): Per row, the drafts
            accepted in the request's previous verify step (``a``, written
            on the device); the row reads its initial state from slot
            ``g + a``. ``None`` means ``a = 0``. Same layout as
            ``recurrent_state_indices``.
        num_kv_update_slices (Array, optional): v2 update slice count.
            Shape: [1]
        version (str): Metadata format version ("v2" or "v3").
        num_slices_per_kv_cache_update_page (int, optional): Slices per page.
        page_size (int): Tokens per cache page. Default: 128.
        prefill_chunk_size (int): Chunk size for prefill. Default: 512.
        cache_groups (tuple): Optional complete per-group runtime payloads.
            Select with for_layer before KV writes and registered attention reads.
        layer_to_cache_group (tuple[int, ...]): Static layer-to-group mapping.
            Empty defaults preserve the existing single-table API.

    Example:
        >>> meta = RaggedPagesMetadata(
        ...     pages_tables=block_tables,
        ...     context_lens=seq_lens,
        ...     query_start_loc=query_locs,
        ...     num_seqs=jnp.array([batch_size]),
        ...     version="v3"
        ... )
    """

    pages_tables: Int[Array, "max_num_reqs max_pages"]
    context_lens: Int[Array, "max_num_reqs"]  # noqa: F821
    query_start_loc: Int[Array, "max_num_reqs_plus_1"]  # noqa: F821
    num_seqs: Int[Array, "max_num_reqs"]  # noqa: F821

    slot_mapping: Int[Array, "..."] | None = None
    position_ids: Int[Array, "num_tokens"] | None = None  # noqa: F821

    request_distribution: Int[Array, "3"] | None = None
    num_kv_update_slices: Int[Array, "1"] | None = None
    spec_recurrent_commit: Int[Array, "2 max_num_reqs"] | None = None
    recurrent_state_indices: Int[Array, "..."] | None = None
    recurrent_commit_lens: Int[Array, "..."] | None = None
    recurrent_read_offset: Int[Array, "..."] | None = None
    # Recurrent slots per request (``W``) of a step that ships ``recurrent_read_offset``; rows of at most ``W`` tokens
    # capture their state after every token into ``g + j``.
    recurrent_slot_group_size: int = field(pytree_node=False, default=1)

    version: str | tp.Literal["v3", "v2"] = field(pytree_node=False, default="v3")

    num_slices_per_kv_cache_update_page: int | None = field(pytree_node=False, default_factory=lambda: None)
    page_size: int = field(pytree_node=False, default=128)
    prefill_chunk_size: int = field(pytree_node=False, default=512)

    # Optional complete per-group payloads: tables and v2 slot mappings must be
    # selected together, as must rebased lengths/positions for windowed groups.
    # Empty defaults keep the single-table API and pytree structure.
    cache_groups: tuple[tp.Self, ...] = field(pytree_node=True, default=())
    layer_to_cache_group: tuple[int, ...] = field(pytree_node=False, default=())

    def for_group(self, group_index: int) -> RaggedPagesMetadata:
        """Return the complete runtime payload for a static cache-group index.

        Group entries use the same metadata class and carry their own page
        tables, slot mappings, page size, positions and lengths. Selecting only
        a table while retaining another group's writes would corrupt the pool.
        The returned payload has no group dispatch attached, so selecting it
        again in a cache view is a no-op.

        Args:
            group_index: Zero-based static group index (not a traced array).

        Returns:
            This metadata for legacy group zero, otherwise the selected payload.

        Raises:
            ValueError: If the group index is invalid or payloads are nested.
        """
        if not self.cache_groups:
            if group_index != 0:
                raise ValueError("Single-table metadata only has cache group zero")
            return self
        if group_index < 0 or group_index >= len(self.cache_groups):
            raise ValueError(f"Invalid cache group index {group_index}")
        selected = self.cache_groups[group_index]
        if selected.cache_groups:
            raise ValueError("Cache-group runtime payloads must not contain nested groups")
        return selected

    def for_layer(self, layer_index: int | None) -> RaggedPagesMetadata:
        """Select matching metadata before both KV writes and attention reads.

        Args:
            layer_index: Static model layer index. Optional for legacy metadata.

        Returns:
            This metadata unchanged for the single-table API, or the layer's
            complete group payload. Registered attention dispatch must use this
            same selection as cache writes.

        Raises:
            ValueError: If grouped metadata has no mapping for the layer.
        """
        if not self.cache_groups:
            return self
        if layer_index is None or layer_index < 0 or layer_index >= len(self.layer_to_cache_group):
            raise ValueError(f"Grouped page metadata has no mapping for layer {layer_index}")
        return self.for_group(self.layer_to_cache_group[layer_index])

    @classmethod
    def create_empty(
        cls,
        num_tokens: int,
        max_num_reqs: int,
        max_pages: int,
        page_size: int = 128,
        version: tp.Literal["v3", "v2"] = "v3",
        num_slices_per_kv_cache_update_page: int | None = None,
    ) -> RaggedPagesMetadata:
        """Create empty metadata with proper shapes for compilation.

        Creates zeroed metadata arrays with the correct shapes, useful for
        JIT compilation where shapes must be known ahead of time. The v2
        ``slot_mapping`` uses the real ``[3, num_slices]`` layout (cache start,
        new-KV start, length per slice) with the same slice padding rule as
        :meth:`RaggedPagesCacheConfig.get_padded_num_slices`.

        Args:
            num_tokens: Maximum token count for batch.
            max_num_reqs: Maximum number of requests.
            max_pages: Maximum pages per request.
            page_size: Tokens per page. Default: 128.
            version: Metadata version ("v2" or "v3"). Default: "v3".
            num_slices_per_kv_cache_update_page: Optional v2 slices-per-update-page
                used to align the padded slice count (and stored on the metadata).

        Returns:
            RaggedPagesMetadata: Empty metadata with proper shapes.
        """
        num_slices = max(1, min(2 * max_num_reqs + num_tokens // page_size, num_tokens))
        if num_slices_per_kv_cache_update_page:
            num_slices = align_to_multiple(num_slices, int(num_slices_per_kv_cache_update_page))
        return cls(
            slot_mapping=jnp.zeros((3, num_slices), dtype=jnp.int32) if version == "v2" else None,
            pages_tables=jnp.zeros((max_num_reqs, max_pages), dtype=jnp.int32),
            context_lens=jnp.zeros([max_num_reqs], dtype=jnp.int32),
            query_start_loc=jnp.zeros([max_num_reqs + 1], dtype=jnp.int32),
            position_ids=jnp.zeros([num_tokens], dtype=jnp.int32),
            num_seqs=jnp.zeros((1,), dtype=jnp.int32),
            request_distribution=jnp.zeros((3,), dtype=jnp.int32) if version == "v3" else None,
            num_kv_update_slices=jnp.zeros((1,), dtype=jnp.int32) if version == "v2" else None,
            spec_recurrent_commit=None,
            num_slices_per_kv_cache_update_page=num_slices_per_kv_cache_update_page,
            page_size=page_size,
            version=version,
        )
