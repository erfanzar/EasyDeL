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

"""Ragged/paged KV-cache implementation (v2 slot-mapped and v3 packed formats)."""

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
    axis_index,
    coerce_runtime_sharding_resolver,
    mesh_axis_size,
    mesh_matches,
    resolve_stage_cache_mesh,
)
from easydel.utils.helpers import check_bool_flag

from .._abstracts import BaseCache, BaseCacheView, OperationsMetadata, PagedCacheConfigBase, unwrap_metadata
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
HEAD_DIM_ALIGNMENT = 128
KV_PAIRED_HEAD_DIM = 64
KV_UPDATE_WINDOW_BYTES = 16 * 1024 * 1024
MAX_SLICES_PER_UPDATE_PAGE = 64
_VIEW_BASE_FIELDS = frozenset({"metadata", "layer_index", "kv_pages", "runtime_sharding_resolver"})


def previous_power_of_2(n: int) -> int:
    """Return the largest power of 2 <= ``n``, or 0 if ``n <= 0``."""
    return 0 if n <= 0 else 1 << (n.bit_length() - 1)


def get_num_slices_per_kv_cache_update_page(page_size_bytes: int, *, allow_oversized_page: bool = False) -> int:
    """Return power-of-2 slice count fitting in the 16 MiB update window (capped at 64)."""
    if page_size_bytes <= 0:
        raise ValueError("page_size_bytes must be positive")
    n = KV_UPDATE_WINDOW_BYTES // page_size_bytes
    if n <= 0:
        if allow_oversized_page:
            return 1
        raise ValueError("Number of slices should be positive")
    return min(previous_power_of_2(n), MAX_SLICES_PER_UPDATE_PAGE)


def get_dtype_packing(dtype: jnp.dtype) -> int:
    """Return elements per 32-bit storage word for ``dtype``."""
    bits = jnp.finfo(dtype).bits
    if 32 % bits != 0:
        raise ValueError(f"The bit width must be divisible by 32, but got bits={bits}, dtype={dtype}")
    return 32 // bits


def align_to_multiple(value: int, multiple: int) -> int:
    """Round ``value`` up to the nearest multiple of ``multiple``."""
    return cdiv(value, multiple) * multiple


def kv_pair_shares_head_dim_axis(k_headdim: int) -> bool:
    """Whether v3 concatenates K and V into the 128-wide head-dim axis (``k_headdim == 64``)."""
    return int(k_headdim) == KV_PAIRED_HEAD_DIM


def _storage_num_combined_kv_heads_for_dtype(num_kv_heads: int, k_headdim: int, kvdtype: jnp.dtype) -> int:
    packing = get_dtype_packing(kvdtype)
    raw = num_kv_heads if kv_pair_shares_head_dim_axis(k_headdim) else num_kv_heads * 2
    return align_to_multiple(raw, packing)


def canonicalize_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Normalize dtype objects, classes, and strings to a ``jnp.dtype``."""
    return jnp.dtype(dtype)


def dtype_to_string(dtype: jnp.dtype) -> str:
    """Convert a dtype to its stable eformer cache-config string representation."""
    dtype = canonicalize_dtype(dtype)
    return DTYPE_TO_STRING_MAP.get(dtype, str(jnp.dtype(dtype)))


def _select_compatible_v3_kv_cache_dtype(
    kvdtype: jnp.dtype,
    *,
    num_kv_heads: int,
    k_headdim: int,
    kv_head_shards: int,
) -> jnp.dtype:
    kvdtype = canonicalize_dtype(kvdtype)
    if kv_head_shards <= 1:
        return kvdtype

    def _can_shard(dtype: jnp.dtype) -> tuple[bool, int]:
        packing = get_dtype_packing(dtype)
        groups = _storage_num_combined_kv_heads_for_dtype(num_kv_heads, k_headdim, dtype) // packing
        if groups % kv_head_shards != 0:
            return False, groups
        local = (groups // kv_head_shards) * packing
        return local > 0 and local % 2 == 0, groups

    ok, storage_groups = _can_shard(kvdtype)
    if ok:
        return kvdtype

    for candidate in (jnp.bfloat16, jnp.float32):
        if candidate != kvdtype and _can_shard(candidate)[0]:
            logger.warning(
                "Upcasting ragged-page v3 KV cache dtype from %s to %s because "
                "packed storage groups (%d) cannot be split into whole K/V pairs "
                "across kv_head shards (%d).",
                dtype_to_string(kvdtype),
                dtype_to_string(candidate),
                storage_groups,
                kv_head_shards,
            )
            return canonicalize_dtype(candidate)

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
    """Resolve storage dtype and effective KV-head shard count (falling back to replication when needed)."""
    kvdtype = canonicalize_dtype(kvdtype)
    kv_head_shards = max(1, int(kv_head_shards))
    if kv_head_shards <= 1:
        return kvdtype, 1

    if version == "v3":
        try:
            resolved = _select_compatible_v3_kv_cache_dtype(
                kvdtype,
                num_kv_heads=int(num_kv_heads),
                k_headdim=int(k_headdim),
                kv_head_shards=kv_head_shards,
            )
            if resolved != kvdtype and jnp.finfo(kvdtype).bits < jnp.finfo(resolved).bits:
                logger.warning(
                    "Replicating ragged-page v3 KV cache across the kv-head axis to preserve requested "
                    "dtype %s; sharding across %s KV-head shards would widen storage to %s.",
                    dtype_to_string(kvdtype),
                    kv_head_shards,
                    dtype_to_string(resolved),
                )
                return kvdtype, 1
            return resolved, kv_head_shards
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


def _pad_v3_kv_heads_to_shards(num_kv_heads: int, kv_head_shards: int) -> int:
    num_kv_heads, kv_head_shards = int(num_kv_heads), max(1, int(kv_head_shards))
    if kv_head_shards <= 1 or num_kv_heads >= kv_head_shards or kv_head_shards % num_kv_heads != 0:
        return num_kv_heads
    return kv_head_shards


def resolve_v3_kv_head_layout(
    kvdtype: jnp.dtype,
    *,
    logical_num_kv_heads: int,
    k_headdim: int,
    physical_kv_head_shards: int,
) -> tuple[jnp.dtype, int, int]:
    """Resolve v3 storage dtype, effective shard count, and physical KV-head width."""
    padded = _pad_v3_kv_heads_to_shards(logical_num_kv_heads, physical_kv_head_shards)
    resolved_dtype, effective_shards = resolve_ragged_cache_layout(
        kvdtype,
        version="v3",
        num_kv_heads=padded,
        k_headdim=k_headdim,
        kv_head_shards=physical_kv_head_shards,
    )
    return resolved_dtype, effective_shards, (logical_num_kv_heads if effective_shards == 1 else padded)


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
    """Return byte size of one aligned/packed v3 KV cache page."""
    padded_head_size = align_to_multiple(head_size, HEAD_DIM_ALIGNMENT)
    combined = _storage_num_combined_kv_heads_for_dtype(num_kv_heads, head_size, kv_cache_dtype)
    return page_size * combined * padded_head_size * jnp.finfo(kv_cache_dtype).bits // 8


def per_device_hbm_budget_bytes(
    util: float = 0.9,
    mode: str = "free",
    safety_margin: int = 256 << 20,
    mesh: tp.Any = None,
    largest_allocation_share: float = 1.0,
    reserved_bytes: int = 0,
) -> int:
    """Compute available per-device HBM bytes for cache allocation, agreed across ``mesh`` processes."""
    share = float(largest_allocation_share)
    if not 0.0 < share <= 1.0:
        raise ValueError(f"largest_allocation_share must be in (0, 1], got {largest_allocation_share}")
    reserved = max(0, int(reserved_bytes))
    budgets: list[int] = []
    for d in jax.local_devices():
        try:
            s = d.memory_stats()
        except Exception:
            continue
        if not s:
            continue
        limit = s.get("bytes_limit") or s.get("bytes_reservable_limit") or s.get("bytes_total")
        if limit is None:
            continue
        used = max(s.get("bytes_in_use", 0), s.get("bytes_reserved", 0))
        free = max(0, int(limit) - int(used) - reserved)
        if mode == "free":
            usable = max(0, int(free * float(util)) - safety_margin)
            largest_free = s.get("largest_free_block_bytes")
            if largest_free is not None:
                effective_largest_free = int(largest_free)
                pool_bytes = s.get("pool_bytes")
                if pool_bytes is not None and 0 <= int(pool_bytes) < int(limit):
                    # Under dynamic GPU BFC growth (e.g. XLA_PYTHON_CLIENT_PREALLOCATE=false),
                    # largest_free_block_bytes only reflects free chunks inside the currently
                    # mapped pool arena (pool_bytes) and excludes unmapped device headroom.
                    effective_largest_free = max(effective_largest_free, int(limit) - int(pool_bytes))
                block = max(0, int(max(0, effective_largest_free - reserved) * float(util)) - safety_margin)
                usable = (
                    min(usable, int(block / share)) if (share < 1.0 and block * 5 < usable * 4) else min(usable, block)
                )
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
class RaggedPagesCacheConfig(PagedCacheConfigBase):
    """Static configuration for paged attention KV caches (v2 and v3 layouts)."""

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
        """Create a :class:`RaggedPagesCacheConfig` sized to available HBM."""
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
        kv_head_dim_size = k_headdim if kv_head_dim_size is None else kv_head_dim_size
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
            largest_allocation_share=1.0 / max(1, int(num_hidden_layers)),
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        v3_page_bytes = get_page_size_bytes(
            page_size=page_size, num_kv_heads=num_kv_heads, head_size=k_headdim, kv_cache_dtype=kvdtype
        )
        kv_page_bytes_per_layer = (
            v3_page_bytes
            if version == "v3"
            else 2 * page_size * num_kv_heads * k_headdim * (jnp.finfo(kvdtype).bits // 8)
        )
        page_bytes_per_layer = (
            kv_page_bytes_per_layer + max(0, int(extra_replicated_page_bytes_per_layer)) * effective_kv_head_shards
        )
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
        if version not in ("v3", "v2"):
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
            num_slices_per_kv_cache_update_page=get_num_slices_per_kv_cache_update_page(v3_page_bytes),
            version=version,
            _kvdtype_str=dtype_to_string(kvdtype),
        )

    @property
    def kv_head_packing(self) -> int:
        return get_dtype_packing(self.kvdtype)

    @property
    def storage_num_combined_kv_heads(self) -> int:
        return _storage_num_combined_kv_heads_for_dtype(self.num_kv_heads, self.k_headdim, self.kvdtype)

    @property
    def storage_num_kv_groups(self) -> int:
        return self.storage_num_combined_kv_heads // self.kv_head_packing

    @property
    def storage_head_dim(self) -> int:
        return (
            HEAD_DIM_ALIGNMENT
            if self.k_headdim == KV_PAIRED_HEAD_DIM
            else align_to_multiple(self.k_headdim, HEAD_DIM_ALIGNMENT)
        )

    def get_shape_and_axes(self):
        """Return ``(kv_pages_shape, sharding_axes)`` for v2 or v3 layout."""
        page_axis = ATTN_DP if self.data_parallel_size > 1 else EMPTY
        kv_head_axis = common_types.HEAD if self.kv_head_shards > 1 else EMPTY
        if self.version == "v3":
            return (
                (
                    self.num_pages,
                    self.page_size,
                    self.storage_num_kv_groups,
                    self.kv_head_packing,
                    self.storage_head_dim,
                ),
                [page_axis, EMPTY, kv_head_axis, EMPTY, EMPTY],
            )
        if self.version == "v2":
            return (
                (self.num_pages, self.page_size, self.num_kv_heads * 2, self.k_headdim),
                [page_axis, EMPTY, kv_head_axis, EMPTY],
            )
        raise ValueError(f"got unknown version {self.version} it should be v3/v2.")

    @property
    def is_v3(self) -> bool:
        return self.version == "v3"

    @property
    def is_v2(self) -> bool:
        return self.version == "v2"


@auto_pytree
class RaggedPagesCacheView(BaseCacheView):
    """Per-layer view into the paged KV cache."""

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
        """Hook for subclasses allocating TP-replicated per-page sidecar buffers."""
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
        quantizer: EasyQuantizer | None = None,
    ) -> RaggedPagesCacheView:
        """Allocate zeroed KV pages sharded according to ``config`` and ``runtime_sharding_resolver``."""
        from easydel.layers.quantization._quants import EasyQuantizer as EQ

        quantizer = EQ(quantization_config=None) if quantizer is None else quantizer
        mesh = resolve_stage_cache_mesh(mesh)
        runtime_sharding_resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        kv_pages_shape, axes = config.get_shape_and_axes()
        spec = runtime_sharding_resolver.resolve(axes=axes, mode=MODE_PREFILL, shape=kv_pages_shape)
        with jax.named_scope("easydel-paged-attention-cache-init"):
            kv_pages = quantizer(jnp.zeros(shape=kv_pages_shape, dtype=config.kvdtype, device=Ns(mesh=mesh, spec=spec)))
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

    def reset(self) -> RaggedPagesCacheView:
        """Return this view with its KV pages zeroed."""
        return self.replace(kv_pages=jnp.zeros_like(self.kv_pages))

    def concatenate_to_cache(
        self,
        key: Float[Array, "batch seq_len num_key_heads head_dim"],
        value: Float[Array, "batch seq_len num_value_heads head_dim"],
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    ) -> RaggedPagesCacheView:
        """Write new KV pairs into paged storage (v2 updates here; v3 writes inside the attention kernel)."""
        cache_metadata = unwrap_metadata(cache_metadata, "ragged")
        if hasattr(cache_metadata, "for_layer"):
            cache_metadata = cache_metadata.for_layer(self.layer_index)
        if not self.metadata.is_v2:
            return self

        num_kv_heads, head_size = key.shape[2], key.shape[3]
        key = key.reshape(-1, num_kv_heads, head_size).astype(self.kv_pages.dtype)
        value = value.reshape(-1, num_kv_heads, head_size).astype(self.kv_pages.dtype)
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1)))
        use_kernel = jax.default_backend() == "tpu" and PERMITTED_KV_KERNELS
        if head_size != 128 and use_kernel:
            use_kernel, use_shardmap = False, True
        else:
            use_shardmap = use_kernel or dp_size > 1
        dp_axis = resolve_attention_data_parallel_axis(self.runtime_sharding_resolver, mode=MODE_PREFILL)

        def _update_fn(kv, slots, pages, num_update_slices):
            orgshape = pages.shape
            pages = pages.reshape(-1, *orgshape[2:])
            shard_idx = axis_index(dp_axis) if (dp_size > 1 and use_shardmap) else jnp.int32(0)
            if use_kernel:
                pages = kv_cache_update(
                    kv,
                    slots,
                    pages,
                    num_update_slices,
                    page_size=cache_metadata.page_size,
                    slices_per_processing_page=cache_metadata.num_slices_per_kv_cache_update_page,
                    page_shard_index=shard_idx,
                )
            else:
                pages = kv_cache_update_jax(
                    kv, slots, pages, num_update_slices, page_size=cache_metadata.page_size, page_shard_index=shard_idx
                )
            return pages.reshape(*orgshape)

        if use_shardmap:
            resolve = self.runtime_sharding_resolver.resolve
            page_axis = ATTN_DP if dp_size > 1 else EMPTY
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
        return self.replace(
            kv_pages=_update_fn(kvs, cache_metadata.slot_mapping, self.kv_pages, cache_metadata.num_kv_update_slices)
        )

    def flattened_kv_pages(self) -> Float[Array, "num_pages page_size num_kv_heads_x2 head_dim"] | ImplicitArray:
        """Return KV pages flattened to 4D ``[num_pages, page_size, combined_kv_heads, head_dim]``."""
        if self.metadata.is_v2:
            return self.kv_pages
        pages = self.kv_pages.materialize() if isinstance(self.kv_pages, ImplicitArray) else self.kv_pages
        return pages.reshape(pages.shape[0], pages.shape[1], pages.shape[2] * pages.shape[3], pages.shape[4])

    @property
    def key_pages(self) -> Float[Array, "num_pages page_size num_kv_heads head_dim"]:
        flat = self.flattened_kv_pages()
        if self.metadata.is_v3 and kv_pair_shares_head_dim_axis(self.metadata.k_headdim):
            return flat[..., : self.metadata.k_headdim]
        return flat[:, :, 0::2, :]

    @property
    def value_pages(self) -> Float[Array, "num_pages page_size num_kv_heads head_dim"]:
        flat = self.flattened_kv_pages()
        if self.metadata.is_v3 and kv_pair_shares_head_dim_axis(self.metadata.k_headdim):
            return flat[..., self.metadata.k_headdim : self.metadata.k_headdim + self.metadata.v_headdim]
        return flat[:, :, 1::2, :]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(layer_index={self.layer_index}, kv_shape={self.key_pages.shape})"

    __str__ = __repr__


@auto_pytree
class RaggedPagesCache(BaseCache):
    """Multi-layer container holding one :class:`RaggedPagesCacheView` per layer."""

    views: list[RaggedPagesCacheView | None]

    @classmethod
    def init_cache(
        cls,
        mesh: MeshLike,
        config: RaggedPagesCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver,
        quantizer: EasyQuantizer | None = None,
    ) -> RaggedPagesCache:
        """Allocate per-layer paged KV cache views under ``spx.assign_stage`` scopes."""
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

    def __repr__(self) -> str:
        idx = self.views[-1]
        kv_shape = getattr(getattr(idx, "kv_pages", None), "shape", "Uninitialized")
        return f"{self.__class__.__name__}(\n  kv_pages={kv_shape},\n  num_layers={len(self.views)},\n)"

    __str__ = __repr__

    def to_pure(self) -> tuple[list[dict[str, tp.Any]], RaggedPagesCacheConfig | None]:
        """Serialize views to plain Python dicts and shared metadata."""
        cache_data: list[dict[str, tp.Any]] = []
        metadata: RaggedPagesCacheConfig | None = None
        for view in self.views:
            if view is None:
                cache_data.append({"is_none": True})
            else:
                if metadata is None:
                    metadata = view.metadata
                extra = {
                    f.name: getattr(view, f.name) for f in dataclasses.fields(view) if f.name not in _VIEW_BASE_FIELDS
                }
                cache_data.append(
                    {
                        "is_none": False,
                        "kv_pages": view.kv_pages,
                        "layer_index": view.layer_index,
                        "view_class": type(view),
                        "extra_fields": extra,
                    }
                )
        return cache_data, metadata

    @classmethod
    def from_pure(
        cls,
        cache_data: list[dict[str, tp.Any]],
        metadata: RaggedPagesCacheConfig | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
    ) -> RaggedPagesCache:
        """Reconstruct a :class:`RaggedPagesCache` from :meth:`to_pure` output."""
        pm = coerce_runtime_sharding_resolver(runtime_sharding_resolver)
        views: list[RaggedPagesCacheView | None] = [
            None
            if d.get("is_none", False)
            else d.get("view_class", RaggedPagesCacheView)(
                kv_pages=d["kv_pages"],
                metadata=metadata,
                layer_index=d.get("layer_index", 0),
                runtime_sharding_resolver=pm,
                **d.get("extra_fields", {}),
            )
            for d in cache_data
        ]
        return cls(views=views)

    def insert(self, other: RaggedPagesCache, slot: int) -> RaggedPagesCache:
        """Copy pages from ``other`` into ``self`` starting at page index ``slot``."""
        new_views: list[RaggedPagesCacheView | None] = []
        for sv, ov in zip(self.views, other.views, strict=False):
            if sv is None or ov is None:
                new_views.append(sv)
                continue
            updates: dict[str, tp.Any] = {
                "kv_pages": jax.lax.dynamic_update_slice(
                    sv.kv_pages, ov.kv_pages, (slot,) + (0,) * (sv.kv_pages.ndim - 1)
                )
            }
            for f in dataclasses.fields(sv):
                if f.name in _VIEW_BASE_FIELDS:
                    continue
                target, source = getattr(sv, f.name), getattr(ov, f.name, None)
                if (
                    isinstance(target, jax.Array)
                    and isinstance(source, jax.Array)
                    and target.ndim > 0
                    and source.ndim == target.ndim
                    and target.shape[1:] == source.shape[1:]
                ):
                    updates[f.name] = jax.lax.dynamic_update_slice(target, source, (slot,) + (0,) * (target.ndim - 1))
            new_views.append(sv.replace(**updates))
        return RaggedPagesCache(views=new_views)


@auto_pytree(max_print_length=3000)
class RaggedPagesMetadata:
    """Per-step runtime metadata for paged attention kernels (v2 and v3)."""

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
    recurrent_slot_group_size: int = field(pytree_node=False, default=1)
    version: str | tp.Literal["v3", "v2"] = field(pytree_node=False, default="v3")
    num_slices_per_kv_cache_update_page: int | None = field(pytree_node=False, default_factory=lambda: None)
    page_size: int = field(pytree_node=False, default=128)
    prefill_chunk_size: int = field(pytree_node=False, default=512)
    cache_groups: tuple[tp.Self, ...] = field(pytree_node=True, default=())
    layer_to_cache_group: tuple[int, ...] = field(pytree_node=False, default=())

    def for_group(self, group_index: int) -> RaggedPagesMetadata:
        """Select the complete runtime payload for static cache group ``group_index``."""
        if not self.cache_groups:
            if group_index != 0:
                raise ValueError("Single-table metadata only has cache group zero")
            return self
        if not 0 <= group_index < len(self.cache_groups):
            raise ValueError(f"Invalid cache group index {group_index}")
        selected = self.cache_groups[group_index]
        if selected.cache_groups:
            raise ValueError("Cache-group runtime payloads must not contain nested groups")
        return selected

    def for_layer(self, layer_index: int | None) -> RaggedPagesMetadata:
        """Select matching runtime payload for ``layer_index`` before KV writes or attention reads."""
        if not self.cache_groups:
            return self
        if layer_index is None or not 0 <= layer_index < len(self.layer_to_cache_group):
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
        """Create zeroed metadata with static compilation shapes."""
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
