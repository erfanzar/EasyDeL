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

"""Unified attention paged KV-cache with separate key and value page buffers."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from eformer.mpric import DTYPE_TO_STRING_MAP
from eformer.pytree import auto_pytree, field
from ejkernel.callib import cdiv
from jax.sharding import NamedSharding as Ns
from jaxtyping import Array, Float
from spectrax import PartitionAxis, common_types

from easydel.axis import ATTN_DP, resolve_attention_data_parallel_axis
from easydel.caching.ragged_page.cache import (
    get_num_slices_per_kv_cache_update_page,
    previous_power_of_2,
)
from easydel.caching.ragged_page.cache import (
    per_device_hbm_budget_bytes as per_device_hbm_budget_bytes,
)
from easydel.caching.ragged_page.utils import kv_cache_update_jax
from easydel.infra.sharding import (
    MeshLike,
    RuntimeShardingResolver,
    axis_index,
    coerce_runtime_sharding_resolver,
    mesh_axis_size,
    resolve_stage_cache_mesh,
)

from .._abstracts import BaseCache, BaseCacheView, PagedCacheConfigBase, unwrap_metadata, zero_fields
from ..budget import compute_paged_cache_budget

if tp.TYPE_CHECKING:
    from easydel.layers.quantization._quants import EasyQuantizer
else:
    EasyQuantizer = object

logger = get_logger(__name__)

EMPTY = common_types.EMPTY
KV_HEAD = common_types.KV_HEAD
MODE_PREFILL = common_types.MODE_PREFILL


def _previous_power_of_2(n: int) -> int:
    return max(1, previous_power_of_2(n))


@auto_pytree
class UnifiedAttentionCacheConfig(PagedCacheConfigBase):
    """Configuration for serving-style unified attention paged KV cache (separate K and V buffers)."""

    num_hidden_layers: int = field(pytree_node=False)
    max_model_length: int = field(pytree_node=False)
    num_kv_heads: int = field(pytree_node=False)
    head_dim: int = field(pytree_node=False)
    hbm_utilization: float = field(pytree_node=False, default=0.9)
    data_parallel_size: int = field(pytree_node=False, default=1)
    page_size: int = field(pytree_node=False, default=128)
    num_pages: int = field(pytree_node=False, default=-1)
    max_num_pages_per_req: int = field(pytree_node=False, default=-1)
    window_aware_max_num_seqs: int = field(pytree_node=False, default=-1)
    window_aware_pages_per_request: int = field(pytree_node=False, default=-1)
    window_aware_max_num_batched_tokens: int = field(pytree_node=False, default=-1)
    num_slices_per_kv_cache_update_page: int = field(pytree_node=False, default=-1)
    version: tp.Literal["v2"] = field(pytree_node=False, default="v2")
    _kvdtype_str: str = field(pytree_node=False, default="bf16")

    @classmethod
    def create(
        cls,
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        kvdtype: jnp.dtype,
        num_hidden_layers: int,
        num_kv_heads: int,
        max_model_length: int,
        head_dim: int,
        *,
        hbm_utilization: float = 0.9,
        page_size: int = 128,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ) -> UnifiedAttentionCacheConfig:
        """Create a :class:`UnifiedAttentionCacheConfig` sized to available HBM."""
        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
            ("page_size", page_size),
            ("max_model_length", max_model_length),
        ):
            if val <= 0:
                raise ValueError(f"`{name}` must be positive")
        data_parallel_size = mesh_axis_size(
            mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver, mode=MODE_PREFILL)
        )
        if data_parallel_size > 1:
            logger.info(f"Scaling KV page budget by data-parallel page axis: {data_parallel_size=}.")

        free = cls._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=runtime_sharding_resolver,
            hbm_utilization=hbm_utilization,
            largest_allocation_share=1.0 / (2 * int(num_hidden_layers)),
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        page_size_bytes = 2 * page_size * num_kv_heads * head_dim * (jnp.finfo(kvdtype).bits // 8)
        page_bytes = num_hidden_layers * page_size_bytes
        budget = compute_paged_cache_budget(
            {idx: page_size_bytes for idx in range(num_hidden_layers)},
            available_bytes=free,
            page_size=page_size,
            data_parallel_size=data_parallel_size,
            max_cache_tokens=max_cache_tokens,
        )
        num_pages = budget.num_pages
        logger.info(
            f"Creating UnifiedAttentionCacheConfig with {num_pages=} {page_bytes=} "
            f"sequence_capacity={int((num_pages * page_size) / 1000)}K"
        )
        return cls(
            num_hidden_layers=num_hidden_layers,
            max_model_length=max_model_length,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hbm_utilization=hbm_utilization,
            data_parallel_size=data_parallel_size,
            page_size=page_size,
            num_pages=num_pages,
            max_num_pages_per_req=cdiv(max_model_length, page_size),
            num_slices_per_kv_cache_update_page=int(
                get_num_slices_per_kv_cache_update_page(int(page_size_bytes), allow_oversized_page=True)
            ),
            _kvdtype_str=DTYPE_TO_STRING_MAP[kvdtype.type if hasattr(kvdtype, "type") else kvdtype],
        )


@auto_pytree
class UnifiedAttentionCacheView(BaseCacheView):
    """Per-layer unified-attention KV view holding separate ``key_cache`` and ``value_cache``."""

    metadata: UnifiedAttentionCacheConfig
    layer_index: int = field(pytree_node=False)
    key_cache: Float[Array, "num_pages page_size num_kv_heads head_dim"]
    value_cache: Float[Array, "num_pages page_size num_kv_heads head_dim"]
    runtime_sharding_resolver: RuntimeShardingResolver = field(
        pytree_node=False,
        default_factory=lambda: coerce_runtime_sharding_resolver(PartitionAxis()),
    )

    @classmethod
    def init(
        cls,
        config: UnifiedAttentionCacheConfig,
        layer_index: int | None = None,
        *,
        mesh: MeshLike | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        quantizer: EasyQuantizer | None = None,
    ) -> UnifiedAttentionCacheView:
        """Allocate separate sharded key and value page buffers for one layer."""
        mesh = resolve_stage_cache_mesh(mesh)
        resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        shape = (config.num_pages, config.page_size, config.num_kv_heads, config.head_dim)
        page_axis = ATTN_DP if config.data_parallel_size > 1 else EMPTY
        sharding = Ns(
            mesh=mesh, spec=resolver.resolve(axes=[page_axis, EMPTY, KV_HEAD, EMPTY], mode=MODE_PREFILL, shape=shape)
        )
        with jax.named_scope("easydel-unified-attention-cache-init"):
            key_cache = jnp.zeros(shape=shape, dtype=config.kvdtype, device=sharding)
            value_cache = jnp.zeros(shape=shape, dtype=config.kvdtype, device=sharding)
        if quantizer is not None and callable(quantizer):
            key_cache, value_cache = quantizer(key_cache), quantizer(value_cache)
        return cls(
            metadata=config,
            layer_index=layer_index or 0,
            key_cache=key_cache,
            value_cache=value_cache,
            runtime_sharding_resolver=resolver,
        )

    def reset(self) -> UnifiedAttentionCacheView:
        """Zero both key and value page buffers."""
        return zero_fields(self, ("key_cache", "value_cache"))

    def concatenate_to_cache(
        self,
        key: Float[Array, "batch seq_len num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len num_kv_heads head_dim"],
        cache_metadata: tp.Any,
    ) -> UnifiedAttentionCacheView:
        """Write new KV pairs using v2-style ``slot_mapping`` and ``num_kv_update_slices``."""
        cache_metadata = unwrap_metadata(cache_metadata, "ragged")
        if hasattr(cache_metadata, "for_layer"):
            cache_metadata = cache_metadata.for_layer(self.layer_index)
        if cache_metadata.slot_mapping is None or cache_metadata.num_kv_update_slices is None:
            raise ValueError("UnifiedAttentionCacheView requires v2-style `slot_mapping` and `num_kv_update_slices`.")

        key_tokens = key.reshape(-1, *key.shape[-2:]).astype(self.key_cache.dtype)
        value_tokens = value.reshape(-1, *value.shape[-2:]).astype(self.value_cache.dtype)
        dp_axis = resolve_attention_data_parallel_axis(self.runtime_sharding_resolver, mode=MODE_PREFILL)
        use_shardmap = max(1, int(getattr(self.metadata, "data_parallel_size", 1))) > 1

        def _update_pages(new_tokens, slot_mapping, pages, num_update_slices):
            org = pages.shape
            updated = kv_cache_update_jax(
                new_tokens,
                slot_mapping,
                pages.reshape(-1, *org[-2:]),
                num_update_slices,
                page_size=int(cache_metadata.page_size),
                page_shard_index=axis_index(dp_axis) if use_shardmap else jnp.int32(0),
            )
            return updated.reshape(org)

        if use_shardmap:
            resolve = self.runtime_sharding_resolver.resolve
            _update_pages = jax.shard_map(
                _update_pages,
                in_specs=(
                    resolve([EMPTY, KV_HEAD, EMPTY], mode=MODE_PREFILL, shape=key_tokens.shape),
                    resolve([EMPTY, EMPTY], mode=MODE_PREFILL, shape=cache_metadata.slot_mapping.shape),
                    resolve([ATTN_DP, EMPTY, KV_HEAD, EMPTY], mode=MODE_PREFILL, shape=self.key_cache.shape),
                    resolve([EMPTY], mode=MODE_PREFILL, shape=cache_metadata.num_kv_update_slices.shape),
                ),
                out_specs=resolve([ATTN_DP, EMPTY, KV_HEAD, EMPTY], mode=MODE_PREFILL, shape=self.key_cache.shape),
                mesh=resolve_stage_cache_mesh(self.runtime_sharding_resolver.mesh, arr=self.key_cache),
                check_vma=False,
            )

        return self.replace(
            key_cache=_update_pages(
                key_tokens, cache_metadata.slot_mapping, self.key_cache, cache_metadata.num_kv_update_slices
            ),
            value_cache=_update_pages(
                value_tokens, cache_metadata.slot_mapping, self.value_cache, cache_metadata.num_kv_update_slices
            ),
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(layer_index={self.layer_index}, "
            f"key_cache_shape={getattr(self.key_cache, 'shape', None)}, "
            f"value_cache_shape={getattr(self.value_cache, 'shape', None)})"
        )

    __str__ = __repr__


@auto_pytree
class UnifiedAttentionCache(BaseCache):
    """Multi-layer unified attention paged KV cache container."""

    views: list[UnifiedAttentionCacheView | None]

    @classmethod
    def init_cache(
        cls,
        *,
        mesh: MeshLike,
        config: UnifiedAttentionCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver,
        quantizer: EasyQuantizer | None = None,
    ) -> UnifiedAttentionCache:
        """Allocate per-layer unified attention cache views."""
        views = []
        for i in range(config.num_hidden_layers):
            with spx.assign_stage(total=config.num_hidden_layers, current=i):
                views.append(
                    UnifiedAttentionCacheView.init(
                        config=config,
                        layer_index=i,
                        mesh=mesh,
                        runtime_sharding_resolver=runtime_sharding_resolver,
                        quantizer=quantizer,
                    )
                )
        return cls(views=views)
