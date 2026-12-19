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

"""MLA-specific ragged page cache with optional DSA indexer page storage."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.jaximus import ImplicitArray
from eformer.loggings import get_logger
from eformer.mpric import DTYPE_TO_STRING_MAP
from eformer.pytree import auto_pytree, field
from jax.sharding import NamedSharding as Ns
from jaxtyping import Array, Float
from spectrax import common_types

from easydel.axis import ATTN_DP, resolve_attention_data_parallel_axis
from easydel.infra.sharding import (
    MeshLike,
    RuntimeShardingResolver,
    coerce_runtime_sharding_resolver,
    is_mpmd_mesh,
    mesh_axis_size,
    normalize_axis_names,
    resolve_stage_cache_mesh,
)

from .._abstracts import zero_fields
from ..budget import cap_paged_cache_pages
from ..ragged_page.cache import (
    HEAD_DIM_ALIGNMENT,
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    align_to_multiple,
    cdiv,
    get_dtype_packing,
    get_num_slices_per_kv_cache_update_page,
)
from ..ragged_page.cache import (
    per_device_hbm_budget_bytes as per_device_hbm_budget_bytes,
)

if tp.TYPE_CHECKING:
    from easydel.layers.quantization._quants import EasyQuantizer
else:
    EasyQuantizer = object

logger = get_logger(__name__)


@auto_pytree
class MLARaggedPagesCacheConfig(RaggedPagesCacheConfig):
    """Configuration for Multi-Latent Attention (MLA) compressed ragged pages cache."""

    indexer_key_dim: int = field(pytree_node=False, default=0)
    indexer_gate_dim: int = field(pytree_node=False, default=0)
    indexer_kpool: int = field(pytree_node=False, default=1)
    _indexer_dtype_str: str = field(pytree_node=False, default="bf16")
    indexer_num_layers: int | None = field(pytree_node=False, default=None)
    indexer_layer_indices: tuple[int, ...] | None = field(pytree_node=False, default=None)
    num_draft_layers: int = field(pytree_node=False, default=0)

    @classmethod
    def _compute_free_hbm(
        cls,
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        hbm_utilization: float,
        largest_allocation_share: float = 1.0,
        reserved_bytes_per_device: int = 0,
    ) -> int:
        """Compute free HBM budget scaled only by the DP page axis (MLA is not KV-head sharded)."""
        return super()._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=runtime_sharding_resolver,
            hbm_utilization=hbm_utilization,
            largest_allocation_share=largest_allocation_share,
            reserved_bytes_per_device=reserved_bytes_per_device,
            include_kv_head_axis=False,
        )

    @classmethod
    def create(
        cls,
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        kvdtype: jnp.dtype,
        num_hidden_layers: int,
        num_kv_heads: int,
        max_model_length: int,
        *,
        kv_lora_rank: int | None = None,
        qk_rope_head_dim: int | None = None,
        kv_head_dim_size: int | None = None,
        k_headdim: int | None = None,
        v_headdim: int | None = None,
        hbm_utilization: float = 0.9,
        page_size: int = 128,
        version: tp.Literal["v1"] = "v1",
        max_cache_tokens: int | None = None,
        indexer_key_dim: int = 0,
        indexer_gate_dim: int = 0,
        indexer_kpool: int = 1,
        indexer_dtype: jnp.dtype | None = None,
        indexer_num_layers: int | None = None,
        indexer_layer_indices: tp.Sequence[int] | None = None,
        num_draft_layers: int = 0,
        reserved_bytes_per_device: int = 0,
    ) -> MLARaggedPagesCacheConfig:
        """Create an MLA ragged-page cache config sized to available HBM."""
        kv_lora_rank = (
            kv_lora_rank if kv_lora_rank is not None else (k_headdim if k_headdim is not None else kv_head_dim_size)
        )
        qk_rope_head_dim = (
            qk_rope_head_dim if qk_rope_head_dim is not None else (v_headdim if v_headdim is not None else 0)
        )

        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("num_kv_heads", num_kv_heads),
            ("max_model_length", max_model_length),
            ("page_size", page_size),
        ):
            if val <= 0:
                raise ValueError(f"`{name}` must be positive")
        if kv_lora_rank is None or kv_lora_rank <= 0:
            raise ValueError("`kv_lora_rank` must be positive")
        if qk_rope_head_dim < 0:
            raise ValueError("`qk_rope_head_dim` must be non-negative")
        if version != "v1":
            raise ValueError(f"MLA ragged cache only supports version='v1', got {version!r}")

        data_parallel_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver))
        if data_parallel_size > 1:
            logger.info(f"Scaling MLA KV page budget by data-parallel page axis: {data_parallel_size=}.")

        bytes_av = jnp.finfo(kvdtype).bits // 8
        kv_dim_padded = align_to_multiple(int(kv_lora_rank), HEAD_DIM_ALIGNMENT) + align_to_multiple(
            int(qk_rope_head_dim), HEAD_DIM_ALIGNMENT
        )
        kv_packing = get_dtype_packing(kvdtype)
        packed_page_tokens = cdiv(page_size, kv_packing) * kv_packing
        page_bytes_per_layer = packed_page_tokens * kv_dim_padded * bytes_av

        if indexer_key_dim < 0 or indexer_gate_dim < 0 or indexer_kpool < 1:
            raise ValueError("indexer dims must be non-negative and indexer_kpool >= 1.")
        if indexer_dtype is None:
            indexer_dtype = kvdtype if jnp.dtype(kvdtype).itemsize >= 2 else jnp.bfloat16
        indexer_page_bytes = 0
        if indexer_key_dim > 0:
            if page_size % indexer_kpool:
                raise ValueError(
                    f"page_size ({page_size}) must be a multiple of indexer_kpool ({indexer_kpool}) "
                    "so indexer pools never straddle a page."
                )
            idx_bytes = jnp.dtype(indexer_dtype).itemsize
            indexer_page_bytes = page_size * (indexer_key_dim + indexer_gate_dim) * idx_bytes
            if indexer_kpool > 1:
                indexer_page_bytes += (page_size // indexer_kpool) * indexer_key_dim * idx_bytes

        if indexer_layer_indices is not None:
            indexer_layer_indices = tuple(sorted({int(i) for i in indexer_layer_indices}))
            if any(not 0 <= i < int(num_hidden_layers) for i in indexer_layer_indices):
                raise ValueError(f"indexer_layer_indices {indexer_layer_indices} must lie in [0, {num_hidden_layers}).")
            if indexer_num_layers is not None and int(indexer_num_layers) != len(indexer_layer_indices):
                raise ValueError(
                    f"indexer_num_layers={indexer_num_layers} disagrees with "
                    f"{len(indexer_layer_indices)} indexer_layer_indices."
                )
            indexer_num_layers = len(indexer_layer_indices)
        indexer_num_layers = max(
            0, min(int(num_hidden_layers if indexer_num_layers is None else indexer_num_layers), int(num_hidden_layers))
        )
        if int(num_draft_layers) < 0:
            raise ValueError(f"num_draft_layers must be non-negative, got {num_draft_layers}.")
        num_draft_layers = int(num_draft_layers)

        page_bytes = (num_hidden_layers + num_draft_layers) * page_bytes_per_layer + (
            indexer_num_layers + num_draft_layers
        ) * indexer_page_bytes
        largest_array_bytes = max(page_bytes_per_layer, indexer_page_bytes if indexer_num_layers else 0)
        free = cls._compute_free_hbm(
            mesh=mesh,
            runtime_sharding_resolver=runtime_sharding_resolver,
            hbm_utilization=hbm_utilization,
            largest_allocation_share=largest_array_bytes / page_bytes,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        num_pages = cap_paged_cache_pages(
            int(free) // int(page_bytes),
            page_size=page_size,
            data_parallel_size=data_parallel_size,
            max_cache_tokens=max_cache_tokens,
        )
        logger.info(
            f"Creating MLARaggedPagesCacheConfig with {num_pages=} {page_bytes=} "
            f"sequence_capacity={int((num_pages * page_size) / 1000)}K"
        )
        return cls(
            num_hidden_layers=num_hidden_layers,
            max_model_length=max_model_length,
            num_kv_heads=num_kv_heads,
            k_headdim=int(kv_lora_rank),
            v_headdim=int(qk_rope_head_dim),
            hbm_utilization=hbm_utilization,
            data_parallel_size=data_parallel_size,
            page_size=page_size,
            num_pages=num_pages,
            max_num_pages_per_req=cdiv(max_model_length, page_size),
            num_slices_per_kv_cache_update_page=get_num_slices_per_kv_cache_update_page(page_bytes_per_layer),
            version="v1",
            _kvdtype_str=DTYPE_TO_STRING_MAP[kvdtype.type if hasattr(kvdtype, "type") else kvdtype],
            indexer_key_dim=int(indexer_key_dim),
            indexer_gate_dim=int(indexer_gate_dim) if indexer_key_dim > 0 else 0,
            indexer_kpool=int(indexer_kpool) if indexer_key_dim > 0 else 1,
            _indexer_dtype_str=DTYPE_TO_STRING_MAP[jnp.dtype(indexer_dtype).type],
            indexer_num_layers=int(indexer_num_layers) if indexer_key_dim > 0 else None,
            indexer_layer_indices=indexer_layer_indices if indexer_key_dim > 0 else None,
            num_draft_layers=num_draft_layers,
        )

    @property
    def has_indexer_pages(self) -> bool:
        return int(self.indexer_key_dim) > 0

    @property
    def indexer_dtype(self) -> jnp.dtype:
        from eformer.mpric import STRING_TO_DTYPE_MAP

        return STRING_TO_DTYPE_MAP[self._indexer_dtype_str]

    def get_indexer_shapes(self) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
        """Return ``(token_pages_shape, pool_pages_shape)``; ``None`` when disabled."""
        if not self.has_indexer_pages:
            return None, None
        token = (self.num_pages, self.page_size, self.indexer_key_dim + self.indexer_gate_dim)
        pool = (
            (self.num_pages, self.page_size // self.indexer_kpool, self.indexer_key_dim)
            if self.indexer_kpool > 1
            else None
        )
        return token, pool

    @property
    def kv_lora_rank(self) -> int:
        return int(self.k_headdim)

    @property
    def qk_rope_head_dim(self) -> int:
        return int(self.v_headdim)

    @property
    def kv_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def kv_dim_padded(self) -> int:
        return align_to_multiple(self.kv_lora_rank, HEAD_DIM_ALIGNMENT) + align_to_multiple(
            self.qk_rope_head_dim, HEAD_DIM_ALIGNMENT
        )

    @property
    def kv_packing(self) -> int:
        return get_dtype_packing(self.kvdtype)

    @property
    def page_size_per_kv_packing(self) -> int:
        return cdiv(int(self.page_size), int(self.kv_packing))

    def get_shape_and_axes(self):
        page_axis = ATTN_DP if self.data_parallel_size > 1 else common_types.EMPTY
        return (
            (self.num_pages, self.page_size_per_kv_packing, self.kv_packing, self.kv_dim_padded),
            [page_axis, common_types.EMPTY, common_types.EMPTY, common_types.EMPTY],
        )


@auto_pytree
class MLARaggedPagesCacheView(RaggedPagesCacheView):
    """Per-layer view into the MLA compressed ragged page cache and optional DSA indexer pages."""

    metadata: MLARaggedPagesCacheConfig
    kv_pages: Float[Array, "num_pages page_size_per_kv_packing kv_packing kv_dim_padded"] | ImplicitArray
    indexer_token_pages: Float[Array, "num_pages page_size indexer_dim"] | None = None
    indexer_pool_pages: Float[Array, "num_pages pools_per_page indexer_key_dim"] | None = None

    @classmethod
    def init(
        cls,
        config: MLARaggedPagesCacheConfig,
        layer_index: int | None = None,
        *,
        mesh: MeshLike | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        quantizer: EasyQuantizer | None = None,
        with_indexer_pages: bool = True,
    ) -> MLARaggedPagesCacheView:
        """Allocate a single-layer MLA cache view with optional paged DSA indexer buffers."""
        from easydel.layers.quantization._quants import EasyQuantizer as EQ

        quantizer = EQ(quantization_config=None) if quantizer is None else quantizer
        mesh = resolve_stage_cache_mesh(mesh)
        runtime_sharding_resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        kv_pages_shape, axes = config.get_shape_and_axes()
        kv_spec = runtime_sharding_resolver.resolve(axes=axes, mode=common_types.MODE_PREFILL, shape=kv_pages_shape)

        with jax.named_scope("easydel-mla-ragged-cache-init"):
            kv_pages = quantizer(
                jnp.zeros(shape=kv_pages_shape, dtype=config.kvdtype, device=Ns(mesh=mesh, spec=kv_spec))
            )

        def _indexer_buf(shape_: tuple[int, ...] | None) -> jax.Array | None:
            if shape_ is None:
                return None
            spec = runtime_sharding_resolver.resolve(
                axes=[axes[0], common_types.EMPTY, common_types.EMPTY], mode=common_types.MODE_PREFILL, shape=shape_
            )
            return jnp.zeros(shape_, dtype=config.indexer_dtype, device=Ns(mesh=mesh, spec=spec))

        token_shape, pool_shape = config.get_indexer_shapes() if with_indexer_pages else (None, None)
        with jax.named_scope("easydel-mla-ragged-indexer-init"):
            indexer_token_pages = _indexer_buf(token_shape)
            indexer_pool_pages = _indexer_buf(pool_shape)

        return cls(
            metadata=config,
            layer_index=layer_index or 0,
            kv_pages=kv_pages,
            runtime_sharding_resolver=runtime_sharding_resolver,
            indexer_token_pages=indexer_token_pages,
            indexer_pool_pages=indexer_pool_pages,
        )

    def reset(self) -> MLARaggedPagesCacheView:
        """Zero latent KV and optional indexer buffers."""
        return zero_fields(self, ("kv_pages", "indexer_token_pages", "indexer_pool_pages"))

    def _resolve_indexer_stage(self, *, expect_sharded: bool):
        resolver = getattr(self, "runtime_sharding_resolver", None)
        if resolver is None:
            return None, None, None
        _, axes = self.metadata.get_shape_and_axes()
        if (axes[0] != common_types.EMPTY) != expect_sharded:
            return None, None, None
        mesh = getattr(resolver, "mesh", None)
        if mesh is None or is_mpmd_mesh(mesh):
            return None, None, None
        mesh = resolve_stage_cache_mesh(mesh)
        if mesh is None or is_mpmd_mesh(mesh):
            return None, None, None
        return resolver, mesh, axes[0]

    def indexer_kernel_mesh(self):
        """Return stage mesh for replicated indexer kernels (DP=1), else ``None``."""
        return self._resolve_indexer_stage(expect_sharded=False)[1]

    def indexer_dp_sharding(self) -> tuple[tp.Any, tuple[str, ...]] | None:
        """Return ``(mesh, page_axis_names)`` for DP-sharded indexer pages, else ``None``."""
        resolver, mesh, page_axis = self._resolve_indexer_stage(expect_sharded=True)
        if resolver is None or mesh is None:
            return None
        spec = resolver.resolve(axes=[page_axis], mode=common_types.MODE_PREFILL, shape=(int(self.metadata.num_pages),))
        names = normalize_axis_names(spec[0] if len(spec) > 0 else None)
        return (mesh, tuple(names)) if names else None

    def constrain_indexer_pages(self, x: jax.Array) -> jax.Array:
        """Pin an indexer page buffer or flat token view to its page-axis allocation sharding."""
        resolver = getattr(self, "runtime_sharding_resolver", None)
        if resolver is None:
            return x
        _, axes = self.metadata.get_shape_and_axes()
        return resolver.shard(x, axes=[axes[0]] + [common_types.EMPTY] * (x.ndim - 1), mode=common_types.MODE_PREFILL)

    def constrain_indexer_rows(self, x: jax.Array) -> jax.Array:
        """Pin per-token update rows to a fully replicated layout."""
        resolver = getattr(self, "runtime_sharding_resolver", None)
        if resolver is None:
            return x
        return resolver.shard(x, axes=[common_types.EMPTY] * x.ndim, mode=common_types.MODE_PREFILL)

    def constrain_indexer_heads(self, x: jax.Array) -> jax.Array:
        """Pin per-head indexer activations ``[T, heads, ...]`` to the head-sharded layout."""
        resolver = getattr(self, "runtime_sharding_resolver", None)
        if resolver is None or x.ndim < 2:
            return x
        mesh = getattr(resolver, "mesh", None)
        if mesh is None or is_mpmd_mesh(mesh):
            return x
        heads = int(x.shape[1])
        spec = resolver.resolve(axes=[common_types.HEAD], mode=common_types.MODE_PREFILL, shape=(heads,))
        size = mesh_axis_size(mesh, normalize_axis_names(spec[0] if len(spec) > 0 else None))
        if size <= 1 or heads % size:
            return x
        axes = [common_types.EMPTY, common_types.HEAD] + [common_types.EMPTY] * (x.ndim - 2)
        return resolver.shard(x, axes=axes, mode=common_types.MODE_PREFILL)

    def flattened_kv_pages(self) -> jax.Array:
        """Materialize and return the compressed KV page buffer."""
        pages = self.kv_pages
        if pages is None:
            raise ValueError("MLA ragged page cache has no KV pages.")
        return tp.cast(Array, pages.materialize() if isinstance(pages, ImplicitArray) else pages)

    @property
    def key_pages(self):
        return self.flattened_kv_pages()

    @property
    def value_pages(self):
        return self.flattened_kv_pages()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(layer_index={self.layer_index}, kv_shape={getattr(self.kv_pages, 'shape', None)})"

    __str__ = __repr__


@auto_pytree
class MLARaggedPagesCache(RaggedPagesCache):
    """Multi-layer container holding one :class:`MLARaggedPagesCacheView` per layer."""

    views: list[MLARaggedPagesCacheView | None]

    @classmethod
    def init_cache(
        cls,
        mesh: MeshLike,
        config: MLARaggedPagesCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver,
        quantizer: EasyQuantizer | None = None,
    ) -> MLARaggedPagesCache:
        """Allocate per-layer MLA ragged page cache views."""
        num_layers = int(config.num_hidden_layers)
        owners: frozenset[int] | None = None
        if config.has_indexer_pages:
            if config.indexer_layer_indices is not None:
                owners = frozenset(int(i) for i in config.indexer_layer_indices)
            elif config.indexer_num_layers is not None and int(config.indexer_num_layers) < num_layers:
                raise ValueError(
                    f"MLA cache config budgets indexer pages for {config.indexer_num_layers} of {num_layers} layers "
                    "but records no owner schedule; pass `indexer_layer_indices` to create(), or build the "
                    "views with MLARaggedPagesCacheView.init(..., with_indexer_pages=...)."
                )
        views = []
        for i in range(num_layers):
            with spx.assign_stage(total=num_layers, current=i):
                views.append(
                    MLARaggedPagesCacheView.init(
                        config=config,
                        layer_index=i,
                        mesh=mesh,
                        runtime_sharding_resolver=runtime_sharding_resolver,
                        quantizer=quantizer,
                        with_indexer_pages=owners is None or i in owners,
                    )
                )
        return cls(views=views)
