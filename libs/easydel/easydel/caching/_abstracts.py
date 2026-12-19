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

"""Abstract base classes and shared helpers for EasyDeL caching systems."""

from __future__ import annotations

import sys
import typing as tp
from abc import ABC, abstractmethod
from collections.abc import Sequence

from eformer.loggings import get_logger
from eformer.pytree import auto_pytree

logger = get_logger(__name__)


def axis_names_tuple(entry: tp.Any) -> tuple[str, ...]:
    """Normalize a ``PartitionSpec`` axis entry into a tuple of mesh axis names."""
    if entry is None:
        return ()
    return (entry,) if isinstance(entry, str) else tuple(entry)


def without_partition_axes(entry: tp.Any, drop: tuple[str, ...]) -> tp.Any:
    """Return a ``PartitionSpec`` axis entry with any mesh axis names in ``drop`` removed."""
    if entry is None or not drop:
        return entry
    kept = tuple(name for name in axis_names_tuple(entry) if name not in drop)
    if not kept:
        return None
    return kept[0] if isinstance(entry, str) else kept


def zero_fields(
    obj: tp.Any,
    zero_names: tp.Sequence[str],
    *,
    neg_one_names: tp.Sequence[str] = (),
    neg_inf_names: tp.Sequence[str] = (),
) -> tp.Any:
    """Return ``obj.replace(...)`` with non-None tensor fields reset to 0 / -1 / -inf."""
    from jax import numpy as jnp

    updates: dict[str, tp.Any] = {}
    for name in zero_names:
        val = getattr(obj, name)
        if val is None:
            updates[name] = None
        elif isinstance(val, tuple):
            updates[name] = tuple(jnp.zeros_like(x) for x in val)
        else:
            updates[name] = jnp.zeros_like(val)
    for name in neg_one_names:
        val = getattr(obj, name)
        updates[name] = None if val is None else jnp.full_like(val, -1)
    for name in neg_inf_names:
        val = getattr(obj, name)
        updates[name] = None if val is None else jnp.full_like(val, -jnp.inf)
    return obj.replace(**updates)


def masked_reset_fields(
    obj: tp.Any,
    reset_mask: tp.Any,
    zero_names: tp.Sequence[str],
    *,
    neg_inf_names: tp.Sequence[str] = (),
    pos_field: str = "cache_position",
) -> tp.Any:
    """Reset batch rows selected by ``reset_mask`` on ``obj`` inside ``jit``/``scan``."""
    from jax import numpy as jnp

    pos = getattr(obj, pos_field)
    batch = pos.shape[0]
    keep = ~reset_mask.astype(jnp.bool_)

    def _masked(val: tp.Any, fill: float) -> tp.Any:
        if val is None:
            return None
        mask = keep.reshape((batch,) + (1,) * (val.ndim - 1))
        return jnp.where(mask, val, jnp.full((), fill, dtype=val.dtype))

    updates: dict[str, tp.Any] = {pos_field: jnp.where(keep, pos, 0)}
    for name in zero_names:
        updates[name] = _masked(getattr(obj, name), 0)
    for name in neg_inf_names:
        updates[name] = _masked(getattr(obj, name), -jnp.inf)
    return obj.replace(**updates)


@auto_pytree
class BaseCacheConfig(ABC):
    """Abstract base class defining static configuration metadata for a cache."""

    @classmethod
    @abstractmethod
    def create(cls, *args, **kwargs) -> BaseCacheConfig:
        """Validate parameters and construct a cache configuration instance."""
        pass


class PagedCacheConfigBase(BaseCacheConfig):
    """Shared paged-cache configuration helpers (HBM budgeting, dtype, seq/slice caps).

    Subclasses remain responsible for declaring their own ``@auto_pytree`` fields
    so pytree field order and structure stay unchanged.
    """

    @classmethod
    def _compute_free_hbm(
        cls,
        mesh: tp.Any,
        runtime_sharding_resolver: tp.Any,
        hbm_utilization: float,
        kv_head_shards: int | None = None,
        largest_allocation_share: float = 1.0,
        reserved_bytes_per_device: int = 0,
        *,
        include_kv_head_axis: bool = True,
    ) -> int:
        """Compute available HBM bytes scaled across the mesh's KV-head and DP page axes."""
        from spectrax import common_types

        from easydel.axis import resolve_attention_data_parallel_axis
        from easydel.infra.sharding import mesh_axis_size

        mod = sys.modules.get(cls.__module__)
        budget_fn = getattr(mod, "per_device_hbm_budget_bytes", None)
        if budget_fn is None:
            from .ragged_page.cache import per_device_hbm_budget_bytes as budget_fn
        dp_axis_fn = getattr(mod, "resolve_attention_data_parallel_axis", resolve_attention_data_parallel_axis)

        budget = budget_fn(
            hbm_utilization,
            mode="free",
            mesh=mesh,
            largest_allocation_share=largest_allocation_share,
            reserved_bytes=reserved_bytes_per_device,
        )
        page_axis_size = mesh_axis_size(mesh, dp_axis_fn(runtime_sharding_resolver, mode=common_types.MODE_PREFILL))
        if not include_kv_head_axis:
            available_alloc = budget * page_axis_size
            logger.info(f"{page_axis_size=} {budget=} {available_alloc=} {hbm_utilization=}")
            return available_alloc

        physical_kv_head_axis = runtime_sharding_resolver.paxis.kv_head_axis
        physical_kv_head_size = mesh_axis_size(mesh, physical_kv_head_axis)
        kv_head_size = physical_kv_head_size if kv_head_shards is None else max(1, int(kv_head_shards))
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

    @property
    def kvdtype(self) -> tp.Any:
        """Return the JAX dtype for KV cache storage."""
        from eformer.mpric import STRING_TO_DTYPE_MAP

        return STRING_TO_DTYPE_MAP[self._kvdtype_str]

    def get_max_num_seqs(self) -> int:
        """Estimate maximum concurrent sequences from max model length, page size, and DP size."""
        from ejkernel.callib import cdiv

        if getattr(self, "window_aware_max_num_seqs", -1) > 0:
            return int(self.window_aware_max_num_seqs)
        num_page_per_req = cdiv(self.max_model_length, self.page_size)
        per_rank_cap = 1024 * 1024 // 2 // num_page_per_req // 4
        return per_rank_cap * max(1, int(getattr(self, "data_parallel_size", 1) or 1))

    def get_padded_num_slices(
        self,
        num_tokens: int | None = None,
        max_num_reqs: int | None = None,
    ) -> int:
        """Compute v2 slot-mapping padded slice count aligned to ``num_slices_per_kv_cache_update_page``."""
        if num_tokens is None or num_tokens <= 0:
            max_toks = getattr(self, "max_num_tokens", -1)
            num_tokens = max_toks if max_toks > 0 else self.max_model_length
        if max_num_reqs is None or max_num_reqs <= 0:
            max_reqs = getattr(self, "max_num_reqs", -1)
            max_num_reqs = max_reqs if max_reqs > 0 else self.get_max_num_seqs()
        padded = min(2 * int(max_num_reqs) + int(num_tokens) // int(self.page_size), int(num_tokens))
        slices_per_page = max(1, int(self.num_slices_per_kv_cache_update_page))
        return int(((padded + slices_per_page - 1) // slices_per_page) * slices_per_page)


@auto_pytree
class BaseRunTimeMetadata:
    """Base class for per-step runtime cache metadata."""


@auto_pytree
class OperationsMetadata(BaseRunTimeMetadata):
    """Unified runtime metadata wrapper across transformer, hybrid, ragged, and recurrent caches."""

    transformer: tp.Any | None = None
    hybrid: tp.Any | None = None
    ragged: tp.Any | None = None
    recurrent: tp.Any | None = None

    @classmethod
    def wrap(cls, metadata: tp.Any) -> OperationsMetadata | None:
        """Wrap a concrete runtime metadata object in :class:`OperationsMetadata`."""
        if metadata is None or isinstance(metadata, cls):
            return metadata

        from .hybrid.cache import HybridMetadata
        from .ragged_page.cache import RaggedPagesMetadata
        from .recurrent.cache import RecurrentMetadata
        from .transformer.cache import TransformerMetadata

        for field_name, meta_cls in (
            ("transformer", TransformerMetadata),
            ("hybrid", HybridMetadata),
            ("ragged", RaggedPagesMetadata),
            ("recurrent", RecurrentMetadata),
        ):
            if isinstance(metadata, meta_cls):
                return cls(**{field_name: metadata})
        raise TypeError(f"Cannot wrap {type(metadata).__name__} in OperationsMetadata.")

    @property
    def cache_type(self) -> str:
        """Return ``"transformer"``, ``"hybrid"``, ``"ragged"``, ``"recurrent"``, or ``"unknown"``."""
        for name in ("transformer", "hybrid", "ragged", "recurrent"):
            if getattr(self, name) is not None:
                return name
        return "unknown"

    def get_inner(self) -> BaseRunTimeMetadata | None:
        """Return the populated inner metadata instance, or ``None``."""
        for name in ("transformer", "hybrid", "ragged", "recurrent"):
            if (val := getattr(self, name)) is not None:
                return val
        return None


def _hybrid_to_transformer_metadata(hybrid_meta: tp.Any) -> tp.Any:
    from easydel.caching.transformer import TransformerMetadata

    return TransformerMetadata(
        postpadded=getattr(hybrid_meta, "postpadded", False),
        starts=getattr(hybrid_meta, "starts", None),
        indexes=getattr(hybrid_meta, "indexes", None),
    )


def unwrap_metadata(metadata: tp.Any, expected_type: str | None = None) -> tp.Any:
    """Unwrap :class:`OperationsMetadata` or :class:`HybridMetadata` to the requested concrete metadata."""
    if metadata is None:
        return None
    if isinstance(metadata, OperationsMetadata):
        if expected_type == "transformer":
            if metadata.transformer is not None:
                return metadata.transformer
            return _hybrid_to_transformer_metadata(metadata.hybrid) if metadata.hybrid is not None else None
        if expected_type in ("hybrid", "ragged", "recurrent"):
            return getattr(metadata, expected_type)
        return metadata.get_inner()

    from easydel.caching.hybrid import HybridMetadata

    if isinstance(metadata, HybridMetadata) and expected_type == "transformer":
        return _hybrid_to_transformer_metadata(metadata)
    return metadata


class BaseCacheView(ABC):
    """Abstract base class for single-layer cache state views."""

    metadata: BaseCacheConfig
    layer_index: int | None

    @classmethod
    @abstractmethod
    def init(cls, metadata: BaseCacheConfig, *args, **kwargs) -> BaseCacheView:
        """Initialize a cache view for a single layer."""
        pass

    @abstractmethod
    def concatenate_to_cache(self, *args, **kwargs) -> tp.Any:
        """Update the cache view with new computed states."""
        pass


class BaseCache(ABC):
    """Abstract base class for multi-layer cache containers with shared defaults."""

    views: Sequence[BaseCacheView | None]

    @property
    def metadata(self) -> tp.Any:
        """Return the shared cache config from the last initialized view, or ``None``."""
        if not self.views or self.views[-1] is None:
            return None
        return self.views[-1].metadata

    @classmethod
    @abstractmethod
    def init_cache(cls, metadata: BaseCacheConfig, *args, **kwargs) -> BaseCache:
        """Initialize a complete cache with views for all layers."""
        pass

    @classmethod
    def init_empty(cls, num_hidden_layers: tp.Any, *args, **kwargs) -> tp.Self:
        """Initialize an empty cache container with ``None`` placeholders per layer."""
        del args, kwargs
        if not isinstance(num_hidden_layers, int):
            num_hidden_layers = getattr(num_hidden_layers, "num_hidden_layers", num_hidden_layers)
        return cls(views=[None for _ in range(int(num_hidden_layers))])

    def reset(self) -> tp.Self:
        """Return a new cache container with every non-None view reset."""
        return self.replace(views=[view.reset() if view is not None else None for view in self.views])

    def __getitem__(self, index):
        return self.views[index]

    def __setitem__(self, index, value):
        self.views[index] = value

    def __len__(self) -> int:
        if not hasattr(self, "views"):
            raise AttributeError(
                "The 'views' attribute has not been initialized. Ensure a concrete subclass initializes it."
            )
        return len(self.views)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(\n  " + "\n  ".join(str(view) for view in self.views) + "\n)"

    __str__ = __repr__
