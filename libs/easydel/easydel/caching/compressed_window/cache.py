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

"""Compressed sliding-window cache (DeepSeek-V4 style attention state)."""

from __future__ import annotations

import functools
import typing as tp

import jax
import numpy
from eformer.pytree import auto_pytree, field
from jax import numpy as jnp
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, BaseRunTimeMetadata, masked_reset_fields

SLIDING_ATTENTION = "sliding_attention"
COMPRESSED_SPARSE_ATTENTION = "compressed_sparse_attention"
HEAVILY_COMPRESSED_ATTENTION = "heavily_compressed_attention"
_ALLOWED_LAYER_TYPES = (SLIDING_ATTENTION, COMPRESSED_SPARSE_ATTENTION, HEAVILY_COMPRESSED_ATTENTION)

_ZERO_RESET_FIELDS = (
    "window_kv",
    "compressor_buffer_kv",
    "compressor_buffer_gate",
    "compressor_entries",
    "compressor_overlap_kv",
    "indexer_buffer_kv",
    "indexer_buffer_gate",
    "indexer_entries",
    "indexer_overlap_kv",
)
_NEG_INF_RESET_FIELDS = ("compressor_overlap_gate", "indexer_overlap_gate")


def _reset_rows_impl(cache: tp.Any, reset_mask: Array) -> tp.Any:
    return type(cache)(views=[view.reset_rows(reset_mask) if view is not None else None for view in cache.views])


_reset_rows_compiled = jax.jit(_reset_rows_impl)


@functools.lru_cache(maxsize=16)
def _reset_rows_pinned(treedef: tp.Any, shardings: tuple[tp.Any, ...]) -> tp.Callable[..., tp.Any]:
    cache_shardings = jax.tree_util.tree_unflatten(treedef, list(shardings))
    return jax.jit(_reset_rows_impl, in_shardings=(cache_shardings, None), out_shardings=cache_shardings)


def _reset_slots_compiled(cache: tp.Any, slot_indices: Array, *, pin_shardings: bool = False) -> tp.Any:
    """Reset the selected rows across all non-None views in one fixed-shape compiled call."""
    views = [v for v in cache.views if v is not None]
    if not views:
        return cache
    batch = int(views[0].cache_position.shape[0])
    idx = numpy.asarray(slot_indices, dtype=numpy.int64).reshape(-1)
    mask = numpy.zeros((batch,), dtype=bool)
    mask[idx[(idx >= 0) & (idx < batch)]] = True
    if not mask.any():
        return cache
    if pin_shardings:
        leaves, treedef = jax.tree_util.tree_flatten(cache)
        shardings = tuple(getattr(leaf, "sharding", None) for leaf in leaves)
        if leaves and all(s is not None for s in shardings):
            return _reset_rows_pinned(treedef, shardings)(cache, mask)
    return _reset_rows_compiled(cache, mask)


@auto_pytree
class CompressedWindowCacheConfig(BaseCacheConfig):
    """Static configuration for the compressed sliding-window cache."""

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    max_length: int = field(pytree_node=False)
    sliding_window: int = field(pytree_node=False)
    head_dim: int = field(pytree_node=False)
    index_head_dim: int = field(pytree_node=False)
    csa_rate: int = field(pytree_node=False)
    hca_rate: int = field(pytree_node=False)
    layer_types: tuple[str, ...] = field(pytree_node=False)
    spec_trace_len: int = field(pytree_node=False, default=0)

    @classmethod
    def create(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        max_length: int,
        sliding_window: int,
        head_dim: int,
        index_head_dim: int,
        csa_rate: int,
        hca_rate: int,
        layer_types: tp.Sequence[str],
        spec_trace_len: int = 0,
    ) -> CompressedWindowCacheConfig:
        """Validate dimensions and layer regimes and build a :class:`CompressedWindowCacheConfig`."""
        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("batch_size", batch_size),
            ("max_length", max_length),
            ("sliding_window", sliding_window),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")
        if head_dim <= 0 or index_head_dim <= 0:
            raise ValueError("head_dim and index_head_dim must be positive")
        if csa_rate <= 0 or hca_rate <= 0:
            raise ValueError("csa_rate and hca_rate must be positive")
        layer_types = tuple(layer_types)
        if len(layer_types) != num_hidden_layers:
            raise ValueError(f"len(layer_types) ({len(layer_types)}) must equal num_hidden_layers ({num_hidden_layers})")
        if bad := [t for t in layer_types if t not in _ALLOWED_LAYER_TYPES]:
            raise ValueError(f"layer_types entries must be one of {_ALLOWED_LAYER_TYPES}; got {bad}")
        if int(spec_trace_len) < 0:
            raise ValueError(f"spec_trace_len must be non-negative; got {spec_trace_len}")
        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            max_length=max_length,
            sliding_window=sliding_window,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            csa_rate=csa_rate,
            hca_rate=hca_rate,
            layer_types=layer_types,
            spec_trace_len=int(spec_trace_len),
        )

    def rate_for(self, layer_type: str) -> int:
        if layer_type == COMPRESSED_SPARSE_ATTENTION:
            return self.csa_rate
        if layer_type == HEAVILY_COMPRESSED_ATTENTION:
            return self.hca_rate
        raise KeyError(f"layer type {layer_type!r} has no compression rate")


@auto_pytree
class CompressedWindowCacheView(BaseCacheView):
    """Per-layer state for compressed sliding-window attention."""

    window_kv: Float[Array, "batch window head_dim"] | None
    cache_position: Int[Array, "batch"]  # noqa: F821
    compressor_buffer_kv: Float[Array, "batch rate feat"] | None
    compressor_buffer_gate: Float[Array, "batch rate feat"] | None
    compressor_entries: Float[Array, "batch entries head_dim"] | None
    compressor_overlap_kv: Float[Array, "batch rate head_dim"] | None
    compressor_overlap_gate: Float[Array, "batch rate head_dim"] | None
    indexer_buffer_kv: Float[Array, "batch rate ifeat"] | None
    indexer_buffer_gate: Float[Array, "batch rate ifeat"] | None
    indexer_entries: Float[Array, "batch entries index_head_dim"] | None
    indexer_overlap_kv: Float[Array, "batch rate index_head_dim"] | None
    indexer_overlap_gate: Float[Array, "batch rate index_head_dim"] | None
    compressor_trace_kv: Float[Array, "batch trace feat"] | None = None
    compressor_trace_gate: Float[Array, "batch trace feat"] | None = None
    compressor_trace_overlap_kv: Float[Array, "batch trace rate head_dim"] | None = None
    compressor_trace_overlap_gate: Float[Array, "batch trace rate head_dim"] | None = None
    indexer_trace_kv: Float[Array, "batch trace ifeat"] | None = None
    indexer_trace_gate: Float[Array, "batch trace ifeat"] | None = None
    indexer_trace_overlap_kv: Float[Array, "batch trace rate index_head_dim"] | None = None
    indexer_trace_overlap_gate: Float[Array, "batch trace rate index_head_dim"] | None = None
    metadata: CompressedWindowCacheConfig = field(default=None)
    layer_index: int | None = field(pytree_node=False, default=None)

    @property
    def layer_type(self) -> str:
        return self.metadata.layer_types[self.layer_index]

    @property
    def rate(self) -> int:
        return 0 if self.layer_type == SLIDING_ATTENTION else self.metadata.rate_for(self.layer_type)

    @property
    def num_entry_slots(self) -> int:
        return 0 if (r := self.rate) == 0 else self.metadata.max_length // r

    @classmethod
    def init(
        cls,
        config: CompressedWindowCacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs=None,
    ) -> CompressedWindowCacheView:
        """Allocate zeroed state (and ``-inf`` overlap gates) for one layer."""
        del partition_specs
        batch, head_dim = config.batch_size, config.head_dim
        layer_type = config.layer_types[layer_index if layer_index is not None else 0]
        state: dict[str, Array | None] = dict.fromkeys((*_ZERO_RESET_FIELDS[1:], *_NEG_INF_RESET_FIELDS))
        if layer_type != SLIDING_ATTENTION:
            rate = config.rate_for(layer_type)
            n_entries = config.max_length // rate
            two_series = layer_type == COMPRESSED_SPARSE_ATTENTION
            feat = 2 * head_dim if two_series else head_dim
            state["compressor_buffer_kv"] = jnp.zeros((batch, rate, feat), dtype=dtype)
            state["compressor_buffer_gate"] = jnp.zeros((batch, rate, feat), dtype=dtype)
            state["compressor_entries"] = jnp.zeros((batch, n_entries, head_dim), dtype=dtype)
            if two_series:
                idx_dim = config.index_head_dim
                state["compressor_overlap_kv"] = jnp.zeros((batch, rate, head_dim), dtype=dtype)
                state["compressor_overlap_gate"] = jnp.full((batch, rate, head_dim), -jnp.inf, dtype=jnp.float32)
                state["indexer_buffer_kv"] = jnp.zeros((batch, rate, 2 * idx_dim), dtype=dtype)
                state["indexer_buffer_gate"] = jnp.zeros((batch, rate, 2 * idx_dim), dtype=dtype)
                state["indexer_entries"] = jnp.zeros((batch, n_entries, idx_dim), dtype=dtype)
                state["indexer_overlap_kv"] = jnp.zeros((batch, rate, idx_dim), dtype=dtype)
                state["indexer_overlap_gate"] = jnp.full((batch, rate, idx_dim), -jnp.inf, dtype=jnp.float32)
            if config.spec_trace_len > 0:
                length = config.spec_trace_len
                state["compressor_trace_kv"] = jnp.zeros((batch, length, feat), dtype=dtype)
                state["compressor_trace_gate"] = jnp.zeros((batch, length, feat), dtype=dtype)
                if two_series:
                    idx_dim = config.index_head_dim
                    state["compressor_trace_overlap_kv"] = jnp.zeros((batch, length, rate, head_dim), dtype=dtype)
                    state["compressor_trace_overlap_gate"] = jnp.zeros(
                        (batch, length, rate, head_dim), dtype=jnp.float32
                    )
                    state["indexer_trace_kv"] = jnp.zeros((batch, length, 2 * idx_dim), dtype=dtype)
                    state["indexer_trace_gate"] = jnp.zeros((batch, length, 2 * idx_dim), dtype=dtype)
                    state["indexer_trace_overlap_kv"] = jnp.zeros((batch, length, rate, idx_dim), dtype=dtype)
                    state["indexer_trace_overlap_gate"] = jnp.zeros((batch, length, rate, idx_dim), dtype=jnp.float32)
        return cls(
            window_kv=jnp.zeros((batch, config.sliding_window, head_dim), dtype=dtype),
            cache_position=jnp.zeros((batch,), dtype=jnp.int32),
            metadata=config,
            layer_index=layer_index,
            **state,
        )

    def reset_rows(self, reset_mask: Array) -> CompressedWindowCacheView:
        """Reset batch rows where ``reset_mask`` is True (safe inside ``jit``/``scan``)."""
        return masked_reset_fields(self, reset_mask, _ZERO_RESET_FIELDS, neg_inf_names=_NEG_INF_RESET_FIELDS)

    def concatenate_to_cache(self, *args, **kwargs) -> tp.Any:
        raise NotImplementedError(
            "CompressedWindowCacheView is updated in-model via `.replace`; "
            "there is no generic concatenate_to_cache for compressed sliding-window state."
        )

    def __repr__(self) -> str:
        window = self.window_kv.shape if self.window_kv is not None else None
        return (
            f"{self.__class__.__name__}(layer_index={self.layer_index}, "
            f"layer_type={self.metadata.layer_types[self.layer_index] if self.metadata else '?'}, "
            f"window_kv={window}, entry_slots={self.num_entry_slots if self.metadata else '?'})"
        )

    __str__ = __repr__


@auto_pytree
class CompressedWindowCache(BaseCache):
    """Multi-layer container of :class:`CompressedWindowCacheView` states."""

    views: list[CompressedWindowCacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: CompressedWindowCacheConfig,
        dtype: jnp.dtype | None = None,
    ) -> CompressedWindowCache:
        """Allocate views for all layers."""
        dt = jnp.bfloat16 if dtype is None else dtype
        return cls(
            views=[
                CompressedWindowCacheView.init(config=config, layer_index=i, dtype=dt)
                for i in range(config.num_hidden_layers)
            ]
        )

    def reset_slots(self, slot_indices: Array) -> CompressedWindowCache:
        """Reset selected batch rows across every layer in one compiled fixed-shape call."""
        return _reset_slots_compiled(self, slot_indices, pin_shardings=False)


@auto_pytree
class CompressedWindowMetadata(BaseRunTimeMetadata):
    """Runtime-metadata placeholder for compressed sliding-window caches."""


__all__ = (
    "CompressedWindowCache",
    "CompressedWindowCacheConfig",
    "CompressedWindowCacheView",
    "CompressedWindowMetadata",
)
