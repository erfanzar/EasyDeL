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

"""Shared compressed sliding-window cache (DeepSeek-V4.1 style attention state)."""

from __future__ import annotations

import typing as tp

import jax
from eformer.pytree import auto_pytree, field
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, BaseRunTimeMetadata, masked_reset_fields
from .cache import _reset_slots_compiled

_STREAM_FIELDS = ("compressor_kv_state", "compressor_score_state")
_ALL_RESET_FIELDS = (
    "window_kv",
    "compressor_kv_state",
    "compressor_score_state",
    "compressed_kv",
    "index_k",
    "compressor_trace_kv",
    "compressor_trace_score",
)
_REP_PIN_FIELDS = (
    "window_kv",
    "cache_position",
    "compressor_kv_state",
    "compressor_score_state",
    "compressor_trace_kv",
    "compressor_trace_score",
)


def slot_partition_axes(mesh: tp.Any, batch_size: int) -> tuple[str, ...]:
    """Return non-pipeline mesh axes dividing ``batch_size`` for slot sharding, or ``()``."""
    if mesh is None or getattr(mesh, "is_mpmd", False):
        return ()
    jax_mesh = getattr(mesh, "jax_mesh", mesh)
    shape, names = getattr(jax_mesh, "shape", None), getattr(jax_mesh, "axis_names", None)
    if not shape or not names or ("pp" in names and int(shape["pp"]) > 1):
        return ()
    axes: list[str] = []
    product = 1
    for name in names:
        size = int(shape[name])
        if name != "pp" and size > 1 and batch_size % (product * size) == 0:
            axes.append(str(name))
            product *= size
    return tuple(axes)


@auto_pytree
class SharedCompressedWindowCacheConfig(BaseCacheConfig):
    """Static configuration for the shared compressed sliding-window cache."""

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    max_length: int = field(pytree_node=False)
    sliding_window: int = field(pytree_node=False)
    head_dim: int = field(pytree_node=False)
    index_head_dim: int = field(pytree_node=False)
    compress_ratios: tuple[int, ...] = field(pytree_node=False)
    kv_source_layer_ids: tuple[int, ...] = field(pytree_node=False)
    index_key_layer_ids: tuple[int, ...] = field(pytree_node=False)
    slot_axes: tuple[str, ...] = field(pytree_node=False, default=())
    spec_trace_len: int = field(pytree_node=False, default=0)

    @classmethod
    def create(
        cls,
        *,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        max_length: int,
        sliding_window: int,
        head_dim: int,
        index_head_dim: int,
        compress_ratios: tp.Sequence[int],
        kv_source_layer_ids: tp.Sequence[int],
        index_key_layer_ids: tp.Sequence[int],
        slot_axes: tp.Sequence[str] = (),
        spec_trace_len: int = 0,
    ) -> SharedCompressedWindowCacheConfig:
        """Validate dimensions and source ownership and build a :class:`SharedCompressedWindowCacheConfig`."""
        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("batch_size", batch_size),
            ("max_length", max_length),
            ("sliding_window", sliding_window),
            ("head_dim", head_dim),
            ("index_head_dim", index_head_dim),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive; got {val}")
        if int(spec_trace_len) < 0:
            raise ValueError(f"spec_trace_len must be non-negative; got {spec_trace_len}")
        ratios = tuple(int(r) for r in compress_ratios)[:num_hidden_layers]
        if len(ratios) != num_hidden_layers or any(r < 0 for r in ratios):
            raise ValueError(f"compress_ratios must give a non-negative ratio for each of {num_hidden_layers} layers")
        sources = tuple(sorted(int(i) for i in kv_source_layer_ids))
        key_owners = tuple(sorted(int(i) for i in index_key_layer_ids))
        for src in sources:
            if not 0 <= src < num_hidden_layers or ratios[src] == 0:
                raise ValueError(f"KV source layer {src} is out of range or has compress ratio 0")
        if not set(key_owners) <= set(sources):
            raise ValueError(f"index key owners {key_owners} must be KV sources {sources}")
        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            max_length=max_length,
            sliding_window=sliding_window,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            compress_ratios=ratios,
            kv_source_layer_ids=sources,
            index_key_layer_ids=key_owners,
            slot_axes=tuple(str(a) for a in slot_axes),
            spec_trace_len=int(spec_trace_len),
        )

    def slot_spec(self, ndim: int) -> PartitionSpec:
        return PartitionSpec(tuple(self.slot_axes), *([None] * (ndim - 1))) if self.slot_axes else PartitionSpec()

    def ratio(self, layer_index: int) -> int:
        return int(self.compress_ratios[layer_index])

    def num_entry_slots(self, layer_index: int) -> int:
        return 0 if layer_index not in self.kv_source_layer_ids else self.max_length // self.ratio(layer_index)


@auto_pytree
class SharedCompressedWindowCacheView(BaseCacheView):
    """Per-layer decode state for shared compressed sliding-window attention."""

    window_kv: Float[Array, "batch window head_dim"] | None
    cache_position: Int[Array, "batch"]  # noqa: F821
    compressor_kv_state: Float[Array, "batch ratio head_dim"] | None
    compressor_score_state: Float[Array, "batch ratio head_dim"] | None
    compressed_kv: Float[Array, "batch entries head_dim"] | None
    index_k: Float[Array, "batch entries index_head_dim"] | None
    compressor_trace_kv: Float[Array, "batch trace head_dim"] | None = None
    compressor_trace_score: Float[Array, "batch trace head_dim"] | None = None
    metadata: SharedCompressedWindowCacheConfig = field(default=None)
    layer_index: int | None = field(pytree_node=False, default=None)

    @property
    def ratio(self) -> int:
        return self.metadata.ratio(self.layer_index)

    @property
    def num_entry_slots(self) -> int:
        return self.metadata.num_entry_slots(self.layer_index)

    @classmethod
    def init(
        cls,
        config: SharedCompressedWindowCacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs=None,
        mesh: tp.Any = None,
    ) -> SharedCompressedWindowCacheView:
        """Allocate zeroed state for one layer with explicit ``NamedSharding`` when a non-MPMD mesh is supplied."""
        del partition_specs
        layer_index = 0 if layer_index is None else layer_index
        batch, head_dim = config.batch_size, config.head_dim
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        if config.slot_axes and jax_mesh is None:
            raise ValueError("A slot-sharded SharedCompressedWindowCacheConfig needs the mesh at init.")
        place = jax_mesh is not None and not getattr(mesh, "is_mpmd", False)

        def _zeros(shape: tuple[int, ...], spec: PartitionSpec, buf_dtype=dtype) -> Array:
            return (
                jnp.zeros(shape, dtype=buf_dtype, device=NamedSharding(jax_mesh, spec))
                if place
                else jnp.zeros(shape, dtype=buf_dtype)
            )

        state: dict[str, Array | None] = dict.fromkeys(
            (*_STREAM_FIELDS, "compressed_kv", "index_k", "compressor_trace_kv", "compressor_trace_score")
        )
        if layer_index in config.kv_source_layer_ids:
            ratio = config.ratio(layer_index)
            entries = config.max_length // ratio
            state["compressed_kv"] = _zeros((batch, entries, head_dim), config.slot_spec(3))
            if ratio > 1:
                state["compressor_kv_state"] = _zeros((batch, ratio, head_dim), PartitionSpec(), jnp.float32)
                state["compressor_score_state"] = _zeros((batch, ratio, head_dim), PartitionSpec(), jnp.float32)
                if config.spec_trace_len > 0:
                    trace = (batch, config.spec_trace_len, head_dim)
                    state["compressor_trace_kv"] = _zeros(trace, PartitionSpec(), jnp.float32)
                    state["compressor_trace_score"] = _zeros(trace, PartitionSpec(), jnp.float32)
            if layer_index in config.index_key_layer_ids:
                state["index_k"] = _zeros((batch, entries, config.index_head_dim), config.slot_spec(3))
        return cls(
            window_kv=_zeros((batch, config.sliding_window, head_dim), PartitionSpec()),
            cache_position=_zeros((batch,), PartitionSpec(), jnp.int32),
            metadata=config,
            layer_index=layer_index,
            **state,
        )

    def constrain_layout(self, mesh: tp.Any) -> SharedCompressedWindowCacheView:
        """Pin every non-None buffer to its allocation sharding on non-MPMD multi-device meshes."""
        if mesh is None or getattr(mesh, "is_mpmd", False):
            return self
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        if jax_mesh is None or getattr(jax_mesh, "size", 1) <= 1:
            return self
        meta = self.metadata
        rep = NamedSharding(jax_mesh, PartitionSpec())
        updates: dict[str, Array | None] = {
            name: None if (x := getattr(self, name)) is None else jax.lax.with_sharding_constraint(x, rep)
            for name in _REP_PIN_FIELDS
        }
        for name in ("compressed_kv", "index_k"):
            x = getattr(self, name)
            if x is not None:
                spec = meta.slot_spec(x.ndim) if meta is not None else PartitionSpec()
                updates[name] = jax.lax.with_sharding_constraint(x, NamedSharding(jax_mesh, spec))
            else:
                updates[name] = None
        return self.replace(**updates)

    def reset_rows(self, reset_mask: Array, *, stream_state_only: bool = False) -> SharedCompressedWindowCacheView:
        """Reset batch rows where ``reset_mask`` is True."""
        fields = _STREAM_FIELDS if stream_state_only else _ALL_RESET_FIELDS
        return masked_reset_fields(self, reset_mask, fields)

    def concatenate_to_cache(self, *args, **kwargs) -> tp.Any:
        raise NotImplementedError(
            "SharedCompressedWindowCacheView is updated in-model via `.replace`; there is no generic concatenate."
        )

    def __repr__(self) -> str:
        owns = [n for n in ("compressed_kv", "index_k") if getattr(self, n) is not None]
        ratio = self.ratio if self.metadata is not None else "?"
        return f"{self.__class__.__name__}(layer_index={self.layer_index}, ratio={ratio}, owns={owns})"

    __str__ = __repr__


@auto_pytree
class SharedCompressedWindowCache(BaseCache):
    """Multi-layer container of :class:`SharedCompressedWindowCacheView` states."""

    views: list[SharedCompressedWindowCacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: SharedCompressedWindowCacheConfig,
        dtype: jnp.dtype | None = None,
        mesh: tp.Any = None,
    ) -> SharedCompressedWindowCache:
        """Allocate views for all layers."""
        dt = jnp.bfloat16 if dtype is None else dtype
        return cls(
            views=[
                SharedCompressedWindowCacheView.init(config=config, layer_index=i, dtype=dt, mesh=mesh)
                for i in range(config.num_hidden_layers)
            ]
        )

    def reset_slots(self, slot_indices: Array) -> SharedCompressedWindowCache:
        """Reset selected rows across all layers with per-leaf sharding pinned."""
        return _reset_slots_compiled(self, slot_indices, pin_shardings=True)


@auto_pytree
class SharedCompressedWindowMetadata(BaseRunTimeMetadata):
    """Runtime-metadata placeholder for shared compressed sliding-window caches."""


__all__ = (
    "SharedCompressedWindowCache",
    "SharedCompressedWindowCacheConfig",
    "SharedCompressedWindowCacheView",
    "SharedCompressedWindowMetadata",
    "slot_partition_axes",
)
