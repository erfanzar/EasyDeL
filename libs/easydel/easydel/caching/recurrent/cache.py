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

"""Unified recurrent cache for state-space and linear attention models (Mamba, Mamba2, GatedDeltaNet)."""

from __future__ import annotations

import jax
from eformer.jaximus import ImplicitArray
from eformer.pytree import auto_pytree, field
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis

from .._abstracts import (
    BaseCache,
    BaseCacheConfig,
    BaseCacheView,
    BaseRunTimeMetadata,
    axis_names_tuple,
    without_partition_axes,
    zero_fields,
)
from ..budget import allocate_sharded_zeros, sharded_tensor_bytes_per_device

_axis_names = axis_names_tuple
_without_axes = without_partition_axes


@auto_pytree
class RecurrentCacheConfig(BaseCacheConfig):
    """Static configuration for recurrent/SSM and short-convolution layer caches."""

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    conv_dim: int = field(pytree_node=False)
    conv_kernel_size: int = field(pytree_node=False)
    recurrent_state_shape: tuple[int, ...] | None = field(pytree_node=False, default=None)
    seqlen_offset: int = field(pytree_node=False, default=0)
    conv_shard_head_axis: bool = field(pytree_node=False, default=True)
    conv_slices: tuple[tuple[int, int], ...] | None = field(pytree_node=False, default=None)
    conv_buffer_dims: tuple[int, ...] | None = field(pytree_node=False, default=None)
    conv_buffer_shard_head_axes: tuple[bool, ...] | None = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        conv_dim: int,
        conv_kernel_size: int,
        recurrent_state_shape: tuple[int, ...] | None = None,
        seqlen_offset: int = 0,
        *,
        conv_shard_head_axis: bool = True,
        conv_slices: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
        conv_buffer_dims: tuple[int, ...] | list[int] | None = None,
        conv_buffer_shard_head_axes: tuple[bool, ...] | list[bool] | None = None,
    ) -> RecurrentCacheConfig:
        """Validate dimensions and construct a :class:`RecurrentCacheConfig`."""
        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("batch_size", batch_size),
            ("conv_dim", conv_dim),
            ("conv_kernel_size", conv_kernel_size),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")

        norm_rec = None
        if recurrent_state_shape is not None:
            norm_rec = tuple(int(d) for d in recurrent_state_shape)
            if not norm_rec or any(d <= 0 for d in norm_rec):
                raise ValueError("recurrent_state_shape must have positive dimensions")

        norm_slices = None
        if conv_slices is not None:
            norm_slices = tuple((int(s), int(e)) for s, e in conv_slices)
            if not norm_slices:
                raise ValueError("conv_slices must be non-empty when provided")
            for idx, (s, e) in enumerate(norm_slices):
                if s < 0 or e <= s or e > conv_dim:
                    raise ValueError(
                        f"Invalid conv_slices[{idx}]=({s}, {e}) for conv_dim={conv_dim}: "
                        "expected 0 <= start < end <= conv_dim"
                    )

        norm_dims = norm_flags = None
        if conv_buffer_dims is not None:
            norm_dims = tuple(int(d) for d in conv_buffer_dims)
            if not norm_dims or any(d <= 0 for d in norm_dims):
                raise ValueError("conv_buffer_dims must be a non-empty sequence of positive dimensions")
            if sum(norm_dims) != conv_dim:
                raise ValueError(f"sum(conv_buffer_dims)={sum(norm_dims)} must equal conv_dim={conv_dim}")
            if conv_buffer_shard_head_axes is None:
                norm_flags = (bool(conv_shard_head_axis),) * len(norm_dims)
            else:
                norm_flags = tuple(bool(f) for f in conv_buffer_shard_head_axes)
                if len(norm_flags) != len(norm_dims):
                    raise ValueError(
                        f"conv_buffer_shard_head_axes length ({len(norm_flags)}) must match "
                        f"conv_buffer_dims length ({len(norm_dims)})"
                    )
        elif conv_buffer_shard_head_axes is not None:
            raise ValueError("conv_buffer_shard_head_axes requires conv_buffer_dims to be provided")

        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=conv_dim,
            conv_kernel_size=conv_kernel_size,
            recurrent_state_shape=norm_rec,
            seqlen_offset=seqlen_offset,
            conv_shard_head_axis=bool(conv_shard_head_axis),
            conv_slices=norm_slices,
            conv_buffer_dims=norm_dims,
            conv_buffer_shard_head_axes=norm_flags,
        )

    def _conv_buffer_spec(self, shard_head: bool, partition_specs: PartitionSpec | None = None) -> PartitionSpec:
        paxis = self.partition_axis
        batch_axis = (
            (partition_specs[0] if len(partition_specs) > 0 else None)
            if partition_specs is not None
            else paxis.batch_axis
        )
        if not shard_head:
            return PartitionSpec(batch_axis, None, None)
        head_axis = without_partition_axes(getattr(paxis, "kv_head_axis", paxis.head_axis), axis_names_tuple(batch_axis))
        return PartitionSpec(batch_axis, head_axis, None)

    def get_conv_slice(self, conv_idx: int) -> tuple[int, int]:
        """Return the ``(start, end)`` channel range for packed conv buffer ``conv_idx``."""
        if self.conv_slices is None:
            if conv_idx != 0:
                raise IndexError(f"conv_idx={conv_idx} out of range for single-buffer RecurrentCacheConfig.")
            return (0, self.conv_dim)
        return self.conv_slices[conv_idx]

    @classmethod
    def create_for_mamba(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        intermediate_size: int,
        ssm_state_size: int,
        conv_kernel_size: int,
    ) -> RecurrentCacheConfig:
        """Convenience factory for single-head Mamba SSM caches."""
        return cls.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=intermediate_size,
            conv_kernel_size=conv_kernel_size,
            recurrent_state_shape=(intermediate_size, ssm_state_size),
        )

    @classmethod
    def create_for_mamba2(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        conv_kernel_size: int,
        n_groups: int = 1,
    ) -> RecurrentCacheConfig:
        """Convenience factory for multi-head Mamba2 SSM caches."""
        return cls.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=intermediate_size + 2 * n_groups * state_size,
            conv_kernel_size=conv_kernel_size,
            recurrent_state_shape=(num_heads, head_dim, state_size),
        )

    def bytes_per_device(self, *, dtype: jnp.dtype, mesh: object | None = None) -> int:
        """Estimate per-device HBM bytes for one layer's conv, recurrent, and position buffers."""
        paxis = self.partition_axis
        if self.conv_buffer_dims is not None:
            flags = self.conv_buffer_shard_head_axes or (self.conv_shard_head_axis,) * len(self.conv_buffer_dims)
            total = sum(
                sharded_tensor_bytes_per_device(
                    (self.batch_size, dim, self.conv_kernel_size), dtype, self._conv_buffer_spec(f), mesh
                )
                for dim, f in zip(self.conv_buffer_dims, flags, strict=True)
            )
        else:
            spec = PartitionSpec(
                paxis.batch_axis,
                paxis.head_axis if self.conv_shard_head_axis else None,
                paxis.sequence_axis if self.conv_shard_head_axis else None,
            )
            total = sharded_tensor_bytes_per_device(
                (self.batch_size, self.conv_dim, self.conv_kernel_size), dtype, spec, mesh
            )
        if self.recurrent_state_shape is not None:
            rec_spec = PartitionSpec(paxis.batch_axis, paxis.head_axis, paxis.sequence_axis)
            total += sharded_tensor_bytes_per_device(
                (self.batch_size, *self.recurrent_state_shape), dtype, rec_spec, mesh
            )
        return total + sharded_tensor_bytes_per_device((self.batch_size,), jnp.int32, PartitionSpec(), mesh)


@auto_pytree
class RecurrentCacheView(BaseCacheView):
    """Single-layer recurrent/conv state view."""

    conv_state: (
        Float[Array, "batch conv_dim conv_kernel_size"]
        | tuple[Float[Array, "batch dim conv_kernel_size"], ...]
        | ImplicitArray
        | None
    )
    recurrent_state: Float[Array, "batch ..."] | ImplicitArray | None
    positions: Int[Array, "batch"] | None  # noqa: F821
    seqlen_offset: Int[Array, ""] = field(default_factory=lambda: allocate_sharded_zeros((), jnp.int32, PartitionSpec()))
    metadata: RecurrentCacheConfig = field(default=None)
    layer_index: int | None = field(pytree_node=False, default=None)

    @classmethod
    def init(
        cls,
        config: RecurrentCacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs: PartitionSpec | None = None,
    ) -> RecurrentCacheView:
        """Allocate zeroed sharded conv, recurrent, and position tensors for one layer."""
        paxis = config.partition_axis
        if config.conv_buffer_dims is not None:
            flags = config.conv_buffer_shard_head_axes or (config.conv_shard_head_axis,) * len(config.conv_buffer_dims)
            conv_state: Array | tuple[Array, ...] = tuple(
                allocate_sharded_zeros(
                    (config.batch_size, dim, config.conv_kernel_size),
                    dtype,
                    config._conv_buffer_spec(f, partition_specs),
                )
                for dim, f in zip(config.conv_buffer_dims, flags, strict=True)
            )
        else:
            conv_spec = partition_specs or PartitionSpec(
                paxis.batch_axis,
                paxis.head_axis if config.conv_shard_head_axis else None,
                paxis.sequence_axis if config.conv_shard_head_axis else None,
            )
            conv_state = allocate_sharded_zeros(
                (config.batch_size, config.conv_dim, config.conv_kernel_size), dtype, conv_spec
            )

        recurrent_state = None
        if config.recurrent_state_shape is not None:
            rec_spec = partition_specs or PartitionSpec(paxis.batch_axis, paxis.head_axis, paxis.sequence_axis)
            recurrent_state = allocate_sharded_zeros((config.batch_size, *config.recurrent_state_shape), dtype, rec_spec)

        seqlen_offset = allocate_sharded_zeros((), jnp.int32, PartitionSpec())
        if config.seqlen_offset:
            seqlen_offset = seqlen_offset + int(config.seqlen_offset)

        return cls(
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            positions=allocate_sharded_zeros((config.batch_size,), jnp.int32, PartitionSpec()),
            seqlen_offset=seqlen_offset,
            metadata=config,
            layer_index=layer_index,
        )

    def concatenate_to_cache(
        self,
        conv_state: Float[Array, "batch conv_dim"] | None = None,
        recurrent_state: Float[Array, "batch ..."] | None = None,
        cache_position: Int[Array, "..."] | None = None,
    ) -> tuple[
        Float[Array, "batch conv_dim conv_kernel_size"] | ImplicitArray | None,
        Float[Array, "batch ..."] | ImplicitArray | None,
        RecurrentCacheView,
    ]:
        """Update rolling conv buffer(s) and/or replace the recurrent state."""
        new_conv = self.conv_state
        new_rec = self.recurrent_state if recurrent_state is None else recurrent_state
        if conv_state is not None and self.conv_state is not None:
            pos = None if cache_position is None else jnp.clip(cache_position, 0, self.metadata.conv_kernel_size - 1)

            def _roll_insert(buf: Array, inc: Array) -> Array:
                rolled = jnp.roll(buf, shift=-1, axis=-1)
                if pos is not None:
                    bpos = jnp.broadcast_to(jnp.asarray(pos), (rolled.shape[0],))
                    return jax.vmap(lambda row, st, p: row.at[:, p].set(st))(rolled, inc, bpos)
                return rolled.at[:, :, -1].set(inc)

            if isinstance(self.conv_state, tuple):
                if isinstance(conv_state, tuple):
                    new_conv = tuple(_roll_insert(b, c) for b, c in zip(self.conv_state, conv_state, strict=True))
                else:
                    off = 0
                    bufs: list[Array] = []
                    for b in self.conv_state:
                        w = int(b.shape[1])
                        bufs.append(_roll_insert(b, conv_state[:, off : off + w]))
                        off += w
                    new_conv = tuple(bufs)
            else:
                new_conv = _roll_insert(self.conv_state, conv_state)

        return new_conv, new_rec, self.replace(conv_state=new_conv, recurrent_state=new_rec)

    def update_recurrent_state(self, new_recurrent_state: Float[Array, "batch ..."]) -> RecurrentCacheView:
        """Replace the recurrent state and return the updated view."""
        return self.concatenate_to_cache(recurrent_state=new_recurrent_state)[2]

    def reset(self) -> RecurrentCacheView:
        """Zero conv, recurrent, position, and sequence-offset state."""
        return zero_fields(self, ("conv_state", "recurrent_state", "positions", "seqlen_offset"))

    def __repr__(self) -> str:
        cs = (
            None
            if self.conv_state is None
            else (
                tuple(b.shape for b in self.conv_state) if isinstance(self.conv_state, tuple) else self.conv_state.shape
            )
        )
        rs = None if self.recurrent_state is None else self.recurrent_state.shape
        return f"{self.__class__.__name__}(conv_state={cs}, recurrent_state={rs}, layer_index={self.layer_index})"

    __str__ = __repr__


@auto_pytree
class RecurrentCache(BaseCache):
    """Multi-layer recurrent cache container."""

    views: list[RecurrentCacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: RecurrentCacheConfig,
        dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | None = None,
    ) -> RecurrentCache:
        """Initialize views for all layers."""
        dtype = jnp.bfloat16 if dtype is None else dtype
        return cls(
            views=[
                RecurrentCacheView.init(config=config, layer_index=i, dtype=dtype, partition_specs=partition_specs)
                for i in range(config.num_hidden_layers)
            ]
        )

    def update_seq(self, num: int) -> None:
        """Advance positions and sequence offsets across all initialized views."""
        for view in self.views:
            if view is not None:
                if view.positions is not None:
                    view.positions = view.positions + num
                view.seqlen_offset = view.seqlen_offset + num


@auto_pytree
class RecurrentMetadata(BaseRunTimeMetadata):
    """Runtime metadata placeholder for recurrent/SSM caches."""
