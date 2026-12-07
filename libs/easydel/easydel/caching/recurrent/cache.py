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

"""Unified recurrent cache implementation for state-space and linear attention models.

This module provides a unified RecurrentCache that can handle:
- Mamba (single-head SSM): recurrent_state shape [batch, intermediate_size, state_size]
- Mamba2 (multi-head SSM): recurrent_state shape [batch, num_heads, head_dim, state_size]
- GatedDeltaNet: recurrent_state shape [batch, num_heads, head_dim, d_state]
- Other linear attention variants with arbitrary recurrent state shapes

The key insight is that all these models share the same pattern:
1. A convolutional state buffer (conv_state) for local context
2. A recurrent state (ssm_state/recurrent_state) for long-range dependencies

By parameterizing the shapes flexibly, we can support all variants with one implementation.
"""

from __future__ import annotations

import jax
from eformer.jaximus import ImplicitArray
from eformer.pytree import auto_pytree, field
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, BaseRunTimeMetadata
from ..budget import allocate_sharded_zeros, sharded_tensor_bytes_per_device


def _axis_names(entry) -> tuple[str, ...]:
    """Normalize a ``PartitionSpec`` axis entry into a tuple of mesh axis names."""
    if entry is None:
        return ()
    return (entry,) if isinstance(entry, str) else tuple(entry)


def _without_axes(entry, drop: tuple[str, ...]):
    """Return ``entry`` with any mesh axis names in ``drop`` removed."""
    if entry is None or not drop:
        return entry
    names = _axis_names(entry)
    kept = tuple(name for name in names if name not in drop)
    if not kept:
        return None
    return kept[0] if isinstance(entry, str) else kept


@auto_pytree
class RecurrentCacheConfig(BaseCacheConfig):
    """Metadata for unified recurrent cache configuration.

    Stores static configuration for recurrent model caching, supporting both
    single-head (Mamba) and multi-head (Mamba2) state-space organizations,
    as well as linear attention variants like GatedDeltaNet.

    The key flexibility is in `recurrent_state_shape` which can be:
    - (intermediate_size, state_size) for Mamba
    - (num_heads, head_dim, state_size) for Mamba2
    - (num_heads, head_dim, d_state) for GatedDeltaNet
    - Any other shape needed by specific architectures

    Attributes:
        num_hidden_layers: Number of layers in the model.
        partition_axis: Configuration for tensor partitioning.
        batch_size: Number of sequences in batch.
        conv_dim: Dimension of the convolutional input (d_inner for Mamba, or total
            packed channels across multi-conv buffers).
        conv_kernel_size: Size of convolutional kernel (d_conv).
        recurrent_state_shape: Shape of recurrent state per batch element, excluding
            the batch dimension, or ``None`` for conv-only layers with no SSM matrix.
        seqlen_offset: Optional initial sequence offset for continuation.
        conv_shard_head_axis: Whether to shard ``conv_state`` along ``head_axis``
            and ``sequence_axis``. Set to ``False`` for heterogeneous packed
            multi-conv buffers so ``conv_state`` shards only on ``batch_axis``.
        conv_slices: Optional per-conv ``(start, end)`` channel slices within
            ``conv_dim`` for layers that pack multiple independent short-conv
            buffers into one ``conv_state`` tensor.
        conv_buffer_dims: Optional tuple of channel widths for allocating
            ``conv_state`` as a tuple of dedicated per-conv buffers instead of
            a single monolithic packed tensor.
        conv_buffer_shard_head_axes: Optional tuple of booleans (one per entry
            in ``conv_buffer_dims``) controlling whether each dedicated conv
            buffer shards its channel dimension over ``kv_head_axis``.
    """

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
        """Create a RecurrentCacheConfig instance with validation.

        Args:
            num_hidden_layers: Number of model layers.
            partition_axis: Partition axis configuration.
            batch_size: Size of the batch.
            conv_dim: Dimension for convolutional state (intermediate_size or d_inner).
            conv_kernel_size: Size of the convolution kernel.
            recurrent_state_shape: Shape of recurrent state excluding batch dim, or
                ``None`` for conv-only layers that carry no SSM/recurrent matrix.
                Examples:
                - Mamba: (intermediate_size, state_size)
                - Mamba2: (num_heads, head_dim, state_size)
                - GatedDeltaNet: (num_heads, head_dim, d_state)
                - Multi-conv parallel hybrid: ``None``
            seqlen_offset: Initial sequence offset for continuation.
            conv_shard_head_axis: Whether to shard ``conv_state`` over ``head_axis``
                and ``sequence_axis``. When ``False``, ``conv_state`` uses
                ``PartitionSpec(batch_axis, None, None)``.
            conv_slices: Optional sequence of ``(start, end)`` channel slices within
                ``[0, conv_dim]`` indexing individual packed conv buffers.

        Returns:
            RecurrentCacheConfig instance.

        Raises:
            ValueError: If required parameters are invalid.
        """
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if conv_dim <= 0:
            raise ValueError("conv_dim must be positive")
        if conv_kernel_size <= 0:
            raise ValueError("conv_kernel_size must be positive")

        normalized_recurrent_shape: tuple[int, ...] | None = None
        if recurrent_state_shape is not None:
            normalized_recurrent_shape = tuple(int(d) for d in recurrent_state_shape)
            if not normalized_recurrent_shape or any(d <= 0 for d in normalized_recurrent_shape):
                raise ValueError("recurrent_state_shape must have positive dimensions")

        normalized_slices: tuple[tuple[int, int], ...] | None = None
        if conv_slices is not None:
            normalized_slices = tuple((int(start), int(end)) for start, end in conv_slices)
            if not normalized_slices:
                raise ValueError("conv_slices must be non-empty when provided")
            for idx, (start, end) in enumerate(normalized_slices):
                if start < 0 or end <= start or end > conv_dim:
                    raise ValueError(
                        f"Invalid conv_slices[{idx}]=({start}, {end}) for conv_dim={conv_dim}: "
                        "expected 0 <= start < end <= conv_dim"
                    )

        normalized_buffer_dims: tuple[int, ...] | None = None
        normalized_buffer_shard_axes: tuple[bool, ...] | None = None
        if conv_buffer_dims is not None:
            normalized_buffer_dims = tuple(int(d) for d in conv_buffer_dims)
            if not normalized_buffer_dims or any(d <= 0 for d in normalized_buffer_dims):
                raise ValueError("conv_buffer_dims must be a non-empty sequence of positive dimensions")
            if sum(normalized_buffer_dims) != conv_dim:
                raise ValueError(f"sum(conv_buffer_dims)={sum(normalized_buffer_dims)} must equal conv_dim={conv_dim}")
            if conv_buffer_shard_head_axes is None:
                normalized_buffer_shard_axes = (bool(conv_shard_head_axis),) * len(normalized_buffer_dims)
            else:
                normalized_buffer_shard_axes = tuple(bool(flag) for flag in conv_buffer_shard_head_axes)
                if len(normalized_buffer_shard_axes) != len(normalized_buffer_dims):
                    raise ValueError(
                        f"conv_buffer_shard_head_axes length ({len(normalized_buffer_shard_axes)}) must match "
                        f"conv_buffer_dims length ({len(normalized_buffer_dims)})"
                    )
        elif conv_buffer_shard_head_axes is not None:
            raise ValueError("conv_buffer_shard_head_axes requires conv_buffer_dims to be provided")

        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=conv_dim,
            conv_kernel_size=conv_kernel_size,
            recurrent_state_shape=normalized_recurrent_shape,
            seqlen_offset=seqlen_offset,
            conv_shard_head_axis=bool(conv_shard_head_axis),
            conv_slices=normalized_slices,
            conv_buffer_dims=normalized_buffer_dims,
            conv_buffer_shard_head_axes=normalized_buffer_shard_axes,
        )

    def _conv_buffer_spec(
        self,
        shard_head: bool,
        partition_specs: PartitionSpec | None = None,
    ) -> PartitionSpec:
        """Build the 3-D ``PartitionSpec`` for a dedicated ``[batch, dim, K]`` conv buffer."""
        paxis = self.partition_axis
        if partition_specs is not None:
            batch_axis = partition_specs[0] if len(partition_specs) > 0 else None
        else:
            batch_axis = paxis.batch_axis
        if not shard_head:
            return PartitionSpec(batch_axis, None, None)
        head_axis = getattr(paxis, "kv_head_axis", paxis.head_axis)
        head_axis = _without_axes(head_axis, _axis_names(batch_axis))
        return PartitionSpec(batch_axis, head_axis, None)

    def get_conv_slice(self, conv_idx: int) -> tuple[int, int]:
        """Return the ``(start, end)`` channel range for packed conv buffer ``conv_idx``.

        Args:
            conv_idx: Zero-based index of the convolution buffer within ``conv_state``.

        Returns:
            ``(start, end)`` bounds along ``conv_state``'s channel axis.

        Raises:
            IndexError: If ``conv_idx`` is out of range for this config.
        """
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
        """Create metadata for Mamba (single-head SSM) models.

        Convenience factory for Mamba-style models with shape:
        - conv_state: [batch, intermediate_size, conv_kernel_size]
        - ssm_state: [batch, intermediate_size, ssm_state_size]

        Args:
            num_hidden_layers: Number of Mamba layers.
            partition_axis: Partition axis configuration.
            batch_size: Batch size.
            intermediate_size: Mamba d_inner dimension.
            ssm_state_size: Size of SSM state.
            conv_kernel_size: Size of conv kernel.

        Returns:
            RecurrentCacheConfig configured for Mamba.
        """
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
        """Create metadata for Mamba2 (multi-head SSM) models.

        Convenience factory for Mamba2-style models with shape:
        - conv_state: [batch, intermediate_size + 2*n_groups*state_size, conv_kernel_size]
        - ssm_state: [batch, num_heads, head_dim, state_size]

        Args:
            num_hidden_layers: Number of Mamba2 layers.
            partition_axis: Partition axis configuration.
            batch_size: Batch size.
            intermediate_size: MLP hidden dimension.
            num_heads: Number of SSM heads.
            head_dim: Dimension per head.
            state_size: Size of SSM state.
            conv_kernel_size: Size of conv kernel.
            n_groups: Number of groups for normalization.

        Returns:
            RecurrentCacheConfig configured for Mamba2.
        """
        # Mamba2 uses extended conv_dim
        conv_dim = intermediate_size + 2 * n_groups * state_size
        return cls.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            conv_dim=conv_dim,
            conv_kernel_size=conv_kernel_size,
            recurrent_state_shape=(num_heads, head_dim, state_size),
        )

    def bytes_per_device(self, *, dtype: jnp.dtype, mesh: object | None = None) -> int:
        """Estimate per-device HBM bytes for one layer's recurrent and conv buffers.

        Args:
            dtype: Element dtype of the convolutional and recurrent state tensors.
            mesh: Target JAX/SpectraX mesh used to resolve sharding divisors.

        Returns:
            Estimated per-device byte footprint for one layer of this config.
        """
        paxis = self.partition_axis
        if self.conv_buffer_dims is not None:
            shard_flags = self.conv_buffer_shard_head_axes or (self.conv_shard_head_axis,) * len(self.conv_buffer_dims)
            total = sum(
                sharded_tensor_bytes_per_device(
                    (self.batch_size, dim, self.conv_kernel_size),
                    dtype,
                    self._conv_buffer_spec(shard_head),
                    mesh,
                )
                for dim, shard_head in zip(self.conv_buffer_dims, shard_flags, strict=True)
            )
        else:
            conv_spec = PartitionSpec(
                paxis.batch_axis,
                paxis.head_axis if self.conv_shard_head_axis else None,
                paxis.sequence_axis if self.conv_shard_head_axis else None,
            )
            total = sharded_tensor_bytes_per_device(
                (self.batch_size, self.conv_dim, self.conv_kernel_size),
                dtype,
                conv_spec,
                mesh,
            )
        if self.recurrent_state_shape is not None:
            rec_spec = PartitionSpec(paxis.batch_axis, paxis.head_axis, paxis.sequence_axis)
            total += sharded_tensor_bytes_per_device(
                (self.batch_size, *self.recurrent_state_shape),
                dtype,
                rec_spec,
                mesh,
            )
        total += sharded_tensor_bytes_per_device((self.batch_size,), jnp.int32, PartitionSpec(), mesh)
        return total


@auto_pytree
class RecurrentCacheView(BaseCacheView):
    """Single-layer cache view for recurrent state management.

    Manages both convolutional and recurrent states for one layer.
    The convolutional states provide local context through a sliding
    window, while recurrent states encode the full sequence history.

    This unified view supports:
    - Mamba: 2D recurrent state [intermediate_size, state_size]
    - Mamba2: 3D recurrent state [num_heads, head_dim, state_size]
    - GatedDeltaNet: 3D recurrent state [num_heads, head_dim, d_state]

    Attributes:
        conv_state: Rolling buffer of convolutional states.
            Shape: [batch_size, conv_dim, conv_kernel_size]
        recurrent_state: Recurrent hidden state.
            Shape: [batch_size, *recurrent_state_shape]
        positions: Current position index per batch element.
        seqlen_offset: Sequence length offset for continuation.
        metadata: Static configuration metadata.
        layer_index: Index of this layer in the model.
    """

    conv_state: (
        Float[Array, "batch conv_dim conv_kernel_size"]
        | tuple[Float[Array, "batch dim conv_kernel_size"], ...]
        | ImplicitArray
        | None
    )
    recurrent_state: Float[Array, "batch ..."] | ImplicitArray | None
    positions: Int[Array, "batch"] | None  # noqa:F821
    # NOTE: this must be a JAX value (not static pytree metadata) so it can
    # change inside `lax.while_loop` during generation without breaking the
    # carry pytree structure.
    seqlen_offset: Int[Array, ""] = field(default_factory=lambda: jnp.array(0, dtype=jnp.int32))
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
    ) -> "RecurrentCacheView":
        """Initialize a RecurrentCacheView from a cache config.

        Creates and allocates cache tensors for both convolutional and
        recurrent states for linear attention layers.

        Args:
            config: RecurrentCacheConfig with cache dimensions.
            layer_index: Index of this layer in the model.
            dtype: Data type for cache tensors.
            partition_specs: Sharding specification for distributed execution.

        Returns:
            RecurrentCacheView: Initialized cache view.
        """
        paxis = config.partition_axis
        if config.conv_buffer_dims is not None:
            shard_flags = config.conv_buffer_shard_head_axes or (config.conv_shard_head_axis,) * len(
                config.conv_buffer_dims
            )
            conv_state: Array | tuple[Array, ...] = tuple(
                allocate_sharded_zeros(
                    (config.batch_size, dim, config.conv_kernel_size),
                    dtype,
                    config._conv_buffer_spec(shard_head, partition_specs),
                )
                for dim, shard_head in zip(config.conv_buffer_dims, shard_flags, strict=True)
            )
        else:
            conv_partition_specs = partition_specs
            if conv_partition_specs is None:
                conv_partition_specs = PartitionSpec(
                    paxis.batch_axis,
                    paxis.head_axis if config.conv_shard_head_axis else None,
                    paxis.sequence_axis if config.conv_shard_head_axis else None,
                )

            # Conv state shape: [batch, conv_dim, conv_kernel_size]
            conv_state_shape = (
                config.batch_size,
                config.conv_dim,
                config.conv_kernel_size,
            )
            conv_state = allocate_sharded_zeros(conv_state_shape, dtype, conv_partition_specs)

        # Recurrent state shape: [batch, *recurrent_state_shape] (optional for conv-only layers)
        recurrent_state = None
        if config.recurrent_state_shape is not None:
            rec_partition_specs = partition_specs
            if rec_partition_specs is None:
                rec_partition_specs = PartitionSpec(
                    paxis.batch_axis,
                    paxis.head_axis,
                    paxis.sequence_axis,
                )
            recurrent_state_shape = (config.batch_size, *config.recurrent_state_shape)
            recurrent_state = allocate_sharded_zeros(recurrent_state_shape, dtype, rec_partition_specs)

        return cls(
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            # Committed replicated over the mesh, the layout the model step returns (see the KDA cache).
            positions=allocate_sharded_zeros((config.batch_size,), jnp.int32, PartitionSpec()),
            seqlen_offset=jnp.array(config.seqlen_offset, dtype=jnp.int32),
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
        """Update cache state with new conv and/or recurrent states.

        Unified update method that handles both conv_state (rolling buffer)
        and recurrent_state (direct replacement). Updates are only applied
        for non-None inputs.

        Args:
            conv_state: New convolutional state to insert.
                Shape: [batch, conv_dim]
                If provided, will be inserted into rolling buffer.
            recurrent_state: New recurrent state.
                Shape: [batch, *recurrent_state_shape]
                If provided, will replace current recurrent state.
            cache_position: Position index for conv state insertion.
                Clamped to valid range [0, conv_kernel_size-1].

        Returns:
            Tuple of (updated_conv_state, updated_recurrent_state, updated_view).
        """
        new_conv_state = self.conv_state
        new_recurrent_state = self.recurrent_state

        if conv_state is not None and self.conv_state is not None:
            if cache_position is not None:
                cache_position = jnp.clip(cache_position, 0, self.metadata.conv_kernel_size - 1)

            def _roll_insert(buf: Array, incoming: Array) -> Array:
                rolled = jnp.roll(buf, shift=-1, axis=-1)
                if cache_position is not None:
                    positions = jnp.broadcast_to(jnp.asarray(cache_position), (rolled.shape[0],))
                    return jax.vmap(lambda row, state, pos: row.at[:, pos].set(state))(rolled, incoming, positions)
                return rolled.at[:, :, -1].set(incoming)

            if isinstance(self.conv_state, tuple):
                if isinstance(conv_state, tuple):
                    new_conv_state = tuple(
                        _roll_insert(buf, inc) for buf, inc in zip(self.conv_state, conv_state, strict=True)
                    )
                else:
                    offset = 0
                    updated_bufs: list[Array] = []
                    for buf in self.conv_state:
                        width = int(buf.shape[1])
                        updated_bufs.append(_roll_insert(buf, conv_state[:, offset : offset + width]))
                        offset += width
                    new_conv_state = tuple(updated_bufs)
            else:
                new_conv_state = _roll_insert(self.conv_state, conv_state)

        # Update recurrent_state (direct replacement)
        if recurrent_state is not None:
            new_recurrent_state = recurrent_state

        new_view = RecurrentCacheView(
            conv_state=new_conv_state,
            recurrent_state=new_recurrent_state,
            positions=self.positions,
            seqlen_offset=self.seqlen_offset,
            metadata=self.metadata,
            layer_index=self.layer_index,
        )

        return new_conv_state, new_recurrent_state, new_view

    def update_recurrent_state(
        self,
        new_recurrent_state: Float[Array, "batch ..."],
    ) -> RecurrentCacheView:
        """Update the recurrent (SSM) state.

        Replaces the entire recurrent state with new values.

        Args:
            new_recurrent_state: New recurrent state tensor.
                Shape: [batch, *recurrent_state_shape]

        Returns:
            RecurrentCacheView: Updated view with new recurrent state.
        """
        _, _, new_view = self.concatenate_to_cache(recurrent_state=new_recurrent_state)
        return new_view

    def reset(self) -> RecurrentCacheView:
        """Reset all cache states to zeros.

        Returns:
            RecurrentCacheView: Reset view with zeroed states.
        """
        if self.conv_state is None:
            reset_conv = None
        elif isinstance(self.conv_state, tuple):
            reset_conv = tuple(jnp.zeros_like(buf) for buf in self.conv_state)
        else:
            reset_conv = jnp.zeros_like(self.conv_state)
        return RecurrentCacheView(
            conv_state=reset_conv,
            recurrent_state=jnp.zeros_like(self.recurrent_state) if self.recurrent_state is not None else None,
            positions=jnp.zeros_like(self.positions),
            seqlen_offset=jnp.array(0, dtype=jnp.int32),
            metadata=self.metadata,
            layer_index=self.layer_index,
        )

    def __repr__(self) -> str:
        """Return a short ``repr`` showing conv/recurrent state shapes.

        Returns:
            A human-readable representation of the cache view.
        """
        if self.conv_state is None:
            conv_shape = None
        elif isinstance(self.conv_state, tuple):
            conv_shape = tuple(buf.shape for buf in self.conv_state)
        else:
            conv_shape = self.conv_state.shape
        rec_shape = self.recurrent_state.shape if self.recurrent_state is not None else None
        return (
            f"{self.__class__.__name__}("
            f"conv_state={conv_shape}, "
            f"recurrent_state={rec_shape}, "
            f"layer_index={self.layer_index})"
        )

    __str__ = __repr__


@auto_pytree
class RecurrentCache(BaseCache):
    """Multi-layer cache container for recurrent models.

    Orchestrates cache views across all layers, providing a unified
    interface for state management during inference.

    Attributes:
        views: Ordered list of cache views, one per model layer.
    """

    views: list[RecurrentCacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: RecurrentCacheConfig,
        dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | None = None,
    ) -> RecurrentCache:
        """Initialize a complete recurrent cache with views for all layers.

        Args:
            config: Configuration defining cache dimensions and layers.
            dtype: Data type for cache tensors. Defaults to bfloat16.
            partition_specs: Sharding specification for distributed execution.

        Returns:
            RecurrentCache: Fully initialized cache ready for inference.
        """
        if dtype is None:
            dtype = jnp.bfloat16

        return cls(
            views=[
                RecurrentCacheView.init(
                    config=config,
                    layer_index=layer_index,
                    dtype=dtype,
                    partition_specs=partition_specs,
                )
                for layer_index in range(config.num_hidden_layers)
            ]
        )

    def reset(self) -> RecurrentCache:
        """Reset all cache layers to zero states.

        Returns:
            RecurrentCache: New cache instance with all states zeroed.
        """
        new_views = [view.reset() if view is not None else None for view in self.views]
        return RecurrentCache(views=new_views)

    @classmethod
    def init_empty(cls, num_hidden_layers: int) -> RecurrentCache:
        """Initialize an empty cache without allocated storage.

        Args:
            num_hidden_layers: Number of layers to create placeholders for.

        Returns:
            RecurrentCache: Cache instance with uninitialized (None) views.
        """
        return cls(views=[None for _ in range(num_hidden_layers)])

    def update_seq(self, num: int) -> None:
        """Update sequence positions across all layers.

        Args:
            num: Number of positions to advance.
        """
        for view in self.views:
            if view is not None:
                if view.positions is not None:
                    view.positions = view.positions + num
                view.seqlen_offset = view.seqlen_offset + num

    def __repr__(self) -> str:
        """Return a multi-line ``repr`` listing each layer view.

        Returns:
            A string with one ``repr`` per layer.
        """
        return f"{self.__class__.__name__}(\n  " + "\n  ".join(str(view) for view in self.views) + "\n)"

    __str__ = __repr__


@auto_pytree
class RecurrentMetadata(BaseRunTimeMetadata):
    """Runtime-side companion to ``RecurrentCacheView`` for SSM/linear models.

    Recurrent caches don't currently need extra runtime metadata beyond the
    state tensors themselves: position bookkeeping is implicit (each
    ``concatenate_to_cache`` call advances the rolling conv buffer and SSM
    state), and there is no padded KV table to mask. This class is therefore
    intentionally empty and exists only so the unified
    :class:`OperationsMetadata` wrapper has a typed slot to populate via
    :class:`OperationsMetadata` wrapper has a typed slot to populate.
    New fields can be added here
    :class:`HybridCache` or eSurge.
    """

    ...
