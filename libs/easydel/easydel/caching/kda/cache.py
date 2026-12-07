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

"""KDA (Key-Driven Attention) Cache implementation.

This module provides caching for KDA-style linear attention which uses
separate convolution states for Q, K, V projections. KDA is a linear
attention variant used in models like Kimi Linear that combines:

- Separate convolutional states for Q, K, V projections
- A recurrent state for linear attention computation
- Position tracking for autoregressive generation

Key Features:
    - Separate Q/K/V convolution states for short-range dependencies
    - Recurrent state for long-range linear attention
    - Composable design for use within HybridCache

Key Components:
    - KDACacheConfig: Configuration for cache dimensions
    - KDACacheView: Per-layer view with conv and recurrent states
    - KDACache: Multi-layer cache container
    - KDAMetadata: Runtime metadata placeholder

Example:
    >>> config = KDACacheConfig.create(
    ...     num_hidden_layers=32,
    ...     partition_axis=PartitionAxis(),
    ...     batch_size=4,
    ...     key_dim=256,
    ...     value_dim=256,
    ...     d_conv=4,
    ...     recurrent_state_shape=(64, 64)
    ... )
    >>> cache = KDACache.init_cache(config)
"""

from __future__ import annotations

from eformer.jaximus import ImplicitArray
from eformer.pytree import auto_pytree, field
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, BaseRunTimeMetadata
from ..budget import allocate_sharded_zeros, sharded_tensor_bytes_per_device


def _without_axes(entry, drop: tuple[str, ...]):
    """A partition-spec entry (mesh axis name, tuple of names or ``None``) without the names in ``drop``."""
    if entry is None:
        return None
    names = (entry,) if isinstance(entry, str) else tuple(entry)
    kept = tuple(name for name in names if name not in drop)
    if not kept:
        return None
    return kept[0] if isinstance(entry, str) else kept


@auto_pytree
class KDACacheConfig(BaseCacheConfig):
    """Configuration for KDA (Key-Driven Attention) cache.

    Defines the dimensions and partitioning for KDA-style linear attention
    caching, which stores separate convolution states for Q, K, V projections
    plus a recurrent state for linear attention.

    Attributes:
        num_hidden_layers (int): Number of transformer layers in the model.
        partition_axis (PartitionAxis): Configuration for tensor partitioning
            across devices.
        batch_size (int): Number of sequences in a batch.
        key_dim (int): Dimension of key (and query) projections. Used for
            Q and K convolution state sizes.
        value_dim (int): Dimension of value projections. Used for V
            convolution state size.
        d_conv (int): Size of the convolution kernel (context window for
            short-range dependencies).
        recurrent_state_shape (tuple): Shape of the recurrent state tensor
            excluding the batch dimension. Typically (num_heads, head_dim)
            or similar.
        head_shard_axes (tuple | None): Mesh axes the heads (recurrent state)
            and conv features are split over, or ``None`` for
            ``partition_axis.head_axis``. eSurge serving with
            ``kda_serving_ep_split`` sets (head axis, expert-parallel axis); the
            KDA layer then splits its heads the same way on serving steps.

    Example:
        >>> config = KDACacheConfig.create(
        ...     num_hidden_layers=32,
        ...     partition_axis=PartitionAxis(),
        ...     batch_size=4,
        ...     key_dim=256,
        ...     value_dim=256,
        ...     d_conv=4,
        ...     recurrent_state_shape=(8, 64)
        ... )
    """

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    key_dim: int = field(pytree_node=False)
    value_dim: int = field(pytree_node=False)
    d_conv: int = field(pytree_node=False)
    recurrent_state_shape: tuple[int, ...] = field(pytree_node=False)
    head_shard_axes: tuple[str, ...] | None = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        key_dim: int,
        value_dim: int,
        d_conv: int,
        recurrent_state_shape: tuple[int, ...],
        head_shard_axes: tuple[str, ...] | str | None = None,
    ) -> KDACacheConfig:
        """Create and validate a KDACacheConfig.

        Factory method that validates all parameters before construction.

        Args:
            num_hidden_layers: Number of transformer layers.
            partition_axis: Tensor partitioning configuration.
            batch_size: Batch size for cache allocation.
            key_dim: Key/query projection dimension.
            value_dim: Value projection dimension.
            d_conv: Convolution kernel size.
            recurrent_state_shape: Shape of recurrent state (excluding batch).
            head_shard_axes: Mesh axes the heads and conv features split over, or ``None`` (the partition axis's
                head axis).

        Returns:
            KDACacheConfig: Validated configuration instance.

        Raises:
            ValueError: If any dimension is non-positive.
        """
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if key_dim <= 0:
            raise ValueError("key_dim must be positive")
        if value_dim <= 0:
            raise ValueError("value_dim must be positive")
        if d_conv <= 0:
            raise ValueError("d_conv must be positive")

        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            key_dim=key_dim,
            value_dim=value_dim,
            d_conv=d_conv,
            recurrent_state_shape=recurrent_state_shape,
            head_shard_axes=(
                None
                if head_shard_axes is None
                else ((head_shard_axes,) if isinstance(head_shard_axes, str) else tuple(head_shard_axes))
            ),
        )

    def bytes_per_device(self, *, dtype: jnp.dtype, mesh: object | None = None) -> int:
        """Estimate per-device HBM bytes for one KDA layer's conv and recurrent buffers.

        Args:
            dtype: Element dtype of the convolutional and recurrent state tensors.
            mesh: Target JAX/SpectraX mesh used to resolve sharding divisors.

        Returns:
            Estimated per-device byte footprint for one layer of this config.
        """
        paxis = self.partition_axis
        head_axis, batch_axis = paxis.head_axis, paxis.batch_axis
        if self.head_shard_axes is not None:
            head_axis = tuple(self.head_shard_axes)
            batch_axis = _without_axes(batch_axis, head_axis)
        conv_specs = PartitionSpec(batch_axis, head_axis, None)
        rec_shape = (self.batch_size, *self.recurrent_state_shape)
        rec_specs = PartitionSpec(batch_axis, *((head_axis,) + (None,) * (len(rec_shape) - 2)))
        return (
            2 * sharded_tensor_bytes_per_device((self.batch_size, self.key_dim, self.d_conv), dtype, conv_specs, mesh)
            + sharded_tensor_bytes_per_device((self.batch_size, self.value_dim, self.d_conv), dtype, conv_specs, mesh)
            + sharded_tensor_bytes_per_device(rec_shape, dtype, rec_specs, mesh)
            + sharded_tensor_bytes_per_device((self.batch_size,), jnp.int32, PartitionSpec(), mesh)
        )


@auto_pytree
class KDACacheView(BaseCacheView):
    """Single-layer KDA cache view.

    Stores separate Q/K/V convolution states and recurrent state.

    Attributes:
        q_conv_state: Q convolution state [batch, key_dim, d_conv]
        k_conv_state: K convolution state [batch, key_dim, d_conv]
        v_conv_state: V convolution state [batch, value_dim, d_conv]
        recurrent_state: Recurrent state [batch, *recurrent_shape]
        positions: Current position per batch element
        metadata: Configuration metadata
        layer_index: Index of this layer
    """

    q_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray
    k_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray
    v_conv_state: Float[Array, "batch value_dim d_conv"] | ImplicitArray
    recurrent_state: Float[Array, "batch ..."] | ImplicitArray
    positions: Int[Array, "batch"]  # noqa:F821
    metadata: KDACacheConfig
    layer_index: int | None = field(pytree_node=False, default=None)

    @classmethod
    def init(
        cls,
        config: KDACacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs: PartitionSpec | None = None,
    ) -> "KDACacheView":
        """Initialize a KDACacheView from a cache config.

        Creates cache tensors for KDA linear attention layers with
        separate Q/K/V conv states and recurrent state.

        Args:
            config: KDACacheConfig with cache dimensions.
            layer_index: Index of this layer in the model.
            dtype: Data type for cache tensors.
            partition_specs: Sharding specification (unused, uses config.partition_axis).

        Returns:
            KDACacheView: Initialized cache view.
        """
        paxis = config.partition_axis
        head_axis, batch_axis = paxis.head_axis, paxis.batch_axis
        if config.head_shard_axes is not None:
            # ``kda_serving_ep_split``: heads over (head axis, expert-parallel axis), and the slot axis keeps only mesh
            # axes the heads do not use (``moe_ep_carries_batch`` appends the expert axis to the batch axis).
            head_axis = tuple(config.head_shard_axes)
            batch_axis = _without_axes(batch_axis, head_axis)
        # Split the conv windows by feature over the head axis, like the recurrent state's heads. The conv is depthwise
        # and q / k / v come from column-parallel projections, so the eSurge ragged conv reads and writes the windows
        # feature-sharded; a replicated pool made XLA all-gather all three windows back on every step.
        conv_specs = PartitionSpec(batch_axis, head_axis, None)

        q_conv_state = allocate_sharded_zeros((config.batch_size, config.key_dim, config.d_conv), dtype, conv_specs)
        k_conv_state = allocate_sharded_zeros((config.batch_size, config.key_dim, config.d_conv), dtype, conv_specs)
        v_conv_state = allocate_sharded_zeros((config.batch_size, config.value_dim, config.d_conv), dtype, conv_specs)

        recurrent_state_shape = (config.batch_size, *config.recurrent_state_shape)
        # Shard the recurrent state's head axis (``[batch, heads, head_dim, d_state]``) like the hybrid cache's KDA /
        # GDN views do: replicating it over the head axis makes every device hold (and rewrite) all heads each step.
        recurrent_specs = PartitionSpec(batch_axis, *((head_axis,) + (None,) * (len(recurrent_state_shape) - 2)))
        recurrent_state = allocate_sharded_zeros(recurrent_state_shape, dtype, recurrent_specs)

        return cls(
            q_conv_state=q_conv_state,
            k_conv_state=k_conv_state,
            v_conv_state=v_conv_state,
            recurrent_state=recurrent_state,
            # Committed replicated over the mesh, the layout the model step returns: an uncommitted single-device
            # array changes layout after the first step, so every program keyed on its sharding (slot maintenance,
            # prefix snapshots) compiled again mid-serving.
            positions=allocate_sharded_zeros((config.batch_size,), jnp.int32, PartitionSpec()),
            metadata=config,
            layer_index=layer_index,
        )

    def concatenate_to_cache(
        self,
        q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        recurrent_state: Float[Array, "batch ..."] | None = None,
    ) -> tuple[None, None, KDACacheView]:
        """Update cache with new Q/K/V conv states and/or recurrent state.

        Unlike transformer KV caches that return (key, value, view), KDA cache
        returns (None, None, view) since the attention is computed differently.

        Args:
            q_conv_state: New Q convolution state. If None, keeps existing.
            k_conv_state: New K convolution state. If None, keeps existing.
            v_conv_state: New V convolution state. If None, keeps existing.
            recurrent_state: New recurrent state. If None, keeps existing.

        Returns:
            tuple: (None, None, updated_view) - None values for compatibility
                with the base interface; the updated KDACacheView.
        """
        new_q = q_conv_state if q_conv_state is not None else self.q_conv_state
        new_k = k_conv_state if k_conv_state is not None else self.k_conv_state
        new_v = v_conv_state if v_conv_state is not None else self.v_conv_state
        new_rec = recurrent_state if recurrent_state is not None else self.recurrent_state

        new_view = KDACacheView(
            q_conv_state=new_q,
            k_conv_state=new_k,
            v_conv_state=new_v,
            recurrent_state=new_rec,
            positions=self.positions,
            metadata=self.metadata,
            layer_index=self.layer_index,
        )

        return None, None, new_view

    def update_kda_states(
        self,
        new_q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        new_recurrent_state: Float[Array, "batch ..."] | None = None,
    ) -> KDACacheView:
        """Update KDA states with new values.

        Convenience method that wraps concatenate_to_cache and returns
        just the updated view.

        Args:
            new_q_conv_state: New Q convolution state. If None, keeps existing.
            new_k_conv_state: New K convolution state. If None, keeps existing.
            new_v_conv_state: New V convolution state. If None, keeps existing.
            new_recurrent_state: New recurrent state. If None, keeps existing.

        Returns:
            KDACacheView: Updated cache view with new states.
        """
        _, _, new_view = self.concatenate_to_cache(
            q_conv_state=new_q_conv_state,
            k_conv_state=new_k_conv_state,
            v_conv_state=new_v_conv_state,
            recurrent_state=new_recurrent_state,
        )
        return new_view

    def reset(self) -> KDACacheView:
        """Reset cache to zeros.

        Creates a new cache view with all states zeroed out while
        preserving metadata and layer index.

        Returns:
            KDACacheView: Fresh cache view with zeroed states.
        """
        return KDACacheView(
            q_conv_state=jnp.zeros_like(self.q_conv_state),
            k_conv_state=jnp.zeros_like(self.k_conv_state),
            v_conv_state=jnp.zeros_like(self.v_conv_state),
            recurrent_state=jnp.zeros_like(self.recurrent_state),
            positions=jnp.zeros_like(self.positions),
            metadata=self.metadata,
            layer_index=self.layer_index,
        )

    def __repr__(self) -> str:
        """Return a short ``repr`` listing the conv/recurrent state shapes.

        Returns:
            A human-readable representation of the cache view.
        """
        return (
            f"KDACacheView(q={self.q_conv_state.shape}, k={self.k_conv_state.shape}, "
            f"v={self.v_conv_state.shape}, rec={self.recurrent_state.shape}, "
            f"layer_index={self.layer_index})"
        )

    __str__ = __repr__


@auto_pytree
class KDACache(BaseCache):
    """Multi-layer KDA cache container.

    Holds a list of KDACacheView instances, one per transformer layer.
    Provides methods for initialization, serialization, and batch manipulation.

    Attributes:
        views (list): List of KDACacheView instances, one per layer.
            May contain None for uninitialized layers.

    Example:
        >>> config = KDACacheConfig.create(...)
        >>> cache = KDACache.init_cache(config)
        >>> layer_view = cache.views[layer_idx]
    """

    views: list[KDACacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: KDACacheConfig,
        dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | None = None,
    ) -> KDACache:
        """Initialize a complete KDA cache for all layers.

        Creates KDACacheView instances for each layer specified in the config.

        Args:
            config: KDACacheConfig with cache dimensions.
            dtype: Data type for cache tensors. Default: jnp.bfloat16.
            partition_specs: Sharding specification (unused, uses config).

        Returns:
            KDACache: Initialized cache with views for all layers.
        """
        if dtype is None:
            dtype = jnp.bfloat16

        return cls(
            views=[
                KDACacheView.init(
                    config=config,
                    layer_index=layer_idx,
                    dtype=dtype,
                    partition_specs=partition_specs,
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

    @classmethod
    def init_empty(cls, num_hidden_layers: int) -> KDACache:
        """Initialize an empty KDA cache with None views.

        Creates a cache with placeholder None views for lazy initialization.

        Args:
            num_hidden_layers: Number of layers to allocate slots for.

        Returns:
            KDACache: Cache with None views for each layer.
        """
        return cls(views=[None for _ in range(num_hidden_layers)])

    def reset(self) -> KDACache:
        """Reset all layer caches to zeros.

        Creates a new cache where each view has zeroed states.

        Returns:
            KDACache: New cache with all states reset.
        """
        new_views = [view.reset() if view is not None else None for view in self.views]
        return KDACache(views=new_views)

    def __repr__(self) -> str:
        """Return a short ``repr`` showing the number of layer views.

        Returns:
            A human-readable representation of the cache container.
        """
        return f"KDACache(layers={len(self.views)})"

    __str__ = __repr__


@auto_pytree
class KDAMetadata(BaseRunTimeMetadata):
    """Runtime metadata for KDA cache operations.

    Placeholder class for KDA-specific runtime metadata. Currently empty
    as KDA attention does not require additional runtime metadata beyond
    the cache state itself.

    This class exists for interface consistency with other cache types
    and may be extended in the future for KDA-specific optimizations.
    """

    ...
