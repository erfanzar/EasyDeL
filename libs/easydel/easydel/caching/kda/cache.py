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

"""KDA (Key-Driven Attention) cache with separate Q/K/V conv states and recurrent state."""

from __future__ import annotations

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
    without_partition_axes,
    zero_fields,
)
from ..budget import allocate_sharded_zeros, sharded_tensor_bytes_per_device

_without_axes = without_partition_axes


@auto_pytree
class KDACacheConfig(BaseCacheConfig):
    """Static configuration for KDA linear attention caches."""

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    key_dim: int = field(pytree_node=False)
    value_dim: int = field(pytree_node=False)
    d_conv: int = field(pytree_node=False)
    recurrent_state_shape: tuple[int, ...] = field(pytree_node=False)
    head_shard_axes: tuple[str, ...] | None = field(pytree_node=False, default=None)

    def _resolved_specs(self) -> tuple[PartitionSpec, PartitionSpec]:
        paxis = self.partition_axis
        head_axis, batch_axis = paxis.head_axis, paxis.batch_axis
        if self.head_shard_axes is not None:
            head_axis = tuple(self.head_shard_axes)
            batch_axis = without_partition_axes(batch_axis, head_axis)
        conv_spec = PartitionSpec(batch_axis, head_axis, None)
        rec_spec = PartitionSpec(batch_axis, head_axis, *((None,) * (len(self.recurrent_state_shape) - 1)))
        return conv_spec, rec_spec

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
        """Validate dimensions and create a :class:`KDACacheConfig`."""
        for name, val in (
            ("num_hidden_layers", num_hidden_layers),
            ("batch_size", batch_size),
            ("key_dim", key_dim),
            ("value_dim", value_dim),
            ("d_conv", d_conv),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")
        axes = (
            None
            if head_shard_axes is None
            else ((head_shard_axes,) if isinstance(head_shard_axes, str) else tuple(head_shard_axes))
        )
        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            key_dim=key_dim,
            value_dim=value_dim,
            d_conv=d_conv,
            recurrent_state_shape=recurrent_state_shape,
            head_shard_axes=axes,
        )

    def bytes_per_device(self, *, dtype: jnp.dtype, mesh: object | None = None) -> int:
        """Estimate per-device HBM bytes for one KDA layer's conv, recurrent, and position buffers."""
        conv_spec, rec_spec = self._resolved_specs()
        return (
            2 * sharded_tensor_bytes_per_device((self.batch_size, self.key_dim, self.d_conv), dtype, conv_spec, mesh)
            + sharded_tensor_bytes_per_device((self.batch_size, self.value_dim, self.d_conv), dtype, conv_spec, mesh)
            + sharded_tensor_bytes_per_device((self.batch_size, *self.recurrent_state_shape), dtype, rec_spec, mesh)
            + sharded_tensor_bytes_per_device((self.batch_size,), jnp.int32, PartitionSpec(), mesh)
        )


@auto_pytree
class KDACacheView(BaseCacheView):
    """Single-layer KDA cache view storing Q/K/V conv windows and recurrent state."""

    q_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray
    k_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray
    v_conv_state: Float[Array, "batch value_dim d_conv"] | ImplicitArray
    recurrent_state: Float[Array, "batch ..."] | ImplicitArray
    positions: Int[Array, "batch"]  # noqa: F821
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
    ) -> KDACacheView:
        """Allocate zeroed sharded Q/K/V conv windows, recurrent state, and positions."""
        del partition_specs
        conv_spec, rec_spec = config._resolved_specs()
        return cls(
            q_conv_state=allocate_sharded_zeros((config.batch_size, config.key_dim, config.d_conv), dtype, conv_spec),
            k_conv_state=allocate_sharded_zeros((config.batch_size, config.key_dim, config.d_conv), dtype, conv_spec),
            v_conv_state=allocate_sharded_zeros((config.batch_size, config.value_dim, config.d_conv), dtype, conv_spec),
            recurrent_state=allocate_sharded_zeros((config.batch_size, *config.recurrent_state_shape), dtype, rec_spec),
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
        """Update non-None Q/K/V conv windows and/or recurrent state."""
        return (
            None,
            None,
            self.replace(
                q_conv_state=self.q_conv_state if q_conv_state is None else q_conv_state,
                k_conv_state=self.k_conv_state if k_conv_state is None else k_conv_state,
                v_conv_state=self.v_conv_state if v_conv_state is None else v_conv_state,
                recurrent_state=self.recurrent_state if recurrent_state is None else recurrent_state,
            ),
        )

    def update_kda_states(
        self,
        new_q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        new_recurrent_state: Float[Array, "batch ..."] | None = None,
    ) -> KDACacheView:
        """Convenience wrapper returning the updated :class:`KDACacheView`."""
        return self.concatenate_to_cache(
            q_conv_state=new_q_conv_state,
            k_conv_state=new_k_conv_state,
            v_conv_state=new_v_conv_state,
            recurrent_state=new_recurrent_state,
        )[2]

    def reset(self) -> KDACacheView:
        """Zero Q/K/V conv windows, recurrent state, and positions."""
        return zero_fields(self, ("q_conv_state", "k_conv_state", "v_conv_state", "recurrent_state", "positions"))

    def __repr__(self) -> str:
        return (
            f"KDACacheView(q={self.q_conv_state.shape}, k={self.k_conv_state.shape}, "
            f"v={self.v_conv_state.shape}, rec={self.recurrent_state.shape}, layer_index={self.layer_index})"
        )

    __str__ = __repr__


@auto_pytree
class KDACache(BaseCache):
    """Multi-layer KDA cache container."""

    views: list[KDACacheView | None]

    @classmethod
    def init_cache(
        cls,
        config: KDACacheConfig,
        dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | None = None,
    ) -> KDACache:
        """Initialize views for all layers."""
        dtype = jnp.bfloat16 if dtype is None else dtype
        return cls(
            views=[
                KDACacheView.init(config=config, layer_index=i, dtype=dtype, partition_specs=partition_specs)
                for i in range(config.num_hidden_layers)
            ]
        )

    def __repr__(self) -> str:
        return f"KDACache(layers={len(self.views)})"

    __str__ = __repr__


@auto_pytree
class KDAMetadata(BaseRunTimeMetadata):
    """Runtime metadata placeholder for KDA cache operations."""
