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

"""Hybrid cache for models mixing full, linear (GDN/SSM), KDA, and parallel-hybrid layers."""

from __future__ import annotations

import typing as tp

import jax
from eformer.jaximus import ImplicitArray
from eformer.pytree import auto_pytree, field, xTree
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import PartitionAxis, with_sharding_constraint

from .._abstracts import BaseCache, BaseCacheConfig, BaseCacheView, BaseRunTimeMetadata, zero_fields

if tp.TYPE_CHECKING:
    from ..kda.cache import KDACacheView
    from ..ragged_page.cache import RaggedPagesCacheView
    from ..recurrent.cache import RecurrentCacheView
    from ..transformer.cache import TransformerCacheView
    from ..unified_attention.cache import UnifiedAttentionCacheView
else:
    KDACacheView, RecurrentCacheView, TransformerCacheView, RaggedPagesCacheView, UnifiedAttentionCacheView = [xTree] * 5

HYBRID = "hybrid"
HYBRID_SLIDING = "hybrid_sliding"
FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"
KDA_LINEAR_ATTENTION = "kda_linear_attention"
PARALLEL_HYBRID = "parallel_hybrid"
LayerType = tp.Literal[
    "full_attention",
    "linear_attention",
    "kda_linear_attention",
    "parallel_hybrid",
    "hybrid",
    "hybrid_sliding",
]
_VALID_LAYER_TYPES = {
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    KDA_LINEAR_ATTENTION,
    PARALLEL_HYBRID,
    HYBRID,
    HYBRID_SLIDING,
}
RECURRENT_STATE_DTYPE_CACHE = "cache"

_LAYER_RESET_FIELDS: dict[str, tuple[str, ...]] = {
    FULL_ATTENTION: ("key", "value", "positions"),
    LINEAR_ATTENTION: ("conv_state", "recurrent_state", "positions"),
    KDA_LINEAR_ATTENTION: ("q_conv_state", "k_conv_state", "v_conv_state", "recurrent_state", "positions"),
    PARALLEL_HYBRID: ("key", "value", "conv_state", "recurrent_state", "positions"),
}
_LAYER_REPR_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    FULL_ATTENTION: (("key", "key"), ("value", "value")),
    LINEAR_ATTENTION: (("conv_state", "conv_state"), ("recurrent_state", "recurrent_state")),
    KDA_LINEAR_ATTENTION: (
        ("q_conv", "q_conv_state"),
        ("k_conv", "k_conv_state"),
        ("v_conv", "v_conv_state"),
        ("recurrent", "recurrent_state"),
    ),
    PARALLEL_HYBRID: (
        ("key", "key"),
        ("value", "value"),
        ("conv_state", "conv_state"),
        ("recurrent_state", "recurrent_state"),
    ),
}
_MIRROR_FIELDS = ("conv_state", "recurrent_state", "positions", "seqlen_offset")


def _linear_recurrent_state_dtype(cache_dtype: jnp.dtype, recurrent_state_dtype: str | None = None) -> jnp.dtype:
    """Return storage dtype for GDN/KDA recurrent state (defaults to float32)."""
    if recurrent_state_dtype is None:
        return jnp.float32
    if recurrent_state_dtype == RECURRENT_STATE_DTYPE_CACHE:
        return cache_dtype
    return jnp.dtype(recurrent_state_dtype)


def _sharded_zeros(shape: tuple[int, ...], dtype: jnp.dtype, spec: PartitionSpec) -> Array:
    return with_sharding_constraint(arr=jnp.zeros(shape=shape, dtype=dtype), sharding=spec)


def _update_kv_rows(old: Array, new: Array, positions: Array) -> Array:
    pos = jnp.broadcast_to(jnp.asarray(positions, dtype=jnp.int32), (new.shape[0],))
    return jax.vmap(lambda row, block, p: lax.dynamic_update_slice(row, block, (p, 0, 0)))(
        old, new.astype(old.dtype), pos
    )


@auto_pytree
class HybridCacheConfig(BaseCacheConfig):
    """Static configuration for hybrid attention caches."""

    num_hidden_layers: int = field(pytree_node=False)
    partition_axis: PartitionAxis = field(pytree_node=False)
    batch_size: int = field(pytree_node=False)
    sequence_length: int = field(pytree_node=False)
    num_key_value_heads: int = field(pytree_node=False)
    head_dim: int = field(pytree_node=False)
    d_inner: int = field(pytree_node=False)
    d_conv: int = field(pytree_node=False)
    d_state: int = field(pytree_node=False)
    num_attention_heads: int = field(pytree_node=False)
    layer_types: tuple[str, ...] = field(pytree_node=False)
    recurrent_state_dtype: str | None = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        num_hidden_layers: int,
        partition_axis: PartitionAxis,
        batch_size: int,
        sequence_length: int,
        num_key_value_heads: int,
        head_dim: int,
        d_inner: int,
        d_conv: int,
        d_state: int,
        layer_types: tuple[str, ...] | list[str],
        num_attention_heads: int | None = None,
        recurrent_state_dtype: tp.Any = None,
    ) -> HybridCacheConfig:
        """Validate dimensions and layer types and build a :class:`HybridCacheConfig`."""
        for name, val in (
            ("batch_size", batch_size),
            ("sequence_length", sequence_length),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("d_inner", d_inner),
            ("d_conv", d_conv),
            ("d_state", d_state),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive")
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(layer_types)}) must match num_hidden_layers ({num_hidden_layers})"
            )
        for i, lt in enumerate(layer_types):
            if lt not in _VALID_LAYER_TYPES:
                raise ValueError(f"Invalid layer_type at index {i}: {lt}. Must be one of {_VALID_LAYER_TYPES}")
        normalized = tuple(PARALLEL_HYBRID if lt in (HYBRID, HYBRID_SLIDING) else lt for lt in layer_types)
        if recurrent_state_dtype is not None and recurrent_state_dtype != RECURRENT_STATE_DTYPE_CACHE:
            recurrent_state_dtype = jnp.dtype(recurrent_state_dtype).name
        return cls(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            d_inner=d_inner,
            d_conv=d_conv,
            d_state=d_state,
            num_attention_heads=num_key_value_heads if num_attention_heads is None else num_attention_heads,
            layer_types=normalized,
            recurrent_state_dtype=recurrent_state_dtype,
        )

    def is_full_attention(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == FULL_ATTENTION

    def is_linear_attention(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == LINEAR_ATTENTION

    def is_kda_attention(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == KDA_LINEAR_ATTENTION

    def is_parallel_hybrid(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == PARALLEL_HYBRID


@auto_pytree
class HybridCacheView(BaseCacheView):
    """Single-layer view allocating only the KV and/or recurrent tensors needed for ``layer_type``."""

    key: Float[Array, "batch seq num_kv_heads head_dim"] | ImplicitArray | None
    value: Float[Array, "batch seq num_kv_heads head_dim"] | ImplicitArray | None
    conv_state: Float[Array, "batch d_inner d_conv"] | ImplicitArray | None
    recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | ImplicitArray | None
    positions: Int[Array, "batch"]  # noqa: F821
    metadata: HybridCacheConfig
    q_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray | None = None
    k_conv_state: Float[Array, "batch key_dim d_conv"] | ImplicitArray | None = None
    v_conv_state: Float[Array, "batch value_dim d_conv"] | ImplicitArray | None = None
    layer_index: int | None = field(pytree_node=False, default=None)
    layer_type: str = field(pytree_node=False, default=FULL_ATTENTION)

    @classmethod
    def init(
        cls,
        config: HybridCacheConfig,
        layer_index: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        partition_specs: PartitionSpec | None = None,
    ) -> HybridCacheView:
        """Allocate sharded state tensors appropriate for ``config.layer_types[layer_index]``."""
        layer_type = config.layer_types[layer_index] if layer_index is not None else FULL_ATTENTION
        paxis = config.partition_axis
        kv_spec = partition_specs or PartitionSpec(paxis.batch_axis, paxis.sequence_axis, paxis.head_axis, None)
        rec_spec = PartitionSpec(paxis.batch_axis, paxis.head_axis, None, None)
        rec_dtype = _linear_recurrent_state_dtype(dtype, config.recurrent_state_dtype)

        key = value = conv_state = recurrent_state = q_conv = k_conv = v_conv = None
        if layer_type in (FULL_ATTENTION, PARALLEL_HYBRID):
            kv_shape = (config.batch_size, config.sequence_length, config.num_key_value_heads, config.head_dim)
            key = _sharded_zeros(kv_shape, dtype, kv_spec)
            value = _sharded_zeros(kv_shape, dtype, kv_spec)
        if layer_type in (LINEAR_ATTENTION, PARALLEL_HYBRID):
            conv_state = _sharded_zeros(
                (config.batch_size, config.d_inner, config.d_conv), dtype, PartitionSpec(paxis.batch_axis, None, None)
            )
            recurrent_state = _sharded_zeros(
                (config.batch_size, config.num_attention_heads, config.head_dim, config.d_state), rec_dtype, rec_spec
            )
        elif layer_type == KDA_LINEAR_ATTENTION:
            key_dim = config.num_attention_heads * config.head_dim
            conv_spec = PartitionSpec(paxis.batch_axis, paxis.head_axis, None)
            q_conv = _sharded_zeros((config.batch_size, key_dim, config.d_conv), dtype, conv_spec)
            k_conv = _sharded_zeros((config.batch_size, key_dim, config.d_conv), dtype, conv_spec)
            v_conv = _sharded_zeros((config.batch_size, config.d_state, config.d_conv), dtype, conv_spec)
            recurrent_state = _sharded_zeros(
                (config.batch_size, config.num_attention_heads, config.head_dim, config.d_state), rec_dtype, rec_spec
            )

        return cls(
            key=key,
            value=value,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            q_conv_state=q_conv,
            k_conv_state=k_conv,
            v_conv_state=v_conv,
            positions=_sharded_zeros((config.batch_size,), jnp.int32, PartitionSpec()),
            metadata=config,
            layer_index=layer_index,
            layer_type=layer_type,
        )

    def concatenate_to_cache(
        self,
        key_states: Float[Array, "batch seq_len num_kv_heads head_dim"] | None = None,
        value_states: Float[Array, "batch seq_len num_kv_heads head_dim"] | None = None,
        conv_state: Float[Array, "batch d_inner d_conv"] | None = None,
        recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
        q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        cache_position: Int[Array, "batch"] | None = None,  # noqa: F821
    ) -> tuple[
        Float[Array, "batch seq num_kv_heads head_dim"] | ImplicitArray | None,
        Float[Array, "batch seq num_kv_heads head_dim"] | ImplicitArray | None,
        HybridCacheView,
    ]:
        """Update KV and/or recurrent/conv buffers according to ``self.layer_type``."""
        if self.layer_type in (FULL_ATTENTION, PARALLEL_HYBRID):
            new_key, new_val, new_pos = self.key, self.value, self.positions
            if key_states is not None and value_states is not None:
                pos = self.positions if cache_position is None else cache_position
                new_key = _update_kv_rows(self.key, key_states, pos)
                new_val = _update_kv_rows(self.value, value_states, pos)
                new_pos = pos + key_states.shape[1]
            elif self.layer_type == FULL_ATTENTION:
                return self.key, self.value, self
            updates: dict[str, tp.Any] = {"key": new_key, "value": new_val, "positions": new_pos}
            if self.layer_type == PARALLEL_HYBRID:
                updates["conv_state"] = self.conv_state if conv_state is None else conv_state
                updates["recurrent_state"] = self.recurrent_state if recurrent_state is None else recurrent_state
            return new_key, new_val, self.replace(**updates)

        if self.layer_type == LINEAR_ATTENTION:
            return (
                None,
                None,
                self.replace(
                    conv_state=self.conv_state if conv_state is None else conv_state,
                    recurrent_state=self.recurrent_state if recurrent_state is None else recurrent_state,
                ),
            )
        if self.layer_type == KDA_LINEAR_ATTENTION:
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
        raise ValueError(f"Unknown layer_type: {self.layer_type}")

    def update_conv_state(
        self,
        new_hidden_state: Float[Array, "batch d_inner"],
        cache_position: Int[Array, "..."] | None = None,
    ) -> HybridCacheView:
        """Roll ``conv_state`` and insert ``new_hidden_state`` at the trailing slot."""
        if self.layer_type not in (LINEAR_ATTENTION, PARALLEL_HYBRID):
            raise ValueError(
                f"update_conv_state is only valid for linear_attention or parallel_hybrid layers, got {self.layer_type}"
            )
        conv_state = jnp.roll(self.conv_state, shift=-1, axis=-1).at[:, :, -1].set(new_hidden_state)
        if cache_position is None:
            return self.replace(conv_state=conv_state)
        positions = jnp.broadcast_to(jnp.asarray(cache_position, dtype=self.positions.dtype) + 1, self.positions.shape)
        return self.replace(conv_state=conv_state, positions=positions)

    def update_kda_states(
        self,
        new_q_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_k_conv_state: Float[Array, "batch key_dim d_conv"] | None = None,
        new_v_conv_state: Float[Array, "batch value_dim d_conv"] | None = None,
        new_recurrent_state: Float[Array, "batch num_heads head_dim d_state"] | None = None,
    ) -> HybridCacheView:
        """Convenience wrapper updating KDA conv and recurrent states."""
        return self.concatenate_to_cache(
            q_conv_state=new_q_conv_state,
            k_conv_state=new_k_conv_state,
            v_conv_state=new_v_conv_state,
            recurrent_state=new_recurrent_state,
        )[2]

    def reset(self) -> HybridCacheView:
        """Zero every active tensor for this layer type."""
        fields = _LAYER_RESET_FIELDS.get(self.layer_type)
        if fields is None:
            raise ValueError(f"Unknown layer_type: {self.layer_type}")
        return zero_fields(self, fields)

    def __repr__(self) -> str:
        parts = [f"layer_type={self.layer_type}"]
        for label, attr in _LAYER_REPR_FIELDS.get(self.layer_type, ()):
            val = getattr(self, attr)
            parts.append(f"{label}={val.shape if val is not None else None}")
        parts.append(f"layer_index={self.layer_index}")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    __str__ = __repr__


@auto_pytree(frozen=False)
class ParallelHybridCacheView(BaseCacheView):
    """Composite view pairing an attention cache view with a :class:`RecurrentCacheView`."""

    transformer: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None
    recurrent: RecurrentCacheView | None
    conv_state: Float[Array, "batch conv_dim conv_kernel_size"] | ImplicitArray | None = None
    recurrent_state: Float[Array, "batch ..."] | ImplicitArray | None = None
    positions: Int[Array, "batch"] | None = None  # noqa: F821
    seqlen_offset: Int[Array, ""] | None = None
    layer_index: int | None = field(pytree_node=False, default=None)

    def __post_init__(self):
        if self.recurrent is None:
            return
        resolved = {
            name: (val if (val := getattr(self, name)) is not None else getattr(self.recurrent, name, None))
            for name in _MIRROR_FIELDS
        }
        for name, val in resolved.items():
            setattr(self, name, val)
        if any(getattr(self.recurrent, name, None) is not resolved[name] for name in _MIRROR_FIELDS):
            updates = {k: v for k, v in resolved.items() if k != "seqlen_offset" or v is not None}
            self.recurrent = self.recurrent.replace(**updates)

    @property
    def is_ragged(self) -> bool:
        from easydel.caching.ragged_page.cache import RaggedPagesCacheView as _RPC
        from easydel.caching.unified_attention.cache import UnifiedAttentionCacheView as _UAC

        return isinstance(self.transformer, (_RPC, _UAC))

    def _require_transformer_attr(self, name: str):
        if self.transformer is None:
            return None
        val = getattr(self.transformer, name, None)
        if val is None and not self.is_ragged:
            raise AttributeError(
                f"ParallelHybridCacheView.transformer ({type(self.transformer).__name__}) has no attribute '{name}'"
            )
        return val

    @property
    def key(self):
        return self._require_transformer_attr("key")

    @property
    def value(self):
        return self._require_transformer_attr("value")

    @property
    def indexes(self):
        return self._require_transformer_attr("indexes")

    @property
    def starts(self):
        return self._require_transformer_attr("starts")

    @property
    def masking_details(self):
        return getattr(self.transformer, "masking_details", None)

    @property
    def metadata(self):
        return getattr(self.transformer, "metadata", None)

    @property
    def kv_pages(self):
        return getattr(self.transformer, "kv_pages", None)

    @kv_pages.setter
    def kv_pages(self, value):
        if self.transformer is not None:
            self.transformer.kv_pages = value

    def reset(self) -> ParallelHybridCacheView:
        """Reset both inner cache views and keep mirrored recurrent fields aligned."""
        transformer = self.transformer.reset() if self.transformer is not None else None
        recurrent = self.recurrent.reset() if self.recurrent is not None else None
        return self.replace(
            transformer=transformer,
            recurrent=recurrent,
            **{name: getattr(recurrent, name, None) for name in _MIRROR_FIELDS},
        )

    @classmethod
    def init(cls, metadata: BaseCacheConfig, *args, **kwargs) -> ParallelHybridCacheView:
        """Wrap explicit ``transformer`` and ``recurrent`` views."""
        del metadata, args
        transformer = kwargs.pop("transformer", None)
        recurrent = kwargs.pop("recurrent", None)
        layer_index = kwargs.pop("layer_index", None)
        if transformer is None or recurrent is None:
            raise ValueError("ParallelHybridCacheView.init requires `transformer` and `recurrent`.")
        if kwargs:
            raise TypeError(f"Unexpected kwargs for ParallelHybridCacheView.init: {tuple(kwargs.keys())}")
        return cls(transformer=transformer, recurrent=recurrent, layer_index=layer_index)

    def concatenate_to_cache(self, *args, **kwargs):
        """Dispatch to the inner attention or recurrent view based on keyword arguments."""
        del args
        is_ragged_call = self.is_ragged and "key" in kwargs and "value" in kwargs
        is_transformer_call = "query" in kwargs or ("key" in kwargs and "value" in kwargs and "mask_info" in kwargs)
        is_recurrent_call = "conv_state" in kwargs or "recurrent_state" in kwargs

        if is_ragged_call:
            return self.replace(transformer=self.transformer.concatenate_to_cache(**kwargs))
        if is_transformer_call and is_recurrent_call:
            raise TypeError("ParallelHybridCacheView.concatenate_to_cache received mixed transformer + recurrent args.")
        if is_transformer_call:
            k, v, mask_info, new_t, masking_details = self.transformer.concatenate_to_cache(**kwargs)
            return k, v, mask_info, self.replace(transformer=new_t), masking_details
        if is_recurrent_call:
            conv, rec, new_r = self.recurrent.concatenate_to_cache(**kwargs)
            new_view = self.replace(
                recurrent=new_r,
                conv_state=conv,
                recurrent_state=rec,
                positions=getattr(new_r, "positions", self.positions),
                seqlen_offset=getattr(new_r, "seqlen_offset", self.seqlen_offset),
            )
            return conv, rec, new_view
        raise TypeError(
            "ParallelHybridCacheView.concatenate_to_cache expected transformer-style args "
            "(query/key/value/...), ragged-style args (key/value/cache_metadata), "
            "or recurrent-style args (conv_state/recurrent_state)."
        )


@auto_pytree(max_print_length=int(1e6))
class HybridCache(BaseCache):
    """Multi-layer cache container for hybrid attention architectures."""

    views: list[
        KDACacheView | RecurrentCacheView | TransformerCacheView | HybridCacheView | ParallelHybridCacheView | None
    ]

    @classmethod
    def init_cache(
        cls,
        config: HybridCacheConfig,
        dtype: jnp.dtype | None = None,
        partition_specs: PartitionSpec | None = None,
    ) -> HybridCache:
        """Initialize per-layer hybrid views."""
        dtype = jnp.bfloat16 if dtype is None else dtype
        return cls(
            views=[
                HybridCacheView.init(config=config, layer_index=i, dtype=dtype, partition_specs=partition_specs)
                for i in range(config.num_hidden_layers)
            ]
        )

    def get_view(
        self, layer_idx: int
    ) -> KDACacheView | RecurrentCacheView | TransformerCacheView | HybridCacheView | ParallelHybridCacheView | None:
        return self.views[layer_idx]

    def update_view(self, layer_idx: int, view: HybridCacheView) -> HybridCache:
        new_views = list(self.views)
        new_views[layer_idx] = view
        return self.replace(views=new_views)


@auto_pytree
class HybridMetadata(BaseRunTimeMetadata):
    """Runtime metadata for hybrid caches (embeds transformer cursor fields)."""

    postpadded: bool = field(pytree_node=False, default=False)
    starts: tp.Any | None = None
    indexes: tp.Any | None = None
