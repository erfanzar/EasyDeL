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

"""TurboQuant-compressed ragged page KV cache implementation."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree, field
from jax.sharding import NamedSharding as Ns
from jaxtyping import Array, Float
from spectrax import common_types

from easydel.axis import ATTN_DP, resolve_attention_data_parallel_axis
from easydel.infra.sharding import (
    MeshLike,
    RuntimeShardingResolver,
    coerce_runtime_sharding_resolver,
    mesh_axis_size,
    resolve_stage_cache_mesh,
)
from easydel.layers.quantization import TurboQuantConfig, TurboQuantConstants

from .._abstracts import OperationsMetadata, zero_fields
from ..ragged_page.cache import (
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    cdiv,
    per_device_hbm_budget_bytes,
)

if tp.TYPE_CHECKING:
    from easydel.layers.quantization._quants import EasyQuantizer
else:
    EasyQuantizer = object

logger = get_logger(__name__)

_TQ_RESET_FIELDS = (
    "kv_pages",
    "key_indices_pages",
    "key_signs_pages",
    "key_norms_pages",
    "value_indices_pages",
    "value_norms_pages",
)


def _tq_buffer_specs(config: TurboQuantRaggedPagesCacheConfig) -> dict[str, tuple[tuple[int, ...], tp.Any, list]]:
    """Return ``{field_name: (shape, dtype, logical_axes)}`` for TurboQuant's 5 page buffers."""
    head_dim = config.k_headdim
    qjl_dim = config.turboquant_config.qjl_dim if config.turboquant_config.qjl_dim is not None else head_dim
    base = (config.num_pages, config.page_size, config.num_kv_heads)
    page_axis = ATTN_DP if config.data_parallel_size > 1 else common_types.EMPTY
    axes_4d = [page_axis, common_types.EMPTY, common_types.KV_HEAD, common_types.EMPTY]
    axes_3d = [page_axis, common_types.EMPTY, common_types.KV_HEAD]
    return {
        "key_indices_pages": ((*base, head_dim // 2), np.uint8, axes_4d),
        "key_signs_pages": ((*base, qjl_dim // 8), np.uint8, axes_4d),
        "key_norms_pages": ((*base, 2), jnp.bfloat16, axes_4d),
        "value_indices_pages": ((*base, head_dim // 2), np.uint8, axes_4d),
        "value_norms_pages": (base, jnp.bfloat16, axes_3d),
    }


@auto_pytree
class TurboQuantRaggedPagesCacheConfig(RaggedPagesCacheConfig):
    """Configuration for TurboQuant-compressed ragged pages cache."""

    turboquant_config: TurboQuantConfig = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        mesh: MeshLike,
        runtime_sharding_resolver: RuntimeShardingResolver,
        turboquant_config: TurboQuantConfig,
        num_hidden_layers: int,
        num_kv_heads: int,
        max_model_length: int,
        kv_head_dim_size: int,
        hbm_utilization: float = 0.9,
        page_size: int = 128,
        reserved_bytes_per_device: int = 0,
    ) -> TurboQuantRaggedPagesCacheConfig:
        """Create a TurboQuant cache config sized to available HBM."""
        mesh = resolve_stage_cache_mesh(mesh)
        runtime_sharding_resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        data_parallel_size = mesh_axis_size(mesh, resolve_attention_data_parallel_axis(runtime_sharding_resolver))
        kv_head_size = mesh_axis_size(mesh, runtime_sharding_resolver.paxis.kv_head_axis)
        budget = per_device_hbm_budget_bytes(
            hbm_utilization, mode="free", mesh=mesh, reserved_bytes=reserved_bytes_per_device
        )
        available_alloc = budget * kv_head_size * max(1, data_parallel_size)

        head_dim = kv_head_dim_size
        qjl_dim = turboquant_config.qjl_dim if turboquant_config.qjl_dim is not None else head_dim
        page_bytes_per_layer = page_size * num_kv_heads * (head_dim + qjl_dim // 8 + 6)
        num_pages = int(available_alloc) // int(num_hidden_layers * page_bytes_per_layer)
        if data_parallel_size > 1:
            num_pages = (num_pages // data_parallel_size) * data_parallel_size
        if num_pages <= 0:
            raise ValueError("Computed `num_pages` is non-positive; increase `hbm_utilization` or reduce model size.")

        compression_ratio = (page_size * num_kv_heads * head_dim * 4) / page_bytes_per_layer
        logger.info(
            f"TurboQuant cache: {num_pages=} pages, {page_bytes_per_layer=}B/layer/page, "
            f"compression={compression_ratio:.1f}x vs bf16, "
            f"capacity={int(num_pages * page_size / 1000)}K tokens"
        )
        return cls(
            num_hidden_layers=num_hidden_layers,
            max_model_length=max_model_length,
            num_kv_heads=num_kv_heads,
            k_headdim=head_dim,
            v_headdim=head_dim,
            hbm_utilization=hbm_utilization,
            data_parallel_size=data_parallel_size,
            page_size=page_size,
            num_pages=num_pages,
            max_num_pages_per_req=cdiv(max_model_length, page_size),
            num_slices_per_kv_cache_update_page=1,
            version="v3",
            _kvdtype_str="bfloat16",
            turboquant_config=turboquant_config,
        )


@auto_pytree
class TurboQuantRaggedPagesCacheView(RaggedPagesCacheView):
    """Per-layer view into the TurboQuant-compressed page cache."""

    key_indices_pages: Array = None
    key_signs_pages: Array = None
    key_norms_pages: Float[Array, "num_pages page_size num_kv_heads two"] = None
    value_indices_pages: Array = None
    value_norms_pages: Float[Array, "num_pages page_size num_kv_heads"] = None
    constants: TurboQuantConstants = field(pytree_node=False, default=None)

    @classmethod
    def init(
        cls,
        config: TurboQuantRaggedPagesCacheConfig,
        layer_index: int | None = None,
        *,
        mesh: MeshLike | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        quantizer: EasyQuantizer | None = None,
        constants: TurboQuantConstants | None = None,
    ) -> TurboQuantRaggedPagesCacheView:
        """Initialize one TurboQuant cache view with zeroed compressed page buffers."""
        del quantizer
        mesh = resolve_stage_cache_mesh(mesh)
        resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        layer_idx = layer_index or 0
        if constants is None:
            constants = TurboQuantConstants.generate(config.turboquant_config, config.k_headdim, layer_idx, mesh=mesh)
        with jax.named_scope("easydel-turboquant-cache-init"):
            buffers = {
                name: jax.device_put(
                    np.zeros(shape, dtype=dtype),
                    Ns(mesh=mesh, spec=resolver.resolve(axes=axes, mode=common_types.MODE_PREFILL, shape=shape)),
                )
                for name, (shape, dtype, axes) in _tq_buffer_specs(config).items()
            }
        return cls(
            metadata=config,
            layer_index=layer_idx,
            kv_pages=jnp.zeros((), dtype=jnp.bfloat16),
            runtime_sharding_resolver=resolver,
            constants=constants,
            **buffers,
        )

    def reset(self) -> TurboQuantRaggedPagesCacheView:
        """Zero all compressed KV buffers while preserving quantization constants."""
        return zero_fields(self, _TQ_RESET_FIELDS)

    @classmethod
    def init_all_layers(
        cls,
        config: TurboQuantRaggedPagesCacheConfig,
        num_layers: int,
        *,
        mesh: MeshLike | None = None,
        runtime_sharding_resolver: RuntimeShardingResolver | None = None,
        layer_indices: list[int] | None = None,
    ) -> list[TurboQuantRaggedPagesCacheView]:
        """Batch-allocate TurboQuant cache views for all layers using pre-resolved shardings."""
        resolver = coerce_runtime_sharding_resolver(runtime_sharding_resolver, mesh=mesh)
        if layer_indices is None:
            layer_indices = list(range(num_layers))
        elif len(layer_indices) != int(num_layers):
            raise ValueError("`layer_indices` length must match `num_layers` for TurboQuant batch cache init.")

        specs = _tq_buffer_specs(config)
        shardings = {
            name: Ns(mesh=mesh, spec=resolver.resolve(axes=axes, mode=common_types.MODE_PREFILL, shape=shape))
            for name, (shape, _, axes) in specs.items()
        }
        logger.info(f"Batch-allocating TurboQuant cache for {num_layers} layers via device_put")
        views = [
            cls(
                metadata=config,
                layer_index=int(layer_index),
                kv_pages=jax.device_put(np.zeros((), dtype=np.float32)),
                runtime_sharding_resolver=resolver,
                constants=TurboQuantConstants.generate(
                    config.turboquant_config, config.k_headdim, int(layer_index), mesh=mesh
                ),
                **{
                    name: jax.device_put(np.zeros(shape, dtype=dtype), shardings[name])
                    for name, (shape, dtype, _) in specs.items()
                },
            )
            for layer_index in layer_indices
        ]
        logger.info(f"Batch allocation complete for {num_layers} layers")
        return views

    def concatenate_to_cache(
        self,
        key: Float[Array, "batch seq_len num_key_heads head_dim"],
        value: Float[Array, "batch seq_len num_value_heads head_dim"],
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    ) -> TurboQuantRaggedPagesCacheView:
        """No-op: TurboQuant v3 writes and compresses inside the attention kernel."""
        return self

    def __repr__(self) -> str:
        ki_shape = getattr(self.key_indices_pages, "shape", None)
        return f"{self.__class__.__name__}(layer_index={self.layer_index}, key_indices_shape={ki_shape})"

    __str__ = __repr__


@auto_pytree
class TurboQuantRaggedPagesCache(RaggedPagesCache):
    """Multi-layer container for TurboQuant-compressed ragged page caches."""

    views: list[TurboQuantRaggedPagesCacheView | None]

    @classmethod
    def init_cache(
        cls,
        mesh: MeshLike,
        config: TurboQuantRaggedPagesCacheConfig,
        runtime_sharding_resolver: RuntimeShardingResolver,
        quantizer: EasyQuantizer | None = None,
    ) -> TurboQuantRaggedPagesCache:
        """Allocate per-layer TurboQuant views."""
        del quantizer
        views = []
        for i in range(config.num_hidden_layers):
            with spx.assign_stage(total=config.num_hidden_layers, current=i):
                views.append(
                    TurboQuantRaggedPagesCacheView.init(
                        config=config, layer_index=i, mesh=mesh, runtime_sharding_resolver=runtime_sharding_resolver
                    )
                )
        return cls(views=views)
