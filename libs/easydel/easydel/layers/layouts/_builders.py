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

"""Builder and activation-splitter helpers for fused column-parallel projections."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias, cast

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.typing import DTypeLike

from easydel.layers.linears import ColumnParallelLinear

from ._dense import dense_gate_up_layout, dense_qkv_layout
from ._runtime import split_interleaved_pair_last_axis, split_interleaved_segments_last_axis

if TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig
    from easydel.infra.sharding import TensorLayout

Initializer: TypeAlias = Callable[[jax.Array, tuple[int, ...], DTypeLike], jax.Array]


def _default_kernel_init(config: EasyDeLBaseConfig) -> Initializer:
    return jax.nn.initializers.normal(config.initializer_range)


def build_fused_gate_up_projection(
    *,
    config: EasyDeLBaseConfig,
    intermediate_size: int,
    dtype: DTypeLike,
    param_dtype: DTypeLike,
    precision: jax.lax.PrecisionLike,
    rngs: spx.Rngs,
    use_bias: bool = False,
    target_prefix: str = "gate_up_proj",
    gate_prefix: str = "gate_proj",
    up_prefix: str = "up_proj",
    kernel_init: Initializer | None = None,
    sharding_layout: TensorLayout | object | None = None,
    bias_sharding_layout: TensorLayout | object | None = None,
) -> ColumnParallelLinear:
    """Build a column-parallel fused ``[gate | up]`` MLP projection."""
    layout = dense_gate_up_layout(
        intermediate_size, gate_prefix=gate_prefix, up_prefix=up_prefix, target_prefix=target_prefix
    )
    return ColumnParallelLinear(
        config.hidden_size,
        layout.segment_sizes,
        rngs=rngs,
        use_bias=use_bias,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        kernel_init=kernel_init or _default_kernel_init(config),
        layout=layout,
        sharding_layout=sharding_layout,
        bias_sharding_layout=bias_sharding_layout,
    )


def split_fused_gate_up_projection(gate_up: jax.Array, *, config: EasyDeLBaseConfig) -> tuple[jax.Array, jax.Array]:
    """TP-aware split of a fused ``[gate | up]`` activation into ``(gate, up)``."""
    return split_interleaved_pair_last_axis(gate_up, config=config)


def build_fused_qkv_projection(
    *,
    config: EasyDeLBaseConfig,
    q_size: int,
    kv_size: int,
    dtype: DTypeLike,
    param_dtype: DTypeLike,
    precision: jax.lax.PrecisionLike,
    rngs: spx.Rngs,
    use_bias: bool = False,
    target_prefix: str = "qkv_proj",
    query_prefix: str = "q_proj",
    key_prefix: str = "k_proj",
    value_prefix: str = "v_proj",
    kernel_init: Initializer | None = None,
) -> ColumnParallelLinear:
    """Build a column-parallel fused ``[Q | K | V]`` attention projection."""
    layout = dense_qkv_layout(
        q_size,
        kv_size,
        query_prefix=query_prefix,
        key_prefix=key_prefix,
        value_prefix=value_prefix,
        target_prefix=target_prefix,
    )
    return ColumnParallelLinear(
        config.hidden_size,
        layout.out_features,
        rngs=rngs,
        use_bias=use_bias,
        dtype=dtype,
        param_dtype=param_dtype,
        precision=precision,
        kernel_init=kernel_init or _default_kernel_init(config),
        layout=layout,
    )


def split_fused_qkv_projection(
    qkv: jax.Array,
    *,
    q_size: int,
    kv_size: int,
    config: EasyDeLBaseConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """TP-aware split of a fused QKV activation into ``(q, k, v)``."""
    parts = split_interleaved_segments_last_axis(qkv, (q_size, kv_size, kv_size), config=config)
    if parts is not None:
        return cast(tuple[jax.Array, jax.Array, jax.Array], parts)
    return cast(tuple[jax.Array, jax.Array, jax.Array], tuple(jnp.split(qkv, (q_size, q_size + kv_size), axis=-1)))
