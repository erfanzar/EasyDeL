# Copyright 2025 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Explicit-collective row/column matmul helpers for :class:`ParallelLinear`."""

from __future__ import annotations

import typing as tp

import jax
import spectrax as spx
from ejkernel.modules import AllReduceConfig, ReduceScatterConfig
from jax import numpy as jnp
from jax import shard_map
from jax.sharding import PartitionSpec
from spectrax import common_types

from easydel.infra.sharding import mesh_axis_size, partition_spec_for_mesh, pick_array_mesh, resolve_stage_mesh
from easydel.layers._sharding import all_gather_then_dot

from ._linear_quantized import _axis_names as axis_names
from ._linear_quantized import _extract_tp_axis_name as extract_tp_axis_name

if tp.TYPE_CHECKING:
    from jaxtyping import Array

    from easydel.infra.base_config import EasyDeLBaseConfig

    from ._linear import ColumnParallelLinear

VALID_COLLECTIVE_MATMUL_IMPLS: tuple[str, ...] = ("none", "auto", "xla", "pallas_ring")
_IMPL_TO_PLATFORM: dict[str, str] = {"auto": "xla", "xla": "xla", "pallas_ring": "pallas"}
_IMPL_TO_BACKEND: dict[str, str] = {"auto": "any", "xla": "any", "pallas_ring": "tpu"}


def _resolve_hidden_layout(
    config: EasyDeLBaseConfig | None,
    shape: tuple[int, ...],
    mesh: tp.Any,
    tp_axis: str,
) -> tuple[tuple[tp.Any, ...], str | None] | None:
    leading: list[tp.Any] = [None] * (len(shape) - 1)
    out_feature_axis: str | None = None
    if config is not None:
        resolved = config.runtime_sharding_resolver.resolve(
            dynamic_axes=common_types.HiddenStateSharding,
            shape=tuple(int(dim) for dim in shape),
        )
        if len(resolved) == len(shape):
            resolved_tuple = tuple(resolved)
            leading = list(resolved_tuple[:-1])
            if tp_axis in axis_names(resolved_tuple[-1]):
                out_feature_axis = tp_axis

    for dim, entry in zip(shape[:-1], leading, strict=False):
        names = axis_names(entry)
        if tp_axis in names:
            return None
        group = 1
        for name in names:
            if name not in mesh.axis_names:
                return None
            group *= int(mesh.shape[name])
        if group > 1 and int(dim) % group != 0:
            return None
    return tuple(leading), out_feature_axis


def make_distributed_matmul(
    direction: tp.Literal["row", "column"] | None,
    collective_matmul_impl: str,
    precision: jax.lax.PrecisionLike = None,
    config: EasyDeLBaseConfig | None = None,
    weight_layout: tp.Any = None,
) -> tp.Callable[[Array, Array], Array | None] | None:
    """Build an explicit-collective row-parallel matmul engine implementing the decline protocol."""
    if collective_matmul_impl not in VALID_COLLECTIVE_MATMUL_IMPLS:
        raise ValueError(
            f"collective_matmul_impl must be one of {VALID_COLLECTIVE_MATMUL_IMPLS}, got {collective_matmul_impl!r}."
        )
    if collective_matmul_impl == "none" or direction != "row":
        return None

    platform, backend = _IMPL_TO_PLATFORM[collective_matmul_impl], _IMPL_TO_BACKEND[collective_matmul_impl]
    ar_cfg = AllReduceConfig(mode="auto", platform=platform, backend=backend)
    rs_cfg = ReduceScatterConfig(mode="auto", platform=platform, backend=backend)

    def _active_axes(entry: tp.Any, mesh: tp.Any) -> tuple[str, ...]:
        return tuple(n for n in axis_names(entry) if n in mesh.axis_names and int(mesh.shape[n]) > 1)

    def _declared_kernel_spec(mesh: tp.Any, kernel_shape: tuple[int, ...]) -> PartitionSpec | None:
        if config is None:
            return None
        try:
            return config.runtime_sharding_resolver.resolve_layout(
                weight_layout if weight_layout is not None else common_types.RowWise,
                shape=kernel_shape,
                mesh=mesh,
            )
        except Exception:
            return None

    def distributed_matmul(inputs: Array, kernel: Array) -> Array | None:
        if kernel.ndim != 2 or inputs.ndim < 2:
            return None
        mesh = pick_array_mesh(inputs, kernel)
        mesh = resolve_stage_mesh(mesh, arr=inputs) if mesh is not None else None
        if mesh is None:
            return None

        kernel_spec = partition_spec_for_mesh(kernel, mesh)
        if extract_tp_axis_name(kernel_spec, "row", mesh) is None:
            kernel_spec = _declared_kernel_spec(mesh, tuple(int(d) for d in kernel.shape))
            if kernel_spec is None:
                return None
        tp_axis = extract_tp_axis_name(kernel_spec, "row", mesh)
        if tp_axis is None:
            return None
        tp_size = int(mesh.shape[tp_axis])
        if (
            tp_size <= 1
            or int(kernel.shape[0]) % tp_size != 0
            or int(inputs.shape[-1]) % tp_size != 0
            or _active_axes(kernel_spec[0], mesh) != (tp_axis,)
            or (len(kernel_spec) > 1 and _active_axes(kernel_spec[1], mesh))
        ):
            return None

        layout = _resolve_hidden_layout(config, tuple(inputs.shape), mesh, tp_axis)
        if layout is None:
            return None
        leading, out_feature_axis = layout
        if out_feature_axis is not None and int(kernel.shape[-1]) % tp_size != 0:
            out_feature_axis = None

        from easydel.operations import resolve_operation

        if out_feature_axis is None:
            collective_op = resolve_operation("all_reduce", config)

            def _body(x_local: Array, w_local: Array) -> Array:
                return collective_op(
                    jnp.einsum("...i,io->...o", x_local, w_local, precision=precision), tp_axis, cfg=ar_cfg
                )

        else:
            collective_op = resolve_operation("reduce_scatter", config)

            def _body(x_local: Array, w_local: Array) -> Array:
                y_partial = jnp.einsum("...i,io->...o", x_local, w_local, precision=precision)
                return collective_op(y_partial, tp_axis, scatter_axis=y_partial.ndim - 1, cfg=rs_cfg)

        return shard_map(
            _body,
            mesh=mesh,
            in_specs=(PartitionSpec(*leading, tp_axis), PartitionSpec(tp_axis, None)),
            out_specs=PartitionSpec(*leading, out_feature_axis),
            check_vma=False,
        )(inputs, kernel)

    return distributed_matmul


def tp_sharded_column_matmul(
    hidden_states: Array,
    kernel: Array,
    *,
    config: EasyDeLBaseConfig,
    precision: jax.lax.PrecisionLike = None,
) -> Array | None:
    """Column matmul over TP-feature-sharded hidden states via ``all_gather_then_dot``."""
    from easydel.layers.layouts._runtime import tensor_parallel_axis

    tp_axis = tensor_parallel_axis(config)
    if tp_axis is None or hidden_states.ndim != 3 or kernel.ndim != 2:
        return None
    stage_mesh = resolve_stage_mesh(config.mesh, arr=hidden_states)
    if stage_mesh is None:
        return None
    tp_size = int(mesh_axis_size(stage_mesh, tp_axis))
    if (
        tp_size <= 1
        or int(hidden_states.shape[-1]) != int(kernel.shape[0])
        or int(hidden_states.shape[-1]) % tp_size != 0
        or int(kernel.shape[-1]) % tp_size != 0
    ):
        return None
    hidden_spec = config.runtime_sharding_resolver.resolve(
        dynamic_axes=common_types.HiddenStateSharding,
        shape=tuple(int(d) for d in hidden_states.shape),
    )
    if len(hidden_spec) != hidden_states.ndim or tuple(hidden_spec)[-1] != tp_axis:
        return None
    return shard_map(
        lambda x_l, w_l: all_gather_then_dot(x_l, w_l, tp_axis, precision=precision),
        mesh=stage_mesh,
        in_specs=(hidden_spec, PartitionSpec(None, tp_axis)),
        out_specs=PartitionSpec(*tuple(hidden_spec[:-1]), tp_axis),
        check_vma=False,
    )(hidden_states, kernel)


def tp_sharded_column_linear(
    layer: ColumnParallelLinear,
    hidden_states: Array,
    kernel: Array | None = None,
    *,
    config: EasyDeLBaseConfig,
    precision: jax.lax.PrecisionLike = None,
    min_output_size: int = 0,
) -> Array | None:
    """Run a :class:`ColumnParallelLinear` over TP-feature-sharded hidden states when eligible."""
    if layer.bias is not None or spx.quantization.rule_for(layer, "dot_general") is not None:
        return None
    if kernel is None:
        if not hasattr(layer, "weight"):
            return None
        kernel = layer.weight.value
    if kernel.ndim != 2 or int(kernel.shape[-1]) < int(min_output_size):
        return None
    if layer.dtype is not None:
        hidden_states = jnp.asarray(hidden_states, dtype=layer.dtype)
        kernel = jnp.asarray(kernel, dtype=layer.dtype)
    with jax.named_scope(f"easydel/linear/{type(layer).__name__}/in{layer.in_features}/out{int(kernel.shape[-1])}"):
        y = tp_sharded_column_matmul(hidden_states, kernel, config=config, precision=precision)
    return None if y is None else layer._scale_operator(y)


__all__ = (
    "VALID_COLLECTIVE_MATMUL_IMPLS",
    "make_distributed_matmul",
    "tp_sharded_column_linear",
    "tp_sharded_column_matmul",
)
