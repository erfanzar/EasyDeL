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

"""Gather an activation shared across multiple column-parallel projections once over TP."""

from __future__ import annotations

import typing as tp

import jax
from eformer.loggings import get_logger
from jaxtyping import Array
from spectrax import apply_logical_sharding
from spectrax import common_types as ct

logger = get_logger(__name__)


class HiddenStateTPReplicated(ct.DynamicShardingAxes):
    """``[B, S, D]`` hidden states with the feature axis replicated over TP."""

    axes: tp.ClassVar = [ct.BATCH, ct.QUERY_LENGTH, ct.EMPTY]
    mode: tp.ClassVar = 1


def gather_shared_input(x: Array, config: tp.Any) -> Array:
    """Gather the feature axis of a ``[B, S, D]`` hidden state once over TP with reduce-scatter VJP."""
    if getattr(x, "ndim", 0) != 3:
        return x
    from easydel.layers.layouts._runtime import tensor_parallel_size

    if tensor_parallel_size(config, arr=x) <= 1:
        return x
    resolver = getattr(config, "runtime_sharding_resolver", None)
    if resolver is None:
        logger.warn_once("gather_shared_projection_input: no runtime sharding resolver on the config; not applied.")
        return x

    def full(a):
        return apply_logical_sharding(a, dynamic_axes=HiddenStateTPReplicated, partition_manager=resolver)

    def local(a):
        return apply_logical_sharding(a, dynamic_axes=ct.HiddenStateSharding, partition_manager=resolver)

    @jax.custom_vjp
    def gather(a):
        return full(a)

    gather.defvjp(lambda a: (full(a), None), lambda _res, ct_: (local(ct_),))
    return gather(x)


def _hidden_axis_is_sharded(x: Array, config: tp.Any) -> bool:
    resolver = getattr(config, "runtime_sharding_resolver", None)
    shape = tuple(getattr(x, "shape", ()))
    if resolver is None or len(shape) != 3:
        return False
    from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh

    mesh = resolve_stage_mesh(getattr(config, "mesh", None), arr=x)
    if mesh is None:
        return False
    spec = resolver.with_mesh(mesh).resolve(dynamic_axes=ct.HiddenStateSharding, shape=shape)
    return len(spec) > 2 and mesh_axis_size(mesh, spec[2]) > 1


def resolve_gather_shared_projection_input(config: tp.Any, x: Array) -> bool:
    """Decide whether column projections sharing ``x`` should gather it once."""
    value = getattr(config, "gather_shared_projection_input", None)
    if value is not None:
        return bool(value)
    from easydel.utils.inference_mode import is_inference_mode

    return is_inference_mode() and _hidden_axis_is_sharded(x, config)


__all__ = ("HiddenStateTPReplicated", "gather_shared_input", "resolve_gather_shared_projection_input")
