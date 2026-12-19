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

"""Core operation implementation base class and shared sharding/mask helpers."""

from __future__ import annotations

import math
import typing as tp

import einops
import jax
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from jax import Array
from jax import numpy as jnp
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Bool, Float
from spectrax import common_types

from easydel.axis import ATTN_DP
from easydel.infra.sharding import mesh_axis_size
from easydel.utils import flags

from ._base_operation import BaseOperation, OperationCapabilities, OperationRegistry
from ._operation_meta import OperationMetadata
from .requirements import ExecutionMode, OperationRequirements

__all__ = [
    "ENABLE_DP_LOCAL_PAGE_PATH",
    "OperationCapabilities",
    "OperationImpl",
    "OperationMetadata",
    "OperationOutput",
    "OperationRegistry",
    "dp_page_axis",
]

logger = get_logger("EasyDeL-OperationOperator")

ENABLE_DP_LOCAL_PAGE_PATH = flags.get_bool(flags.EASYDEL_ENABLE_DP_LOCAL_PAGE_PATH)

NOT_GIVEN = common_types.NOT_GIVEN
RUNTIME_MODE_TYPES = common_types.RUNTIME_MODE_TYPES
BATCH = common_types.BATCH
QUERY_LENGTH = common_types.QUERY_LENGTH
KV_LENGTH = common_types.KV_LENGTH
HEAD = common_types.HEAD
KV_HEAD = common_types.KV_HEAD
HEAD_DIM = common_types.HEAD_DIM
KV_HEAD_DIM = common_types.KV_HEAD_DIM
BIAS_HEAD_SEQ = common_types.BIAS_HEAD_SEQ
BIAS_KV_SEQ = common_types.BIAS_KV_SEQ


def axis_entry_shard_factor(mesh, axis_entry) -> int:
    """Return the product of mesh sizes for a PartitionSpec axis entry."""
    return mesh_axis_size(mesh, axis_entry)


def run_mosaic_kernel(
    kernel: tp.Callable,
    fallback: tp.Callable[[str], tp.Any],
    args: tuple,
    *,
    mesh,
    specs: tp.Callable[[], tuple[tuple[Ps, ...], tp.Any] | None],
):
    """Run a Mosaic kernel directly or under ``shard_map``, otherwise invoke ``fallback``."""
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [name for name in ambient.axis_names if name not in ambient.manual_axes and ambient.shape[name] > 1]
        if auto:
            return fallback(f"ambient manual axes {tuple(ambient.manual_axes)} with sharded auto axes {auto}")
        return kernel(*args)
    mesh = getattr(mesh, "jax_mesh", mesh)
    if mesh is None:
        return kernel(*args) if jax.device_count() == 1 else fallback("no mesh on a multi-device host")
    if mesh.size == 1:
        return kernel(*args)
    resolved = specs()
    if resolved is None:
        return fallback("kernel sharding is not a supported independent-axis layout")
    in_specs, out_specs = resolved
    for arg, spec in zip(args, in_specs, strict=True):
        for dim, axes in zip(arg.shape, spec, strict=False):
            size = mesh_axis_size(mesh, axes)
            if int(dim) % size:
                return fallback(f"dimension {int(dim)} is not divisible by mesh axes {axes} (size {size})")
    return jax.shard_map(kernel, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*args)


def dp_page_axis(cache_view):
    """Resolve the logical KV-page axis for a paged cache view."""
    dp_size = max(1, int(getattr(cache_view.metadata, "data_parallel_size", 1)))
    return ATTN_DP if dp_size > 1 else common_types.EMPTY


@auto_pytree
class OperationOutput:
    """Base pytree-compatible container for operation results."""


class OperationImpl(BaseOperation):
    """Concrete base for EasyDeL operations with shared mask, GQA, and sharding helpers."""

    def __init__(self, metadata: OperationMetadata) -> None:
        self.metadata = metadata

    def get_impl_metadata(self) -> OperationMetadata:
        """Return the :class:`OperationMetadata` bound to this instance."""
        if self.metadata is None:
            raise RuntimeError("metadata must be set before calling this method")
        return self.metadata

    def get_instance_requirements(self, mode: ExecutionMode = ExecutionMode.MIXED) -> OperationRequirements:
        """Return :meth:`get_requirements` with instance-level ``requires_cache`` overrides applied."""
        reqs = self.get_requirements(mode)
        override = getattr(self, "_requires_cache_override", None)
        if override is None and self.metadata is not None:
            override = self.metadata.requires_cache
        return reqs.with_requires_cache(override) if override is not None else reqs

    def get_mode(self, query: Float[Array, "batch ... num_heads head_dim"], BTHD: bool = True) -> RUNTIME_MODE_TYPES:  # type: ignore
        """Infer decode vs train mode from query sequence length."""
        in_generation = query.shape[1] == 1 if BTHD else query.shape[2] == 1
        return common_types.MODE_DECODE if in_generation else common_types.MODE_TRAIN

    @staticmethod
    def _split_attention_mask(
        attn_mask: Bool[Array, "... seq_len seq_len"],
    ) -> tuple[Bool[Array, "... seq_len"], Bool[Array, "... seq_len"]]:
        """Split a 3D/4D attention mask into ``(q_mask, kv_mask)``."""
        if attn_mask.ndim == 4:
            attn_mask = attn_mask[:, -1, :, :]
        return jnp.any(attn_mask, axis=-1), jnp.any(attn_mask, axis=-2)

    @staticmethod
    def _combine_query_kv_masks(
        q_mask: Bool[Array, "... q_seq"], kv_mask: Bool[Array, "... kv_seq"]
    ) -> Bool[Array, "... q_seq kv_seq"]:
        """Combine separate query and KV validity masks into a 2D pairwise mask."""
        if kv_mask.ndim == 2:
            kv_mask = kv_mask[:, None, :]
        if q_mask.ndim == 2:
            q_mask = q_mask[:, :, None]
        return q_mask * kv_mask

    @staticmethod
    def _create_causal_mask(qseq: int) -> Bool[Array, "seq_len seq_len"]:
        """Build a square lower-triangular boolean causal mask."""
        return jnp.tril(jnp.ones((qseq, qseq), dtype="b1"))

    def expand_kv_heads_for_shard(
        self,
        key: Array,
        value: Array,
        *,
        head_axis: int,
        query_sharding: Ps | None,
        query_head_axis: int,
        num_q_heads: int | None = None,
    ) -> tuple[Array, Array]:
        """Minimally block-repeat KV heads so they shard consistently with query heads."""
        num_kv_heads = key.shape[head_axis]
        factor = (
            axis_entry_shard_factor(self.metadata.mesh, query_sharding[query_head_axis])
            if query_sharding is not None and len(query_sharding) > query_head_axis
            else 1
        )
        if factor > 1 and num_kv_heads > 1 and num_kv_heads % factor:
            repetitions = factor // math.gcd(num_kv_heads, factor)
            if num_q_heads is None or num_q_heads % (num_kv_heads * repetitions) == 0:
                return jnp.repeat(key, repetitions, axis=head_axis), jnp.repeat(value, repetitions, axis=head_axis)
        return key, value

    @staticmethod
    def repeat_kv_heads(
        k: Float[Array, "batch seq_len num_kv_heads head_dim"],
        v: Float[Array, "batch seq_len num_kv_heads head_dim"],
        num_reps: int,
    ) -> tuple[Float[Array, "batch seq_len num_q_heads head_dim"], Float[Array, "batch seq_len num_q_heads head_dim"]]:
        """Repeat K/V heads along axis 2 by ``num_reps``."""
        return (
            einops.repeat(k, "b s h d -> b s (h r) d", r=num_reps),
            einops.repeat(v, "b s h d -> b s (h r) d", r=num_reps),
        )

    def _handle_kvhead(
        self,
        array: Float[Array, "batch heads q_seq kv_seq"] | None,
        num_q_heads: int,
        num_kv_heads: int,
    ) -> Float[Array, "batch num_q_heads q_seq kv_seq"] | None:
        """Align an attention-bias/mask head axis (axis 1) to ``num_q_heads``."""
        if array is None:
            return None
        current_num_heads = array.shape[1]
        if current_num_heads in (num_q_heads, 1):
            return array
        if current_num_heads == num_kv_heads:
            return einops.repeat(array, "b h q k -> b (h r) q k", r=num_q_heads // current_num_heads)
        raise ValueError(
            f"Incompatible array shape. Got {current_num_heads} heads, expected {num_q_heads}, {num_kv_heads}, or 1"
        )

    def create_stable_sharding(
        self,
        state_ps: Ps | None = None,
        preserved_indices: list[int] | None = None,
        clone_ps: Ps | None = None,
        dep: Ps | bool | None = True,
        tensor: Float[Array, "..."] | None = None,
    ) -> Ps | None:
        """Construct an axis-selective :class:`PartitionSpec`, optionally sanitized against ``tensor.shape``."""
        mesh = self.metadata.mesh
        if mesh is None:
            return state_ps
        with mesh:
            if dep is None or state_ps is None:
                return None
            if preserved_indices is None:
                sharding = state_ps
            else:
                source_ps = state_ps if clone_ps is None else clone_ps
                new_spec: list[str | None] = [None] * len(state_ps)
                for idx in preserved_indices:
                    new_spec[idx] = source_ps[idx]
                sharding = Ps(*new_spec)
            if tensor is None:
                return sharding
            return spx.get_corrected_named_sharding(tensor.shape, sharding).spec
