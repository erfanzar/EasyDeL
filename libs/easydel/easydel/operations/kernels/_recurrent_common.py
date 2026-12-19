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

"""Shared helpers for recurrent, SSM, GDN, and KDA EasyDeL operation adapters."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Array
from spectrax import common_types

from easydel.caching import KDACacheView, RecurrentCacheView
from easydel.infra.sequence_packing import normalize_packed_segment_ids
from easydel.infra.sharding import mesh_axis_size

from .._operation_impl import OperationImpl, OperationRegistry
from .._operation_meta import OperationMetadata
from ..requirements import CacheType, MetadataField
from ._common import _RECURRENT_METADATA, force_native_runtime

RECURRENT_METADATA = _RECURRENT_METADATA
RECURRENT_OPTIONAL_METADATA = MetadataField.LOGITS_INDICES
RECURRENT_CACHE_TYPES = CacheType.RECURRENT | CacheType.HYBRID

__all__ = (
    "RECURRENT_CACHE_TYPES",
    "RECURRENT_METADATA",
    "RECURRENT_OPTIONAL_METADATA",
    "KDAOperationBase",
    "RecurrentOperationBase",
    "conv_compute_dtype",
    "force_native_runtime",
    "is_lowfloat",
    "meshless_metadata",
    "normalize_ejkernel_platform",
    "pad_axis_to_multiple",
    "prep_kda_stream",
    "resolve_head_axis_from_metadata",
    "resolve_registered_op",
    "segment_valid_and_reset",
    "validate_ragged_rows",
    "zero_or_cast_state",
)


class RecurrentOperationBase(OperationImpl):
    """Base metadata contract shared by recurrent/SSM/GDN/KDA operations."""

    required_metadata = RECURRENT_METADATA
    optional_metadata = RECURRENT_OPTIONAL_METADATA
    supported_cache = RECURRENT_CACHE_TYPES
    cache_view_class = RecurrentCacheView


class KDAOperationBase(OperationImpl):
    """Base metadata contract shared by ragged KDA serving operations."""

    required_metadata = RECURRENT_METADATA
    supported_cache = RECURRENT_CACHE_TYPES
    cache_view_class = KDACacheView
    scope_name: tp.ClassVar[str] = "easydel-ragged-kda"

    def resolve_head_axis(self, num_heads: int, num_tokens: int) -> str | tuple[str, ...] | None:
        """Return the mesh axis the heads split over, or ``None`` for an unsharded call."""
        return resolve_head_axis_from_metadata(self.get_impl_metadata(), num_heads, num_tokens)

    def _run(self, *args, platform: str | None, **kwargs):
        raise NotImplementedError

    def forward_native(self, *args, **kwargs):
        """Native/XLA path dispatching to ``_run(..., platform='xla')``."""
        with jax.named_scope(self.scope_name):
            return self._run(*args, platform="xla", **kwargs)

    def forward_tpu(self, *args, **kwargs):
        """TPU path dispatching to ``_run(..., platform=None)`` (config/auto Pallas)."""
        with jax.named_scope(self.scope_name):
            return self._run(*args, platform=None, **kwargs)


def is_lowfloat(dtype: jnp.dtype) -> bool:
    """Whether ``dtype`` is an 8- or 4-bit float (one byte per element), which JAX never promotes implicitly."""
    dtype = jnp.dtype(dtype)
    return bool(jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize <= 1)


def conv_compute_dtype(stream_dtype: jnp.dtype, pool_dtype: jnp.dtype) -> jnp.dtype:
    """Common compute dtype for the ragged conv stream and carried windows."""
    if is_lowfloat(stream_dtype) or is_lowfloat(pool_dtype):
        return jnp.dtype(jnp.float32)
    return jnp.promote_types(stream_dtype, pool_dtype)


def resolve_head_axis_from_metadata(
    metadata: OperationMetadata, num_heads: int, num_tokens: int
) -> str | tuple[str, ...] | None:
    """Return the mesh axis the heads split over, or ``None`` for an unsharded call."""
    mesh = metadata.mesh
    if mesh is None:
        return None
    mode = common_types.MODE_DECODE if int(num_tokens) == 1 else common_types.MODE_TRAIN
    query_spec = metadata.get_shardings(mode, layout="bthd").query
    if query_spec is None or len(query_spec) < 3 or query_spec[2] is None:
        return None
    head_axis = query_spec[2]
    shards = mesh_axis_size(mesh, head_axis)
    return None if (shards <= 1 or int(num_heads) % shards) else head_axis


def validate_ragged_rows(
    fn_name: str,
    query_start_loc: Array,
    cache_view: KDACacheView,
    state_indices: Array | None,
) -> tuple[int, int, Array | None]:
    """Validate 1-D ``query_start_loc`` and ``state_indices`` against the recurrent state pool."""
    if query_start_loc.ndim != 1:
        raise ValueError(
            f"{fn_name} requires 1-D query_start_loc [rows + 1]; rank-major DP metadata "
            f"(got shape {tuple(query_start_loc.shape)}) is not supported for per-channel KDA layers."
        )
    rows = int(query_start_loc.shape[0]) - 1
    if rows < 1:
        raise ValueError(f"{fn_name} needs at least one row, got query_start_loc {query_start_loc.shape}")
    num_slots = int(cache_view.recurrent_state.shape[0])
    if state_indices is None:
        if num_slots < rows:
            raise ValueError(
                f"{fn_name}: without state_indices row r owns pool slot r, so the pool needs at least "
                f"{rows} slots, got {num_slots}"
            )
        return rows, num_slots, None
    state_indices = jnp.asarray(state_indices, dtype=jnp.int32).reshape(-1)
    if state_indices.shape[0] < rows:
        raise ValueError(
            f"{fn_name}: state_indices needs one pool slot per row ({rows}), got shape {tuple(state_indices.shape)}"
        )
    return rows, num_slots, state_indices[:rows]


_OpT = tp.TypeVar("_OpT", bound=OperationImpl)


def resolve_registered_op(name: str, metadata: OperationMetadata, expected_cls: type[_OpT]) -> _OpT:
    """Create a registered operation by ``name`` and verify it is an instance of ``expected_cls``."""
    op = OperationRegistry.create(name, metadata)
    if not isinstance(op, expected_cls):
        raise TypeError(f"{name!r} resolved to {type(op).__name__}, expected a {expected_cls.__name__}")
    return op


def prep_kda_stream(
    query: Array,
    value: Array,
    beta: Array,
    query_start_loc: Array,
    context_lens: Array | None,
    rows: int,
) -> tuple[Array, int, int, int, int, Array, Array, Array]:
    """Extract common ragged KDA stream geometry and per-row prefix/fresh flags."""
    qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
    seq_len = int(query.shape[1])
    num_heads = int(beta.shape[-1])
    head_k = int(query.shape[-1]) // num_heads
    head_v = int(value.shape[-1]) // num_heads
    lens = qsl[1:] - qsl[:-1]
    has_prefix = (lens <= 1) if context_lens is None else (jnp.asarray(context_lens, dtype=jnp.int32)[:rows] > lens)
    fresh = (lens > 0) & jnp.logical_not(has_prefix)
    return qsl, seq_len, num_heads, head_k, head_v, lens, has_prefix, fresh


def meshless_metadata(metadata: OperationMetadata) -> OperationMetadata:
    """Copy ``metadata`` without a mesh so operations run unsharded inside ``shard_map``."""
    return OperationMetadata(
        runtime_dtype=metadata.runtime_dtype,
        runtime_softmax_dtype=metadata.runtime_softmax_dtype,
        sequence_axis_name=metadata.sequence_axis_name,
        platform=metadata.platform,
        backend=metadata.backend,
        axis_policy=metadata.axis_policy,
        operation_configs=metadata.operation_configs,
        _stored_mesh=None,
    )


def normalize_ejkernel_platform(platform: object | None, *, keep_auto: bool = False) -> str | None:
    """Normalize an EasyDeL/eJKernel platform enum or string for eJKernel dispatch."""
    if platform is None:
        return None
    raw = str(getattr(platform, "value", platform)).strip().lower()
    if not raw:
        return None
    if raw == "auto":
        return "auto" if keep_auto else None
    return "xla" if raw == "jax" else raw


def zero_or_cast_state(state: Array | None, shape: tuple[int, ...], dtype: jnp.dtype = jnp.float32) -> Array:
    """Return ``state`` cast to ``dtype`` or a zero tensor of ``shape`` when ``state is None``."""
    return jnp.zeros(shape, dtype=dtype) if state is None else state.astype(dtype)


def segment_valid_and_reset(
    segment_ids: Array,
    seq_len: int,
    *,
    normalize_fn: tp.Callable[..., Array] = normalize_packed_segment_ids,
    xp: tp.Any = jnp,
) -> tuple[Array, Array]:
    """Normalize packed ``segment_ids`` and return ``(valid, reset)`` masks over ``(batch, seq_len)``."""
    seg = normalize_fn(segment_ids, seq_len, pad_from_last=False)
    valid = seg >= 0
    previous = xp.concatenate((xp.full_like(seg[:, :1], -1), seg[:, :-1]), axis=1)
    seen_before = xp.cumsum(valid.astype(xp.int32), axis=1) - valid.astype(xp.int32) > 0
    reset = valid & seen_before & (seg != previous)
    return valid, reset


def pad_axis_to_multiple(arr: Array, pad_size: int, axis: int = 2, mode: str = "constant") -> Array:
    """Pad ``arr`` at the end of ``axis`` by ``pad_size`` elements when ``pad_size > 0``."""
    if pad_size <= 0:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, pad_size)
    return jnp.pad(arr, pad_width, mode=mode)
