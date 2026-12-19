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

"""Common selection contract for token, pooled-block and compressed indexers."""

from __future__ import annotations

import dataclasses
import math
import typing as tp

import jax
import spectrax as spx
from eformer import common_types
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array

from ._primitives import indices_to_bool_mask, mask_to_indices, ste_score_proxy, topk_selection_mask


class IndexerScoreSharding(common_types.DynamicShardingAxes):
    """Row layout of ``[batch, query, ..., candidates]`` indexer scores."""

    axes: tp.ClassVar = [common_types.BATCH, common_types.QUERY_LENGTH, common_types.EMPTY]
    mode: tp.ClassVar = 1


@dataclasses.dataclass(frozen=True)
class ScoreRowSplit:
    """Explicit ``(batch_entry, query_entry)`` row layout for indexer scoring and selection."""

    mesh: jax.sharding.Mesh
    rows: tuple[tp.Any, tp.Any]


def _divisible_row_spec(mesh: jax.sharding.Mesh, row_entries: tp.Sequence[tp.Any], shape: tuple[int, ...]):
    sizes = dict(mesh.shape)
    rows = []
    for dim, entry in zip(shape[:2], row_entries, strict=True):
        axes = entry if isinstance(entry, tuple) else (() if entry is None else (entry,))
        rows.append(entry if dim % math.prod(sizes[axis] for axis in axes) == 0 else None)
    return mesh, PartitionSpec(*rows, *([None] * (len(shape) - 2)))


def _score_row_layout(mesh_source: object | None, shape: tuple[int, ...]):
    """Resolve ``(mesh, spec)`` for row-parallel selection, or ``(None, None)``."""
    if len(shape) < 3:
        return None, None
    if isinstance(mesh_source, ScoreRowSplit):
        return _divisible_row_spec(mesh_source.mesh, mesh_source.rows, shape)
    mesh = getattr(mesh_source, "mesh", mesh_source)
    mesh = getattr(mesh, "jax_mesh", mesh)
    resolver = getattr(mesh_source, "runtime_sharding_resolver", None)
    if mesh is None or resolver is None:
        return None, None
    spec = resolver.with_mesh(mesh).resolve(dynamic_axes=IndexerScoreSharding, shape=(shape[0], shape[1], shape[-1]))
    return _divisible_row_spec(mesh, spec[:2], shape)


def _dispatch_tpu_row_mesh(
    mesh_source: object | None,
    shape: tuple[int, ...],
    on_local: tp.Callable[[], tp.Any],
    on_mesh: tp.Callable[[jax.sharding.Mesh, PartitionSpec], tp.Any],
    fallback: tp.Callable[[], tp.Any],
) -> tp.Any:
    """Dispatch a TPU-only Pallas row op: manual/single-device local, multi-device ``on_mesh``, else ``fallback``."""
    if jax.default_backend() != "tpu":
        return fallback()
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [name for name in ambient.axis_names if name not in ambient.manual_axes and ambient.shape[name] > 1]
        return fallback() if auto else on_local()
    mesh, spec = _score_row_layout(mesh_source, shape)
    if mesh is None:
        return on_local() if jax.device_count() == 1 else fallback()
    return on_local() if mesh.size == 1 else on_mesh(mesh, spec)


def _row_parallel(
    select: tp.Callable[[Array], tp.Any],
    scores: Array,
    mesh_source: object | None,
    out_specs: tp.Callable[[PartitionSpec], tp.Any],
    fallback: tp.Callable[[Array], tp.Any],
) -> tp.Any:
    """Run a Pallas-backed row selection, splitting rows explicitly on a multi-device mesh."""
    return _dispatch_tpu_row_mesh(
        mesh_source,
        scores.shape,
        on_local=lambda: select(scores),
        on_mesh=lambda mesh, spec: jax.shard_map(
            select, mesh=mesh, in_specs=(spec,), out_specs=out_specs(spec), check_vma=False
        )(scores),
        fallback=lambda: fallback(scores),
    )


def top_k_indices(scores: Array, k: int, mesh_source: object | None = None) -> Array:
    """Return ``jax.lax.top_k(scores, k)[1]``; see :func:`top_k_values_indices`."""
    return top_k_values_indices(scores, k, mesh_source)[1]


def top_k_values_indices(scores: Array, k: int, mesh_source: object | None = None) -> tuple[Array, Array]:
    """Return ``jax.lax.top_k(scores, k)``, via the exact ejkernel top-k on TPU."""
    if jax.default_backend() != "tpu" or not jnp.issubdtype(scores.dtype, jnp.floating):
        return jax.lax.top_k(scores, k)
    from easydel.operations import resolve_operation

    config = mesh_source if hasattr(mesh_source, "operation_configs") else None
    topk_op = resolve_operation("topk", config, runtime_dtype=scores.dtype)
    return _row_parallel(
        lambda rows: topk_op(rows, k),
        scores,
        mesh_source,
        lambda spec: (spec, spec),
        lambda rows: jax.lax.top_k(rows, k),
    )


def _sort_free_topk(scores: Array, k: int, mode: str, mesh_source: object | None) -> Array:
    """Run ejkernel's sort-free ``topk`` mode (``"exact_mask"`` or ``"kth"``) row-parallel."""
    from easydel.operations import resolve_operation

    width = scores.shape[-1]
    if mode == "kth" and not 1 <= k <= width:
        raise ValueError(f"mode='kth' needs 1 <= k <= {width}, got {k}.")
    config = mesh_source if hasattr(mesh_source, "operation_configs") else None
    topk_op = resolve_operation("topk", config, runtime_dtype=scores.dtype)

    def fallback(rows: Array) -> Array:
        kk = min(k, width)
        if kk <= 0:
            return jnp.zeros(rows.shape, dtype=jnp.bool_)
        values, indices = jax.lax.top_k(rows, kk)
        return values[..., -1] if mode == "kth" else topk_selection_mask(rows, values, indices)

    return _row_parallel(
        lambda rows: topk_op(rows, k, mode=mode),
        scores,
        mesh_source,
        lambda spec: spec if mode == "exact_mask" else PartitionSpec(*spec[:-1]),
        fallback,
    )


def top_k_mask(scores: Array, k: int, mesh_source: object | None = None) -> Array:
    """Return the exact pick set of ``jax.lax.top_k(scores, k)`` as a boolean mask without a sort."""
    return _sort_free_topk(scores, k, "exact_mask", mesh_source)


def top_k_threshold(scores: Array, k: int, mesh_source: object | None = None) -> Array:
    """Return ``jax.lax.top_k(scores, k)[0][..., -1]`` without a sort."""
    return _sort_free_topk(scores, k, "kth", mesh_source)


@dataclasses.dataclass(frozen=True)
class SelectionSpec:
    """Static index-domain contract of an indexer strategy."""

    candidate_unit: tp.Literal["token", "block", "compressed_entry"]
    output_unit: tp.Literal["token", "compressed_entry"]
    grouped: bool = False

    def __post_init__(self):
        if self.candidate_unit not in ("token", "block", "compressed_entry"):
            raise ValueError(f"Unknown candidate unit: {self.candidate_unit!r}")
        if self.output_unit not in ("token", "compressed_entry"):
            raise ValueError(f"Unknown output unit: {self.output_unit!r}")
        if (self.candidate_unit == "compressed_entry") != (self.output_unit == "compressed_entry"):
            raise ValueError("Compressed entries must remain in the compressed-entry index domain.")


class IndexerSelection(tp.NamedTuple):
    """Array-only selection exchanged between an indexer and attention."""

    indices: Array
    score_proxy: Array | None = None
    mask: Array | None = None

    @property
    def topk_indices(self) -> Array:
        """Selected offsets (compatibility with legacy indexer outputs)."""
        return self.indices

    def to_mask(self, size: int) -> Array:
        """Scatter selected offsets into ``[..., size]`` without a one-hot cube."""
        if size < 0:
            raise ValueError("Selection domain size must be non-negative.")
        if self.indices.ndim < 1 or not jnp.issubdtype(self.indices.dtype, jnp.integer):
            raise ValueError("Selection indices must be an integer array with a selection axis.")
        if self.mask is not None and self.mask.shape[-1] == size:
            return self.mask
        return indices_to_bool_mask(self.indices, size, clip_upper=False)

    def to_bias(self, size: int, dtype: jnp.dtype = jnp.float32, mask_value: float = -jnp.inf) -> Array:
        """Build additive attention bias with optional selected-score straight-through gradients."""
        mask = self.to_mask(size)
        bias = jnp.where(mask, jnp.asarray(0.0, dtype), jnp.asarray(mask_value, dtype))
        if self.score_proxy is not None:
            if self.score_proxy.shape != mask.shape:
                raise ValueError("score_proxy must have the mask shape in the output index domain.")
            scores = self.score_proxy.astype(dtype)
            scores = jnp.where(mask & jnp.isfinite(scores), scores, 0.0)
            bias = bias + ste_score_proxy(scores, mask)
        return bias


class BaseIndexer(spx.Module):
    """Shared selection layer contract, specialized by projection/cache strategy."""

    selection_spec: tp.ClassVar[SelectionSpec] = SelectionSpec("token", "token")
    mesh_source = None

    @staticmethod
    def select_candidates(
        scores: Array,
        k: int,
        valid: Array | None = None,
        mesh_source: object | None = None,
        topk_algorithm: tp.Literal["sort", "bisect"] = "sort",
    ) -> IndexerSelection:
        """Rank candidates and return clamped-width, ``-1``-padded selections."""
        if k < 0:
            raise ValueError("Selection budget must be non-negative.")
        if topk_algorithm not in ("sort", "bisect"):
            raise ValueError(f"topk_algorithm must be 'sort' or 'bisect', got {topk_algorithm!r}.")
        eligible = ~jnp.isnan(scores) & (scores > -jnp.inf)
        if valid is not None:
            eligible = eligible & valid.astype(jnp.bool_)
        masked = jnp.where(eligible, scores, -jnp.inf)
        width = min(k, scores.shape[-1])
        if topk_algorithm == "bisect" and width > 0:
            mask = top_k_mask(masked, width, mesh_source) & eligible
            return IndexerSelection(mask_to_indices(mask, width), mask=mask)
        values, indices = top_k_values_indices(masked, width, mesh_source)
        picked = values > -jnp.inf
        mask = topk_selection_mask(masked, values, indices) & eligible if indices.shape[-1] > 0 else None
        return IndexerSelection(jnp.where(picked, indices, -1).astype(jnp.int32), mask=mask)
