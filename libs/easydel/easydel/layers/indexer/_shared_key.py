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

"""Shared-key lightning indexer with a candidate-block prefilter."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import jax
import spectrax as spx
from eformer.loggings import get_logger
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from easydel.infra.etils import INDEX_SCORING_KERNELS
from easydel.layers.compressed_window import MASK_MIN, entry_reach
from easydel.layers.linears import ColumnParallelLinear
from easydel.layers.norms import RMSNorm

from ._paged import bounded_block_max_topk, slot_entry_topk
from ._primitives import pad_axis, score_head_dots, slice_dim
from ._selection import IndexerSelection, _dispatch_tpu_row_mesh

__all__ = (
    "SCORING_KERNELS",
    "IndexerScoreInputs",
    "SharedKeyIndexer",
    "SharedKeyIndexerConfig",
    "fused_head_scores",
    "resolve_index_scoring_kernel",
    "select_candidate_blocks",
    "selection_bias",
    "shared_key_scores",
    "warn_unsupported_scoring_kernel",
)

logger = get_logger(__name__)
SCORING_KERNELS = INDEX_SCORING_KERNELS


def check_scoring_kernel(scoring_kernel: str) -> str:
    """Validate a ``scoring_kernel`` setting against :data:`SCORING_KERNELS`."""
    if scoring_kernel not in SCORING_KERNELS:
        raise ValueError(f"scoring_kernel must be one of {SCORING_KERNELS}, got {scoring_kernel!r}.")
    return scoring_kernel


def resolve_index_scoring_kernel(setting: str | None) -> str:
    """Resolve ``EasyDeLBaseConfig.index_scoring_kernel`` (``None`` -> ``"pallas"`` on TPU, else ``"xla"``)."""
    if setting is not None:
        return check_scoring_kernel(setting)
    return "pallas" if jax.default_backend() == "tpu" else "xla"


def warn_unsupported_scoring_kernel(config: tp.Any, indexer: str) -> None:
    """Warn once when ``config.index_scoring_kernel`` requests a fused scoring path this indexer lacks."""
    requested = getattr(config, "index_scoring_kernel", None)
    if requested not in (None, "xla"):
        logger.warning_once(
            f"index_scoring_kernel={requested!r} is not supported by the {indexer} indexer (it has no fused scoring "
            "path); it scores with the 'xla' path."
        )


def fused_head_scores(
    q: Float[Array, "batch seq heads dim"],
    keys: Float[Array, "batch entries dim"],
    weights: Float[Array, "batch seq heads"],
    *,
    precision: jax.lax.PrecisionLike = None,
    mesh_source: object | None = None,
) -> Float[Array, "batch seq entries"]:
    """Compute ``sum_h weights[b, s, h] * relu(q[b, s, h] . keys[b, t])`` via ``indexer_scores``."""
    from easydel.operations import resolve_operation

    config = mesh_source if hasattr(mesh_source, "operation_configs") else None
    op = resolve_operation("indexer_scores", config, runtime_dtype=jnp.float32, runtime_softmax_dtype=jnp.float32)
    query = jnp.swapaxes(q.astype(jnp.float32), 1, 2)
    head_w = jnp.swapaxes(weights.astype(jnp.float32), 1, 2)[..., None]
    keys_f32 = keys.astype(jnp.float32)

    def on_mesh(mesh: jax.sharding.Mesh, spec: PartitionSpec) -> Array:
        rows_b, rows_s = spec[0], spec[1]
        in_specs = (
            PartitionSpec(rows_b, None, rows_s, None),
            PartitionSpec(rows_b, None, None),
            PartitionSpec(rows_b, None, rows_s, None),
        )
        return op(
            query,
            keys_f32,
            head_w,
            precision=precision,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=PartitionSpec(rows_b, rows_s, None),
        ).scores

    return _dispatch_tpu_row_mesh(
        mesh_source,
        (q.shape[0], q.shape[1], keys_f32.shape[1]),
        on_local=lambda: op(query, keys_f32, head_w, precision=precision).scores,
        on_mesh=on_mesh,
        fallback=lambda: op.forward_native(query, keys_f32, head_w, precision=precision).scores,
    )


def select_candidate_blocks(
    scores: Float[Array, "batch seq entries"],
    compress_lens: Int[Array, "batch seq"],
    topk_blocks: int,
    block_size: int,
) -> Bool[Array, "batch seq entries"]:
    """Level-one two-level top-k: keep each query's ``topk_blocks`` best blocks (always keeping the newest block)."""
    batch, seq, width = scores.shape
    pad = (-width) % block_size
    padded = jnp.pad(scores, ((0, 0), (0, 0), (0, pad)), constant_values=-jnp.inf)
    num_blocks = (width + pad) // block_size
    block_scores = padded.reshape(batch, seq, num_blocks, block_size).max(axis=-1)
    last = (compress_lens - 1) // block_size
    block_scores = jnp.where(jnp.arange(num_blocks)[None, None, :] == last[..., None], jnp.inf, block_scores)
    values, indices = jax.lax.top_k(block_scores, min(topk_blocks, num_blocks))
    keep = jnp.zeros((batch, seq, num_blocks), dtype=bool)
    keep = keep.at[jnp.arange(batch)[:, None, None], jnp.arange(seq)[None, :, None], indices].set(values > -jnp.inf)
    return jnp.repeat(keep, block_size, axis=-1)[..., :width]


def shared_key_scores(
    q: Float[Array, "batch seq heads dim"],
    weights: Float[Array, "batch seq heads"],
    index_k: Float[Array, "batch entries dim"],
    positions: Int[Array, "batch seq"],
    ratio: int,
    precision: jax.lax.PrecisionLike = None,
    *,
    scoring_kernel: str = "xla",
    mesh_source: object | None = None,
) -> Float[Array, "batch seq entries"]:
    """Differentiable shared-key indexer scores ``sum_h relu(q_h . k_t) * w_h`` (``-inf`` beyond reach)."""
    if check_scoring_kernel(scoring_kernel) == "pallas" and q.shape[1] > 1:
        scores = fused_head_scores(q, index_k, weights, precision=precision, mesh_source=mesh_source)
    else:
        scores = score_head_dots(q, index_k, weights=weights, precision=precision)
    compress_lens = entry_reach(positions, ratio)
    reachable = jnp.arange(index_k.shape[1], dtype=jnp.int32)[None, None, :] < compress_lens[..., None]
    return jnp.where(reachable, scores, -jnp.inf)


class IndexerScoreInputs(tp.NamedTuple):
    """Lazy shared-key indexer scores evaluated per query tile without materializing ``[B, S, T]``."""

    q: Array
    weights: Array
    index_k: Array
    positions: Array
    ratio: int
    precision: tp.Any = None
    scoring_kernel: str = "xla"
    mesh_source: tp.Any = None

    def rows(self, q: Array, weights: Array, positions: Array) -> Array:
        """Scores of a query slice."""
        return shared_key_scores(
            q,
            weights,
            self.index_k,
            positions,
            self.ratio,
            self.precision,
            scoring_kernel=self.scoring_kernel,
            mesh_source=self.mesh_source,
        )

    def dense(self) -> Array:
        """Materialize full ``[B, S, T]`` scores."""
        return self.rows(self.q, self.weights, self.positions)

    def pad_rows(self, pad: int) -> IndexerScoreInputs:
        """Append ``pad`` unreachable query rows (position ``-1``) for tiled scans."""
        if pad <= 0:
            return self
        return self._replace(
            q=pad_axis(self.q, pad, axis=1),
            weights=pad_axis(self.weights, pad, axis=1),
            positions=pad_axis(self.positions.astype(jnp.int32), pad, axis=1, constant_values=-1),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        """Scores ``[B, size, T]`` of query rows ``start .. start + size``."""
        return self.rows(
            slice_dim(self.q, start, size), slice_dim(self.weights, start, size), slice_dim(self.positions, start, size)
        )


def selection_bias(
    topk: Int[Array, "batch seq k"],
    num_entries: int,
    *,
    score_proxy: Float[Array, "batch seq entries"] | None = None,
    mask: Bool[Array, "batch seq entries"] | None = None,
) -> Float[Array, "batch 1 seq entries"]:
    """Additive fp32 bias ``[B, 1, S, T]`` opening selected entries (``0`` selected, ``MASK_MIN`` elsewhere)."""
    return IndexerSelection(topk, score_proxy, mask).to_bias(num_entries, dtype=jnp.float32, mask_value=MASK_MIN)[
        :, None
    ]


@dataclass(frozen=True)
class SharedKeyIndexerConfig:
    """Scalar settings of :class:`SharedKeyIndexer`, independent of model configs."""

    hidden_size: int
    q_lora_rank: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    ratio: int
    key_input_dim: int
    owns_keys: bool = True
    is_candidate_source: bool = False
    uses_candidates: bool = False
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 1
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    scoring_kernel: str = "xla"

    def __post_init__(self):
        check_scoring_kernel(self.scoring_kernel)
        if self.ratio < 1:
            raise ValueError(f"ratio must be >= 1, got {self.ratio}.")
        if self.index_n_heads < 1 or self.index_head_dim < 1 or self.index_topk < 1:
            raise ValueError("index_n_heads, index_head_dim and index_topk must be positive.")
        if (self.is_candidate_source or self.uses_candidates) and self.candidate_block_size < 1:
            raise ValueError("candidate_block_size must be >= 1 when candidates are used.")


class SharedKeyIndexer(spx.Module):
    """Chooses up to ``index_topk`` compressed entries per query against externally supplied index keys."""

    def __init__(
        self,
        config: SharedKeyIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.precision = precision
        self.ratio = config.ratio
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.owns_keys = config.owns_keys
        self.is_candidate_source = config.is_candidate_source
        self.uses_candidates = config.uses_candidates
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.scoring_kernel = config.scoring_kernel
        kwargs = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.q_b_proj = ColumnParallelLinear(config.q_lora_rank, self.n_heads * self.head_dim, **kwargs)
        self.weights_proj = ColumnParallelLinear(config.hidden_size, self.n_heads, **kwargs)
        if self.owns_keys:
            self.wk = ColumnParallelLinear(config.key_input_dim, self.head_dim, **kwargs)
            self.k_norm = RMSNorm(
                dim=self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        else:
            self.wk = None
            self.k_norm = None

    def keys_from_latent(
        self,
        latent: Float[Array, "batch entries dim"],
        rotate_keys: tp.Callable[[Array], Array],
    ) -> Float[Array, "batch entries index_dim"]:
        """Project, normalize, and rotate index keys from pre-RoPE compressed latent."""
        return rotate_keys(self.k_norm(self.wk(latent)))

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        index_k: Array | None,
        rotate_queries: tp.Callable[[Array], Array],
        candidates: Array | None,
        positions: Int[Array, "batch seq"],
        return_scores: bool = False,
        kernel_mesh: object | None = None,
        slot_axes: tp.Sequence[str] = (),
    ) -> tuple[Array, Array | None] | tuple[Array, Array | None, Array]:
        """Select per-query top-k entries and optional candidate block ids (plus lazy scores when requested)."""
        batch, seq, _ = hidden_states.shape
        entries = 0 if index_k is None else index_k.shape[1]
        if entries == 0:
            empty_candidates = jnp.full((batch, seq, 0), -1, dtype=jnp.int32) if self.is_candidate_source else None
            empty = (jnp.full((batch, seq, 0), -1, dtype=jnp.int32), empty_candidates)
            return (*empty, None) if return_scores else empty
        q, weights = self.query_and_weights(hidden_states, q_residual, rotate_queries)
        compress_lens = entry_reach(positions, self.ratio)
        sel_q, sel_w, keys = jax.lax.stop_gradient((q.astype(jnp.float32), weights, index_k))
        cand = candidates if self.uses_candidates else None
        mesh = getattr(kernel_mesh, "jax_mesh", kernel_mesh)
        if slot_axes and mesh is not None and getattr(mesh, "size", 1) > 1:
            topk, published = self._slot_local_select(sel_q, sel_w, keys, compress_lens, cand, mesh, tuple(slot_axes))
        else:
            topk, published = self._select(sel_q, sel_w, keys, compress_lens, cand, kernel_mesh)
        if return_scores:
            scores = IndexerScoreInputs(
                q,
                weights,
                index_k,
                positions,
                self.ratio,
                self.precision,
                scoring_kernel=self.scoring_kernel,
                mesh_source=getattr(self, "mesh_source", None),
            )
            return topk, published, scores
        return topk, published

    def _select(
        self,
        q: Array,
        weights: Array,
        keys: Array,
        compress_lens: Array,
        candidates: Array | None,
        kernel_mesh: object | None,
    ) -> tuple[Array, Array | None]:
        published = (
            bounded_block_max_topk(
                q,
                weights,
                keys,
                compress_lens,
                self.candidate_topk_blocks,
                self.candidate_block_size,
                precision=self.precision,
            )
            if self.is_candidate_source
            else None
        )
        topk = slot_entry_topk(
            q,
            weights,
            keys,
            compress_lens,
            self.index_topk,
            candidate_blocks=candidates,
            block_size=self.candidate_block_size,
            precision=self.precision,
            kernel_mesh=kernel_mesh,
        )
        return topk, published

    def _slot_local_select(
        self,
        q: Array,
        weights: Array,
        keys: Array,
        compress_lens: Array,
        candidates: Array | None,
        mesh: tp.Any,
        slot_axes: tuple[str, ...],
    ) -> tuple[Array, Array | None]:
        row = PartitionSpec(slot_axes)
        operands = (q, weights, keys, compress_lens) + (() if candidates is None else (candidates,))
        with_published = self.is_candidate_source

        def body(q_, w_, k_, lens_, *rest):
            topk, published = self._select(q_, w_, k_, lens_, rest[0] if rest else None, None)
            return (topk, published) if with_published else topk

        out = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(row,) * len(operands),
            out_specs=(row, row) if with_published else row,
            check_vma=False,
        )(*operands)
        return out if with_published else (out, None)

    def query_and_weights(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        rotate_queries: tp.Callable[[Array], Array],
    ) -> tuple[Array, Array]:
        """Rotated indexer queries ``[B, S, H, D]`` and scaled fp32 per-head weights ``[B, S, H]``."""
        batch, seq, _ = hidden_states.shape
        q = rotate_queries(self.q_b_proj(q_residual).reshape(batch, seq, self.n_heads, self.head_dim))
        weights = self.weights_proj(hidden_states).astype(jnp.float32) * (self.head_dim**-0.5 * self.n_heads**-0.5)
        return q, weights

    def candidate_width(self, entries: int) -> int:
        """Width of the published candidate block-id list for an ``entries``-long key buffer."""
        return min(self.candidate_topk_blocks, -(-int(entries) // self.candidate_block_size))

    def reachable_scores(
        self, q: Array, weights: Array, index_k: Array, positions: Int[Array, "batch seq"]
    ) -> Float[Array, "batch seq entries"]:
        """Differentiable dense scores ``[B, S, T]`` (``-inf`` beyond reach)."""
        return shared_key_scores(
            q,
            weights,
            index_k,
            positions,
            self.ratio,
            self.precision,
            scoring_kernel=self.scoring_kernel,
            mesh_source=getattr(self, "mesh_source", None),
        )
