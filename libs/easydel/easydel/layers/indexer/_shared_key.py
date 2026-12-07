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

"""Shared-key lightning indexer with a candidate-block prefilter.

Index keys are ``k_norm(wk(latent))`` of a compressed-KV source's pre-RoPE latent rather than the output of an
indexer-private compressor, so several layers can score against one key set. Rotary application is supplied by the
caller as callables, keeping this layer independent of any rope convention.
"""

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
from ._selection import IndexerSelection, _score_row_layout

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

# Valid ``scoring_kernel`` values: the set behind ``EasyDeLBaseConfig.index_scoring_kernel``.
SCORING_KERNELS = INDEX_SCORING_KERNELS


def check_scoring_kernel(scoring_kernel: str) -> str:
    """Validate a ``scoring_kernel`` setting.

    Args:
        scoring_kernel: Requested scoring path.

    Returns:
        The validated value.

    Raises:
        ValueError: When it is not one of :data:`SCORING_KERNELS`.
    """
    if scoring_kernel not in SCORING_KERNELS:
        raise ValueError(f"scoring_kernel must be one of {SCORING_KERNELS}, got {scoring_kernel!r}.")
    return scoring_kernel


def resolve_index_scoring_kernel(setting: str | None) -> str:
    """The indexer scoring path for ``EasyDeLBaseConfig.index_scoring_kernel``.

    ``None`` (the default) picks ``"pallas"`` (the fused ``indexer_scores`` operation) on TPU and ``"xla"`` elsewhere.
    On TPU v5p a 12-layer GLM-5.3-Flash forward and backward on 16 sequences of 131072 tokens with 4-way tensor
    parallelism took 10.00 s with ``"pallas"`` and 10.24 s with ``"xla"``; the gradient norms differed by 0.004%.

    Args:
        setting: ``"xla"``, ``"pallas"`` or ``None``.

    Returns:
        ``"xla"`` or ``"pallas"``.

    Raises:
        ValueError: When ``setting`` is neither ``None`` nor one of :data:`SCORING_KERNELS`.
    """
    if setting is not None:
        return check_scoring_kernel(setting)
    return "pallas" if jax.default_backend() == "tpu" else "xla"


def warn_unsupported_scoring_kernel(config: tp.Any, indexer: str) -> None:
    """Warn once when ``config.index_scoring_kernel`` asks for a fused scoring path an indexer does not have.

    ``index_scoring_kernel`` is a base-config setting; indexers with a fused path (pooled, compressed, shared-key)
    take it through their config. Indexers without one call this from their constructor to report an explicit
    ``"pallas"`` request; they keep scoring with the ``"xla"`` path. ``None`` (the default) does not warn.

    Args:
        config: Model config carrying ``index_scoring_kernel``.
        indexer: Indexer description used in the message (for example ``"GLM-MoE-DSA token"``).
    """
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
    """``sum_h weights[b, s, h] * relu(q[b, s, h] . keys[b, t])`` (fp32) through the ``indexer_scores`` operation.

    Operands are contracted in fp32 at ``precision``, the same contract as the dense XLA expression. On TPU the
    ejkernel Pallas kernel keeps the per-head logits in VMEM. A Mosaic call cannot be GSPMD-partitioned, so on a
    multi-device mesh the kernel runs under ``shard_map`` with the score-row layout resolved from ``mesh_source`` (an
    object exposing ``mesh`` and ``runtime_sharding_resolver``, e.g. a model config): batch / query rows follow the
    activation partition, heads and keys stay whole on every device (the output is head-summed). Inside a fully
    manual region the kernel runs per device directly. Without a resolvable layout on a multi-device mesh, and off
    TPU, the operation's XLA reference runs and GSPMD partitions it.

    Args:
        q: Index queries ``[B, S, H, D]``.
        keys: Index keys ``[B, T, D]``.
        weights: Per-head weights ``[B, S, H]`` with every positive scale folded in.
        precision: Contraction precision.
        mesh_source: Optional mesh / resolver provider.

    Returns:
        fp32 scores ``[B, S, T]``, differentiable in all three operands.
    """
    # Imported lazily: ``easydel.operations`` imports ``easydel.layers``.
    from easydel.operations import resolve_operation

    config = mesh_source if hasattr(mesh_source, "operation_configs") else None
    op = resolve_operation("indexer_scores", config, runtime_dtype=jnp.float32, runtime_softmax_dtype=jnp.float32)
    query = jnp.swapaxes(q.astype(jnp.float32), 1, 2)  # [B, H, S, D]
    head_w = jnp.swapaxes(weights.astype(jnp.float32), 1, 2)[..., None]  # [B, H, S, 1]
    keys = keys.astype(jnp.float32)

    def native() -> Array:
        return op.forward_native(query, keys, head_w, precision=precision).scores

    def per_device() -> Array:
        return op(query, keys, head_w, precision=precision).scores

    if jax.default_backend() != "tpu":
        return native()
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        auto = [name for name in ambient.axis_names if name not in ambient.manual_axes and ambient.shape[name] > 1]
        return native() if auto else per_device()
    batch, seq = q.shape[:2]
    mesh, spec = _score_row_layout(mesh_source, (batch, seq, keys.shape[1]))
    if mesh is None:
        return per_device() if jax.device_count() == 1 else native()
    if mesh.size == 1:
        return per_device()
    rows_b, rows_s = spec[0], spec[1]
    in_specs = (
        PartitionSpec(rows_b, None, rows_s, None),
        PartitionSpec(rows_b, None, None),
        PartitionSpec(rows_b, None, rows_s, None),
    )
    out_specs = PartitionSpec(rows_b, rows_s, None)
    return op(query, keys, head_w, precision=precision, mesh=mesh, in_specs=in_specs, out_specs=out_specs).scores


def select_candidate_blocks(
    scores: Float[Array, "batch seq entries"],
    compress_lens: Int[Array, "batch seq"],
    topk_blocks: int,
    block_size: int,
) -> Bool[Array, "batch seq entries"]:
    """Level one of a two-level top-k: keep each query's ``topk_blocks`` best blocks of entries.

    A block scores the max of its entries (unreachable entries are already ``-inf``); the block holding the query's
    newest reachable entry is always kept; picks that come back ``-inf`` are dropped.

    Args:
        scores: Masked indexer scores ``[B, S, T]`` (``-inf`` where unreachable).
        compress_lens: Reachable entry count per query ``[B, S]``.
        topk_blocks: Number of blocks to keep.
        block_size: Entries per block.

    Returns:
        Boolean entry mask ``[B, S, T]``.
    """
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
    """Differentiable shared-key indexer scores ``sum_h relu(q_h . k_t) * w_h`` (``-inf`` beyond each query's reach).

    Rows are independent, so callers may pass any query slice (``q`` / ``weights`` / ``positions`` cut along ``seq``)
    to bound memory; a position of ``-1`` reaches nothing.

    Args:
        q: Rotated indexer queries ``[B, S, H, D]``.
        weights: Per-head weights ``[B, S, H]`` (scaling folded in).
        index_k: Index keys ``[B, T, D]``.
        positions: Query positions ``[B, S]``.
        ratio: Source tokens per entry (query ``s`` reaches entries ``< (s + 1) // ratio``).
        precision: Matmul precision.
        scoring_kernel: ``"xla"`` (dense einsum) or ``"pallas"`` (:func:`fused_head_scores` for more than one query).
        mesh_source: Mesh / resolver provider for the fused path on a multi-device mesh.

    Returns:
        fp32 scores ``[B, S, T]``.
    """
    if check_scoring_kernel(scoring_kernel) == "pallas" and q.shape[1] > 1:
        scores = fused_head_scores(q, index_k, weights, precision=precision, mesh_source=mesh_source)
    else:
        logits = jnp.einsum("bshd,btd->bsht", q.astype(jnp.float32), index_k.astype(jnp.float32), precision=precision)
        scores = jnp.sum(jax.nn.relu(logits) * weights[..., None], axis=2)
    compress_lens = entry_reach(positions, ratio)
    reachable = jnp.arange(index_k.shape[1], dtype=jnp.int32)[None, None, :] < compress_lens[..., None]
    return jnp.where(reachable, scores, -jnp.inf)


class IndexerScoreInputs(tp.NamedTuple):
    """Lazy shared-key indexer scores: everything :func:`shared_key_scores` needs, without the ``[B, S, T]`` tensor.

    Consumers that need scores (an auxiliary indexer loss) compute them per query tile; :meth:`dense` materializes
    the full tensor for small inputs and tests.
    """

    q: Array
    weights: Array
    index_k: Array
    positions: Array
    ratio: int
    precision: tp.Any = None
    scoring_kernel: str = "xla"
    mesh_source: tp.Any = None

    def rows(self, q: Array, weights: Array, positions: Array) -> Array:
        """Scores of a query slice (the slice of :attr:`q` / :attr:`weights` / :attr:`positions` given)."""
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
        """Full ``[B, S, T]`` scores."""
        return self.rows(self.q, self.weights, self.positions)

    def pad_rows(self, pad: int) -> IndexerScoreInputs:
        """Append ``pad`` query rows that reach nothing (position ``-1``), for tiling along ``seq``."""
        if pad <= 0:
            return self
        return self._replace(
            q=jnp.pad(self.q, ((0, 0), (0, pad), (0, 0), (0, 0))),
            weights=jnp.pad(self.weights, ((0, 0), (0, pad), (0, 0))),
            positions=jnp.pad(self.positions.astype(jnp.int32), ((0, 0), (0, pad)), constant_values=-1),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        """Scores ``[B, size, T]`` of query rows ``start .. start + size`` (``start`` may be traced)."""
        return self.rows(
            jax.lax.dynamic_slice_in_dim(self.q, start, size, axis=1),
            jax.lax.dynamic_slice_in_dim(self.weights, start, size, axis=1),
            jax.lax.dynamic_slice_in_dim(self.positions, start, size, axis=1),
        )


def selection_bias(
    topk: Int[Array, "batch seq k"],
    num_entries: int,
    *,
    score_proxy: Float[Array, "batch seq entries"] | None = None,
    mask: Bool[Array, "batch seq entries"] | None = None,
) -> Float[Array, "batch 1 seq entries"]:
    """Additive fp32 bias opening the selected compressed entries (``-1`` / out-of-range = no entry).

    Args:
        topk: Selected entry offsets ``[B, S, k]``.
        num_entries: Width of the entry axis.
        score_proxy: Optional full-domain indexer scores ``[B, S, T]``; adds a straight-through term that is zero in
            the primal and routes gradients into the scores at selected entries.
        mask: Optional dense form of ``topk`` (saves the scatter when its width is ``num_entries``).

    Returns:
        ``[B, 1, S, T]`` bias: ``0`` at selected entries, the fp32 minimum elsewhere.
    """
    selection = IndexerSelection(topk, score_proxy, mask)
    return selection.to_bias(num_entries, dtype=jnp.float32, mask_value=MASK_MIN)[:, None]


@dataclass(frozen=True)
class SharedKeyIndexerConfig:
    """Scalar settings of :class:`SharedKeyIndexer`, independent of model configs.

    Args:
        hidden_size: Hidden width feeding the per-head weights.
        q_lora_rank: Width of the shared query residual.
        index_n_heads: Number of scoring heads.
        index_head_dim: Per-head query / key width.
        index_topk: Maximum entries selected per query.
        ratio: Source tokens per compressed entry (sets each query's reachable entry count).
        key_input_dim: Width of the KV source latent the index keys are projected from.
        owns_keys: Whether this indexer carries ``wk`` / ``k_norm`` (it is the key owner).
        is_candidate_source: Publish candidate blocks (level-one selection) for later indexers.
        uses_candidates: Restrict scores to previously published candidate blocks.
        candidate_topk_blocks: Blocks kept by the level-one selection.
        candidate_block_size: Entries per candidate block.
        rms_norm_eps: Epsilon of the index-key RMSNorm.
        initializer_range: Standard deviation of the projection initializers.
        scoring_kernel: Dense multi-query scoring of the differentiable scores (``return_scores``): ``"xla"``
            (default, dense einsum) or ``"pallas"`` (the registered ``indexer_scores`` operation; fused Pallas
            kernel on TPU). Selection keeps the context-bounded selectors either way.
    """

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
    """Chooses up to ``index_topk`` compressed entries per query against externally supplied index keys.

    ``score[t] = sum_h relu(q_h . k_t) * w_h`` with ``w = weights_proj(x) * index_head_dim^-0.5 * n_heads^-0.5``;
    entries beyond the query's reach ``(position + 1) // ratio`` are excluded. Selection is a hard top-k (no gradient
    flows through it); ``forward(..., return_scores=True)`` additionally returns the differentiable scores so a caller
    can train the indexer with an auxiliary objective. A candidate source also returns a block mask; a candidate user only scores inside it.

    Parameter leaves: ``q_b_proj.weight``, ``weights_proj.weight`` and, when ``owns_keys``, ``wk.weight`` and
    ``k_norm.weight``.
    """

    def __init__(
        self,
        config: SharedKeyIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the indexer.

        Args:
            config: Scalar indexer settings.
            dtype: Activation dtype.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision.
            rngs: Random number generators (consumed in q / weights / key / norm order).
        """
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
        """Index keys ``[B, T, index_head_dim]`` from the KV source's pre-RoPE latent.

        Args:
            latent: Pre-RoPE compressed latent ``[B, T, key_input_dim]``.
            rotate_keys: Rotary callable mapping keys ``[B, T, index_head_dim]`` to rotated keys of the same shape.

        Returns:
            Rotated index keys.
        """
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
        """Return ``(topk [B, S, k] int32 with -1 padding, published candidate block ids or None)``.

        ``index_k`` may be longer than the reachable range (a decode cache buffer). Selection runs through the shared
        context-bounded selectors (:func:`~easydel.layers.indexer.slot_entry_topk`,
        :func:`~easydel.layers.indexer.bounded_block_max_topk`): only entries below each query's
        ``(position + 1) // ratio`` are scored, so the cost follows the live context, not the buffer length, and no
        ``[B, S, T]`` score tensor is built. A candidate user whose candidates hold fewer reachable entries than
        ``index_topk`` returns ``-1`` for the rest (the reference keeps arbitrary ``-inf`` ties there; the released
        configuration never reaches that case).

        Args:
            hidden_states: Attention-input hidden states ``[B, S, hidden]``.
            q_residual: Normed query residual ``[B, S, q_lora]``.
            index_k: Rotated index keys ``[B, T, index_head_dim]`` (``None`` or empty selects nothing).
            rotate_queries: Rotary callable mapping queries ``[B, S, H, index_head_dim]`` to the same layout.
            candidates: Candidate block ids ``[B, S, KB]`` (ascending, ``-1``-padded) published by the candidate
                source (used when ``uses_candidates``).
            positions: Query positions ``[B, S]``.
            return_scores: Also return :class:`IndexerScoreInputs` for the differentiable reachability-masked scores
                (``-inf`` beyond each query's reach, before candidate masking), for an auxiliary training objective.
                The ``[B, S, T]`` tensor is never built here; consumers evaluate it per query tile (``None`` when
                there are no entries).
            kernel_mesh: Mesh for the replicated-key Pallas selector dispatch (``None`` keeps XLA on multi-device).
            slot_axes: Mesh axes ``index_k`` is slot-sharded over (a slot-sharded decode cache). When given, selection
                runs under one ``shard_map`` over those axes: every device scores only its own slots against its
                local key shard (fused Pallas on TPU), so no key buffer is gathered and the work is split ``N`` ways.

        Returns:
            The selection and, on a candidate source, its published candidate block ids ``[B, S, KB]``; with
            ``return_scores`` a third element, the scores.
        """
        batch, seq, _ = hidden_states.shape
        entries = 0 if index_k is None else index_k.shape[1]
        if entries == 0:
            empty_candidates = jnp.full((batch, seq, 0), -1, dtype=jnp.int32) if self.is_candidate_source else None
            empty = (jnp.full((batch, seq, 0), -1, dtype=jnp.int32), empty_candidates)
            return (*empty, None) if return_scores else empty
        q, weights = self.query_and_weights(hidden_states, q_residual, rotate_queries)
        compress_lens = entry_reach(positions, self.ratio)
        # Selection carries no gradient; it reads only each query's reachable prefix (shared bounded selectors).
        sel_q = jax.lax.stop_gradient(q.astype(jnp.float32))
        sel_w = jax.lax.stop_gradient(weights)
        keys = jax.lax.stop_gradient(index_k)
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
        """Published candidate blocks (candidate source only) and the entry top-k over each query's reach."""
        published = None
        if self.is_candidate_source:
            published = bounded_block_max_topk(
                q,
                weights,
                keys,
                compress_lens,
                self.candidate_topk_blocks,
                self.candidate_block_size,
                precision=self.precision,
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
        """:meth:`_select` under a ``shard_map`` that splits every slot-major operand over ``slot_axes``.

        Slots are independent, so each device selects for its own slots from its own key shard; inside the fully
        manual ``shard_map`` the paged selector runs its fused Pallas kernel per device.
        """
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
        """Rotated indexer queries ``[B, S, H, D]`` and fp32 per-head weights ``[B, S, H]`` (scaling folded in)."""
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
        """Differentiable dense scores ``[B, S, T]`` (``-inf`` beyond reach); see :func:`shared_key_scores`."""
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
