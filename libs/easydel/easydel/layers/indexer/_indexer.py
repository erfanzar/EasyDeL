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

"""The unified dynamic sparse-attention indexer module."""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import spectrax as spx
from ejkernel.modules import pack_pool_bits  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float
from spectrax.common_types import Replicated

from easydel.infra.sequence_packing import document_segment_ids, pairwise_attention_mask_from_mask_info
from easydel.infra.sharding import sharding_for_layout
from easydel.layers.linears import ColumnParallelLinear

from ._config import IndexerConfig, IndexerKind
from ._distill import indexer_distillation_loss
from ._paged import paged_pool_score_and_select, paged_pool_select, paged_pool_update
from ._primitives import (
    CompactLayout,
    SegmentPoolLayout,
    compact_valid_layout,
    indices_to_bool_mask,
    visible_causal_mask,
)
from ._primitives import resolve_cache_starts as _resolve_cache_starts
from ._rope import apply_indexer_rope, truncate_cos_sin
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec, top_k_indices
from ._shared_key import fused_head_scores

if tp.TYPE_CHECKING:
    from ejkernel.types import MaskInfo

__all__ = ("IndexerLayerNorm", "IndexerOutput", "SparseIndexer")


def _binary_search_1d_tails(
    compact_indices: Array,
    compact_kpos: Array,
    compact_seg: Array | None,
    q_positions: Array,
    q_valid: Array,
    q_segment_ids: Array | None,
    kpool: int,
) -> Array:
    """Compute trailing incomplete-pool token indices in ``O(B * Q * log K)`` without ``[B, Q, K]``."""
    batch, kv_len = compact_indices.shape
    q_len = q_positions.shape[1]
    max_tail = kpool - 1
    if max_tail <= 0:
        return jnp.zeros((batch, q_len, 0), dtype=jnp.int32)
    if kv_len == 0:
        return jnp.full((batch, q_len, max_tail), -1, dtype=jnp.int32)

    in_compact = compact_indices >= 0
    b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
    steps = kv_len.bit_length()

    lo = jnp.zeros((batch, q_len), dtype=jnp.int32)
    hi = jnp.full((batch, q_len), kv_len, dtype=jnp.int32)
    for _ in range(steps):
        mid = (lo + hi) >> 1
        safe_mid = jnp.minimum(mid, kv_len - 1)
        m_valid = (mid < kv_len) & in_compact[b_idx, safe_mid]
        m_pos = compact_kpos[b_idx, safe_mid]
        if compact_seg is not None and q_segment_ids is not None:
            m_seg = compact_seg[b_idx, safe_mid]
            le = m_valid & ((m_seg < q_segment_ids) | ((m_seg == q_segment_ids) & (m_pos <= q_positions)))
        else:
            le = m_valid & (m_pos <= q_positions)
        lo = jnp.where(le, mid + 1, lo)
        hi = jnp.where(le, hi, mid)
    right = lo

    if compact_seg is not None and q_segment_ids is not None:
        lo_l = jnp.zeros((batch, q_len), dtype=jnp.int32)
        hi_l = jnp.full((batch, q_len), kv_len, dtype=jnp.int32)
        for _ in range(steps):
            mid = (lo_l + hi_l) >> 1
            safe_mid = jnp.minimum(mid, kv_len - 1)
            lt = (mid < kv_len) & in_compact[b_idx, safe_mid] & (compact_seg[b_idx, safe_mid] < q_segment_ids)
            lo_l = jnp.where(lt, mid + 1, lo_l)
            hi_l = jnp.where(lt, hi_l, mid)
        left = lo_l
        q_ok = q_valid & (q_positions >= 0) & (q_segment_ids >= 0)
    else:
        left = jnp.zeros((batch, q_len), dtype=jnp.int32)
        q_ok = q_valid & (q_positions >= 0)

    visible_count = jnp.where(q_ok, jnp.maximum(right - left, 0), 0)
    tail_count = visible_count % kpool
    tail_start = right - tail_count
    offsets = jnp.arange(max_tail, dtype=jnp.int32)[None, None, :]
    tail_ranks = tail_start[..., None] + offsets
    safe_ranks = jnp.clip(tail_ranks, 0, kv_len - 1)
    gathered = compact_indices[b_idx[..., None], safe_ranks]
    tail_valid = (
        q_ok[..., None] & (offsets < tail_count[..., None]) & (tail_ranks >= left[..., None]) & (tail_ranks < kv_len)
    )
    return jnp.where(tail_valid, gathered, -1).astype(jnp.int32)


class _PoolLazyScores(tp.NamedTuple):
    """Lazy Q-tiled pool scores satisfying :class:`LazyIndexerScores`."""

    query: Array
    head_weights: Array | None
    pool_keys: Array
    pool_valid: Array
    pool_end: Array
    pool_seg: Array
    q_positions: Array
    query_segment_ids: Array
    softmax_scale: float
    n_heads: int
    precision: tp.Any = None

    def pad_rows(self, pad: int) -> _PoolLazyScores:
        if pad <= 0:
            return self
        return self._replace(
            query=jnp.pad(self.query, ((0, 0), (0, pad), (0, 0), (0, 0))),
            head_weights=(
                jnp.pad(self.head_weights, ((0, 0), (0, pad), (0, 0))) if self.head_weights is not None else None
            ),
            q_positions=jnp.pad(self.q_positions.astype(jnp.int32), ((0, 0), (0, pad)), constant_values=-1),
            query_segment_ids=jnp.pad(self.query_segment_ids.astype(jnp.int32), ((0, 0), (0, pad)), constant_values=-1),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        q_slice = jax.lax.dynamic_slice_in_dim(self.query, start, size, axis=1)
        dots = jnp.einsum("bshd,bpd->bshp", q_slice, self.pool_keys, precision=self.precision)
        act = jax.nn.relu(dots * self.softmax_scale)
        if self.head_weights is None:
            scores = jnp.sum(act, axis=2)
        else:
            w_slice = jax.lax.dynamic_slice_in_dim(self.head_weights, start, size, axis=1)
            scores = jnp.einsum("bsh,bshp->bsp", w_slice * (self.n_heads**-0.5), act, precision=self.precision)
        q_pos = jax.lax.dynamic_slice_in_dim(self.q_positions, start, size, axis=1)
        q_seg = jax.lax.dynamic_slice_in_dim(self.query_segment_ids, start, size, axis=1)
        reachable = (
            self.pool_valid[:, None, :]
            & (self.pool_end[:, None, :] <= q_pos[:, :, None])
            & (self.pool_seg[:, None, :] == q_seg[:, :, None])
            & (q_seg[:, :, None] >= 0)
        )
        return jnp.where(reachable, scores, -jnp.inf)


class IndexerLayerNorm(spx.Module):
    """Standard LayerNorm with HF-compatible ``weight``/``bias`` parameters.

    Single shared copy of the byte-identical norm previously duplicated as
    ``GlmMoeDsaLayerNorm`` and ``Glm5NextLayerNorm``. Computed in float32 and
    returned in the input dtype.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the norm.

        Args:
            hidden_size: Feature dim to normalise over.
            eps: Numerical stability epsilon.
            dtype: Computation dtype.
            param_dtype: Parameter storage dtype.
            rngs: Random number generator collection (unused; kept for the
                common module-construction signature).
        """
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        replicated_sharding = sharding_for_layout(Replicated)
        self.weight = spx.Parameter(jnp.ones((hidden_size,), dtype=param_dtype), sharding=replicated_sharding)
        self.bias = spx.Parameter(jnp.zeros((hidden_size,), dtype=param_dtype), sharding=replicated_sharding)

    def forward(self, hidden_states: Float[Array, "... hidden_size"]) -> Float[Array, "... hidden_size"]:
        """Apply LayerNorm in fp32 and return in the input dtype.

        Args:
            hidden_states: Tensor whose last axis has length ``hidden_size``.

        Returns:
            Normalised tensor with the same shape and dtype as the input.
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(jnp.float32)
        mean = jnp.mean(hidden_states, axis=-1, keepdims=True)
        variance = jnp.mean((hidden_states - mean) ** 2, axis=-1, keepdims=True)
        normed = (hidden_states - mean) * jax.lax.rsqrt(variance + self.eps)
        out = normed * self.weight.value.astype(jnp.float32) + self.bias.value.astype(jnp.float32)
        return out.astype(input_dtype)

    __call__ = forward


class IndexerOutput(tp.NamedTuple):
    """Everything an indexer can hand back to its attention layer.

    Attributes:
        topk_indices: Selected positions ``[batch, seq, width]`` int32,
            ``-1`` where a slot is unused/invalid. ``width`` is
            ``index_topk`` (plus ``kpool_size - 1`` when the tail pool is
            selected).
        packed_state: Per-token state covering the full scored KV range, or
            ``None`` for stateless indexers. Layout per ``packed_state``:
            ``"keys"`` -> ``[B, T, index_head_dim]`` normalized keys;
            ``"key_gate_valid"`` -> ``[B, T, 2*index_head_dim + 1]``
            (raw key | gate scores | validity flag).
        score_proxy: Indexer scores ``[batch, seq, n_candidates]`` float32
            for the straight-through training bias; ``None`` when selection
            ran under ``stop_gradient``.
        topk_mask: The selection as a dense ``[batch, seq, kv]`` boolean mask
            over the packed-state range, equal to
            ``selection.to_mask(kv)``. Built without scattering the token
            indices (pool strategy only); ``None`` otherwise.
    """

    topk_indices: Array
    packed_state: Array | None = None
    score_proxy: Array | None = None
    topk_mask: Array | None = None

    @property
    def selection(self) -> IndexerSelection:
        """Common attention-consumer view, without changing the cache tuple."""
        return IndexerSelection(self.topk_indices, self.score_proxy, self.topk_mask)


class SparseIndexer(BaseIndexer):
    """GLM-style token and learned-pool indexer strategies.

    Selection and cache packing are :class:`IndexerConfig`-driven. Other
    compression/projection layouts specialize :class:`BaseIndexer` instead
    of pretending to have the same checkpoint structure or pooling math.

    Submodule names match the GLM checkpoints (``wq_b`` / ``wk`` /
    ``k_norm`` / ``weights_proj`` / ``index_kpool_compress_ape`` /
    ``index_kpool_compress_gate``) so families can adopt the layer without
    renaming loaded weights.

    Attributes:
        wq_b: Indexer query projection.
        wk: Single shared index-key projection.
        k_norm: Index-key LayerNorm.
        weights_proj: Learned per-token head-importance projection
            (``head_reduction="weighted"``).
    """

    def __init__(
        self,
        config: IndexerConfig,
        layer_idx: int = 0,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Build the indexer.

        Args:
            config: Declarative indexer configuration.
            layer_idx: Index of the owning decoder layer (informational; kept
                for parity with the family modules).
            dtype: Computation dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision.
            rngs: Random number generator collection.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5
        if config.packed_state == "keys":
            self._packed_dim = self.head_dim
        elif config.packed_state == "key_gate_valid":
            self._packed_dim = 2 * self.head_dim + 1
        else:
            self._packed_dim = 0

        column_linear = partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.wq_b = column_linear(config.q_input_dim, self.n_heads * self.head_dim)
        self.wk = column_linear(config.hidden_size, self.head_dim)
        self.k_norm = IndexerLayerNorm(
            self.head_dim,
            eps=config.norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        if config.head_reduction == "weighted":
            self.weights_proj = column_linear(config.hidden_size, self.n_heads)

        if config.kind == IndexerKind.POOL:
            # Raw (Parameter, no `.weight` suffix) HF tensors, kept in torch
            # layout: the gate stays transposed for the matmul, the ape is
            # per-pool-slot/per-channel. ArrayParam.bound so the values
            # re-materialize through sequential_init / checkpoint resure.
            # Imported here (not module-level): `easydel.infra.utils` sits
            # above `layers` in the package graph and importing it eagerly
            # would close an import cycle.
            from easydel.infra.utils import ArrayParam

            self.index_kpool = config.kpool_size
            self.index_kpool_always_select_tail = config.select_tail
            self.index_kpool_compress_ape = ArrayParam.bound(
                shape=(config.kpool_size, self.head_dim),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.param,
            )
            self.index_kpool_compress_gate = ArrayParam.bound(
                shape=(self.head_dim, config.hidden_size),
                dtype=param_dtype,
                init_method="ones",
                key=rngs.param,
            )

    @property
    def selection_spec(self) -> SelectionSpec:
        """Static ranked/output units; learned pools expand to token offsets."""
        return SelectionSpec("block" if self.config.kind == IndexerKind.POOL else "token", "token")

    @property
    def packed_state_dim(self) -> int:
        """Width of the per-token packed state (0 when stateless)."""
        return self._packed_dim

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Float[Array, "batch seq q_input_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq"] | None = None,
        cached_packed: Float[Array, "batch cached_seq packed"] | None = None,
        position_ids: Array | None = None,
        frequencies: Float[Array, "batch seq 2 rotary"] | None = None,
        pairwise_mask: Array | None = None,
        prev_topk_indices: Array | None = None,
        *,
        cache_positions: Array | None = None,
        key_valid_mask: Array | None = None,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        ordered_1d: bool = False,
        compute_mask: bool = True,
    ) -> IndexerOutput:
        """Score candidates and return the top-k selection.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]`` (K side; also
                the Q side when ``query_source="hidden"``).
            q_resid: MLA low-rank residual ``[batch, seq, q_input_dim]``
                (Q side when ``query_source="q_lora"``).
            attention_mask: Boolean padding mask ``[batch, seq]`` for the
                current tokens; all-valid when ``None``.
            cached_packed: Packed state of previously cached tokens
                ``[batch, cached_seq, packed_dim]``.
            position_ids: Positions of the current tokens (rope only).
            frequencies: Rotary tables ``[..., 2 * rotary]`` (rope only).
            pairwise_mask: Optional additive/boolean query-key mask
                ``[batch, seq, kv]`` restricting candidates (token kind).
            prev_topk_indices: Another layer's selection for ``shared``
                indexer layers; when given, it is returned unchanged and
                nothing is computed.
            cache_positions: Optional physical insertion slots ``[batch, seq]``
                in preallocated ``cached_packed`` storage. Writes preserve its
                shape; negative/out-of-range slots and padded queries are ignored.
                Without this argument new rows are appended.
            key_valid_mask: Optional post-update validity ``[batch, kv]``;
                required to distinguish unused slots in keys-only storage.
            query_positions: Logical causal positions ``[batch, seq]``. Defaults
                to ``cache_positions`` for indexed writes or append coordinates.
                These are independent of the RoPE-only ``position_ids``.
            key_positions: Logical positions ``[batch, kv]`` of stored rows;
                defaults to physical row numbers. Supply these for shifted caches.
            segment_ids: Current query document identities ``[batch, seq]``;
                negative identities are invalid. With no cached history, also
                supplies key identities. Pool grouping and APE offsets restart
                at every document boundary.
            key_segment_ids: Document identities over the complete post-update
                storage ``[batch, kv]``. Required for segmented cached calls;
                the owning cache retains these separately from packed channels.

        Returns:
            :class:`IndexerOutput` with the ``-1``-padded top-k indices and
            the packed state covering every scored token.
        """
        if prev_topk_indices is not None:
            # "shared" indexer layer: reuse another layer's selection.
            return IndexerOutput(topk_indices=prev_topk_indices, packed_state=None, score_proxy=None)

        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

        if cache_positions is not None:
            if cached_packed is None or self.config.packed_state == "none":
                raise ValueError("cache_positions requires preallocated cached_packed storage.")
            if cache_positions.shape != (batch_size, seq_len):
                raise ValueError("cache_positions must have shape [batch, seq].")
            if self.config.packed_state == "keys" and key_valid_mask is None:
                raise ValueError("Indexed keys-only storage requires a full key_valid_mask.")
        query, key, gate_scores = self._project(hidden_states, q_resid, frequencies, position_ids)
        packed_state = self._pack_state(key, gate_scores, attention_mask, cached_packed, cache_positions)
        if key_segment_ids is None and segment_ids is not None and cached_packed is None:
            key_segment_ids = segment_ids
        if query_positions is None:
            query_positions = cache_positions
        return self.select_from_state(
            hidden_states,
            query,
            packed_state,
            attention_mask=attention_mask,
            pairwise_mask=pairwise_mask,
            key_states=key,
            key_valid_mask=key_valid_mask,
            query_positions=query_positions,
            key_positions=key_positions,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=ordered_1d,
            compute_mask=compute_mask,
        )

    def project_state(
        self,
        hidden_states: Array,
        q_resid: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        frequencies: Array | None = None,
    ) -> tuple[Array, Array]:
        """Project current queries and packed features for an external cache update.

        Args:
            hidden_states: Current inputs ``[batch, seq, hidden]``.
            q_resid: Optional MLA query residual.
            attention_mask: Optional current-token validity ``[batch, seq]``.
            position_ids: Optional RoPE positions (not cache insertion slots).
            frequencies: Optional RoPE tables.

        Returns:
            Current queries and packed state. Pass the state through the owning
            cache's public auxiliary update, then call :meth:`select_from_state`
            with its attention-time state and aligned visibility/segments. This
            also supports sliding windows without reproducing cache layout math.

        Raises:
            ValueError: If the strategy has no packed-state representation.
        """
        if self.config.packed_state == "none":
            raise ValueError("project_state requires a stateful packed layout.")
        if attention_mask is None:
            attention_mask = jnp.ones(hidden_states.shape[:2], dtype=jnp.bool_)
        query, key, gates = self._project(hidden_states, q_resid, frequencies, position_ids)
        return query, self._pack_state(key, gates, attention_mask, None)

    def select_from_state(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array | None,
        *,
        attention_mask: Array | None = None,
        pairwise_mask: Array | None = None,
        key_states: Array | None = None,
        key_valid_mask: Array | None = None,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        ordered_1d: bool = False,
        compute_mask: bool = True,
    ) -> IndexerOutput:
        """Rank an externally aligned indexer state without updating it again.

        Args:
            hidden_states: Current inputs supplying learned head weights.
            query: Current projected/rotated queries from :meth:`project_state`.
            packed_state: Full attention-time features in physical KV order.
            attention_mask: Current-token validity, all-valid by default.
            pairwise_mask: Optional boolean/additive aligned query-key mask.
            key_states: Current keys for stateless strategies only.
            key_valid_mask: Optional full-storage key validity.
            query_positions: Optional logical causal positions of queries.
            key_positions: Optional logical positions of stored keys.
            segment_ids: Optional query document identities.
            key_segment_ids: Optional full-storage key document identities.

        Returns:
            Selection over physical storage rows, and the supplied packed state.
            Segments, validity and causality are enforced before ranking.
        """
        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
        key = key_states
        if packed_state is None and key is None:
            raise ValueError("select_from_state requires packed_state or stateless key_states.")
        kv_len = key.shape[1] if packed_state is None else packed_state.shape[1]
        if key_valid_mask is not None:
            if key_valid_mask.shape != (batch_size, kv_len):
                raise ValueError("key_valid_mask must cover the full post-update indexer storage.")
            key_valid_mask = key_valid_mask.astype(jnp.bool_)
            if self.config.packed_state == "key_gate_valid":
                packed_state = packed_state.at[..., -1].set(key_valid_mask.astype(packed_state.dtype))
        if (segment_ids is None) != (key_segment_ids is None):
            raise ValueError("Segmented indexing requires both segment_ids and full key_segment_ids.")
        if segment_ids is not None:
            if segment_ids.shape != (batch_size, seq_len) or key_segment_ids.shape != (batch_size, kv_len):
                raise ValueError("Segment identities must match current queries and full post-update storage.")
            attention_mask = attention_mask & (segment_ids >= 0)

        # Keep the legacy token scorer's caller-owned causality when no new
        # metadata is supplied; indexed storage and packed documents require
        # explicit positions/validity before ranking rather than after top-k.
        has_explicit_1d = any(
            value is not None for value in (key_valid_mask, query_positions, key_positions, segment_ids)
        )
        default_positions = query_positions is None and key_positions is None
        eff_q_pos = query_positions
        eff_k_pos = key_positions
        eff_k_valid = key_valid_mask
        if self.config.kind == IndexerKind.POOL or has_explicit_1d:
            if eff_q_pos is None:
                eff_q_pos = jnp.broadcast_to(
                    kv_len - seq_len + jnp.arange(seq_len, dtype=jnp.int32),
                    (batch_size, seq_len),
                )
            else:
                eff_q_pos = jnp.asarray(eff_q_pos, dtype=jnp.int32)
            if eff_k_pos is None:
                eff_k_pos = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32), (batch_size, kv_len))
            else:
                eff_k_pos = jnp.asarray(eff_k_pos, dtype=jnp.int32)
            if eff_k_valid is None:
                if self.config.packed_state == "key_gate_valid":
                    eff_k_valid = packed_state[..., -1] >= 0.5
                elif kv_len == seq_len:
                    eff_k_valid = attention_mask
                else:
                    eff_k_valid = jnp.ones((batch_size, kv_len), dtype=jnp.bool_)

        def _build_dense_visibility() -> Array:
            vis = (
                (eff_k_pos[:, None, :] <= eff_q_pos[:, :, None])
                & (eff_k_pos[:, None, :] >= 0)
                & (eff_q_pos[:, :, None] >= 0)
            )
            vis = vis & attention_mask[..., None] & eff_k_valid[:, None, :]
            if segment_ids is not None:
                vis = vis & (segment_ids[:, :, None] == key_segment_ids[:, None, :])
            return vis

        topk_mask = None
        if self.config.kind == IndexerKind.POOL:
            if pairwise_mask is not None:
                mask = pairwise_mask[:, 0] if pairwise_mask.ndim == 4 else pairwise_mask
                if mask.dtype != jnp.bool_:
                    mask = jnp.isfinite(mask) & (mask > jnp.finfo(mask.dtype).min)
                visibility = _build_dense_visibility() & mask
                topk_indices, topk_mask = self._select_pool(
                    hidden_states, query, packed_state, attention_mask, visibility, key_segment_ids
                )
            else:
                topk_indices, topk_mask = self._select_pool_1d(
                    hidden_states,
                    query,
                    packed_state,
                    attention_mask,
                    query_positions=eff_q_pos,
                    key_positions=eff_k_pos,
                    key_valid_mask=eff_k_valid,
                    segment_ids=segment_ids,
                    key_segment_ids=key_segment_ids,
                    positions_are_default=default_positions,
                    ordered_1d=ordered_1d,
                    compute_mask=compute_mask,
                    build_dense_visibility=_build_dense_visibility,
                )
            score_proxy = None
        else:
            if has_explicit_1d and pairwise_mask is not None:
                visibility = _build_dense_visibility()
                mask = pairwise_mask[:, 0] if pairwise_mask.ndim == 4 else pairwise_mask
                pairwise_mask = mask & visibility if mask.dtype == jnp.bool_ else jnp.where(visibility, mask, -jnp.inf)
            topk_indices, score_proxy = self._select_token(
                hidden_states,
                query,
                key,
                packed_state,
                attention_mask,
                pairwise_mask,
                query_positions=eff_q_pos if (has_explicit_1d and pairwise_mask is None) else None,
                key_positions=eff_k_pos if (has_explicit_1d and pairwise_mask is None) else None,
                key_valid_mask=eff_k_valid if (has_explicit_1d and pairwise_mask is None) else None,
                segment_ids=segment_ids if (has_explicit_1d and pairwise_mask is None) else None,
                key_segment_ids=key_segment_ids if (has_explicit_1d and pairwise_mask is None) else None,
            )

        if self.config.stop_gradient:
            topk_indices = jax.lax.stop_gradient(topk_indices)
            score_proxy = None
        # Small, but recomputing it replays scoring and the full top-k.
        topk_indices = checkpoint_name(topk_indices, "indexer_topk")
        if topk_mask is not None:
            topk_mask = checkpoint_name(topk_mask, "indexer_topk")
        return IndexerOutput(
            topk_indices=topk_indices,
            packed_state=packed_state,
            score_proxy=score_proxy,
            topk_mask=topk_mask,
        )

    @property
    def selection_chunk_size(self) -> int:
        """Tokens per selected id of :meth:`select_with_pages`: the pool size for ``pool``, else 1."""
        return self.config.kpool_size if self.config.kind == IndexerKind.POOL else 1

    @property
    def supports_pool_training(self) -> bool:
        """Whether :meth:`select_pools_chunked` (the ``dsa_pool_training`` selection) is available."""
        return self.config.kind == IndexerKind.POOL and self.config.packed_state == "key_gate_valid"

    def select_uncached(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
        mask_info: MaskInfo,
    ) -> IndexerSelection:
        """Selection for a call without a cache: the keys are the current tokens.

        Pairwise-only masks label every valid token 0, so document identities are recovered from the mask
        (:func:`~easydel.infra.sequence_packing.document_segment_ids`) before pooling.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Query residual (``query_source="q_lora"``), or ``None``.
            position_ids: RoPE positions ``[batch, seq]`` (``rope_style != "none"``).
            frequencies: RoPE tables (``rope_style != "none"``).
            mask_info: Self-attention mask metadata.

        Returns:
            The selection over the current tokens.
        """
        q_len = hidden_states.shape[1]
        pairwise = pairwise_attention_mask_from_mask_info(mask_info, q_len, q_len)
        segment_ids, key_segment_ids = document_segment_ids(mask_info, pairwise)
        return self(
            hidden_states,
            q_resid=q_resid,
            attention_mask=mask_info.q_attention_mask[:, :q_len].astype(jnp.bool_),
            position_ids=position_ids,
            frequencies=frequencies,
            pairwise_mask=pairwise,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=pairwise is None,
            compute_mask=False,
        ).selection

    def select_with_cache(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        mask_info: MaskInfo,
        cache_metadata: tp.Any,
        *,
        causal: bool,
        mode: tp.Any,
        runtime_sharding_resolver: tp.Any,
    ) -> tuple[IndexerSelection, tp.Any]:
        """Selection over a transformer cache, storing this step's packed state in its auxiliary channel.

        The cache resolves the current rows' validity and physical slots (per-row offsets, post-padding, sliding
        tails) so the packed state stays in the same layout as the KV.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Query residual, or ``None``.
            position_ids: RoPE positions ``[batch, seq]``.
            frequencies: RoPE tables, or ``None``.
            cache_view: A ``TransformerCacheView`` with ``auxiliary_dim == packed_state_dim``.
            mask_info: Attention mask metadata of the current step.
            cache_metadata: Cache metadata.
            causal: Whether the owning attention is causal.
            mode: Runtime mode.
            runtime_sharding_resolver: Sharding resolver for the cache update.

        Returns:
            ``(selection over the cache rows, updated cache_view)``.
        """

        def update(states, view):
            return view.update_auxiliary(
                states,
                mask_info,
                cache_metadata,
                causal=causal,
                mode=mode,
                runtime_sharding_resolver=runtime_sharding_resolver,
            )

        bsz, q_len, _ = hidden_states.shape
        _, current_mask, _ = update(jnp.zeros((bsz, q_len, self.packed_state_dim), jnp.float32), cache_view)
        starts = _resolve_cache_starts(cache_view, cache_metadata)
        incoming_custom = getattr(mask_info, "_attention_mask", None) is not None and not getattr(
            mask_info, "padding_only", False
        )
        current_needs_pairwise = getattr(current_mask, "_attention_mask", None) is not None and (
            not causal
            or getattr(current_mask, "sliding_window_baked_in", False)
            or getattr(current_mask, "chunked_mask_baked_in", False)
            or getattr(current_mask, "token_type_ids_baked_in", False)
            or incoming_custom
        )
        if current_needs_pairwise:
            q_mask = jnp.any(current_mask._attention_mask.astype(jnp.bool_), axis=(1, 3))
        else:
            q_seg_cur, _ = current_mask.get_or_compute_segment_ids()
            q_mask = q_seg_cur >= 0
            if starts is not None and current_mask.q_positions is not None:
                q_mask = q_mask & (current_mask.q_positions >= starts[:, None])
        query, packed = self.project_state(
            hidden_states, q_resid=q_resid, attention_mask=q_mask, position_ids=position_ids, frequencies=frequencies
        )
        packed_states, index_mask, cache_view = update(packed, cache_view)
        segment_ids, key_segment_ids = index_mask.get_or_compute_segment_ids()
        index_needs_pairwise = getattr(index_mask, "_attention_mask", None) is not None and (
            not causal
            or getattr(index_mask, "sliding_window_baked_in", False)
            or getattr(index_mask, "chunked_mask_baked_in", False)
            or getattr(index_mask, "token_type_ids_baked_in", False)
            or incoming_custom
        )
        if index_needs_pairwise:
            pairwise_mask = index_mask._attention_mask.astype(jnp.bool_)
            key_valid_mask = None
        else:
            pairwise_mask = None
            key_valid_mask = key_segment_ids >= 0
            if starts is not None and index_mask.kv_positions is not None:
                key_valid_mask = key_valid_mask & (index_mask.kv_positions >= starts[:, None])
        output = self.select_from_state(
            hidden_states,
            query,
            packed_states,
            attention_mask=q_mask,
            pairwise_mask=pairwise_mask,
            key_valid_mask=key_valid_mask,
            query_positions=index_mask.q_positions,
            key_positions=index_mask.kv_positions,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=not index_needs_pairwise,
            compute_mask=False,
        )
        return output.selection, cache_view

    def select_with_pages(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        cache_metadata: tp.Any,
    ) -> tuple[Array, tp.Any]:
        """Pool selection over an MLA ragged-pages cache with indexer pages (:func:`~._paged.paged_pool_select`).

        Args:
            hidden_states: Packed layer input ``[1, tokens, hidden]`` (or ``[batch, seq, hidden]``, flattened).
            q_resid: Query residual of the same layout.
            frequencies: Unused; paged pool selection supports ``rope_style="none"`` only.
            cache_view: An ``MLARaggedPagesCacheView`` carrying indexer token and pool pages.
            cache_metadata: Ragged-pages metadata of the step.

        Returns:
            ``(pool ids [tokens, width], cache_view with updated indexer pages)``.

        Raises:
            ValueError: If the indexer is not a pool strategy without rotary components.
        """
        from easydel.operations.kernels.multi_latent_ragged_page_attention import _resolve_distribution

        del frequencies
        if self.config.rope_style != "none":
            raise ValueError("Paged pool selection supports indexers with rope_style='none' only.")
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        selected, token_pages, pool_pages = paged_pool_select(
            self,
            hidden_states.reshape(tokens, hidden_states.shape[-1]),
            None if q_resid is None else q_resid.reshape(tokens, q_resid.shape[-1]),
            cache_view.indexer_token_pages,
            cache_view.indexer_pool_pages,
            jnp.asarray(cache_metadata.pages_tables, jnp.int32),
            jnp.asarray(cache_metadata.context_lens, jnp.int32),
            jnp.asarray(cache_metadata.query_start_loc, jnp.int32),
            # ``[..., 2]``: the live count, per rank for rank-major ([dp, 3]) distributions.
            _resolve_distribution(cache_metadata)[..., 2],
            constrain_rows=cache_view.constrain_indexer_rows,
            constrain_pages=cache_view.constrain_indexer_pages,
            kernel_mesh=cache_view.indexer_kernel_mesh(),
            dp_sharding=cache_view.indexer_dp_sharding(),
            constrain_heads=getattr(cache_view, "constrain_indexer_heads", None),
        )
        return selected, cache_view.replace(indexer_token_pages=token_pages, indexer_pool_pages=pool_pages)

    def update_pages(
        self,
        hidden_states: Array,
        frequencies: Array | None,
        cache_view: tp.Any,
        cache_metadata: tp.Any,
    ) -> tp.Any:
        """Update paged indexer token and pool pages without running query projections or top-k."""
        from easydel.operations.kernels.multi_latent_ragged_page_attention import _resolve_distribution

        del frequencies
        if self.config.rope_style != "none":
            raise ValueError("Paged pool selection supports indexers with rope_style='none' only.")
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        token_pages, pool_pages = paged_pool_update(
            self,
            hidden_states.reshape(tokens, hidden_states.shape[-1]),
            cache_view.indexer_token_pages,
            cache_view.indexer_pool_pages,
            jnp.asarray(cache_metadata.pages_tables, jnp.int32),
            jnp.asarray(cache_metadata.context_lens, jnp.int32),
            jnp.asarray(cache_metadata.query_start_loc, jnp.int32),
            _resolve_distribution(cache_metadata)[..., 2],
            constrain_rows=cache_view.constrain_indexer_rows,
            constrain_pages=cache_view.constrain_indexer_pages,
            kernel_mesh=cache_view.indexer_kernel_mesh(),
            dp_sharding=cache_view.indexer_dp_sharding(),
        )
        return cache_view.replace(indexer_token_pages=token_pages, indexer_pool_pages=pool_pages)

    def score_and_select_from_pages(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        cache_metadata: tp.Any,
    ) -> Array:
        """Score and select pools from already-updated ``cache_view.indexer_pool_pages``."""
        from easydel.operations.kernels.multi_latent_ragged_page_attention import _resolve_distribution

        del frequencies
        if self.config.rope_style != "none":
            raise ValueError("Paged pool selection supports indexers with rope_style='none' only.")
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        return paged_pool_score_and_select(
            self,
            hidden_states.reshape(tokens, hidden_states.shape[-1]),
            None if q_resid is None else q_resid.reshape(tokens, q_resid.shape[-1]),
            cache_view.indexer_pool_pages,
            jnp.asarray(cache_metadata.pages_tables, jnp.int32),
            jnp.asarray(cache_metadata.context_lens, jnp.int32),
            jnp.asarray(cache_metadata.query_start_loc, jnp.int32),
            _resolve_distribution(cache_metadata)[..., 2],
            constrain_rows=cache_view.constrain_indexer_rows,
            kernel_mesh=cache_view.indexer_kernel_mesh(),
            dp_sharding=cache_view.indexer_dp_sharding(),
            constrain_heads=getattr(cache_view, "constrain_indexer_heads", None),
        )

    def distillation_loss(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        attention_query: Array,
        attention_key: Array,
        visibility: Array | None,
        query_segment_ids: Array,
        key_segment_ids: Array,
        *,
        scaling: float,
        sinks: Array | None = None,
        position_ids: Array | None = None,
        frequencies: Array | None = None,
        q_positions: Array | None = None,
        key_positions: Array | None = None,
    ) -> Array:
        """Indexer warm-up loss: dense attention mass distilled onto the scored, complete pools.

        Selection is not differentiable, so this reuses the projections, learned pooling and head reduction without
        the hard top-k. Inputs are detached so only indexer parameters train. Incomplete tails are always-selected
        tokens, not scored candidates.

        Args:
            hidden_states: Indexer inputs ``[B, S, D]``.
            q_resid: Query residual ``[B, S, R]``, or ``None``.
            attention_query: The attention's queries ``[B, S, H, Dq]``.
            attention_key: The attention's per-head keys ``[B, T, H, Dq]``.
            visibility: Optional pre-selection causal/padding/document mask ``[B, S, T]``.
                When ``None``, pools are constructed once per batch and scored lazily per
                query tile without materializing ``[B, S, T]``.
            query_segment_ids: Query document identities ``[B, S]``.
            key_segment_ids: Key document identities ``[B, T]``; negative means padding.
            scaling: Attention softmax scale, not the indexer's projection scale.
            sinks: Optional attention sinks, one per attention head.
            position_ids: RoPE positions ``[B, S]`` (``rope_style != "none"``).
            frequencies: RoPE tables (``rope_style != "none"``).
            q_positions: Optional causal query positions ``[B, S]`` (defaults to ``arange(S)``).
            key_positions: Optional causal key positions ``[B, T]`` (defaults to ``arange(T)``).

        Returns:
            Unscaled scalar mean KL over queries reaching a complete pool.

        Raises:
            ValueError: If the indexer is not a ``pool`` strategy.
        """
        if self.config.kind != IndexerKind.POOL:
            raise ValueError("SparseIndexer.distillation_loss supports the pool strategy only.")
        hidden_states = jax.lax.stop_gradient(hidden_states)
        q_resid = None if q_resid is None else jax.lax.stop_gradient(q_resid)
        attention_query = jax.lax.stop_gradient(attention_query)
        attention_key = jax.lax.stop_gradient(attention_key)
        kpool = self.config.kpool_size
        batch, seq_len = hidden_states.shape[:2]

        if visibility is None:
            valid = key_segment_ids >= 0
            query, packed = self.project_state(
                hidden_states, q_resid=q_resid, attention_mask=valid, position_ids=position_ids, frequencies=frequencies
            )
            kv_len = packed.shape[1]
            eff_q_pos = (
                jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch, seq_len))
                if q_positions is None
                else jnp.asarray(q_positions, dtype=jnp.int32)
            )
            eff_k_pos = (
                jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32)[None, :], (batch, kv_len))
                if key_positions is None
                else jnp.asarray(key_positions, dtype=jnp.int32)
            )
            pool_keys, members, pool_valid = self._pooled_states(packed, key_segment_ids)
            safe_members = jnp.maximum(members, 0)
            pool_member_pos = jnp.take_along_axis(eff_k_pos[:, None, :], safe_members, axis=2)
            pool_end = jnp.max(pool_member_pos, axis=-1)
            pool_seg = jnp.take_along_axis(key_segment_ids, safe_members[..., -1], axis=1)
            head_weights = (
                None if self.config.head_reduction == "uniform" else self.weights_proj(hidden_states).astype(jnp.float32)
            )
            lazy_scores = _PoolLazyScores(
                query=query.astype(jnp.float32),
                head_weights=head_weights,
                pool_keys=pool_keys.astype(jnp.float32),
                pool_valid=pool_valid,
                pool_end=pool_end,
                pool_seg=pool_seg,
                q_positions=eff_q_pos,
                query_segment_ids=query_segment_ids,
                softmax_scale=self.softmax_scale,
                n_heads=self.n_heads,
                precision=self.precision,
            )
            indices = safe_members.reshape(batch, -1)
            entries = jnp.take_along_axis(attention_key, indices[..., None, None], axis=1).transpose(0, 2, 1, 3)
            # Gate every member of pool ``p`` by ``pool_end[p] <= q_pos`` so partial tokens of an
            # incomplete future pool (``k <= q < pool_end``) never enter the teacher attention softmax.
            entry_positions = jnp.repeat(pool_end, kpool, axis=-1)
            entry_segments = jnp.repeat(pool_seg, kpool, axis=-1)
            entry_valid = jnp.repeat(pool_valid, kpool, axis=-1)
            return indexer_distillation_loss(
                attention_query.transpose(0, 2, 1, 3),
                entries,
                lazy_scores,
                scaling=scaling,
                sinks=sinks,
                entry_group=kpool,
                entry_valid=entry_valid,
                q_positions=eff_q_pos,
                entry_positions=entry_positions,
                q_segment_ids=query_segment_ids,
                entry_segment_ids=entry_segments,
                precision=self.precision,
            )

        valid = jnp.any(visibility, axis=1)
        query, packed = self.project_state(
            hidden_states, q_resid=q_resid, attention_mask=valid, position_ids=position_ids, frequencies=frequencies
        )
        token_positions = (
            jnp.broadcast_to(jnp.arange(packed.shape[1], dtype=jnp.int32), valid.shape)
            if key_positions is None
            else jnp.asarray(key_positions, dtype=jnp.int32)
        )
        query_pos = (
            jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch, seq_len))
            if q_positions is None
            else jnp.asarray(q_positions, dtype=jnp.int32)
        )

        def query_loss(inputs):
            hidden, projected, target_query, visible, q_pos, q_seg = inputs
            # Pools are built from each query's visible tokens, so non-prefix masks (padding, packed documents,
            # arbitrary pairwise masks) get the same complete candidates as storage-wide pooling of a prefix,
            # without a [B, S, T, D] temporary.
            local = packed.at[..., -1].set(visible.astype(packed.dtype))
            pool_keys, members, pool_valid = self._pooled_states(local, key_segment_ids)
            dots = jnp.einsum(
                "bhd,bpd->bhp", projected.astype(jnp.float32), pool_keys.astype(jnp.float32), precision=self.precision
            )
            scores = self._reduce_heads(jax.nn.relu(dots * self.softmax_scale)[:, None], hidden[:, None])
            scores = jnp.where(pool_valid[:, None], scores, -jnp.inf)
            # Pool members are compacted valid tokens, not necessarily consecutive rows; gather the target keys in
            # that order so the operation sums token mass per pool.
            indices = jnp.maximum(members.reshape(members.shape[0], -1), 0)
            entries = jnp.take_along_axis(attention_key, indices[..., None, None], axis=1).transpose(0, 2, 1, 3)
            entry_positions = jnp.take_along_axis(token_positions, indices, axis=1)
            entry_segments = jnp.take_along_axis(key_segment_ids, indices, axis=1)
            entry_valid = jnp.repeat(pool_valid, kpool, axis=-1)
            loss = indexer_distillation_loss(
                target_query[:, :, None, :],
                entries,
                scores,
                scaling=scaling,
                sinks=sinks,
                entry_group=kpool,
                entry_valid=entry_valid,
                q_positions=q_pos[:, None],
                entry_positions=entry_positions,
                q_segment_ids=q_seg[:, None],
                entry_segment_ids=entry_segments,
                precision=self.precision,
                block_q=1,
            )
            count = jnp.sum(jnp.any(pool_valid, axis=-1), dtype=jnp.float32)
            return loss * count, count

        sums, counts = jax.lax.map(
            query_loss,
            tuple(
                jnp.swapaxes(x, 0, 1)
                for x in (hidden_states, query, attention_query, visibility, query_pos, query_segment_ids)
            ),
        )
        return jnp.sum(sums) / jnp.maximum(jnp.sum(counts), 1.0)

    def _project(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Array | None,
        frequencies: Array | None,
        position_ids: Array | None,
    ) -> tuple[Array, Array, Array | None]:
        """Project hidden states / residual into indexer queries, keys, gates.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Low-rank residual when ``query_source="q_lora"``.
            frequencies: Rotary tables (``rope_style != "none"``).
            position_ids: Positions of the current tokens.

        Returns:
            ``(query, key, gate_scores)`` - queries
            ``[batch, seq, heads, head_dim]`` (roped), keys
            ``[batch, seq, head_dim]`` (normed, roped), and the gate scores
            ``[batch, seq, head_dim]`` float32 for ``key_gate_valid`` layouts
            (``None`` otherwise).

        Raises:
            ValueError: If ``query_source="q_lora"`` and ``q_resid`` is
                missing.
        """
        batch_size, seq_len, _ = hidden_states.shape
        if self.config.query_source == "q_lora":
            if q_resid is None:
                raise ValueError("IndexerConfig.query_source='q_lora' requires q_resid.")
            q_input = q_resid
        else:
            q_input = hidden_states

        query = self.wq_b(q_input).reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        key = self.k_norm(self.wk(hidden_states))

        if self.config.rope_style != "none" and frequencies is not None:
            freqs = frequencies[position_ids] if position_ids is not None else frequencies
            cos, sin = jnp.split(freqs.astype(jnp.float32), 2, axis=-1)
            if self.config.rope_style == "interleaved":
                requested_width = self.head_dim if self.config.rope_dim is None else self.config.rope_dim
                half_width = min(requested_width, self.head_dim, 2 * cos.shape[-1]) // 2
                cos_t, sin_t = truncate_cos_sin(cos, sin, half_width)
                query = apply_indexer_rope(query, cos_t[:, :, None, :], sin_t[:, :, None, :], style="interleaved")
                key = apply_indexer_rope(key, cos_t, sin_t, style="interleaved")
            else:
                cos_t, sin_t = truncate_cos_sin(cos, sin, self.config.rope_dim)
                query = apply_indexer_rope(query, cos_t[:, :, None, :], sin_t[:, :, None, :], style="split_half")
                key = apply_indexer_rope(key, cos_t, sin_t, style="split_half")

        gate_scores = None
        if self.config.packed_state == "key_gate_valid":
            gate_scores = jnp.einsum(
                "bsh,gh->bsg",
                hidden_states.astype(jnp.float32),
                self.index_kpool_compress_gate.value.astype(jnp.float32),
                precision=self.precision,
            )
        return query, key, gate_scores

    def _pack_state(
        self,
        key: Float[Array, "batch seq head_dim"],
        gate_scores: Array | None,
        attention_mask: Bool[Array, "batch seq"],
        cached_packed: Array | None,
        cache_positions: Array | None = None,
    ) -> Array | None:
        """Append current state or update explicitly indexed fixed-capacity rows.

        Args:
            key: Normalized index keys ``[batch, seq, head_dim]``.
            gate_scores: Gate projection scores (``key_gate_valid`` only).
            attention_mask: Current-token padding mask.
            cached_packed: Previously cached state.
            cache_positions: Optional per-row physical insertion slots.

        Returns:
            The packed state ``[batch, cached + seq, dim]``, or ``None`` for
            stateless indexers.
        """
        if self.config.packed_state == "none":
            return None
        if self.config.packed_state == "keys":
            current = key
        else:
            current = jnp.concatenate(
                [key, gate_scores.astype(key.dtype), attention_mask.astype(key.dtype)[..., None]],
                axis=-1,
            )
        if cache_positions is not None:
            capacity = cached_packed.shape[1]
            slots = jnp.where(
                attention_mask & (cache_positions >= 0) & (cache_positions < capacity), cache_positions, capacity
            )
            return jax.vmap(lambda old, pos, new: old.at[pos].set(new, mode="drop"))(
                cached_packed, slots, current.astype(cached_packed.dtype)
            )
        if cached_packed is not None:
            return jnp.concatenate([cached_packed, current], axis=1)
        return current

    def _reduce_heads(
        self,
        scores: Float[Array, "batch seq heads n"],
        hidden_states: Float[Array, "batch seq hidden"] | None,
        *,
        head_weights: Float[Array, "batch seq heads"] | None = None,
    ) -> Float[Array, "batch seq n"]:
        """Collapse the head axis of the per-dot scores.

        Args:
            scores: Per-head scores ``[batch, seq, heads, n]`` already
                scaled/activated.
            hidden_states: Layer input for the learned head weights (unused
                when ``head_weights`` is precomputed).
            head_weights: Optional precomputed ``self.weights_proj(hidden_states)``
                logits ``[batch, seq, heads]`` in float32.

        Returns:
            Per-candidate scores ``[batch, seq, n]``.
        """
        if self.config.head_reduction == "uniform":
            return jnp.sum(scores, axis=2)
        raw_weights = self.weights_proj(hidden_states).astype(jnp.float32) if head_weights is None else head_weights
        weights = raw_weights * (self.n_heads**-0.5)
        return jnp.einsum("bsh,bshn->bsn", weights, scores, precision=self.precision)

    def _uses_fused_scoring(self, query: Array) -> bool:
        """Whether this call scores through the ``indexer_scores`` operation (opt-in, multi-query calls only)."""
        return self.config.scoring_kernel == "pallas" and query.shape[1] > 1

    def _fused_scores(
        self,
        query: Float[Array, "batch seq heads head_dim"],
        keys: Float[Array, "batch n head_dim"],
        hidden_states: Float[Array, "batch seq hidden"] | None,
        mesh_source: object | None = None,
        *,
        head_weights: Float[Array, "batch seq heads"] | None = None,
    ) -> Float[Array, "batch seq n"]:
        """Head-reduced relu scores ``[batch, seq, n]`` through :func:`fused_head_scores`.

        ``sum_h w_h * relu(sm * q_h . k) == sum_h (w_h * sm) * relu(q_h . k)`` because ``sm > 0``, so the softmax
        scale folds into the head weights (all ones for ``head_reduction="uniform"``).

        Args:
            query: Roped indexer queries.
            keys: Candidate keys (tokens or pool summaries).
            hidden_states: Layer input for the learned head weights (unused
                when ``head_weights`` is precomputed).
            mesh_source: Row-layout provider overriding ``self.mesh_source`` (e.g. a ``ScoreRowSplit``).
            head_weights: Optional precomputed ``self.weights_proj(hidden_states)``
                logits ``[batch, seq, heads]`` in float32.

        Returns:
            fp32 scores equal to the dense ``_reduce_heads(relu(scale * q.k))`` path.
        """
        if self.config.head_reduction == "uniform":
            weights = jnp.full(query.shape[:3], self.softmax_scale, jnp.float32)
        else:
            raw_weights = self.weights_proj(hidden_states).astype(jnp.float32) if head_weights is None else head_weights
            weights = raw_weights * (self.n_heads**-0.5 * self.softmax_scale)
        source = self.mesh_source if mesh_source is None else mesh_source
        return fused_head_scores(query, keys, weights, precision=self.precision, mesh_source=source)

    def _select_token(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        key: Float[Array, "batch seq head_dim"],
        packed_state: Array | None,
        attention_mask: Bool[Array, "batch seq"],
        pairwise_mask: Array | None,
        *,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        key_valid_mask: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        q_chunk_size: int = 64,
    ) -> tuple[Array, Array | None]:
        """Score every key token and keep the top ``index_topk``.

        When ``pairwise_mask`` is ``None`` and ``stop_gradient`` is enabled (no
        dense ``score_proxy`` returned), scores and ranks queries in chunks of
        ``q_chunk_size`` so no ``[batch, seq, kv]`` visibility or score tensor is
        materialized.
        """
        keys_f32 = packed_state if packed_state is not None else key
        if keys_f32.shape[-1] != self.head_dim:
            keys_f32 = keys_f32[..., : self.head_dim]
        keys_f32 = keys_f32.astype(jnp.float32)
        batch_size, seq_len = query.shape[:2]
        kv_len = keys_f32.shape[1]
        select_k = min(self.index_topk, kv_len)
        has_1d = query_positions is not None and key_positions is not None and key_valid_mask is not None

        if pairwise_mask is None and self.config.stop_gradient and seq_len > q_chunk_size:
            use_weights = self.config.head_reduction != "uniform"
            head_weights = self.weights_proj(hidden_states).astype(jnp.float32) if use_weights else None
            bq = min(max(1, int(q_chunk_size)), seq_len)
            q_pad = (-seq_len) % bq
            num_chunks = (seq_len + q_pad) // bq
            q_pad_arr = jnp.pad(query, ((0, 0), (0, q_pad), (0, 0), (0, 0))) if q_pad else query
            hw_pad = (
                (jnp.pad(head_weights, ((0, 0), (0, q_pad), (0, 0))) if q_pad else head_weights)
                if head_weights is not None
                else None
            )
            attn_pad = jnp.pad(attention_mask, ((0, 0), (0, q_pad)), constant_values=False) if q_pad else attention_mask
            qpos_pad = (
                (jnp.pad(query_positions, ((0, 0), (0, q_pad)), constant_values=-1) if q_pad else query_positions)
                if has_1d
                else None
            )
            qseg_pad = (
                (jnp.pad(segment_ids, ((0, 0), (0, q_pad)), constant_values=-1) if q_pad else segment_ids)
                if segment_ids is not None
                else None
            )
            min_score = jnp.finfo(jnp.float32).min

            def _chunk_step(_, idx: Array):
                start = idx * bq
                q_tile = jax.lax.dynamic_slice_in_dim(q_pad_arr, start, bq, axis=1)
                hw_tile = jax.lax.dynamic_slice_in_dim(hw_pad, start, bq, axis=1) if hw_pad is not None else None
                if self._uses_fused_scoring(q_tile):
                    tile_scores = self._fused_scores(q_tile, keys_f32, None, head_weights=hw_tile)
                else:
                    raw = jnp.einsum("bshd,btd->bsht", q_tile.astype(jnp.float32), keys_f32, precision=self.precision)
                    raw = raw * self.softmax_scale
                    if self.config.score_activation == "relu":
                        raw = jax.nn.relu(raw)
                    tile_scores = self._reduce_heads(raw, None, head_weights=hw_tile)
                if has_1d:
                    qp_tile = jax.lax.dynamic_slice_in_dim(qpos_pad, start, bq, axis=1)
                    am_tile = jax.lax.dynamic_slice_in_dim(attn_pad, start, bq, axis=1)
                    vis = (
                        (key_positions[:, None, :] <= qp_tile[:, :, None])
                        & (key_positions[:, None, :] >= 0)
                        & (qp_tile[:, :, None] >= 0)
                        & am_tile[..., None]
                        & key_valid_mask[:, None, :]
                    )
                    if qseg_pad is not None and key_segment_ids is not None:
                        qs_tile = jax.lax.dynamic_slice_in_dim(qseg_pad, start, bq, axis=1)
                        vis = vis & (qs_tile[:, :, None] == key_segment_ids[:, None, :])
                    tile_scores = jnp.where(vis, tile_scores, min_score)
                    picked = self.select_candidates(tile_scores, select_k, vis, self.mesh_source).indices
                else:
                    picked = top_k_indices(tile_scores, select_k, self.mesh_source).astype("i4")
                return None, picked

            _, picked_chunks = jax.lax.scan(_chunk_step, None, jnp.arange(num_chunks, dtype=jnp.int32))
            topk_indices = jnp.transpose(picked_chunks, (1, 0, 2, 3)).reshape(batch_size, seq_len + q_pad, select_k)
            return topk_indices[:, :seq_len, :], None

        if self._uses_fused_scoring(query):
            index_scores = self._fused_scores(query, keys_f32, hidden_states)
        else:
            scores = jnp.einsum("bshd,btd->bsht", query.astype(jnp.float32), keys_f32, precision=self.precision)
            scores = scores * self.softmax_scale
            if self.config.score_activation == "relu":
                scores = jax.nn.relu(scores)
            index_scores = self._reduce_heads(scores, hidden_states)

        valid_candidates = None
        if pairwise_mask is not None:
            mask = pairwise_mask
            if mask.ndim == 4:
                mask = mask[:, 0]
            if mask.shape[-1] != index_scores.shape[-1]:
                mask = mask[..., : index_scores.shape[-1]]
            if mask.dtype == jnp.bool_:
                valid_candidates = jnp.broadcast_to(mask, index_scores.shape)
                index_scores = jnp.where(mask, index_scores, jnp.finfo(jnp.float32).min)
            else:
                index_scores = index_scores + mask.astype(jnp.float32)
                valid_candidates = jnp.isfinite(index_scores) & (mask > jnp.finfo(mask.dtype).min)
        elif has_1d:
            valid_candidates = (
                (key_positions[:, None, :] <= query_positions[:, :, None])
                & (key_positions[:, None, :] >= 0)
                & (query_positions[:, :, None] >= 0)
                & attention_mask[..., None]
                & key_valid_mask[:, None, :]
            )
            if segment_ids is not None and key_segment_ids is not None:
                valid_candidates = valid_candidates & (segment_ids[:, :, None] == key_segment_ids[:, None, :])
            index_scores = jnp.where(valid_candidates, index_scores, jnp.finfo(jnp.float32).min)

        if valid_candidates is None:
            topk_indices = top_k_indices(index_scores, select_k, self.mesh_source).astype("i4")
        else:
            topk_indices = self.select_candidates(index_scores, select_k, valid_candidates, self.mesh_source).indices
        return topk_indices, index_scores

    def _select_pool_1d(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array,
        attention_mask: Array,
        *,
        query_positions: Array,
        key_positions: Array,
        key_valid_mask: Array,
        segment_ids: Array | None,
        key_segment_ids: Array | None,
        positions_are_default: bool,
        ordered_1d: bool,
        compute_mask: bool,
        build_dense_visibility: tp.Callable[[], Array],
    ) -> tuple[Array, Array | None]:
        """Select pooled blocks from 1-D causal/segment metadata without ``[B, Q, K]`` visibility."""
        kv_len = packed_state.shape[1]
        valid_keys = (packed_state[..., -1] >= 0.5) & key_valid_mask
        if key_segment_ids is not None:
            valid_keys = valid_keys & (key_segment_ids >= 0)

        compact_indices = self._compact_valid_indices(valid_keys)
        in_compact = compact_indices >= 0
        safe_compact = jnp.clip(compact_indices, 0, max(kv_len - 1, 0))
        compact_kpos = jnp.take_along_axis(key_positions, safe_compact, axis=1) if kv_len > 0 else key_positions
        compact_seg = (
            (jnp.take_along_axis(key_segment_ids, safe_compact, axis=1) if kv_len > 0 else key_segment_ids)
            if key_segment_ids is not None
            else None
        )

        def _run_1d(_):
            return self._select_storage_pools_1d(
                hidden_states,
                query,
                packed_state,
                attention_mask,
                valid_keys=valid_keys,
                query_positions=query_positions,
                key_positions=key_positions,
                compact_indices=compact_indices,
                compact_kpos=compact_kpos,
                compact_seg=compact_seg,
                segment_ids=segment_ids,
                key_segment_ids=key_segment_ids,
                compute_mask=compute_mask,
            )

        if ordered_1d or (positions_are_default and key_segment_ids is None):
            return _run_1d(None)

        kpos_nonneg = jnp.all((~in_compact) | (compact_kpos >= 0))
        if kv_len <= 1:
            is_ordered = kpos_nonneg
        elif compact_seg is None:
            pair_ok = (~in_compact[:, 1:]) | (compact_kpos[:, 1:] >= compact_kpos[:, :-1])
            is_ordered = kpos_nonneg & jnp.all(pair_ok)
        else:
            pair_ok = (
                (~in_compact[:, 1:])
                | (compact_seg[:, 1:] > compact_seg[:, :-1])
                | ((compact_seg[:, 1:] == compact_seg[:, :-1]) & (compact_kpos[:, 1:] >= compact_kpos[:, :-1]))
            )
            is_ordered = kpos_nonneg & jnp.all(pair_ok)

        def _fallback(_):
            indices, mask = self._select_pool(
                hidden_states,
                query,
                packed_state,
                attention_mask,
                build_dense_visibility(),
                key_segment_ids,
            )
            return indices, (mask if compute_mask else None)

        if query.shape[1] == 1 and jax.default_backend() == "gpu":
            # Single-token decode on GPU: avoid a per-layer device-predicated
            # ``lax.cond`` D2H host sync while preserving bit-identical output.
            idx_1d, mask_1d = _run_1d(None)
            idx_fb, mask_fb = _fallback(None)
            indices = jnp.where(is_ordered, idx_1d, idx_fb)
            mask = None if not compute_mask else jnp.where(is_ordered, mask_1d, mask_fb)
            return indices, mask

        return jax.lax.cond(is_ordered, _run_1d, _fallback, operand=None)

    def _select_storage_pools_1d(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        packed_state: Array,
        attention_mask: Bool[Array, "batch seq"],
        *,
        valid_keys: Bool[Array, "batch kv"],
        query_positions: Array,
        key_positions: Array,
        compact_indices: Array,
        compact_kpos: Array,
        compact_seg: Array | None,
        segment_ids: Array | None,
        key_segment_ids: Array | None,
        compute_mask: bool = True,
    ) -> tuple[Array, Array | None]:
        """Pool scoring, top-k, and tail expansion driven purely by 1-D metadata."""
        batch_size, seq_len, _ = hidden_states.shape
        kv_len = packed_state.shape[1]
        kpool = self.config.kpool_size

        masked_state = packed_state.at[..., -1].set(jnp.where(valid_keys, packed_state[..., -1], 0.0))
        pool_keys, pool_indices, pool_valid = self._pooled_states(masked_state, key_segment_ids)
        num_pools = pool_keys.shape[1]

        if self._uses_fused_scoring(query):
            index_scores = self._fused_scores(query, pool_keys.astype(jnp.float32), hidden_states)
        else:
            scores = jnp.einsum(
                "bshd,bpd->bshp", query.astype(jnp.float32), pool_keys.astype(jnp.float32), precision=self.precision
            )
            scores = scores * self.softmax_scale
            if self.config.score_activation == "relu":
                scores = jax.nn.relu(scores)
            index_scores = self._reduce_heads(scores, hidden_states)

        safe_members = jnp.clip(pool_indices, 0, max(kv_len - 1, 0))
        member_kpos = jnp.take_along_axis(key_positions[:, None, :], safe_members, axis=2)
        pool_max_pos = jnp.max(member_kpos, axis=-1)
        pool_min_pos = jnp.min(member_kpos, axis=-1)
        pool_visible = (
            (pool_max_pos[:, None, :] <= query_positions[:, :, None])
            & (pool_min_pos[:, None, :] >= 0)
            & (query_positions[:, :, None] >= 0)
            & attention_mask[:, :, None]
        )
        if segment_ids is not None and key_segment_ids is not None:
            pool_seg = jnp.take_along_axis(key_segment_ids, safe_members[..., -1], axis=1)
            pool_visible = (
                pool_visible & (pool_seg[:, None, :] == segment_ids[:, :, None]) & (segment_ids[:, :, None] >= 0)
            )
        valid_candidates = pool_visible & pool_valid[:, None, :]

        min_score = jnp.finfo(jnp.float32).min
        index_scores = jnp.where(valid_candidates, index_scores, min_score)

        select_k = min(self.index_topk // kpool, num_pools)
        selection = self.select_candidates(index_scores, select_k, valid_candidates, self.mesh_source)
        selected = selection.indices
        selected_valid = selected >= 0
        expanded_pools = jnp.broadcast_to(pool_indices[:, None], (batch_size, seq_len, num_pools, kpool))
        safe_selected = jnp.maximum(selected, 0)
        selected_pool_indices = jnp.take_along_axis(expanded_pools, safe_selected[..., None], axis=2)
        selected_indices = selected_pool_indices.reshape(batch_size, seq_len, select_k * kpool)
        selected_valid_flat = jnp.broadcast_to(
            selected_valid[..., None], (batch_size, seq_len, select_k, kpool)
        ).reshape(batch_size, seq_len, select_k * kpool)
        topk_indices = jnp.where(selected_valid_flat, selected_indices, -1)

        output_width = self.index_topk
        if self.config.select_tail:
            tail_indices = _binary_search_1d_tails(
                compact_indices,
                compact_kpos,
                compact_seg,
                query_positions,
                attention_mask,
                segment_ids,
                kpool,
            )
            topk_indices = jnp.concatenate([topk_indices, tail_indices], axis=-1)
            output_width += kpool - 1

        pad_width = output_width - topk_indices.shape[-1]
        if pad_width > 0:
            topk_indices = jnp.pad(topk_indices, [(0, 0), (0, 0), (0, pad_width)], constant_values=-1)
        topk_indices = topk_indices[..., :output_width]
        topk_indices = jnp.where(attention_mask[..., None], topk_indices, -1).astype("i4")
        topk_mask = (indices_to_bool_mask(topk_indices, kv_len) & attention_mask[..., None]) if compute_mask else None
        return topk_indices, topk_mask

    def _select_pool(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array,
        attention_mask: Array,
        visibility: Array | None = None,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array]:
        """Group visible keys consistently for both ranked pools and their tail.

        Prefix visibility can reuse storage-wide summaries. Sliding windows or
        arbitrary pairwise masks can cut across those groups: in that case each
        query's visible keys must be compacted *before* learned pooling. Map
        queries sequentially to avoid a query-by-key-by-channel temporary.
        Returned indices always retain the original physical cache coordinates.
        """
        valid_keys = packed_state[..., -1] >= 0.5
        visible = (
            visible_causal_mask(query.shape[1], packed_state.shape[1], valid_keys)
            if visibility is None
            else visibility & valid_keys[:, None, :]
        )
        if query.shape[1] == 1:
            # Single-token decode: masking packed_state directly to the one query's
            # visibility handles both prefix and non-prefix (window/custom) masks
            # identically without ``lax.cond`` or ``lax.map``.
            local_state = packed_state.at[..., -1].set(visible[:, 0].astype(packed_state.dtype))
            return self._select_storage_pools(
                hidden_states,
                query,
                local_state,
                attention_mask,
                key_segment_ids=key_segment_ids,
            )

        positions = jnp.arange(packed_state.shape[1])
        last_visible = jnp.max(jnp.where(visible, positions, -1), axis=-1)
        prefix = valid_keys[:, None, :] & (positions <= last_visible[..., None])
        if key_segment_ids is not None:
            last_segment = jnp.take_along_axis(key_segment_ids, jnp.maximum(last_visible, 0), axis=1)
            prefix = prefix & (key_segment_ids[:, None, :] == last_segment[..., None])

        def shared_pools(_):
            return self._select_storage_pools(
                hidden_states, query, packed_state, attention_mask, visible, key_segment_ids
            )

        def query_local_pools(_):
            def select_one(inputs):
                hidden, projected, current_valid, current_visible = inputs
                local_state = packed_state.at[..., -1].set(current_visible.astype(packed_state.dtype))
                indices, mask = self._select_storage_pools(
                    hidden[:, None],
                    projected[:, None],
                    local_state,
                    current_valid[:, None],
                    key_segment_ids=key_segment_ids,
                )
                return indices[:, 0], mask[:, 0]

            indices, mask = jax.lax.map(
                select_one,
                tuple(jnp.swapaxes(x, 0, 1) for x in (hidden_states, query, attention_mask, visible)),
            )
            return jnp.swapaxes(indices, 0, 1), jnp.swapaxes(mask, 0, 1)

        return jax.lax.cond(jnp.all(prefix == visible), shared_pools, query_local_pools, operand=None)

    def _select_storage_pools(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        packed_state: Array,
        attention_mask: Bool[Array, "batch seq"],
        visibility: Array | None = None,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array | None]:
        """Score pool summaries, top-k pools, expand back to token indices.

        Args:
            hidden_states: Layer input (head-weight source).
            query: Roped indexer queries.
            packed_state: Packed ``[key | gate | valid]`` states over the
                full KV range.
            attention_mask: Current-token padding mask.
            visibility: Optional explicit causal/document visibility.
            key_segment_ids: Optional document identities for pool boundaries.

        Returns:
            ``(topk_indices [batch, seq, width], topk_mask [batch, seq, kv])`` -
            ``width`` is ``index_topk`` plus ``kpool_size - 1`` when the
            tail pool is selected; ``-1`` marks invalid entries. The mask
            holds the same selection in dense form.
        """
        batch_size, seq_len, _ = hidden_states.shape
        kv_len = packed_state.shape[1]
        kpool = self.config.kpool_size

        valid_keys = packed_state[..., -1] >= 0.5
        visible_tokens = (
            visible_causal_mask(seq_len, kv_len, valid_keys)
            if visibility is None
            else visibility & valid_keys[:, None, :]
        )

        pool_keys, pool_indices, pool_valid = self._pooled_states(packed_state, key_segment_ids)
        num_pools = pool_keys.shape[1]

        if self._uses_fused_scoring(query):
            index_scores = self._fused_scores(query, pool_keys.astype(jnp.float32), hidden_states)
        else:
            scores = jnp.einsum(
                "bshd,bpd->bshp", query.astype(jnp.float32), pool_keys.astype(jnp.float32), precision=self.precision
            )
            scores = scores * self.softmax_scale
            if self.config.score_activation == "relu":
                scores = jax.nn.relu(scores)
            index_scores = self._reduce_heads(scores, hidden_states)

        # A pool is selectable only when its final token is visible
        # (causality + padding).
        pool_end = jnp.clip(pool_indices[..., -1], 0, kv_len - 1)
        pool_end_q = jnp.broadcast_to(pool_end[:, None, :], (batch_size, seq_len, num_pools))
        pool_visible = jnp.take_along_axis(visible_tokens, pool_end_q.astype("i4"), axis=2)
        # Explicit logical positions may differ from physical row order.
        # Every member must be visible, not just the final physical row.
        if visibility is not None:
            for member in range(kpool - 1):
                member_q = jnp.broadcast_to(
                    jnp.maximum(pool_indices[..., member], 0)[:, None, :], (batch_size, seq_len, num_pools)
                )
                pool_visible = pool_visible & jnp.take_along_axis(visible_tokens, member_q, axis=2)
        valid_candidates = pool_visible & pool_valid[:, None, :]

        min_score = jnp.finfo(jnp.float32).min
        index_scores = jnp.where(valid_candidates, index_scores, min_score)

        select_k = min(self.index_topk // kpool, num_pools)
        selection = self.select_candidates(index_scores, select_k, valid_candidates, self.mesh_source)
        selected = selection.indices

        selected_valid = selected >= 0
        expanded_pools = jnp.broadcast_to(pool_indices[:, None], (batch_size, seq_len, num_pools, kpool))
        safe_selected = jnp.maximum(selected, 0)
        selected_pool_indices = jnp.take_along_axis(expanded_pools, safe_selected[..., None], axis=2)
        selected_indices = selected_pool_indices.reshape(batch_size, seq_len, select_k * kpool)
        selected_valid_flat = jnp.broadcast_to(
            selected_valid[..., None], (batch_size, seq_len, select_k, kpool)
        ).reshape(batch_size, seq_len, select_k * kpool)

        topk_indices = jnp.where(selected_valid_flat, selected_indices, -1)

        # Map each physical token's compact valid-token rank back to its
        # selected pool. This preserves cache coordinates even when cached
        # right padding leaves holes before a live continuation, without a
        # scatter or a query-by-pool-by-token temporary.
        if key_segment_ids is not None:
            # Per-document incomplete groups are excluded from the ranked
            # candidate axis, so a global token-rank division is not a pool ID.
            topk_mask = indices_to_bool_mask(topk_indices, kv_len)
        else:
            pool_mask = selection.mask
            if pool_mask is None:
                pool_mask = jnp.zeros(index_scores.shape, dtype=jnp.bool_)
            token_pool = jnp.maximum(jnp.cumsum(valid_keys, axis=-1) - 1, 0) // kpool
            token_pool = jnp.broadcast_to(token_pool[:, None, :], (batch_size, seq_len, kv_len))
            topk_mask = jnp.take_along_axis(pool_mask, token_pool.astype("i4"), axis=-1)
            topk_mask = topk_mask & valid_keys[:, None, :]

        output_width = self.index_topk
        if self.config.select_tail:
            topk_indices = self._append_visible_tail(topk_indices, visible_tokens, valid_keys)
            topk_mask = topk_mask | self._visible_tail_mask(visible_tokens, valid_keys)
            output_width += kpool - 1

        pad_width = output_width - topk_indices.shape[-1]
        if pad_width > 0:
            topk_indices = jnp.pad(topk_indices, [(0, 0), (0, 0), (0, pad_width)], constant_values=-1)
        topk_indices = topk_indices[..., :output_width]
        topk_indices = jnp.where(attention_mask[..., None], topk_indices, -1)
        topk_mask = topk_mask & attention_mask[..., None]
        return topk_indices.astype("i4"), topk_mask

    def select_pools_chunked(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Array | None = None,
        attention_mask: Bool[Array, "batch seq"] | None = None,
        *,
        query_chunk_size: int = 2048,
        packed: bool = False,
        as_indices: bool = False,
        row_split: object | None = None,
        layout: CompactLayout | None = None,
        segment_layout: SegmentPoolLayout | None = None,
    ) -> tuple[Array, Array | None]:
        """Training-time pool selection without any ``[seq, seq]`` or ``[seq, heads, pools]`` tensor.

        Same selection as the stateless :meth:`forward` of the ``pool`` strategy (learned softmax-gated pool
        keys, causal pool visibility, top ``index_topk // kpool_size`` pools, optional incomplete tail), but the
        queries are scored in chunks of ``query_chunk_size`` so the largest transient is ``[batch, chunk, pools]``
        (or ``[batch, chunk, heads, pools]`` on the unfused XLA scorer) and causality is derived from positions.

        Pools group consecutive *valid* tokens, as in the dense strategy: the selection indexes the compact key grid
        of ``layout`` (see :func:`~._primitives.compact_valid_layout`), where pool ``p`` covers compact keys
        ``p * kpool .. p * kpool + kpool - 1``. Every query keeps its own slot and its compact rank is its causal
        position, so an attention consuming the selection reads its keys in ``layout`` order (``layout.gather``) and
        uses ``layout.rank`` as the query positions. Any per-row padding is supported; packed documents (segment ids)
        are not.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: MLA low-rank residual (``query_source="q_lora"``).
            attention_mask: Token validity ``[batch, seq]`` (any padding pattern), or ``None`` for all-valid rows.
            query_chunk_size: Queries scored per chunk.
            packed: Return the selection as packed int32 words, one bit per pool (bit ``p % 32`` of word ``p // 32``
                = pool ``p``, the ``dsa_sparse_attention`` kernels' own layout), packed inside each chunk so no
                ``[batch, seq, pools]`` tensor is ever materialised.
            as_indices: Return the selected pool ids ``[batch, seq, min(index_topk // kpool, pools)]`` int32
                (``-1`` = unused slot) instead of a mask, the form the ``dsa_gather_attention`` operation reads.
            row_split: Optional :class:`~._selection.ScoreRowSplit` placing each chunk's score rows ``[batch,
                chunk]`` for the fused scorer and the top-k instead of the resolved activation layout; the selection
                is unchanged.
            layout: The :class:`~._primitives.CompactLayout` the consuming attention uses for its keys; computed from
                ``attention_mask`` when omitted. With both ``None`` every token is valid and the grid is physical.
            segment_layout: Packed documents (:func:`~._primitives.segment_pool_layout`) in place of ``layout``: keys
                live on its pool-aligned grid, positions and tails are grid slots, and a query may only select pools
                of its own document. Not combinable with ``packed``.

        Returns:
            ``(pool_mask [batch, seq, ceil(seq / kpool)] bool, tails [batch, seq, kpool - 1] int32 or None)``; with
            ``packed=True`` the first entry is ``[batch, seq, ceil(ceil(seq / kpool) / 32)]`` int32 words; with
            ``as_indices=True`` it is the ``[batch, seq, k]`` int32 pool ids.
            ``tails`` holds each query's incomplete-pool tokens as compact key ids (``-1`` padded); ``None`` when
            ``select_tail`` is off or ``kpool_size == 1``.

        Raises:
            ValueError: If the indexer is not a ``pool`` strategy with ``key_gate_valid`` packing, or if both
                ``packed`` and ``as_indices`` are set.
        """
        if self.config.kind != IndexerKind.POOL or self.config.packed_state != "key_gate_valid":
            raise ValueError("select_pools_chunked requires the pool strategy with key_gate_valid packing.")
        if packed and as_indices:
            raise ValueError("select_pools_chunked: `packed` and `as_indices` are mutually exclusive.")
        batch_size, seq_len, _ = hidden_states.shape
        kpool = self.config.kpool_size
        if segment_layout is not None and layout is not None:
            raise ValueError("select_pools_chunked: pass `layout` or `segment_layout`, not both.")
        if segment_layout is not None and packed:
            raise ValueError("select_pools_chunked: `segment_layout` selections are ids or masks, not packed words.")
        if segment_layout is None and layout is None and attention_mask is not None:
            layout = compact_valid_layout(attention_mask.astype(jnp.bool_))
        query, key, gate_scores = self._project(hidden_states, q_resid, None, None)
        if self.config.stop_gradient:
            query, key, gate_scores, hidden_states = jax.lax.stop_gradient((query, key, gate_scores, hidden_states))
        # The dense strategy stores gate scores in the key-dtype packed state before pooling; round the same way.
        gates = gate_scores.astype(key.dtype).astype(jnp.float32)
        key_len = seq_len
        query_docs = None
        if segment_layout is not None:
            # Packed documents: keys on the pool-aligned grid (every document starts a pool), queries take their grid
            # slot as causal position and may only pick pools of their own document.
            key, gates = segment_layout.gather(key), segment_layout.gather(gates)
            positions = segment_layout.rank
            valid = positions >= 0
            key_valid = segment_layout.order >= 0
            key_len = int(segment_layout.order.shape[1])
            query_docs = segment_layout.query_segments
        elif layout is None:
            positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch_size, seq_len))
            valid = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
            key_valid = valid
        else:
            # Keys (and the gate scores that weight them) in each row's valid-first order; queries stay in place and
            # take their compact rank as causal position.
            key, gates = layout.gather(key), layout.gather(gates)
            positions = layout.rank
            valid = positions >= 0
            num_valid = jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32)
            key_valid = jnp.arange(seq_len, dtype=jnp.int32)[None, :] < num_valid

        # Pool summaries over the compact kpool grid.
        num_pools = -(-key_len // kpool)
        pad = num_pools * kpool - key_len
        pool_docs = None
        if segment_layout is not None:
            pool_docs = jnp.pad(segment_layout.key_segments, ((0, 0), (0, pad)), constant_values=-1)
            pool_docs = pool_docs.reshape(batch_size, num_pools, kpool)[..., 0]
        grouped_keys = jnp.pad(key, ((0, 0), (0, pad), (0, 0))).reshape(batch_size, num_pools, kpool, -1)
        grouped_gates = jnp.pad(gates, ((0, 0), (0, pad), (0, 0))).reshape(batch_size, num_pools, kpool, -1)
        grouped_valid = jnp.pad(key_valid, ((0, 0), (0, pad))).reshape(batch_size, num_pools, kpool)
        ape = self.index_kpool_compress_ape.value.astype(jnp.float32)
        logits = jnp.where(grouped_valid[..., None], grouped_gates + ape[None, None], -1e30)
        probabilities = jnp.nan_to_num(jax.nn.softmax(logits, axis=2), nan=0.0)
        pool_keys = jnp.sum(probabilities * grouped_keys.astype(jnp.float32), axis=2).astype(key.dtype)
        pool_keys_f32 = pool_keys.astype(jnp.float32)
        pool_valid = jnp.all(grouped_valid, axis=-1)
        pool_end = jnp.arange(num_pools, dtype=jnp.int32) * kpool + (kpool - 1)
        select_k = min(self.index_topk // kpool, num_pools)

        row_source = self.mesh_source if row_split is None else row_split
        chunk = max(1, min(int(query_chunk_size), seq_len))
        num_chunks = -(-seq_len // chunk)
        qpad = num_chunks * chunk - seq_len

        # Project head weights once outside the query-chunk scan so FSDP/TP
        # all-gathers of ``weights_proj`` execute once per layer rather than
        # once per query chunk.
        use_precomputed_weights = self.config.head_reduction != "uniform"
        head_weights = self.weights_proj(hidden_states).astype(jnp.float32) if use_precomputed_weights else None
        if head_weights is not None and self.config.stop_gradient:
            head_weights = jax.lax.stop_gradient(head_weights)

        def to_chunks(x: Array) -> Array:
            x = jnp.pad(x, [(0, 0), (0, qpad)] + [(0, 0)] * (x.ndim - 2))
            return jnp.moveaxis(x.reshape(batch_size, num_chunks, chunk, *x.shape[2:]), 1, 0)

        def select_chunk(inputs):
            q_chunk, w_chunk, v_chunk, p_chunk, d_chunk = inputs
            hw = w_chunk if use_precomputed_weights else None
            if self._uses_fused_scoring(q_chunk):
                scores = self._fused_scores(q_chunk, pool_keys_f32, None, mesh_source=row_source, head_weights=hw)
            else:
                scores = jnp.einsum(
                    "bshd,bpd->bshp", q_chunk.astype(jnp.float32), pool_keys_f32, precision=self.precision
                )
                scores = scores * self.softmax_scale
                if self.config.score_activation == "relu":
                    scores = jax.nn.relu(scores)
                scores = self._reduce_heads(scores, None, head_weights=hw)
            candidates = (pool_end[None, None, :] <= p_chunk[:, :, None]) & pool_valid[:, None, :] & v_chunk[:, :, None]
            if pool_docs is not None:
                candidates = candidates & (pool_docs[:, None, :] == d_chunk[:, :, None])
            scores = jnp.where(candidates, scores, jnp.finfo(jnp.float32).min)
            selection = self.select_candidates(scores, select_k, candidates, row_source)
            if as_indices:
                # Eligible picks only (ineligible slots are already -1); the unused mask is dead code under jit.
                return selection.indices.astype(jnp.int32)
            mask = selection.mask
            if mask is None:
                mask = jnp.zeros(scores.shape, dtype=jnp.bool_)
            mask = mask & candidates
            return pack_pool_bits(mask) if packed else mask

        docs = positions if query_docs is None else query_docs  # unread without a segment layout
        w_input = to_chunks(head_weights) if head_weights is not None else to_chunks(valid)
        masks = jax.lax.map(
            select_chunk,
            (to_chunks(query), w_input, to_chunks(valid), to_chunks(positions), to_chunks(docs)),
        )
        width = masks.shape[-1]
        pool_mask = jnp.moveaxis(masks, 0, 1).reshape(batch_size, num_chunks * chunk, width)[:, :seq_len]

        tails = None
        if self.config.select_tail and kpool > 1:
            # The query's own incomplete pool: compact keys kpool * ((pos + 1) // kpool) .. pos.
            visible_count = jnp.where(valid, positions + 1, 0)
            tail_count = visible_count % kpool
            tail_start = visible_count - tail_count
            offsets = jnp.arange(kpool - 1, dtype=jnp.int32)
            tails = jnp.where(offsets < tail_count[..., None], tail_start[..., None] + offsets, -1).astype(jnp.int32)
        return checkpoint_name(jax.lax.stop_gradient(pool_mask), "indexer_pool_ids"), tails

    @staticmethod
    def _compact_valid_indices(key_valid: Bool[Array, "batch kv"]) -> Array:
        """Map valid-token ranks to original cache indices, padded with ``-1``."""
        kv_length = key_valid.shape[-1]
        return jax.vmap(lambda row: jnp.nonzero(row, size=kv_length, fill_value=-1)[0])(key_valid)

    def _pooled_states(
        self,
        packed_state: Array,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """Build compressed k-pool candidates from the packed state.

        Pools group consecutive *valid* tokens, keeping their original
        cache indices. Padding at the start or between cached chunks never
        consumes a pool slot; incomplete pools are marked invalid.

        Args:
            packed_state: Packed ``[key | gate | valid]`` states
                ``(batch, kv, 2 * head_dim + 1)``.
            key_segment_ids: Optional document identities; complete pools
                never cross a boundary, and APE slot zero restarts there.

        Returns:
            Tuple of pool summary keys ``(batch, pools, head_dim)``, raw
            member token indices ``(batch, pools, kpool)`` (``-1`` invalid),
            and pool validity ``(batch, pools)``.
        """
        keys, gate_scores, valid_flags = jnp.split(packed_state, [self.head_dim, 2 * self.head_dim], axis=-1)
        valid_keys = valid_flags[..., 0] >= 0.5

        _, kv_len = valid_keys.shape
        kpool = self.config.kpool_size
        num_pools = (kv_len + kpool - 1) // kpool

        if key_segment_ids is None:
            compact_indices = self._compact_valid_indices(valid_keys)
            compact_indices = jnp.pad(compact_indices, [(0, 0), (0, num_pools * kpool - kv_len)], constant_values=-1)
            pool_indices = compact_indices.reshape(valid_keys.shape[0], num_pools, kpool)
        else:
            valid_keys = valid_keys & (key_segment_ids >= 0)
            compact_indices = self._compact_valid_indices(valid_keys)
            compact_segments = jnp.take_along_axis(key_segment_ids, jnp.maximum(compact_indices, 0), axis=1)
            ranks = jnp.broadcast_to(jnp.arange(kv_len), valid_keys.shape)
            boundary = jnp.concatenate(
                [
                    jnp.ones((valid_keys.shape[0], 1), dtype=jnp.bool_),
                    compact_segments[:, 1:] != compact_segments[:, :-1],
                ],
                axis=1,
            )
            run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(boundary, ranks, 0), axis=1)
            local_rank = ranks - run_start
            complete_end = ((local_rank + 1) % kpool == 0) & (compact_indices >= 0)
            # At most ceil(kv/kpool) complete pools can exist, even when every
            # document leaves an incomplete tail. Compact only complete groups
            # instead of allocating a candidate for every possible segment.
            ends = jax.vmap(lambda row: jnp.nonzero(row, size=num_pools, fill_value=-1)[0])(complete_end)
            member_ranks = ends[..., None] - kpool + 1 + jnp.arange(kpool)
            pool_indices = jnp.take_along_axis(
                compact_indices[:, None, :], jnp.clip(member_ranks, 0, kv_len - 1), axis=2
            )
            pool_indices = jnp.where(ends[..., None] >= 0, pool_indices, -1)

        safe_indices = jnp.clip(pool_indices, 0, kv_len - 1)
        in_range = pool_indices >= 0

        def take(x, idx):
            # x: [B, n, d]; idx: [B, P, kpool] -> [B, P, kpool, d]
            flat = x.reshape(x.shape[0], x.shape[1], -1)
            gathered = jnp.take_along_axis(flat, idx.reshape(x.shape[0], -1)[..., None].astype("i4"), axis=1)
            return gathered.reshape((x.shape[0], *idx.shape[1:], x.shape[2]))

        grouped_keys = take(keys, safe_indices)
        grouped_gate_scores = take(gate_scores.astype(jnp.float32), safe_indices)
        grouped_valid = take(valid_keys[..., None].astype("i4"), safe_indices)[..., 0].astype(bool)
        grouped_valid = grouped_valid & in_range

        pool_valid = jnp.all(grouped_valid, axis=-1)
        pool_indices = jnp.where(grouped_valid, pool_indices, -1)

        # Softmax-gated learned average over each complete pool.
        ape = self.index_kpool_compress_ape.value.astype(jnp.float32)
        logits = grouped_gate_scores + ape[None, None]
        logits = jnp.where(grouped_valid[..., None], logits, -1e30)
        probabilities = jax.nn.softmax(logits, axis=2)
        probabilities = jnp.nan_to_num(probabilities, nan=0.0)
        pool_keys = jnp.sum(probabilities * grouped_keys.astype(jnp.float32), axis=2).astype(keys.dtype)

        return pool_keys, pool_indices, pool_valid

    def _append_visible_tail(
        self,
        topk_indices: Array,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> Array:
        """Append the current incomplete pool as raw token indices.

        With ``kpool_size=4`` and visible keys ``[A B C D E F]`` the selected
        full pool covers ``[A B C D]``; the tail appends ``[E F]``.

        Args:
            topk_indices: Selected pool-expanded indices ``(batch, q, w)``.
            token_visible: Query visibility ``(batch, q, kv)``.
            key_valid: Key validity ``(batch, kv)``.

        Returns:
            Indices ``(batch, q, w + kpool_size - 1)`` with the tail appended
            (``-1`` where invalid).
        """
        max_tail_width = self.config.kpool_size - 1
        if max_tail_width == 0:
            return topk_indices

        tail_mask = self._visible_tail_mask(token_visible, key_valid)
        # The compact ranks are query/document-local, while returned indices
        # always remain physical cache coordinates.
        tail_indices = jax.vmap(jax.vmap(lambda row: jnp.nonzero(row, size=max_tail_width, fill_value=-1)[0]))(tail_mask)
        return jnp.concatenate([topk_indices, tail_indices], axis=-1)

    def _visible_tail_range(
        self,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> tuple[Array, Array]:
        """Compact rank start and length of each query's incomplete tail pool."""
        visible_count = jnp.sum(token_visible & key_valid[:, None, :], axis=-1)
        tail_count = visible_count % self.config.kpool_size
        return visible_count - tail_count, tail_count

    def _visible_tail_mask(
        self,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> Bool[Array, "batch q kv"]:
        """Dense form of :meth:`_append_visible_tail`'s appended indices."""
        if self.config.kpool_size == 1:
            return jnp.zeros_like(token_visible, dtype=jnp.bool_)
        tail_start, tail_count = self._visible_tail_range(token_visible, key_valid)
        rank = jnp.cumsum(token_visible & key_valid[:, None, :], axis=-1) - 1
        start = tail_start[..., None]
        in_tail = (rank >= start) & (rank < start + tail_count[..., None])
        return in_tail & token_visible.astype(jnp.bool_)
