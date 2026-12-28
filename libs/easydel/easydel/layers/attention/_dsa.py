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

"""DeepSeek Sparse Attention (DSA): Multi-head Latent Attention restricted to a learned indexer's selection.

:class:`DeepSeekSparseAttention` is the single implementation of the DSA attention block. A model family subclasses it
to build its indexer (:meth:`DeepSeekSparseAttention._create_indexer`) and, where its reference differs, the MLA norm
epsilon (:meth:`~easydel.layers.attention.UnifiedAttention._mla_norm_eps`) or the score scale
(:meth:`~easydel.layers.attention.UnifiedAttention._mla_softmax_scale`):

- GLM-5-Next (``Glm5NextDSAAttention``): NoPE MLA with the learned k-pool indexer (pooled
  :class:`~easydel.layers.indexer.SparseIndexer`).
- GLM-MoE-DSA (``GlmMoeDsaAttention``): split-RoPE MLA with the per-token
  :class:`~easydel.layers.indexer.TokenIndexer`.

The indexer owns selection and its cache protocol; the layer routes by cache type:

- no cache: ``indexer.select_uncached`` (training, stateless prefill), or the ``dsa_pool_training`` path for pooled
  indexers;
- :class:`TransformerCacheView`: ``indexer.select_with_cache`` keeps indexer state position-aligned with the KV;
- :class:`MLARaggedPagesCacheView` with indexer pages: ``indexer.select_with_pages`` and the sparse MLA kernel;
- any other cache: dense attention, with a one-time warning.

A view wrapped in a :class:`ParallelHybridCacheView` is routed by its transformer view.
"""

from __future__ import annotations

import contextlib
import contextvars
import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float, Int
from spectrax import common_types, with_sharding_constraint

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    MLARaggedPagesCacheView,
    OperationsMetadata,
    ParallelHybridCacheView,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.modeling_outputs import SparseAttentionLayerOutput
from easydel.infra.sequence_packing import document_segment_ids, pairwise_attention_mask_from_mask_info
from easydel.infra.sharding import inference_mode_forces_decode, mesh_axis_size, normalize_axis_names
from easydel.layers.indexer import (
    IndexerSelection,
    ScoreRowSplit,
    compact_valid_layout,
    pool_bitmap_tail_error,
    resolve_dsa_pool_kernel,
    segment_pool_layout,
    use_sparse_training_attention,
)
from easydel.operations import resolve_operation
from easydel.operations.kernels.dsa_sparse_attention import sparse_selected_training_attention
from easydel.operations.kernels.multi_latent_ragged_page_attention import restore_ep_split_token_order

from ..linears import gather_shared_input, resolve_gather_shared_projection_input
from ..rotary import apply_mla_rope
from ._unified import UnifiedAttention

logger = get_logger(__name__)

__all__ = ("DeepSeekSparseAttention", "dsa_segment_pool_scope")

_DSA_POOL_LAYOUT_CACHE: contextvars.ContextVar[tuple[str, tuple[int, int], int | None, tp.Any] | None] = (
    contextvars.ContextVar("_dsa_pool_layout_cache", default=None)
)


@contextlib.contextmanager
def dsa_segment_pool_scope(
    mask_info: MaskInfo | None,
    *,
    seq_len: int,
    kpool: int,
    enabled: bool = True,
):
    """Precompute and share DSA pool key layouts across layers for one forward pass.

    Every pooled-DSA layer in a forward pass sees the same document boundaries and padding
    mask. Precomputing :func:`segment_pool_layout` (for packed batches) or
    :func:`compact_valid_layout` (for padding-only batches) once outside ``self.layers.scan``
    avoids repeating ``searchsorted`` layout construction on every layer and rematerialization
    pass (especially important under ``jax.vmap(..., spmd_axis_name="dp")``, where ``lax.cond``
    inside ``compact_valid_layout`` lowers both branches).

    Args:
        mask_info: Attention mask metadata for the forward pass.
        seq_len: Sequence length seen by the decoder layers.
        kpool: Keys per indexer pool (``config.index_kpool``).
        enabled: When ``False`` (e.g. MPMD pipeline parallelism or cached decode), the scope
            is a no-op and layers compute layouts locally.
    """
    if not enabled or mask_info is None:
        yield None
        return
    q_len = int(seq_len)
    kpool_int = int(kpool)
    entry: tuple[str, tuple[int, int], int | None, tp.Any] | None = None
    if not mask_info.padding_only:
        raw_seg = getattr(mask_info, "_q_segment_ids", None)
        if raw_seg is not None:
            segments = raw_seg[:, 0] if raw_seg.ndim == 3 else raw_seg
            segments = segments[:, :q_len].astype(jnp.int32)
            layout = segment_pool_layout(segments, kpool_int)
            entry = ("segment", (int(segments.shape[0]), int(segments.shape[1])), kpool_int, layout)
    else:
        q_mask = getattr(mask_info, "q_attention_mask", None)
        if q_mask is not None:
            q_mask = q_mask[:, :q_len].astype(jnp.bool_)
            layout = compact_valid_layout(q_mask)
            entry = ("compact", (int(q_mask.shape[0]), int(q_mask.shape[1])), None, layout)
    if entry is None:
        yield None
        return
    token = _DSA_POOL_LAYOUT_CACHE.set(entry)
    try:
        yield entry[3]
    finally:
        _DSA_POOL_LAYOUT_CACHE.reset(token)


def _with_rope(nope: Array, rope: Array) -> Array:
    """Concatenate the non-positional and rotary head components; the rotary part may be empty."""
    return nope if rope.shape[-1] == 0 else jnp.concatenate([nope, rope], axis=-1)


_RUNTIME_DENSE_PAGED_MIN_TOKENS: int = 256


class DeepSeekSparseAttention(UnifiedAttention):
    """MLA attention whose queries attend only to the keys their indexer selects.

    Queries factor through ``q_lora_rank`` (when set), keys and values through the compressed ``kv_lora_rank``
    latent; each head splits into a ``qk_nope_head_dim`` part and a ``qk_rope_head_dim`` rotary part (possibly
    empty). The selection becomes a boolean mask ANDed into the pairwise attention mask on the dense paths, the
    ``sparse_selected`` operand of the MLA ragged-pages kernel when serving, or the input of the tile-skipping
    ``sparse_selected_training_attention`` / pool kernels in training.

    Layers with ``config.indexer_types[layer_idx] == "shared"`` keep an indexer (checkpoints carry its parameters)
    but reuse the preceding full layer's selection, passed as ``previous_topk_indices``.

    The indexer returned by :meth:`_create_indexer` provides:

    - ``select_uncached(hidden_states, q_resid, position_ids, frequencies, mask_info)`` ->
      :class:`~easydel.layers.indexer.IndexerSelection`;
    - ``select_with_cache(hidden_states, q_resid, position_ids, frequencies, cache_view, mask_info, cache_metadata, *,
      causal, mode, runtime_sharding_resolver)`` -> ``(selection, cache_view)``;
    - ``select_with_pages(hidden_states, q_resid, frequencies, cache_view, cache_metadata)`` -> ``(ids [tokens,
      width], cache_view)`` in units of ``selection_chunk_size`` tokens;
    - ``distillation_loss(...)`` for ``indexer_aux_loss_coef > 0``;
    - ``supports_pool_training`` and, when true, ``select_pools_chunked`` for ``dsa_pool_training``.

    The pooled :class:`~easydel.layers.indexer.SparseIndexer` and :class:`~easydel.layers.indexer.TokenIndexer`
    implement it.
    """

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Build the MLA projections, the attention performer and the indexer.

        Args:
            config: Model configuration with the MLA dimensions, ``index_topk`` and ``indexer_types``.
            dtype: Computation dtype.
            param_dtype: Parameter dtype.
            precision: JAX matmul precision.
            rngs: Random number generator collection.
            layer_idx: Index of this layer in the decoder stack.
        """
        self.config = config
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.index_topk = config.index_topk
        # Resolved at init: ``layer_idx`` is scan-safe, so a scanned segment runs every layer through one template
        # whose ``layer_idx`` is the segment's first.
        self.uses_shared_indexer = config.indexer_types[layer_idx] == "shared"
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="mla",
            causal=True,
            use_mla_lora=bool(config.q_lora_rank),
        )
        self.head_dim = self.v_head_dim

    def define_network(self, config, dtype, param_dtype, precision, rngs):
        """Build the MLA projections, the attention performer and the indexer.

        Args:
            config: Model configuration.
            dtype: Computation dtype.
            param_dtype: Parameter dtype.
            precision: JAX matmul precision.
            rngs: Random number generator collection.
        """
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)
        self.indexer = self._create_indexer(config, dtype, param_dtype, precision, rngs)

    def _create_indexer(self, config, dtype, param_dtype, precision, rngs) -> spx.Module:
        """Build this layer's indexer (see the class docstring for the interface it provides).

        Args:
            config: Model configuration.
            dtype: Computation dtype.
            param_dtype: Parameter dtype.
            precision: JAX matmul precision.
            rngs: Random number generator collection.

        Returns:
            The indexer module.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _create_indexer.")

    def _create_attention_performer(self, config, rngs):
        """The MLA performer, holding the RNG only when attention dropout draws from it.

        Holding the model-wide ``Rngs`` without dropout makes every layer share an RNG variable, which forces the layer
        scan onto its sequential-carry lowering.

        Args:
            config: Model configuration.
            rngs: Random number generator collection.

        Returns:
            The attention performer.
        """
        dropout = float(getattr(config, "attention_dropout", 0.0) or 0.0)
        return super()._create_attention_performer(config, rngs if dropout > 0.0 else None)

    def _mla_cache_rope_width(self) -> int:
        """Rotary width of the MLA ragged-pages cache: ``mla_cache_rope_width`` when the config sets it.

        NoPE models may request a zero-padded rotary width because the Pallas MLA kernel needs it 128-aligned; zero
        channels add nothing to the scores.

        Raises:
            ValueError: If the requested width is smaller than ``qk_rope_head_dim``.
        """
        width = getattr(self.config, "mla_cache_rope_width", None)
        if width is None:
            return self.qk_rope_head_dim
        if int(width) < self.qk_rope_head_dim:
            raise ValueError(
                f"mla_cache_rope_width ({width}) is smaller than qk_rope_head_dim ({self.qk_rope_head_dim})."
            )
        return int(width)

    @property
    def _attention_dtype(self):
        """Compute dtype shared by the dense, sparse-selected and pool paths: the dense performer's.

        That is ``mla_attn_dtype`` when set, else ``attn_dtype``, resolved when the performer was built, so every
        path of a layer computes in the same dtype.
        """
        return self.attention_performer.metadata.runtime_dtype

    def _split_kv_b(self, weight: Array) -> tuple[Array, Array]:
        """Split the ``kv_b_proj`` kernel ``[kv_lora_rank, heads * (qk_nope + v)]`` into ``W_k`` and ``W_v``.

        Args:
            weight: The kernel; ``heads`` is read from its width, so a head-sharded local kernel splits correctly.

        Returns:
            ``(w_k [kv_lora_rank, heads, qk_nope_head_dim], w_v [kv_lora_rank, heads, v_head_dim])``.
        """
        width = self.qk_nope_head_dim + self.v_head_dim
        weight = weight.reshape(self.kv_lora_rank, weight.shape[1] // width, width)
        return weight[:, :, : self.qk_nope_head_dim], weight[:, :, self.qk_nope_head_dim :]

    def _project_mla_inputs(self, hidden_states: Array) -> tuple[Array | None, Array, Array, Array, Array]:
        """Query components, the normed KV latent and the shared rotary key component.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.

        Returns:
            ``(q_resid, q_nope, q_pe, compressed_kv, k_pe)``: the normed low-rank query residual (``None`` without
            ``q_lora_rank``), ``q_nope [B, H, S, qk_nope]``, ``q_pe [B, H, S, qk_rope]``, the normed latent
            ``[B, S, kv_lora_rank]`` and ``k_pe [B, 1, S, qk_rope]``.
        """
        bsz, q_len, _ = hidden_states.shape
        if resolve_gather_shared_projection_input(self.config, hidden_states):
            # The query and KV-latent projections both contract the whole hidden axis. Gathered over tensor
            # parallelism once (eSurge prefill / mixed steps under the automatic rule), each projection contracts
            # locally; left feature-sharded, the partitioner moves the contraction onto another mesh axis and
            # all-reduces the partial sums (int32 for W8A8 projections) across it.
            hidden_states = gather_shared_input(hidden_states, self.config)
        q_resid = None
        if self.use_mla_lora:
            q_resid = self.mla_q_a_layernorm(checkpoint_name(self.mla_q_a_proj(hidden_states), name="attn_query_a"))
            q = checkpoint_name(self.mla_q_b_proj(q_resid), name="attn_query")
        else:
            q = checkpoint_name(self.mla_q_proj(hidden_states), name="attn_query")
        q = q.reshape(bsz, q_len, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        latent = self.mla_kv_a_proj_with_mqa(hidden_states)
        k_pe = latent[..., self.kv_lora_rank :].reshape(bsz, q_len, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        compressed_kv = self.mla_kv_a_layernorm(latent[..., : self.kv_lora_rank])
        return q_resid, q[..., : self.qk_nope_head_dim], q[..., self.qk_nope_head_dim :], compressed_kv, k_pe

    def _shared_selection(self, previous_topk_indices: Array | None) -> IndexerSelection:
        """The preceding full layer's selection, for a shared-indexer layer.

        Raises:
            ValueError: If no selection was passed.
        """
        if previous_topk_indices is None:
            raise ValueError(
                f"{type(self).__name__} layer {self.layer_idx} reuses a shared indexer selection and needs the "
                "preceding full layer's previous_topk_indices."
            )
        return IndexerSelection(previous_topk_indices)

    @staticmethod
    def _has_paged_indexer(attention_view, cache_metadata) -> bool:
        """Whether a ragged-pages MLA view and its metadata carry paged indexer state for this step.

        Decided from the cache config, not this view's buffers: shared-indexer layers own no indexer pages but must
        still route the reused selection to the sparse kernel.
        """
        qsl = None if cache_metadata is None else getattr(cache_metadata, "query_start_loc", None)
        return (
            isinstance(attention_view, MLARaggedPagesCacheView)
            and bool(getattr(attention_view.metadata, "has_indexer_pages", False))
            and getattr(cache_metadata, "pages_tables", None) is not None
            and qsl is not None
            # 1-D (single replica) or rank-major [dp, rows + 1] (data-parallel serving).
            and qsl.ndim in (1, 2)
        )

    def _is_vacuous_paged_selection(
        self,
        attention_view,
        cache_metadata,
        *,
        return_topk_indices: bool,
    ) -> bool:
        """Return whether the paged cache capacity never exceeds ``index_topk``.

        When ``max_pages_per_req * page_size <= index_topk``, every causally visible
        token (or pool, when ``select_tail`` is enabled) in every possible sequence
        fits inside top-k selection, so dense MLA attention is mathematically identical
        to sparse selection and running the indexer is vacuous.
        """
        if return_topk_indices or self.uses_shared_indexer:
            return False
        if not isinstance(attention_view, MLARaggedPagesCacheView) or cache_metadata is None:
            return False
        pages_tables = getattr(cache_metadata, "pages_tables", None)
        if pages_tables is None:
            return False
        page_size = int(getattr(attention_view.metadata, "page_size", 0) or 0)
        if page_size <= 0:
            return False
        max_paged_seq_len = int(pages_tables.shape[-1]) * page_size
        if max_paged_seq_len <= 0 or max_paged_seq_len > int(self.index_topk):
            return False
        return int(self.indexer.selection_chunk_size) == 1 or bool(
            getattr(getattr(self.indexer, "config", None), "select_tail", False)
        )

    def _can_use_runtime_dense_paged_mla(
        self,
        attention_view,
        cache_metadata,
        *,
        total_tokens: int,
        return_topk_indices: bool,
        output_attentions: bool,
    ) -> bool:
        """Whether paged DSA on GPU can switch dynamically to dense MLA when all live ``kv_lens <= index_topk``.

        Gated to GPU single-replica (1-D ``query_start_loc``) prefill / chunked-prefill
        steps with ``total_tokens >= 256`` (matching ``_qsa_attention.py``'s
        ``_GPU_TILELANG_QSA_DIRECT_MAX_TOKENS``): large prefills skip ``wq_b`` +
        indexer scoring/top-k and hit Q-blocked pipelined dense FlashMLA when contexts
        fit in ``index_topk``, while all decode buckets (``B=1..128``) stay off
        ``jax.lax.cond`` to avoid per-layer ``ConditionalThunk`` D2H sync stalls and
        preserve single-graph CUDA-Graph capture.
        """
        from eformer.jaximus import ImplicitArray

        from easydel.utils.helpers import check_bool_flag

        if (
            return_topk_indices
            or output_attentions
            or self.uses_shared_indexer
            or total_tokens < _RUNTIME_DENSE_PAGED_MIN_TOKENS
            or bool(getattr(self.config, "dsa_serving_ep_balance", False))
            or jax.default_backend() not in ("gpu", "cuda")
            or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        ):
            return False
        if not isinstance(attention_view, MLARaggedPagesCacheView) or cache_metadata is None:
            return False
        if isinstance(getattr(attention_view, "kv_pages", None), ImplicitArray):
            return False
        if not (hasattr(self.indexer, "update_pages") and hasattr(self.indexer, "score_and_select_from_pages")):
            return False
        qsl = getattr(cache_metadata, "query_start_loc", None)
        if qsl is None or qsl.ndim != 1:
            return False
        return int(self.indexer.selection_chunk_size) == 1 or bool(
            getattr(getattr(self.indexer, "config", None), "select_tail", False)
        )

    @staticmethod
    def _classify_runtime_paged_dsa_branch(
        kv_lens: Array,
        qsl: Array,
        num_live: Array,
        *,
        index_topk: int,
        prefix_cap: int,
    ) -> tuple[Array, Array, Array]:
        """Classify a GPU paged-DSA step into dense (0), mixed decode-prefix (1), or full sparse (2).

        Returns:
            ``(branch_idx, num_prefix_seqs, prefix_tok_end)`` as scalar ``int32`` arrays:
            - ``0`` (``all_within_budget``): every live sequence has ``kv_lens <= index_topk``.
            - ``1`` (``decode_only_over_budget``): at least one live sequence exceeds ``index_topk``,
              all over-budget sequences reside in the leading ``[0, num_prefix_seqs)`` rows whose
              token ranges lie inside ``[0, prefix_cap)``, and all remaining live sequences fit
              within ``index_topk`` (continuous-batching mixed decode + in-budget prefill).
            - ``2`` (``full_sparse``): at least one prefill / post-prefix sequence exceeds ``index_topk``.
        """
        max_num_seqs = int(kv_lens.shape[0])
        seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
        live_mask = seq_idx < num_live
        over_budget_live = live_mask & (kv_lens > int(index_topk))
        all_within_budget = ~jnp.any(over_budget_live)

        num_prefix_seqs = jnp.min(jnp.where(live_mask & (qsl[1:] > int(prefix_cap)), seq_idx, num_live))
        prefix_qsl_valid = (qsl[0] == 0) & jnp.all(
            jnp.where(seq_idx < num_prefix_seqs, (qsl[1:] >= qsl[:-1]) & (qsl[1:] <= int(prefix_cap)), True)
        )
        decode_only_over_budget = (
            (~all_within_budget)
            & (num_prefix_seqs > 0)
            & prefix_qsl_valid
            & jnp.all(jnp.where(over_budget_live, seq_idx < num_prefix_seqs, True))
        )
        branch_idx = jnp.where(
            all_within_budget,
            jnp.int32(0),
            jnp.where(decode_only_over_budget, jnp.int32(1), jnp.int32(2)),
        )
        prefix_tok_end = jnp.minimum(qsl[jnp.minimum(num_prefix_seqs, max_num_seqs)], int(prefix_cap))
        return branch_idx, num_prefix_seqs, prefix_tok_end

    def _indexer_distillation_loss(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        query_states: Array,
        key_states: Array,
        mask_info: MaskInfo,
        position_ids: Array,
        frequencies: Array | None,
    ) -> Array:
        """Unscaled indexer warm-up loss: this layer's dense attention distilled onto the indexer scores.

        Visibility is causal in physical token order (packed RoPE positions may restart) and restricted to valid
        tokens of the same document; documents of pairwise-only masks are recovered from the mask.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Normed low-rank query residual, or ``None``.
            query_states: Dense attention queries ``[batch, seq, heads, q_head_dim]``.
            key_states: Dense attention keys ``[batch, seq, heads, q_head_dim]``.
            mask_info: Attention mask metadata.
            position_ids: RoPE positions ``[batch, seq]``.
            frequencies: MLA RoPE table, or ``None``.

        Returns:
            The scalar loss.
        """
        bsz, q_len = hidden_states.shape[:2]
        positions = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        pairwise = pairwise_attention_mask_from_mask_info(mask_info, q_len, q_len)
        query_segments, key_segments = document_segment_ids(mask_info, pairwise)
        visible = None
        if pairwise is not None:
            visible = pairwise & (positions[:, None, :] <= positions[:, :, None])
            visible = visible & (query_segments[:, :, None] == key_segments[:, None, :])
            visible = visible & (query_segments[:, :, None] >= 0) & (key_segments[:, None, :] >= 0)
        return self.indexer.distillation_loss(
            hidden_states,
            q_resid,
            query_states,
            key_states,
            visible,
            query_segments,
            key_segments,
            scaling=self.attention_performer.softmax_scale,
            sinks=self._softmax_aux(),
            position_ids=position_ids,
            frequencies=frequencies,
            q_positions=positions,
            key_positions=positions,
        )

    @staticmethod
    def _restore_token_order(projected: Array, token_order: dict | None) -> Array:
        """Token order of the projected output when the sparse attention used a balanced expert-parallel split.

        The output projection is row-independent, so it runs on the reordered tokens; the reorder is undone here,
        after the hidden-state constraint has gathered the tokens (a local take).

        Args:
            projected: ``[batch, seq, hidden]`` from :meth:`_project_output`.
            token_order: The holder the op filled (``{"shards": n}``), or ``None`` / empty when no reorder ran.

        Returns:
            ``projected`` in token order.
        """
        shards = (token_order or {}).get("shards")
        return projected if not shards else restore_ep_split_token_order(projected, int(shards))

    def _project_output(self, attn_output: Array, token_split: PartitionSpec | None = None) -> Array:
        """Output projection between the hidden-state sharding constraints.

        Args:
            attn_output: Merged heads ``[batch, seq, heads * v_head_dim]``.
            token_split: Layout of the projection's input from :meth:`_serving_token_split_spec`: the hidden-state
                layout with the tokens also split over the expert-parallel axis. The projection then runs on each
                shard's tokens only and the hidden-state constraint after it gathers the projected output.
                ``None`` constrains the input to the hidden-state layout.

        Returns:
            The projected output ``[batch, seq, hidden]``.
        """
        if token_split is None:
            attn_output = self.shard_attention_prod(attn_output, pre_projection=True)
        else:
            attn_output = with_sharding_constraint(attn_output, token_split, mesh=self.config.mesh)
        attn_output = checkpoint_name(self.output_projection(attn_output), name="attn_output")
        return self.shard_attention_prod(attn_output)

    def _serving_token_split_spec(self, attn_output: Array) -> PartitionSpec | None:
        """Layout keeping a serving step's attention output split over the expert-parallel axis through ``o_proj``.

        The expert-parallel axis only replicates attention. With ``dsa_serving_ep_split`` the sparse attention already
        returns its output token-sharded over it; constraining that output to the hidden-state layout before the output
        projection all-gathered every token's heads and ran the projection (and, for W8A8 projections, its int32
        reductions) for all tokens on every shard. Kept split, each shard projects its own tokens and only the
        ``[tokens, hidden]`` output is gathered by the constraint after the projection. A replicated attention output
        is sliced locally, so the projection still runs on ``1 / ep`` of the tokens.

        Applies to MLA ragged-pages (serving) calls outside eSurge's decode layout (``decode_mode_specs``), unless
        ``dsa_serving_ep_split`` is ``False``, on an expert-parallel axis of more than one device that the hidden-state
        layout does not use, without data-parallel KV pages, and when the axes divide the token count.

        Args:
            attn_output: Merged heads ``[batch, seq, heads * v_head_dim]``.

        Returns:
            The hidden-state spec with the expert-parallel axes added to the token entry, or ``None``.
        """
        if getattr(self.config, "dsa_serving_ep_split", None) is False or inference_mode_forces_decode():
            return None
        mesh = getattr(self.config, "mesh", None)
        resolver = getattr(self.config, "runtime_sharding_resolver", None)
        partition_axis = getattr(self.config, "partition_axis", None)
        if mesh is None or resolver is None or partition_axis is None or getattr(mesh, "is_mpmd", False):
            return None
        if attn_output.ndim != 3 or mesh_axis_size(mesh, resolve_attention_data_parallel_axis(partition_axis)) > 1:
            return None
        names = normalize_axis_names(getattr(partition_axis, "expert_parallel_axis", None))
        names = tuple(name for name in names if mesh_axis_size(mesh, name) > 1)
        if not names:
            return None
        spec = tuple(resolver.resolve(dynamic_axes=common_types.HiddenStateSharding, shape=tuple(attn_output.shape)))
        spec = spec + (None,) * (3 - len(spec))
        if {axis for entry in spec for axis in normalize_axis_names(entry)}.intersection(names):
            return None
        tokens = (*normalize_axis_names(spec[1]), *names)
        if int(attn_output.shape[1]) % mesh_axis_size(mesh, tokens):
            return None
        return PartitionSpec(spec[0], tokens[0] if len(tokens) == 1 else tokens, spec[2])

    def _resolved_pool_kernel(self) -> str:
        """``dsa_pool_kernel`` with ``None`` resolved for this layer (see :func:`resolve_dsa_pool_kernel`)."""
        return resolve_dsa_pool_kernel(
            self.config.dsa_pool_kernel,
            self.indexer.config.kpool_size,
            latent_dim=self.kv_lora_rank,
            latent_dtype=self.attention_performer.metadata.runtime_dtype,
        )

    def _pool_takes_packed_documents(self, mask_info: MaskInfo) -> bool:
        """Packed documents run on the pool path when they come as explicit segment ids and the gather kernel runs.

        The documents are laid out on a pool-aligned key grid (:func:`segment_pool_layout`) that is longer than the
        sequence; the gather kernel reads any key grid length, the bitmap kernel assumes keys == queries. Segment ids
        derived from an arbitrary pairwise mask are not taken: the pairwise structure need not be block-diagonal.
        """
        if getattr(mask_info, "_q_segment_ids", None) is None:
            return False
        if getattr(mask_info, "_kv_segment_ids", None) is not None and (
            mask_info._kv_segment_ids.shape != mask_info._q_segment_ids.shape
        ):
            return False
        return self._resolved_pool_kernel() == "gather"

    def _use_dsa_pool_training(
        self,
        *,
        cache_view,
        mask_info: MaskInfo,
        shared_indexer: bool,
        aux_active: bool,
        output_attentions: bool,
        return_topk_indices: bool,
        mode,
    ) -> bool:
        """Whether this forward takes the ``dsa_pool_training`` path (chunked pool selection + pool kernel).

        Returns ``False`` with a one-time warning naming the reasons when the flag is on but the layer or the call
        needs what only the dense path provides. The pool path handles any per-row padding; packed documents and custom
        pairwise masks look like padding as traced values, so they are recognised from the static
        ``MaskInfo.padding_only`` promise.
        """
        if not self.config.dsa_pool_training:
            return False
        if not self.indexer.supports_pool_training or self.qk_rope_head_dim > 0:
            logger.warning_once(
                "%s: dsa_pool_training needs a pooled indexer and attention without rotary components "
                "(this layer has a %s and qk_rope_head_dim=%s); its DSA layers keep the dense / sparse-selected path.",
                type(self).__name__,
                type(self.indexer).__name__,
                self.qk_rope_head_dim,
            )
            return False
        reasons = []
        if cache_view is not None:
            reasons.append("a cache is attached")
        if not mask_info.padding_only and not self._pool_takes_packed_documents(mask_info):
            reasons.append(
                "the mask carries packed documents without explicit segment ids, or a custom pairwise mask, or "
                "the bitmap pool kernel is selected (packed documents need explicit segment ids and the gather kernel)"
            )
        if shared_indexer:
            reasons.append("the layer reuses a shared indexer selection")
        if aux_active:
            reasons.append("indexer_aux_loss_coef > 0")
        if output_attentions:
            reasons.append("output_attentions is requested")
        if return_topk_indices:
            reasons.append("a later shared indexer needs this layer's top-k indices")
        if self.sliding_window is not None:
            reasons.append("a sliding window is set")
        if self._softmax_aux() is not None:
            reasons.append("softmax sinks are set")
        deterministic = self.attention_performer.deterministic
        if deterministic is None:
            deterministic = mode != common_types.MODE_TRAIN or not self.attention_performer.training
        if not deterministic and self.attention_performer.dropout_prob > 0.0:
            reasons.append("attention dropout is active")
        if reasons:
            logger.warning_once(
                "%s: dsa_pool_training is enabled but layer %s uses the dense DSA path because %s.",
                type(self).__name__,
                self.layer_idx,
                "; ".join(reasons),
            )
            return False
        return True

    def _pool_training_output(self, attn_output: Array) -> SparseAttentionLayerOutput:
        """Wrap the pool path's merged heads ``[batch, seq, heads * v_head_dim]`` after the output projection."""
        return SparseAttentionLayerOutput(
            attention_output=self._project_output(attn_output),
            attention_weight=None,
            cache_view=None,
            indexer_aux_loss=None,
        )

    def _forward_dsa_pool_training(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        query_states: Array,
        compressed_kv: Array,
        q_mask: Array | None,
        segments: Array | None = None,
    ) -> SparseAttentionLayerOutput:
        """No-cache DSA forward without ``O(seq^2)`` tensors.

        The indexer selects pools query-chunk by query-chunk (``select_pools_chunked``); attention runs in the
        weight-absorbed MLA form (``q_nope @ W_k`` against the shared ``kv_lora_rank`` latent, ``K == V``) through the
        pool-bitmap ``dsa_pool_sparse_attention`` operation, and the latent output is mapped back with ``W_v``. Pools
        group consecutive valid tokens as in the dense path: the latent is read in each row's valid-first order
        (:func:`~easydel.layers.indexer.compact_valid_layout`), the order the selection indexes, while queries stay in
        place. A selected key's compact position never exceeds its query's compact rank, which never exceeds the
        query's physical slot, so the kernel's physical causal cut keeps every selected key. Numerically the same
        attention as the dense top-k-mask path for unpacked rows with any per-row padding.
        ``dsa_pool_kernel="gather"`` delegates to :meth:`_forward_dsa_pool_gather`.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Normed low-rank query residual ``[batch, seq, q_lora_rank]``.
            query_states: Per-head NoPE queries ``[batch, seq, heads, qk_nope_head_dim]``.
            compressed_kv: Normed KV latent ``[batch, seq, kv_lora_rank]``.
            q_mask: Token validity ``[batch, seq]`` or ``None``.

        Returns:
            :class:`SparseAttentionLayerOutput` with the projected attention output.

        Raises:
            ValueError: If the bitmap kernel cannot take the indexer's tail keys
                (:func:`~easydel.layers.indexer.pool_bitmap_tail_error`).
        """
        kpool = self.indexer.config.kpool_size
        if self._resolved_pool_kernel() == "gather":
            return self._forward_dsa_pool_gather(
                hidden_states, q_resid, query_states, compressed_kv, q_mask, segments=segments
            )
        if segments is not None:
            raise ValueError("packed documents on the DSA pool path need dsa_pool_kernel='gather'.")
        tail_error = pool_bitmap_tail_error(kpool, self.indexer.config.select_tail)
        if tail_error is not None:
            raise ValueError(tail_error)
        bsz, q_len, _ = hidden_states.shape
        cached_layout = _DSA_POOL_LAYOUT_CACHE.get()
        if (
            q_mask is not None
            and cached_layout is not None
            and cached_layout[0] == "compact"
            and cached_layout[1] == (bsz, q_len)
        ):
            layout = cached_layout[3]
        else:
            layout = None if q_mask is None else compact_valid_layout(q_mask)
        pool_mask, tails = self.indexer.select_pools_chunked(
            hidden_states,
            q_resid,
            q_mask,
            query_chunk_size=int(self.config.dsa_pool_query_chunk),
            packed=True,
            layout=layout,
        )
        w_k, w_v = self._split_kv_b(self.mla_kv_b_proj.weight.value)
        compute_dtype = self._attention_dtype
        q_absorbed = jnp.einsum(
            "bsnd,knd->bnsk",
            query_states.astype(compute_dtype),
            w_k.astype(compute_dtype),
            preferred_element_type=jnp.float32,
        ).astype(compute_dtype)
        latent = compressed_kv.astype(compute_dtype)
        if layout is not None:
            latent = layout.gather(latent)
        meta = self.attention_performer.metadata
        pool_op = resolve_operation(
            "dsa_pool_sparse_attention",
            self.config,
            runtime_dtype=meta.runtime_dtype,
            runtime_softmax_dtype=meta.runtime_softmax_dtype,
        )
        out_latent = pool_op(
            q_absorbed,
            latent,
            pool_mask,
            tails,
            None,
            kpool=kpool,
            softmax_scale=self.attention_performer.softmax_scale,
        ).attention_outputs
        attn = jnp.einsum(
            "bnsk,knd->bsnd",
            out_latent.astype(compute_dtype),
            w_v.astype(compute_dtype),
            preferred_element_type=jnp.float32,
        )
        return self._pool_training_output(attn.astype(hidden_states.dtype).reshape(bsz, q_len, -1))

    def _forward_dsa_pool_gather(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        query_states: Array,
        compressed_kv: Array,
        q_mask: Array | None,
        segments: Array | None = None,
    ) -> SparseAttentionLayerOutput:
        """``dsa_pool_kernel="gather"`` variant of :meth:`_forward_dsa_pool_training`.

        The indexer returns the selected pool ids directly (no mask) and attention runs through the per-query
        ``dsa_gather_attention`` operation: every query DMA-gathers exactly its ``index_topk // kpool`` pools plus its
        own incomplete pool, so the cost does not depend on how spread the selection is. On a TPU mesh the call splits
        the query sequence over the tensor-parallel axes (all heads local); the split is applied to the
        ``qk_nope_head_dim``-wide queries before the weight absorption (narrower than the absorbed
        ``kv_lora_rank``-wide queries) and undone on the ``v_head_dim``-wide output before the output projection. As in
        the bitmap variant the latent is read in each row's valid-first order and every query's compact rank is its
        position.

        Args:
            hidden_states: Layer input ``[batch, seq, hidden]``.
            q_resid: Normed low-rank query residual ``[batch, seq, q_lora_rank]``.
            query_states: Per-head NoPE queries ``[batch, seq, heads, qk_nope_head_dim]``.
            compressed_kv: Normed KV latent ``[batch, seq, kv_lora_rank]``.
            q_mask: Token validity ``[batch, seq]`` or ``None``.

        Returns:
            :class:`SparseAttentionLayerOutput` with the projected attention output.
        """
        bsz, q_len, _ = hidden_states.shape
        weight = self.mla_kv_b_proj.weight.value
        heads = weight.shape[1] // (self.qk_nope_head_dim + self.v_head_dim)
        meta = self.attention_performer.metadata
        op = resolve_operation(
            "dsa_gather_attention",
            self.config,
            runtime_dtype=meta.runtime_dtype,
            runtime_softmax_dtype=meta.runtime_softmax_dtype,
        )
        layout = op.layout(batch=bsz, seq=q_len, num_heads=heads)
        split = layout is not None and bool(layout.seq)
        # Split the indexer's per-chunk score rows like the attention's queries; the activation layout replicates
        # them over the tensor axes, so every tensor-parallel device would repeat the whole selection.
        row_split = ScoreRowSplit(mesh=layout.mesh, rows=layout.query_row_entries) if split else None
        kpool = self.indexer.config.kpool_size
        seg_layout = None
        key_layout = None
        cached_layout = _DSA_POOL_LAYOUT_CACHE.get()
        if segments is not None:
            # Packed documents: every document starts a pool on the key grid, so neither a selected pool nor the tail
            # crosses a document boundary, and the indexer only offers a query pools of its own document.
            if (
                cached_layout is not None
                and cached_layout[0] == "segment"
                and cached_layout[1] == (int(segments.shape[0]), int(segments.shape[1]))
                and cached_layout[2] == int(kpool)
            ):
                seg_layout = cached_layout[3]
            else:
                seg_layout = segment_pool_layout(segments, kpool)
            key_layout = seg_layout
        elif q_mask is not None:
            if (
                cached_layout is not None
                and cached_layout[0] == "compact"
                and cached_layout[1] == (int(q_mask.shape[0]), int(q_mask.shape[1]))
            ):
                key_layout = cached_layout[3]
            else:
                key_layout = compact_valid_layout(q_mask)
        pool_ids, _ = self.indexer.select_pools_chunked(
            hidden_states,
            q_resid,
            None if seg_layout is not None else q_mask,
            query_chunk_size=int(self.config.dsa_pool_query_chunk),
            as_indices=True,
            row_split=row_split,
            layout=None if seg_layout is not None else key_layout,
            segment_layout=seg_layout,
        )
        if key_layout is None:
            positions = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        else:
            positions = key_layout.rank  # compact rank of each valid query, -1 for padding
        if split:
            # The kv_b kernel is small, so every shard holds it whole.
            query_states = layout.constrain(query_states, layout.query_spec)
            weight = layout.constrain(weight, PartitionSpec(None, None))
        w_k, w_v = self._split_kv_b(weight)
        compute_dtype = self._attention_dtype
        q_absorbed = jnp.einsum(
            "bsnd,knd->bsnk",
            query_states.astype(compute_dtype),
            w_k.astype(compute_dtype),
            preferred_element_type=jnp.float32,
        ).astype(compute_dtype)
        if split:
            q_absorbed = layout.constrain(q_absorbed, layout.query_spec)
        latent = compressed_kv.astype(compute_dtype)
        if key_layout is not None:
            latent = key_layout.gather(latent)
        out_latent = op(
            q_absorbed,
            latent,
            pool_ids,
            positions,
            kpool=kpool,
            softmax_scale=self.attention_performer.softmax_scale,
            include_tail=bool(self.indexer.config.select_tail) and kpool > 1,
        ).attention_outputs
        attn = jnp.einsum(
            "bsnk,knd->bsnd",
            out_latent.astype(compute_dtype),
            w_v.astype(compute_dtype),
            preferred_element_type=jnp.float32,
        ).astype(hidden_states.dtype)
        if split:
            # Pin the projection output to the query-sequence split before returning to the head-parallel
            # layout so the value contraction runs locally and the all-to-all carries the narrower
            # ``v_head_dim`` result rather than the ``kv_lora_rank``-wide latent.
            attn = layout.constrain(attn, layout.query_spec)
            attn = layout.constrain(attn, layout.head_parallel_spec)
        return self._pool_training_output(attn.reshape(bsz, q_len, -1))

    def forward_mla(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | ParallelHybridCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len rope_dim"] | None = None,
        alibi: Array | None = None,
        previous_topk_indices: Array | None = None,
        return_topk_indices: bool = False,
    ) -> SparseAttentionLayerOutput | tuple[SparseAttentionLayerOutput, Array | None]:
        """Run MLA attention restricted to the indexer's selection.

        Args:
            hidden_states: Layer input ``[batch, seq_len, hidden_size]``.
            mask_info: Attention mask metadata.
            position_ids: RoPE positions ``[batch, seq_len]``.
            mode: Runtime mode.
            cache_view: KV cache view, optionally wrapped in a :class:`ParallelHybridCacheView`.
            cache_metadata: Cache metadata.
            output_attentions: Return the attention weights (dense paths only).
            frequencies: MLA RoPE table; unused when ``qk_rope_head_dim == 0``.
            alibi: Unused.
            previous_topk_indices: The preceding full layer's selection, required by shared-indexer layers.
            return_topk_indices: Also return this layer's selection (``None`` when the layer attends densely).

        Returns:
            :class:`SparseAttentionLayerOutput`, or ``(output, topk_indices)`` with ``return_topk_indices``.

        Raises:
            ValueError: If a shared-indexer layer gets no ``previous_topk_indices``.
        """
        del alibi
        bsz, q_len, _ = hidden_states.shape
        hybrid = isinstance(cache_view, ParallelHybridCacheView)
        attention_view = cache_view.transformer if hybrid else cache_view
        ragged = isinstance(attention_view, MLARaggedPagesCacheView)

        q_resid, q_nope, q_pe, compressed_kv, k_pe = self._project_mla_inputs(hidden_states)
        table = None if frequencies is None else getattr(frequencies, "value", frequencies)
        if table is not None and self.qk_rope_head_dim > 0:
            q_pe, k_pe = apply_mla_rope(
                q_pe, k_pe, table, position_ids, interleave=bool(getattr(self.config, "rope_interleave", False))
            )
        q_nope, q_pe = self._postprocess_mla_queries(q_nope, q_pe, position_ids)

        if not ragged:
            mask_info = MaskInfo.dynamic_init(
                mask_info=mask_info, input_ids=None, inputs_embeds=hidden_states, attention_mask=None
            )
        causal_for_kernel = self.causal and not (mask_info is not None and getattr(mask_info, "_causal_baked", False))
        sliding_window_for_kernel = (
            None if (mask_info is not None and mask_info.sliding_window_baked_in) else self.sliding_window
        )

        shared = self.uses_shared_indexer
        aux_coef = float(getattr(self.config, "indexer_aux_loss_coef", 0.0) or 0.0)
        aux_active = cache_view is None and not shared and aux_coef > 0.0
        if self._use_dsa_pool_training(
            cache_view=cache_view,
            mask_info=mask_info,
            shared_indexer=shared,
            aux_active=aux_active,
            output_attentions=output_attentions,
            return_topk_indices=return_topk_indices,
            mode=mode,
        ):
            segments = None
            if not mask_info.padding_only:
                segments = mask_info._q_segment_ids
                if segments.ndim == 3:
                    segments = segments[:, 0]
                segments = segments[:, :q_len].astype(jnp.int32)
            return self._forward_dsa_pool_training(
                hidden_states,
                q_resid,
                q_nope.transpose(0, 2, 1, 3),
                compressed_kv,
                mask_info.q_attention_mask[:, :q_len].astype(jnp.bool_),
                segments=segments,
            )

        if attention_view is None:
            source = "uncached"
        elif isinstance(attention_view, TransformerCacheView):
            source = "cached"
        elif self._is_vacuous_paged_selection(attention_view, cache_metadata, return_topk_indices=return_topk_indices):
            source = "vacuous_dense"
        elif self._has_paged_indexer(attention_view, cache_metadata):
            source = "paged"
        else:
            source = None
            logger.warning_once(
                "%s: the %s cache (or its metadata) carries no indexer state, so DSA layers attend densely; this "
                "diverges from the reference once the context exceeds index_topk=%s tokens.",
                type(self).__name__,
                type(attention_view).__name__,
                self.index_topk,
            )
        selection = None
        runtime_dense_paged = False
        if source not in (None, "vacuous_dense") and shared:
            selection = self._shared_selection(previous_topk_indices)
        elif source == "uncached":
            selection = self.indexer.select_uncached(
                jax.lax.stop_gradient(hidden_states) if aux_active else hidden_states,
                jax.lax.stop_gradient(q_resid) if aux_active and q_resid is not None else q_resid,
                position_ids,
                table,
                mask_info,
            )
        elif source == "cached":
            selection, attention_view = self.indexer.select_with_cache(
                hidden_states,
                q_resid,
                position_ids,
                table,
                attention_view,
                mask_info,
                cache_metadata,
                causal=self.causal,
                mode=mode,
                runtime_sharding_resolver=self.config.runtime_sharding_resolver,
            )
        elif source == "paged":
            runtime_dense_paged = self._can_use_runtime_dense_paged_mla(
                attention_view,
                cache_metadata,
                total_tokens=bsz * q_len,
                return_topk_indices=return_topk_indices,
                output_attentions=output_attentions,
            )
            if runtime_dense_paged:
                # Always update indexer pages unconditionally so historical keys/pools
                # stay 100% populated the exact step any sequence grows past index_topk.
                attention_view = self.indexer.update_pages(hidden_states, table, attention_view, cache_metadata)
            else:
                selected, attention_view = self.indexer.select_with_pages(
                    hidden_states, q_resid, table, attention_view, cache_metadata
                )
                selection = IndexerSelection(selected)
        if source in ("cached", "paged") and not shared:
            cache_view = cache_view.replace(transformer=attention_view) if hybrid else attention_view

        indexer_aux_loss = None
        mla_kwargs: dict[str, tp.Any] = {}
        w_v = None
        if ragged:
            # The ragged-pages MLA kernel takes the weight-absorbed form (``q_nope @ W_k`` against the latent); the
            # cache stores the latent plus the rotary key component, padded to the cache's rotary width.
            w_k, w_v = self._split_kv_b(self.mla_kv_b_proj.weight.value)
            absorb_dtype = q_nope.dtype if jnp.dtype(q_nope.dtype).itemsize >= 2 else jnp.float32
            query_states = jnp.einsum(
                "bhsd,khd->bshk",
                q_nope.astype(absorb_dtype),
                w_k.astype(absorb_dtype),
                precision=self.precision,
                preferred_element_type=jnp.float32,
            ).astype(q_nope.dtype)
            pad = self._mla_cache_rope_width() - self.qk_rope_head_dim
            queries_pe = q_pe.transpose(0, 2, 1, 3)
            keys_pe = k_pe[:, 0]
            if pad:
                queries_pe = jnp.pad(queries_pe, ((0, 0), (0, 0), (0, 0), (0, pad)))
                keys_pe = jnp.pad(keys_pe, ((0, 0), (0, 0), (0, pad)))
            key_states = value_states = jnp.concatenate([compressed_kv[:, :, None, :], keys_pe[:, :, None, :]], -1)
            mla_kwargs = {
                "queries_nope": query_states,
                "queries_pe": queries_pe,
                "keys_values": compressed_kv,
                "keys_pe": keys_pe,
                "softmax_scale": self.attention_performer.softmax_scale,
            }
        else:
            kv = (
                self.mla_kv_b_proj(compressed_kv)
                .reshape(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
                .transpose(0, 2, 1, 3)
            )
            k_nope = kv[..., : self.qk_nope_head_dim]
            rope_keys = jnp.broadcast_to(k_pe, (*k_nope.shape[:3], self.qk_rope_head_dim))
            query_states = _with_rope(q_nope, q_pe).transpose(0, 2, 1, 3)
            key_states = _with_rope(k_nope, rope_keys).transpose(0, 2, 1, 3)
            value_states = kv[..., self.qk_nope_head_dim :].transpose(0, 2, 1, 3)
            if aux_active:
                indexer_aux_loss = self._indexer_distillation_loss(
                    hidden_states, q_resid, query_states, key_states, mask_info, position_ids, table
                )

        (
            key_states,
            value_states,
            mask_info,
            init_attention_bias,
            cache_view,
            cache_metadata,
        ) = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
            causal=self.causal,
        )

        combined_mask = None
        token_order = None
        if selection is not None and ragged:
            mla_kwargs["sparse_selected"] = selection.indices.reshape(bsz * q_len, -1)
            mla_kwargs["sparse_chunk_size"] = self.indexer.selection_chunk_size
            # Serving only (an MLA ragged-pages view): the op resolves ``dsa_serving_ep_split`` (``None`` = automatic,
            # ``True`` = on, ``False`` = off) against its mesh and cache layout, and where it applies splits the
            # sparse attention's query tokens over the expert-parallel axis (``resolve_dsa_serving_ep_split``).
            mla_kwargs["sparse_ep_split"] = getattr(self.config, "dsa_serving_ep_split", None)
            from easydel.utils.inference_mode import is_inference_mode  # lazy: utils imports layers

            if getattr(self.config, "dsa_serving_ep_balance", False) and is_inference_mode():
                # Opt-in (dsa_serving_ep_balance, approximate): the expert-parallel split gives each shard an early and a late token window; the op records
                # its token order here and the projected output is put back in token order below.
                token_order = {}
                mla_kwargs["sparse_token_order"] = token_order
        elif selection is not None:
            kv_len = key_states.shape[1]
            topk_mask = selection.to_mask(kv_len)
            attention_mask = pairwise_attention_mask_from_mask_info(mask_info, q_len, kv_len)
            combined_mask = topk_mask if attention_mask is None else attention_mask & topk_mask
            # The selection already applies absolute-position causality, also when reused by a shared layer. An
            # absolute history mask need not carry the cache's baked-causal flag; a second, chunk-relative triangle
            # would hide live historical keys in continuation blocks.
            mask_info = mask_info.replace(
                attention_mask=combined_mask[:, None, :, :],
                causal_mask_baked_in=mask_info.causal_mask_baked_in or self.causal,
            )
            causal_for_kernel = False

        # The sparse training operation has no dropout/RNG contract; match the dispatcher's training state.
        deterministic = self.attention_performer.deterministic
        if deterministic is None:
            deterministic = mode != common_types.MODE_TRAIN or not self.attention_performer.training
        attention_dropout_active = not deterministic and self.attention_performer.dropout_prob > 0.0
        topk_indices = None if selection is None else selection.indices
        if (
            combined_mask is not None
            and not attention_dropout_active
            and use_sparse_training_attention(
                topk_indices=topk_indices,
                cache_view=cache_view,
                mask_info=mask_info,
                output_attentions=output_attentions,
                sliding_window=sliding_window_for_kernel,
                softmax_aux=self.get_softmax_aux(),
                sparse_training=self.config.dsa_sparse_training,
                seq_len=q_len,
            )
        ):
            # Same per-head q/k/v and selection mask as the dense path, through a tile-skipping flash kernel instead
            # of materialized [B, H, S, S] masked scores.
            attn_heads = sparse_selected_training_attention(
                query=query_states,
                key=key_states,
                value=value_states,
                selection_mask=combined_mask,
                mask_info=None,
                softmax_scale=self.attention_performer.softmax_scale,
                causal=bool(causal_for_kernel),
                dtype=self._attention_dtype,
                metadata=self.attention_performer.metadata,
            )
            result = SparseAttentionLayerOutput(
                attention_output=self._project_output(attn_heads.astype(hidden_states.dtype).reshape(bsz, q_len, -1)),
                attention_weight=None,
                cache_view=cache_view,
                indexer_aux_loss=indexer_aux_loss,
            )
            return (result, topk_indices) if return_topk_indices else result

        if runtime_dense_paged:
            from easydel.operations.kernels.multi_latent_ragged_page_attention import (
                _resolve_distribution,
                write_mla_ragged_kv_pages,
            )

            kv_lens = jnp.asarray(cache_metadata.context_lens, jnp.int32)
            qsl = jnp.asarray(cache_metadata.query_start_loc, jnp.int32)
            num_live = jnp.asarray(_resolve_distribution(cache_metadata)[..., 2], jnp.int32)
            max_num_seqs = int(kv_lens.shape[0])
            total_tokens = int(bsz * q_len)
            branch_attn_view = cache_view.transformer if hybrid else cache_view
            # Write the current step's KV tokens ONCE strictly before jax.lax.switch /
            # jax.lax.cond so XLA donates kv_pages in place with zero full-cache copy,
            # and every switch branch stays strictly read-only on kv_pages (returning
            # only latent_out, never kv_pages).
            kv_pages_updated = write_mla_ragged_kv_pages(
                keys_values=mla_kwargs["keys_values"],
                keys_pe=mla_kwargs["keys_pe"],
                cache_view=branch_attn_view,
                cache_metadata=cache_metadata,
                mesh=self.attention_performer.metadata.mesh,
                runtime_sharding_resolver=self.attention_performer.metadata.runtime_sharding_resolver,
            )
            # Rebind immediately so no branch closure can ever capture the pre-scatter
            # kv_pages buffer (preserving guaranteed XLA in-place donation).
            branch_attn_view = branch_attn_view.replace(kv_pages=kv_pages_updated)
            cache_view = cache_view.replace(transformer=branch_attn_view) if hybrid else branch_attn_view

            def _run_ragged_mla_readonly(
                kv_pages_b: Array,
                extra_mla_kwargs: dict[str, tp.Any],
                *,
                q_states: Array = query_states,
                k_states: Array = key_states,
                v_states: Array = value_states,
                meta_b=cache_metadata,
                mla_kw: dict[str, tp.Any] = mla_kwargs,
                init_bias_b=init_attention_bias,
                mask_info_b=mask_info,
                n_toks: int = total_tokens,
            ) -> Array:
                view_b = branch_attn_view.replace(kv_pages=kv_pages_b)
                wrapped_view_b = cache_view.replace(transformer=view_b) if hybrid else view_b
                branch_attentions = self.attention_performer.forward(
                    query_states=q_states,
                    key_states=k_states,
                    value_states=v_states,
                    mode=mode,
                    bias=None,
                    cache_metadata=meta_b,
                    cache_view=wrapped_view_b,
                    init_bias=init_bias_b,
                    mask_info=mask_info_b,
                    causal=causal_for_kernel,
                    sliding_window=sliding_window_for_kernel,
                    softmax_aux=self._softmax_aux(),
                    output_attentions=False,
                    write_kv_cache=False,
                    **mla_kw,
                    **extra_mla_kwargs,
                )
                return branch_attentions.attention_outputs.reshape(n_toks, w_v.shape[1], self.kv_lora_rank).astype(
                    query_states.dtype
                )

            def _dense_branch(operand):
                kv_pages_b, _hidden_b, _q_resid_b = operand
                return _run_ragged_mla_readonly(kv_pages_b, {})

            def _sparse_branch(operand):
                kv_pages_b, hidden_b, q_resid_b = operand
                selected_b = self.indexer.score_and_select_from_pages(
                    hidden_b, q_resid_b, table, branch_attn_view, cache_metadata
                )
                sparse_extra = {
                    "sparse_selected": selected_b.reshape(total_tokens, -1),
                    "sparse_chunk_size": self.indexer.selection_chunk_size,
                    "sparse_ep_split": getattr(self.config, "dsa_serving_ep_split", None),
                }
                return _run_ragged_mla_readonly(kv_pages_b, sparse_extra)

            can_split_decode_prefix = (
                total_tokens > max_num_seqs and max_num_seqs > 0 and hasattr(cache_metadata, "replace")
            )
            if can_split_decode_prefix:
                prefix_cap = max_num_seqs
                branch_idx, num_prefix_seqs, prefix_tok_end = self._classify_runtime_paged_dsa_branch(
                    kv_lens,
                    qsl,
                    num_live,
                    index_topk=int(self.index_topk),
                    prefix_cap=prefix_cap,
                )

                def _mixed_prefix_branch(operand):
                    kv_pages_b, hidden_b, q_resid_b = operand
                    # 1) Read-only full-batch dense MLA: runs Q-blocked 2-stage pipelined
                    #    FlashMLA for all in-budget prefill tokens over pre-written kv_pages_b.
                    dense_latent = _run_ragged_mla_readonly(kv_pages_b, {})

                    # 2) Run indexer scoring + read-only sparse MLA ONLY on the [:prefix_cap]
                    #    decode prefix (<= max_num_seqs tokens instead of total_tokens).
                    prefix_qsl = jnp.where(
                        jnp.arange(max_num_seqs + 1, dtype=jnp.int32) <= num_prefix_seqs,
                        qsl,
                        prefix_tok_end,
                    )
                    prefix_dist = jnp.stack([num_prefix_seqs, num_prefix_seqs, num_prefix_seqs]).astype(jnp.int32)
                    prefix_meta_updates: dict[str, tp.Any] = {
                        "query_start_loc": prefix_qsl,
                        "request_distribution": prefix_dist,
                    }
                    orig_num_seqs = getattr(cache_metadata, "num_seqs", None)
                    if orig_num_seqs is not None:
                        prefix_meta_updates["num_seqs"] = jnp.broadcast_to(
                            num_prefix_seqs, jnp.asarray(orig_num_seqs, jnp.int32).shape
                        )
                    if getattr(cache_metadata, "position_ids", None) is not None:
                        prefix_meta_updates["position_ids"] = cache_metadata.position_ids[:prefix_cap]
                    if getattr(cache_metadata, "num_kv_update_slices", None) is not None:
                        prefix_meta_updates["num_kv_update_slices"] = jnp.zeros_like(cache_metadata.num_kv_update_slices)
                    prefix_meta = cache_metadata.replace(**prefix_meta_updates)

                    hidden_prefix = hidden_b.reshape(1, total_tokens, -1)[:, :prefix_cap]
                    q_resid_prefix = (
                        None if q_resid_b is None else q_resid_b.reshape(1, total_tokens, -1)[:, :prefix_cap]
                    )
                    selected_prefix = self.indexer.score_and_select_from_pages(
                        hidden_prefix, q_resid_prefix, table, branch_attn_view, prefix_meta
                    )

                    q_states_prefix = query_states.reshape(1, total_tokens, *query_states.shape[2:])[:, :prefix_cap]
                    k_states_prefix = key_states.reshape(1, total_tokens, *key_states.shape[2:])[:, :prefix_cap]
                    v_states_prefix = value_states.reshape(1, total_tokens, *value_states.shape[2:])[:, :prefix_cap]
                    prefix_mla_kwargs = {
                        "queries_nope": mla_kwargs["queries_nope"].reshape(
                            1, total_tokens, *mla_kwargs["queries_nope"].shape[2:]
                        )[:, :prefix_cap],
                        "queries_pe": mla_kwargs["queries_pe"].reshape(
                            1, total_tokens, *mla_kwargs["queries_pe"].shape[2:]
                        )[:, :prefix_cap],
                        "keys_values": mla_kwargs["keys_values"].reshape(
                            1, total_tokens, *mla_kwargs["keys_values"].shape[2:]
                        )[:, :prefix_cap],
                        "keys_pe": mla_kwargs["keys_pe"].reshape(1, total_tokens, *mla_kwargs["keys_pe"].shape[2:])[
                            :, :prefix_cap
                        ],
                        "softmax_scale": mla_kwargs["softmax_scale"],
                    }
                    sparse_prefix_extra = {
                        "sparse_selected": selected_prefix.reshape(prefix_cap, -1),
                        "sparse_chunk_size": self.indexer.selection_chunk_size,
                        "sparse_ep_split": getattr(self.config, "dsa_serving_ep_split", None),
                    }
                    sparse_prefix_latent = _run_ragged_mla_readonly(
                        kv_pages_b,
                        sparse_prefix_extra,
                        q_states=q_states_prefix,
                        k_states=k_states_prefix,
                        v_states=v_states_prefix,
                        meta_b=prefix_meta,
                        mla_kw=prefix_mla_kwargs,
                        init_bias_b=None,
                        mask_info_b=None,
                        n_toks=prefix_cap,
                    )
                    prefix_mask = (jnp.arange(prefix_cap, dtype=jnp.int32) < prefix_tok_end)[:, None, None]
                    merged_prefix = jnp.where(prefix_mask, sparse_prefix_latent, dense_latent[:prefix_cap])
                    # Concatenate instead of dynamic-update-slice (.at[:prefix_cap].set): XLA's
                    # DynamicSliceFusion rejects a DUS targeting an in-place aliased TVM-FFI output.
                    return jnp.concatenate([merged_prefix, dense_latent[prefix_cap:]], axis=0)

                latent_out = jax.lax.switch(
                    branch_idx,
                    (_dense_branch, _mixed_prefix_branch, _sparse_branch),
                    (kv_pages_updated, hidden_states, q_resid),
                )
            else:
                all_within_budget = jnp.all(
                    jnp.where(
                        jnp.arange(max_num_seqs, dtype=jnp.int32) < num_live,
                        kv_lens <= int(self.index_topk),
                        True,
                    )
                )
                latent_out = jax.lax.cond(
                    all_within_budget,
                    _dense_branch,
                    _sparse_branch,
                    (kv_pages_updated, hidden_states, q_resid),
                )
            absorb_v_dtype = latent_out.dtype if jnp.dtype(latent_out.dtype).itemsize >= 2 else jnp.float32
            attn_output = jnp.einsum(
                "thk,khv->thv",
                latent_out.astype(absorb_v_dtype),
                w_v.astype(absorb_v_dtype),
                precision=self.precision,
                preferred_element_type=jnp.float32,
            ).astype(latent_out.dtype)
            attn_output = attn_output.reshape(bsz, q_len, -1)
            result = SparseAttentionLayerOutput(
                attention_output=self._project_output(attn_output, self._serving_token_split_spec(attn_output)),
                attention_weight=None,
                cache_view=cache_view,
                indexer_aux_loss=indexer_aux_loss,
            )
            return result

        attentions = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=causal_for_kernel,
            sliding_window=sliding_window_for_kernel,
            softmax_aux=self._softmax_aux(),
            output_attentions=output_attentions,
            **mla_kwargs,
        )
        if attentions.cache_view is not None:
            cache_view = attentions.cache_view
        if ragged:
            # Native MLA kernels return [tokens, H, kv_lora_rank], the paged adapter [B, S, H, kv_lora_rank].
            latent_out = attentions.attention_outputs.reshape(bsz * q_len, w_v.shape[1], self.kv_lora_rank)
            absorb_v_dtype = latent_out.dtype if jnp.dtype(latent_out.dtype).itemsize >= 2 else jnp.float32
            attn_output = jnp.einsum(
                "thk,khv->thv",
                latent_out.astype(absorb_v_dtype),
                w_v.astype(absorb_v_dtype),
                precision=self.precision,
                preferred_element_type=jnp.float32,
            ).astype(latent_out.dtype)
            attn_output = attn_output.reshape(bsz, q_len, -1)
        else:
            attn_output = self._merge_heads(attentions.attention_outputs)

        result = SparseAttentionLayerOutput(
            attention_output=self._restore_token_order(
                self._project_output(attn_output, self._serving_token_split_spec(attn_output) if ragged else None),
                token_order,
            ),
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
            indexer_aux_loss=indexer_aux_loss,
        )
        return (result, topk_indices) if return_topk_indices else result
