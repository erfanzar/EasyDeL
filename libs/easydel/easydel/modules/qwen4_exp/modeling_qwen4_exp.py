# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Qwen4-Exp — hybrid GatedDeltaNet/QSA MoE with hyper-connections.

JAX port of the reference (``transformers.models.qwen4_exp``), composed from
shared EasyDeL layers rather than model-local reimplementations:

- GatedDeltaNet linear layers: :class:`Qwen3NextLinearAttention` in
  split-proj mode (the checkpoint stores ``in_proj_qkv`` / ``in_proj_z`` /
  ``in_proj_b`` / ``in_proj_a``), with the output-gate norm switched to
  ``output_gate_type`` (sigmoid here).
- Sparse full attention: :class:`Qwen3NextFullAttention` (fused q+gate
  projection, per-head QK norm, sigmoid output gate, partial interleaved
  mRoPE) plus the shared :class:`BlockTopKIndexer` for QSA token selection.
- MoE: fused-expert SwiGLU stack + softmax top-k router + sigmoid-gated
  shared expert.
- Hyper-connections: :class:`GatedResidual` (``layers/residual``). The
  model-level ``hyper_connection_mixer`` doubles as the final norm/collapse —
  the checkpoint carries no separate final norm.
- PLE: hashed n-gram embeddings (:class:`NGramEmbed`) injected on
  ``ple_layer_ids`` (1-indexed, linear-attention layers only).
- MTP: auxiliary one-layer hybrid head (``mtp.*``). HF ships these weights
  but ignores them; the head is reconstructed from the checkpoint shapes
  after the Qwen3.5 MTP pattern, for speculative-decoding use.

Cache: GDN layers ride the standard hybrid conv/recurrent state; QSA layers
additionally cache raw (unnormed, unroped) indexer keys, the mRoPE position
history and the visibility history; PLE layers carry a dilated conv state and
the trailing n-gram token context (:class:`Qwen4ExpQSAView` / :class:`Qwen4ExpLinearView`).
"""

from __future__ import annotations

import typing as tp
from functools import cached_property

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    HybridCacheConfig,
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheConfig,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.caching.qsa import (
    PagedQSACacheView,
    PLELinearCacheView,
    PLEOperationsLinearView,
    QSACacheView,
    QSAHybridCache,
    adapt_qsa_ple_operations_cache_views,
    attach_qsa_ple_operations_cache_configs,
    paged_qsa_token_map,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    DecoderLayerOutput,
    ModelOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    FusedExpertLayout,
    GatedResidual,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    expand_streams,
    inject_streams,
    moe_down_projection_reform_param,
)
from easydel.layers.compressed_window import packed_row_of_token
from easydel.layers.embeddings import PLELayer
from easydel.layers.indexer import (
    BlockTopKIndexer,
    BlockTopKLazyScores,
    BlockTopKSelection,
    block_sparse_attention,
    qsa_decode_gather_attention,
    qsa_gather_attention_constraints,
    qsa_indexer_bias,
    qsa_indexer_distillation_loss,
    qsa_indexer_select,
    qsa_indexer_select_block_sparse,
    qsa_paged_gather_attention,
    qsa_paged_indexer_select,
    qsa_prepare_cached_attention,
    qsa_write_v3_paged_kv,
    warn_unsupported_scoring_kernel,
)
from easydel.layers.linear_attention import (
    dilated_depthwise_causal_conv,
    dynamic_update_rows,
    packed_depthwise_causal_conv,
)
from easydel.layers.mlp import moe_gated_expert_forward
from easydel.layers.norms import lowfloats
from easydel.layers.rotary import compute_basic_frequencies
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseVisionLanguageModule,
    mrope_position_ids_from_mm_token_types,
)
from easydel.modules.qwen3_next.modeling_qwen3_next import (
    Qwen3NextFullAttention,
    Qwen3NextLinearAttention,
)
from easydel.modules.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VisionTransformerPretrainedModel,
    merge_multimodal_embeddings,
)

from .qwen4_exp_configuration import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig

logger = get_logger(__name__)

QWEN4_FULL = "qwen_sparse_attention"

# Backward-compatible module-level aliases for shared depthwise conv and row-update helpers.
_dynamic_update_rows = dynamic_update_rows
_dilated_depthwise_causal_conv = dilated_depthwise_causal_conv
_packed_depthwise_causal_conv = packed_depthwise_causal_conv


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------


class Qwen4ExpRMSNorm(RMSNorm):
    """Qwen4-Exp RMSNorm: zero-centred ``(1 + w)`` scale, fp32 reduction, optional grouping.

    Every norm in this family (hyper-connection norms, per-head Q/K norms,
    indexer layernorms, PLE norms, MTP fuser norms) is the reference
    ``Qwen4ExpTextRMSNorm``: the mean-square is computed in float32 (per
    ``group_size`` group when set) and the stored weight is zero-centred so
    init is the identity.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.bfloat16,
        group_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the norm; see :class:`easydel.layers.norms.RMSNorm`."""
        super().__init__(
            dim,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=group_size,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )


# ---------------------------------------------------------------------------
# Cache: QSA/PLE views and heterogeneous hybrid container (shared in caching/qsa).
# Backward-compatible module-level aliases preserve all existing imports/exports.
# ---------------------------------------------------------------------------

Qwen4ExpQSAView = QSACacheView
Qwen4ExpPagedQSAView = PagedQSACacheView
_paged_qsa_token_map = paged_qsa_token_map
Qwen4ExpLinearView = PLELinearCacheView
Qwen4ExpOperationsLinearView = PLEOperationsLinearView
Qwen4ExpCache = QSAHybridCache


# ---------------------------------------------------------------------------
# GatedDeltaNet (linear_attention layers)
# ---------------------------------------------------------------------------


class Qwen4ExpGatedDeltaNet(Qwen3NextLinearAttention):
    """Qwen4-Exp GatedDeltaNet: split projections + configurable output-gate activation.

    The released checkpoint stores separate ``in_proj_qkv`` / ``in_proj_z`` /
    ``in_proj_b`` / ``in_proj_a`` (plain contiguous ``[q | k | v]``, no
    per-head interleave) — exactly the shared module's
    ``linear_attention_separate_proj`` mode; the only delta is the
    output-gate norm activation (``output_gate_type``, sigmoid here).
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the GDN block for layer ``layer_idx``."""
        if not config.linear_attention_separate_proj:
            raise ValueError("Qwen4-Exp requires linear_attention_separate_proj=True.")
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            output_gate_activation=config.output_gate_type or config.hidden_act,
            state_dtype=jnp.dtype(config.mamba_ssm_dtype),
        )


# ---------------------------------------------------------------------------
# Sparse full attention (QSA)
# ---------------------------------------------------------------------------


@auto_pytree
class Qwen4ExpAttentionOutput(AttentionLayerOutput):
    """QSA attention output with an optional unscaled indexer KL."""

    indexer_aux_loss: Array | None = None


@auto_pytree
class Qwen4ExpDecoderOutput(DecoderLayerOutput):
    """Decoder output carrying the main layer's unscaled indexer KL."""

    indexer_aux_loss: Array | None = None


class Qwen4ExpAttention(Qwen3NextFullAttention):
    """Qwen4-Exp sparse full attention: sigmoid-gated attention + QSA indexer.

    The indexer scores mean-pooled key blocks and produces an additive
    per-query bias (0 for selected, -inf otherwise) that is passed to the
    attention kernel alongside the standard mask path — the cache/mask
    machinery is never modified, so this composes with paged/prefill/decode
    exactly like the dense parent. Raw indexer keys are cached (unnormed,
    unroped) alongside the KV cache so decode steps score the whole prefix.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the sparse full-attention layer for layer ``layer_idx``."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.indexer = (
            BlockTopKIndexer(
                hidden_size=config.hidden_size,
                index_n_heads=config.indexer_n_heads,
                index_kv_heads=config.indexer_kv_heads,
                index_head_dim=config.indexer_head_dim,
                indexer_budget=config.indexer_budget,
                indexer_compress_ratio=config.indexer_compress_ratio,
                eps=config.rms_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            if config.qsa_enabled
            else None
        )
        if self.indexer is not None:
            # Row-parallel TPU top-k resolves its layout from the model mesh.
            self.indexer.mesh_source = config
            warn_unsupported_scoring_kernel(config, "Qwen4-Exp block-top-k")

    def _paged_indexer_select(
        self,
        hidden_states: Array,
        position_ids: Array,
        cache_view: Qwen4ExpPagedQSAView,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    ) -> tuple[Array, Qwen4ExpPagedQSAView]:
        """Update physical-page QSA history and select logical token offsets."""
        return qsa_paged_indexer_select(
            self.indexer,
            self.rotary,
            hidden_states,
            position_ids,
            cache_view,
            cache_metadata,
        )

    def _indexer_select(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        cache_view: tp.Any | None,
    ) -> tuple[Array | None, Array | None, Array | None, tp.Any]:
        """Update QSA indexer state and select visible token indices."""
        return qsa_indexer_select(
            self.indexer,
            self.rotary,
            hidden_states,
            mask_info,
            position_ids,
            cache_view,
        )

    def _indexer_select_block_sparse(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
    ) -> BlockTopKSelection:
        """Select compact top-k blocks, STE scores, and tails without ``[B, H, Q, K]`` buffers."""
        return qsa_indexer_select_block_sparse(
            self.indexer,
            self.rotary,
            hidden_states,
            mask_info,
            position_ids,
        )

    def _indexer_bias(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        cache_view: tp.Any | None,
    ) -> tuple[Array | None, Array | None, tp.Any]:
        """Compute the additive QSA selection bias ``[B, num_heads, Q, K]``."""
        return qsa_indexer_bias(
            self.indexer,
            self.rotary,
            self.num_heads,
            hidden_states,
            mask_info,
            position_ids,
            cache_view,
        )

    def _indexer_distillation_loss(
        self,
        query_states: Array,
        key_states: Array,
        score_proxy: Array | BlockTopKLazyScores,
        mask_info: MaskInfo | None,
    ) -> Array:
        """Distil attention mass over the QSA indexer's complete candidate blocks."""
        return qsa_indexer_distillation_loss(
            self.indexer,
            query_states,
            key_states,
            score_proxy,
            mask_info,
            softmax_scale=self.attention_performer.softmax_scale,
            sinks=self._softmax_aux(),
            precision=self.precision,
        )

    def _write_v3_paged_kv(
        self,
        key_states: Array,
        value_states: Array,
        cache_view: Qwen4ExpPagedQSAView,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    ) -> Qwen4ExpPagedQSAView:
        """Write current KV tokens before the gathered v3 attention path."""
        return qsa_write_v3_paged_kv(key_states, value_states, cache_view, cache_metadata)

    def _gather_attention_constraints(
        self,
        selected: Array,
        mask_info: MaskInfo | None = None,
        bias: Array | None = None,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> tuple[Array, Array | None]:
        """Gather request restrictions in the same coordinates as selected KV."""
        return qsa_gather_attention_constraints(selected, mask_info, bias, cache_metadata)

    def _paged_gather_attention(
        self,
        query_states: Array,
        cache_view: Qwen4ExpPagedQSAView,
        cache_metadata: RaggedPagesMetadata | OperationsMetadata,
        selected: Array,
        mask_info: MaskInfo | None = None,
        bias: Array | None = None,
    ) -> Array:
        """Gather selected KV and request restrictions in bounded chunks."""
        return qsa_paged_gather_attention(
            query_states,
            cache_view,
            cache_metadata,
            selected,
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            mask_info=mask_info,
            bias=bias,
            precision=self.precision,
        )

    def _decode_gather_attention(
        self,
        query_states: Array,
        key_states: Array,
        value_states: Array,
        selected: Array,
        mask_info: MaskInfo | None = None,
        bias: Array | None = None,
    ) -> Array:
        """Attend only the QSA-selected tokens for a single-token decode step."""
        return qsa_decode_gather_attention(
            query_states,
            key_states,
            value_states,
            selected,
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            mask_info=mask_info,
            bias=bias,
            precision=self.precision,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> AttentionLayerOutput:
        """Qwen4-Exp sparse attention forward.

        Same flow as :class:`Qwen3NextFullAttention` (fused q+gate projection,
        QK norm, rotary, cache concat, kernel, sigmoid output gate, o_proj),
        with the QSA indexer's additive selection bias folded into the kernel
        call. The bias is added to whatever the cache path's lazy bias carries
        (zero in the common case); causal/padding masking still comes from
        ``mask_info``.
        """
        batch_size, sequence_length = hidden_states.shape[:2]
        softmax_aux = self._softmax_aux()
        qsa_state = qsa_prepare_cached_attention(
            self.indexer,
            self.rotary,
            self.num_heads,
            hidden_states,
            mask_info,
            position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            softmax_aux=softmax_aux,
            sliding_window=self.sliding_window,
            dropout_prob=self.attention_performer.dropout_prob,
            indexer_aux_loss_coef=getattr(self.config, "indexer_aux_loss_coef", 0.0),
        )
        selected = qsa_state.selected
        paged_selected = qsa_state.paged_selected
        block_selection = qsa_state.block_selection
        indexer_bias = qsa_state.indexer_bias
        score_proxy = qsa_state.score_proxy
        cache_view = qsa_state.cache_view
        indexer_aux_active = qsa_state.indexer_aux_active

        q_multiplier = self._q_proj_multiplier()
        qkv_output = checkpoint_name(self.qkv_proj(hidden_states), "attn_qkv")
        q_proj_output, key_states, value_states = self.qkv_proj.split(qkv_output, config=self.config)

        q_proj_output = q_proj_output.reshape(batch_size, sequence_length, -1, self.head_dim * q_multiplier)
        key_states = key_states.reshape(batch_size, sequence_length, -1, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, -1, self.head_dim)

        if self.attn_output_gate:
            query_states, gate = jnp.split(q_proj_output, 2, axis=-1)
        else:
            query_states, gate = q_proj_output, None

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)
        indexer_aux_loss = None
        if indexer_aux_active:
            indexer_aux_loss = self._indexer_distillation_loss(query_states, key_states, score_proxy, mask_info)

        attention_weights = None
        if block_selection is not None:
            softmax_dtype = self.attention_performer.metadata.runtime_softmax_dtype
            attn_output = block_sparse_attention(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                block_starts=block_selection.block_starts,
                block_size=self.indexer.compress_ratio,
                softmax_scale=self.attention_performer.softmax_scale,
                selected_block_scores=block_selection.selected_scores,
                tail_indices=block_selection.tail_indices,
                causal=self.causal,
                q_phys_indices=block_selection.q_indices,
                key_valid=block_selection.visible,
                q_segment_ids=block_selection.q_segment_ids,
                kv_segment_ids=block_selection.kv_segment_ids,
                softmax_dtype=jnp.float32 if softmax_dtype is None else softmax_dtype,
                precision=self.precision,
            )
        else:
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
                sliding_window=self.sliding_window,
            )

            if paged_selected is not None and softmax_aux is None:
                cache_view = self._write_v3_paged_kv(key_states, value_states, cache_view, cache_metadata)

                # The selected set is complete under budget and QSA-ranked above
                # it. Use the same bounded gather for prefill and decode so long
                # paged prefills cannot silently fall back to dense attention.
                attn_output = self._paged_gather_attention(
                    query_states,
                    cache_view,
                    cache_metadata,
                    paged_selected,
                    mask_info=mask_info,
                    bias=None if init_attention_bias is None else init_attention_bias(),
                )
            elif selected is not None and softmax_aux is None:
                attn_output = self._decode_gather_attention(
                    query_states,
                    key_states,
                    value_states,
                    selected,
                    mask_info=mask_info,
                    bias=None if init_attention_bias is None else init_attention_bias(),
                )
            else:
                bias = indexer_bias
                if init_attention_bias is not None:
                    base = init_attention_bias()
                    if base.shape[1] == 1 and self.num_heads != 1:
                        base = jnp.broadcast_to(base, (base.shape[0], self.num_heads, *base.shape[2:]))
                    bias = base if bias is None else bias + base.astype(bias.dtype)

                attentions: AttentionLayerOutput = self.attention_performer.forward(
                    query_states=query_states,
                    key_states=key_states,
                    value_states=value_states,
                    mode=mode,
                    bias=bias,
                    cache_metadata=cache_metadata,
                    cache_view=cache_view,
                    init_bias=None,
                    mask_info=mask_info,
                    causal=self.causal,
                    sliding_window=self.sliding_window,
                    softmax_aux=softmax_aux,
                    precision=self.precision,
                )
                if attentions.cache_view is not None:
                    cache_view = attentions.cache_view
                attn_output = attentions.attention_outputs
                attention_weights = attentions.attention_weights
        attn_output = apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        if gate is not None:
            if attn_output.dtype in lowfloats or gate.dtype in lowfloats:
                attn_output_dtype = attn_output.dtype
                attn_output = attn_output.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
                attn_output = attn_output.astype(attn_output_dtype)
            else:
                attn_output = attn_output * jax.nn.sigmoid(gate)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.shard_attention_prod(attn_output)
        attn_output = self.o_proj(attn_output)
        attn_output = self.shard_attention_prod(attn_output)

        return Qwen4ExpAttentionOutput(
            attention_output=attn_output,
            attention_weight=attention_weights if output_attentions else None,
            cache_view=cache_view,
            indexer_aux_loss=indexer_aux_loss,
        )


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------


class Qwen4ExpMLP(spx.Module):
    """Dense SwiGLU MLP (used for the shared expert)."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        intermediate_size: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize with separate gate/up/down projections (checkpoint layout)."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        linear = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.gate_proj = ColumnParallelLinear(config.hidden_size, intermediate_size, **linear)
        self.up_proj = ColumnParallelLinear(config.hidden_size, intermediate_size, **linear)
        self.down_proj = RowParallelLinear(intermediate_size, config.hidden_size, **linear)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: Float[Array, "... hidden"]) -> Float[Array, "... hidden"]:
        """``down(silu(gate(x)) * up(x))``."""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen4ExpMLPStack(spx.Module):
    """Fused SwiGLU expert stack (per-expert checkpoint tensors fused at load)."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the fused expert stack."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            rngs=rngs,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Stacked HF ``experts.down_proj`` -> the 3-D runtime kernel."""
        return {
            **moe_down_projection_reform_param(),
        }

    def forward(self, hidden_states: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply the grouped per-expert SwiGLU; see BaseMoeModule dispatch."""
        return moe_gated_expert_forward(self, hidden_states, group_sizes, sorted_experts)


class Qwen4ExpSparseMoeBlock(BaseMoeModule):
    """Qwen4-Exp MoE: softmax top-k router + fused experts + gated shared expert.

    Matches the reference: softmax router with ``norm_topk_prob``
    renormalization; expert outputs summed with
    ``sigmoid(shared_expert_gate(x)) * shared_expert(x)``.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the MoE block."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=(MoeRoutingStrategy.TOP_K if config.norm_topk_prob else MoeRoutingStrategy.TOP_K_NDIV),
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        if config.norm_topk_prob and self.moe_hooks.refine_weights_hook is None and self.moe_hooks.select_hook is None:
            self.moe_hooks = self.moe_hooks.replace(refine_weights_hook=self.normalize_selected_weights)
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.experts = Qwen4ExpMLPStack(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.shared_expert = Qwen4ExpMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.shared_expert_gate = ColumnParallelLinear(
            config.hidden_size,
            1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )

    @staticmethod
    def normalize_selected_weights(weights: Array) -> Array:
        """Normalize the selected router probabilities, including top-1."""
        return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Fuse the release checkpoint's per-expert gate/up into the 3-D kernel.

        The per-expert Qwen4-Exp shards store every expert's gate
        and up projections separately
        (``experts.{i}.gate_proj.weight`` / ``experts.{i}.up_proj.weight``);
        the runtime consumes one ``experts.gate_up_proj`` kernel of shape
        ``[experts, hidden, 2 * intermediate]`` with the two halves
        TP-interleaved. The rule lives on the block (not the stack) so the
        collector-prefixed sources line up with the checkpoint paths and the
        fused tensor lands under the stack's ``experts.gate_up_proj``.
        """
        return FusedExpertLayout(
            target_prefix="experts.gate_up_proj",
            source_prefix="experts",
            gate_prefix="gate_proj",
            up_prefix="up_proj",
            per_expert_template="{prefix}.{index}.{name}.weight",
            source_per_expert=self.config.num_experts,
        ).reform_param(config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        *,
        post_write_gate: Float[Array, "batch seq_len hc"] | None = None,
    ) -> tuple[Array, Array]:
        """Route + combine; returns ``(output, router_logits)``."""
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            shared_expert=self.gated_shared_expert_call(
                self.shared_expert,
                self.shared_expert_gate,
                fp32_combine=True,
            ),
            post_write_gate=post_write_gate,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


# ---------------------------------------------------------------------------
# PLE (per-layer n-gram embedding, shared in layers/embeddings/_ple.py)
# ---------------------------------------------------------------------------

Qwen4ExpPLELayer = PLELayer


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------


class Qwen4ExpDecoderLayer(spx.Module):
    """One Qwen4-Exp decoder block over the flattened hyper-connection streams.

    Flow (streams stay flat ``[B, T, hc * hidden]``): optional PLE injection,
    attention-side gated-residual read → GDN or QSA attention → gated write,
    then the same for the MoE MLP.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the decoder layer."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx

        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        if self.is_full_attention:
            self.self_attn = Qwen4ExpAttention(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )
        else:
            self.linear_attn = Qwen4ExpGatedDeltaNet(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )
        self.mlp = Qwen4ExpSparseMoeBlock(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

        ple_layer_index = config.ple_layer_indices_0based.get(layer_idx)
        self.ple = (
            Qwen4ExpPLELayer(
                config,
                layer_idx,
                ple_layer_index,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            if ple_layer_index is not None
            else None
        )

        hc_kwargs = dict(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            eps=config.rms_norm_eps,
            use_combine=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.attn_hyper_connection = GatedResidual(**hc_kwargs)
        self.mlp_hyper_connection = GatedResidual(**hc_kwargs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hc*hidden"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: tp.Any | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        ple_input_ids: Int[Array, "batch seq"] | None = None,
        conv_mask: Bool[Array, "batch seq"] | None = None,
        segment_ids: Int[Array, "batch seq"] | None = None,
    ) -> DecoderLayerOutput:
        """Run the block over the residual streams."""
        new_cache_view = cache_view
        if self.ple is not None:
            meta = getattr(cache_metadata, "ragged", None) or cache_metadata
            packed_qsl = (
                getattr(meta, "query_start_loc", None) if isinstance(cache_view, Qwen4ExpOperationsLinearView) else None
            )
            packed_segments = segment_ids
            token_context = getattr(cache_view, "ple_token_context", None)
            segment_context = getattr(cache_view, "ple_segment_context", None)
            conv_state = getattr(cache_view, "ple_conv_state", None)
            if packed_qsl is not None:
                if packed_qsl.ndim > 1:
                    raise NotImplementedError(
                        "Rank-major SPMD DP (query_start_loc.ndim > 1) is not yet supported for PLE serving caches."
                    )
                token_index = jnp.arange(ple_input_ids.shape[1], dtype=jnp.int32)
                live_rows = jnp.clip(meta.num_seqs.reshape(-1)[0].astype(jnp.int32), 0, packed_qsl.shape[0] - 1)
                packed_valid = token_index < packed_qsl[live_rows]
                request_rows = packed_row_of_token(packed_qsl, token_index)
                packed_segments = jnp.where(packed_valid, request_rows, -1)[None, :]
            if packed_qsl is not None and mode == common_types.MODE_DECODE:
                # Decode carries one packed token per live request. Rebatch by
                # request row so each token consumes its own persistent PLE
                # n-gram and convolution state, then scatter the updates back.
                slots = getattr(meta, "recurrent_state_indices", None)
                slots = request_rows if slots is None else slots[request_rows]
                safe_slots = jnp.clip(slots, 0, token_context.shape[0] - 1)
                token_batch = ple_input_ids.reshape(-1, 1)
                hidden_batch = hidden_states.reshape(-1, 1, hidden_states.shape[-1])
                segment_batch = request_rows[:, None]
                mask_batch = conv_mask.reshape(-1, 1) if conv_mask is not None else None
                ple_out, row_context, row_conv, row_segments = self.ple(
                    hidden_batch,
                    token_batch,
                    conv_mask=mask_batch,
                    segment_ids=segment_batch,
                    ple_token_context=token_context[safe_slots],
                    # Packed request-row ids are transient scheduler metadata;
                    # a recycled request can move rows while retaining its
                    # physical recurrent slot. Its carried history still
                    # belongs to the current request.
                    ple_segment_context=jnp.where(segment_context[safe_slots] >= 0, request_rows[:, None], -1),
                    ple_conv_state=conv_state[safe_slots],
                )
                ple_out = jnp.where(packed_valid[None, :, None], ple_out.reshape(hidden_states.shape), 0)

                def _scatter_valid(pool, values):
                    target = jnp.where(packed_valid & (slots >= 0), slots, pool.shape[0])
                    return pool.at[target].set(values, mode="drop")

                new_context = _scatter_valid(token_context, row_context)
                new_ple_conv = _scatter_valid(conv_state, row_conv)
                new_segment_context = _scatter_valid(segment_context, row_segments)
            else:
                packed_slots = None
                num_requests = 0
                if packed_qsl is not None:
                    num_requests = packed_qsl.shape[0] - 1
                    packed_slots = getattr(meta, "recurrent_state_indices", None)
                    packed_slots = (
                        jnp.arange(num_requests, dtype=jnp.int32)
                        if packed_slots is None
                        else packed_slots[:num_requests]
                    )
                    safe_packed_slots = jnp.clip(packed_slots, 0, token_context.shape[0] - 1)
                    token_context_for_compute = token_context[safe_packed_slots]
                    segment_context_for_compute = segment_context[safe_packed_slots]
                    conv_state_for_compute = conv_state[safe_packed_slots]
                else:
                    token_context_for_compute = token_context
                    segment_context_for_compute = segment_context
                    conv_state_for_compute = conv_state
                ple_out, row_context, row_ple_conv, row_segment_context = self.ple(
                    hidden_states,
                    ple_input_ids,
                    conv_mask=conv_mask,
                    segment_ids=packed_segments,
                    ple_token_context=token_context_for_compute,
                    ple_segment_context=segment_context_for_compute,
                    ple_conv_state=conv_state_for_compute,
                    packed_query_start_loc=packed_qsl,
                )
                if packed_slots is None:
                    new_context, new_ple_conv, new_segment_context = (row_context, row_ple_conv, row_segment_context)
                else:
                    live_rows = jnp.clip(meta.num_seqs.reshape(-1)[0].astype(jnp.int32), 0, num_requests)
                    row_valid = (jnp.arange(num_requests, dtype=jnp.int32) < live_rows) & (packed_slots >= 0)

                    def _scatter_prefill(pool, values):
                        target = jnp.where(row_valid, packed_slots, pool.shape[0])
                        return pool.at[target].set(values, mode="drop")

                    new_context = _scatter_prefill(token_context, row_context)
                    new_ple_conv = _scatter_prefill(conv_state, row_ple_conv)
                    new_segment_context = _scatter_prefill(segment_context, row_segment_context)
            hidden_states = hidden_states + ple_out
            if new_cache_view is not None and getattr(new_cache_view, "ple_conv_state", None) is not None:
                new_cache_view = new_cache_view.replace(
                    ple_token_context=new_context,
                    ple_segment_context=new_segment_context,
                    ple_conv_state=new_ple_conv,
                )

        mixed, hyper_input, injection = self.attn_hyper_connection(hidden_states)
        if self.is_full_attention:
            attn_outputs = self.self_attn(
                mixed,
                mask_info,
                position_ids,
                mode,
                new_cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
            )
        else:
            attn_outputs = self.linear_attn(
                mixed,
                mask_info,
                new_cache_view,
                cache_metadata,
            )
        new_cache_view = attn_outputs.cache_view
        hidden_states = inject_streams(hyper_input, attn_outputs.attention_output, injection)

        mixed, hyper_input, injection = self.mlp_hyper_connection(hidden_states)
        mlp_output, router_logits = self.mlp(
            mixed,
            post_write_gate=self.mlp_hyper_connection.fused_post_write_gate(
                hyper_input, injection, mesh=self.config.mesh
            ),
        )
        hidden_states = inject_streams(hyper_input, mlp_output, injection)

        return Qwen4ExpDecoderOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=new_cache_view,
            indexer_aux_loss=getattr(attn_outputs, "indexer_aux_loss", None),
        )


# ---------------------------------------------------------------------------
# MTP head (mtp.* in the checkpoint; HF ignores it at load)
# ---------------------------------------------------------------------------


def _is_qwen4_training_call(mode, past_key_values, cache_metadata) -> bool:
    """True only for stateless/explicit training, never eSurge cached calls."""
    return mode == common_types.MODE_TRAIN or (mode is None and past_key_values is None and cache_metadata is None)


def _resolve_qwen4_runtime_mode(mode, sequence_length: int, has_cache: bool):
    """Resolve train, prefill, or decode without confusing eSurge metadata caches."""
    if mode is not None:
        return mode
    if not has_cache:
        return common_types.MODE_TRAIN
    return common_types.MODE_DECODE if sequence_length == 1 else common_types.MODE_PREFILL


def _resolve_qwen4_mtp_context(
    input_ids: Array | None,
    inputs_embeds: Array | None,
    attention_mask: Array | None,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
) -> tuple[MaskInfo, Array]:
    """Reuse the main pass's padding/segment semantics for the MTP draft head."""
    resolved_mask = MaskInfo.dynamic_init(
        mask_info=mask_info,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
    )
    if position_ids is None:
        positions = resolved_mask.q_position_ids
        position_ids = jnp.broadcast_to(positions[None], (3, *positions.shape))
    elif position_ids.ndim == 2:
        position_ids = jnp.broadcast_to(position_ids[None], (3, *position_ids.shape))
    elif position_ids.shape[0] == 4:
        position_ids = position_ids[1:]
    return resolved_mask, position_ids


def _packed_mtp_next_ids(input_ids: Array, mask_info: MaskInfo) -> tuple[Array, Array | None]:
    """Shift MTP inputs by one without borrowing from the next packed document."""
    next_ids = jnp.concatenate([input_ids[:, 1:], jnp.zeros((input_ids.shape[0], 1), input_ids.dtype)], axis=-1)
    segments = getattr(mask_info, "_q_segment_ids", None)
    if segments is None:
        return next_ids, None
    if segments.ndim == 3:
        segments = segments[:, 0, :]
    next_segments = jnp.concatenate([segments[:, 1:], jnp.full((segments.shape[0], 1), -1, segments.dtype)], axis=-1)
    next_ids = jnp.where((segments >= 0) & (next_segments == segments), next_ids, 0)
    return next_ids, segments


@auto_pytree
class Qwen4ExpMTPOutput:
    """Output of the Qwen4-Exp MTP head."""

    last_hidden_state: Float[Array, "batch seq hidden"]
    past_key_values: Qwen4ExpCache | None = None


class Qwen4ExpMTPLayer(spx.Module):
    """Single MTP block: QSA attention + MoE wrapped in gated residuals."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Build the MTP block (full-attention hybrid layer, no PLE)."""
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.self_attn = Qwen4ExpAttention(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,  # MTP-local cache namespace
        )
        self.mlp = Qwen4ExpSparseMoeBlock(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        hc_kwargs = dict(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            eps=config.rms_norm_eps,
            use_combine=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.attn_hyper_connection = GatedResidual(**hc_kwargs)
        self.mlp_hyper_connection = GatedResidual(**hc_kwargs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hc*hidden"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: tp.Any | None = None,
        cache_metadata=None,
        frequencies: Array | None = None,
    ) -> tuple[Array, tp.Any]:
        """Run the MTP block over the residual streams."""
        mixed, hyper_input, injection = self.attn_hyper_connection(hidden_states)
        attn_outputs = self.self_attn(
            mixed, mask_info, position_ids, mode, cache_view, cache_metadata, False, frequencies
        )
        hidden_states = inject_streams(hyper_input, attn_outputs.attention_output, injection)
        mixed, hyper_input, injection = self.mlp_hyper_connection(hidden_states)
        mlp_output, _router = self.mlp(
            mixed,
            post_write_gate=self.mlp_hyper_connection.fused_post_write_gate(
                hyper_input, injection, mesh=self.config.mesh
            ),
        )
        hidden_states = inject_streams(hyper_input, mlp_output, injection)
        return hidden_states, attn_outputs.cache_view


class Qwen4ExpMTPHead(spx.Module):
    """Qwen4-Exp multi-token-prediction head.

    Reconstructed from the checkpoint layout (HF ships the weights but no
    reference forward): the main model's *pre-collapse* streams are
    group-normed (``pre_fc_norm_hidden`` is ``hc * hidden`` wide), collapsed by
    a mean over streams, fused with the next token's embedding via two square
    projections, widened to ``hc_count`` streams, run through the hybrid MTP
    layer(s), and collapsed by the head's own ``hyper_connection_mixer``. The
    shared LM head is applied by the caller.
    """

    #: The head allocates its own cache (:meth:`init_cache`); keep it out of the decoder's operation-cache discovery.
    owns_operation_cache = True

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Build the MTP head."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        num_layers = int(getattr(config, "mtp_num_hidden_layers", 0))
        if num_layers < 1:
            raise ValueError("Qwen4ExpMTPHead requires mtp_num_hidden_layers >= 1.")
        self.num_mtp_layers = num_layers
        self.embed_tokens = (
            Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                rngs=rngs,
            )
            if config.mtp_use_dedicated_embeddings
            else None
        )

        linear = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.fc_embedding = ColumnParallelLinear(config.hidden_size, config.hidden_size, **linear)
        self.fc_hidden = ColumnParallelLinear(config.hidden_size, config.hidden_size, **linear)
        self.pre_fc_norm_embedding = Qwen4ExpRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype, rngs=rngs
        )
        self.pre_fc_norm_hidden = Qwen4ExpRMSNorm(
            config.hidden_size * config.hc_count,
            eps=config.rms_norm_eps,
            param_dtype=param_dtype,
            group_size=config.hidden_size,
            rngs=rngs,
        )
        self.hyper_connection_mixer = GatedResidual(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            eps=config.rms_norm_eps,
            use_combine=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        remat = auto_remat(
            Qwen4ExpMTPLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList(
            [
                remat(
                    config=config,
                    layer_idx=i,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                )
                for i in range(num_layers)
            ]
        )

    def init_cache(self, batch_size: int, max_length: int) -> Qwen4ExpCache:
        """Allocate an MTP-local all-QSA cache, independent of main layer types."""
        cfg = TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=self.num_mtp_layers,
            num_heads=self.config.num_attention_heads,
            head_dim=self.config.head_dim,
            key_heads=self.config.num_key_value_heads,
            value_heads=self.config.num_key_value_heads,
            key_dim=self.config.head_dim,
            value_dim=self.config.head_dim,
        )
        max_blocks = (
            (max_length + self.config.indexer_compress_ratio - 1) // self.config.indexer_compress_ratio
            if self.config.qsa_enabled
            else 0
        )
        views = [
            Qwen4ExpQSAView.init(
                cfg,
                self.config.indexer_head_dim or 0,
                layer_index=i,
                indexer_max_blocks=max_blocks,
                dtype=self.dtype,
                mesh=self.config.mesh,
                runtime_sharding_resolver=self.config.runtime_sharding_resolver,
            )
            for i in range(self.num_mtp_layers)
        ]
        return Qwen4ExpCache(views=views)

    def forward(
        self,
        prev_stream_state: Float[Array, "batch seq hc*hidden"],
        next_token_embeds: Float[Array, "batch seq hidden"],
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: Qwen4ExpCache | None = None,
        cache_metadata=None,
        frequencies: Array | None = None,
    ) -> Qwen4ExpMTPOutput:
        """Fuse stream state + next-token embedding and run the MTP layers.

        Args:
            prev_stream_state: The main model's *pre-collapse* residual
                streams ``[B, S, hc * hidden]``.
            next_token_embeds: Embeddings of the ground-truth next tokens
                (caller shifts: ``embed(roll(input_ids, -1))``).
            mask_info: Reused causal mask info from the main pass.
            position_ids: mRoPE position rows from the main pass.
            mode: Runtime mode.
            past_key_values: MTP-local cache (separate namespace).
            cache_metadata: Cache metadata.
            frequencies: RoPE cache from the main model.

        Returns:
            :class:`Qwen4ExpMTPOutput` with the ``[B, S, hidden]`` head state.
        """
        h = self.pre_fc_norm_hidden(prev_stream_state)
        h = h.reshape(*h.shape[:-1], self.config.hc_count, self.config.hidden_size).mean(axis=-2)
        h = self.fc_hidden(h)
        e = self.fc_embedding(self.pre_fc_norm_embedding(next_token_embeds))
        hidden = checkpoint_name(h + e, "mtp_fused")

        streams = expand_streams(hidden, self.config.hc_count)
        views = past_key_values.views if past_key_values is not None else None
        new_views = []
        for i, layer in enumerate(self.layers):
            cv_in = views[i] if views is not None and i < len(views) else None
            streams, cv_out = layer(streams, mask_info, position_ids, mode, cv_in, cache_metadata, frequencies)
            new_views.append(cv_out)
        collapsed = self.hyper_connection_mixer(streams)
        return Qwen4ExpMTPOutput(
            last_hidden_state=checkpoint_name(collapsed, "mtp_output"),
            past_key_values=Qwen4ExpCache(views=new_views) if new_views else None,
        )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


@auto_pytree
class Qwen4ExpTextModelOutputWithPast(ModelOutput):
    """Text-model output carrying the pre-collapse hyper-connection streams.

    Attributes:
        last_hidden_state: Collapsed hidden states ``[B, S, hidden]``.
        last_stream_state: Pre-collapse residual streams
            ``[B, S, hc * hidden]`` — the MTP head's input.
        rope_deltas: mRoPE position deltas for generation, ``[B, 1]``.
        indexer_aux_loss: Unscaled sum of the main decoder layers' QSA indexer KL terms, or None
            when disabled/cached. Incomplete tail blocks are not ranked and do not enter this objective.
    """

    last_hidden_state: Float[Array, "batch seq hidden"] | None = None
    last_stream_state: Float[Array, "batch seq hc*hidden"] | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    past_key_values: tp.Any = None
    router_logits: tuple | None = None
    rope_deltas: Int[Array, "batch 1"] | None = None
    indexer_aux_loss: Array | None = None


@auto_pytree
class Qwen4ExpCausalLMOutputWithPast(ModelOutput):
    """Causal-LM output with MoE router logits, MTP logits, and rope deltas.

    ``indexer_aux_loss`` is the unscaled main-backbone sum; ``aux_loss`` combines its configured
    weight with the router objective and the separately weighted ``mtp_loss``, each exactly once.
    """

    logits: Float[Array, "batch seq vocab"] | None = None
    last_hidden_state: Float[Array, "batch seq hidden"] | None = None
    last_stream_state: Float[Array, "batch seq hc*hidden"] | None = None
    mtp_logits: Float[Array, "batch seq vocab"] | None = None
    mtp_loss: Array | None = None
    aux_loss: Array | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    past_key_values: tp.Any = None
    router_logits: tuple | None = None
    rope_deltas: Int[Array, "batch 1"] | None = None
    indexer_aux_loss: Array | None = None
    loss: Array | None = None


# ---------------------------------------------------------------------------
# Text model
# ---------------------------------------------------------------------------


@register_module(TaskType.BASE_MODULE, config=Qwen4ExpTextConfig, model_type="qwen4_exp_text")
class Qwen4ExpTextModel(EasyDeLBaseModule):
    """Qwen4-Exp text decoder: hybrid GDN/QSA MoE over hyper-connection streams.

    There is no final norm: ``hyper_connection_mixer`` (a combine-less
    :class:`GatedResidual`) collapses the ``hc_count`` streams and *is* the
    output normalization.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the text model."""
        assert isinstance(config, Qwen4ExpTextConfig), (
            f"expected config to be of type Qwen4ExpTextConfig but got {type(config)}"
        )
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                rngs=rngs,
            )

        remat_layer = auto_remat(
            Qwen4ExpDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for i in range(config.num_hidden_layers):
            with self.assign_layer_stage(i, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_layer(
                        config=config,
                        layer_idx=i,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

        final_layer_idx = max(0, config.num_hidden_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=config.num_hidden_layers):
            self.hyper_connection_mixer = GatedResidual(
                hidden_size=config.hidden_size,
                hc_count=config.hc_count,
                hc_lowrank=config.hc_lowrank,
                eps=config.rms_norm_eps,
                use_combine=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

    @cached_property
    def frequencies(self):
        """Precomputed base RoPE ``[cos | sin]`` cache over the partial rotary width.

        ``MultiModalRotaryEmbedding`` consumes this cache with shape
        ``[max_position, rotary_dim]`` holding the un-interleaved per-position
        cos/sin halves (it gathers one row per mrope axis and re-interleaves
        them itself).
        """
        config = self.config
        max_pos = getattr(config, "granted_freq_max_position_embedding", None) or config.max_position_embeddings
        return compute_basic_frequencies(config.rope_theta, config.rotary_dim, max_pos)

    def build_cache_configs(
        self,
        batch_size: int,
        max_length: int,
    ) -> tuple[TransformerCacheConfig, HybridCacheConfig, dict]:
        """Assemble the per-kind cache metadata for generation.

        Returns:
            ``(transformer_config, hybrid_config, extras)``: the QSA-layer KV
            cache config, the linear-layer GDN state config (whose
            ``head_dim``/``num_attention_heads``/``d_state`` carry the *linear*
            dims — the linear view init reads them), and the QSA/PLE extras
            for :meth:`Qwen4ExpCache.init_cache`.
        """
        config = self.config
        transformer_config = TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=config.num_hidden_layers,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            key_heads=config.num_key_value_heads,
            value_heads=config.num_key_value_heads,
            key_dim=config.head_dim,
            value_dim=config.head_dim,
        )
        mapped_types = tuple("full_attention" if t == QWEN4_FULL else "linear_attention" for t in config.layer_types)
        hybrid_config = HybridCacheConfig.create(
            num_hidden_layers=config.num_hidden_layers,
            partition_axis=config.partition_axis,
            batch_size=batch_size,
            sequence_length=max_length,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.linear_key_head_dim,
            d_inner=config.linear_d_inner,
            d_conv=config.linear_conv_kernel_dim,
            d_state=config.linear_d_state,
            num_attention_heads=config.linear_num_value_heads,
            layer_types=mapped_types,
        )
        extras = dict(
            qsa_layers=tuple(i for i, t in enumerate(config.layer_types) if t == QWEN4_FULL),
            indexer_head_dim=config.indexer_head_dim if config.qsa_enabled else config.indexer_head_dim or 0,
            indexer_max_blocks=(
                (max_length + config.indexer_compress_ratio - 1) // config.indexer_compress_ratio
                if config.qsa_enabled
                else 0
            ),
            ple_layers=tuple(config.ple_layer_indices_0based),
            ple_conv_dim=config.hidden_size * config.hc_count,
            ple_conv_state_len=(config.ple_conv_kernel_size - 1) * config.ngram_size,
            ple_context_len=config.ngram_size - 1,
        )
        return transformer_config, hybrid_config, extras

    def init_cache(self, batch_size: int, max_length: int, **kwargs) -> "Qwen4ExpCache":
        """Allocate the generation cache (KV + GDN + indexer + PLE state)."""
        transformer_config, hybrid_config, extras = self.build_cache_configs(batch_size, max_length)
        return Qwen4ExpCache.init_cache(
            transformer_config=transformer_config,
            hybrid_config=hybrid_config,
            dtype=self.dtype,
            recurrent_dtype=jnp.dtype(self.config.mamba_ssm_dtype),
            mesh=self.config.mesh,
            runtime_sharding_resolver=self.config.runtime_sharding_resolver,
            **extras,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: Qwen4ExpCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        ple_input_ids: Int[Array, "batch seq_len"] | None = None,
    ) -> Qwen4ExpTextModelOutputWithPast:
        """Run the decoder stack over hyper-connection streams.

        Args:
            input_ids: Token ids ``[B, T]``.
            inputs_embeds: Precomputed embeddings (mutually exclusive with
                ``input_ids``); when PLE is active, token ids are still
                required via ``ple_input_ids``.
            attention_mask: Padding mask ``[B, T]``.
            mask_info: Advanced mask container.
            position_ids: ``[B, T]`` text positions or ``[3, B, T]`` mRoPE
                rows (from the VLM ``get_rope_index``).
            mode: Runtime mode; auto-detected when None.
            past_key_values: Hybrid cache (empty-initialized when None).
            cache_metadata: Cache metadata.
            output_attentions / output_hidden_states / output_router_logits:
                Output collection flags.
            ple_input_ids: Token ids for the PLE hash when ``inputs_embeds``
                are passed (the reference reverse-embeds; we require ids).

        Returns:
            :class:`Qwen4ExpTextModelOutputWithPast` with the collapsed hidden
            state and the pre-collapse streams.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify either input_ids or inputs_embeds, but not both.")

        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")

        batch_size, sequence_length = inputs_embeds.shape[:2]

        output_attentions = output_attentions if output_attentions is not None else False
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_router_logits = () if output_router_logits else None

        assert sequence_length <= self.config.max_position_embeddings, (
            f"Maximum Position Embedding Reached! (<= {self.config.max_position_embeddings}, got {sequence_length})"
        )

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        # mRoPE rows for rotary/indexer: [3, B, T].
        if position_ids is None:
            pos_2d = mask_info.q_position_ids
            mrope_rows = jnp.broadcast_to(pos_2d[None, :, :], (3, batch_size, sequence_length))
        elif position_ids.ndim == 2:
            mrope_rows = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, sequence_length))
        elif position_ids.shape[0] == 4:
            mrope_rows = position_ids[1:]
        else:
            mrope_rows = position_ids

        mode = _resolve_qwen4_runtime_mode(
            mode,
            sequence_length,
            past_key_values is not None or cache_metadata is not None,
        )

        if past_key_values is None:
            past_key_values = Qwen4ExpCache.init_empty(len(self.layers))

        # PLE token ids: padding positions are replaced by EOS so n-grams
        # never read padding (reference behavior).
        ple_ids = None
        conv_mask = None
        ple_segment_ids = getattr(mask_info, "_q_segment_ids", None)
        if ple_segment_ids is not None and ple_segment_ids.ndim == 3:
            ple_segment_ids = ple_segment_ids[:, 0, :]
        if self.config.ple_layer_ids:
            ple_ids = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_ids is None:
                raise ValueError(
                    "Qwen4-Exp PLE needs token ids: pass input_ids or ple_input_ids "
                    "(inputs_embeds-only forward is unsupported when ple_layer_ids is set)."
                )
            q_mask = getattr(mask_info, "q_attention_mask", None)
            if q_mask is not None and q_mask.ndim == 2:
                conv_mask = q_mask.astype(jnp.bool_)
                eos = self.config.eos_token_id
                eos = eos[0] if isinstance(eos, (list, tuple)) else eos
                ple_ids = jnp.where(conv_mask, ple_ids, jnp.full_like(ple_ids, eos))

        hidden_states = expand_streams(inputs_embeds, self.config.hc_count)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        views = past_key_values.views if past_key_values is not None else None
        frequencies = self.frequencies

        new_views: list = []
        indexer_aux_loss = None
        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    position_ids=mrope_rows,
                    mode=mode,
                    cache_view=views[idx] if views is not None else None,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    output_router_logits=output_router_logits,
                    frequencies=frequencies,
                    ple_input_ids=ple_ids,
                    conv_mask=conv_mask,
                    segment_ids=ple_segment_ids,
                )
            hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
            if output_attentions:
                # Preserve one slot per decoder layer. Linear-attention layers
                # do not materialize an O(S^2) matrix and therefore report None.
                all_attentions += (layer_outputs.attention_weight,)
            if output_router_logits and layer_outputs.router_logits is not None:
                all_router_logits += (layer_outputs.router_logits,)
            if views is not None:
                new_views.append(layer_outputs.cache_view)
            layer_aux = layer_outputs.indexer_aux_loss
            if layer_aux is not None:
                indexer_aux_loss = layer_aux if indexer_aux_loss is None else indexer_aux_loss + layer_aux

        if views is not None and any(v is not None for v in views):
            past_key_values = past_key_values.replace(views=new_views)

        collapsed = self.hyper_connection_mixer(hidden_states)
        collapsed = checkpoint_name(collapsed, "model_output")
        if output_hidden_states:
            all_hidden_states += (collapsed,)

        return Qwen4ExpTextModelOutputWithPast(
            last_hidden_state=collapsed,
            last_stream_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits if output_router_logits else None,
            indexer_aux_loss=indexer_aux_loss,
        )

    def get_encoder(self):
        """Decoder-only; raises."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self) -> "Qwen4ExpTextModel":
        """Return self (decoder-only)."""
        return self

    def get_lm_head(self):
        """Base model has no LM head; raises."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self) -> Embed:
        """Return the token embedding layer."""
        return self.embed_tokens


_qwen4_operations_cache_views = adapt_qsa_ple_operations_cache_views
_qwen4_operations_cache_configs = attach_qsa_ple_operations_cache_configs


def _qwen4_mtp_outputs(
    mtp, text_model, last_stream_state, next_token_ids, mask_info, position_ids, mode, past_key_values
):
    """Run either wrapper's MTP head with the same text defaults and cache."""
    if mtp is None:
        return None
    embed_layer = mtp.embed_tokens or text_model.embed_tokens
    embeds = embed_layer(next_token_ids.astype("i4"))
    if mask_info is None:
        mask_info = MaskInfo.dynamic_init(mask_info=None, input_ids=next_token_ids.astype("i4"))
    if position_ids is None:
        batch, seq_len = next_token_ids.shape
        rows = jnp.arange(seq_len, dtype="i4")[None, None, :]
        position_ids = jnp.broadcast_to(rows, (3, batch, seq_len))
    return mtp(
        last_stream_state,
        embeds,
        mask_info=mask_info,
        position_ids=position_ids,
        mode=mode,
        frequencies=text_model.frequencies,
        past_key_values=past_key_values,
    )


def _qwen4_mtp_shifted_labels(
    targets: Array,
    attention_mask: Array | None = None,
    segment_ids: Array | None = None,
) -> Array:
    """Build ``labels[t + 2]`` MTP targets without crossing packed documents or padding."""
    batch, seq_len = targets.shape
    pad_w = min(2, seq_len)
    shifted = jnp.concatenate([targets[:, pad_w:], jnp.full((batch, pad_w), -100, targets.dtype)], axis=-1)
    if segment_ids is not None:
        target_segments = jnp.concatenate(
            [segment_ids[:, pad_w:], jnp.full((batch, pad_w), -1, segment_ids.dtype)],
            axis=-1,
        )
        shifted = jnp.where((segment_ids >= 0) & (target_segments == segment_ids), shifted, -100)
    if attention_mask is not None:
        target_mask = jnp.concatenate(
            [attention_mask[:, pad_w:], jnp.zeros((batch, pad_w), attention_mask.dtype)],
            axis=-1,
        )
        shifted = jnp.where(target_mask.astype(jnp.bool_), shifted, -100)
    return shifted


def _qwen4_mtp_training_outputs(
    wrapper,
    text,
    last_stream_state,
    input_ids,
    labels,
    inputs_embeds,
    attention_mask,
    mask_info,
    position_ids,
    mode,
    past_key_values,
    cache_metadata,
    project_mtp,
    compute_loss,
    *,
    apply_lm_head: bool = True,
    loss_config=None,
):
    """Return optional MTP logits and scaled loss for both task wrappers.

    When ``apply_lm_head`` is ``False`` (chunked trainer path), evaluates MTP
    cross-entropy through :func:`causal_lm_loss_chunked_lm_head` so a full
    ``[B, L, V]`` fp32 ``mtp_logits`` tensor is never materialized.
    """
    coef = float(getattr(text, "mtp_loss_coef", 0.0))
    if (
        wrapper.mtp is None
        or input_ids is None
        or last_stream_state is None
        or coef <= 0
        or not _is_qwen4_training_call(mode, past_key_values, cache_metadata)
    ):
        return None, None
    mtp_mask_info, mtp_position_ids = _resolve_qwen4_mtp_context(
        input_ids, inputs_embeds, attention_mask, mask_info, position_ids
    )
    next_ids, mtp_segments = _packed_mtp_next_ids(input_ids, mtp_mask_info)
    mtp_out = wrapper.compute_mtp_outputs(
        last_stream_state, next_ids, mask_info=mtp_mask_info, position_ids=mtp_position_ids, mode=mode
    )
    mtp_targets = input_ids if labels is None else labels
    if apply_lm_head:
        mtp_logits = project_mtp(mtp_out)
        mtp_loss = compute_loss(mtp_logits, mtp_targets, attention_mask, mtp_segments) * coef
        return mtp_logits, mtp_loss

    from easydel.infra.loss_utils import (
        LossConfig,
        SpecialLossNormalizingFactor,
        causal_lm_loss_chunked_lm_head,
        get_active_loss_config,
    )

    shifted_labels = _qwen4_mtp_shifted_labels(mtp_targets, attention_mask, mtp_segments)
    hidden = mtp_out.last_hidden_state
    if hasattr(wrapper, "prepare_lm_head_inputs"):
        hidden = wrapper.prepare_lm_head_inputs(hidden)
    lm_head_fn = wrapper.make_lm_head_fn() if hasattr(wrapper, "make_lm_head_fn") else wrapper.compute_lm_logits
    vocab_size = int(getattr(text, "vocab_size", getattr(wrapper.config, "vocab_size", 0)))
    caller_loss_config = (
        loss_config
        if loss_config is not None
        else (
            get_active_loss_config()
            or getattr(wrapper, "loss_config", None)
            or getattr(wrapper.config, "loss_config", None)
            or getattr(text, "loss_config", None)
        )
    )
    chunk_size = getattr(wrapper.config, "lmhead_chunksize", None)
    if chunk_size is None:
        chunk_size = getattr(text, "lmhead_chunksize", None)
    if chunk_size is None:
        chunk_size = getattr(caller_loss_config, "chunk_token_size", None)
    mtp_metrics = causal_lm_loss_chunked_lm_head(
        hidden_states=hidden,
        labels=shifted_labels,
        lm_head_fn=lm_head_fn,
        vocab_size=vocab_size,
        attention_mask=None,
        config=LossConfig(
            ignore_index=-100,
            shift_tokens=False,
            loss_normalizing_factor=SpecialLossNormalizingFactor.NUM_REAL_TARGET_TOKENS,
            compute_dtype=getattr(caller_loss_config, "compute_dtype", None),
            cross_entropy_platform=getattr(caller_loss_config, "cross_entropy_platform", None),
            sparse_loss=bool(getattr(caller_loss_config, "sparse_loss", False)),
        ),
        token_chunk_size=chunk_size,
    )
    return None, mtp_metrics.loss.astype(jnp.float32) * coef


# ---------------------------------------------------------------------------
# Causal LM (text-only)
# ---------------------------------------------------------------------------


@register_module(TaskType.CAUSAL_LM, config=Qwen4ExpTextConfig, model_type="qwen4_exp_text")
class Qwen4ExpForCausalLM(BaseCausalLMModule[Qwen4ExpTextModel, Qwen4ExpTextConfig]):  # type: ignore
    """Qwen4-Exp text model with LM head (and the optional MTP head)."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen4_exp_text"
    _config_class = Qwen4ExpTextConfig

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.bfloat16 | jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the causal LM wrapper."""
        super().__init__(
            config=config,
            base_model_class=Qwen4ExpTextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )
        self.mtp = (
            Qwen4ExpMTPHead(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
            if int(getattr(config, "mtp_num_hidden_layers", 0)) > 0
            else None
        )

    def init_cache(self, batch_size: int, max_length: int, **kwargs):
        """Allocate the Qwen4-Exp hybrid cache via the text model."""
        return self.model.init_cache(batch_size, max_length, **kwargs)

    def get_operations_cache_view(self) -> dict[int, type]:
        return _qwen4_operations_cache_views(self.config, super().get_operations_cache_view())

    def init_operations_cache_config(self, *args, **kwargs):
        return _qwen4_operations_cache_configs(self.config, super().init_operations_cache_config(*args, **kwargs))

    def compute_mtp_outputs(
        self,
        last_stream_state: Array,
        next_token_ids: Array,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        mode=None,
        past_key_values: Qwen4ExpCache | None = None,
    ) -> Qwen4ExpMTPOutput | None:
        """Run the MTP head on the main model's pre-collapse streams.

        Args:
            last_stream_state: ``Qwen4ExpTextModelOutputWithPast.last_stream_state``.
            next_token_ids: Ground-truth next tokens (``roll(input_ids, -1)``).
            mask_info: Reused mask info from the main pass.
            position_ids: Reused mRoPE rows from the main pass.
            mode: Runtime mode.

        Returns:
            The MTP output, or ``None`` when the head is disabled.
        """
        return _qwen4_mtp_outputs(
            self.mtp, self.model, last_stream_state, next_token_ids, mask_info, position_ids, mode, past_key_values
        )

    def apply_mtp_lm_head(self, mtp_output: Qwen4ExpMTPOutput) -> Array:
        """Project the MTP hidden state with the shared LM head."""
        return self.apply_lm_head(mtp_output.last_hidden_state)

    @staticmethod
    def compute_mtp_loss(
        mtp_logits: Array,
        labels: Array,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> Array:
        """Cross entropy for ``labels[t + 2]``, without crossing packed documents."""
        shifted = _qwen4_mtp_shifted_labels(labels, attention_mask, segment_ids)
        log_probs = jax.nn.log_softmax(mtp_logits.astype(jnp.float32), axis=-1)
        nll = -jnp.take_along_axis(log_probs, jnp.maximum(shifted, 0)[..., None], axis=-1).squeeze(-1)
        valid = (shifted != -100).astype(jnp.float32)
        return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values=None,
        cache_metadata=None,
        labels: Array | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> Qwen4ExpCausalLMOutputWithPast:
        """Causal-LM forward with router and MTP training losses exposed."""
        if output_router_logits is None:
            output_router_logits = self.config.output_router_logits
        base = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(self.prepare_lm_head_inputs(base.last_hidden_state))
        router_attention_mask = attention_mask
        if router_attention_mask is None and mask_info is not None:
            q_seg = getattr(mask_info, "_q_segment_ids", None)
            if q_seg is not None:
                router_attention_mask = (q_seg[:, 0, :] if q_seg.ndim == 3 else q_seg) >= 0
        aux_loss = self.compute_aux_loss(base, attention_mask=router_attention_mask)
        mtp_logits, mtp_loss = _qwen4_mtp_training_outputs(
            self,
            self.config,
            base.last_stream_state,
            input_ids,
            labels,
            inputs_embeds,
            attention_mask,
            mask_info,
            position_ids,
            mode,
            past_key_values,
            cache_metadata,
            self.apply_mtp_lm_head,
            self.compute_mtp_loss,
            apply_lm_head=apply_lm_head,
        )
        if mtp_loss is not None:
            aux_loss = mtp_loss if aux_loss is None else aux_loss + mtp_loss
        return Qwen4ExpCausalLMOutputWithPast(
            logits=logits,
            last_hidden_state=base.last_hidden_state,
            last_stream_state=base.last_stream_state,
            mtp_logits=mtp_logits,
            mtp_loss=mtp_loss,
            aux_loss=aux_loss,
            indexer_aux_loss=base.indexer_aux_loss,
            hidden_states=base.hidden_states,
            attentions=base.attentions,
            past_key_values=base.past_key_values,
            router_logits=base.router_logits,
            rope_deltas=base.rope_deltas,
        )


# ---------------------------------------------------------------------------
# Multimodal model
# ---------------------------------------------------------------------------


class Qwen4ExpVisionTransformer(Qwen3VisionTransformerPretrainedModel):
    """Qwen4-Exp vision tower — the shared Qwen3-VL tower with the Qwen4 config."""

    config_class = Qwen4ExpVisionConfig


@register_module(TaskType.BASE_MODULE, config=Qwen4ExpConfig, model_type="qwen4_exp")
@register_module(TaskType.VISION_LM, config=Qwen4ExpConfig, model_type="qwen4_exp")
class Qwen4ExpModel(EasyDeLBaseModule):
    """Qwen4-Exp multimodal model: vision tower + hybrid text decoder.

    Checkpoint layout: ``model.visual.*`` / ``model.language_model.*``.
    """

    def __init__(
        self,
        config: Qwen4ExpConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the multimodal model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.visual = (
            None
            if config.language_model_only
            else Qwen4ExpVisionTransformer(
                config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        )
        self.language_model = Qwen4ExpTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def get_input_embeddings(self):
        """Return the token embedding layer."""
        return self.language_model.get_embedding()

    def set_input_embeddings(self, value):
        """Set the token embedding layer."""
        self.language_model.embed_tokens = value

    def set_decoder(self, decoder):
        """Set the text decoder."""
        self.language_model = decoder

    def get_decoder(self):
        """Return the text decoder."""
        return self.language_model

    def get_encoder(self):
        """Return the vision encoder."""
        return self.visual

    def get_rope_index(
        self,
        input_ids: Array,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Array | None = None,
        mm_token_type_ids: Array | None = None,
        segment_ids: Array | None = None,
        position_ids: Array | None = None,
        mask_info: MaskInfo | None = None,
    ) -> tuple[Array, Array]:
        """Compute the 3-row mRoPE position ids for mixed-modality input.

        Reference semantics (Qwen4-Exp): videos carry per-frame timestamp
        separators, so each video grid is first split into per-frame grids;
        grouping is by modality token type (0=text, 1=image, 2=video).
        For text-only packed sequences, resets positions per document when
        ``position_ids``, ``segment_ids``, or a segmented ``mask_info`` is
        supplied.

        Args:
            input_ids: Token ids ``[B, T]``.
            image_grid_thw: Image grids ``[n_images, 3]``.
            video_grid_thw: Video grids ``[n_videos, 3]``.
            attention_mask: Padding mask.
            mm_token_type_ids: Per-token modality ids; derived from the
                placeholder tokens when not given.
            segment_ids: Optional packed-sequence segment IDs ``[B, T]``
                (``-1`` for padding).
            position_ids: Optional precomputed 2-D ``[B, T]`` or 3-D
                ``[3, B, T]`` / ``[4, B, T]`` positions.
            mask_info: Optional :class:`MaskInfo` carrying packed
                ``_q_segment_ids`` or ``q_positions``.

        Returns:
            ``(position_ids, mrope_position_deltas)`` — ``[3, B, T]`` and
            ``[B, 1]``.
        """
        if image_grid_thw is None and video_grid_thw is None:
            zeros_delta = jnp.zeros((input_ids.shape[0], 1), jnp.int32)
            if position_ids is None and mask_info is not None and getattr(mask_info, "q_positions", None) is not None:
                position_ids = mask_info.q_positions
            if position_ids is not None:
                pos_arr = jnp.asarray(position_ids, dtype=jnp.int32)
                if pos_arr.ndim == 2:
                    return jnp.broadcast_to(pos_arr[None, :, :], (3, *pos_arr.shape)), zeros_delta
                if pos_arr.ndim == 3 and pos_arr.shape[0] == 4:
                    return pos_arr[1:], zeros_delta
                return pos_arr, zeros_delta

            if segment_ids is None and mask_info is not None:
                q_seg = getattr(mask_info, "_q_segment_ids", None)
                if q_seg is not None and not getattr(mask_info, "padding_only", False):
                    segment_ids = q_seg

            if segment_ids is not None:
                seg = segment_ids[:, 0, :] if segment_ids.ndim == 3 else segment_ids
                valid = seg >= 0
                if attention_mask is not None:
                    valid = valid & attention_mask.astype(jnp.bool_)
                eff_seg = jnp.where(valid, seg, -1)
                pos_idx = jnp.broadcast_to(jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :], input_ids.shape)
                is_run_start = jnp.concatenate(
                    [jnp.ones((input_ids.shape[0], 1), dtype=jnp.bool_), eff_seg[:, 1:] != eff_seg[:, :-1]],
                    axis=1,
                )
                run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(is_run_start, pos_idx, 0), axis=1)
                pos = jnp.where(valid, pos_idx - run_start, 0)
            elif attention_mask is None:
                pos = jnp.broadcast_to(jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :], input_ids.shape)
            else:
                valid = attention_mask.astype(jnp.bool_)
                pos = jnp.maximum(jnp.cumsum(valid, axis=-1, dtype=jnp.int32) - 1, 0)
                pos = jnp.where(valid, pos, 0)
            return jnp.broadcast_to(pos[None, :, :], (3, *pos.shape)), zeros_delta

        video_grid = None
        if video_grid_thw is not None:
            video_grid = np.asarray(video_grid_thw)
            # Timestamps separate frames: split the video into per-frame grids.
            video_grid = np.repeat(video_grid, video_grid[:, 0], axis=0)
            video_grid[:, 0] = 1
        if mm_token_type_ids is None:
            ids = np.asarray(input_ids)
            mm_token_type_ids = np.zeros_like(ids)
            mm_token_type_ids[ids == self.config.image_token_id] = 1
            mm_token_type_ids[ids == self.config.video_token_id] = 2
        return mrope_position_ids_from_mm_token_types(
            input_ids=np.asarray(input_ids),
            mm_token_type_ids=np.asarray(mm_token_type_ids),
            image_grid_thw=np.asarray(image_grid_thw) if image_grid_thw is not None else None,
            video_grid_thw=video_grid,
            attention_mask=np.asarray(attention_mask) if attention_mask is not None else None,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        )

    def get_image_features(self, pixel_values, image_grid_thw=None, image_max_grid_size=None):
        """Encode images through the vision tower.

        Args:
            pixel_values: Flattened image patches.
            image_grid_thw: Temporal/height/width grid for each image.
            image_max_grid_size: Optional compile-time grid bound.

        Returns:
            Pooled image features.
        """
        if self.visual is None:
            raise ValueError("Image inputs are unavailable when language_model_only=True.")
        if image_grid_thw is not None:
            image_grid_thw = np.asarray(image_grid_thw)
            if image_max_grid_size is None:
                image_max_grid_size = int(image_grid_thw[:, 1:].max())
        # The shared Qwen3 vision tower returns (merged_features, deepstack).
        # Qwen4 uses the merged features; its vision config has no DeepStack.
        features, _deepstack = self.visual(pixel_values, grid_thw=image_grid_thw, max_grid_size=image_max_grid_size)
        return features

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, video_max_grid_size=None):
        """Encode videos through the vision tower.

        Args:
            pixel_values_videos: Flattened video-frame patches.
            video_grid_thw: Temporal/height/width grid for each video.
            video_max_grid_size: Optional compile-time grid bound.

        Returns:
            Pooled video features.
        """
        if self.visual is None:
            raise ValueError("Video inputs are unavailable when language_model_only=True.")
        return self.get_image_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def get_placeholder_mask(self, input_ids, inputs_embeds=None, image_features=None, video_features=None):
        """Boolean placeholder mask for image/video token positions."""
        mask = jnp.zeros(input_ids.shape, jnp.bool_)
        if image_features is not None:
            mask |= input_ids == self.config.image_token_id
        if video_features is not None:
            mask |= input_ids == self.config.video_token_id
        return mask

    def compute_embedding(
        self,
        input_ids,
        *,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        image_max_grid_size=None,
        video_max_grid_size=None,
        image_embeds=None,
        video_embeds=None,
        **kwargs,
    ):
        """Compute text embeddings with visual features merged at placeholders."""
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
            inputs_embeds = self.language_model.embed_tokens(input_ids.astype("i4"))

        if input_ids is None and (image_embeds is not None or video_embeds is not None):
            raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")

        if image_embeds is None and pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)
            if isinstance(image_embeds, tuple):
                image_embeds = jnp.concatenate(list(image_embeds), axis=0)
        if image_embeds is not None:
            inputs_embeds = merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_embeds.astype(inputs_embeds.dtype),
                placeholder_token_id=self.config.image_token_id,
            )

        if video_embeds is None and pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)
            if isinstance(video_embeds, tuple):
                video_embeds = jnp.concatenate(list(video_embeds), axis=0)
        if video_embeds is not None:
            inputs_embeds = merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=video_embeds.astype(inputs_embeds.dtype),
                placeholder_token_id=self.config.video_token_id,
            )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        past_key_values: Qwen4ExpCache | None = None,
        inputs_embeds: Array | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_embeds: Array | None = None,
        video_embeds: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        rope_deltas: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata=None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        **kwargs,
    ) -> Qwen4ExpTextModelOutputWithPast:
        """Multimodal forward: embed (with vision merge) → text decoder.

        Position ids follow the reference: when multimodal grids are present,
        the 3-row mRoPE ids from :meth:`get_rope_index` are used and the
        deltas are tracked for generation.
        """
        has_multimodal_input = any(
            value is not None
            for value in (
                pixel_values,
                pixel_values_videos,
                image_embeds,
                video_embeds,
                image_grid_thw,
                video_grid_thw,
            )
        )
        decoder_input_ids = input_ids
        ple_input_ids = None
        if has_multimodal_input:
            if input_ids is None:
                raise ValueError("input_ids are required for multimodal placeholder merging and PLE.")
            inputs_embeds = self.compute_embedding(
                input_ids,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_embeds=image_embeds,
                video_embeds=video_embeds,
                image_max_grid_size=kwargs.pop("image_max_grid_size", None),
                video_max_grid_size=kwargs.pop("video_max_grid_size", None),
            )
            # The decoder's exclusive input contract requires embeddings only;
            # PLE still consumes the original token IDs through its dedicated path.
            decoder_input_ids = None
            ple_input_ids = input_ids

        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            if input_ids is None:
                raise ValueError("input_ids are required to derive multimodal RoPE positions.")
            if isinstance(input_ids, jax.core.Tracer):
                raise ValueError(
                    "Compiled multimodal Qwen4-Exp forward requires host-precomputed position_ids; "
                    "call get_rope_index before jax.jit and pass the returned rows."
                )
            position_ids, rope_deltas = self.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask)

        outputs = self.language_model(
            input_ids=decoder_input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            ple_input_ids=ple_input_ids,
        )
        # RoPE deltas are explicit call/output state; mutating the module leaks
        # one request's multimodal positions into unrelated batches under JIT.
        outputs.rope_deltas = rope_deltas
        return outputs


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen4ExpConfig, model_type="qwen4_exp")
class Qwen4ExpForConditionalGeneration(BaseVisionLanguageModule[Qwen4ExpModel, Qwen4ExpConfig]):
    """Qwen4-Exp for conditional generation (vision + text + LM head + MTP).

    Checkpoint layout: ``model.{visual,language_model}.*``, ``lm_head.*``,
    ``mtp.*``.
    """

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen4_exp"
    _config_class = Qwen4ExpConfig
    _auto_register = False
    _supports_video = True
    _uses_mrope = True

    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"

    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Qwen4ExpConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the conditional-generation wrapper."""
        super().__init__(
            config=config,
            base_model_class=Qwen4ExpModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=-1,
            vision_feature_select_strategy="default",
            image_token_index=config.image_token_id,
            video_token_index=config.video_token_id,
            spatial_merge_size=config.vision_config.spatial_merge_size,
            router_aux_loss_coef=getattr(config.text_config, "router_aux_loss_coef", 0.001),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            lm_head_bias=False,
        )
        self.vocab_size = config.text_config.vocab_size
        self.mtp = (
            Qwen4ExpMTPHead(config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
            if int(getattr(config.text_config, "mtp_num_hidden_layers", 0)) > 0
            else None
        )

    def get_input_embeddings(self):
        """Return the token embedding layer."""
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        """Set the token embedding layer."""
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        """Set the text decoder."""
        self.model.set_decoder(decoder)

    def get_decoder(self):
        """Return the text decoder."""
        return self.model.get_decoder()

    @property
    def visual(self):
        """Return the vision tower."""
        return self.model.visual

    @property
    def language_model(self):
        """Return the text decoder."""
        return self.model.language_model

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, video_max_grid_size=None):
        """Encode videos via the model.

        Args:
            pixel_values_videos: Flattened video-frame patches.
            video_grid_thw: Temporal/height/width grid for each video.
            video_max_grid_size: Optional compile-time grid bound.

        Returns:
            Pooled video features.
        """
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def get_image_features(self, pixel_values, image_grid_thw=None, image_max_grid_size=None):
        """Encode images via the model.

        Args:
            pixel_values: Flattened image patches.
            image_grid_thw: Temporal/height/width grid for each image.
            image_max_grid_size: Optional compile-time grid bound.

        Returns:
            Pooled image features.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Compute embeddings with multimodal fusion; delegates to the model."""
        return self.model.compute_embedding(input_ids, *args, **kwargs)

    def init_cache(self, batch_size: int, max_length: int, **kwargs):
        """Allocate the Qwen4-Exp hybrid cache via the text model."""
        return self.model.language_model.init_cache(batch_size, max_length, **kwargs)

    def get_operations_cache_view(self) -> dict[int, type]:
        return _qwen4_operations_cache_views(self.config.text_config, super().get_operations_cache_view())

    def init_operations_cache_config(self, *args, **kwargs):
        return _qwen4_operations_cache_configs(
            self.config.text_config, super().init_operations_cache_config(*args, **kwargs)
        )

    def compute_mtp_outputs(
        self,
        last_stream_state: Array,
        next_token_ids: Array,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        mode=None,
        past_key_values: Qwen4ExpCache | None = None,
    ) -> Qwen4ExpMTPOutput | None:
        """Run the MTP head on the main model's pre-collapse streams.

        Args:
            last_stream_state: Pre-collapse streams from the main forward.
            next_token_ids: Ground-truth next tokens (caller shifts).
            mask_info: Reused mask info.
            position_ids: Reused mRoPE rows.
            mode: Runtime mode.

        Returns:
            The MTP output, or ``None`` when the head is disabled.
        """
        return _qwen4_mtp_outputs(
            self.mtp,
            self.model.language_model,
            last_stream_state,
            next_token_ids,
            mask_info,
            position_ids,
            mode,
            past_key_values,
        )

    def compute_mtp_logits(self, mtp_output: Qwen4ExpMTPOutput) -> Array:
        """Project the MTP hidden state with the shared LM head."""
        return self.apply_lm_head(mtp_output.last_hidden_state)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Float[Array, "batch channels height width"] | None = None,
        pixel_values_videos: Float[Array, "..."] | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: Qwen4ExpCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        labels: Int[Array, "batch seq_len"] | None = None,
        **kwargs,
    ):
        """Multimodal forward with MTP loss folded into the trainer aux channel.

        The shared VLM forward already scales the backbone's indexer KL once via ``compute_aux_loss``;
        this override adds only the separate MTP objective (chunked when ``apply_lm_head=False``).
        """
        if (
            position_ids is None
            and input_ids is not None
            and (image_grid_thw is not None or video_grid_thw is not None)
            and not isinstance(input_ids, jax.core.Tracer)
        ):
            position_ids, kwargs["rope_deltas"] = self.model.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
            )
        outputs = super().forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )
        mtp_logits, mtp_loss = _qwen4_mtp_training_outputs(
            self,
            self.config.text_config,
            outputs.last_stream_state,
            input_ids,
            labels,
            inputs_embeds,
            attention_mask,
            mask_info,
            position_ids,
            mode,
            past_key_values,
            cache_metadata,
            self.compute_mtp_logits,
            Qwen4ExpForCausalLM.compute_mtp_loss,
            apply_lm_head=apply_lm_head,
        )
        if mtp_loss is None:
            return outputs
        aux_loss = mtp_loss if outputs.aux_loss is None else outputs.aux_loss + mtp_loss
        return outputs.replace(aux_loss=aux_loss, mtp_logits=mtp_logits, mtp_loss=mtp_loss)


__all__ = [
    "Qwen4ExpAttention",
    "Qwen4ExpCache",
    "Qwen4ExpCausalLMOutputWithPast",
    "Qwen4ExpConfig",
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpGatedDeltaNet",
    "Qwen4ExpLinearView",
    "Qwen4ExpMLP",
    "Qwen4ExpMLPStack",
    "Qwen4ExpMTPHead",
    "Qwen4ExpMTPLayer",
    "Qwen4ExpMTPOutput",
    "Qwen4ExpModel",
    "Qwen4ExpPLELayer",
    "Qwen4ExpQSAView",
    "Qwen4ExpRMSNorm",
    "Qwen4ExpSparseMoeBlock",
    "Qwen4ExpTextConfig",
    "Qwen4ExpTextModel",
    "Qwen4ExpTextModelOutputWithPast",
    "Qwen4ExpVisionConfig",
    "Qwen4ExpVisionTransformer",
]
