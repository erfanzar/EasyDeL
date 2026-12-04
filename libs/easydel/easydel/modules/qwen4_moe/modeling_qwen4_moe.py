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

"""Qwen4-MoE — multimodal hybrid GatedDeltaNet / Qwen Sparse Attention MoE model.

Implements the official Hugging Face ``transformers`` v5.26.0 ``qwen4_moe``
architecture and checkpoint layout on top of EasyDeL's
shared layers and caches:

- **Linear attention (GatedDeltaNet):** :class:`Qwen4MoeGatedDeltaNet` wraps
  :class:`Qwen3NextLinearAttention` with ``output_gate_activation`` and
  ``state_dtype`` forwarded directly to ``super().__init__``.
- **Indexed sparse attention (QSA):** :class:`Qwen4MoeAttention` extends
  :class:`Qwen3NextFullAttention` with :class:`BlockTopKIndexer` and delegates
  all selection, paged KV writes, gathered attention, and distillation loss to
  :mod:`easydel.layers.indexer`.
- **Sparse MoE & dense MLP fallback:** :class:`Qwen4MoeSparseMoeBlock` composes
  standalone :class:`TopKRouter`, :class:`GatedMoEExperts` (``fusion_mode="fused"``),
  and :class:`GatedMLP` + gated shared-expert projection; layers listed in
  ``mlp_only_layers`` use :class:`GatedMLP`.
- **Hyper-connections & PLE:** Shared :class:`GatedResidual`,
  :func:`expand_streams`, :func:`inject_streams`, and :class:`PLELayer`.
- **Caches:** Shared :class:`QSAHybridCache`, :class:`QSACacheView`,
  :class:`PagedQSACacheView`, :class:`PLELinearCacheView`, and
  :class:`PLEOperationsLinearView` from :mod:`easydel.caching.qsa`.
- **Vision tower & MTP:** :class:`Qwen4MoeVisionModel` reuses
  :class:`Qwen3VisionTransformerPretrainedModel`; :class:`Qwen4MoeMTPHead`
  supports multi-token prediction layers with both ``"indexed_attention"`` and
  ``"linear_attention"`` schedules.
"""

from __future__ import annotations

import typing as tp
from typing import ClassVar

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
    PLEOperationsLinearView,
    QSAHybridCache,
    adapt_qsa_ple_operations_cache_views,
    attach_qsa_ple_operations_cache_configs,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    DecoderLayerOutput,
    ModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import auto_remat
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    Embed,
    GatedMoEExperts,
    GatedResidual,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    TopKRouter,
    expand_streams,
    inject_streams,
)
from easydel.layers.compressed_window import packed_row_of_token
from easydel.layers.embeddings import PLELayer
from easydel.layers.indexer import (
    BlockTopKIndexer,
    block_sparse_attention,
    qsa_decode_gather_attention,
    qsa_indexer_distillation_loss,
    qsa_paged_gather_attention,
    qsa_prepare_cached_attention,
    qsa_write_v3_paged_kv,
    warn_unsupported_scoring_kernel,
)
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import lowfloats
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
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .qwen4_moe_configuration import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig

logger = get_logger(__name__)

QWEN4_MOE_INDEXED_ATTENTION: tp.Final[str] = "indexed_attention"
QWEN4_MOE_FP32_PARAM_PATTERNS: tp.Final[tuple[str, ...]] = ("A_log", "dt_bias")

# Drop the three deterministic persistent PLE buffers stored in HF checkpoints
# (recomputed deterministically from ``seed`` and ``ngram_vocab_size_base`` in NGramEmbed).
_DROP_PLE_BUFFERS_RULE = Map(
    r".*\.ple_embedding\.(?:layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$",
    None,
)

QWEN4_MOE_VLM_KEY_RULES = KeyRuleSet(
    [
        _DROP_PLE_BUFFERS_RULE,
    ],
    otherwise=KEEP,
    name="qwen4_moe_vlm",
)

QWEN4_MOE_MODEL_KEY_RULES = KeyRuleSet(
    [
        _DROP_PLE_BUFFERS_RULE,
        Map(r"^lm_head\..*", None),
        Map(r"^mtp\..*", None),
        Rewrite(r"^model\.", ""),
    ],
    otherwise=KEEP,
    name="qwen4_moe_model",
)

QWEN4_MOE_CAUSAL_LM_KEY_RULES = KeyRuleSet(
    [
        _DROP_PLE_BUFFERS_RULE,
        Map(r"^model\.visual\..*", None),
        Rewrite(r"^model\.language_model\.", "model."),
    ],
    otherwise=KEEP,
    name="qwen4_moe_causal_lm",
)

QWEN4_MOE_TEXT_KEY_RULES = KeyRuleSet(
    [
        _DROP_PLE_BUFFERS_RULE,
        Map(r"^model\.visual\..*", None),
        Map(r"^lm_head\..*", None),
        Map(r"^mtp\..*", None),
        Rewrite(r"^(?:model\.language_model|model)\.", ""),
    ],
    otherwise=KEEP,
    name="qwen4_moe_text",
)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


@auto_pytree
class Qwen4MoeAttentionOutput(AttentionLayerOutput):
    """QSA attention output carrying an optional unscaled indexer KL loss."""

    indexer_aux_loss: Array | None = None


@auto_pytree
class Qwen4MoeDecoderOutput(DecoderLayerOutput):
    """Decoder layer output carrying an optional unscaled indexer KL loss."""

    indexer_aux_loss: Array | None = None


@auto_pytree
class Qwen4MoeMTPOutput:
    """Output of the Qwen4-MoE Multi-Token Prediction (MTP) head."""

    last_hidden_state: Float[Array, "batch seq hidden"]
    past_key_values: QSAHybridCache | None = None


@auto_pytree
class Qwen4MoeTextModelOutputWithPast(ModelOutput):
    """Text-backbone output carrying both collapsed states and pre-collapse streams.

    Attributes:
        last_hidden_state: Collapsed hidden states ``[B, S, hidden]``.
        last_stream_state: Pre-collapse hyper-connection streams
            ``[B, S, hc_count * hidden]`` consumed by the MTP head.
        hidden_states: Optional tuple of per-layer stream tensors plus final
            collapsed states.
        attentions: Optional tuple of per-layer attention weights (``None`` for
            linear-attention layers).
        past_key_values: Updated hybrid/operations cache container.
        router_logits: Optional tuple of per-layer MoE router logits.
        rope_deltas: Optional mRoPE position deltas ``[B, 1]`` for multimodal
            generation.
        indexer_aux_loss: Unscaled sum of decoder layers' QSA indexer KL terms,
            or ``None`` when disabled or cached.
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
class Qwen4MoeCausalLMOutputWithPast(ModelOutput):
    """Causal-LM output with MoE router logits, MTP outputs, and mRoPE deltas."""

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
# Operations cache mixin (zero bespoke BaseCache subclasses)
# ---------------------------------------------------------------------------


class _Qwen4MoeOperationsCacheMixin:
    """Adapt operation-selected cache views and configs for QSA and PLE layers."""

    def get_operations_cache_view(self) -> dict[int, type]:
        """Map QSA layers to :class:`PagedQSACacheView` and PLE layers to :class:`PLEOperationsLinearView`."""
        return adapt_qsa_ple_operations_cache_views(
            self.config.get_text_config(),
            super().get_operations_cache_view(),
        )

    def init_operations_cache_config(self, *args, **kwargs):
        """Attach QSA indexer and PLE buffer dimensions to operation cache configs."""
        return attach_qsa_ple_operations_cache_configs(
            self.config.get_text_config(),
            super().init_operations_cache_config(*args, **kwargs),
        )


# ---------------------------------------------------------------------------
# GatedDeltaNet (linear_attention layers)
# ---------------------------------------------------------------------------


class Qwen4MoeGatedDeltaNet(Qwen3NextLinearAttention):
    """Qwen4-MoE GatedDeltaNet linear-attention block.

    Inherits ``esurge_recurrent_slot_contract = "slots"`` and all split /
    merged-split checkpoint reform rules from :class:`Qwen3NextLinearAttention`,
    forwarding ``config.resolved_output_gate_type`` and ``config.mamba_ssm_dtype``
    in a single ``super().__init__`` call.
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the GatedDeltaNet linear-attention layer.

        Args:
            config: Qwen4-MoE text configuration.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
            layer_idx: Zero-indexed decoder layer index.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            output_gate_activation=config.resolved_output_gate_type,
            state_dtype=jnp.dtype(config.mamba_ssm_dtype),
        )


# ---------------------------------------------------------------------------
# Indexed sparse attention (QSA)
# ---------------------------------------------------------------------------


class Qwen4MoeAttention(Qwen3NextFullAttention):
    """Qwen4-MoE indexed full-attention block with QSA block-top-k selection.

    Extends :class:`Qwen3NextFullAttention` (fused Q+gate/K/V projection,
    per-head zero-centred QK RMSNorm, partial interleaved mRoPE, sigmoid output
    gate) with :class:`BlockTopKIndexer` and shared QSA selection, paged KV
    write, gathered attention, and distillation helpers from
    :mod:`easydel.layers.indexer`.
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        rope_theta: float | None = None,
    ):
        """Initialize the Qwen4-MoE indexed attention layer.

        Args:
            config: Qwen4-MoE text configuration.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
            layer_idx: Zero-indexed layer index.
            rope_theta: Optional RoPE base override (used by MTP layers when
                ``config.mtp["rope_theta"]`` differs from ``config.rope_theta``).
        """
        self._rope_theta = float(config.rope_theta if rope_theta is None else rope_theta)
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
            self.indexer.mesh_source = config
            warn_unsupported_scoring_kernel(config, "Qwen4-MoE block-top-k")

    def _create_rotary(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype):
        """Build the partial mRoPE module respecting per-layer ``rope_theta``."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=self._rope_theta,
        )

    def _create_q_norm(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        """Build the shared zero-centred fp32-reduction RMSNorm for query heads."""
        del dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

    def _create_k_norm(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        """Build the shared zero-centred fp32-reduction RMSNorm for key heads."""
        del dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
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
    ) -> Qwen4MoeAttentionOutput:
        """Run Qwen4-MoE sparse or dense attention with optional QSA block selection.

        Args:
            hidden_states: Input activations ``[B, T, hidden_size]``.
            mask_info: Optional attention mask / packed-segment container.
            position_ids: Position IDs ``[B, T]`` or 3-row mRoPE ``[3, B, T]``.
            mode: Runtime execution mode (train, prefill, or decode).
            cache_view: Optional KV / QSA cache view (dense or paged).
            cache_metadata: Optional cache metadata.
            output_attentions: Whether to return per-head attention weights.
            frequencies: Optional precomputed RoPE frequency table (ignored when
                this layer uses a custom ``rope_theta`` override).

        Returns:
            :class:`Qwen4MoeAttentionOutput` containing projected activations,
            optional attention weights, updated cache view, and optional
            unscaled indexer KL distillation loss.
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
        cache_view = qsa_state.cache_view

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
        effective_frequencies = None if self._rope_theta != float(self.config.rope_theta) else frequencies
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, effective_frequencies)

        indexer_aux_loss = None
        if qsa_state.indexer_aux_active:
            indexer_aux_loss = qsa_indexer_distillation_loss(
                self.indexer,
                query_states,
                key_states,
                qsa_state.score_proxy,
                mask_info,
                softmax_scale=self.attention_performer.softmax_scale,
                sinks=softmax_aux,
                precision=self.precision,
            )

        attention_weights = None
        if qsa_state.block_selection is not None:
            softmax_dtype = self.attention_performer.metadata.runtime_softmax_dtype
            attn_output = block_sparse_attention(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                block_starts=qsa_state.block_selection.block_starts,
                block_size=self.indexer.compress_ratio,
                softmax_scale=self.attention_performer.softmax_scale,
                selected_block_scores=qsa_state.block_selection.selected_scores,
                tail_indices=qsa_state.block_selection.tail_indices,
                causal=self.causal,
                q_phys_indices=qsa_state.block_selection.q_indices,
                key_valid=qsa_state.block_selection.visible,
                q_segment_ids=qsa_state.block_selection.q_segment_ids,
                kv_segment_ids=qsa_state.block_selection.kv_segment_ids,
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

            if qsa_state.paged_selected is not None and softmax_aux is None:
                cache_view = qsa_write_v3_paged_kv(key_states, value_states, cache_view, cache_metadata)
                attn_output = qsa_paged_gather_attention(
                    query_states,
                    cache_view,
                    cache_metadata,
                    qsa_state.paged_selected,
                    head_dim=self.head_dim,
                    num_heads=self.num_heads,
                    softmax_scale=self.attention_performer.softmax_scale,
                    mask_info=mask_info,
                    bias=None if init_attention_bias is None else init_attention_bias(),
                    precision=self.precision,
                )
            elif qsa_state.selected is not None and softmax_aux is None:
                attn_output = qsa_decode_gather_attention(
                    query_states,
                    key_states,
                    value_states,
                    qsa_state.selected,
                    head_dim=self.head_dim,
                    num_heads=self.num_heads,
                    softmax_scale=self.attention_performer.softmax_scale,
                    mask_info=mask_info,
                    bias=None if init_attention_bias is None else init_attention_bias(),
                    precision=self.precision,
                )
            else:
                bias = qsa_state.indexer_bias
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

        return Qwen4MoeAttentionOutput(
            attention_output=attn_output,
            attention_weight=attention_weights if output_attentions else None,
            cache_view=cache_view,
            indexer_aux_loss=indexer_aux_loss,
        )


# ---------------------------------------------------------------------------
# Sparse MoE block (shared TopKRouter + GatedMoEExperts + GatedMLP)
# ---------------------------------------------------------------------------


class Qwen4MoeSparseMoeBlock(BaseMoeModule):
    """Qwen4-MoE sparse Mixture-of-Experts block with gated shared expert.

    Composes three shared EasyDeL primitives without model-local forks:

    - ``gate``: Standalone :class:`TopKRouter` (never quantized by ``EasyQuantizer``).
    - ``experts``: :class:`GatedMoEExperts` (``fusion_mode="fused"``) supporting
      the pre-fused 3-D ``experts.{gate_up_proj,down_proj}`` checkpoint layout
      as well as consolidated per-expert checkpoints.
    - ``shared_expert`` + ``shared_expert_gate``: Shared :class:`GatedMLP`
      (``source_is_fused=False``) gated by ``sigmoid(shared_expert_gate(x))``.
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen4-MoE sparse MoE block.

        Args:
            config: Qwen4-MoE text configuration.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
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

        self.gate = TopKRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=False,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.experts = GatedMoEExperts(
            config=config,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            fusion_mode="fused",
            rngs=rngs,
        )
        self.shared_expert = GatedMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            source_is_fused=False,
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
        """Renormalize selected top-k router probabilities, including top-1."""
        return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        *,
        post_write_gate: Float[Array, "batch seq_len hc"] | None = None,
    ) -> tuple[Array, Array]:
        """Route tokens across experts and add the gated shared expert output.

        Args:
            hidden_states: Input activations ``[B, T, hidden_size]``.
            post_write_gate: Optional hyper-connection write gate fused into
                chunked MoE backward passes when running outside MPMD.

        Returns:
            Tuple ``(output, router_logits)``.
        """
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
# Decoder layer
# ---------------------------------------------------------------------------


class Qwen4MoeDecoderLayer(spx.Module):
    """Single Qwen4-MoE decoder block operating on flattened hyper-connection streams.

    Executes optional PLE n-gram injection, hyper-connection gated read/write
    around GDN or QSA attention, and hyper-connection gated read/write around
    either :class:`Qwen4MoeSparseMoeBlock` or dense :class:`GatedMLP` (for
    layers listed in ``config.mlp_only_layers``).
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize the decoder layer.

        Args:
            config: Qwen4-MoE text configuration.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
            layer_idx: Zero-indexed decoder layer index.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx

        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        if self.is_full_attention:
            self.self_attn = Qwen4MoeAttention(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )
        else:
            self.linear_attn = Qwen4MoeGatedDeltaNet(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )

        self.is_moe = config.is_moe_layer(layer_idx)
        if self.is_moe:
            self.mlp = Qwen4MoeSparseMoeBlock(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        else:
            self.mlp = GatedMLP(
                config=config,
                intermediate_size=config.intermediate_size,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                source_is_fused=False,
                rngs=rngs,
            )

        ple_layer_index = config.ple_layer_indices_0based.get(layer_idx)
        self.ple = (
            PLELayer(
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
    ) -> Qwen4MoeDecoderOutput:
        """Run one Qwen4-MoE decoder layer over flattened hyper-connection streams.

        Args:
            hidden_states: Residual streams ``[B, T, hc_count * hidden_size]``.
            mask_info: Optional attention mask / segment metadata.
            position_ids: Position IDs ``[B, T]`` or ``[3, B, T]``.
            mode: Runtime execution mode (train, prefill, or decode).
            cache_view: Per-layer cache view (QSA, linear, or eSurge operations view).
            cache_metadata: Optional cache metadata.
            output_attentions: Whether to return attention weights.
            output_router_logits: Whether to return MoE router logits.
            frequencies: Optional RoPE frequency cache.
            ple_input_ids: Token IDs (with padding replaced by EOS) for PLE layers.
            conv_mask: Optional boolean padding mask for PLE / linear conv.
            segment_ids: Optional packed-document segment IDs.

        Returns:
            :class:`Qwen4MoeDecoderOutput` containing updated streams, optional
            attention weights, optional router logits, updated cache view, and
            optional unscaled QSA indexer KL loss.
        """
        new_cache_view = cache_view
        if self.ple is not None:
            meta = getattr(cache_metadata, "ragged", None) or cache_metadata
            packed_qsl = (
                getattr(meta, "query_start_loc", None) if isinstance(cache_view, PLEOperationsLinearView) else None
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
                    ple_segment_context=jnp.where(segment_context[safe_slots] >= 0, request_rows[:, None], -1),
                    ple_conv_state=conv_state[safe_slots],
                )
                ple_out = jnp.where(packed_valid[None, :, None], ple_out.reshape(hidden_states.shape), 0)

                def _scatter_decode(pool, values):
                    target = jnp.where(packed_valid & (slots >= 0), slots, pool.shape[0])
                    return pool.at[target].set(values, mode="drop")

                new_context = _scatter_decode(token_context, row_context)
                new_ple_conv = _scatter_decode(conv_state, row_conv)
                new_segment_context = _scatter_decode(segment_context, row_segments)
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
        if self.is_moe:
            mlp_output, router_logits = self.mlp(
                mixed,
                post_write_gate=self.mlp_hyper_connection.fused_post_write_gate(
                    hyper_input, injection, mesh=self.config.mesh
                ),
            )
        else:
            mlp_output = self.mlp(mixed)
            router_logits = None
        hidden_states = inject_streams(hyper_input, mlp_output, injection)

        return Qwen4MoeDecoderOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=new_cache_view,
            indexer_aux_loss=getattr(attn_outputs, "indexer_aux_loss", None),
        )


# ---------------------------------------------------------------------------
# Runtime helpers & Multi-Token Prediction (MTP) head
# ---------------------------------------------------------------------------


def _is_training_call(mode, past_key_values, cache_metadata) -> bool:
    """Return ``True`` only for stateless or explicit training calls."""
    return mode == common_types.MODE_TRAIN or (mode is None and past_key_values is None and cache_metadata is None)


def _resolve_runtime_mode(mode, sequence_length: int, has_cache: bool):
    """Resolve train, prefill, or decode mode without misclassifying cached steps."""
    if mode is not None:
        return mode
    if not has_cache:
        return common_types.MODE_TRAIN
    return common_types.MODE_DECODE if sequence_length == 1 else common_types.MODE_PREFILL


def _resolve_mtp_context(
    input_ids: Array | None,
    inputs_embeds: Array | None,
    attention_mask: Array | None,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
) -> tuple[MaskInfo, Array]:
    """Derive ``(mask_info, mrope_position_ids)`` for the MTP draft head."""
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
    """Shift input IDs left by one token without crossing packed document boundaries."""
    next_ids = jnp.concatenate([input_ids[:, 1:], jnp.zeros((input_ids.shape[0], 1), input_ids.dtype)], axis=-1)
    segments = getattr(mask_info, "_q_segment_ids", None)
    if segments is None:
        return next_ids, None
    if segments.ndim == 3:
        segments = segments[:, 0, :]
    next_segments = jnp.concatenate([segments[:, 1:], jnp.full((segments.shape[0], 1), -1, segments.dtype)], axis=-1)
    next_ids = jnp.where((segments >= 0) & (next_segments == segments), next_ids, 0)
    return next_ids, segments


def _mtp_shifted_labels(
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


class Qwen4MoeMTPLayer(spx.Module):
    """Single Qwen4-MoE MTP layer (indexed or linear attention + MoE over hyper-connections)."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        layer_type: str = QWEN4_MOE_INDEXED_ATTENTION,
        rope_theta: float | None = None,
        rngs: spx.Rngs,
    ):
        """Initialize one MTP transformer block.

        Args:
            config: Qwen4-MoE text configuration.
            layer_idx: Zero-indexed MTP layer index (local to the MTP cache namespace).
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            layer_type: Attention type for this MTP layer (``"indexed_attention"``
                or ``"linear_attention"``). Defaults to ``"indexed_attention"``.
            rope_theta: Optional RoPE base override from ``config.mtp``.
            rngs: SpecTrax random number generators.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.is_full_attention = layer_type == QWEN4_MOE_INDEXED_ATTENTION
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        if self.is_full_attention:
            self.self_attn = Qwen4MoeAttention(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
                rope_theta=rope_theta,
            )
        else:
            self.linear_attn = Qwen4MoeGatedDeltaNet(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )

        self.mlp = Qwen4MoeSparseMoeBlock(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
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
        """Run one MTP layer over flattened hyper-connection streams."""
        mixed, hyper_input, injection = self.attn_hyper_connection(hidden_states)
        if self.is_full_attention:
            attn_outputs = self.self_attn(
                mixed,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                False,
                frequencies,
            )
        else:
            attn_outputs = self.linear_attn(
                mixed,
                mask_info,
                cache_view,
                cache_metadata,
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


class Qwen4MoeMTPHead(spx.Module):
    """Qwen4-MoE Multi-Token Prediction (MTP) head.

    Matches the ``mtp.*`` weights in Qwen4-MoE checkpoints: collapses the
    backbone's pre-collapse hyper-connection streams through
    ``pre_fc_norm_hidden``, fuses with ``pre_fc_norm_embedding(next_token_embeds)``
    via ``fc_hidden`` and ``fc_embedding``, expands back to ``hc_count`` streams,
    applies ``mtp_num_hidden_layers`` MTP layers respecting ``mtp_layer_types``
    and ``mtp["rope_theta"]``, and collapses through ``hyper_connection_mixer``.
    """

    #: Keeps the MTP head's local cache outside the main decoder's operation-cache discovery.
    owns_operation_cache: ClassVar[bool] = True

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen4-MoE MTP head.

        Args:
            config: Qwen4-MoE text configuration with ``mtp_num_hidden_layers >= 1``.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.

        Raises:
            ValueError: If ``config.mtp_num_hidden_layers < 1``.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        num_layers = int(getattr(config, "mtp_num_hidden_layers", 0))
        if num_layers < 1:
            raise ValueError("Qwen4MoeMTPHead requires mtp_num_hidden_layers >= 1.")
        self.num_mtp_layers = num_layers

        raw_layer_types = getattr(config, "mtp_layer_types", None)
        if raw_layer_types is not None and len(raw_layer_types) == num_layers:
            self.mtp_layer_types: tuple[str, ...] = tuple(raw_layer_types)
        else:
            self.mtp_layer_types = (QWEN4_MOE_INDEXED_ATTENTION,) * num_layers

        mtp_cfg = getattr(config, "mtp", None) or {}
        mtp_rope_theta = mtp_cfg.get("rope_theta")
        self.mtp_rope_theta: float | None = None if mtp_rope_theta is None else float(mtp_rope_theta)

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
        self.pre_fc_norm_embedding = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        self.pre_fc_norm_hidden = RMSNorm(
            config.hidden_size * config.hc_count,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=config.hidden_size,
            kernel_init=jax.nn.initializers.zeros,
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
            Qwen4MoeMTPLayer,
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
                    layer_type=self.mtp_layer_types[i],
                    rope_theta=self.mtp_rope_theta,
                    rngs=rngs,
                )
                for i in range(num_layers)
            ]
        )

    def init_cache(self, batch_size: int, max_length: int) -> QSAHybridCache:
        """Allocate an MTP-local hybrid cache matching ``self.mtp_layer_types``."""
        config = self.config
        transformer_config = TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=self.num_mtp_layers,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            key_heads=config.num_key_value_heads,
            value_heads=config.num_key_value_heads,
            key_dim=config.head_dim,
            value_dim=config.head_dim,
        )
        mapped_types = tuple(
            "full_attention" if lt == QWEN4_MOE_INDEXED_ATTENTION else "linear_attention" for lt in self.mtp_layer_types
        )
        hybrid_config = HybridCacheConfig.create(
            num_hidden_layers=self.num_mtp_layers,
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
        qsa_layers = tuple(i for i, lt in enumerate(self.mtp_layer_types) if lt == QWEN4_MOE_INDEXED_ATTENTION)
        max_blocks = (
            (max_length + config.indexer_compress_ratio - 1) // config.indexer_compress_ratio
            if config.qsa_enabled
            else 0
        )
        return QSAHybridCache.init_cache(
            transformer_config=transformer_config,
            hybrid_config=hybrid_config,
            qsa_layers=qsa_layers,
            indexer_head_dim=config.indexer_head_dim or 0,
            indexer_max_blocks=max_blocks,
            ple_layers=(),
            ple_conv_dim=0,
            ple_conv_state_len=0,
            ple_context_len=0,
            dtype=self.dtype,
            recurrent_dtype=jnp.dtype(config.mamba_ssm_dtype),
            mesh=config.mesh,
            runtime_sharding_resolver=config.runtime_sharding_resolver,
        )

    def forward(
        self,
        prev_stream_state: Float[Array, "batch seq hc*hidden"],
        next_token_embeds: Float[Array, "batch seq hidden"],
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: QSAHybridCache | None = None,
        cache_metadata=None,
        frequencies: Array | None = None,
    ) -> Qwen4MoeMTPOutput:
        """Fuse pre-collapse backbone streams with next-token embeddings and run MTP layers.

        Args:
            prev_stream_state: Backbone pre-collapse residual streams ``[B, S, hc * hidden]``.
            next_token_embeds: Next-token embeddings ``[B, S, hidden]``.
            mask_info: Optional causal mask / segment container.
            position_ids: Optional position IDs ``[B, S]`` or ``[3, B, S]``.
            mode: Optional runtime execution mode.
            past_key_values: Optional MTP-local cache.
            cache_metadata: Optional cache metadata.
            frequencies: Optional precomputed RoPE frequency table.

        Returns:
            :class:`Qwen4MoeMTPOutput` carrying collapsed hidden states and
            updated MTP cache views.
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
        return Qwen4MoeMTPOutput(
            last_hidden_state=checkpoint_name(collapsed, "mtp_output"),
            past_key_values=QSAHybridCache(views=new_views) if new_views else None,
        )


def _run_mtp_outputs(
    mtp: Qwen4MoeMTPHead | None,
    text_model: Qwen4MoeTextModel,
    last_stream_state: Array,
    next_token_ids: Array,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
    mode,
    past_key_values: QSAHybridCache | None,
) -> Qwen4MoeMTPOutput | None:
    """Run the MTP head with shared text embeddings and runtime RoPE defaults."""
    if mtp is None:
        return None
    if mtp.embed_tokens is None and text_model._pipeline_stage_regions_enabled():
        raise ValueError(
            "Qwen4Moe MTP training under pipeline parallelism (pp > 1) requires "
            "`mtp_use_dedicated_embeddings=True` so the final-stage MTP head does not "
            "reference stage-0 `embed_tokens` across MPMD pipeline stages."
        )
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
        frequencies=text_model._runtime_frequencies(),
        past_key_values=past_key_values,
    )


def _run_mtp_training_outputs(
    wrapper,
    text_config: Qwen4MoeTextConfig,
    last_stream_state: Array | None,
    input_ids: Array | None,
    labels: Array | None,
    inputs_embeds: Array | None,
    attention_mask: Array | None,
    mask_info: MaskInfo | None,
    position_ids: Array | None,
    mode,
    past_key_values,
    cache_metadata,
    project_mtp,
    compute_loss,
    *,
    apply_lm_head: bool = True,
    loss_config=None,
) -> tuple[Array | None, Array | None]:
    """Compute optional MTP logits and scaled cross-entropy loss during training.

    When ``apply_lm_head=False`` (chunked trainer loss path), evaluates MTP
    cross-entropy through :func:`causal_lm_loss_chunked_lm_head` so a full
    ``[B, L, V]`` logit tensor is never materialized.
    """
    coef = float(getattr(text_config, "mtp_loss_coef", 0.0))
    if (
        wrapper.mtp is None
        or input_ids is None
        or last_stream_state is None
        or coef <= 0.0
        or not _is_training_call(mode, past_key_values, cache_metadata)
    ):
        return None, None
    mtp_mask_info, mtp_position_ids = _resolve_mtp_context(
        input_ids, inputs_embeds, attention_mask, mask_info, position_ids
    )
    next_ids, mtp_segments = _packed_mtp_next_ids(input_ids, mtp_mask_info)
    mtp_out = wrapper.compute_mtp_outputs(
        last_stream_state,
        next_ids,
        mask_info=mtp_mask_info,
        position_ids=mtp_position_ids,
        mode=mode,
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

    shifted_labels = _mtp_shifted_labels(mtp_targets, attention_mask, mtp_segments)
    hidden = mtp_out.last_hidden_state
    if hasattr(wrapper, "prepare_lm_head_inputs"):
        hidden = wrapper.prepare_lm_head_inputs(hidden)
    lm_head_fn = wrapper.make_lm_head_fn() if hasattr(wrapper, "make_lm_head_fn") else wrapper.compute_lm_logits
    vocab_size = int(getattr(text_config, "vocab_size", getattr(wrapper.config, "vocab_size", 0)))
    caller_loss_config = (
        loss_config
        if loss_config is not None
        else (
            get_active_loss_config()
            or getattr(wrapper, "loss_config", None)
            or getattr(wrapper.config, "loss_config", None)
            or getattr(text_config, "loss_config", None)
        )
    )
    chunk_size = getattr(wrapper.config, "lmhead_chunksize", None)
    if chunk_size is None:
        chunk_size = getattr(text_config, "lmhead_chunksize", None)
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
# Text backbone
# ---------------------------------------------------------------------------


@register_module(TaskType.BASE_MODULE, config=Qwen4MoeTextConfig, model_type="qwen4_moe_text")
class Qwen4MoeTextModel(_Qwen4MoeOperationsCacheMixin, EasyDeLBaseModule):
    """Qwen4-MoE text decoder: hybrid GDN/QSA MoE over hyper-connection streams.

    ``hyper_connection_mixer`` (a combine-less :class:`GatedResidual`) collapses
    the ``hc_count`` streams and serves as the final normalization layer.
    """

    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_TEXT_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen4-MoE text decoder.

        Args:
            config: Qwen4-MoE text configuration.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
        assert isinstance(config, Qwen4MoeTextConfig), (
            f"expected config to be of type Qwen4MoeTextConfig but got {type(config)}"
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
            Qwen4MoeDecoderLayer,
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

    def _runtime_frequencies(self):
        """Return precomputed RoPE frequencies only when scaled RoPE needs a table.

        Default / mRoPE configurations compute float32 ``(cos, sin)`` on the fly
        inside :class:`MultiModalRotaryEmbedding` when ``frequencies=None``,
        avoiding an eager ``[max_position_embeddings, rotary_dim]`` allocation
        (256 MB at 1M context).
        """
        rope_params = getattr(self.config, "rope_parameters", None) or {}
        rope_type = rope_params.get("rope_type", "default")
        has_mrope = rope_params.get("mrope_section") is not None
        if rope_type in ("default", "mrope") and has_mrope:
            return None
        return self.frequencies

    def build_cache_configs(
        self,
        batch_size: int,
        max_length: int,
    ) -> tuple[TransformerCacheConfig, HybridCacheConfig, dict[str, tp.Any]]:
        """Assemble QSA/linear cache metadata for generation.

        Args:
            batch_size: Generation batch size.
            max_length: Maximum cached sequence length.

        Returns:
            Tuple ``(transformer_config, hybrid_config, extras)`` consumed by
            :meth:`QSAHybridCache.init_cache`.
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
        mapped_types = tuple(
            "full_attention" if lt == QWEN4_MOE_INDEXED_ATTENTION else "linear_attention" for lt in config.layer_types
        )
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
        extras: dict[str, tp.Any] = dict(
            qsa_layers=tuple(i for i, lt in enumerate(config.layer_types) if lt == QWEN4_MOE_INDEXED_ATTENTION),
            indexer_head_dim=config.indexer_head_dim or 0,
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

    def init_cache(self, batch_size: int, max_length: int, **kwargs) -> QSAHybridCache:
        """Allocate the hybrid generation cache (QSA KV + indexer + GDN + PLE)."""
        del kwargs
        transformer_config, hybrid_config, extras = self.build_cache_configs(batch_size, max_length)
        return QSAHybridCache.init_cache(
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
        past_key_values: QSAHybridCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        ple_input_ids: Int[Array, "batch seq_len"] | None = None,
    ) -> Qwen4MoeTextModelOutputWithPast:
        """Run the Qwen4-MoE text decoder stack over hyper-connection streams.

        Args:
            input_ids: Token IDs ``[B, T]``.
            inputs_embeds: Precomputed embeddings ``[B, T, hidden_size]``
                (mutually exclusive with ``input_ids``).
            attention_mask: Optional padding mask ``[B, T]``.
            mask_info: Optional advanced mask / segment container.
            position_ids: Optional ``[B, T]``, ``[3, B, T]``, or ``[4, B, T]``
                position IDs.
            mode: Optional runtime execution mode.
            past_key_values: Optional hybrid or operations cache.
            cache_metadata: Optional cache metadata.
            output_attentions: Whether to collect per-layer attention weights.
            output_hidden_states: Whether to collect intermediate stream states.
            output_router_logits: Whether to collect per-layer MoE router logits.
            ple_input_ids: Token IDs for PLE n-gram hashing when ``inputs_embeds``
                are passed instead of ``input_ids``.

        Returns:
            :class:`Qwen4MoeTextModelOutputWithPast` containing collapsed hidden
            states, pre-collapse streams, updated cache, and optional outputs.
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

        is_ragged_cache = isinstance(cache_metadata, RaggedPagesMetadata) or (
            isinstance(cache_metadata, OperationsMetadata) and cache_metadata.ragged is not None
        )
        if not is_ragged_cache:
            assert sequence_length <= self.config.max_position_embeddings, (
                f"Maximum Position Embedding Reached! (<= {self.config.max_position_embeddings}, got {sequence_length})"
            )

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        if position_ids is None:
            pos_2d = mask_info.q_position_ids
            mrope_rows = jnp.broadcast_to(pos_2d[None, :, :], (3, batch_size, sequence_length))
        elif position_ids.ndim == 2:
            mrope_rows = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, sequence_length))
        elif position_ids.shape[0] == 4:
            mrope_rows = position_ids[1:]
        else:
            mrope_rows = position_ids

        mode = _resolve_runtime_mode(
            mode,
            sequence_length,
            past_key_values is not None or cache_metadata is not None,
        )

        if past_key_values is None:
            past_key_values = QSAHybridCache.init_empty(len(self.layers))

        ple_ids = None
        conv_mask = None
        ple_segment_ids = getattr(mask_info, "_q_segment_ids", None)
        if ple_segment_ids is not None and ple_segment_ids.ndim == 3:
            ple_segment_ids = ple_segment_ids[:, 0, :]
        if self.config.ple_layer_ids:
            ple_ids = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_ids is None:
                raise ValueError(
                    "Qwen4-MoE PLE needs token ids: pass input_ids or ple_input_ids "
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
        frequencies = self._runtime_frequencies()

        has_mrope = bool((getattr(self.config, "rope_parameters", None) or {}).get("mrope_section"))
        layer_position_ids = mrope_rows if has_mrope else mrope_rows[0]

        new_views: list[tp.Any] = []
        indexer_aux_loss = None
        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    position_ids=layer_position_ids,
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

        return Qwen4MoeTextModelOutputWithPast(
            last_hidden_state=collapsed,
            last_stream_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits if output_router_logits else None,
            indexer_aux_loss=indexer_aux_loss,
        )

    def get_encoder(self):
        """Decoder-only text backbone; raises :class:`NotImplementedError`."""
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self) -> Qwen4MoeTextModel:
        """Return ``self`` (decoder-only backbone)."""
        return self

    def get_lm_head(self):
        """Base text model owns no LM head; raises :class:`NotImplementedError`."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self) -> Embed:
        """Return the token embedding layer."""
        return self.embed_tokens


# ---------------------------------------------------------------------------
# Causal LM wrapper (text-only; also loads text weights from VLM checkpoints)
# ---------------------------------------------------------------------------


@register_module(TaskType.CAUSAL_LM, config=Qwen4MoeTextConfig, model_type="qwen4_moe_text")
@register_module(TaskType.CAUSAL_LM, config=Qwen4MoeTextConfig, model_type="qwen4_moe")
class Qwen4MoeForCausalLM(_Qwen4MoeOperationsCacheMixin, BaseCausalLMModule[Qwen4MoeTextModel, Qwen4MoeTextConfig]):  # type: ignore
    """Qwen4-MoE text model with LM head and optional MTP head.

    Registered for both ``"qwen4_moe_text"`` and ``"qwen4_moe"`` so
    ``AutoEasyDeLModelForCausalLM.from_pretrained("Qwen/Qwen4")`` loads
    text + LM head + MTP weights directly from multimodal checkpoints (dropping
    ``model.visual.*`` and rewriting ``model.language_model.*`` -> ``model.*``
    via :data:`QWEN4_MOE_CAUSAL_LM_KEY_RULES`).
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen4_moe_text"
    _config_class = Qwen4MoeTextConfig
    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_CAUSAL_LM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS

    def __init__(
        self,
        config: Qwen4MoeTextConfig | Qwen4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen4-MoE causal language model.

        Args:
            config: Qwen4-MoE text configuration (or composite
                :class:`Qwen4MoeConfig`, whose ``text_config`` is extracted).
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
        if isinstance(config, Qwen4MoeConfig):
            config = config.get_text_config()
        super().__init__(
            config=config,
            base_model_class=Qwen4MoeTextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )
        final_layer_idx = max(config.num_hidden_layers - 1, 0)
        with self.assign_layer_stage(final_layer_idx, total_layers=config.num_hidden_layers):
            self.mtp = (
                Qwen4MoeMTPHead(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
                if int(getattr(config, "mtp_num_hidden_layers", 0)) > 0
                else None
            )

    def init_cache(self, batch_size: int, max_length: int, **kwargs) -> QSAHybridCache:
        """Allocate the Qwen4-MoE hybrid cache via the text backbone."""
        return self.model.init_cache(batch_size, max_length, **kwargs)

    def compute_mtp_outputs(
        self,
        last_stream_state: Array,
        next_token_ids: Array,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        mode=None,
        past_key_values: QSAHybridCache | None = None,
    ) -> Qwen4MoeMTPOutput | None:
        """Run the MTP head on the backbone's pre-collapse residual streams."""
        return _run_mtp_outputs(
            self.mtp, self.model, last_stream_state, next_token_ids, mask_info, position_ids, mode, past_key_values
        )

    def apply_mtp_lm_head(self, mtp_output: Qwen4MoeMTPOutput) -> Array:
        """Project the MTP hidden state through the shared LM head."""
        return self.apply_lm_head(mtp_output.last_hidden_state)

    @staticmethod
    def compute_mtp_loss(
        mtp_logits: Array,
        labels: Array,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> Array:
        """Compute cross-entropy for ``labels[t + 2]`` without crossing packed documents."""
        shifted = _mtp_shifted_labels(labels, attention_mask, segment_ids)
        log_probs = jax.nn.log_softmax(mtp_logits.astype(jnp.float32), axis=-1)
        nll = -jnp.take_along_axis(log_probs, jnp.maximum(shifted, 0)[..., None], axis=-1).squeeze(-1)
        valid = (shifted != -100).astype(jnp.float32)
        return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: QSAHybridCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        labels: Int[Array, "batch seq_len"] | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> Qwen4MoeCausalLMOutputWithPast:
        """Run the Qwen4-MoE causal LM forward pass with router, indexer, and MTP aux losses."""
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
        mtp_logits, mtp_loss = _run_mtp_training_outputs(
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
        return Qwen4MoeCausalLMOutputWithPast(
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
# Vision encoder & multimodal composition
# ---------------------------------------------------------------------------


class Qwen4MoeVisionModel(Qwen3VisionTransformerPretrainedModel):
    """Qwen4-MoE vision encoder reusing :class:`Qwen3VisionTransformerPretrainedModel`."""

    config_class = Qwen4MoeVisionConfig


@register_module(TaskType.BASE_MODULE, config=Qwen4MoeConfig, model_type="qwen4_moe")
@register_module(TaskType.VISION_LM, config=Qwen4MoeConfig, model_type="qwen4_moe")
class Qwen4MoeModel(_Qwen4MoeOperationsCacheMixin, EasyDeLBaseModule):
    """Qwen4-MoE multimodal backbone composing vision encoder and hybrid text decoder.

    Checkpoint layout: ``visual.*`` and ``language_model.*`` (with leading
    ``model.`` stripped by :data:`QWEN4_MOE_MODEL_KEY_RULES`).
    """

    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_MODEL_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS

    def __init__(
        self,
        config: Qwen4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the multimodal Qwen4-MoE model.

        Args:
            config: Composite :class:`Qwen4MoeConfig`.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.visual = (
            None
            if config.language_model_only
            else Qwen4MoeVisionModel(
                config.vision_config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        )
        self.language_model = Qwen4MoeTextModel(
            config.text_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def get_input_embeddings(self) -> Embed:
        """Return the language model token embedding layer."""
        return self.language_model.get_embedding()

    def set_input_embeddings(self, value: Embed) -> None:
        """Replace the language model token embedding layer."""
        self.language_model.embed_tokens = value

    def set_decoder(self, decoder: Qwen4MoeTextModel) -> None:
        """Replace the text decoder module."""
        self.language_model = decoder

    def get_decoder(self) -> Qwen4MoeTextModel:
        """Return the text decoder module."""
        return self.language_model

    def get_encoder(self) -> Qwen4MoeVisionModel | None:
        """Return the vision encoder (or ``None`` when ``language_model_only=True``)."""
        return self.visual

    def init_cache(self, batch_size: int, max_length: int, **kwargs) -> QSAHybridCache:
        """Allocate the hybrid generation cache via the text decoder."""
        return self.language_model.init_cache(batch_size, max_length, **kwargs)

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
        """Compute 3-row mRoPE position IDs and deltas for mixed-modality sequences.

        Matches HF ``Qwen4MoeModel.get_rope_index``: video grids are split into
        per-frame grids (timestamp-delimited frames), and tokens are grouped by
        modality type (0=text, 1=image, 2=video).

        Args:
            input_ids: Token IDs ``[B, T]``.
            image_grid_thw: Optional image grids ``[n_images, 3]``.
            video_grid_thw: Optional video grids ``[n_videos, 3]``.
            attention_mask: Optional padding mask ``[B, T]``.
            mm_token_type_ids: Optional modality IDs ``[B, T]`` (derived from
                image/video placeholder token IDs when omitted).
            segment_ids: Optional packed-sequence segment IDs ``[B, T]``.
            position_ids: Optional precomputed 2-D or 3-D position IDs.
            mask_info: Optional :class:`MaskInfo` carrying packed segments/positions.

        Returns:
            Tuple ``(position_ids, mrope_position_deltas)`` with shapes
            ``[3, B, T]`` and ``[B, 1]``.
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
        """Encode flattened image patches through the vision encoder."""
        if self.visual is None:
            raise ValueError("Image inputs are unavailable when language_model_only=True.")
        if image_grid_thw is not None:
            image_grid_thw = np.asarray(image_grid_thw)
            if image_max_grid_size is None:
                image_max_grid_size = int(image_grid_thw[:, 1:].max())
        features, _deepstack = self.visual(pixel_values, grid_thw=image_grid_thw, max_grid_size=image_max_grid_size)
        return features

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, video_max_grid_size=None):
        """Encode flattened video-frame patches through the vision encoder."""
        if self.visual is None:
            raise ValueError("Video inputs are unavailable when language_model_only=True.")
        return self.get_image_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def get_placeholder_mask(self, input_ids, inputs_embeds=None, image_features=None, video_features=None):
        """Return a boolean mask over image and video placeholder token positions."""
        del inputs_embeds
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
        """Compute text token embeddings with visual features merged at placeholders."""
        del kwargs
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
        past_key_values: QSAHybridCache | HybridCache | None = None,
        inputs_embeds: Array | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_embeds: Array | None = None,
        video_embeds: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        mm_token_type_ids: Int[Array, "batch seq_len"] | None = None,
        rope_deltas: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata=None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        **kwargs,
    ) -> Qwen4MoeTextModelOutputWithPast:
        """Run the multimodal Qwen4-MoE forward pass (vision merge + hybrid text decoder)."""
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
            decoder_input_ids = None
            ple_input_ids = input_ids

        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            if input_ids is None:
                raise ValueError("input_ids are required to derive multimodal RoPE positions.")
            if isinstance(input_ids, jax.core.Tracer):
                raise ValueError(
                    "Compiled multimodal Qwen4-MoE forward requires host-precomputed position_ids; "
                    "call get_rope_index before jax.jit and pass the returned rows."
                )
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )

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
        outputs.rope_deltas = rope_deltas
        return outputs


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen4MoeConfig, model_type="qwen4_moe")
class Qwen4MoeForConditionalGeneration(
    _Qwen4MoeOperationsCacheMixin, BaseVisionLanguageModule[Qwen4MoeModel, Qwen4MoeConfig]
):
    """Qwen4-MoE multimodal conditional-generation model (vision + text + LM head + MTP).

    Matches the full Qwen4-MoE multimodal checkpoint layout:
    ``model.{visual,language_model}.*``, ``lm_head.*``, and ``mtp.*``.
    """

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen4_moe"
    _config_class = Qwen4MoeConfig
    _auto_register = False
    _supports_video = True
    _uses_mrope = True

    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"

    loss_type = "ForCausalLM"
    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_VLM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS

    def __init__(
        self,
        config: Qwen4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen4-MoE conditional-generation model.

        Args:
            config: Composite :class:`Qwen4MoeConfig`.
            dtype: Activation computation dtype. Defaults to ``jnp.bfloat16``.
            param_dtype: Parameter storage dtype. Defaults to ``jnp.bfloat16``.
            precision: JAX matmul precision hint. Defaults to ``None``.
            rngs: SpecTrax random number generators.
        """
        super().__init__(
            config=config,
            base_model_class=Qwen4MoeModel,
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
        text_config = config.text_config
        final_layer_idx = max(text_config.num_hidden_layers - 1, 0)
        with self.assign_layer_stage(final_layer_idx, total_layers=text_config.num_hidden_layers):
            self.mtp = (
                Qwen4MoeMTPHead(text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
                if int(getattr(text_config, "mtp_num_hidden_layers", 0)) > 0
                else None
            )
        if self.mtp is not None and self._pipeline_stage_regions_enabled():
            # Keep MTP stage-hint policy aligned with BaseVisionLanguageModule._clear_dynamic_language_stage_hints.
            for _path, var in spx.live_variables(self.mtp):
                metadata = getattr(var, "metadata", None)
                if isinstance(metadata, dict):
                    metadata.pop("pipeline_stage", None)
            if hasattr(self.mtp, "_spx_export_cache"):
                object.__setattr__(self.mtp, "_spx_export_cache", None)

    def get_input_embeddings(self) -> Embed:
        """Return the language model token embedding layer."""
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: Embed) -> None:
        """Replace the language model token embedding layer."""
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder: Qwen4MoeTextModel) -> None:
        """Replace the text decoder module."""
        self.model.set_decoder(decoder)

    def get_decoder(self) -> Qwen4MoeTextModel:
        """Return the text decoder module."""
        return self.model.get_decoder()

    @property
    def visual(self) -> Qwen4MoeVisionModel | None:
        """Return the vision encoder."""
        return self.model.visual

    @property
    def language_model(self) -> Qwen4MoeTextModel:
        """Return the text decoder."""
        return self.model.language_model

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, video_max_grid_size=None):
        """Encode video patches through the vision encoder."""
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def get_image_features(self, pixel_values, image_grid_thw=None, image_max_grid_size=None):
        """Encode image patches through the vision encoder."""
        return self.model.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Compute text embeddings with multimodal features merged at placeholders."""
        return self.model.compute_embedding(input_ids, *args, **kwargs)

    def init_cache(self, batch_size: int, max_length: int, **kwargs) -> QSAHybridCache:
        """Allocate the Qwen4-MoE hybrid cache via the text decoder."""
        return self.model.language_model.init_cache(batch_size, max_length, **kwargs)

    def compute_mtp_outputs(
        self,
        last_stream_state: Array,
        next_token_ids: Array,
        mask_info: MaskInfo | None = None,
        position_ids: Array | None = None,
        mode=None,
        past_key_values: QSAHybridCache | None = None,
    ) -> Qwen4MoeMTPOutput | None:
        """Run the MTP head on the backbone's pre-collapse residual streams."""
        return _run_mtp_outputs(
            self.mtp,
            self.model.language_model,
            last_stream_state,
            next_token_ids,
            mask_info,
            position_ids,
            mode,
            past_key_values,
        )

    def compute_mtp_logits(self, mtp_output: Qwen4MoeMTPOutput) -> Array:
        """Project the MTP hidden state through the shared LM head."""
        return self.apply_lm_head(mtp_output.last_hidden_state)

    def update_inputs_for_generation(self, model_outputs, model_kwargs: dict) -> dict:
        """Update generation kwargs and drop prompt-only multimodal inputs."""
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("mm_token_type_ids", None)
        return model_kwargs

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
        mm_token_type_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: QSAHybridCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        labels: Int[Array, "batch seq_len"] | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run multimodal conditional generation with optional MTP training loss."""
        if output_router_logits is None:
            output_router_logits = self.config.text_config.output_router_logits
        if (
            position_ids is None
            and input_ids is not None
            and (image_grid_thw is not None or video_grid_thw is not None)
            and not isinstance(input_ids, jax.core.Tracer)
        ):
            position_ids, kwargs["rope_deltas"] = self.model.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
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
            mm_token_type_ids=mm_token_type_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        mtp_logits, mtp_loss = _run_mtp_training_outputs(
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
            Qwen4MoeForCausalLM.compute_mtp_loss,
            apply_lm_head=apply_lm_head,
        )
        if mtp_loss is None:
            return outputs
        aux_loss = mtp_loss if outputs.aux_loss is None else outputs.aux_loss + mtp_loss
        return outputs.replace(aux_loss=aux_loss, mtp_logits=mtp_logits, mtp_loss=mtp_loss)


__all__ = (
    "QWEN4_MOE_CAUSAL_LM_KEY_RULES",
    "QWEN4_MOE_FP32_PARAM_PATTERNS",
    "QWEN4_MOE_MODEL_KEY_RULES",
    "QWEN4_MOE_TEXT_KEY_RULES",
    "QWEN4_MOE_VLM_KEY_RULES",
    "Qwen4MoeAttention",
    "Qwen4MoeAttentionOutput",
    "Qwen4MoeCausalLMOutputWithPast",
    "Qwen4MoeConfig",
    "Qwen4MoeDecoderLayer",
    "Qwen4MoeDecoderOutput",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeGatedDeltaNet",
    "Qwen4MoeMTPHead",
    "Qwen4MoeMTPLayer",
    "Qwen4MoeMTPOutput",
    "Qwen4MoeModel",
    "Qwen4MoeSparseMoeBlock",
    "Qwen4MoeTextConfig",
    "Qwen4MoeTextModel",
    "Qwen4MoeTextModelOutputWithPast",
    "Qwen4MoeVisionConfig",
    "Qwen4MoeVisionModel",
)
