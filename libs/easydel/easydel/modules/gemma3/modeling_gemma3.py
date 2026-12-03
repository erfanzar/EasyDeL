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

"""Spectrax implementation of Google's Gemma3 multimodal language model.

Gemma3 is a vision-language model combining a SigLIP vision tower with a
Gemma2-derived text decoder. The text decoder adds Q/K normalization, per-layer
RoPE settings (a separate base for sliding-window layers), and supports very
long context lengths via RoPE scaling.

Architectural traits:
    - Hybrid attention: alternates ``sliding_attention`` and ``full_attention``
      with a configurable pattern interval (default 6) and window (default 4096).
    - Per-layer RoPE: full-attention layers use ``rope_theta`` (default 1e6) and
      may apply RoPE scaling; sliding layers use ``rope_local_base_freq``.
    - Q/K normalization with :class:`Gemma3RMSNorm` and a custom softmax scale
      derived from ``query_pre_attn_scalar``.
    - Pre/post-norm decoder layers with optional final logit soft-capping.
    - Multimodal path: SigLIP vision encoder + :class:`Gemma3MultiModalProjector`
      (avg-pool + RMSNorm + projection) merging image tokens into text embeddings.

Exports:
    - :class:`Gemma3TextModel`: Text-only backbone.
    - :class:`Gemma3ForCausalLM`: Decoder LM head with soft-capped logits.
    - :class:`Gemma3ForSequenceClassification`: Pooled classifier head.
    - :class:`Gemma3MultiModalProjector`: Vision-to-text projector.
    - :class:`Gemma3Model`: Multimodal backbone (vision tower + projector + text).
    - :class:`Gemma3ForConditionalGeneration`: Vision-language generation head.
"""

import typing as tp
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    BaseModelOutput,
    CausalLMOutput,
    DecoderLayerOutput,
    ModelOutput,
    SequenceClassifierOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import Embed
from easydel.layers.attention import SoftCappedAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import RMSNorm
from easydel.modules._base import BaseCausalLMModule, BaseSequenceClassificationModule, BaseVisionLanguageModule
from easydel.modules.auto.auto_modeling import AutoEasyDeLVisionModel

from .gemma3_configuration import Gemma3Config, Gemma3TextConfig

logger = get_logger(__name__)

# Public alias for the shared soft-capped attention module; avoids importing the Gemma2 model family.
Gemma2SoftCappedAttentionModule = SoftCappedAttentionModule


def _gemma3_embed_scale(embed_tokens: tp.Any, hidden_size: int, inputs_embeds: Array) -> Array:
    """Return the ``sqrt(hidden_size)`` embedding scale as HF Gemma3 applies it.

    HF ``Gemma3TextScaledWordEmbedding`` multiplies by
    ``embed_scale.to(self.weight.dtype)``, i.e. the scale is first rounded to the
    embedding weight dtype (e.g. ``sqrt(2560) -> 50.5`` in bf16).

    Args:
        embed_tokens: Token embedding module (its ``param_dtype`` is the weight dtype).
        hidden_size: Text hidden size.
        inputs_embeds: Looked-up embeddings; the scale is returned in their dtype.

    Returns:
        Array: Scalar scale rounded through the weight dtype.
    """
    weight_dtype = getattr(embed_tokens, "param_dtype", None) or inputs_embeds.dtype
    return jnp.asarray(hidden_size**0.5, dtype=weight_dtype).astype(inputs_embeds.dtype)


@auto_pytree
class Gemma3ModelOutputWithPast(ModelOutput):
    """Outputs for the Gemma 3 multimodal backbone forward pass.

    Returned by :class:`Gemma3Model.forward` to bundle the final text hidden
    state, the projected image features, the (possibly updated) KV cache, and
    optional per-layer hidden states / attention weights.

    Attributes:
        last_hidden_state: Final hidden states of shape ``(batch, seq_len,
            hidden_size)`` after the text decoder's final RMSNorm.
        image_hidden_states: Projected vision features of shape
            ``(batch, mm_tokens_per_image, hidden_size)`` after
            :class:`Gemma3MultiModalProjector`, or ``None`` when no
            ``pixel_values`` were provided.
        past_key_values: Updated cache returned by the language model; carries
            both sliding and full KV views per layer.
        hidden_states: Optional tuple of per-layer hidden states, populated
            when ``output_hidden_states=True``.
        attentions: Optional tuple of per-layer attention weights, populated
            when ``output_attentions=True``.
    """

    last_hidden_state: Array | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None


@auto_pytree
class Gemma3CausalLMOutputWithPast(VLMCausalLMOutput):
    """Gemma3 conditional-generation outputs, including projected vision features.

    Shares the standard VLM fields while preserving the family output's positional constructor.
    Returned by :class:`Gemma3ForConditionalGeneration` with vocabulary logits, final hidden states,
    updated cache, optional per-layer hidden states/attentions, and projected ``image_hidden_states``.
    ``loss`` is populated by the inherited training loss interface when labels are supplied.
    """

    def __init__(
        self,
        loss: Array | None = None,
        logits: Array | None = None,
        last_hidden_state: Array | None = None,
        past_key_values: TransformerCache | None = None,
        hidden_states: tuple[Array] | None = None,
        attentions: tuple[Array] | None = None,
        image_hidden_states: Array | None = None,
        **kwargs,
    ):
        """Build the family output; additional standard VLM fields may be passed by keyword."""
        super().__init__(
            loss=loss,
            logits=logits,
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            image_hidden_states=image_hidden_states,
            **kwargs,
        )


class Gemma3RMSNorm(RMSNorm):
    """Gemma-3 RMSNorm (HF ``Gemma3RMSNorm``): ``(1 + w)`` scale, statistics and scale in float32, one cast.

    Zero-initialised ``weight`` (HF init, so the effective scale ``1 + w`` starts at 1) of size ``dim`` (default
    ``hidden_size``) stored in ``param_dtype``; the output is cast to ``param_dtype`` (bfloat16 for a low-precision
    float). :class:`easydel.layers.norms.RMSNorm` with ``fp32_scale=True``.
    """

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(
        self,
        config: Gemma3TextConfig,
        param_dtype: jnp.dtype = jnp.float32,
        dim: int | None = None,
        epsilon: float | None = None,
    ):
        super().__init__(
            config.hidden_size if dim is None else dim,
            eps=config.rms_norm_eps if epsilon is None else epsilon,
            dtype=param_dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=param_dtype,
        )


class Gemma3Attention(UnifiedAttention):
    """Multi-head attention layer with Q/K normalization for Gemma3 models.

    Inherits from UnifiedAttention and extends it with Gemma3-specific features:
    - Custom Gemma3RMSNorm for Q/K normalization to stabilize attention
    - Layer-specific sliding window attention for efficient long-context processing
    - Custom softmax scaling using query_pre_attn_scalar for improved training dynamics

    Attributes:
        is_sliding (bool): Whether this layer uses sliding window attention.
        layer_idx (int): Index of this layer in the model stack.
        is_cross_attention (bool): Whether this is a cross-attention layer.
        causal (bool): Whether to apply causal masking.
    """

    def __init__(
        self,
        config: Gemma3TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 attention layer.

        Args:
            config (Gemma3TextConfig): Model configuration with attention parameters.
            layer_idx (int): Index of this layer in the model, used to determine
                whether to apply sliding window attention.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | jax.lax.Precision | None, optional): Numerical precision for
                matrix operations. Defaults to None.
            causal (bool, optional): Whether to apply causal masking. Defaults to True.
            is_cross_attention (bool, optional): Whether this is a cross-attention layer.
                Defaults to False.
            rngs (spx.Rngs): Random number generator state.
        """
        self.is_sliding = config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
        # EmbeddingGemma (``use_bidirectional_attention``) attends in both directions; its
        # sliding layers then use a symmetric window (HF ``_bidirectional_window_overlay``).
        causal = causal and not getattr(config, "use_bidirectional_attention", False)

        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=causal,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=True,
        )

        self.layer_idx = layer_idx
        self.is_cross_attention = is_cross_attention
        self.causal = causal

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Build the per-head query normalization layer.

        Uses :class:`Gemma3RMSNorm` sized to ``head_dim`` so the normalization
        runs over the per-head channel axis (instead of the full hidden dim
        used elsewhere in the decoder).

        Args:
            config: Gemma3 text config (read for ``rms_norm_eps``).
            dtype: Compute dtype (unused; kept for API parity).
            param_dtype: Parameter dtype for the learnable scale.
            rngs: Random number generator state (unused; the bound scale is
                initialised deterministically to ones).

        Returns:
            Gemma3RMSNorm: Per-head query normalization.
        """
        return Gemma3RMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Build the per-head key normalization layer.

        Mirror of :meth:`_create_q_norm` for the key tensor; same per-head
        :class:`Gemma3RMSNorm` over ``head_dim``.

        Args:
            config: Gemma3 text config.
            dtype: Compute dtype (unused).
            param_dtype: Parameter dtype for the learnable scale.
            rngs: Random number generator state (unused).

        Returns:
            Gemma3RMSNorm: Per-head key normalization.
        """
        return Gemma3RMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _create_attention_performer(self, config, rngs):
        """Build the flexible attention performer with Gemma3's custom temperature.

        Replaces the default ``1/sqrt(head_dim)`` softmax scale with
        ``1/sqrt(config.query_pre_attn_scalar)``, matching Gemma2/3's
        decoupled-temperature recipe, wires through ``attention_dropout`` and,
        when ``config.attn_logit_softcapping`` is set, tanh-soft-caps the scores.

        Args:
            config: Source ``Gemma3TextConfig``.
            rngs: Random number generator state for the attention dropout.

        Returns:
            SoftCappedAttentionModule: Configured attention backend.
        """
        return SoftCappedAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=config.query_pre_attn_scalar**-0.5,
            dropout_prob=config.attention_dropout,
            logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Post-process Q/K/V after projection and reshape, before RoPE/sharding.

        **KEY METHOD**: Override this to apply Q/K normalization or other transformations.
        By default, applies Q/K norm if configured, otherwise returns unchanged.

        Pattern for Q/K normalization:
            >>> def _postprocess_qkv(self, q, k, v):
            ...     if hasattr(self, 'q_norm'):
            ...         q = self.q_norm(q)
            ...         k = self.k_norm(k)
            ...     return q, k, v

        Args:
            query_states: Query tensor [batch, seq_len, num_heads, head_dim]
            key_states: Key tensor [batch, seq_len, num_kv_heads, head_dim]
            value_states: Value tensor [batch, seq_len, num_kv_heads, head_dim]

        Returns:
            Tuple of (processed_query, processed_key, processed_value)
        """

        return self.q_norm(query_states), self.k_norm(key_states), value_states

    def concatenate(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | common_types.EMPTY_VAL = common_types.NOT_GIVEN,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
    ):
        """Respect pre-baked multimodal masks so sliding cache alignment keeps bidirectional image blocks."""
        if mask_info is not None and getattr(mask_info, "_causal_baked", False):
            causal = False
        return super().concatenate(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            sliding_window=sliding_window,
            causal=causal,
        )


def _has_concrete_no_vision_tokens(token_type_ids, vision_values: tuple[int, ...] = (1,)) -> bool:
    """Return True only when ``token_type_ids`` is concrete (not a JAX tracer) and has no vision tokens."""
    if token_type_ids is None:
        return True
    if isinstance(token_type_ids, jax.core.Tracer):
        return False
    if isinstance(token_type_ids, np.ndarray):
        return not bool(np.isin(token_type_ids, vision_values).any())
    if isinstance(token_type_ids, jax.Array):
        is_vision = jnp.zeros(token_type_ids.shape, dtype=jnp.bool_)
        for value in vision_values:
            is_vision = is_vision | (token_type_ids == value)
        return not bool(jnp.any(is_vision))
    return not bool(np.isin(np.asarray(token_type_ids), vision_values).any())


class Gemma3MLP(GatedMLP):
    """Multi-Layer Perceptron module for Gemma3 models.

    Uses ``config.hidden_activation`` and delegates projection/forward/reform
    rules to :class:`~easydel.layers.mlp.GatedMLP`.
    """

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 MLP block.

        Args:
            config (Gemma3TextConfig): Model configuration with MLP parameters including
                hidden_size, intermediate_size, and hidden_activation.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | jax.lax.Precision | None, optional): Numerical precision for
                matrix operations. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        inner_dim = config.intermediate_size if config.intermediate_size is not None else 4 * config.hidden_size
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=inner_dim,
            hidden_act=config.hidden_activation,
        )


class Gemma3DecoderLayer(spx.Module):
    """Single decoder layer for Gemma3 models.

    Combines self-attention and feedforward networks with residual connections
    and RMS layer normalization to form a complete transformer decoder layer.
    Features pre-normalization and post-normalization for both attention and MLP blocks.

    Attributes:
        config (Gemma3TextConfig): Model configuration.
        layer_idx (int): Index of this layer in the model stack.
        is_sliding (bool): Whether this layer uses sliding window attention.
        sliding_window (int): Size of the sliding window for local attention.
    """

    def __init__(
        self,
        config: Gemma3TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 decoder layer.

        Args:
            config (Gemma3TextConfig): Model configuration.
            layer_idx (int): Index of this layer in the model, determines attention type.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (str | jax.lax.Precision | None, optional): Numerical precision for
                matrix operations. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.self_attn = Gemma3Attention(
            self.config,
            layer_idx=self.layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.mlp = Gemma3MLP(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.input_layernorm = Gemma3RMSNorm(self.config, param_dtype=self.param_dtype)
        self.post_attention_layernorm = Gemma3RMSNorm(self.config, param_dtype=self.param_dtype)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(self.config, param_dtype=self.param_dtype)
        self.post_feedforward_layernorm = Gemma3RMSNorm(self.config, param_dtype=self.param_dtype)

        self.is_sliding = self.self_attn.is_sliding
        self.sliding_window = config.sliding_window

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        default_frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Forward pass through the decoder layer.

        Applies pre-normalization architecture with both pre and post normalization for
        attention and MLP blocks: x + post_norm(attn(pre_norm(x))) and x + post_norm(mlp(pre_norm(x)))

        Args:
            hidden_states (Array): Input tensor of shape (batch_size, sequence_length, hidden_dim).
            mask_info (MaskInfo): Attention mask information including causal masks.
            position_ids (Array): Position indices for each token, shape (batch_size, sequence_length).
            mode (RUNTIME_MODE_TYPES): Runtime mode (train, decode, etc.) for optimization.
            cache_view (TransformerCacheView | RaggedPagesCacheView | None, optional): View into the
                key-value cache for this layer. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Metadata for cache operations. Defaults to None.
            output_attentions (bool, optional): Whether to return attention weights. Defaults to False.
            frequencies (Array | None, optional): Precomputed RoPE frequencies for global attention.
                Defaults to None.
            default_frequencies (Array | None, optional): Precomputed RoPE frequencies for sliding
                window attention. Defaults to None.
            shared_global_kv (tuple | None, optional): Pass-1 global KV stream for dual-stream looping.
            return_shared_kv (bool, optional): When True, return ``(DecoderLayerOutput, captured_kv)``.

        Returns:
            DecoderLayerOutput (or ``(DecoderLayerOutput, captured_kv)`` when ``return_shared_kv=True``).
        """
        residual = hidden_states
        frequencies = default_frequencies if self.is_sliding else frequencies
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        attn_res = self.self_attn(
            hidden_states,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        if return_shared_kv:
            attn_outputs, captured_kv = attn_res
        else:
            attn_outputs, captured_kv = attn_res, None
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        hidden_states = self.post_attention_layernorm(attn_outputs.attention_output)
        hidden_states = checkpoint_name(residual + hidden_states, "residual")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        if self.config.use_scan_mlp:
            hidden_states = blockwise_ffn(
                self.mlp,
                hidden_states,
                self.config.scan_mlp_chunk_size,
            )
        else:
            hidden_states = self.mlp(hidden_states)

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = checkpoint_name(residual + hidden_states, "residual")
        hidden_states = checkpoint_name(hidden_states, "layer_output")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out


@register_module(TaskType.BASE_MODULE, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3TextModel(EasyDeLBaseModule):
    """Gemma3 text model implementation.

    This implements the Gemma3 decoder-only language model architecture, utilizing
    transformer blocks with RMSNorm, rotary position embeddings, Q/K normalization,
    and alternating global/sliding window attention for efficient long-context processing.
    Embeddings are scaled by sqrt(hidden_size) for training stability.

    Attributes:
        config (Gemma3TextConfig): Configuration for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: Precision setting for JAX operations.
        hidden_size (int): Dimension of the hidden states.
    """

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 text base model.

        Args:
            config (Gemma3TextConfig): Model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.hidden_size = self.config.hidden_size

        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.embed_tokens = Embed(
                self.config.vocab_size,
                self.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        remat_layer_block = auto_remat(
            Gemma3DecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for i in range(self.config.num_hidden_layers):
            with self.assign_layer_stage(i, total_layers=self.config.num_hidden_layers):
                self.layers.append(
                    remat_layer_block(
                        self.config,
                        layer_idx=i,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self._init_loop_modules(rngs=rngs)
        final_layer_idx = max(0, self.config.num_hidden_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=self.config.num_hidden_layers):
            self.norm = Gemma3RMSNorm(self.config, param_dtype=self.dtype)

    @cached_property
    def default_frequencies(self):
        """Compute default RoPE frequencies for sliding window attention layers.

        Returns:
            ModuleCaches: Cached RoPE frequencies with local base frequency.
        """
        from easydel.infra.utils import ModuleCaches
        from easydel.layers import get_frequencies

        frequencies = get_frequencies(
            head_size=self.config.head_dim,
            rotary_dim=self.config.head_dim,
            max_position=self.config.granted_freq_max_position_embedding,
            base=self.config.rope_local_base_freq,
            rope_scaling=None,
        )

        return ModuleCaches(frequencies)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> BaseModelOutput:
        """Forward pass through the Gemma3 text base model.

        Processes input tokens through embedding, all decoder layers, and final normalization.
        Embeddings are scaled by sqrt(hidden_size) for training stability. Supports both
        global and sliding window attention based on layer configuration.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch_size, sequence_length).
                Must be provided if inputs_embeds is None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask of shape (batch_size, sequence_length)
                to avoid attention on padding tokens. Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information for attention operations.
                Defaults to None.
            position_ids (Array | None, optional): Position indices for each token in the sequence,
                shape (batch_size, sequence_length). Defaults to None.
            token_type_ids (Array | None, optional): Token type IDs for distinguishing image/text
                tokens in multimodal inputs. Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights from all layers.
                Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return hidden states from all layers.
                Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode (train/decode) for optimizations.
                Defaults to None (auto-detected).
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cache containing precomputed key-value states for fast generation. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Metadata for managing the cache. Defaults to None.

        Returns:
            BaseModelOutput: Contains last_hidden_state, optional all hidden_states,
                optional attention weights, and updated past_key_values.

        Raises:
            ValueError: If both input_ids and inputs_embeds are provided or both are None.
            AssertionError: If sequence_length exceeds max_position_embeddings.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")
            inputs_embeds = inputs_embeds * _gemma3_embed_scale(
                self.embed_tokens, self.config.hidden_size, inputs_embeds
            )
        sequence_length = inputs_embeds.shape[1]

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        # HF Gemma3 uses per-layer attention masks:
        # - full attention: causal (or causal | image_block_mask for multimodal)
        # - sliding attention: AND(sliding_window, full_attention)
        #
        # Text-only inputs (token_type_ids is None or concretely all-text) keep MaskInfo
        # completely lazy (zero [B, 1, L, L] materialization) and pass causal + sliding_window
        # directly to attention kernels. For multimodal inputs with vision tokens, we build a
        # single bidirectional-vision mask and still pass sliding_window directly to the kernel
        # (never calling apply_sliding_window to allocate a second dense [B, 1, L, L] mask).
        mask_info_full = mask_info
        mask_info_sliding = mask_info
        if (
            token_type_ids is not None
            and not getattr(self.config, "use_bidirectional_attention", False)
            and not _has_concrete_no_vision_tokens(token_type_ids, (1,))
        ):
            token_type_ids = jnp.asarray(token_type_ids, dtype=jnp.int32)
            q_seg, _ = mask_info.get_or_compute_segment_ids()
            if q_seg.ndim == 3:
                q_seg = q_seg[:, 0, :]
            is_image = (token_type_ids == 1) & (q_seg >= 0)
            prev_is_image = jnp.pad(is_image, ((0, 0), (1, 0)), constant_values=False)[:, :-1]
            prev_seg = jnp.pad(q_seg, ((0, 0), (1, 0)), constant_values=-2)[:, :-1]
            new_image_start = is_image & (~(prev_is_image & (q_seg == prev_seg)))
            image_group_ids = jnp.cumsum(new_image_start.astype(jnp.int32), axis=1) - 1
            grouped_token_types = jnp.where(is_image, image_group_ids + 1, 0).astype(jnp.int32)

            visibility = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
            q_len, kv_len = visibility.shape[-2], visibility.shape[-1]
            kv_types = (
                grouped_token_types
                if kv_len == q_len
                else jnp.pad(grouped_token_types, ((0, 0), (0, max(kv_len - q_len, 0))), constant_values=0)[:, :kv_len]
            )
            causal_2d = jnp.arange(kv_len, dtype=jnp.int32)[None, :] <= jnp.arange(q_len, dtype=jnp.int32)[:, None]
            vision_2d = (grouped_token_types[:, :, None] == kv_types[:, None, :]) & (grouped_token_types[:, :, None] > 0)
            allowed = visibility & (causal_2d[None, None, :, :] | vision_2d[:, None, :, :])
            mask_info_full = mask_info.replace(
                attention_mask=allowed,
                causal_mask_baked_in=True,
                token_type_ids_baked_in=True,
            )
            # Causal is baked into the mask; sliding_window stays kernel-side (AND(window, full)).
            object.__setattr__(mask_info_full, "_causal_baked", True)
            mask_info_sliding = mask_info_full
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        inputs_embeds = inputs_embeds
        assert sequence_length <= self.config.max_position_embeddings, (
            f"Maximum Position Embedding Reached ! "
            f"(Excepted <= {self.config.max_position_embeddings} got {sequence_length})"
        )

        hidden_states = inputs_embeds
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(self.config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or self.config.is_looped,
        )
        cache_views = views if trace_layers else None
        # Hoisted out of the loop body: the caching properties must not be
        # first materialized inside the lax.scan trace (tracer leak).
        frequencies = self.frequencies
        default_frequencies = self.default_frequencies

        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                layer_mask_info = mask_info_sliding if block.is_sliding else mask_info_full
                return block(
                    hidden_states=h,
                    mask_info=layer_mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    frequencies=frequencies,
                    default_frequencies=default_frequencies,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info_full,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not needs_trace_cache,
                scan_scope="text",
                output_hidden_states=bool(output_hidden_states),
                output_attentions=bool(output_attentions),
            )
        else:

            def _layer_loop(block, carry):
                """Per-layer step body for :meth:`nn.ModuleList.scan`.

                Threads ``(hidden_states, cache_views, all_hidden_states,
                all_attentions, idx)`` through one Gemma 3 decoder layer. Selects
                the appropriate ``MaskInfo`` (sliding vs full) and frequency
                tensor (local vs global RoPE) based on the block's static
                ``is_sliding`` flag before dispatching the layer.
                """
                hidden_states, cv, all_hidden_states, all_attentions, idx = carry
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                layer_mask_info = mask_info_sliding if block.is_sliding else mask_info_full
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = block(
                        hidden_states=hidden_states,
                        mask_info=layer_mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        frequencies=frequencies,
                        default_frequencies=default_frequencies,
                    )
                hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)

                if output_attentions:
                    all_attentions += (layer_outputs.attention_weight,)

                cv = self._layer_cache_view_update(
                    cv,
                    idx,
                    layer_outputs.cache_view,
                    enabled=trace_layers,
                    cache=past_key_values,
                )

                return hidden_states, cv, all_hidden_states, all_attentions, idx + 1

            hidden_states, _, all_hidden_states, all_attentions, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, cache_views, all_hidden_states, all_attentions, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )
        hidden_states = self.norm(hidden_states)
        hidden_states = checkpoint_name(hidden_states, "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )

    def get_encoder(self):
        """Return the encoder sub-module.

        Raises:
            NotImplementedError: Gemma3's text model is decoder-only.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the decoder sub-module (``self`` for a decoder-only stack).

        Returns:
            Gemma3TextModel: This module.
        """
        return self

    def get_lm_head(self):
        """Return the LM head.

        Raises:
            NotImplementedError: The bare backbone carries no LM head; see
                :class:`Gemma3ForCausalLM`.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding layer.

        Returns:
            Embed: The ``embed_tokens`` lookup table.
        """
        return self.embed_tokens


@register_module(TaskType.CAUSAL_LM, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3ForCausalLM(BaseCausalLMModule[Gemma3TextModel, Gemma3TextConfig]):  # type: ignore
    """Gemma3 model with a language modeling head for causal language modeling tasks.

    This model is a transformer-based language model with causal attention masks
    applied to perform autoregressive language generation. Supports both global
    and sliding window attention with optional logit softcapping.

    Attributes:
        config (Gemma3TextConfig): Configuration for the model.
        dtype (jnp.dtype): Data type for computations (default is jnp.bfloat16).
        param_dtype (jnp.dtype): Data type for parameters (default is jnp.bfloat16).
        precision: Precision setting for JAX operations.

    Note:
        Gemma3 requires bfloat16 precision. Using float16 may result in incorrect
        predictions or degraded output quality.
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma3_text"
    _config_class = Gemma3TextConfig

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 model for causal language modeling.

        Args:
            config (Gemma3TextConfig): Model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
                Note: float16 is not recommended and will trigger a warning.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        if param_dtype == jnp.float16 or param_dtype == "f2":
            logger.error(
                "Gemma-3's recommended dtype is bfloat16, but you are using float16. "
                "This may result in junk responses or incorrect predictions."
            )
        super().__init__(
            config=config,
            base_model_class=Gemma3TextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> CausalLMOutput:
        """Forward pass through the Gemma3 causal language model.

        Runs the base model and optionally applies the language modeling head to produce
        token logits for next-token prediction. Applies final_logit_softcapping if configured.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch_size, sequence_length).
                Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask to avoid attention on padding tokens.
                Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information for attention. Defaults to None.
            position_ids (Array | None, optional): Position indices for each token, shape
                (batch_size, sequence_length). Defaults to None.
            token_type_ids (Array | None, optional): Token type IDs for distinguishing image/text
                tokens in multimodal inputs. Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return all hidden states. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode for optimizations. Defaults to None.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cached key-value states for generation. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Cache management metadata. Defaults to None.
            apply_lm_head (bool, optional): Whether to apply the language modeling head. Defaults to True.

        Returns:
            CausalLMOutput: Contains logits (if apply_lm_head=True), hidden states, attentions,
                and updated cache.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
        )

        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state))

        return CausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def get_encoder(self):
        """Return the encoder sub-module.

        Raises:
            NotImplementedError: Gemma3's text model is decoder-only.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project hidden states to vocabulary logits with optional soft-capping.

        Calls the base LM-head projection, then applies Gemma-3's logit
        soft-capping when ``config.final_logit_softcapping`` is set:
        ``cap * tanh(logits / cap)``, which smoothly bounds logit
        magnitudes to ``[-cap, cap]``.

        Args:
            hidden_states: Hidden representations, shape ``[B, T, H]``.

        Returns:
            Logits with shape ``[B, T, V]``, optionally soft-capped.
        """
        lm_logits = super().compute_lm_logits(hidden_states)
        if self.config.final_logit_softcapping is not None:
            cap = jnp.array(self.config.final_logit_softcapping, dtype=lm_logits.dtype)
            lm_logits = cap * jax.nn.tanh(lm_logits / cap)
        return lm_logits

    def get_lm_logit_postprocess(self):
        """Capture text logits' base clipping followed by optional soft-capping.

        Returns:
            Scalar-only logit postprocessor, or ``None`` for identity.
        """
        clip_fn = self.get_base_lm_logit_postprocess()
        cap_value = self.config.final_logit_softcapping
        if cap_value is None:
            return clip_fn

        def _postprocess(logits):
            """Clip raw text logits, then apply the tanh soft-cap."""
            if clip_fn is not None:
                logits = clip_fn(logits)
            cap = jnp.array(cap_value, dtype=logits.dtype)
            return cap * jax.nn.tanh(logits / cap)

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Build a trace-safe LM-head projection with Gemma-3 soft-capping.

        Wraps the base trace-safe projection used by the remat bypass on the
        LM head for very large vocabs and post-composes the
        ``cap * tanh(logits / cap)`` softcap when
        ``config.final_logit_softcapping`` is set. Without softcapping the
        base function is returned unchanged.

        Args:
            vocab_shard_stage: Optional pipeline-stage hint propagated to the
                base projection helper.

        Returns:
            Callable[[Array], Array]: Function mapping hidden states of shape
            ``[B, T, H]`` to logits of shape ``[B, T, V]``.
        """
        base_fn = super().make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        cap_value = self.config.final_logit_softcapping
        if cap_value is None:
            return base_fn

        def _project(hidden_states):
            """Apply the base LM head and tanh-softcap the logits.

            ``out = cap * tanh(logits / cap)`` with ``cap =
            config.final_logit_softcapping``, matching Gemma 3's reference
            stabiliser on the final logits.
            """
            logits = base_fn(hidden_states)
            cap = jnp.array(cap_value, dtype=logits.dtype)
            return cap * jax.nn.tanh(logits / cap)

        return _project

    def get_decoder(self):
        """Return the decoder backbone.

        Returns:
            Gemma3TextModel: The underlying decoder backbone (forwards to
            :meth:`Gemma3TextModel.get_decoder`).
        """
        return self.model.get_decoder()

    def get_lm_head(self):
        """Return the language modeling head.

        Returns:
            ParallelLinear: The unembedding projection (tied to ``embed_tokens``
            when ``config.tie_word_embeddings`` is set).
        """
        return self.lm_head

    def get_embedding(self):
        """Return the token embedding layer.

        Returns:
            Embed: The ``embed_tokens`` lookup table of the text backbone.
        """
        return self.model.get_embedding()


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Gemma3TextConfig, model_type="gemma3_text")
class Gemma3ForSequenceClassification(BaseSequenceClassificationModule[Gemma3TextModel, Gemma3TextConfig]):  # type: ignore
    """Gemma3 model for sequence classification tasks.

    This class extends the base Gemma3 model by adding a linear classification head
    to perform sequence classification tasks such as sentiment analysis or text classification.
    Uses the last token's hidden state for classification (last-token pooling).

    Attributes:
        config (Gemma3TextConfig): Configuration for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: Precision setting for JAX operations.
    """

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "gemma3_text"
    _config_class = Gemma3TextConfig

    def __init__(
        self,
        config: Gemma3TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 model for sequence classification.

        Args:
            config (Gemma3TextConfig): Model configuration with num_labels for classification.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=Gemma3TextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy="last",
            score_head_bias=False,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> SequenceClassifierOutput:
        """Forward pass through the Gemma3 sequence classification model.

        Runs the base model and applies a classification head to the last token's hidden state
        to produce class logits.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch_size, sequence_length).
                Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings. Defaults to None.
            attention_mask (Array | None, optional): Mask to avoid attention on padding tokens.
                Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information. Defaults to None.
            position_ids (Array | None, optional): Position indices for tokens. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode. Defaults to None.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cached states. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Cache metadata. Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return all hidden states. Defaults to None.

        Returns:
            SequenceClassifierOutput: Contains classification logits, hidden states, and attentions.

        Raises:
            ValueError: If batch size > 1 and no padding token is defined.
        """
        transformer_outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            inputs_embeds=inputs_embeds,
        )

        hidden_states = transformer_outputs.last_hidden_state
        logits = self.score(hidden_states)
        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                sequence_lengths = jnp.argmax(jnp.equal(input_ids, self.config.pad_token_id).astype("i4"), -1) - 1
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
            else:
                sequence_lengths = -1

        pooled_logits = logits[jnp.arange(batch_size), sequence_lengths]

        return SequenceClassifierOutput(
            logits=pooled_logits,
            past_key_values=past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )

    def get_encoder(self):
        """Return the encoder sub-module.

        Raises:
            NotImplementedError: Gemma3's text model is decoder-only.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the decoder backbone.

        Returns:
            Gemma3TextModel: The underlying decoder backbone.
        """
        return self.model

    def get_lm_head(self):
        """Return the LM head.

        Returns:
            ParallelLinear: The unembedding projection inherited from the
            classification base module.
        """
        return self.lm_head

    def get_embedding(self):
        """Return the token embedding layer.

        Returns:
            Embed: The ``embed_tokens`` lookup table of the text backbone.
        """
        return self.model.get_embedding()

    def get_task_head(self):
        """Return the linear classification (score) head.

        Returns:
            ParallelLinear: The ``(hidden_size, num_labels)`` projection used
            for pooled classification logits.
        """
        return self.score


class Gemma3MultiModalProjector(spx.Module):
    """SigLIP-vision-tower → text-embedding projector for Gemma3.

    The Gemma3 VLM contract: the SigLIP vision tower returns one feature
    vector per image patch (``vision_hidden_dim`` channels per
    ``patch_size``-pixel patch over a ``patches_per_image x patches_per_image``
    grid). The text decoder reserves a fixed budget of
    ``config.mm_tokens_per_image`` "soft" tokens per image — typically 256, so
    16 along each axis. This module bridges the two by:

    1. **Spatial average pooling** to reduce the patch grid down to
       ``tokens_per_side x tokens_per_side`` patches via a non-overlapping
       ``kernel_size``-square window (``kernel_size = patches_per_image //
       tokens_per_side``). This is implemented with
       :func:`jax.lax.reduce_window` so the gradient backs through cleanly.
    2. **RMSNorm** of the pooled features in the *vision* hidden size, with
       its own ``layer_norm_eps`` from ``vision_config``.
    3. **Linear projection** by the zero-initialised
       ``mm_input_projection_weight`` of shape
       ``(text_hidden_size, vision_hidden_size)``. Zero init means the vision
       contribution is gated off at step 0 and grows smoothly during alignment
       fine-tuning.

    The final output has shape ``(batch, mm_tokens_per_image, text_hidden_size)``
    and is later spliced into the text embedding stream at positions marked by
    ``image_token_id``.

    Attributes:
        config: Source ``Gemma3Config``.
        patches_per_image: ``image_size // patch_size`` — patch grid side.
        tokens_per_side: ``sqrt(mm_tokens_per_image)`` — soft-token grid side.
        kernel_size: Side length of the average-pooling window.
        mm_soft_emb_norm: RMSNorm applied in the vision hidden space.
        mm_input_projection_weight: Bound parameter of shape
            ``(text_hidden, vision_hidden)`` used as the final projection.
    """

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the multi-modal projector.

        Args:
            config (Gemma3Config): Model configuration containing vision and text configs.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        self.mm_input_projection_weight = ArrayParam.bound(
            shape=(
                config.get_text_config().hidden_size,
                config.vision_config.hidden_size,
            ),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
        )
        self.mm_soft_emb_norm = Gemma3RMSNorm(
            config.vision_config,
            param_dtype=param_dtype,
            dim=config.vision_config.hidden_size,
            epsilon=config.vision_config.layer_norm_eps,
        )
        self.patches_per_image = int(config.vision_config.image_size // config.vision_config.patch_size)
        self.tokens_per_side = int(config.mm_tokens_per_image**0.5)
        kernel_size = self.patches_per_image // self.tokens_per_side
        self.kernel_size = kernel_size
        self.avg_pool = lambda x: (
            jax.lax.reduce_window(
                x,
                init_value=0.0,
                computation=jax.lax.add,
                window_dimensions=(1, 1, kernel_size, kernel_size),
                window_strides=(1, 1, kernel_size, kernel_size),
                padding="VALID",
            )
            / (kernel_size * kernel_size)
        )

    def forward(self, vision_outputs: Float[Array, "batch hidden_dim num_patches"]) -> Array:
        """Project vision features to text embedding space.

        Applies average pooling to reduce spatial dimensions, normalizes with RMSNorm,
        then projects to the text model's hidden dimension.

        Args:
            vision_outputs (Array): Vision encoder outputs of shape
                (batch_size, hidden_dim, num_patches).

        Returns:
            Array: Projected vision features of shape (batch_size, num_tokens, text_hidden_size)
                ready for merging with text embeddings.
        """
        batch_size, _, seq_length = vision_outputs.shape

        reshaped_vision_outputs = jnp.transpose(vision_outputs, (0, 2, 1))

        reshaped_vision_outputs = reshaped_vision_outputs.reshape(
            batch_size,
            seq_length,
            self.patches_per_image,
            self.patches_per_image,
        )
        pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs)
        pooled_vision_outputs = pooled_vision_outputs.reshape(batch_size, seq_length, -1)
        pooled_vision_outputs = jnp.transpose(pooled_vision_outputs, (0, 2, 1))
        normed_vision_outputs = self.mm_soft_emb_norm(pooled_vision_outputs)

        projected_vision_outputs = jax.lax.dot_general(
            normed_vision_outputs,
            self.mm_input_projection_weight.T,
            (((normed_vision_outputs.ndim - 1), (0,)), ((), ())),
        )
        return projected_vision_outputs.astype(vision_outputs.dtype)


@register_module(TaskType.BASE_MODULE, config=Gemma3Config, model_type="gemma3")
class Gemma3Model(EasyDeLBaseModule):
    """Multimodal Gemma3 model combining a vision tower, projector, and language model.

    This is the base multimodal model that processes both images and text. It consists of:
    - A vision tower for encoding images into feature representations
    - A multi-modal projector for mapping vision features to the text embedding space
    - A language model for processing the combined multimodal embeddings

    Attributes:
        config (Gemma3Config): Configuration for the multimodal model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: Precision setting for JAX operations.
        vocab_size (int): Size of the vocabulary from text config.
        pad_token_id (int): ID of the padding token.
    """

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Gemma3 multimodal base model.

        Args:
            config (Gemma3Config): Multimodal model configuration containing vision_config
                and text_config.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.vision_tower = AutoEasyDeLVisionModel.from_config(
            config=config.vision_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.multi_modal_projector = Gemma3MultiModalProjector(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.vocab_size = config.get_text_config().vocab_size
        self.language_model = Gemma3TextModel(
            config=config.get_text_config(),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1

    def get_image_features(self, pixel_values: Array) -> Array:
        """Extract image features from pixel values.

        Processes images through the vision tower and projects them to the
        text embedding space.

        Args:
            pixel_values (Array): Input images of shape (batch_size, channels, height, width).

        Returns:
            Array: Projected image features ready for merging with text embeddings.
        """
        vision_outputs = self.vision_tower(pixel_values=pixel_values).last_hidden_state
        image_features = tp.cast(Array, self.multi_modal_projector(vision_outputs))
        return image_features

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute embeddings for multimodal inputs.

        Computes text embeddings from input_ids and optionally merges image features
        at positions marked by image_token_id. Embeddings are scaled by sqrt(hidden_size).

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            image_features (Array | None, optional): Pre-computed image features. If None
                and pixel_values is provided, features will be computed. Defaults to None.
            pixel_values (Array | None, optional): Raw image pixel values. Used to compute
                image_features if not provided directly. Defaults to None.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Array: Combined multimodal embeddings of shape (batch_size, sequence_length, hidden_size).

        Raises:
            ValueError: If input_ids is None.
        """
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")

        image_token_id = self.config.image_token_id
        if image_token_id >= self.vocab_size:
            llm_input_ids = jnp.where(input_ids == image_token_id, 0, input_ids)
        else:
            llm_input_ids = input_ids

        hidden_size = self.config.get_text_config().hidden_size
        inputs_embeds = super().compute_embedding(llm_input_ids)
        inputs_embeds = inputs_embeds * _gemma3_embed_scale(self.get_embedding(), hidden_size, inputs_embeds)

        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values)

        if image_features is not None:
            multimodal_embeddings = image_features.reshape(-1, image_features.shape[-1]).astype(inputs_embeds.dtype)
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=multimodal_embeddings,
                placeholder_token_id=image_token_id,
            )

        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        token_type_ids: Array | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> Gemma3ModelOutputWithPast:
        """Forward pass through the Gemma3 multimodal base model.

        Processes images through the vision tower (if provided), computes embeddings,
        and runs the language model on the combined multimodal representation.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch_size, sequence_length).
                Must be provided if inputs_embeds is None.
            pixel_values (Array | None, optional): Input images of shape
                (batch_size, channels, height, width). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask to avoid attention on padding tokens.
                Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information for attention. Defaults to None.
            position_ids (Array | None, optional): Position indices for each token. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode for optimizations. Defaults to None.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cached key-value states for generation. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Cache management metadata. Defaults to None.
            token_type_ids (Array | None, optional): Token type IDs for distinguishing image/text tokens.
                Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings. Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return hidden states. Defaults to None.
            **lm_kwargs: Additional arguments passed to the language model.

        Returns:
            Gemma3ModelOutputWithPast: Contains last_hidden_state, image_hidden_states,
                past_key_values, optional hidden_states, and attentions.

        Raises:
            ValueError: If both input_ids and inputs_embeds are provided or both are None.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        image_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values)

        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids,
                image_features=image_features,
            )
        elif image_features is not None:
            if input_ids is None:
                special_image_mask = inputs_embeds == self.get_embedding()(
                    jnp.array(self.config.image_token_id, dtype="i4")
                )
            else:
                special_image_mask = jnp.expand_dims(input_ids == self.config.image_token_id, axis=-1)
                special_image_mask = jnp.broadcast_to(special_image_mask, inputs_embeds.shape)
            inputs_embeds = jnp.place(
                inputs_embeds,
                special_image_mask,
                image_features.astype(inputs_embeds.dtype),
                inplace=False,
            )

        outputs = self.language_model(
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            **lm_kwargs,
        )
        return Gemma3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ) -> TransformerCache:
        """Initialize the KV cache for autoregressive generation.

        Args:
            batch_size (int): Batch size for the cache.
            max_length (int): Maximum sequence length for the cache.
            starts (int | None, optional): Starting position for generation. Defaults to None.
            shardings (dict | None, optional): Sharding specifications for distributed caching.
                Defaults to None.
            pad_token_id (int | None, optional): Padding token ID. Defaults to None.

        Returns:
            TransformerCache: Initialized cache for the language model.
        """
        return self.language_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)  # pyright: ignore[reportReturnType]

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
    ) -> dict:
        """Prepare inputs for autoregressive generation.

        Prepares the language model inputs and adds pixel_values for multimodal generation.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            max_length (int): Maximum generation length.
            pad_token_id (int): Padding token ID.
            starts (int | None, optional): Starting position for generation. Defaults to None.
            pixel_values (Array | None, optional): Input images for the first generation step.
                Defaults to None.
            attention_mask (Array | None, optional): Attention mask. Defaults to None.
            token_type_ids (Array | None, optional): Token type IDs for multimodal inputs.
                Defaults to None.

        Returns:
            dict: Dictionary of model inputs including pixel_values.
        """
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        model_inputs["pixel_values"] = pixel_values
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs: dict) -> dict:
        """Update inputs for the next generation step.

        Removes pixel_values and token_type_ids after the first generation step
        since images are only processed once.

        Args:
            model_outputs: Outputs from the previous generation step.
            model_kwargs (dict): Current model keyword arguments.

        Returns:
            dict: Updated model kwargs for the next generation step.
        """
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("pixel_values", None)  # only effect first iter
        model_kwargs.pop("token_type_ids", None)  # only effect first iter
        return model_kwargs

    def get_encoder(self):
        """Return the vision tower (used as the "encoder" for the VLM).

        Returns:
            spx.Module: The SigLIP-style vision tower mounted at
            ``self.vision_tower``.
        """
        return self.vision_tower

    def get_decoder(self):
        """Return the text decoder backbone.

        Returns:
            Gemma3TextModel: The decoder returned by the language model's
            :meth:`Gemma3TextModel.get_decoder`.
        """
        return self.language_model.get_decoder()

    def get_lm_head(self):
        """Return the LM head.

        Raises:
            NotImplementedError: The bare multimodal backbone carries no LM
                head; see :class:`Gemma3ForConditionalGeneration`.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the text token embedding layer.

        Returns:
            Embed: The ``embed_tokens`` lookup table of the language model.
        """
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Gemma3Config, model_type="gemma3")
class Gemma3ForConditionalGeneration(BaseVisionLanguageModule[Gemma3Model, Gemma3Config]):  # type: ignore
    """Gemma3 multimodal language model for conditional generation.

    Combines a vision tower, language model, and multi-modal projector for
    vision-language tasks such as image captioning, visual question answering,
    and multimodal dialogue. Inherits from BaseVisionLanguageModule.

    Features:
    - Vision tower for encoding images into feature representations
    - Multi-modal projector for aligning vision and text embeddings
    - Language model with alternating global/sliding window attention
    - Final logit softcapping for improved training stability

    Attributes:
        config (Gemma3Config): Configuration for the multimodal model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: Precision setting for JAX operations.

    Class Attributes:
        _task_type: IMAGE_TEXT_TO_TEXT task type
        _model_type: "gemma3" model identifier
        _supports_video: False (Gemma3 is image-only)
        _uses_mrope: False (uses standard RoPE)
    """

    # Class attributes for registration and capabilities
    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "gemma3"
    _config_class = Gemma3Config
    _auto_register = False  # Already registered via decorator
    _supports_video = False
    _uses_mrope = False

    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Gemma3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma3 for conditional generation.

        Args:
            config (Gemma3Config): Multimodal model configuration containing vision_config
                and text_config.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matrix operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=Gemma3Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=getattr(config, "vision_feature_layer", -1),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", "default"),
            image_token_index=getattr(config, "image_token_id", None),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            lm_head_bias=False,
        )

    def get_image_features(
        self,
        pixel_values: Float[Array, "batch channels height width"],
        **kwargs,
    ) -> Float[Array, "batch num_patches hidden"]:
        """Extract and project image features from pixel values.

        Delegates to the base model's get_image_features implementation.

        Args:
            pixel_values: Input image pixel values
            **kwargs: Additional arguments (unused for Gemma3)

        Returns:
            Projected image features ready for merging with text embeddings
        """
        return self.base_model.get_image_features(pixel_values)

    def compute_embedding(self, input_ids: Int[Array, "batch seq_len"], *args, **kwargs) -> Array:
        """Compute embeddings for multimodal inputs.

        Delegates to the base model's compute_embedding method to handle both
        text and image embedding computation.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            *args: Additional positional arguments passed to base model.
            **kwargs: Additional keyword arguments (e.g., image_features, pixel_values).

        Returns:
            Array: Combined multimodal embeddings.
        """
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        token_type_ids: Array | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Forward pass for the Gemma3 model.

        Args:
            input_ids: Input token IDs (batch_size, sequence_length)
            pixel_values: Input pixel values for images
            attention_mask: Attention mask
            mask_info: Mask information
            position_ids: Position IDs for text
            mode: Runtime mode
            past_key_values: Cached keys/values for language model
            cache_metadata: Metadata for paged attention
            apply_lm_head: Whether to apply the LM head
            token_type_ids: Token type IDs for distinguishing image/text tokens
            inputs_embeds: Input embeddings (alternative to input_ids)
            output_attentions: Whether to output attentions
            output_hidden_states: Whether to output hidden states
            **lm_kwargs: Additional arguments passed to the language model

        Returns:
            VLMCausalLMOutput: Model outputs including logits and optional states
        """
        outputs = self.base_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            **lm_kwargs,
        )
        hidden_states = outputs.last_hidden_state

        lm_logits = None
        if apply_lm_head:
            lm_logits = self.compute_lm_logits(hidden_states)

        return Gemma3CausalLMOutputWithPast(
            logits=lm_logits,
            last_hidden_state=hidden_states,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states if pixel_values is not None else None,
        )

    def apply_lm_head(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Apply the language modeling head with optional logit softcapping.

        Gemma3 uses final_logit_softcapping to prevent extreme logit values,
        which improves training stability.

        Args:
            hidden_states: Hidden states from the model

        Returns:
            LM logits with optional softcapping applied
        """
        lm_logits = super().apply_lm_head(hidden_states)
        if self.config.get_text_config().final_logit_softcapping is not None:
            cap = jnp.array(self.config.get_text_config().final_logit_softcapping, dtype=lm_logits.dtype)
            lm_logits = cap * jax.nn.tanh(lm_logits / cap)
        return lm_logits

    def get_lm_logit_postprocess(self):
        """Capture VLM logits' optional soft-cap followed by base clipping.

        Unlike the text-only head, this head soft-caps in ``apply_lm_head``
        before ``compute_lm_logits`` applies the base clipping stage.

        Returns:
            Scalar-only logit postprocessor, or ``None`` for identity.
        """
        clip_fn = self.get_base_lm_logit_postprocess()
        cap_value = self.config.get_text_config().final_logit_softcapping
        if cap_value is None:
            return clip_fn

        def _postprocess(logits):
            """Soft-cap raw VLM logits, then clip the result."""
            cap = jnp.array(cap_value, dtype=logits.dtype)
            logits = cap * jax.nn.tanh(logits / cap)
            return clip_fn(logits) if clip_fn is not None else logits

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Build a trace-safe VLM projection with soft-capping before clipping.

        Args:
            vocab_shard_stage: Optional pipeline-stage hint forwarded to the
                raw projection helper.

        Returns:
            Callable mapping hidden states ``[B, T, H]`` to logits ``[B, T, V]``.
        """
        base_fn = EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        postprocess = self.get_lm_logit_postprocess()

        def _project(hidden_states):
            """Project without remat and preserve the full-logit transform order."""
            logits = base_fn(hidden_states)
            return postprocess(logits) if postprocess is not None else logits

        return _project

    def init_cache(
        self,
        batch_size: int,
        max_length: int,
        starts: int | None = None,
        shardings: dict | None = None,
        pad_token_id: int | None = None,
    ) -> TransformerCache:
        """Initialize the KV cache for autoregressive generation.

        Args:
            batch_size (int): Batch size for the cache.
            max_length (int): Maximum sequence length for the cache.
            starts (int | None, optional): Starting position for generation. Defaults to None.
            shardings (dict | None, optional): Sharding specifications for distributed caching.
                Defaults to None.
            pad_token_id (int | None, optional): Padding token ID. Defaults to None.

        Returns:
            TransformerCache: Initialized cache for the language model.
        """
        return self.base_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def get_vision_tower(self) -> spx.Module:
        """Return the SigLIP vision tower component.

        Returns:
            spx.Module: The ``vision_tower`` sub-module of the base model.
        """
        return self.base_model.vision_tower

    def get_projector(self) -> spx.Module:
        """Return the multimodal vision-to-text projector.

        Returns:
            spx.Module: The :class:`Gemma3MultiModalProjector` instance held
            by the base model.
        """
        return self.base_model.multi_modal_projector

    def get_language_model(self) -> spx.Module:
        """Return the text decoder language model component.

        Returns:
            spx.Module: The :class:`Gemma3TextModel` instance held by the
            base model.
        """
        return self.base_model.language_model
