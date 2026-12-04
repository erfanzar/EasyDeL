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

"""RoBERTa model implementation for EasyDeL.

This module implements Facebook AI's RoBERTa encoder-only transformer.
RoBERTa is a BERT-derivative trained with dynamic masking and larger
batches; architecturally it uses absolute (learned) position
embeddings, LayerNorm, GELU activations, and a token-type-free
embedding setup.

Exposes :class:`RobertaModel` (encoder trunk) and the task wrappers
:class:`RobertaForCausalLM`, :class:`RobertaForMaskedLM`,
:class:`RobertaForSequenceClassification`,
:class:`RobertaForTokenClassification`,
:class:`RobertaForMultipleChoice`, and :class:`RobertaForQuestionAnswering`.
"""

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax import numpy as jnp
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
from easydel.infra.base_module import EasyDeLBaseModule, EasyDeLLayerStackMixin
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    DecoderLayerOutput,
    MultipleChoiceModelOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.norms import LayerNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseQuestionAnsweringModule,
    BaseSequenceClassificationModule,
    BaseTaskModule,
    BaseTokenClassificationModule,
)

from .roberta_configuration import RobertaConfig as RobertaConfig


def dot_product_attention_weights(
    query,
    key,
    *,
    init_bias=None,
    dropout_rate=0.0,
    broadcast_dropout=False,
    dtype=None,
    precision=None,
    dropout_rng=None,
    softmax_dtype=None,
):
    """Compute scaled dot-product attention weights without applying values.

    Returns the softmax over query/key dot products, scaled by
    ``1/sqrt(depth)``, with an optional additive bias and optional
    dropout. Used by RoBERTa's encoder attention.

    Args:
        query: Query tensor of shape ``(..., q, h, d)``.
        key: Key tensor of shape ``(..., k, h, d)``.
        init_bias: Optional additive attention bias broadcastable to
            ``(..., h, q, k)`` (e.g. an attention mask), or a zero-argument
            callable returning that bias. ``None`` means no bias.
        dropout_rate: Probability of dropping individual attention
            weights after softmax. Defaults to ``0.0`` (disabled). Dropout is
            only applied when ``dropout_rng`` is also given, so evaluation
            (no rng) is always deterministic.
        broadcast_dropout: When ``True`` the dropout mask is shared across
            all leading batch dimensions (it only varies over ``h, q, k``).
        dtype: Optional dtype the returned weights are cast to.
        precision: Matmul precision for the query/key contraction.
        dropout_rng: PRNG key used to draw the dropout mask. ``None`` disables
            dropout regardless of ``dropout_rate``.
        softmax_dtype: Optional dtype of the softmax accumulator (use the
            config's ``attn_softmax_dtype``). ``None`` keeps the input dtype.

    Returns:
        Attention weight tensor of shape ``(..., h, q, k)`` with the
        softmax applied along the key axis.
    """
    depth = query.shape[-1]
    attn_scores = jnp.einsum("...qhd,...khd->...hqk", query, key, precision=precision) / jnp.sqrt(depth).astype(
        query.dtype
    )
    if softmax_dtype is not None:
        attn_scores = attn_scores.astype(softmax_dtype)
    if callable(init_bias):
        init_bias = init_bias()
    if init_bias is not None:
        attn_scores = attn_scores + init_bias
    attn_weights = jax.nn.softmax(attn_scores, axis=-1)
    if dropout_rate > 0.0 and dropout_rng is not None:
        keep_prob = 1.0 - dropout_rate
        if broadcast_dropout:
            mask_shape = (1,) * (attn_weights.ndim - 3) + tuple(attn_weights.shape[-3:])
        else:
            mask_shape = attn_weights.shape
        mask = jax.random.bernoulli(dropout_rng, keep_prob, mask_shape)
        attn_weights = jnp.where(mask, attn_weights / keep_prob, 0)
    if dtype is not None:
        attn_weights = attn_weights.astype(dtype)
    return attn_weights


class RobertaEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Embedding layer for RoBERTa model.

    This layer constructs the combined embeddings from word, position, and
    token type embeddings used in the RoBERTa encoder. It includes layer
    normalization and dropout for regularization.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations. Defaults to jnp.float32.
        param_dtype (jnp.dtype): Data type for parameters. Defaults to jnp.float32.
        precision (lax.Precision): Precision setting for JAX operations.
        word_embeddings (Embed): Token embedding layer.
        position_embeddings (Embed): Position embedding layer.
        token_type_embeddings (Embed): Token type (segment) embedding layer.
        LayerNorm (LayerNorm): Layer normalization applied after embedding sum.
        dropout (nn.Dropout): Dropout layer for regularization.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa embeddings layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.word_embeddings = Embed(
                num_embeddings=self.config.vocab_size,
                features=self.config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.position_embeddings = Embed(
                num_embeddings=self.config.max_position_embeddings,
                features=self.config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.token_type_embeddings = Embed(
                num_embeddings=self.config.type_vocab_size,
                features=self.config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.LayerNorm = LayerNorm(
                self.config.hidden_size,
                epsilon=self.config.layer_norm_eps,
                param_dtype=param_dtype,
                dtype=dtype,
                rngs=rngs,
            )
        self.dropout = nn.Dropout(
            rate=self.config.hidden_dropout_prob,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids,
        token_type_ids,
        position_ids,
        attention_mask,
    ):
        """Forward pass of the RobertaEmbeddings layer.

        Computes the combined embeddings by summing word, position, and token type
        embeddings, then applies layer normalization and dropout.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            token_type_ids (Array): Token type IDs of shape (batch_size, sequence_length)
                for distinguishing different segments (e.g., sentence A vs B).
            position_ids (Array): Position IDs of shape (batch_size, sequence_length)
                for positional encoding.
            attention_mask (Array): Attention mask of shape (batch_size, sequence_length)
                indicating which tokens to attend to.

        Returns:
            Array: Combined embeddings of shape (batch_size, sequence_length, hidden_size)
                after layer normalization and dropout.
        """
        inputs_embeds = self.word_embeddings(input_ids.astype("i4"))
        position_embeds = self.position_embeddings(position_ids.astype("i4"))
        token_type_embeddings = self.token_type_embeddings(token_type_ids.astype("i4"))

        hidden_states = checkpoint_name(inputs_embeds + token_type_embeddings + position_embeds, "embeddings")

        hidden_states = self.LayerNorm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class RobertaSelfAttention(AttentionModule):
    """Multi-head self-attention module for RoBERTa.

    This module implements the standard multi-head self-attention mechanism used
    throughout RoBERTa encoder layers. It supports both self-attention and
    cross-attention configurations.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        causal (bool): Whether to apply causal (unidirectional) attention masking.
            Defaults to False for bidirectional attention.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        head_dim (int): Dimension of each attention head.
        attention_performer (FlexibleAttentionModule): Module for computing attention.
        query (ColumnParallelLinear): Query projection layer.
        key (ColumnParallelLinear): Key projection layer.
        value (ColumnParallelLinear): Value projection layer.
    """

    def __init__(
        self,
        config: RobertaConfig,
        causal: bool = False,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa self-attention module.

        Args:
            config: RoBERTa model configuration.
            causal: Whether to apply causal (unidirectional) masking. Defaults to False.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.

        Raises:
            ValueError: If hidden_size is not divisible by num_attention_heads.
        """
        super().__init__(config)
        self.causal = causal
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.head_dim = self.config.hidden_size // self.config.num_attention_heads
        if self.config.hidden_size % self.config.num_attention_heads != 0:
            raise ValueError(
                "`config.hidden_size`: {self.config.hidden_size} has to be a multiple of `config.num_attention_heads` "
                "                   : {self.config.num_attention_heads}"
            )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            requires_cache=False,  # RoBERTa is encoder-only, doesn't need KV cache
        )
        self.query = ColumnParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )
        self.key = ColumnParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )
        self.value = ColumnParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )

    def _split_heads(self, hidden_states):
        """Splits the hidden states into multiple attention heads.

        Args:
            hidden_states (Array): Hidden states of shape (batch, seq_len, hidden_size).

        Returns:
            Array: Reshaped states of shape (batch, seq_len, num_heads, head_dim).
        """
        return hidden_states.reshape((*hidden_states.shape[:2], self.config.num_attention_heads, self.head_dim))

    def _merge_heads(self, hidden_states):
        """
        Merges the attention heads into a single hidden state tensor.

        Args:
            hidden_states (Array): The hidden states with separate head dimensions.

        Returns:
            Array: The hidden states with merged head dimensions.
        """
        return hidden_states.reshape((*hidden_states.shape[:2], self.config.hidden_size))

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        layer_head_mask: Bool[Array, "num_heads"] | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        key_value_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool = False,
    ):
        """Forward pass of the RobertaSelfAttention module.

        Computes multi-head self-attention (or cross-attention if key_value_states
        is provided) on the input hidden states.

        Args:
            hidden_states (Array): Input hidden states of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo, optional): Pre-computed mask information for attention.
            layer_head_mask (Array, optional): Mask for individual attention heads of shape
                (num_heads,). Used to selectively disable specific heads.
            mode (RUNTIME_MODE_TYPES): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).
            cache_view (TransformerCacheView | RaggedPagesCacheView, optional): Cache view
                for key/value states in autoregressive generation.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata, optional): Metadata
                for cache handling.
            key_value_states (Array, optional): Key/value states for cross-attention.
                If provided, performs cross-attention instead of self-attention.
            output_attentions (bool): Whether to return attention weights.

        Returns:
            AttentionLayerOutput: Named tuple containing:
                - attention_output: Attention output of shape (batch, seq_len, hidden_dim)
                - attention_weight: Attention weights if output_attentions=True, else None
                - cache_view: Updated cache view
        """
        is_cross_attention = key_value_states is not None

        query_states = checkpoint_name(self.query(hidden_states), "attn_query")
        if is_cross_attention:
            key_states = checkpoint_name(self.key(key_value_states), "attn_key")
            value_states = checkpoint_name(self.value(key_value_states), "attn_value")
        else:
            key_states = checkpoint_name(self.key(hidden_states), "attn_key")
            value_states = checkpoint_name(self.value(hidden_states), "attn_value")

        query_states = self._split_heads(query_states)
        key_states = self._split_heads(key_states)
        value_states = self._split_heads(value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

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
        )

        if layer_head_mask is None:
            out = self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                causal=self.causal,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
            )
            attn_weights = out.attention_weights
            attn_output = out.attention_outputs
            if out.cache_view is not None:
                cache_view = out.cache_view
        else:
            visibility = mask_info.get_or_compute_attention_mask() if mask_info is not None else None
            if mask_info is not None and self.causal and not is_cross_attention and not mask_info.causal_mask_baked_in:
                # The performer normally applies causality. The explicit head-mask
                # path must do so too, using the positions updated by the cache.
                mask_info = mask_info.replace()
                q_positions, kv_positions = mask_info.get_or_compute_positions()
                visibility = visibility & (kv_positions[:, None, None, :] <= q_positions[:, None, :, None])
                mask_info = mask_info.replace(attention_mask=visibility, causal_mask_baked_in=True)
                init_attention_bias = mask_info.create_bias(self.dtype)
            dropout_rate = self.config.attention_probs_dropout_prob
            dropout_rng = None
            if self.training and dropout_rate > 0.0 and getattr(self, "rngs", None) is not None:
                dropout_rng = self.rngs.key("dropout")
            attn_weights = dot_product_attention_weights(
                query_states,
                key_states,
                init_bias=init_attention_bias,
                dropout_rate=dropout_rate,
                broadcast_dropout=True,
                dtype=self.dtype,
                precision=self.precision,
                dropout_rng=dropout_rng,
                softmax_dtype=getattr(self.config, "attn_softmax_dtype", jnp.float32),
            )
            if visibility is not None:
                # Zero fully-masked query rows to match VanillaAttn._forward_segmented
                # so head_mask=ones preserves exact parity with head_mask=None.
                vis_mask = visibility[..., : attn_weights.shape[-2], : attn_weights.shape[-1]]
                attn_weights = jnp.where(vis_mask, attn_weights, jnp.zeros_like(attn_weights))

            attn_weights = jnp.einsum("...hqk,h->...hqk", attn_weights, layer_head_mask)
            attn_output = jnp.einsum("...hqk,...khd->...qhd", attn_weights, value_states)

        attn_output = checkpoint_name(
            self.shard_attention_prod(attn_output.reshape((*attn_output.shape[:2], -1))), "attn_output"
        )

        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights if output_attentions else None,
            cache_view=cache_view,
        )


class RobertaSelfOutput(spx.Module):
    """Output projection layer following RoBERTa self-attention.

    This module applies a dense projection, dropout, and residual connection
    with layer normalization after the self-attention operation.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (RowParallelLinear): Dense projection layer.
        LayerNorm (LayerNorm): Layer normalization for residual connection.
        dropout (nn.Dropout): Dropout layer for regularization.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa self-output projection layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.LayerNorm = LayerNorm(
            self.config.hidden_size,
            epsilon=self.config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.dropout = nn.Dropout(rate=self.config.hidden_dropout_prob, rngs=rngs)

    def forward(self, hidden_states, input_tensor):
        """Forward pass of the RobertaSelfOutput layer.

        Args:
            hidden_states (Array): Output from the self-attention layer of shape
                (batch, seq_len, hidden_dim).
            input_tensor (Array): Original input to the attention block for residual
                connection of shape (batch, seq_len, hidden_dim).

        Returns:
            Array: Output hidden states of shape (batch, seq_len, hidden_dim) after
                projection, dropout, and layer normalization with residual connection.
        """
        hidden_states = checkpoint_name(self.dense(hidden_states), "attn_dense")
        hidden_states = self.dropout(hidden_states)
        hidden_states = checkpoint_name(self.LayerNorm(hidden_states + input_tensor), "residual")
        return hidden_states


class RobertaAttention(spx.Module):
    """Full attention module combining self-attention and output projection.

    This module wraps the self-attention mechanism and its output projection,
    providing the complete attention sub-layer used in each RoBERTa encoder layer.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        causal (bool): Whether to apply causal attention masking.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        self (RobertaSelfAttention): Self-attention module.
        output (RobertaSelfOutput): Output projection module.
    """

    def __init__(
        self,
        config: RobertaConfig,
        causal: bool = False,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa attention module.

        Args:
            config: RoBERTa model configuration.
            causal: Whether to apply causal masking. Defaults to False.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.causal = causal
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.self = RobertaSelfAttention(
            config=config,
            causal=causal,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.output = RobertaSelfOutput(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states,
        mask_info: MaskInfo | None,
        layer_head_mask,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        key_value_states=None,
        output_attentions: bool = False,
    ):
        """Forward pass of the RobertaAttention module.

        Args:
            hidden_states (Array): Input hidden states of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo, optional): Pre-computed mask information for attention.
            layer_head_mask (Array): Mask for individual attention heads.
            mode (RUNTIME_MODE_TYPES): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).
            cache_view (TransformerCacheView | RaggedPagesCacheView, optional): Cache view
                for key/value states.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata, optional): Metadata
                for cache handling.
            key_value_states (Array, optional): Key/value states for cross-attention.
            output_attentions (bool): Whether to return attention weights.

        Returns:
            AttentionLayerOutput: Output containing attention results with residual connection
                and layer normalization applied.
        """
        attn_outputs = self.self(
            hidden_states=hidden_states,
            mask_info=mask_info,
            mode=mode,
            layer_head_mask=layer_head_mask,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            key_value_states=key_value_states,
            output_attentions=output_attentions,
        )

        hidden_states = self.output(attn_outputs.attention_output, hidden_states)

        return attn_outputs.replace(attention_output=hidden_states)


class RobertaIntermediate(spx.Module):
    """Intermediate (up-projection) layer of the RoBERTa feed-forward network.

    This module implements the first dense layer of the two-layer MLP used
    in each RoBERTa encoder layer, expanding the hidden dimension to the
    intermediate size and applying an activation function.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (ColumnParallelLinear): Dense layer projecting to intermediate size.
        activation (callable): Activation function (typically GELU).
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa intermediate (up-projection) layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = ColumnParallelLinear(
            self.config.hidden_size,
            self.config.intermediate_size,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.activation = ACT2FN[self.config.hidden_act]

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Forward pass of the RobertaIntermediate layer.

        Args:
            hidden_states (Array): Input hidden states of shape
                (batch, seq_len, hidden_dim).

        Returns:
            Array: Intermediate hidden states of shape (batch, seq_len, intermediate_size)
                after dense projection and activation.
        """
        hidden_states = checkpoint_name(self.dense(hidden_states), "mlp_up")
        hidden_states = checkpoint_name(self.activation(hidden_states), "mlp_gate")
        return hidden_states


class RobertaOutput(spx.Module):
    """Output (down-projection) layer of the RoBERTa feed-forward network.

    This module implements the second dense layer of the two-layer MLP,
    projecting back from intermediate size to hidden size. Includes dropout
    for regularization and layer normalization with residual connection.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (RowParallelLinear): Dense layer projecting back to hidden size.
        dropout (nn.Dropout): Dropout layer for regularization.
        LayerNorm (LayerNorm): Layer normalization for residual connection.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa output (down-projection) layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            self.config.intermediate_size,
            self.config.hidden_size,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.dropout = nn.Dropout(
            rate=self.config.hidden_dropout_prob,
            rngs=rngs,
        )
        self.LayerNorm = LayerNorm(
            self.config.hidden_size,
            epsilon=self.config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(self, hidden_states, attention_output):
        """Forward pass of the RobertaOutput layer.

        Args:
            hidden_states (Array): Intermediate hidden states from RobertaIntermediate
                of shape (batch, seq_len, intermediate_size).
            attention_output (Array): Output from the attention sub-layer for residual
                connection of shape (batch, seq_len, hidden_dim).

        Returns:
            Array: Output hidden states of shape (batch, seq_len, hidden_dim) after
                down-projection, dropout, and layer normalization with residual.
        """
        hidden_states = checkpoint_name(self.dense(hidden_states), "mlp_down")
        hidden_states = self.dropout(hidden_states)
        hidden_states = checkpoint_name(self.LayerNorm(hidden_states + attention_output), "layer_output")
        return hidden_states


class RobertaLayer(spx.Module):
    """Single RoBERTa transformer encoder layer.

    This module represents a complete encoder layer in the RoBERTa model,
    containing self-attention, optional cross-attention, and feed-forward
    sub-layers with residual connections and layer normalization.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        attention (RobertaAttention): Self-attention sub-layer.
        intermediate (RobertaIntermediate): MLP up-projection sub-layer.
        output (RobertaOutput): MLP down-projection sub-layer.
        crossattention (RobertaAttention, optional): Cross-attention sub-layer
            for encoder-decoder configurations.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a single RoBERTa encoder layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.attention = RobertaAttention(
            config=config,
            causal=config.is_decoder,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.intermediate = RobertaIntermediate(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.output = RobertaOutput(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        if self.config.add_cross_attention:
            self.crossattention = RobertaAttention(
                config=config,
                causal=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

    def forward(
        self,
        hidden_states,
        mask_info: MaskInfo | None,
        layer_head_mask,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ):
        """Forward pass of a single RobertaLayer.

        Processes input through self-attention, optional cross-attention (if
        encoder_hidden_states provided), and feed-forward sub-layers.

        Args:
            hidden_states (Array): Input hidden states of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo, optional): Pre-computed mask information for self-attention.
            layer_head_mask (Array): Mask for individual attention heads.
            mode (RUNTIME_MODE_TYPES): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).
            cache_view (TransformerCacheView | RaggedPagesCacheView, optional): Cache view
                for key/value states.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata, optional): Metadata
                for cache handling.
            encoder_hidden_states (Array, optional): Hidden states from encoder for
                cross-attention in encoder-decoder configurations.
            encoder_mask_info (MaskInfo, optional): Mask information for encoder states.
            output_attentions (bool): Whether to return attention weights.

        Returns:
            DecoderLayerOutput: Named tuple containing:
                - hidden_states: Output hidden states of shape (batch, seq_len, hidden_dim)
                - attention_weight: Self-attention weights if output_attentions=True
                - cross_attention: Cross-attention weights if encoder_hidden_states provided
                  and output_attentions=True
                - cache_view: Updated cache view
        """
        attention_outputs = self.attention(
            hidden_states=hidden_states,
            mask_info=mask_info,
            layer_head_mask=layer_head_mask,
            cache_view=cache_view,
            mode=mode,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
        )
        attention_output = attention_outputs.attention_output

        cross_attention = None
        if encoder_hidden_states is not None:
            cross_attention_outputs = self.crossattention(
                hidden_states=attention_output,
                mask_info=encoder_mask_info,
                layer_head_mask=layer_head_mask,
                cache_view=None,  # Cross-attention typically doesn't use cache
                mode=mode,
                cache_metadata=None,
                key_value_states=encoder_hidden_states,
                output_attentions=output_attentions,
            )
            # HF feeds the cross-attention output (not the self-attention
            # output) into the feed-forward block.
            attention_output = cross_attention_outputs.attention_output
            cross_attention = cross_attention_outputs.attention_weight

        if self.config.use_scan_mlp:
            hidden_states = blockwise_ffn(
                lambda _h: self.output(self.intermediate(_h), _h),
                attention_output,
                self.config.scan_mlp_chunk_size,
            )
        else:
            hidden_states = self.intermediate(attention_output)
            hidden_states = self.output(hidden_states, attention_output)

        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attention_outputs.attention_weight if output_attentions else None,
            cross_attention=cross_attention,
            cache_view=attention_outputs.cache_view,
        )


class RobertaEncoder(EasyDeLLayerStackMixin, spx.Module):
    """Stack of RoBERTa encoder layers.

    This module contains the stack of transformer encoder layers that form
    the core of the RoBERTa model. Supports gradient checkpointing for
    memory-efficient training of deep models.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        layer (list[RobertaLayer]): List of encoder layers.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the RoBERTa encoder layer stack.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        block = RobertaLayer
        block = auto_remat(
            block,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layer = nn.ModuleList([])
        for _ in range(config.num_hidden_layers):
            with self.assign_layer_stage(_, total_layers=config.num_hidden_layers):
                self.layer.append(
                    block(
                        config=config,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

    def forward(
        self,
        hidden_states,
        mask_info: MaskInfo | None,
        head_mask,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_mask_info: MaskInfo | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass through all RoBERTa encoder layers.

        Processes input through the full stack of encoder layers, optionally
        collecting intermediate hidden states and attention weights.

        Args:
            hidden_states (Array): Input hidden states from embeddings of shape
                (batch, seq_len, hidden_dim).
            mask_info (MaskInfo, optional): Pre-computed mask information for attention.
            head_mask (Array): Mask for attention heads with shape (num_layers, num_heads).
            mode (RUNTIME_MODE_TYPES): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).
            encoder_hidden_states (Array, optional): Hidden states from encoder for
                cross-attention in encoder-decoder configurations.
            encoder_mask_info (MaskInfo, optional): Mask information for encoder states.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache, optional):
                Cached key/value states for efficient autoregressive generation.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata, optional): Metadata
                for cache handling.
            output_attentions (bool): Whether to return attention weights from all layers.
            output_hidden_states (bool): Whether to return hidden states from all layers.

        Returns:
            BaseModelOutputWithPastAndCrossAttentions: Named tuple containing:
                - last_hidden_state: Final layer output of shape (batch, seq_len, hidden_dim)
                - past_key_values: Updated cache for next generation step
                - hidden_states: Tuple of all layer outputs if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
                - cross_attentions: Tuple of cross-attention weights if output_attentions=True
                  and encoder_hidden_states is provided

        Raises:
            ValueError: If head_mask has incorrect number of layers specified.
        """
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_cross_attentions = () if (output_attentions and encoder_hidden_states is not None) else None

        if head_mask is not None:
            if head_mask.shape[0] != (len(self.layer)):
                raise ValueError(
                    f"The head_mask should be specified for {len(self.layer)} layer, but it is for                  "
                    f"       {head_mask.shape[0]}."
                )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(len(self.layer))

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        # Cross-attention aggregation grows a python tuple per layer and
        # ``head_mask`` is indexed per layer at the python level — both force
        # the trace path.
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or encoder_hidden_states is not None or head_mask is not None,
        )
        cache_views = views if trace_layers else None

        def _layer_loop(layer, carry):
            """Apply a single encoder layer inside the layer-stack scan.

            Body of ``self.layer.scan``; carries ``(hidden_states,
            cache_views, all_hidden_states, all_attentions,
            all_cross_attentions, layer_index)``, optionally accumulating
            per-layer hidden states, self-attention weights and
            cross-attention weights.
            """
            hidden_states, cv, all_hidden_states, all_attentions, all_cross_attentions, i = carry
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            with self._layer_stage_context(i, layers=self.layer):
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    layer_head_mask=head_mask[i] if head_mask is not None else None,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, i, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask_info=encoder_mask_info,
                    output_attentions=output_attentions,
                )

            hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, i, layers=self.layer)

            if output_attentions:
                all_attentions += (layer_outputs.attention_weight,)

            cv = self._layer_cache_view_update(
                cv,
                i,
                layer_outputs.cache_view,
                enabled=trace_layers,
                cache=past_key_values,
            )

            if output_attentions and encoder_hidden_states is not None:
                all_cross_attentions += (layer_outputs.cross_attention,)

            return hidden_states, cv, all_hidden_states, all_attentions, all_cross_attentions, i + 1

        hidden_states, _, all_hidden_states, all_attentions, all_cross_attentions, _ = self.layer.scan(
            _layer_loop,
            (hidden_states, cache_views, all_hidden_states, all_attentions, all_cross_attentions, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("text"),
        )
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            cross_attentions=all_cross_attentions,
            past_key_values=past_key_values,
        )


class RobertaPooler(spx.Module):
    """Pooling layer for sequence-level representations.

    This module extracts the representation of the first token ([CLS] token)
    and projects it through a dense layer with tanh activation, producing
    a fixed-size vector for sequence classification tasks.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (RowParallelLinear): Dense projection layer for pooled output.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa pooler layer.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Forward pass of the RobertaPooler layer.

        Extracts the first token representation and applies dense projection
        with tanh activation.

        Args:
            hidden_states (Array): Hidden states from encoder of shape
                (batch, seq_len, hidden_dim).

        Returns:
            Array: Pooled output of shape (batch, hidden_dim) representing
                the sequence-level encoding.
        """
        cls_hidden_state = hidden_states[:, 0]
        cls_hidden_state = self.dense(cls_hidden_state)
        return jax.nn.tanh(cls_hidden_state)


class RobertaLMHead(spx.Module):
    """Language modeling head for masked language modeling.

    This module implements the prediction head for masked language modeling (MLM)
    tasks on top of RoBERTa. It consists of a dense layer, GELU activation,
    layer normalization, and a decoder layer projecting to vocabulary size.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (RowParallelLinear): Dense transformation layer.
        layer_norm (LayerNorm): Layer normalization.
        decoder (RowParallelLinear): Projection layer to vocabulary size.
        bias (ArrayParam): Output bias for vocabulary predictions.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa language modeling head.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )
        self.layer_norm = LayerNorm(
            self.config.hidden_size,
            epsilon=self.config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.decoder = RowParallelLinear(
            self.config.hidden_size,
            self.config.vocab_size,
            dtype=dtype,
            use_bias=False,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )
        self.bias = ArrayParam.bound(
            shape=(self.config.vocab_size,),
            dtype=self.param_dtype,
            init_method="zeros",
            key=rngs.parameters,
        )

    def native_forward(self, hidden_states, shared_embedding=None):
        """Trace-safe LM-head forward bypassing ``auto_remat`` wrappers.

        Args:
            hidden_states (Array): Hidden states from encoder of shape
                (batch, seq_len, hidden_dim).
            shared_embedding (Array, optional): Shared embedding weights for
                weight tying. If provided, uses transposed embeddings as decoder weights.

        Returns:
            Array: Vocabulary logits of shape (batch, seq_len, vocab_size).
        """
        dense_forward = getattr(self.dense, "native_forward", self.dense)
        decoder_forward = getattr(self.decoder, "native_forward", self.decoder)
        hidden_states = dense_forward(hidden_states)
        hidden_states = ACT2FN["gelu"](hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = decoder_forward(
            hidden_states,
            w=shared_embedding.T if shared_embedding is not None else None,
        )
        bias = self.bias.astype(self.dtype)
        hidden_states += bias
        return hidden_states

    def forward(self, hidden_states, shared_embedding=None):
        """Forward pass of the RobertaLMHead.

        Transforms hidden states through dense layer, GELU activation,
        layer normalization, and decoder projection to produce vocabulary logits.

        Args:
            hidden_states (Array): Hidden states from encoder of shape
                (batch, seq_len, hidden_dim).
            shared_embedding (Array, optional): Shared embedding weights for
                weight tying. If provided, uses transposed embeddings as decoder weights.

        Returns:
            Array: Vocabulary logits of shape (batch, seq_len, vocab_size).
        """
        hidden_states = self.dense(hidden_states)
        hidden_states = ACT2FN["gelu"](hidden_states)
        hidden_states = self.layer_norm(hidden_states)

        # Tied weights are passed read-only as the kernel override: assigning
        # decoder.weight.value here mutates parameters under a transform
        # (IllegalMutationError), matching the apply_lm_head tied-head pattern.
        hidden_states = self.decoder(
            hidden_states,
            w=shared_embedding.T if shared_embedding is not None else None,
        )

        bias = self.bias.astype(self.dtype)
        hidden_states += bias
        return hidden_states


class RobertaClassificationHead(spx.Module):
    """Classification head for sequence-level classification tasks.

    This module implements the classification head used for sequence
    classification tasks like sentiment analysis. It takes the [CLS] token
    representation and applies dropout, dense layer, tanh activation,
    another dropout, and final projection to class logits.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        dense (RowParallelLinear): Hidden layer projection.
        dropout (nn.Dropout): Dropout for regularization.
        out_proj (RowParallelLinear): Output projection to number of labels.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa classification head.

        Args:
            config: RoBERTa model configuration with num_labels attribute.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            self.config.hidden_size,
            self.config.hidden_size,
            dtype=dtype,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        classifier_dropout = (
            self.config.classifier_dropout
            if self.config.classifier_dropout is not None
            else self.config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(
            rate=classifier_dropout,
            rngs=rngs,
        )
        self.out_proj = RowParallelLinear(
            self.config.hidden_size,
            self.config.num_labels,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(self.config.initializer_range),
            rngs=rngs,
        )

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Forward pass of the RobertaClassificationHead.

        Extracts [CLS] token, applies transformations, and projects to class logits.

        Args:
            hidden_states (Array): Hidden states from encoder of shape
                (batch, seq_len, hidden_dim).

        Returns:
            Array: Classification logits of shape (batch, num_labels).
        """
        hidden_states = hidden_states[:, 0, :]
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = jax.nn.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        return hidden_states


@register_module(TaskType.BASE_MODULE, config=RobertaConfig, model_type="roberta")
class RobertaModel(EasyDeLBaseModule):
    """RoBERTa base model implementation.

    This class implements the main RoBERTa encoder architecture, consisting of
    embedding layers (word, position, and token type), multiple encoder layers,
    and an optional pooling layer. RoBERTa uses dynamic masking and removes the
    next sentence prediction objective compared to BERT.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        embeddings (RobertaEmbeddings): Embedding layer for input processing.
        encoder (RobertaEncoder): Stack of transformer encoder layers.
        pooler (RobertaPooler, optional): Pooling layer for sequence-level representations.
        add_pooling_layer (bool): Whether to include the pooling layer.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        add_pooling_layer: bool = True,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the RoBERTa base model.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            add_pooling_layer: Whether to add a pooling layer on top. Defaults to True.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.embeddings = RobertaEmbeddings(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.encoder = RobertaEncoder(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.pooler = (
            RobertaPooler(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            if add_pooling_layer
            else None
        )
        self.add_pooling_layer = add_pooling_layer

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_attention_mask: Bool[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        mask_info: MaskInfo | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
    ):
        """Forward pass through the RoBERTa model.

        Processes input tokens through embeddings, encoder layers, and optional
        pooling layer. Supports bidirectional encoding and optional cross-attention
        for encoder-decoder configurations.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            attention_mask (Array, optional): Boolean mask of shape (batch_size, sequence_length)
                indicating which tokens to attend to (True) and which to ignore (False).
                Auto-generated as all ones if not provided.
            token_type_ids (Array, optional): Token type IDs of shape (batch_size, sequence_length)
                for distinguishing segments. Defaults to zeros if not provided.
            position_ids (Array, optional): Position indices of shape (batch_size, sequence_length).
                Auto-generated following RoBERTa's scheme if not provided.
            head_mask (Array, optional): Mask for attention heads with shape (num_layers, num_heads).
            encoder_hidden_states (Array, optional): Hidden states from encoder for cross-attention.
            encoder_attention_mask (Array, optional): Mask for encoder hidden states.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache, optional):
                Cached key/value states for efficient generation.
            output_attentions (bool): Whether to return attention weights from all layers.
            output_hidden_states (bool): Whether to return hidden states from all layers.
            mask_info (MaskInfo, optional): Pre-computed mask information. When given it is used
                as-is instead of deriving the mask from ``attention_mask``.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata, optional):
                Metadata for cache handling (including eSurge paged-attention metadata).
            mode (RUNTIME_MODE_TYPES, optional): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).
                Defaults to ``MODE_TRAIN`` when omitted.

        Returns:
            BaseModelOutputWithPoolingAndCrossAttentions: Named tuple containing:
                - last_hidden_state: Final layer output of shape (batch, seq_len, hidden_size)
                - pooler_output: Pooled [CLS] representation if add_pooling_layer=True
                - hidden_states: Tuple of all layer outputs if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
                - cross_attentions: Tuple of cross-attention weights if applicable
        """
        if token_type_ids is None:
            token_type_ids = jnp.zeros_like(input_ids)

        if attention_mask is None:
            attention_mask = jnp.ones_like(input_ids, dtype=jnp.bool_)
        else:
            attention_mask = attention_mask.astype(jnp.bool_)
        if position_ids is None:
            # Match HuggingFace RoBERTa's `create_position_ids_from_input_ids`:
            # non-padding tokens (input_ids != padding_idx) count up from
            # `padding_idx + 1`; padding tokens stay at `padding_idx`.
            padding_idx = getattr(self.config, "pad_token_id", 0) or 0
            not_pad = (input_ids != padding_idx).astype("i4")
            previous_length = 0
            if past_key_values is not None and past_key_values.views:
                first_view = past_key_values.views[0]
                if isinstance(first_view, TransformerCacheView):
                    previous_length = first_view.indexes[:, None]
            position_ids = (jnp.cumsum(not_pad, axis=1) + previous_length) * not_pad + jnp.asarray(
                padding_idx, dtype="i4"
            )

        hidden_states = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
        )

        encoder_mask_info = None
        if encoder_hidden_states is not None:
            batch_size = hidden_states.shape[0]
            decoder_seq_len = hidden_states.shape[1]
            encoder_seq_len = encoder_hidden_states.shape[1]

            # Create cross-attention mask: [batch, decoder_seq, encoder_seq]
            if encoder_attention_mask is not None:
                # Broadcast encoder mask to match decoder queries
                # encoder_attention_mask: [batch, encoder_seq] -> [batch, decoder_seq, encoder_seq]
                cross_attn_mask = jnp.broadcast_to(
                    encoder_attention_mask[:, None, :], (batch_size, decoder_seq_len, encoder_seq_len)
                )
            else:
                cross_attn_mask = jnp.ones((batch_size, decoder_seq_len, encoder_seq_len), dtype=jnp.bool_)

            encoder_mask_info = MaskInfo.from_attention_mask(
                attention_mask=cross_attn_mask[:, None, :, :],
            )

        outputs = self.encoder(
            hidden_states=hidden_states,
            mask_info=mask_info,
            head_mask=head_mask,
            mode=mode if mode is not None else common_types.MODE_TRAIN,
            encoder_hidden_states=encoder_hidden_states,
            encoder_mask_info=encoder_mask_info,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = checkpoint_name(outputs.last_hidden_state, "model_output")

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        pooled = self.pooler(hidden_states) if self.add_pooling_layer else None

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden_states,
            pooler_output=pooled,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
            past_key_values=outputs.past_key_values,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        """
        return self

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        RoBERTa is an encoder-only model.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        Base Models don't have a Language Model Head.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.embeddings


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=RobertaConfig, model_type="roberta")
class RobertaForSequenceClassification(BaseSequenceClassificationModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model with a classification head for sequence classification.

    This model extends the base RoBERTa model by adding a classification head
    on top for sequence-level classification tasks such as sentiment analysis,
    natural language inference, or text categorization.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        roberta (RobertaModel): Base RoBERTa encoder model.
        classifier (RobertaClassificationHead): Classification head for sequence labels.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa for sequence classification.

        Args:
            config: RoBERTa model configuration with num_labels attribute.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        roberta = RobertaModel(
            config=config,
            dtype=dtype,
            add_pooling_layer=False,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        BaseTaskModule.__init__(
            self,
            config=config,
            base_model=roberta,
            base_model_name="roberta",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy="first",
        )
        self.classifier = RobertaClassificationHead(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass for sequence classification.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            attention_mask (Array, optional): Attention mask of shape (batch_size, sequence_length).
            token_type_ids (Array, optional): Token type IDs for segment distinction.
            position_ids (Array, optional): Position indices for positional encoding.
            head_mask (Array, optional): Mask for attention heads.
            output_attentions (bool): Whether to return attention weights.
            output_hidden_states (bool): Whether to return all hidden states.

        Returns:
            SequenceClassifierOutput: Named tuple containing:
                - logits: Classification logits of shape (batch, num_labels)
                - hidden_states: Tuple of hidden states if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
        """
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        sequence_output = outputs[0]
        logits = self.classifier(sequence_output)

        return SequenceClassifierOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the underlying RoBERTa transformer encoder.

        Returns:
            RobertaModel: The encoder stack that produces token hidden
            states; the classifier consumes only the ``[CLS]``-position
            output.
        """
        return self.roberta

    def get_decoder(self):
        """RoBERTa is encoder-only — no decoder is available.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """No LM head — this wrapper provides a classification head.

        Raises:
            NotImplementedError: Always. Use
                :class:`RobertaForMaskedLM` for masked-LM logits.
        """
        raise NotImplementedError("This model has a sequence classification head, not a language model head.")

    def get_embedding(self):
        """Return the RoBERTa word/position/type embedding stack.

        Returns:
            spx.Module: The embedding module exposed by
            :meth:`RobertaModel.get_embedding`.
        """
        return self.roberta.get_embedding()

    def get_task_head(self):
        """Return the sequence-level classification head.

        Returns:
            RobertaClassificationHead: The MLP that maps the ``[CLS]``
            hidden state to ``num_labels`` class logits.
        """
        return self.classifier


class RobertaForMultipleChoice(EasyDeLBaseModule):
    """RoBERTa model for multiple-choice classification tasks.

    This model extends RoBERTa for multiple-choice tasks where each example
    has several possible answers. The input is reshaped to process all choices
    in parallel, and the model outputs a score for each choice.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        roberta (RobertaModel): Base RoBERTa encoder model with pooling.
        dropout (nn.Dropout): Dropout layer for regularization.
        classifier (ColumnParallelLinear): Linear layer projecting to single score per choice.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa for multiple-choice classification.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.roberta = RobertaModel(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.dropout = nn.Dropout(
            rate=self.config.hidden_dropout_prob,
            rngs=rngs,
        )
        self.classifier = ColumnParallelLinear(
            self.config.hidden_size,
            1,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass for multiple-choice classification.

        Reshapes inputs from (batch, num_choices, seq_len) to (batch*num_choices, seq_len),
        processes through RoBERTa, and produces scores for each choice.

        Args:
            input_ids (Array): Input token IDs of shape (batch, num_choices, seq_len).
            attention_mask (Array): Attention mask of shape (batch, num_choices, seq_len).
            token_type_ids (Array): Token type IDs of shape (batch, num_choices, seq_len).
            position_ids (Array): Position IDs of shape (batch, num_choices, seq_len).
            head_mask (Array): Mask for attention heads.
            output_attentions (bool): Whether to return attention weights.
            output_hidden_states (bool): Whether to return all hidden states.

        Returns:
            MultipleChoiceModelOutput: Named tuple containing:
                - logits: Choice scores of shape (batch, num_choices)
                - hidden_states: Tuple of hidden states if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
        """
        num_choices = input_ids.shape[1]
        input_ids = input_ids.reshape(-1, input_ids.shape[-1]) if input_ids is not None else None
        attention_mask = attention_mask.reshape(-1, attention_mask.shape[-1]) if attention_mask is not None else None
        token_type_ids = token_type_ids.reshape(-1, token_type_ids.shape[-1]) if token_type_ids is not None else None
        position_ids = position_ids.reshape(-1, position_ids.shape[-1]) if position_ids is not None else None

        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        reshaped_logits = logits.reshape(-1, num_choices)

        return MultipleChoiceModelOutput(
            logits=reshaped_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the underlying RoBERTa transformer encoder.

        Returns:
            RobertaModel: The encoder stack run independently for each
            of the reshaped ``num_choices`` candidates before pooling.
        """
        return self.roberta

    def get_decoder(self):
        """RoBERTa is encoder-only — no decoder is available.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """No LM head — this wrapper produces a per-choice score.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This model has a multiple choice classification head, not a language model head.")

    def get_embedding(self):
        """Return the RoBERTa embedding stack.

        Returns:
            spx.Module: Same word/position/type embedding the encoder
            uses; shared across all choices in the batch.
        """
        return self.roberta.get_embedding()


class RobertaForTokenClassification(BaseTokenClassificationModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model with a token classification head.

    This model extends RoBERTa for token-level classification tasks such as
    Named Entity Recognition (NER) or Part-of-Speech (POS) tagging, where
    each token in the sequence receives a label.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        roberta (RobertaModel): Base RoBERTa encoder model without pooling.
        dropout (nn.Dropout): Dropout layer for regularization.
        classifier (nn.Linear): Linear layer projecting to number of labels per token.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa for token classification.

        Args:
            config: RoBERTa model configuration with num_labels attribute.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        roberta = RobertaModel(
            config=config,
            dtype=dtype,
            add_pooling_layer=False,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        super().__init__(
            config=config,
            base_model=roberta,
            base_model_name="roberta",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            classifier_dropout=classifier_dropout,
            classifier_bias=True,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass for token classification.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            attention_mask (Array): Attention mask of shape (batch_size, sequence_length).
            token_type_ids (Array): Token type IDs for segment distinction.
            position_ids (Array): Position indices for positional encoding.
            head_mask (Array): Mask for attention heads.
            output_attentions (bool): Whether to return attention weights.
            output_hidden_states (bool): Whether to return all hidden states.

        Returns:
            TokenClassifierOutput: Named tuple containing:
                - logits: Token classification logits of shape (batch, seq_len, num_labels)
                - hidden_states: Tuple of hidden states if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
        """
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs.last_hidden_state

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        hidden_states = self.dropout(hidden_states)
        logits = self.classifier(hidden_states)

        return TokenClassifierOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the underlying RoBERTa transformer encoder.

        Returns:
            RobertaModel: Encoder used to compute per-token contextual
            representations consumed by the per-token classifier.
        """
        return self.roberta

    def get_decoder(self):
        """RoBERTa is encoder-only — no decoder is available.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """No LM head — this wrapper provides a token-level classifier.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This model has a token classification head, not a language model head.")

    def get_embedding(self):
        """Return the RoBERTa embedding stack.

        Returns:
            spx.Module: The shared word/position/type embedding module.
        """
        return self.roberta.get_embedding()

    def get_task_head(self):
        """Return the per-token classification head.

        Returns:
            ColumnParallelLinear: Linear layer mapping each token's
            hidden state to ``num_labels`` class logits.
        """
        return self.classifier


class RobertaForQuestionAnswering(BaseQuestionAnsweringModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model for extractive question answering.

    This model extends RoBERTa for extractive QA tasks where the answer is
    a span within the input context. It predicts start and end positions
    of the answer span.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        roberta (RobertaModel): Base RoBERTa encoder model without pooling.
        qa_outputs (nn.Linear): Linear layer for start/end position predictions.
    """

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa for extractive question answering.

        Args:
            config: RoBERTa model configuration with num_labels=2 for
                start/end span prediction.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        roberta = RobertaModel(
            config=config,
            dtype=dtype,
            add_pooling_layer=False,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        super().__init__(
            config=config,
            base_model=roberta,
            base_model_name="roberta",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass for question answering.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            attention_mask (Array): Attention mask of shape (batch_size, sequence_length).
            token_type_ids (Array): Token type IDs for segment distinction.
            position_ids (Array): Position indices for positional encoding.
            head_mask (Array): Mask for attention heads.
            output_attentions (bool): Whether to return attention weights.
            output_hidden_states (bool): Whether to return all hidden states.

        Returns:
            QuestionAnsweringModelOutput: Named tuple containing:
                - start_logits: Start position logits of shape (batch, seq_len)
                - end_logits: End position logits of shape (batch, seq_len)
                - hidden_states: Tuple of hidden states if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
        """
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs.last_hidden_state

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        logits = self.qa_outputs(hidden_states)
        start_logits, end_logits = jnp.split(logits, 2, axis=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        return QuestionAnsweringModelOutput(
            start_logits=start_logits,
            end_logits=end_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the underlying RoBERTa transformer encoder.

        Returns:
            RobertaModel: Encoder used to compute per-token representations
            consumed by the QA span head.
        """
        return self.roberta

    def get_decoder(self):
        """RoBERTa is encoder-only — no decoder is available.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """No LM head — this wrapper produces span start/end logits.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This model has a question answering head, not a language model head.")

    def get_embedding(self):
        """Return the RoBERTa embedding stack.

        Returns:
            spx.Module: The shared word/position/type embedding module.
        """
        return self.roberta.get_embedding()

    def get_task_head(self):
        """Return the QA span-prediction head.

        Returns:
            ColumnParallelLinear: A 2-output linear layer whose two
            channels are split into ``start_logits`` and ``end_logits``
            in :meth:`forward`.
        """
        return self.qa_outputs


@register_module(TaskType.CAUSAL_LM, config=RobertaConfig, model_type="roberta")
class RobertaForCausalLM(BaseCausalLMModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model with a causal language modeling head.

    This model adapts RoBERTa for causal (autoregressive) language modeling,
    predicting the next token in a sequence. It uses a language modeling head
    with dense projection, GELU activation, and output vocabulary projection.

    Attributes:
        config (RobertaConfig): Configuration object for the model.
        dtype (jnp.dtype): Data type for computations.
        param_dtype (jnp.dtype): Data type for parameters.
        precision (lax.Precision): Precision setting for JAX operations.
        roberta (RobertaModel): Base RoBERTa encoder model without pooling.
        lm_head (RobertaLMHead): Language modeling head for next token prediction.
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "roberta"
    _config_class = RobertaConfig

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,  # the dtype of the computation
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize RoBERTa for causal language modeling.

        Args:
            config: RoBERTa model configuration.
            dtype: Data type for computation. Defaults to jnp.float32.
            param_dtype: Data type for parameters. Defaults to jnp.float32.
            precision: JAX precision setting for operations. Defaults to None.
            rngs: Random number generator state.
        """
        roberta = RobertaModel(
            config=config,
            add_pooling_layer=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        BaseTaskModule.__init__(
            self,
            config=config,
            base_model=roberta,
            base_model_name="roberta",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self._lm_head_name = "lm_head"
        lm_head_block = RobertaLMHead
        lm_head_block = auto_remat(
            lm_head_block,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.lm_head = lm_head_block(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Apply the language modeling head to hidden states.

        Args:
            hidden_states (Array): Hidden states from encoder of shape
                (batch, seq_len, hidden_dim).

        Returns:
            Array: Vocabulary logits of shape (batch, seq_len, vocab_size).
        """
        shared_embedding = (
            self.roberta.embeddings.word_embeddings.weight.value if self.config.tie_word_embeddings else None
        )
        return self.lm_head(hidden_states, shared_embedding=shared_embedding)

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Return a trace-safe RoBERTa LM-head projection callable.

        Bypasses ``auto_remat`` on ``self.lm_head`` via :meth:`RobertaLMHead.native_forward`
        so chunked cross-entropy and preference/RL trainers can invoke the head
        inside ``jax.checkpoint`` / ``jax.lax.scan`` without Variable mutation errors.
        """
        del vocab_shard_stage
        head = self.lm_head
        shared_embedding = (
            self.roberta.embeddings.word_embeddings.weight.value if self.config.tie_word_embeddings else None
        )
        postprocess = self.get_lm_logit_postprocess()

        def _project(hidden_states: Array) -> Array:
            logits = head.native_forward(hidden_states, shared_embedding=shared_embedding)
            return logits if postprocess is None else postprocess(logits)

        return _project

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Int[Array, "batch seq_len"] | None = None,
        head_mask: Bool[Array, "num_heads"] | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_attention_mask: Bool[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        apply_lm_head: bool = True,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
    ):
        """Forward pass for causal language modeling.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, sequence_length).
            attention_mask (Array, optional): Attention mask of shape (batch_size, sequence_length).
            mask_info (MaskInfo, optional): Pre-computed mask information.
            position_ids (Array, optional): Position indices for positional encoding.
            token_type_ids (Array, optional): Token type IDs for segment distinction.
            head_mask (Array, optional): Mask for attention heads.
            encoder_hidden_states (Array, optional): Hidden states from encoder for cross-attention.
            encoder_attention_mask (Array, optional): Mask for encoder hidden states.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache, optional):
                Cached key/value states for efficient autoregressive generation.
            output_attentions (bool): Whether to return attention weights.
            output_hidden_states (bool): Whether to return all hidden states.
            apply_lm_head (bool): Whether to project ``last_hidden_state`` to vocabulary
                logits. Set to ``False`` for chunked LM-head loss. Defaults to ``True``.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata, optional):
                Metadata for cache handling (including eSurge paged-attention metadata).
            mode (RUNTIME_MODE_TYPES, optional): Runtime mode (MODE_TRAIN, MODE_DECODE, MODE_INFER).

        Returns:
            CausalLMOutputWithCrossAttentions: Named tuple containing:
                - logits: Vocabulary logits of shape (batch, seq_len, vocab_size)
                  when ``apply_lm_head=True``, else ``None``.
                - hidden_states: Tuple of hidden states if output_hidden_states=True
                - last_hidden_state: Final decoder hidden states of shape
                  (batch, seq_len, hidden_size).
                - attentions: Tuple of attention weights if output_attentions=True
                - cross_attentions: Tuple of cross-attention weights if applicable
        """
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
            mode=mode,
        )

        hidden_states = outputs.last_hidden_state

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        logits = self.compute_lm_logits(hidden_states) if apply_lm_head else None

        return CausalLMOutputWithCrossAttentions(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=hidden_states,
        )

    def get_encoder(self):
        """Returns the encoder part of the model.

        Raises:
            NotImplementedError: This causal LM model does not have a separate encoder.
        """
        raise NotImplementedError("This CausalLM model does not have a separate encoder.")

    def get_decoder(self):
        """Return the RoBERTa transformer used as a causal decoder.

        The same encoder layers are reused but with a causal attention
        mask supplied by the wrapper, plus optional cross-attention to
        ``encoder_hidden_states`` for sequence-to-sequence settings.

        Returns:
            spx.Module: The underlying ``RobertaModel`` decoder.
        """
        return self.roberta

    def get_lm_head(self):
        """Return the masked-language-modelling-style LM head.

        Returns:
            spx.Module: The :class:`RobertaLMHead` projecting hidden
            states through a dense + GELU + LayerNorm stack to vocabulary
            logits, with the bias term applied separately.
        """
        return self.lm_head

    def get_embedding(self):
        """Return the RoBERTa embedding stack.

        Returns:
            spx.Module: The shared word/position/type embedding module
            from the underlying ``RobertaModel``.
        """
        return self.roberta.get_embedding()
