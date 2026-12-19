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

"""RoBERTa encoder/decoder transformer and task head implementations for EasyDeL."""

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


class RobertaEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Word + learned position + token-type embeddings with LayerNorm and dropout."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        init = jax.nn.initializers.normal(stddev=config.initializer_range)
        embed_kwargs = dict(
            features=config.hidden_size, embedding_init=init, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.word_embeddings = Embed(num_embeddings=config.vocab_size, **embed_kwargs)
            self.position_embeddings = Embed(num_embeddings=config.max_position_embeddings, **embed_kwargs)
            self.token_type_embeddings = Embed(num_embeddings=config.type_vocab_size, **embed_kwargs)
            self.LayerNorm = LayerNorm(
                config.hidden_size, epsilon=config.layer_norm_eps, param_dtype=param_dtype, dtype=dtype, rngs=rngs
            )
        self.dropout = nn.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)

    def forward(self, input_ids, token_type_ids, position_ids, attention_mask):
        """Sum word, position, and token-type embeddings, then apply LayerNorm and dropout."""
        del attention_mask
        hidden_states = checkpoint_name(
            self.word_embeddings(input_ids.astype("i4"))
            + self.token_type_embeddings(token_type_ids.astype("i4"))
            + self.position_embeddings(position_ids.astype("i4")),
            "embeddings",
        )
        return self.dropout(self.LayerNorm(hidden_states))


class RobertaSelfAttention(AttentionModule):
    """Multi-head self-attention / cross-attention module for RoBERTa."""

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
        super().__init__(config)
        self.causal = causal
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.head_dim = config.hidden_size // config.num_attention_heads
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"`config.hidden_size`: {config.hidden_size} has to be a multiple of `config.num_attention_heads`: "
                f"{config.num_attention_heads}"
            )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_probs_dropout_prob,
            requires_cache=False,
        )
        proj_kwargs = dict(
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.query = ColumnParallelLinear(config.hidden_size, config.hidden_size, **proj_kwargs)
        self.key = ColumnParallelLinear(config.hidden_size, config.hidden_size, **proj_kwargs)
        self.value = ColumnParallelLinear(config.hidden_size, config.hidden_size, **proj_kwargs)

    def _split_heads(self, hidden_states):
        return hidden_states.reshape((*hidden_states.shape[:2], self.config.num_attention_heads, self.head_dim))

    def _merge_heads(self, hidden_states):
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
        """Compute multi-head self-attention or cross-attention."""
        is_cross_attention = key_value_states is not None
        kv_source = key_value_states if is_cross_attention else hidden_states

        query_states = self._split_heads(checkpoint_name(self.query(hidden_states), "attn_query"))
        key_states = self._split_heads(checkpoint_name(self.key(kv_source), "attn_key"))
        value_states = self._split_heads(checkpoint_name(self.value(kv_source), "attn_value"))
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
        )

        out = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            causal=self.causal and not is_cross_attention,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            precision=self.precision,
        )
        attn_weights = out.attention_weights
        attn_output = out.attention_outputs
        if out.cache_view is not None:
            cache_view = out.cache_view
        if layer_head_mask is not None:
            attn_output = jnp.einsum("...qhd,h->...qhd", attn_output, layer_head_mask)
            if attn_weights is not None:
                attn_weights = jnp.einsum("...hqk,h->...hqk", attn_weights, layer_head_mask)

        attn_output = checkpoint_name(
            self.shard_attention_prod(attn_output.reshape((*attn_output.shape[:2], -1))), "attn_output"
        )
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights if output_attentions else None,
            cache_view=cache_view,
        )


class RobertaSelfOutput(spx.Module):
    """Post-attention dense projection, dropout, and residual LayerNorm."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.LayerNorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.dropout = nn.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dropout(checkpoint_name(self.dense(hidden_states), "attn_dense"))
        return checkpoint_name(self.LayerNorm(hidden_states + input_tensor), "residual")


class RobertaAttention(spx.Module):
    """Attention sub-layer combining :class:`RobertaSelfAttention` and :class:`RobertaSelfOutput`."""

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
        self.config = config
        self.causal = causal
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.self = RobertaSelfAttention(causal=causal, **common)
        self.output = RobertaSelfOutput(**common)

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
        return attn_outputs.replace(attention_output=self.output(attn_outputs.attention_output, hidden_states))


class RobertaIntermediate(spx.Module):
    """MLP up-projection and activation for a RoBERTa layer."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.activation = ACT2FN[config.hidden_act]

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        return checkpoint_name(self.activation(checkpoint_name(self.dense(hidden_states), "mlp_up")), "mlp_gate")


class RobertaOutput(spx.Module):
    """MLP down-projection, dropout, and residual LayerNorm for a RoBERTa layer."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.dropout = nn.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)
        self.LayerNorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(self, hidden_states, attention_output):
        hidden_states = self.dropout(checkpoint_name(self.dense(hidden_states), "mlp_down"))
        return checkpoint_name(self.LayerNorm(hidden_states + attention_output), "layer_output")


class RobertaLayer(spx.Module):
    """Single RoBERTa transformer block (self-attention, optional cross-attention, FFN)."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.attention = RobertaAttention(causal=config.is_decoder, **common)
        self.intermediate = RobertaIntermediate(**common)
        self.output = RobertaOutput(**common)
        if config.add_cross_attention:
            self.crossattention = RobertaAttention(causal=False, **common)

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
        """Run self-attention, optional cross-attention, and feed-forward block."""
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
                cache_view=None,
                mode=mode,
                cache_metadata=None,
                key_value_states=encoder_hidden_states,
                output_attentions=output_attentions,
            )
            attention_output = cross_attention_outputs.attention_output
            cross_attention = cross_attention_outputs.attention_weight

        if self.config.use_scan_mlp:
            hidden_states = blockwise_ffn(
                lambda _h: self.output(self.intermediate(_h), _h),
                attention_output,
                self.config.scan_mlp_chunk_size,
            )
        else:
            hidden_states = self.output(self.intermediate(attention_output), attention_output)

        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attention_outputs.attention_weight if output_attentions else None,
            cross_attention=cross_attention,
            cache_view=attention_outputs.cache_view,
        )


class RobertaEncoder(EasyDeLLayerStackMixin, spx.Module):
    """Stack of RoBERTa transformer layers with scan and pipeline-stage support."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        block = auto_remat(
            RobertaLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layer = nn.ModuleList([])
        for i in range(config.num_hidden_layers):
            with self.assign_layer_stage(i, total_layers=config.num_hidden_layers):
                self.layer.append(
                    block(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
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
        """Run all RoBERTa encoder layers."""
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_cross_attentions = () if (output_attentions and encoder_hidden_states is not None) else None

        if head_mask is not None and head_mask.shape[0] != len(self.layer):
            raise ValueError(
                f"The head_mask should be specified for {len(self.layer)} layer, but it is for {head_mask.shape[0]}."
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(len(self.layer))

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or encoder_hidden_states is not None or head_mask is not None,
        )
        cache_views = views if trace_layers else None

        def _layer_loop(layer, carry):
            hs, cv, all_hs, all_attn, all_cross, i = carry
            if output_hidden_states:
                all_hs += (hs,)
            with self._layer_stage_context(i, layers=self.layer):
                layer_outputs = layer(
                    hidden_states=hs,
                    mask_info=mask_info,
                    layer_head_mask=head_mask[i] if head_mask is not None else None,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, i, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask_info=encoder_mask_info,
                    output_attentions=output_attentions,
                )
            hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, i, layers=self.layer)
            if output_attentions:
                all_attn += (layer_outputs.attention_weight,)
            cv = self._layer_cache_view_update(
                cv, i, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
            )
            if output_attentions and encoder_hidden_states is not None:
                all_cross += (layer_outputs.cross_attention,)
            return hs, cv, all_hs, all_attn, all_cross, i + 1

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
    """Sequence pooler projecting the first (``[CLS]``) token through dense + tanh."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dense = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]):
        return jax.nn.tanh(self.dense(hidden_states[:, 0]))


class RobertaLMHead(spx.Module):
    """RoBERTa language modeling head (dense -> GELU -> LayerNorm -> decoder + bias)."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        init = jax.nn.initializers.normal(config.initializer_range)
        self.dense = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=init,
            rngs=rngs,
        )
        self.layer_norm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.decoder = RowParallelLinear(
            config.hidden_size,
            config.vocab_size,
            dtype=dtype,
            use_bias=False,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=init,
            rngs=rngs,
        )
        self.bias = ArrayParam.bound(
            shape=(config.vocab_size,), dtype=self.param_dtype, init_method="zeros", key=rngs.parameters
        )

    def _apply_head(self, hidden_states, shared_embedding, dense_fn, decoder_fn):
        hidden_states = self.layer_norm(ACT2FN["gelu"](dense_fn(hidden_states)))
        hidden_states = decoder_fn(hidden_states, w=shared_embedding.T if shared_embedding is not None else None)
        return hidden_states + self.bias.astype(self.dtype)

    def native_forward(self, hidden_states, shared_embedding=None):
        """Trace-safe LM-head forward bypassing ``auto_remat`` wrappers."""
        return self._apply_head(
            hidden_states,
            shared_embedding,
            getattr(self.dense, "native_forward", self.dense),
            getattr(self.decoder, "native_forward", self.decoder),
        )

    def forward(self, hidden_states, shared_embedding=None):
        """Project hidden states to vocabulary logits."""
        return self._apply_head(hidden_states, shared_embedding, self.dense, self.decoder)


class RobertaClassificationHead(spx.Module):
    """Sequence classification head over the ``[CLS]`` token."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        init = jax.nn.initializers.normal(config.initializer_range)
        proj_kwargs = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, kernel_init=init, rngs=rngs)
        self.dense = RowParallelLinear(config.hidden_size, config.hidden_size, **proj_kwargs)
        dropout_rate = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        self.dropout = nn.Dropout(rate=dropout_rate, rngs=rngs)
        self.out_proj = RowParallelLinear(config.hidden_size, config.num_labels, **proj_kwargs)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]):
        x = self.dropout(jax.nn.tanh(self.dense(self.dropout(hidden_states[:, 0, :]))))
        return self.out_proj(x)


@register_module(TaskType.BASE_MODULE, config=RobertaConfig, model_type="roberta")
class RobertaModel(EasyDeLBaseModule):
    """RoBERTa base transformer encoder/decoder trunk."""

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        add_pooling_layer: bool = True,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = RobertaEmbeddings(**common)
        self.encoder = RobertaEncoder(**common)
        self.pooler = RobertaPooler(**common) if add_pooling_layer else None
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
        """Forward pass through RoBERTa embeddings, encoder stack, and optional pooler."""
        if token_type_ids is None:
            token_type_ids = jnp.zeros_like(input_ids)
        attention_mask = (
            jnp.ones_like(input_ids, dtype=jnp.bool_) if attention_mask is None else attention_mask.astype(jnp.bool_)
        )
        if position_ids is None:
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
            input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids, attention_mask=attention_mask
        )
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=hidden_states, attention_mask=attention_mask
        )

        encoder_mask_info = None
        if encoder_hidden_states is not None:
            batch_size, decoder_seq_len = hidden_states.shape[:2]
            encoder_seq_len = encoder_hidden_states.shape[1]
            cross_attn_mask = (
                jnp.broadcast_to(encoder_attention_mask[:, None, :], (batch_size, decoder_seq_len, encoder_seq_len))
                if encoder_attention_mask is not None
                else jnp.ones((batch_size, decoder_seq_len, encoder_seq_len), dtype=jnp.bool_)
            )
            encoder_mask_info = MaskInfo.from_attention_mask(attention_mask=cross_attn_mask[:, None, :, :])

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
        hidden_states = apply_logical_sharding(
            checkpoint_name(outputs.last_hidden_state, "model_output"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden_states,
            pooler_output=self.pooler(hidden_states) if self.add_pooling_layer else None,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
            past_key_values=outputs.past_key_values,
        )

    def get_encoder(self):
        return self

    def get_decoder(self):
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        return self.embeddings


class _RobertaEncoderTaskMixin:
    """Shared encoder-model accessors for RoBERTa downstream task heads."""

    _no_lm_head_msg: str = "This model does not have a language model head."

    def get_encoder(self):
        return self.roberta

    def get_decoder(self):
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        raise NotImplementedError(self._no_lm_head_msg)

    def get_embedding(self):
        return self.roberta.get_embedding()


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=RobertaConfig, model_type="roberta")
class RobertaForSequenceClassification(
    _RobertaEncoderTaskMixin, BaseSequenceClassificationModule[RobertaModel, RobertaConfig]
):  # type: ignore
    """RoBERTa model with a sequence classification head."""

    _no_lm_head_msg = "This model has a sequence classification head, not a language model head."

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        roberta = RobertaModel(
            config=config, dtype=dtype, add_pooling_layer=False, param_dtype=param_dtype, precision=precision, rngs=rngs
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
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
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
        """Forward pass for sequence classification."""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return SequenceClassifierOutput(
            logits=self.classifier(outputs[0]),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_task_head(self):
        return self.classifier


class RobertaForMultipleChoice(_RobertaEncoderTaskMixin, EasyDeLBaseModule):
    """RoBERTa model for multiple-choice classification tasks."""

    _no_lm_head_msg = "This model has a multiple choice classification head, not a language model head."

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.roberta = RobertaModel(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.dropout = nn.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)
        self.classifier = ColumnParallelLinear(
            config.hidden_size, 1, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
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
        """Forward pass scoring multiple-choice candidates."""
        num_choices = input_ids.shape[1]
        outputs = self.roberta(
            input_ids=input_ids.reshape(-1, input_ids.shape[-1]),
            attention_mask=attention_mask.reshape(-1, attention_mask.shape[-1]) if attention_mask is not None else None,
            token_type_ids=token_type_ids.reshape(-1, token_type_ids.shape[-1]) if token_type_ids is not None else None,
            position_ids=position_ids.reshape(-1, position_ids.shape[-1]) if position_ids is not None else None,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        logits = self.classifier(self.dropout(outputs[1])).reshape(-1, num_choices)
        return MultipleChoiceModelOutput(
            logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class RobertaForTokenClassification(
    _RobertaEncoderTaskMixin, BaseTokenClassificationModule[RobertaModel, RobertaConfig]
):  # type: ignore
    """RoBERTa model with a per-token classification head."""

    _no_lm_head_msg = "This model has a token classification head, not a language model head."

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        roberta = RobertaModel(
            config=config, dtype=dtype, add_pooling_layer=False, param_dtype=param_dtype, precision=precision, rngs=rngs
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
        """Forward pass for per-token classification."""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return TokenClassifierOutput(
            logits=self.classifier(self.dropout(hidden_states)),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_task_head(self):
        return self.classifier


class RobertaForQuestionAnswering(_RobertaEncoderTaskMixin, BaseQuestionAnsweringModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model for extractive question answering."""

    _no_lm_head_msg = "This model has a question answering head, not a language model head."

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        roberta = RobertaModel(
            config=config, dtype=dtype, add_pooling_layer=False, param_dtype=param_dtype, precision=precision, rngs=rngs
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
        """Forward pass predicting answer span start and end logits."""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        start_logits, end_logits = jnp.split(self.qa_outputs(hidden_states), 2, axis=-1)
        return QuestionAnsweringModelOutput(
            start_logits=start_logits.squeeze(-1),
            end_logits=end_logits.squeeze(-1),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_task_head(self):
        return self.qa_outputs


@register_module(TaskType.CAUSAL_LM, config=RobertaConfig, model_type="roberta")
class RobertaForCausalLM(BaseCausalLMModule[RobertaModel, RobertaConfig]):  # type: ignore
    """RoBERTa model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "roberta"
    _config_class = RobertaConfig

    def __init__(
        self,
        config: RobertaConfig,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        roberta = RobertaModel(
            config=config, add_pooling_layer=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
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
        lm_head_block = auto_remat(
            RobertaLMHead,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.lm_head = lm_head_block(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Apply the RoBERTa LM head with optional embedding weight tying."""
        shared_embedding = (
            self.roberta.embeddings.word_embeddings.weight.value if self.config.tie_word_embeddings else None
        )
        return self.lm_head(hidden_states, shared_embedding=shared_embedding)

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Return a trace-safe RoBERTa LM-head projection callable."""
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
        """Forward pass for causal language modeling."""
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
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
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
        raise NotImplementedError("This CausalLM model does not have a separate encoder.")

    def get_decoder(self):
        return self.roberta

    def get_lm_head(self):
        return self.lm_head

    def get_embedding(self):
        return self.roberta.get_embedding()
