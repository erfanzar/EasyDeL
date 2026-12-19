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
"""Whisper speech-to-text encoder-decoder model implementation for EasyDeL."""

import copy
import typing as tp
from functools import partial

__all__ = (
    "WhisperForAudioClassification",
    "WhisperForConditionalGeneration",
    "WhisperTimeStampLogitsProcessor",
)

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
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
from easydel.inference.logits_process import (
    ForceTokensLogitsProcessor,
    LogitsProcessorList,
    WhisperTimeStampLogitsProcessor,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import LossConfig, LossMetrics
from easydel.infra.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    SequenceClassifierOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.embeddings import sinusoidal_embedding_init as sinusoidal_embedding_init
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseConditionalGenerationModule

from .whisper_configuration import WhisperConfig as WhisperConfig

remat = spx.remat


class _WhisperConv1d(nn.Conv1d):
    """Keep stem parameters in storage dtype and cast only convolution operands."""

    def __init__(self, *args, dtype, **kwargs):
        super().__init__(*args, dtype=dtype, **kwargs)
        self.compute_dtype = dtype

    def forward(self, x, **kwargs):
        """Apply the stem 1-D convolution in Whisper's activation dtype."""
        del kwargs
        return spx.functional.conv(
            jnp.asarray(x, dtype=self.compute_dtype),
            self.weight.value.astype(self.compute_dtype),
            self.bias.value.astype(self.compute_dtype) if self.use_bias else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            precision=self.precision,
        )


def shift_tokens_right(
    input_ids: Int[Array, "batch seq_len"],
    pad_token_id: int,
    decoder_start_token_id: int,
):
    """Shift target IDs right by one token, prepending ``decoder_start_token_id`` and masking ``-100``."""
    shifted = jnp.full(input_ids.shape, pad_token_id, dtype=input_ids.dtype)
    shifted = shifted.at[:, 1:].set(input_ids[:, :-1]).at[:, 0].set(decoder_start_token_id)
    return jnp.where(input_ids == -100, pad_token_id, shifted)


def _whisper_ffn(layer, hidden_states: Array) -> Array:
    """Apply Whisper's shared pre-LN FFN residual sub-block with optional chunked scan."""
    residual = hidden_states
    hidden_states = layer.final_layer_norm(hidden_states)
    if layer.config.use_scan_mlp:
        hidden_states = blockwise_ffn(
            lambda _h: checkpoint_name(
                layer.fc2(layer.activation_dropout_layer(layer.activation_fn(checkpoint_name(layer.fc1(_h), "mlp_up")))),
                "mlp_down",
            ),
            hidden_states,
            layer.config.scan_mlp_chunk_size,
        )
    else:
        hidden_states = checkpoint_name(layer.fc1(hidden_states), "mlp_up")
        hidden_states = layer.activation_dropout_layer(layer.activation_fn(hidden_states))
        hidden_states = checkpoint_name(layer.fc2(hidden_states), "mlp_down")
    hidden_states = checkpoint_name(residual + layer.dropout_layer(hidden_states), "residual")
    return checkpoint_name(hidden_states, "layer_output")


def _apply_whisper_layerdrop(module, residual: Array, layer_outputs: tuple, *, keep_tail: bool = False) -> tuple:
    """Apply stochastic LayerDrop during training while preserving static output structure."""
    if not (module.training and module.layerdrop > 0):
        return layer_outputs
    drop_layer = jax.random.bernoulli(module.rngs.key("dropout"), module.layerdrop)
    mid = layer_outputs[1:-1] if keep_tail else layer_outputs[1:]
    masked_mid = tuple(None if v is None else jnp.where(drop_layer, jnp.zeros_like(v), v) for v in mid)
    head = (jnp.where(drop_layer, residual, layer_outputs[0]),)
    return head + masked_mid + ((layer_outputs[-1],) if keep_tail else ())


class WhisperAttention(AttentionModule):
    """Multi-head self-attention or encoder-decoder cross-attention for Whisper."""

    def __init__(
        self,
        config: WhisperConfig,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        causal: bool = False,
        bias: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Whisper attention projections and performer."""
        super().__init__(config=config)
        self.rngs = rngs
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.causal = causal
        self.bias = bias
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        linear = partial(
            ColumnParallelLinear,
            self.embed_dim,
            self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(self.config.init_std),
        )
        self.q_proj = linear(use_bias=self.bias, rngs=rngs)
        self.k_proj = linear(use_bias=False, rngs=rngs)
        self.v_proj = linear(use_bias=self.bias, rngs=rngs)
        self.out_proj = linear(use_bias=self.bias, rngs=rngs)
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            requires_cache=causal,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        key_value_states: jnp.ndarray | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> tuple[tp.Any, tp.Any, tp.Any]:
        """Run self-attention or cross-attention and return ``(output, weights, cache_view)``."""
        kv_src = key_value_states if key_value_states is not None else hidden_states
        query_states = self._split_heads(checkpoint_name(self.q_proj(hidden_states), "attn_query"))
        key_states = self._split_heads(checkpoint_name(self.k_proj(kv_src), "attn_key"))
        value_states = self._split_heads(checkpoint_name(self.v_proj(kv_src), "attn_value"))
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        init_attention_bias = lambda: None  # noqa
        if self.causal:
            key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=query_states,
                key=key_states,
                cache_view=cache_view,
                value=value_states,
                mask_info=mask_info,
            )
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
            causal=self.causal,
        )
        attn_output = checkpoint_name(
            self.out_proj(self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))), "attn_output"
        )
        return self.shard_attention_prod(attn_output), attentions.attention_weights, cache_view

    def _split_heads(self, hidden_state) -> jnp.ndarray:
        """Reshape ``(batch, seq_len, embed_dim)`` to ``(batch, seq_len, num_heads, head_dim)``."""
        return hidden_state.reshape((*hidden_state.shape[:2], self.num_heads, self.head_dim))

    def _merge_heads(self, hidden_state) -> jnp.ndarray:
        """Reshape ``(batch, seq_len, num_heads, head_dim)`` back to ``(batch, seq_len, embed_dim)``."""
        return hidden_state.reshape((*hidden_state.shape[:2], self.embed_dim))


class WhisperEncoderLayer(spx.Module):
    """Pre-LayerNorm Whisper encoder transformer layer."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Whisper encoder layer."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.embed_dim = self.config.d_model
        self.self_attn = WhisperAttention(
            config=config,
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            dropout=config.attention_dropout,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.self_attn_layer_norm = LayerNorm(
            self.embed_dim, param_dtype=self.param_dtype, dtype=self.dtype, epsilon=1e-05, rngs=rngs
        )
        self.dropout_layer = nn.Dropout(rate=self.config.dropout, rngs=rngs)
        self.activation_fn = ACT2FN[self.config.activation_function]
        self.activation_dropout_layer = nn.Dropout(rate=self.config.activation_dropout, rngs=rngs)
        linear = partial(
            ColumnParallelLinear,
            param_dtype=self.param_dtype,
            precision=self.precision,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(self.config.init_std),
            rngs=rngs,
        )
        self.fc1 = linear(self.embed_dim, self.config.encoder_ffn_dim)
        self.fc2 = linear(self.config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = LayerNorm(
            self.embed_dim, param_dtype=self.param_dtype, dtype=self.dtype, epsilon=1e-05, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = True,
    ) -> tuple[jnp.ndarray, ...]:
        """Run encoder self-attention and FFN residuals."""
        attn_out, attn_weights, _ = self.self_attn(
            hidden_states=self.self_attn_layer_norm(hidden_states),
            mask_info=mask_info,
            mode=common_types.MODE_TRAIN,
            cache_view=None,
            key_value_states=None,
        )
        hidden_states = checkpoint_name(hidden_states + self.dropout_layer(attn_out), "residual")
        hidden_states = _whisper_ffn(self, hidden_states)
        return (hidden_states, attn_weights) if output_attentions else (hidden_states,)


class WhisperDecoderLayer(spx.Module):
    """Pre-LayerNorm Whisper decoder layer with causal self-attention and encoder cross-attention."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize Whisper decoder layer."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.embed_dim = self.config.d_model
        self.self_attn = WhisperAttention(
            config=self.config,
            embed_dim=self.embed_dim,
            num_heads=self.config.decoder_attention_heads,
            dropout=self.config.attention_dropout,
            causal=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.dropout_layer = nn.Dropout(rate=self.config.dropout, rngs=rngs)
        self.activation_fn = ACT2FN[self.config.activation_function]
        self.activation_dropout_layer = nn.Dropout(rate=self.config.activation_dropout, rngs=rngs)
        norm = partial(
            LayerNorm, self.embed_dim, param_dtype=self.param_dtype, dtype=self.dtype, epsilon=1e-05, rngs=rngs
        )
        self.self_attn_layer_norm = norm()
        self.encoder_attn = WhisperAttention(
            config=self.config,
            embed_dim=self.embed_dim,
            num_heads=self.config.decoder_attention_heads,
            dropout=self.config.attention_dropout,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.encoder_attn_layer_norm = norm()
        linear = partial(
            ColumnParallelLinear,
            param_dtype=self.param_dtype,
            precision=self.precision,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(self.config.init_std),
            rngs=rngs,
        )
        self.fc1 = linear(self.embed_dim, self.config.decoder_ffn_dim)
        self.fc2 = linear(self.config.decoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = norm()

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = True,
    ) -> tuple[jnp.ndarray, ...]:
        """Run causal self-attention, optional cross-attention, and FFN residuals."""
        attn_out, self_attn_weights, cache_view = self.self_attn(
            hidden_states=self.self_attn_layer_norm(hidden_states),
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
        )
        hidden_states = checkpoint_name(hidden_states + self.dropout_layer(attn_out), "residual")
        cross_attn_weights = None
        if encoder_hidden_states is not None:
            cross_out, cross_attn_weights, _ = self.encoder_attn(
                hidden_states=self.encoder_attn_layer_norm(hidden_states),
                mask_info=encoder_mask_info,
                key_value_states=encoder_hidden_states,
            )
            hidden_states = checkpoint_name(hidden_states + self.dropout_layer(cross_out), "residual")
        hidden_states = _whisper_ffn(self, hidden_states)
        outputs: tuple[tp.Any, ...] = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights, cross_attn_weights)
        return (*outputs, cache_view)  # pyright: ignore[reportReturnType]


class WhisperEncoder(EasyDeLBaseModule):
    """Whisper audio encoder: 2x Conv1d stem + sinusoidal positions + transformer stack."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Whisper audio encoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.conv1 = _WhisperConv1d(
            self.config.num_mel_bins,
            self.config.d_model,
            kernel_size=3,
            padding=((1, 1),),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.conv2 = _WhisperConv1d(
            self.config.d_model,
            self.config.d_model,
            kernel_size=3,
            stride=2,
            padding=((1, 1),),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.dropout_layer = nn.Dropout(rate=self.config.dropout, rngs=rngs)
        block = auto_remat(
            WhisperEncoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for idx in range(self.config.encoder_layers):
            with self.assign_layer_stage(idx, total_layers=self.config.encoder_layers):
                self.layers.append(
                    block(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
                )
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.embed_positions = Embed(
                self.config.max_source_positions,
                self.config.d_model,
                dtype=self.dtype,
                embedding_init=sinusoidal_embedding_init,
                param_dtype=self.param_dtype,
                rngs=rngs,
            )
        final_layer_idx = max(0, self.config.encoder_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=self.config.encoder_layers):
            self.layer_norm = LayerNorm(
                self.config.d_model, param_dtype=self.param_dtype, dtype=self.dtype, epsilon=1e-05, rngs=rngs
            )
        self.layerdrop = self.config.encoder_layerdrop

    def forward(
        self,
        input_features: jnp.ndarray,
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[tp.Any | None, ...] | BaseModelOutput:
        """Encode log-Mel spectrograms of shape ``(batch, num_mel_bins, 2 * max_source_positions)``."""
        expected = (self.config.num_mel_bins, self.config.max_source_positions * 2)
        if input_features.shape[1:] != expected:
            raise ValueError(
                "input_features.shape[1:], must be equal to (self.config.num_mel_bins,"
                f" self.config.max_source_positions * 2) (got {input_features.shape[1:]}, but should be {expected})"
            )
        hidden_states = jax.nn.gelu(self.conv1(input_features.transpose(0, 2, 1)), approximate=False)
        hidden_states = jax.nn.gelu(self.conv2(hidden_states), approximate=False)
        embed_positions = jax.lax.stop_gradient(self.embed_positions(jnp.arange(self.config.max_source_positions)))
        hidden_states = self.dropout_layer(checkpoint_name(hidden_states + embed_positions, "embeddings"))

        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            extra=bool(self.training and self.layerdrop > 0),
        )

        def _layer_loop(encoder_layer, carry):
            hs, ah, aa, idx = carry
            if output_hidden_states:
                assert ah is not None
                ah = (*ah, hs)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = encoder_layer(hidden_states=hs, mask_info=mask_info, output_attentions=output_attentions)
            layer_outputs = _apply_whisper_layerdrop(self, hs, layer_outputs, keep_tail=False)
            hs = self._mark_layer_stage_boundary(layer_outputs[0], idx, layers=self.layers)
            if output_attentions:
                assert aa is not None
                aa = (*aa, layer_outputs[1])
            return hs, ah, aa, idx + 1

        hidden_states, all_hidden_states, all_attentions, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, all_hidden_states, all_attentions, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("audio"),
        )
        hidden_states = checkpoint_name(self.layer_norm(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=all_hidden_states, attentions=all_attentions
        )


class WhisperDecoder(EasyDeLBaseModule):
    """Whisper autoregressive text decoder attending to encoder audio representations."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Whisper decoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        with self.assign_layer_stage(0, total_layers=self.config.num_hidden_layers):
            self.embed_tokens = Embed(
                self.config.vocab_size, self.config.d_model, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
            self.embed_positions = Embed(
                self.config.max_target_positions, self.config.d_model, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        remat_layer_block = auto_remat(
            WhisperDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for idx in range(self.config.decoder_layers):
            with self.assign_layer_stage(idx, total_layers=self.config.decoder_layers):
                self.layers.append(
                    remat_layer_block(
                        config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )
        self.layerdrop = self.config.decoder_layerdrop
        self.dropout_layer = nn.Dropout(rate=self.config.dropout, rngs=rngs)
        final_layer_idx = max(0, self.config.decoder_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=self.config.decoder_layers):
            self.layer_norm = LayerNorm(
                self.config.d_model, param_dtype=self.param_dtype, dtype=self.dtype, epsilon=1e-05, rngs=rngs
            )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[tp.Any, ...] | BaseModelOutputWithPastAndCrossAttentions:
        """Run Whisper decoder stack over target tokens and optional encoder hidden states."""
        if mask_info is None:
            mask_info = MaskInfo.from_attention_mask(jnp.ones(input_ids.shape[:2], dtype=jnp.bool_))
        if encoder_hidden_states is not None and encoder_mask_info is None:
            encoder_mask_info = MaskInfo.from_attention_mask(
                jnp.ones((input_ids.shape[0], input_ids.shape[1], encoder_hidden_states.shape[1]), dtype=jnp.bool_)
            )
        inputs_embeds = checkpoint_name(self.embed_tokens(input_ids), "embeddings")
        if position_ids is None:
            position_ids = jnp.arange(inputs_embeds.shape[1]).reshape(1, -1).repeat(inputs_embeds.shape[0], 0)
        hidden_states = self.dropout_layer(
            checkpoint_name(inputs_embeds + self.embed_positions(position_ids.astype("i4")), "embeddings")
        )
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_cross_attentions = () if (output_attentions and encoder_hidden_states is not None) else None
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if input_ids.shape[1] == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(len(self.layers))
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or bool(self.training and self.layerdrop > 0),
        )
        cache_views = views if trace_layers else None

        def _layer_loop(decoder_layer, carry):
            hs, cv, ah, asa, aca, idx = carry
            if output_hidden_states:
                ah += (hs,)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = decoder_layer(
                    hidden_states=hs,
                    mask_info=mask_info,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask_info=encoder_mask_info,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                )
            layer_outputs = _apply_whisper_layerdrop(self, hs, layer_outputs, keep_tail=True)
            cv = self._layer_cache_view_update(cv, idx, layer_outputs[-1], enabled=trace_layers, cache=past_key_values)
            hs = self._mark_layer_stage_boundary(layer_outputs[0], idx, layers=self.layers)
            if output_attentions:
                asa += (layer_outputs[1],)
                if encoder_hidden_states is not None:
                    aca += (layer_outputs[2],)
            return hs, cv, ah, asa, aca, idx + 1

        hidden_states, _, all_hidden_states, all_self_attns, all_cross_attentions, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, cache_views, all_hidden_states, all_self_attns, all_cross_attentions, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("text"),
        )
        hidden_states = checkpoint_name(self.layer_norm(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            cross_attentions=all_cross_attentions,
            past_key_values=past_key_values,
        )


@register_module(TaskType.BASE_MODULE, config=WhisperConfig, model_type="whisper")
class WhisperModel(EasyDeLBaseModule):
    """Base Whisper encoder-decoder transformer."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Whisper encoder and decoder stacks."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.encoder = WhisperEncoder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.decoder = WhisperDecoder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    @staticmethod
    def _resolve_decoder_positions(decoder_input_ids, decoder_position_ids, past_key_values):
        if decoder_position_ids is None:
            if past_key_values is not None:
                raise ValueError("Make sure to provide `decoder_position_ids` when passing `past_key_values`.")
            batch_size, sequence_length = decoder_input_ids.shape
            decoder_position_ids = jnp.broadcast_to(jnp.arange(sequence_length)[None, :], (batch_size, sequence_length))
        return decoder_position_ids

    def forward(
        self,
        input_features: jnp.ndarray,
        decoder_input_ids: Int[Array, "batch seq_len"],
        decoder_mask_info: MaskInfo | None = None,
        decoder_position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
    ):
        """Run Whisper encoder followed by decoder."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        decoder_position_ids = self._resolve_decoder_positions(
            decoder_input_ids, decoder_position_ids, past_key_values
        ).astype("i4")
        encoder_outputs = self.encoder(
            input_features=input_features,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            mask_info=decoder_mask_info,
            position_ids=decoder_position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            encoder_hidden_states=encoder_outputs[0],
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return Seq2SeqModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            past_key_values=decoder_outputs.past_key_values,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )

    def decode(
        self,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"],
        decoder_input_ids: Int[Array, "batch seq_len"],
        decoder_mask_info: MaskInfo | None = None,
        decoder_position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
        encoder_mask_info: MaskInfo | None = None,
    ):
        """Run Whisper decoder using precomputed ``encoder_hidden_states``."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        decoder_position_ids = self._resolve_decoder_positions(decoder_input_ids, decoder_position_ids, past_key_values)
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            mask_info=decoder_mask_info,
            position_ids=decoder_position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            encoder_hidden_states=encoder_hidden_states,
            encoder_mask_info=encoder_mask_info,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return Seq2SeqModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            past_key_values=decoder_outputs.past_key_values,
        )

    def encode(
        self,
        input_features: jnp.ndarray,
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
    ):
        """Run Whisper audio encoder and wrap results in :class:`Seq2SeqModelOutput`."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        encoder_outputs = self.encoder(
            input_features=input_features,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        return Seq2SeqModelOutput(
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return the audio encoder."""
        return self.encoder

    def get_decoder(self):
        """Return the text decoder."""
        return self.decoder

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since the base model has no LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the decoder token embedding layer."""
        return self.decoder.embed_tokens


@register_module(TaskType.SPEECH_SEQUENCE_TO_SEQUENCE, config=WhisperConfig, model_type="whisper")
class WhisperForConditionalGeneration(BaseConditionalGenerationModule[WhisperModel, WhisperConfig]):  # type: ignore
    """Whisper encoder-decoder with ``proj_out`` LM head for speech-to-text generation."""

    loss_type = "ForCausalLM"
    _task_type = TaskType.SPEECH_SEQUENCE_TO_SEQUENCE
    _model_type = "whisper"
    _config_class = WhisperConfig

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Whisper conditional generation model."""
        super().__init__(
            config=config,
            base_model_class=WhisperModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_name="proj_out",
            lm_head_class=RowParallelLinear,
            lm_head_bias=False,
            lm_head_kernel_init=jax.nn.initializers.normal(config.init_std),
            create_lm_head=True,
        )

    def forward(
        self,
        input_features,
        decoder_input_ids,
        decoder_mask_info: MaskInfo | None = None,
        decoder_position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Run Whisper encoder-decoder and optionally project decoder hidden states to logits."""
        outputs = self.model(
            input_features=input_features,
            decoder_input_ids=decoder_input_ids,
            decoder_mask_info=decoder_mask_info,
            decoder_position_ids=decoder_position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        hidden_states = apply_logical_sharding(
            outputs[0],
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        lm_logits = self.compute_lm_logits(hidden_states) if apply_lm_head else None
        return Seq2SeqLMOutput(
            logits=lm_logits,
            decoder_hidden_states=outputs.decoder_hidden_states,
            decoder_attentions=outputs.decoder_attentions,
            cross_attentions=outputs.cross_attentions,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
            encoder_hidden_states=outputs.encoder_hidden_states,
            encoder_attentions=outputs.encoder_attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=hidden_states,
        )

    def decode(
        self,
        decoder_input_ids,
        encoder_outputs,
        encoder_attention_mask: Bool[Array, "batch seq_len"] | None = None,
        decoder_mask_info: MaskInfo | None = None,
        decoder_position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ):
        """Run Whisper decoder and output projection with precomputed ``encoder_outputs``."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        encoder_hidden_states = encoder_outputs[0]
        encoder_mask_info = None
        if encoder_attention_mask is not None:
            expected_shape = encoder_hidden_states.shape[:2]
            if encoder_attention_mask.shape != expected_shape:
                raise ValueError(
                    f"encoder_attention_mask must have shape {expected_shape}, got {encoder_attention_mask.shape}."
                )
            cross_attention_mask = jnp.broadcast_to(
                encoder_attention_mask[:, None, :],
                (decoder_input_ids.shape[0], decoder_input_ids.shape[1], encoder_hidden_states.shape[1]),
            )
            encoder_mask_info = MaskInfo.from_attention_mask(cross_attention_mask)
        outputs = self.model.decode(
            encoder_hidden_states=encoder_hidden_states,
            encoder_mask_info=encoder_mask_info,
            decoder_mask_info=decoder_mask_info,
            decoder_input_ids=decoder_input_ids,
            decoder_position_ids=decoder_position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        hidden_states = apply_logical_sharding(
            outputs[0],
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        lm_logits = self.proj_out(
            hidden_states,
            self.model.decoder.embed_tokens.weight.value.T.astype(self.param_dtype)
            if self.config.tie_word_embeddings
            else None,
        )
        return Seq2SeqLMOutput(
            logits=lm_logits,
            decoder_hidden_states=outputs.decoder_hidden_states,
            decoder_attentions=outputs.decoder_attentions,
            cross_attentions=outputs.cross_attentions,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
            encoder_hidden_states=outputs.encoder_hidden_states,
            encoder_attentions=outputs.encoder_attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=hidden_states,
        )

    def encode(
        self,
        input_features: jnp.ndarray,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ):
        """Run the audio encoder on ``input_features``."""
        del attention_mask, kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return self.model.encode(
            input_features=jnp.array(input_features, dtype="f4"),
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

    def generate(
        self,
        input_features,
        generation_config=None,
        logits_processor=None,
        return_timestamps=None,
        task=None,
        language=None,
        is_multilingual=None,
        **kwargs,
    ):
        """Generate speech transcriptions/translations with Whisper forced-token and timestamp rules."""
        generation_config = copy.deepcopy(self.generation_config if generation_config is None else generation_config)
        for attr, val in (
            ("return_timestamps", return_timestamps),
            ("task", task),
            ("is_multilingual", is_multilingual),
            ("language", language),
        ):
            if val is not None:
                setattr(generation_config, attr, val)

        decoder_input_length = kwargs["decoder_input_ids"].shape[-1] if "decoder_input_ids" in kwargs else 1
        configured_ids = kwargs.pop("forced_decoder_ids", getattr(generation_config, "forced_decoder_ids", None))
        forced_decoder_ids = list(configured_ids) if configured_ids is not None else []

        if getattr(generation_config, "is_multilingual", False):
            if not forced_decoder_ids:
                configured_language = getattr(generation_config, "language", None)
                language_id = generation_config.lang_to_id[configured_language] if configured_language else None
                configured_task = getattr(generation_config, "task", None) or "transcribe"
                forced_decoder_ids = [(1, language_id), (2, generation_config.task_to_id[configured_task])]
            elif language is not None or task is not None:
                forced_tokens = dict(forced_decoder_ids)
                if language is not None:
                    forced_tokens[1] = generation_config.lang_to_id[language]
                if task is not None:
                    forced_tokens[2] = generation_config.task_to_id[task]
                forced_decoder_ids = sorted(forced_tokens.items())

        if (
            hasattr(generation_config, "return_timestamps") and generation_config.return_timestamps
        ) or return_timestamps:
            logits_processor = LogitsProcessorList(logits_processor or [])
            logits_processor.append(
                WhisperTimeStampLogitsProcessor(generation_config, self.config, decoder_input_length)
            )
        else:
            no_timestamps_token_id = getattr(generation_config, "no_timestamps_token_id", None)
            if no_timestamps_token_id is not None and all(
                token != no_timestamps_token_id for _, token in forced_decoder_ids
            ):
                idx = max((position for position, _ in forced_decoder_ids), default=0) + 1
                forced_decoder_ids.append((idx, no_timestamps_token_id))

        generation_config.forced_decoder_ids = forced_decoder_ids or None
        return super().generate(input_features, generation_config, logits_processor=logits_processor, **kwargs)

    def _force_generate(
        self,
        input_features: jax.Array,
        forced_decoder_ids: jax.Array,
        return_timestamps: bool = False,
        generation_config: tp.Optional["transformers.GenerationConfig"] = None,  # type:ignore
        **kwargs,
    ):
        """Generate tokens with explicitly forced decoder token positions."""
        generation_config = copy.deepcopy(self.generation_config if generation_config is None else generation_config)
        generation_config.forced_decoder_ids = None
        logits_processor = LogitsProcessorList(kwargs.pop("logits_processor", None) or [])
        if not isinstance(forced_decoder_ids, dict):
            forced_decoder_ids = {
                int(position): None if token is None else int(token) for position, token in forced_decoder_ids
            }
        logits_processor.append(ForceTokensLogitsProcessor(forced_decoder_ids))
        if return_timestamps:
            logits_processor.append(WhisperTimeStampLogitsProcessor(generation_config, self.config, 1))
        return super().generate(input_features, generation_config, logits_processor=logits_processor, **kwargs)

    def prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings=None,
        attention_mask: jax.Array | None = None,
        decoder_attention_mask: jax.Array | None = None,
        encoder_outputs=None,
        **kwargs,
    ):
        """Initialize decoder cache, masks, and positions for generation."""
        del kwargs
        batch_size, seq_length = decoder_input_ids.shape
        if starts is None:
            starts = self.compute_prefill_length(decoder_input_ids, pad_token_id)
        past_key_values = self.init_cache(batch_size, max_length, starts, shardings, pad_token_id)
        extended_attention_mask = jnp.ones((batch_size, max_length), dtype="b1")
        if decoder_attention_mask is not None:
            position_ids = decoder_attention_mask.cumsum(-1) - 1
            extended_attention_mask = lax.dynamic_update_slice(extended_attention_mask, decoder_attention_mask, (0, 0))
        else:
            position_ids = jnp.broadcast_to(jnp.arange(seq_length, dtype="i4")[None, :], (batch_size, seq_length))
        return self.prepare_inputs_for_call(
            past_key_values=past_key_values,
            encoder_outputs=encoder_outputs,
            encoder_attention_mask=attention_mask,
            decoder_mask_info=MaskInfo.from_attention_mask(extended_attention_mask),
            decoder_position_ids=position_ids,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance cache and decoder position IDs for the next autoregressive step."""
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        model_kwargs["decoder_position_ids"] = model_kwargs["decoder_position_ids"][:, -1:] + 1
        return model_kwargs

    def compute_loss(
        self,
        *,
        labels: Array | None = None,
        loss_config: LossConfig | None = None,
        loss_kwargs: dict | None = None,
        **batch,
    ) -> tuple[tp.Any, LossMetrics]:
        """Compute mean cross-entropy loss with automatic right-shifted ``decoder_input_ids``."""
        if loss_config is None:
            loss_config = LossConfig()
        loss_config.reduction = "mean"
        loss_config.shift_tokens = False
        if labels is not None:
            if batch.get("decoder_input_ids", None) is None and batch.get("decoder_inputs_embeds", None) is None:
                batch["decoder_input_ids"] = shift_tokens_right(
                    labels, self.config.pad_token_id, self.config.decoder_start_token_id
                )
        return super().compute_loss(labels=labels, loss_config=loss_config, loss_kwargs=loss_kwargs, **batch)

    def get_encoder(self):
        """Return the audio encoder."""
        return self.model.encoder

    def get_decoder(self):
        """Return the text decoder."""
        return self.model.decoder

    def get_lm_head(self):
        """Return the output vocabulary projection head."""
        return self.proj_out

    def get_embedding(self):
        """Return the decoder token embedding layer."""
        return self.model.decoder.embed_tokens


@register_module(TaskType.AUDIO_CLASSIFICATION, config=WhisperConfig, model_type="whisper")
class WhisperForAudioClassification(EasyDeLBaseModule):
    """Encoder-only Whisper variant with optional weighted layer sum, projector, and classifier."""

    def __init__(
        self,
        config: WhisperConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Whisper audio classifier."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.encoder = WhisperEncoder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        config.is_encoder_decoder = False
        num_layers = config.num_hidden_layers + 1
        if config.use_weighted_layer_sum:
            self.layer_weights = spx.Parameter(jnp.full((num_layers,), 1.0 / num_layers, dtype=param_dtype))
        self.projector = ColumnParallelLinear(
            config.d_model,
            config.classifier_proj_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.classifier = ColumnParallelLinear(
            config.classifier_proj_size,
            config.num_labels,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_features,
        encoder_outputs=None,
        output_attentions=None,
        output_hidden_states: bool | None = True,
    ):
        """Encode audio, pool temporal frames, and produce classification logits."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if self.config.use_weighted_layer_sum:
            output_hidden_states = True
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_features, output_attentions=output_attentions, output_hidden_states=output_hidden_states
            )
        if self.config.use_weighted_layer_sum:
            hidden_states = jnp.stack(encoder_outputs.hidden_states, axis=1)
            norm_weights = jax.nn.softmax(self.layer_weights.value.astype(jnp.float32), axis=-1).astype(
                hidden_states.dtype
            )
            hidden_states = jnp.sum(hidden_states * jnp.reshape(norm_weights, [-1, 1, 1]), axis=1)
        else:
            hidden_states = encoder_outputs[0]
        logits = self.classifier(jnp.mean(self.projector(hidden_states), axis=1))
        return SequenceClassifierOutput(
            logits=logits, hidden_states=encoder_outputs.hidden_states, attentions=encoder_outputs.attentions
        )

    def get_encoder(self):
        """Return the audio encoder."""
        return self.encoder

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only classifier."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a classification head."""
        raise NotImplementedError("This model has an audio classification head, not a language model head.")

    def get_embedding(self):
        """Return the front-end audio stem convolution."""
        return self.encoder.conv1
