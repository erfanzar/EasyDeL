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

"""Spectrax implementation of OpenAI's GPT-2 decoder-only language model."""

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn
from spectrax.common_types import ColumnWise, Replicated, RowWise, SRowWise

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
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    DecoderLayerOutput,
)
from easydel.infra.sharding import sharding_for_layout
from easydel.infra.utils import ACT2FN, ArrayParam, blockwise_ffn
from easydel.layers import Embed
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .gpt2_configuration import GPT2Config as GPT2Config


class Conv1D(spx.Module):
    """OpenAI GPT-2 dense linear layer storing weights in ``[out, in]`` layout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bias: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        dot_general=None,
        sharding_axis: str | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GPT-2 Conv1D projection with optional TP sharding."""
        if sharding_axis not in (None, "column", "row"):
            raise ValueError(f"`sharding_axis` must be None, 'column' or 'row', got {sharding_axis!r}.")
        weight_sharding = None
        bias_sharding = None
        if sharding_axis == "column":
            weight_sharding = sharding_for_layout(RowWise)
            bias_sharding = sharding_for_layout(SRowWise)
        elif sharding_axis == "row":
            weight_sharding = sharding_for_layout(ColumnWise)
            bias_sharding = sharding_for_layout(Replicated)

        self.weight = ArrayParam.bound(
            shape=(out_features, in_features),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": 0.02},
            key=rngs.parameters,
            sharding=weight_sharding,
        )
        self.bias = (
            ArrayParam.bound(
                shape=(out_features,),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                sharding=bias_sharding,
            )
            if use_bias
            else None
        )
        self.use_bias = use_bias
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.dot_general = dot_general
        self.sharding_axis = sharding_axis

    def forward(self, inputs):
        """Apply ``inputs @ weight.T + bias``."""
        inputs = jnp.asarray(inputs, self.dtype)
        bias = self.bias.value if self.bias is not None else None
        kernel = self.weight.value.transpose().astype(self.dtype)
        dot_general = self.dot_general if self.dot_general is not None else lax.dot_general
        y = dot_general(inputs, kernel, (((inputs.ndim - 1,), (0,)), ((), ())), precision=self.precision)
        if bias is not None:
            y = y + bias.astype(self.dtype)
        return y


class GPT2Attention(UnifiedAttention):
    """Multi-head self- or cross-attention using GPT-2's fused ``c_attn`` Conv1D."""

    def __init__(
        self,
        config: GPT2Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GPT-2 self- or cross-attention block."""
        self.is_cross_attention = is_cross_attention
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=causal,
        )
        self.precision = precision
        self.dtype = dtype
        self.causal = causal
        self.head_dim = self.embed_dim // self.num_heads

    def define_network(
        self,
        config: GPT2Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Create GPT-2 Conv1D projections, residual dropout, and attention performer."""
        if self.is_cross_attention:
            self.c_attn = Conv1D(
                self.embed_dim,
                2 * self.embed_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                sharding_axis="column",
                rngs=rngs,
            )
            self.q_attn = Conv1D(
                self.embed_dim,
                self.embed_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                sharding_axis="column",
                rngs=rngs,
            )
        else:
            self.c_attn = Conv1D(
                self.embed_dim,
                3 * self.embed_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                sharding_axis="column",
                rngs=rngs,
            )
            self.q_attn = None

        self.c_proj = Conv1D(
            self.embed_dim,
            self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            sharding_axis="row",
            rngs=rngs,
        )
        self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)
        self.attention_performer = self._create_attention_performer(self.config, rngs)

    def _create_attention_performer(self, config: GPT2Config, rngs: spx.Rngs) -> FlexibleAttentionModule:
        """Create attention performer with GPT-2 scaling and optional fp32 upcast."""
        softmax_scale = self.head_dim**-0.5 if getattr(config, "scale_attn_weights", True) else 1.0
        if getattr(config, "scale_attn_by_inverse_layer_idx", False):
            softmax_scale = softmax_scale / float(self.layer_idx + 1)
        performer = FlexibleAttentionModule(
            rngs=rngs,
            dropout_prob=config.attn_pdrop,
            base_config=config,
            softmax_scale=softmax_scale,
        )
        if getattr(config, "reorder_and_upcast_attn", False):
            performer.metadata.runtime_dtype = jnp.float32
            performer.metadata.runtime_softmax_dtype = jnp.float32
        return performer

    def _split_heads(self, hidden_states):
        """Reshape ``[batch, seq, embed]`` into ``[batch, seq, heads, head_dim]``."""
        return hidden_states.reshape((*hidden_states.shape[:2], self.num_heads, self.head_dim))

    def _merge_heads(self, hidden_states):
        """Merge ``[batch, seq, heads, head_dim]`` into ``[batch, seq, embed]``."""
        return hidden_states.reshape((*hidden_states.shape[:2], self.embed_dim))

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
        key_value_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Run GPT-2 self- or cross-attention."""
        del position_ids, frequencies
        if key_value_states is None:
            qkv_out = checkpoint_name(self.c_attn(hidden_states), "attn_query")
            query, key, value = jnp.split(qkv_out, 3, axis=2)
        else:
            (query,) = jnp.split(self.q_attn(hidden_states), 1, axis=2)
            key, value = jnp.split(self.c_attn(key_value_states), 2, axis=2)

        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        output_dtype = query.dtype
        if shared_global_kv is not None or return_shared_kv:
            attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
                query_states=query,
                key_states=key,
                value_states=value,
                mask_info=mask_info,
                mode=mode,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                causal=self.causal,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
        else:
            init_attention_bias = lambda: None  # noqa
            if self.causal:
                key, value, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                    query=query,
                    key=key,
                    value=value,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    mask_info=mask_info,
                )
            upcast = bool(getattr(self.config, "reorder_and_upcast_attn", False))
            if upcast:
                query = query.astype(jnp.float32)
                key = key.astype(jnp.float32)
                value = value.astype(jnp.float32)

            attn = self.attention_performer.forward(
                query_states=query,
                key_states=key,
                value_states=value,
                mode=mode,
                init_bias=init_attention_bias,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                mask_info=mask_info,
                causal=self.causal,
                output_attentions=output_attentions,
                precision=self.precision,
                compute_dtype=jnp.float32 if upcast else None,
            )
            attn_raw = attn.attention_outputs
            attn_weights_out = attn.attention_weights if output_attentions else None
            captured_kv = None

        attn_output = self.shard_attention_prod(self._merge_heads(attn_raw.astype(output_dtype)))
        attn_output = checkpoint_name(self.c_proj(attn_output), "attn_output")
        attn_output = self.resid_dropout(self.shard_attention_prod(attn_output))

        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return layer_out, captured_kv
        return layer_out


class GPT2MLP(spx.Module):
    """Two-layer GPT-2 Conv1D feed-forward block with residual dropout."""

    def __init__(
        self,
        config: GPT2Config,
        intermediate_size: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GPT-2 MLP block."""
        super().__init__()
        self.config = config
        self.precision = precision
        self.dtype = dtype
        embed_dim = config.hidden_size
        self.c_fc = Conv1D(
            embed_dim,
            intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            sharding_axis="column",
            rngs=rngs,
        )
        self.c_proj = Conv1D(
            intermediate_size,
            embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            sharding_axis="row",
            rngs=rngs,
        )
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply ``c_fc -> act -> c_proj -> dropout``."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate = checkpoint_name(self.act(self.c_fc(hidden_states)), "mlp_gate")
        hidden_states = checkpoint_name(self.dropout(self.c_proj(gate)), "mlp_output")
        return apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )


class GPT2Block(spx.Module):
    """Single GPT-2 pre-norm transformer block with optional cross-attention."""

    def __init__(
        self,
        config: GPT2Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GPT-2 decoder block."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        inner_dim = config.n_inner if config.n_inner is not None else 4 * config.hidden_size

        self.ln_1 = LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.attn = GPT2Attention(
            config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.ln_2 = LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        if config.add_cross_attention:
            self.crossattention = GPT2Attention(
                config=config,
                layer_idx=layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                causal=False,
                is_cross_attention=True,
                rngs=rngs,
            )
            self.ln_cross_attn = LayerNorm(
                config.hidden_size,
                epsilon=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.mlp = GPT2MLP(
            config=config,
            intermediate_size=inner_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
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
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_mask_info: MaskInfo | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run GPT-2 pre-norm self-attention, optional cross-attention, and MLP."""
        residual = hidden_states
        attn_res = self.attn(
            self.ln_1(hidden_states),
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

        hidden_states = checkpoint_name(attn_outputs.attention_output + residual, "residual")
        cross_attention = None
        if encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError(
                    f"If `encoder_hidden_states` are passed, {self} has to be instantiated with "
                    "cross-attention layers by setting `config.add_cross_attention=True`"
                )
            residual = hidden_states
            cross_attn_outputs = self.crossattention(
                self.ln_cross_attn(hidden_states),
                encoder_mask_info,
                position_ids,
                mode,
                None,
                None,
                output_attentions,
                frequencies,
                encoder_hidden_states,
            )
            cross_attention = cross_attn_outputs.attention_weight
            hidden_states = checkpoint_name(residual + cross_attn_outputs.attention_output, "residual")

        residual = hidden_states
        mlp_in = self.ln_2(hidden_states)
        if self.config.use_scan_mlp:
            feed_forward_hidden_states = blockwise_ffn(self.mlp, mlp_in, self.config.scan_mlp_chunk_size)
        else:
            feed_forward_hidden_states = self.mlp(mlp_in)
        hidden_states = checkpoint_name(residual + feed_forward_hidden_states, "residual")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        decoder_out = DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight,
            cross_attention=cross_attention,
            cache_view=attn_outputs.cache_view,
        )
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out


@register_module(TaskType.BASE_MODULE, config=GPT2Config, model_type="gpt2")
class GPT2Model(BaseDecoderModel):
    """GPT-2 decoder backbone with learned ``wpe`` position embeddings and optional cross-attention."""

    _layer_class = GPT2Block
    _embed_attr = "wte"
    _layers_attr = "h"
    _norm_attr = "ln_f"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_epsilon"
    _embed_dropout_attr = "dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _use_frequencies = False
    _validate_sequence_length = False
    _apply_input_sharding = False
    _apply_final_sharding_before_norm = True

    def _build_extra_embeddings(self, config, dtype, param_dtype, precision, rngs):
        """Build learned absolute position embeddings ``wpe`` on stage 0."""
        del precision
        self.embed_dim = config.hidden_size
        self.wpe = Embed(
            config.max_position_embeddings,
            self.embed_dim,
            embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        """Add learned position embeddings and apply embedding dropout."""
        del input_ids, inputs_embeds_provided, mask_info
        return self.dropout(hidden_states + self.wpe(position_ids.astype("i4")))

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        encoder_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        encoder_attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass through GPT-2 supporting both causal-only and encoder-decoder cross-attention."""
        if encoder_hidden_states is None:
            out = self._run_decoder(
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
            )
            return BaseModelOutputWithPastAndCrossAttentions(
                last_hidden_state=out.last_hidden_state,
                hidden_states=out.hidden_states,
                attentions=out.attentions,
                cross_attentions=None,
                past_key_values=out.past_key_values,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self._embed_tokens(input_ids)
        sequence_length = inputs_embeds.shape[1]

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        encoder_mask_info = None
        if encoder_attention_mask is not None:
            if encoder_attention_mask.ndim == 2:
                encoder_mask_info = MaskInfo.from_attention_mask(
                    jnp.broadcast_to(
                        encoder_attention_mask[:, None, None, :].astype(jnp.bool_),
                        (encoder_attention_mask.shape[0], 1, sequence_length, encoder_attention_mask.shape[1]),
                    )
                )
            else:
                encoder_mask_info = MaskInfo.from_attention_mask(encoder_attention_mask)

        if position_ids is None:
            position_ids = mask_info.q_position_ids
        hidden_states = self.dropout(inputs_embeds + self.wpe(position_ids.astype("i4")))

        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(self.config.num_cache_layers)

        views = past_key_values.views if past_key_values is not None else None
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_cross_attentions = () if output_attentions else None
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=True,
        )
        cache_views = views if trace_layers else None

        if self.config.is_looped:
            cross_attentions_list: list = []

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                res = block(
                    hidden_states=h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    frequencies=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask_info=encoder_mask_info,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )
                if output_attentions:
                    layer_out = res[0] if return_shared_kv else res
                    cross_attentions_list.append(layer_out.cross_attention)
                return res

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.h,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=False,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )
            if output_attentions:
                all_cross_attentions = tuple(cross_attentions_list)
        else:

            def _layer_loop(block, carry):
                hs, cv, ah, aa, ac, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=self.h):
                    layer_outputs = block(
                        hidden_states=hs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        frequencies=None,
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_mask_info=encoder_mask_info,
                    )
                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.h)
                if output_attentions:
                    aa = (*aa, layer_outputs.attention_weight)
                    ac = (*ac, layer_outputs.cross_attention)
                cv = self._layer_cache_view_update(
                    cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                )
                return hs, cv, ah, aa, ac, idx + 1

            hidden_states, _, all_hidden_states, all_attentions, all_cross_attentions, _ = self.h.scan(
                _layer_loop,
                (hidden_states, cache_views, all_hidden_states, all_attentions, all_cross_attentions, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        hidden_states = checkpoint_name(self.ln_f(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            cross_attentions=all_cross_attentions,
            past_key_values=past_key_values,
        )


@register_module(TaskType.CAUSAL_LM, config=GPT2Config, model_type="gpt2")
class GPT2LMHeadModel(BaseCausalLMModule[GPT2Model, GPT2Config]):  # type: ignore
    """GPT-2 backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gpt2"
    _config_class = GPT2Config
    _base_model_class = GPT2Model
    _base_model_name = "transformer"
    loss_type: str = "ForCausalLM"
