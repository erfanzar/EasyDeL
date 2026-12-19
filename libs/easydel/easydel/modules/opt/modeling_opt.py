# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Copyright 2022 The Fairseq Authors and The Google SpecTrax Team Authors And The HuggingFace Inc. team.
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

"""Spectrax OPT (Open Pre-trained Transformer) model implementation."""

from functools import partial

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
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput, BaseModelOutput, DecoderLayerOutput
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule

from .opt_configuration import OPTConfig


class OPTAttention(AttentionModule):
    """OPT multi-head self-attention with biased Q/K/V/O projections."""

    def __init__(
        self,
        config: OPTConfig,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        causal: bool = False,
        bias: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize OPT multi-head attention."""
        super().__init__(config=config)
        self.config = config
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.causal = causal
        self.bias = bias
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {embed_dim} and `num_heads`: {num_heads})."
            )

        linear = partial(
            ColumnParallelLinear,
            use_bias=bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.init_std),
        )
        self.q_proj = linear(embed_dim, embed_dim, rngs=rngs)
        self.k_proj = linear(embed_dim, embed_dim, rngs=rngs)
        self.v_proj = linear(embed_dim, embed_dim, rngs=rngs)
        self.out_proj = linear(embed_dim, embed_dim, rngs=rngs)

        self.rngs = rngs
        self.attention_module = FlexibleAttentionModule(
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=self.dropout,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        key_value_states: Array | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        """Run OPT self- or cross-attention."""
        kv_source = key_value_states if key_value_states is not None else hidden_states
        query_states = self._split_heads(checkpoint_name(self.q_proj(hidden_states), "attn_query"))
        key_states = self._split_heads(checkpoint_name(self.k_proj(kv_source), "attn_key"))
        value_states = self._split_heads(checkpoint_name(self.v_proj(kv_source), "attn_value"))
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
        )
        attentions = self.attention_module.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=self.causal,
            deterministic=not self.training,
            dropout_rng=self.rngs.key("dropout") if self.training and self.dropout else None,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
        )
        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))
        attn_output = self.shard_attention_prod(checkpoint_name(self.out_proj(attn_output), "attn_output"))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )


class OPTDecoderLayer(spx.Module):
    """Single OPT decoder block with switchable pre-norm or post-norm and direct ``fc1``/``fc2``."""

    def __init__(
        self,
        config: OPTConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize OPT decoder layer preserving direct ``fc1``/``fc2`` paths."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.embed_dim = config.hidden_size
        self.self_attn = OPTAttention(
            config=config,
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            causal=True,
            bias=config.enable_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.do_layer_norm_before = config.do_layer_norm_before
        self.dropout_layer = nn.Dropout(rate=config.dropout, rngs=rngs)
        self.activation_fn = ACT2FN[config.activation_function]

        ln = partial(
            LayerNorm,
            self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            use_scale=config.layer_norm_elementwise_affine,
            use_bias=config.layer_norm_elementwise_affine,
            epsilon=1e-05,
        )
        self.self_attn_layer_norm = ln(rngs=rngs)
        self.fc1 = ColumnParallelLinear(
            self.embed_dim,
            config.ffn_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.init_std),
            use_bias=config.enable_bias,
            rngs=rngs,
        )
        self.fc2 = RowParallelLinear(
            config.ffn_dim,
            self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.init_std),
            use_bias=config.enable_bias,
            rngs=rngs,
        )
        self.final_layer_norm = ln(rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
    ) -> DecoderLayerOutput:
        """Apply OPT pre-norm or post-norm attention and FFN block."""
        residual = hidden_states
        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        attn_outputs = self.self_attn(
            hidden_states=hidden_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
        )
        hidden_states = checkpoint_name(residual + self.dropout_layer(attn_outputs.attention_output), "residual")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        residual = hidden_states
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        if self.config.use_scan_mlp:
            hidden_states = blockwise_ffn(
                lambda _h: checkpoint_name(
                    self.fc2(checkpoint_name(self.activation_fn(checkpoint_name(self.fc1(_h), "mlp_up")), "mlp_gate")),
                    "mlp_down",
                ),
                hidden_states.reshape(hidden_states_shape),
                self.config.scan_mlp_chunk_size,
            ).reshape(-1, hidden_states.shape[-1])
        else:
            hidden_states = checkpoint_name(self.fc1(hidden_states), "mlp_up")
            hidden_states = checkpoint_name(self.activation_fn(hidden_states), "mlp_gate")
            hidden_states = checkpoint_name(self.fc2(hidden_states), "mlp_down")

        hidden_states = checkpoint_name(
            (residual + self.dropout_layer(hidden_states)).reshape(hidden_states_shape), "layer_output"
        )
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            cache_view=attn_outputs.cache_view,
        )


class OPTLearnedPositionalEmbedding(Embed):
    """Learned absolute position embedding table with a fixed padding offset."""

    def __init__(
        self,
        num_embeddings: int,
        features: int,
        *,
        offset: int = 2,
        dtype: jnp.dtype | None = None,
        param_dtype: jnp.dtype = jnp.float32,
        embedding_init=None,
        rngs: spx.Rngs,
    ):
        """Initialize learned positional embedding with ``offset``."""
        super().__init__(
            num_embeddings + offset,
            features,
            dtype=dtype,
            param_dtype=param_dtype,
            embedding_init=embedding_init or jax.nn.initializers.normal(stddev=1.0),
            rngs=rngs,
        )
        self.offset = offset

    def forward(self, inputs: Array) -> Array:
        """Lookup ``inputs + self.offset`` in the learned position table."""
        return super().forward(inputs + self.offset)


class OPTDecoder(EasyDeLBaseModule):
    """OPT decoder stack with learned positions, optional projection, and LayerDrop."""

    def __init__(
        self,
        config: OPTConfig,
        offset: int = 2,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize OPT decoder stack."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.dropout_layer = nn.Dropout(rate=config.dropout, rngs=rngs)
        self.rngs = rngs
        if config.layerdrop > 0:
            rngs.stream("dropout")

        embed_dim = config.hidden_size
        self.padding_idx = config.pad_token_id
        self.max_target_positions = config.max_position_embeddings
        self.position_offset = offset

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                config.vocab_size,
                config.word_embed_proj_dim,
                embedding_init=jax.nn.initializers.normal(config.init_std),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            assert config.max_position_embeddings is not None
            self.embed_positions = OPTLearnedPositionalEmbedding(
                config.max_position_embeddings,
                embed_dim,
                offset=offset,
                embedding_init=jax.nn.initializers.normal(config.init_std),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        if config.word_embed_proj_dim != config.hidden_size:
            with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
                self.project_in = ColumnParallelLinear(
                    config.word_embed_proj_dim,
                    config.hidden_size,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                )
            with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
                self.project_out = RowParallelLinear(
                    config.hidden_size,
                    config.word_embed_proj_dim,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                )
        else:
            self.project_in = None
            self.project_out = None

        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
                self.final_layer_norm = LayerNorm(
                    config.hidden_size,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    epsilon=1e-05,
                    use_scale=config.layer_norm_elementwise_affine,
                    use_bias=config.layer_norm_elementwise_affine,
                    rngs=rngs,
                )
        else:
            self.final_layer_norm = None

        remat_layer_block = auto_remat(
            OPTDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_layer_block(
                        config=config,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self._init_loop_modules(rngs=rngs)

    def _apply_layerdrop(self, block, prev_hidden, prev_view, layer_outputs):
        """Conditionally drop a layer's update and roll back its KV cache view during training."""
        if not (self.training and self.config.layerdrop > 0):
            return layer_outputs
        drop_layer = jax.random.uniform(block.self_attn.rngs.key("dropout")) < self.config.layerdrop
        layer_outputs.hidden_states = jnp.where(drop_layer, prev_hidden, layer_outputs.hidden_states)
        if layer_outputs.attention_weight is not None:
            layer_outputs.attention_weight = jnp.where(drop_layer, 0, layer_outputs.attention_weight)
        if prev_view is not None and layer_outputs.cache_view is not None:
            if isinstance(prev_view, TransformerCacheView) and prev_view.segment_ids is None:
                segments = layer_outputs.cache_view.segment_ids
                if segments is not None:
                    columns = jnp.arange(segments.shape[-1])[None, :]
                    valid = (columns >= prev_view.starts[:, None]) & (columns < prev_view.indexes[:, None])
                    prev_view = prev_view.replace(segment_ids=jnp.where(valid, segments, -1))
            layer_outputs.cache_view = jax.tree_util.tree_map(
                lambda old, new: jnp.where(drop_layer, old, new), prev_view, layer_outputs.cache_view
            )
        return layer_outputs

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass through the OPT decoder stack."""
        del apply_lm_head
        input_ids = input_ids.reshape(-1, input_ids.shape[-1])
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        inputs_embeds = checkpoint_name(self.embed_tokens(input_ids), "embeddings")
        if self.project_in is not None:
            inputs_embeds = self.project_in(inputs_embeds)

        sequence_length = inputs_embeds.shape[1]
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        if position_ids is None:
            position_ids = jnp.clip(mask_info.q_position_ids[:, :sequence_length], min=0).astype(jnp.int32)

        hidden_states = self.dropout_layer(inputs_embeds + self.embed_positions(position_ids.astype("i4")))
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

        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        "OPTDecoder does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                out = block(
                    hidden_states=h,
                    mask_info=mask_info,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                )
                return self._apply_layerdrop(block, h, cache_view, out)

            hidden_states, all_hidden_states, all_self_attns, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not needs_trace_cache,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )
        else:

            def _layer_loop(decoder_layer, carry):
                hs, cv, ah, aa, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)
                prev_view = self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = decoder_layer(
                        hidden_states=hs,
                        mask_info=mask_info,
                        mode=mode,
                        cache_view=prev_view,
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                    )
                layer_outputs = self._apply_layerdrop(decoder_layer, hs, prev_view, layer_outputs)
                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                if output_attentions:
                    aa = (*aa, layer_outputs.attention_weight)
                cv = self._layer_cache_view_update(
                    cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                )
                return hs, cv, ah, aa, idx + 1

            hidden_states, _, all_hidden_states, all_self_attns, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, cache_views, all_hidden_states, all_self_attns, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_state = checkpoint_name(
            self.final_layer_norm(hidden_states) if self.final_layer_norm is not None else hidden_states,
            "model_output",
        )
        if self.project_out is not None:
            hidden_state = self.project_out(hidden_state)
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_state)

        return BaseModelOutput(
            last_hidden_state=hidden_state,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            past_key_values=past_key_values,
        )


class OPTModel(EasyDeLBaseModule):
    """OPT base wrapper owning ``self.decoder = OPTDecoder``."""

    def __init__(
        self,
        config: OPTConfig,
        offset: int = 2,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize OPTModel wrapping ``OPTDecoder``."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.decoder = OPTDecoder(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            offset=offset,
        )

    def _get_decoder_module(self):
        """Return the underlying ``OPTDecoder``."""
        return self.decoder

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Delegate forward pass to ``self.decoder``."""
        del apply_lm_head
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        return BaseModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            hidden_states=decoder_outputs.hidden_states,
            attentions=decoder_outputs.attentions,
            past_key_values=decoder_outputs.past_key_values,
        )

    def set_embeddings(self, value):
        """Replace decoder token embeddings."""
        self.decoder.embed_tokens = value

    def get_embedding(self):
        """Return decoder token embeddings."""
        return self.decoder.embed_tokens

    def get_decoder(self):
        """Return the underlying ``OPTDecoder``."""
        return self.decoder


@register_module(TaskType.CAUSAL_LM, config=OPTConfig, model_type="opt")
class OPTForCausalLM(BaseCausalLMModule[OPTModel, OPTConfig]):  # type: ignore
    """OPT backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "opt"
    _config_class = OPTConfig

    def __init__(
        self,
        config: OPTConfig,
        offset: int = 2,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize OPTForCausalLM with OPT-specific positional ``offset``."""
        base_model = OPTModel(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            offset=offset,
        )
        super().__init__(
            config=config,
            base_model=base_model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            lm_head_input_dim=config.word_embed_proj_dim,
            tie_word_embeddings=config.tie_word_embeddings if hasattr(config, "tie_word_embeddings") else False,
        )

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Project decoder hidden states to vocabulary logits (with optional tied weights)."""
        if self.config.tie_word_embeddings:
            shared_kernel = self.base_model.decoder.embed_tokens.weight.value.T
            return self.lm_head(hidden_states, w=shared_kernel)
        return self.lm_head(hidden_states)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        shardings=None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ):
        """Initialize cache, extended mask, and position IDs for generation."""
        batch_size, seq_length = input_ids.shape
        if starts is None:
            starts = self.compute_prefill_length(input_ids, pad_token_id)
        past_key_values = self.init_cache(batch_size, max_length, starts, shardings, pad_token_id)
        extended_attention_mask = jnp.ones((batch_size, max_length), dtype="b1")
        if attention_mask is not None:
            position_ids = attention_mask.cumsum(axis=1) - 1
            extended_attention_mask = lax.dynamic_update_slice(extended_attention_mask, attention_mask, (0, 0))
        else:
            position_ids = jnp.broadcast_to(jnp.arange(seq_length, dtype="i4")[None, :], (batch_size, seq_length))
        return self.prepare_inputs_for_call(
            past_key_values=past_key_values,
            attention_mask=extended_attention_mask,
            position_ids=position_ids,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance cache and position IDs for the next decode step."""
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        model_kwargs["position_ids"] = model_kwargs["position_ids"][:, -1:] + 1
        return model_kwargs
