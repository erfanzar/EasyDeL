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

"""Spectrax implementation of FalconH1 — parallel hybrid Mamba2 SSM + GQA attention decoder."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Float
from spectrax import apply_logical_sharding, common_types

from easydel.caching import HybridCache, HybridCacheView, OperationsMetadata
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, CausalLMOutput, DecoderLayerOutput
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    RMSNorm,
    RowParallelLinear,
    dense_gate_up_layout,
    gated_mlp_forward,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.linear_attention import Mamba2Mixer, compute_mamba2_mup_vector
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .falcon_h1_configuration import FalconH1Config


def compute_mup_vector(config: FalconH1Config) -> jnp.ndarray:
    """Compute the muP scaling vector for FalconH1's SSM projections."""
    intermediate_size = (
        int(config.mamba_d_ssm) if config.mamba_d_ssm is not None else int(config.mamba_expand * config.hidden_size)
    )
    return compute_mamba2_mup_vector(
        intermediate_size=intermediate_size,
        n_groups=int(config.mamba_n_groups),
        ssm_state_size=int(config.mamba_d_state),
        num_heads=int(config.mamba_n_heads),
        ssm_multipliers=config.ssm_multipliers,
    )


class FalconH1Attention(UnifiedAttention):
    """RoPE grouped-query attention for FalconH1 with muP key scaling."""

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
        )
        self.key_multiplier = float(config.key_multiplier)

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ):
        return query_states, key_states * self.key_multiplier, value_states


class FalconH1Mixer(Mamba2Mixer):
    """Mamba2-style selective state space model (SSM) mixer for FalconH1 blocks."""

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        intermediate_size = (
            int(config.mamba_expand * config.hidden_size) if config.mamba_d_ssm is None else int(config.mamba_d_ssm)
        )
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=int(config.hidden_size),
            num_heads=int(config.mamba_n_heads),
            head_dim=int(config.mamba_d_head),
            intermediate_size=intermediate_size,
            ssm_state_size=int(config.mamba_d_state),
            n_groups=int(config.mamba_n_groups),
            conv_kernel_size=int(config.mamba_d_conv),
            chunk_size=int(config.mamba_chunk_size),
            use_conv_bias=bool(config.mamba_conv_bias),
            use_bias=bool(config.mamba_proj_bias),
            out_proj_bias=bool(config.projectors_bias),
            hidden_act=config.hidden_act,
            layer_norm_epsilon=float(config.rms_norm_eps),
            use_gated_rmsnorm=bool(config.mamba_rms_norm),
            norm_before_gate=bool(config.mamba_norm_before_gate),
            norm_n_groups=int(config.mamba_n_groups),
            a_log_init="zeros",
            time_step_min=float(config.time_step_min),
            time_step_max=float(config.time_step_max),
            time_step_floor=None,
            time_step_limit=getattr(config, "time_step_limit", None),
            rescale_prenorm_residual=False,
            ssm_in_multiplier=float(config.ssm_in_multiplier),
            ssm_multipliers=config.ssm_multipliers,
            rngs=rngs,
        )
        self.mamba_rms_norm = bool(config.mamba_rms_norm)


class FalconH1MLP(spx.Module):
    """SwiGLU MLP for FalconH1 with muP gate and down multipliers."""

    def __init__(
        self,
        config: FalconH1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.gate_up_proj = ColumnParallelLinear(
            config.hidden_size,
            (config.intermediate_size, config.intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=config.mlp_bias,
            rngs=rngs,
            layout=dense_gate_up_layout(config.intermediate_size),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=config.mlp_bias,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_multiplier, self.down_multiplier = config.mlp_multipliers
        if str(config.hidden_act).lower() in ("silu", "swish"):
            self.fused_act_name = "scaled_silu"
            self.fused_act_params = (float(self.gate_multiplier),)

    @property
    def reform_param(self):
        return self.gate_up_proj.build_reform_param(
            "gate_up_proj", config=self.config, include_bias=self.config.mlp_bias
        )

    def forward(self, x: Array) -> Array:
        """Apply SwiGLU MLP with muP gate and output scaling."""
        if getattr(self, "fused_act_name", None) is not None:
            return tp.cast(Array, gated_mlp_forward(self, x, output_scale=self.down_multiplier))
        x = apply_logical_sharding(
            x,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate, up = split_fused_gate_up_projection(self.gate_up_proj(x), config=self.config)
        y = self.down_proj(up * self.act_fn(gate * self.gate_multiplier)) * self.down_multiplier
        return tp.cast(
            Array,
            apply_logical_sharding(
                y,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )


class FalconH1DecoderLayer(spx.Module):
    """Parallel hybrid FalconH1 decoder layer running Mamba2 SSM and GQA in parallel."""

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        common = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.feed_forward = FalconH1MLP(config, **common)
        self.mamba = FalconH1Mixer(config=config, layer_idx=layer_idx, **common)
        self.self_attn = FalconH1Attention(config, layer_idx, **common)

        self.attention_in_multiplier = float(config.attention_in_multiplier)
        self.ssm_out_multiplier = float(config.ssm_out_multiplier)
        self.attn_out_multiplier = float(config.attention_out_multiplier)

        norm_kwargs = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.pre_ff_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: HybridCacheView | None = None,
        cache_metadata: OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run parallel Mamba2 + GQA attention followed by SwiGLU MLP."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        mamba_hidden_states, updated_cache_view = self.mamba(
            hidden_states, mask_info=mask_info, cache_view=cache_view, cache_metadata=cache_metadata
        )
        mamba_hidden_states = mamba_hidden_states * self.ssm_out_multiplier

        attn_res = self.self_attn(
            hidden_states * self.attention_in_multiplier,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=updated_cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_output, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        attn_hidden_states = attn_output.attention_output * self.attn_out_multiplier
        if attn_output.cache_view is not None:
            updated_cache_view = attn_output.cache_view

        hidden_states = residual + (mamba_hidden_states + attn_hidden_states)

        residual = hidden_states
        hidden_states = self.pre_ff_layernorm(hidden_states)
        ff_out = (
            blockwise_ffn(self.feed_forward, hidden_states, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.feed_forward(hidden_states)
        )
        hidden_states = apply_logical_sharding(
            residual + ff_out,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_output.attention_weight if output_attentions else None,
            cache_view=updated_cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=FalconH1Config, model_type="falcon_h1")
class FalconH1Model(BaseDecoderModel):
    """FalconH1 parallel hybrid Mamba-Attention base model."""

    _layer_class = FalconH1DecoderLayer
    _norm_attr = "final_layernorm"

    def _build_embedding(self, config, dtype, param_dtype, rngs):
        return Embed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del dtype, param_dtype, precision, rngs
        self.embedding_multiplier = float(config.embedding_multiplier)
        self.lm_head_multiplier = float(config.lm_head_multiplier)

    def forward(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        past_key_values: HybridCache | None = None,
        inputs_embeds: Array | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | None = None,
        **kwargs,
    ) -> BaseModelOutput:
        """Forward pass through the FalconH1 parallel hybrid decoder stack."""
        del kwargs, use_cache
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids) * self.embedding_multiplier

        hidden_states = inputs_embeds
        seq_len = hidden_states.shape[1]
        if mode is None:
            if past_key_values is not None and seq_len == 1:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            extra=past_key_values is not None or self.config.is_looped,
        )

        if self.config.is_looped:
            if past_key_values is not None:
                past_key_values = past_key_values.replace(views=list(past_key_values.views))
            cache_views = past_key_values.views if (past_key_values is not None and trace_layers) else None

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                return block(
                    h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=past_key_values is None,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )
        else:

            def _layer_loop(layer, carry):
                hs, all_hs, all_attn, pkv, layer_idx = carry
                if output_hidden_states:
                    all_hs += (hs,)
                cache_view = pkv.get_view(layer_idx) if pkv is not None else None
                with self._layer_stage_context(layer_idx, layers=self.layers):
                    layer_output = layer(
                        hs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=cache_view,
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                    )
                hs = self._mark_layer_stage_boundary(layer_output.hidden_states, layer_idx, layers=self.layers)
                if pkv is not None and layer_output.cache_view is not None:
                    pkv = pkv.update_view(layer_idx, layer_output.cache_view)
                if output_attentions and layer_output.attention_weight is not None:
                    all_attn += (layer_output.attention_weight,)
                return hs, all_hs, all_attn, pkv, layer_idx + 1

            hidden_states, all_hidden_states, all_attentions, past_key_values, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, all_hidden_states, all_attentions, past_key_values, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = self.final_layernorm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )

    def get_decoder(self):
        """Return the decoder layers of the model."""
        return self.layers


@register_module(TaskType.CAUSAL_LM, config=FalconH1Config, model_type="falcon_h1")
class FalconH1ForCausalLM(BaseCausalLMModule[FalconH1Model, FalconH1Config]):  # type: ignore
    """FalconH1 model with a muP-scaled causal language modeling head."""

    def __init__(
        self,
        config: FalconH1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=FalconH1Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=config.tie_word_embeddings,
            lm_head_name="lm_head",
            lm_head_bias=False,
        )

    def forward(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        past_key_values: HybridCache | None = None,
        inputs_embeds: Array | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        **kwargs,
    ) -> CausalLMOutput:
        """Forward pass for causal language modeling."""
        del kwargs
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.compute_lm_logits(self.prepare_lm_head_inputs(hidden_states)) if apply_lm_head else None
        return CausalLMOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Apply Falcon-H1's LM head with muP output scaling."""
        return super().apply_lm_head(hidden_states) * self.model.lm_head_multiplier

    def get_lm_logit_postprocess(self) -> tp.Callable[[Array], Array]:
        """Capture muP scaling followed by base clipping for split LM heads."""
        multiplier = self.model.lm_head_multiplier
        clip_fn = self.get_base_lm_logit_postprocess()

        def _postprocess(logits: Array) -> Array:
            logits = logits * multiplier
            return clip_fn(logits) if clip_fn is not None else logits

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Trace-safe projection with muP scaling before base clipping."""
        base_fn = EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        postprocess = self.get_lm_logit_postprocess()
        return lambda hidden_states: postprocess(base_fn(hidden_states))

    def prepare_inputs_for_generation(
        self,
        input_ids: Array,
        max_length: int,
        pad_token_id: int,
        starts: Array | None = None,
        attention_mask: Array | None = None,
        **kwargs,
    ) -> dict[str, tp.Any]:
        """Initialize HybridCache, causal MaskInfo, and position IDs for generation."""
        del kwargs
        batch_size, seq_length = input_ids.shape
        if starts is None:
            starts = (
                self.compute_prefill_length_from_mask(attention_mask.astype(jnp.bool_))
                if attention_mask is not None
                else self.compute_prefill_length(input_ids, pad_token_id)
            )
        cache = self.init_operations_cache(batch_size=batch_size, max_length=max_length, starts=starts)
        if attention_mask is not None:
            mask_info = MaskInfo.from_attention_mask(attention_mask)
            am = attention_mask.astype(jnp.bool_)
            position_ids = jnp.where(am, am.astype(jnp.int32).cumsum(axis=-1) - 1, 0)
        else:
            seg = jnp.where(input_ids != pad_token_id, jnp.int32(0), jnp.int32(-1))
            mask_info = MaskInfo.from_segments(seg)
            position_ids = jnp.broadcast_to(jnp.arange(seq_length, dtype=jnp.int32)[None, :], (batch_size, seq_length))
        mask_info = self._pad_maskinfo_to_maxlen(mask_info, max_length=max_length, make_causal=True)
        return self.prepare_inputs_for_call(past_key_values=cache, mask_info=mask_info, position_ids=position_ids)

    def update_inputs_for_generation(
        self, model_outputs: CausalLMOutput, model_kwargs: dict[str, tp.Any]
    ) -> dict[str, tp.Any]:
        """Advance HybridCache and position IDs after a generation step."""
        if model_outputs.past_key_values is not None:
            model_kwargs["past_key_values"] = model_outputs.past_key_values
        if "position_ids" in model_kwargs:
            model_kwargs["position_ids"] = model_kwargs["position_ids"][:, -1:] + 1
        return model_kwargs

    def get_decoder(self):
        return self.model.get_decoder()

    def get_embedding(self):
        return self.model.get_embedding()
