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

"""Spectrax implementation of NVIDIA's Nemotron-H hybrid Mamba-2 / NoPE GQA / MoE architecture."""

from __future__ import annotations

import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import PartitionAxis, apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    HybridCacheView,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheConfig,
    RecurrentCacheView,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers import ColumnParallelLinear, RMSNorm, RowParallelLinear, TopKRouter, UngatedMLP
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.linear_attention import Mamba2Mixer
from easydel.layers.moe import UngatedMoEExperts, make_sigmoid_bias_select_hook
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .nemotron_h_configuration import NemotronHConfig

NEMOTRON_H_CAUSAL_LM_KEY_RULES = KeyRuleSet(
    [
        Map(r"^mtp\..*", None),
        Rewrite(r"^backbone\.", "model."),
        Rewrite(r"^model\.embedding\.weight$", "model.embeddings.weight"),
    ],
    otherwise=KEEP,
    name="nemotron_h_causal_lm",
)

NEMOTRON_H_BASE_KEY_RULES = KeyRuleSet(
    [
        Map(r"^mtp\..*", None),
        Map(r"^lm_head\..*", None),
        Rewrite(r"^(?:backbone|model)\.", ""),
        Rewrite(r"^embedding\.weight$", "embeddings.weight"),
    ],
    otherwise=KEEP,
    name="nemotron_h_base",
)


class NemotronHMamba2Mixer(Mamba2Mixer):
    """Mamba-2 selective state-space dual (SSD) mixer for Nemotron-H ``M`` blocks."""

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        time_step_limit = (
            (float(config.time_step_limit[0]), float(config.time_step_limit[1]))
            if config.time_step_limit is not None
            else (0.0, float("inf"))
        )
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=int(config.hidden_size),
            num_heads=int(config.mamba_num_heads),
            head_dim=int(config.mamba_head_dim),
            intermediate_size=int(config.mamba_num_heads) * int(config.mamba_head_dim),
            ssm_state_size=int(config.ssm_state_size),
            n_groups=int(config.n_groups),
            conv_kernel_size=int(config.conv_kernel),
            chunk_size=int(config.chunk_size),
            use_conv_bias=bool(config.use_conv_bias),
            use_bias=bool(config.use_bias),
            out_proj_bias=bool(config.use_bias),
            hidden_act=config.mamba_hidden_act,
            layer_norm_epsilon=float(config.layer_norm_epsilon),
            use_gated_rmsnorm=True,
            norm_before_gate=False,
            norm_n_groups=int(config.n_groups),
            a_log_init="s4d_real",
            time_step_min=float(config.time_step_min),
            time_step_max=float(config.time_step_max),
            time_step_floor=float(config.time_step_floor),
            time_step_limit=time_step_limit,
            rescale_prenorm_residual=bool(config.rescale_prenorm_residual),
            rngs=rngs,
        )


class NemotronHAttention(UnifiedAttention):
    """NoPE grouped-query causal self-attention for Nemotron-H ``*`` blocks."""

    def __init__(
        self,
        config: NemotronHConfig,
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
            sliding_window=config.sliding_window,
        )

    def _create_rotary(self, config: NemotronHConfig, dtype: jnp.dtype):
        del config, dtype
        return None


class NemotronHMLP(UngatedMLP):
    """Ungated two-layer MLP (squared ReLU by default) for Nemotron-H."""

    def __init__(
        self,
        config: NemotronHConfig,
        intermediate_size: int | None = None,
        hidden_size: int | None = None,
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
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_bias=config.mlp_bias,
            hidden_act=config.mlp_hidden_act,
            rngs=rngs,
        )


class NemotronHTopkRouter(TopKRouter):
    """Nemotron-H MoE router emitting fp32 logits plus ``e_score_correction_bias``."""

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.n_routed_experts = int(config.n_routed_experts)
        self.gating_dim = int(config.hidden_size)
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )


class NemotronHExperts(UngatedMoEExperts):
    """Stacked ungated routed experts for Nemotron-H MoE / LatentMoE blocks."""

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.n_routed_experts,
            hidden_size=int(config.moe_expert_hidden_size),
            intermediate_size=int(config.moe_intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=config.mlp_bias,
            hidden_act=config.mlp_hidden_act,
            transpose_reform_weights=True,
            use_post_expert_norm=False,
            apply_logical_sharding_in_forward=False,
            checkpoint_names=("mlp_up", "mlp_act", "mlp_down", "mlp_output"),
            rngs=rngs,
        )


class NemotronHMoE(SharedExpertMoeBlock):
    """Sparse MoE and LatentMoE block for Nemotron-H ``E`` layers."""

    _num_experts_attr = "n_routed_experts"
    _hidden_size_attr = "moe_expert_hidden_size"
    _experts_class = NemotronHExperts
    _gate_class = NemotronHTopkRouter
    _gate_up_proj_attr = None
    _wi_proj_attr = "up_proj"
    _down_proj_attr = "down_proj"
    _gated_experts = False
    _pass_expert_biases = True
    _identity_normalize_gate_logits = True
    _apply_output_sharding = True
    _pass_layer_idx_to_moe_call = True
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = NemotronHMLP
    _shared_expert_intermediate_size_attr = "moe_shared_expert_intermediate_size"
    _shared_expert_optional = True

    def __init__(
        self,
        config: NemotronHConfig,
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
            layer_idx=int(layer_idx),
        )

    def _should_create_shared_expert(self, config: NemotronHConfig) -> bool:
        return config.n_shared_experts > 0

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        super()._post_init(config, dtype, param_dtype, precision, rngs)
        if not hasattr(self, "shared_experts"):
            self.shared_experts = None
        if config.moe_latent_size is not None:
            init = jax.nn.initializers.normal(config.initializer_range)
            proj_kwargs = dict(
                use_bias=config.mlp_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=init,
                rngs=rngs,
            )
            self.fc1_latent_proj: ColumnParallelLinear | None = ColumnParallelLinear(
                config.hidden_size, config.moe_latent_size, **proj_kwargs
            )
            self.fc2_latent_proj: RowParallelLinear | None = RowParallelLinear(
                config.moe_latent_size, config.hidden_size, **proj_kwargs
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_latent_proj = None

    @staticmethod
    def _select_hook(
        config: NemotronHConfig,
        e_score_correction_bias: Array | None,
    ) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
        """Build the Nemotron-H sigmoid grouped top-k selection hook bound to the live bias."""
        return make_sigmoid_bias_select_hook(
            n_routed_experts=config.n_routed_experts,
            e_score_correction_bias=e_score_correction_bias,
            n_group=config.n_group,
            topk_group=config.topk_group,
            group_topk_k=2,
            norm_topk_prob=bool(config.norm_topk_prob),
            routed_scaling_factor=config.routed_scaling_factor,
            norm_eps=1e-20,
        )

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Run routed experts (optionally in latent space) plus shared experts."""
        hooks = self.moe_hooks.replace(
            select_hook=self._select_hook(self.config, self.gate.e_score_correction_bias.value)
        )
        kernels = self._extract_expert_kernels(self.experts)
        call_kwargs: dict[str, tp.Any] = {
            "gate_layer": self.gate,
            "expert_layer": self.experts,
            "wu_kernel": None,
            "act_fn": self.experts.act_fn,
            "gated": False,
            "hooks": hooks,
            "layer_idx": self.layer_idx,
            "shared_expert": None,
            **kernels,
        }
        if self.fc1_latent_proj is not None and self.fc2_latent_proj is not None:
            expert_input = checkpoint_name(self.fc1_latent_proj(hidden_states), "moe_latent_down")
            routed_out, router_logits = self.moe_call(
                hidden_state=expert_input, gate_hidden_state=hidden_states, **call_kwargs
            )
            out = checkpoint_name(self.fc2_latent_proj(routed_out), "moe_latent_up")
        else:
            out, router_logits = self.moe_call(hidden_state=hidden_states, **call_kwargs)
        if self.shared_experts is not None:
            out = out + self.shared_experts(hidden_states).astype(out.dtype)
        return self._postprocess_output(out, router_logits, hidden_states)


class NemotronHBlock(spx.Module):
    """Single pre-norm residual decoder block in the Nemotron-H hybrid stack."""

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = bool(config.residual_in_fp32)
        self.block_type = config.layers_block_type[self.layer_idx]

        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            fp32_scale=True,
            output_dtype=dtype,
            rngs=rngs,
        )

        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if self.block_type == "linear_attention":
            self.mixer: spx.Module = NemotronHMamba2Mixer(layer_idx=self.layer_idx, **common)
        elif self.block_type == "full_attention":
            self.mixer = NemotronHAttention(layer_idx=self.layer_idx, **common)
        elif self.block_type == "mlp":
            self.mixer = NemotronHMLP(intermediate_size=config.intermediate_size, **common)
        elif self.block_type == "moe":
            self.mixer = NemotronHMoE(layer_idx=self.layer_idx, **common)
        else:
            raise ValueError(f"Unsupported Nemotron-H block_type {self.block_type!r} at layer {self.layer_idx}.")

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: tp.Any = None,
    ) -> DecoderLayerOutput:
        """Apply pre-norm, the block's single mixer, and residual addition."""
        del frequencies
        residual = hidden_states.astype(jnp.float32) if self.residual_in_fp32 else hidden_states
        hidden_states = self.norm(hidden_states)

        attention_weight = None
        router_logits = None
        updated_cache_view = cache_view

        if self.block_type == "linear_attention":
            hidden_states, updated_cache_view = tp.cast(NemotronHMamba2Mixer, self.mixer)(
                hidden_states,
                mask_info=mask_info,
                cache_view=tp.cast("RecurrentCacheView | HybridCacheView | None", cache_view),
                cache_metadata=tp.cast("OperationsMetadata | None", cache_metadata),
            )
        elif self.block_type == "full_attention":
            attn_out = tp.cast(NemotronHAttention, self.mixer)(
                hidden_states,
                mask_info=mask_info,
                position_ids=position_ids,
                mode=mode,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                frequencies=None,
            )
            hidden_states = attn_out.attention_output
            attention_weight = attn_out.attention_weight if output_attentions else None
            updated_cache_view = attn_out.cache_view
        elif self.block_type == "mlp":
            mlp = tp.cast(NemotronHMLP, self.mixer)
            hidden_states = (
                blockwise_ffn(mlp, hidden_states, self.config.scan_mlp_chunk_size)
                if self.config.use_scan_mlp
                else mlp(hidden_states)
            )
        elif self.block_type == "moe":
            hidden_states, moe_router_logits = tp.cast(NemotronHMoE, self.mixer)(hidden_states)
            if output_router_logits:
                router_logits = moe_router_logits
        else:
            raise ValueError(f"Unsupported Nemotron-H block_type: {self.block_type!r}")

        hidden_states = apply_logical_sharding(
            residual + hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attention_weight,
            router_logits=router_logits,
            cache_view=updated_cache_view,
        )


class _NemotronHCacheMixin:
    """Recurrent cache-geometry override for Nemotron-H's Mamba-2 layers."""

    def create_recurrent_cache_config(self, batch_size: int) -> RecurrentCacheConfig:
        """Create a :class:`RecurrentCacheConfig` matching Nemotron-H's Mamba-2 geometry."""
        text_config: NemotronHConfig = self.config.get_text_config()  # type: ignore[attr-defined]
        partition_axis = getattr(text_config, "partition_axis", None) or PartitionAxis()
        num_hidden_layers = int(
            getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 1)
        )
        return RecurrentCacheConfig.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=int(batch_size),
            conv_dim=int(text_config.mamba_conv_dim),
            conv_kernel_size=int(text_config.conv_kernel),
            recurrent_state_shape=(
                int(text_config.mamba_num_heads),
                int(text_config.mamba_head_dim),
                int(text_config.ssm_state_size),
            ),
        )


@register_module(TaskType.BASE_MODULE, config=NemotronHConfig, model_type="nemotron_h")
class NemotronHModel(_NemotronHCacheMixin, BaseDecoderModel):
    """Nemotron-H hybrid decoder backbone (``TaskType.BASE_MODULE``)."""

    _layer_class = NemotronHBlock
    _embed_attr = "embeddings"
    _norm_attr = "norm_f"
    _norm_eps_attr = "layer_norm_epsilon"
    _init_loop_modules_enabled = False
    _use_frequencies = False
    _output_router_logits_supported = True
    _validate_sequence_length = False

    checkpoint_key_rules: ClassVar[KeyRuleSet] = NEMOTRON_H_BASE_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def _build_norm(self, config, dtype, param_dtype, rngs):
        return RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            fp32_scale=True,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: HybridCache | TransformerCache | RaggedPagesCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeModelOutput:
        """Forward pass through the Nemotron-H decoder trunk."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")
        seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        if mode is None:
            if seq_len == 1 and past_key_values is not None:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN
        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        embed_dtype = inputs_embeds.dtype if inputs_embeds is not None else self.dtype
        residual_dtype_changes = bool(self.config.residual_in_fp32 and embed_dtype != jnp.float32)

        outputs = self._run_decoder(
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
            force_trace_layers=residual_dtype_changes,
        )
        attentions = tuple(a for a in outputs.attentions if a is not None) if outputs.attentions is not None else None
        return MoeModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            hidden_states=outputs.hidden_states,
            attentions=attentions,
            past_key_values=outputs.past_key_values,
            router_logits=outputs.router_logits,
        )


@register_module(TaskType.CAUSAL_LM, config=NemotronHConfig, model_type="nemotron_h")
class NemotronHForCausalLM(_NemotronHCacheMixin, BaseCausalLMModule[NemotronHModel, NemotronHConfig]):  # type: ignore
    """Nemotron-H causal language model (``TaskType.CAUSAL_LM``)."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "nemotron_h"
    _config_class = NemotronHConfig

    checkpoint_key_rules: ClassVar[KeyRuleSet] = NEMOTRON_H_CAUSAL_LM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=NemotronHModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=config.tie_word_embeddings,
            lm_head_name="lm_head",
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: HybridCache | TransformerCache | RaggedPagesCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass for causal language modeling with MoE diagnostics."""
        return self.forward_moe(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )


__all__ = [
    "NEMOTRON_H_BASE_KEY_RULES",
    "NEMOTRON_H_CAUSAL_LM_KEY_RULES",
    "NemotronHAttention",
    "NemotronHBlock",
    "NemotronHExperts",
    "NemotronHForCausalLM",
    "NemotronHMLP",
    "NemotronHMamba2Mixer",
    "NemotronHMoE",
    "NemotronHModel",
    "NemotronHTopkRouter",
]
