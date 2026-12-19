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

"""OpenAI GPT-OSS sparse Mixture-of-Experts transformer implementation."""

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import auxiliary_load_balancing_loss_func
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput, SequenceClassifierOutput
from easydel.infra.utils import ACT2FN, ArrayParam
from easydel.layers import (
    ColumnParallelMoELinear,
    RMSNorm,
    RowParallelMoELinear,
    swiglu_oai,
)
from easydel.layers.attention import UnifiedAttention
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .gpt_oss_configuration import GptOssConfig

# Keep direct imports of the original public norm name compatible.
GptOssRMSNorm = RMSNorm


class GptOssExperts(spx.Module):
    """Stacked biased expert FFNs with OpenAI clamped Swish-GLU (``swiglu_oai``)."""

    def __init__(
        self,
        config: GptOssConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the biased GPT-OSS expert stack."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.intermediate_size = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.hidden_size = config.hidden_size
        self.expert_dim = self.intermediate_size

        common = dict(
            num_experts=config.num_local_experts,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(),
            use_bias=True,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.gate_proj = ColumnParallelMoELinear(
            in_features=config.hidden_size, out_features=config.intermediate_size, **common
        )
        self.down_proj = RowParallelMoELinear(
            in_features=config.intermediate_size, out_features=config.hidden_size, **common
        )
        self.up_proj = ColumnParallelMoELinear(
            in_features=config.hidden_size, out_features=config.intermediate_size, **common
        )
        self.alpha = 1.702
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Split interleaved HF ``gate_up_proj`` weights/biases into separate gate and up projections."""
        return {
            "gate_up_proj$": {
                "splits": [
                    {"name": "gate_proj.weight", "spliter": lambda x: x[..., 0::2]},
                    {"name": "up_proj.weight", "spliter": lambda x: x[..., 1::2]},
                ],
                "inverse_spliter": lambda torch, gate, up: torch.stack((gate, up), dim=-1).flatten(-2),
            },
            "gate_up_proj_bias$": {
                "splits": [
                    {"name": "gate_proj.bias", "spliter": lambda x: x[..., 0::2]},
                    {"name": "up_proj.bias", "spliter": lambda x: x[..., 1::2]},
                ],
                "inverse_spliter": lambda torch, gate, up: torch.stack((gate, up), dim=-1).flatten(-2),
            },
            "down_proj$": {
                "splits": [{"name": "down_proj.weight", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            },
            "down_proj_bias$": {
                "splits": [{"name": "down_proj.bias", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            },
        }

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply clamped Swish-GLU expert FFN on grouped token rows."""
        w0 = self.gate_proj(hidden_states, group_sizes, sorted_experts)
        w1 = self.up_proj(hidden_states, group_sizes, sorted_experts)
        intermediate = swiglu_oai(w0, w1, alpha=self.alpha, limit=self.config.mlp_activations_limit)
        return self.down_proj(intermediate, group_sizes, sorted_experts)


def _select_topk_softmax(
    gate_logits: jax.Array, pre_bias_logits: jax.Array | None, k: int
) -> tuple[jax.Array, jax.Array]:
    """Select top-k raw router logits and apply softmax over the selected k."""
    del pre_bias_logits
    top_vals, top_idx = jax.lax.top_k(gate_logits.astype(jnp.float32), k=k)
    return jax.nn.softmax(top_vals, axis=-1), top_idx


class GptOssMLP(StandardSparseMoeBlock):
    """Sparse MoE FFN with top-k softmax routing and biased Swish-GLU experts."""

    _gate_attr = "router"
    _num_experts_attr = "num_local_experts"
    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _gate_use_bias = True
    _experts_class = GptOssExperts
    _gate_up_proj_attr = None
    _wi_proj_attr = "gate_proj"
    _wu_proj_attr = "up_proj"
    _down_proj_attr = "down_proj"
    _pass_expert_biases = True
    _identity_normalize_gate_logits = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        del config, dtype, param_dtype, precision, rngs
        self.moe_hooks = self.moe_hooks.replace(select_hook=_select_topk_softmax)

    def _get_ffn_activation(self):
        alpha = self.experts.alpha
        limit = self.config.mlp_activations_limit
        return lambda w0, w1: swiglu_oai(w0, w1, alpha=alpha, limit=limit)

    def forward(self, hidden_states, training=False, layer_idx=None):
        """Route tokens through top-k experts and return ``(output, router_logits)``."""
        del training
        if layer_idx is None:
            return super().forward(hidden_states)
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.router,
            expert_layer=self.experts,
            act_fn=self.experts.act_fn,
            ffn_activation=self._get_ffn_activation(),
            layer_idx=layer_idx,
            **self._extract_expert_kernels(self.experts),
        )
        return self._postprocess_output(out, router_logits, hidden_states)


class GptOssAttention(UnifiedAttention):
    """GQA causal attention with per-layer sliding window and learnable softmax sinks."""

    def __init__(
        self,
        config: GptOssConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize GPT-OSS attention with per-head attention sinks."""
        is_sliding = config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if is_sliding else None,
        )
        self.sinks = ArrayParam.bound(
            shape=(config.num_attention_heads,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            key=rngs.param,
        )


class GptOssDecoderLayer(TransformerDecoderLayer):
    """Pre-norm GPT-OSS decoder layer combining sliding/full attention and sparse MoE."""

    _attn_class = GptOssAttention
    _mlp_class = GptOssMLP
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del dtype, param_dtype, precision, rngs
        self.attention_type = config.layer_types[layer_idx] if config.layer_types is not None else "standard"
        self.is_full_attention = config.is_full_attention_layer(layer_idx)

    def _should_scan_mlp(self) -> bool:
        return False


@register_module(TaskType.BASE_MODULE, config=GptOssConfig, model_type="gpt_oss")
class GptOssModel(BaseDecoderModel):
    """GPT-OSS sparse MoE transformer decoder backbone."""

    _layer_class = GptOssDecoderLayer
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> MoeModelOutput:
        """Forward pass through the GPT-OSS base model."""
        return self._run_decoder(  # pyright: ignore[reportReturnType]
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


@register_module(TaskType.CAUSAL_LM, config=GptOssConfig, model_type="gpt_oss")
class GptOssForCausalLM(BaseCausalLMModule[GptOssModel, GptOssConfig]):  # type: ignore
    """GPT-OSS model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gpt_oss"
    _config_class = GptOssConfig
    _base_model_class = GptOssModel
    _router_aux_loss_coef_attr = "router_aux_loss_coef"

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass through the GPT-OSS causal language model."""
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


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=GptOssConfig, model_type="gpt_oss")
class GptOssForSequenceClassification(BaseSequenceClassificationModule[GptOssModel, GptOssConfig]):  # type: ignore
    """GPT-OSS model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "gpt_oss"
    _config_class = GptOssConfig
    _base_model_class = GptOssModel

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> SequenceClassifierOutput:
        """Forward pass through the GPT-OSS sequence classification model."""
        transformer_outputs = self.model(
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
        logits = self.score(transformer_outputs.last_hidden_state)
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None or input_ids is None:
            sequence_lengths = -1
        else:
            sequence_lengths = (
                jnp.argmax(jnp.equal(input_ids, self.config.pad_token_id).astype("i4"), -1) - 1
            ) % input_ids.shape[-1]
        pooled_logits = logits[jnp.arange(batch_size), sequence_lengths]
        aux_loss = None
        if output_router_logits and transformer_outputs.router_logits is not None:
            aux_loss = (
                auxiliary_load_balancing_loss_func(
                    gate_logits=transformer_outputs.router_logits,
                    num_experts=self.config.num_local_experts,
                    top_k=self.config.num_experts_per_tok,
                    attention_mask=attention_mask,
                )
                * self.config.router_aux_loss_coef
            )
        return SequenceClassifierOutput(
            logits=pooled_logits,
            past_key_values=past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            aux_loss=aux_loss,
        )
