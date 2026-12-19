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

"""Spectrax implementation of Shanghai AI Lab's InternLM2 decoder language model."""

from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers import ColumnParallelLinear, RowParallelLinear, dense_qkv_layout
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .internlm2_configuration import InternLM2Config


class InternLM2Attention(UnifiedAttention):
    """Causal GQA attention with pre-fused ``wqkv`` and ``wo`` projections."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "output_projection": "wo",
        "query_key_value_projection": "wqkv",
    }

    def __init__(
        self,
        config: InternLM2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize InternLM2 attention layer with GQA support."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            use_gqa=True,
        )

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create the pre-fused query-key-value projection (HF ``wqkv``)."""
        qkv_layout = dense_qkv_layout(
            config.num_attention_heads * self.head_dim,
            config.num_key_value_heads * self.head_dim,
            source_is_fused=True,
        )
        return ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=config.bias,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=qkv_layout,
        )

    @property
    def reform_param(self):
        """Reorder HF InternLM2's grouped ``wqkv`` into contiguous ``[Q | K | V]``."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        rules = self.query_key_value_projection.build_reform_param(
            qkv_attr,
            config=self.config,
            include_bias=bool(self.config.bias),
        )
        heads, kv_heads, head_dim = self.num_heads, self.num_key_value_heads, self.head_dim
        groups = heads // kv_heads

        def _grouped_to_contiguous(tensor):
            import torch

            rest = tensor.shape[1:]
            grouped = tensor.reshape(kv_heads, groups + 2, head_dim, *rest)
            return torch.cat(
                [
                    grouped[:, :groups].reshape(heads * head_dim, *rest),
                    grouped[:, groups].reshape(kv_heads * head_dim, *rest),
                    grouped[:, groups + 1].reshape(kv_heads * head_dim, *rest),
                ],
                dim=0,
            )

        def _contiguous_to_grouped(torch, tensor):
            rest = tensor.shape[1:]
            query, key, value = torch.split(tensor, [heads * head_dim, kv_heads * head_dim, kv_heads * head_dim])
            return torch.cat(
                [
                    query.reshape(kv_heads, groups, head_dim, *rest),
                    key.reshape(kv_heads, 1, head_dim, *rest),
                    value.reshape(kv_heads, 1, head_dim, *rest),
                ],
                dim=1,
            ).reshape(tensor.shape)

        for rule in rules.values():
            split, inverse = rule["splits"][0]["spliter"], rule["inverse_spliter"]
            rule["splits"][0]["spliter"] = lambda tensor, split=split: split(_grouped_to_contiguous(tensor))
            rule["inverse_spliter"] = lambda torch, tensor, inverse=inverse: _contiguous_to_grouped(
                torch, inverse(torch, tensor)
            ).contiguous()
        return rules

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create the attention output projection (HF ``wo``)."""
        return RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            use_bias=config.bias,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )

    def _create_rotary(self, config: InternLM2Config, dtype: jnp.dtype):
        """Create InternLM2 rotary embedding with full RoPE."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=config.rope_theta,
        )

    def _create_attention_performer(self, config: InternLM2Config, rngs: spx.Rngs):
        """Create attention performer with configured dropout."""
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
        )


class InternLM2MLP(GatedMLP):
    """Unfused SwiGLU feed-forward block using InternLM2 ``w1``/``w3``/``w2`` names."""

    _fused_gate_up = False
    _gate_proj_name = "w1"
    _up_proj_name = "w3"
    _down_proj_name = "w2"
    _down_proj_class = ColumnParallelLinear


class InternLM2Block(TransformerDecoderLayer):
    """Single InternLM2 pre-norm RMSNorm decoder layer."""

    _attn_class = InternLM2Attention
    _mlp_class = InternLM2MLP
    _mlp_takes_layer_idx = True
    _attn_attr = "attention"
    _mlp_attr = "feed_forward"
    _attn_pre_norm_attr = "attention_norm"
    _mlp_pre_norm_attr = "ffn_norm"
    _checkpoint_residual = False
    _checkpoint_layer_output = False


@register_module(TaskType.BASE_MODULE, config=InternLM2Config, model_type="internlm2")
class InternLM2Model(BaseDecoderModel):
    """InternLM2 decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = InternLM2Block
    _embed_attr = "tok_embeddings"
    _checkpoint_embeddings = False
    _checkpoint_model_output = False


@register_module(TaskType.CAUSAL_LM, config=InternLM2Config, model_type="internlm2")
class InternLM2ForCausalLM(BaseCausalLMModule[InternLM2Model, InternLM2Config]):
    """InternLM2 backbone + ``output`` LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "internlm2"
    _config_class = InternLM2Config
    _base_model_class = InternLM2Model
    _lm_head_name = "output"
    _lm_head_class = RowParallelLinear


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=InternLM2Config, model_type="internlm2")
class InternLM2ForSequenceClassification(BaseSequenceClassificationModule[InternLM2Model, InternLM2Config]):
    """InternLM2 backbone + linear sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "internlm2"
    _config_class = InternLM2Config
    _base_model_class = InternLM2Model
