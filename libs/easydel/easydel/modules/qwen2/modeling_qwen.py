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

"""Qwen2 model implementation for EasyDeL.

Implements Alibaba's Qwen2 dense decoder-only architecture with pre-norm RMSNorm,
SwiGLU MLP, GQA with biased QKV and bias-free output projection, full RoPE, and
optional per-layer sliding-window attention via ``layer_types``.

Exposes :class:`Qwen2Model`, :class:`Qwen2ForCausalLM`,
:class:`Qwen2ForSequenceClassification`, and :class:`Qwen2ForEmbedding`.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers import ColumnParallelLinear, RowParallelLinear, dense_qkv_layout
from easydel.layers import RMSNorm as RMSNorm
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseEmbeddingModule,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .qwen_configuration import Qwen2Config


class Qwen2MLP(GatedMLP):
    """SwiGLU feed-forward block for Qwen2 models."""

    _dropout_rate_attr = "resid_pdrop"


class Qwen2Attention(UnifiedAttention):
    """Multi-head attention layer with RoPE, sliding window, and QKV-only bias for Qwen2."""

    def __init__(
        self,
        config: Qwen2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Qwen2 attention layer with GQA and optional sliding window."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            attention_type="standard",
            causal=True,
            layer_idx=layer_idx,
            sliding_window=(
                config.sliding_window
                if config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
        )

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        """Build fused QKV projection with Qwen2's configured Q/K/V bias."""
        qkv_layout = dense_qkv_layout(
            config.num_attention_heads * self.head_dim,
            config.num_key_value_heads * self.head_dim,
        )
        return ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            rngs=rngs,
            use_bias=bool(getattr(config, "attention_bias", True)),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=qkv_layout,
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        """Build bias-free output projection."""
        return RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )

    def _create_rotary(self, config: Qwen2Config, dtype: jnp.dtype):
        """Create full-dimension RoPE for Qwen2 attention."""
        head_size = config.hidden_size // config.num_attention_heads
        return config.get_basic_rope(
            head_size=head_size,
            rotary_dim=head_size,
            base=config.rope_theta,
            dtype=dtype,
        )


class Qwen2DecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for Qwen2 models."""

    _attn_class = Qwen2Attention
    _mlp_class = Qwen2MLP


@register_module(TaskType.BASE_MODULE, config=Qwen2Config, model_type="qwen2")
class Qwen2Model(BaseDecoderModel):
    """Qwen2 transformer decoder backbone."""

    _layer_class = Qwen2DecoderLayer
    _embed_dropout_attr = "dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _stack_layers_when_scanned = True


@register_module(TaskType.CAUSAL_LM, config=Qwen2Config, model_type="qwen2")
class Qwen2ForCausalLM(BaseCausalLMModule[Qwen2Model, Qwen2Config]):  # type: ignore
    """Qwen2 model with a language modeling head for causal language modeling tasks."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen2"
    _config_class = Qwen2Config
    _base_model_class = Qwen2Model


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Qwen2Config, model_type="qwen2")
class Qwen2ForSequenceClassification(BaseSequenceClassificationModule[Qwen2Model, Qwen2Config]):  # type: ignore
    """Qwen2 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "qwen2"
    _config_class = Qwen2Config
    _base_model_class = Qwen2Model


@register_module(TaskType.EMBEDDING, config=Qwen2Config, model_type="qwen2")
class Qwen2ForEmbedding(BaseEmbeddingModule[Qwen2Model, Qwen2Config]):  # type: ignore
    """Qwen2 model for dense text embedding tasks."""

    _task_type = TaskType.EMBEDDING
    _model_type = "qwen2"
    _config_class = Qwen2Config
    _base_model_class = Qwen2Model
