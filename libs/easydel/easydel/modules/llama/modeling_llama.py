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

"""Spectrax implementation of Meta's Llama family decoder language model.

Provides the canonical Llama-1/Llama-2/Llama-3 decoder-only transformer with
grouped-query attention (GQA), rotary positional embeddings (configurable
``rope_theta`` plus optional NTK / linear / dynamic scaling), RMSNorm
pre-normalisation, and a SiLU-gated SwiGLU MLP.

Module exports:
    - :class:`LlamaAttention`: GQA self-attention with RoPE.
    - :class:`LlamaMLP`: SwiGLU feed-forward block.
    - :class:`LlamaDecoderLayer`: Pre-norm decoder layer.
    - :class:`LlamaModel`: Bare backbone returning hidden states.
    - :class:`LlamaForCausalLM`: Decoder LM with optional tied LM head.
    - :class:`LlamaForSequenceClassification`: Pooled classification head.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .llama_configuration import LlamaConfig


class LlamaMLP(GatedMLP):
    """SwiGLU feed-forward block for Llama models."""

    _use_bias_attr = "mlp_bias"
    _dropout_rate_attr = "resid_pdrop"


class LlamaAttention(UnifiedAttention):
    """Multi-head attention layer with RoPE embeddings for Llama models."""

    def __init__(
        self,
        config: LlamaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Llama attention layer with grouped-query attention support."""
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


class LlamaDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for Llama models."""

    _attn_class = LlamaAttention
    _mlp_class = LlamaMLP


@register_module(TaskType.BASE_MODULE, config=LlamaConfig, model_type="llama")
class LlamaModel(BaseDecoderModel):
    """Llama transformer decoder backbone."""

    _layer_class = LlamaDecoderLayer
    _embed_dropout_attr = "dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _stack_layers_when_scanned = True


@register_module(TaskType.CAUSAL_LM, config=LlamaConfig, model_type="llama")
class LlamaForCausalLM(BaseCausalLMModule[LlamaModel, LlamaConfig]):  # type: ignore
    """Llama model with a language modeling head for causal language modeling tasks."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "llama"
    _config_class = LlamaConfig
    _base_model_class = LlamaModel


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=LlamaConfig, model_type="llama")
class LlamaForSequenceClassification(BaseSequenceClassificationModule[LlamaModel, LlamaConfig]):  # type: ignore
    """Llama model for sequence classification tasks."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "llama"
    _config_class = LlamaConfig
    _base_model_class = LlamaModel
