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

"""Mistral transformer implementation.

Implements the Mistral decoder family - a LLaMA-like architecture with optional
sliding-window attention, grouped-query attention, RMSNorm, RoPE, and a SwiGLU
MLP. Sliding-window vs full-attention is selected per layer through the
``layer_types`` configuration.

Exports:
    - ``MistralMLP``: SwiGLU feed-forward block.
    - ``MistralAttention``: standard / sliding-window attention.
    - ``MistralDecoderLayer``: a single transformer block.
    - ``MistralModel``: base transformer trunk.
    - ``MistralForCausalLM``: causal LM head wrapper.
    - ``MistralForSequenceClassification``: classification head wrapper.
"""

import jax
import spectrax as spx
from jax import numpy as jnp

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .mistral_configuration import MistralConfig


class MistralMLP(GatedMLP):
    """Standard SwiGLU FFN for Mistral decoder layers."""


class MistralAttention(UnifiedAttention):
    """Mistral attention: GQA + RoPE + per-layer sliding-window causal mask."""

    def __init__(
        self,
        config: MistralConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Mistral attention layer with sliding window and GQA support."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None,
        )


class MistralDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder block with sliding-window attention and SwiGLU FFN."""

    _attn_class = MistralAttention
    _mlp_class = MistralMLP
    _apply_output_sharding = False


@register_module(TaskType.BASE_MODULE, config=MistralConfig, model_type="mistral")
class MistralModel(BaseDecoderModel):
    """Mistral base trunk: token embeddings + sliding-window decoder stack + final RMSNorm."""

    _layer_class = MistralDecoderLayer
    _stack_layers_when_scanned = True


@register_module(TaskType.CAUSAL_LM, config=MistralConfig, model_type="mistral")
class MistralForCausalLM(BaseCausalLMModule[MistralModel, MistralConfig]):  # type: ignore
    """Mistral model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mistral"
    _config_class = MistralConfig
    _base_model_class = MistralModel


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=MistralConfig, model_type="mistral")
class MistralForSequenceClassification(BaseSequenceClassificationModule[MistralModel, MistralConfig]):  # type: ignore
    """Mistral model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "mistral"
    _config_class = MistralConfig
    _base_model_class = MistralModel
