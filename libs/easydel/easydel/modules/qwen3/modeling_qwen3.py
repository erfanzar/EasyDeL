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

"""Qwen3 model implementation for EasyDeL.

Implements Alibaba's Qwen3 dense decoder-only language model with pre-norm
RMSNorm, SwiGLU MLP, GQA with per-head Q/K RMSNorm, RoPE, and per-layer
full/sliding-window attention configured via ``layer_types``.

Exposes :class:`Qwen3Model`, :class:`Qwen3ForCausalLM`,
:class:`Qwen3ForSequenceClassification`, and :class:`Qwen3ForEmbedding`.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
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

from .qwen3_configuration import Qwen3Config


class Qwen3MLP(GatedMLP):
    """SwiGLU feed-forward block for Qwen3 models."""


class Qwen3Attention(UnifiedAttention):
    """Multi-head attention layer with RoPE, sliding window, and Q/K RMSNorm for Qwen3."""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3 attention layer with GQA and Q/K normalization."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            attention_type="standard",
            causal=True,
            sliding_window=(
                config.sliding_window
                if config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
            use_qk_norm=True,
            layer_idx=layer_idx,
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply per-head Q/K RMSNorm before RoPE."""
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states


class Qwen3DecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for Qwen3 models."""

    _attn_class = Qwen3Attention
    _mlp_class = Qwen3MLP


@register_module(TaskType.BASE_MODULE, config=Qwen3Config, model_type="qwen3")
class Qwen3Model(BaseDecoderModel):
    """Qwen3 transformer decoder backbone."""

    _layer_class = Qwen3DecoderLayer


@register_module(TaskType.CAUSAL_LM, config=Qwen3Config, model_type="qwen3")
class Qwen3ForCausalLM(BaseCausalLMModule[Qwen3Model, Qwen3Config]):  # type: ignore
    """Qwen3 model with a language modeling head for causal language modeling tasks."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen3"
    _config_class = Qwen3Config
    _base_model_class = Qwen3Model


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Qwen3Config, model_type="qwen3")
class Qwen3ForSequenceClassification(BaseSequenceClassificationModule[Qwen3Model, Qwen3Config]):  # type: ignore
    """Qwen3 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "qwen3"
    _config_class = Qwen3Config
    _base_model_class = Qwen3Model


@register_module(TaskType.EMBEDDING, config=Qwen3Config, model_type="qwen3")
class Qwen3ForEmbedding(BaseEmbeddingModule[Qwen3Model, Qwen3Config]):  # type: ignore
    """Qwen3 model for dense text embedding tasks."""

    _task_type = TaskType.EMBEDDING
    _model_type = "qwen3"
    _config_class = Qwen3Config
    _base_model_class = Qwen3Model
