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

"""SmolLM3 model implementation in EasyDeL.

SmolLM3 is a pre-norm GQA transformer decoder featuring conditional RoPE (NoPE)
and optional per-layer sliding-window attention.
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

from .smollm3_configuration import SmolLM3Config


class SmolLM3Attention(UnifiedAttention):
    """SmolLM3 attention with conditional RoPE (NoPE) and optional sliding window."""

    def __init__(
        self,
        config: SmolLM3Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SmolLM3 attention layer with conditional RoPE support."""
        self.layer_idx = layer_idx
        self.use_rope = bool(config.no_rope_layers[layer_idx])
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"

        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=False,
            use_gqa=True,
        )

    def _create_rotary(self, config: SmolLM3Config, dtype: jnp.dtype):
        """Return an identity rotary hook for NoPE layers, else standard RoPE."""
        if not self.use_rope:
            return lambda query, key, positions=None, frequencies=None: (query, key)
        return super()._create_rotary(config, dtype)


class SmolLM3MLP(GatedMLP):
    """SwiGLU feed-forward block for SmolLM3 models."""

    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32
    _default_precision = jax.lax.Precision.DEFAULT


class SmolLM3DecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for SmolLM3 models."""

    _attn_class = SmolLM3Attention
    _mlp_class = SmolLM3MLP
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32
    _default_precision = jax.lax.Precision.DEFAULT

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del layer_idx, dtype, param_dtype, precision, rngs
        self.hidden_size = config.hidden_size


@register_module(
    TaskType.BASE_MODULE,
    config=SmolLM3Config,
    model_type="smollm3",
    embedding_layer_names=["embed_tokens"],
)
class SmolLM3Model(BaseDecoderModel):
    """SmolLM3 transformer decoder backbone."""

    _layer_class = SmolLM3DecoderLayer
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32
    _default_precision = jax.lax.Precision.DEFAULT


@register_module(TaskType.CAUSAL_LM, config=SmolLM3Config, model_type="smollm3")
class SmolLM3ForCausalLM(BaseCausalLMModule[SmolLM3Model, SmolLM3Config]):  # type: ignore
    """SmolLM3 model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "smollm3"
    _config_class = SmolLM3Config
    _base_model_class = SmolLM3Model
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=SmolLM3Config, model_type="smollm3")
class SmolLM3ForSequenceClassification(BaseSequenceClassificationModule[SmolLM3Model, SmolLM3Config]):  # type: ignore
    """SmolLM3 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "smollm3"
    _config_class = SmolLM3Config
    _base_model_class = SmolLM3Model
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32
