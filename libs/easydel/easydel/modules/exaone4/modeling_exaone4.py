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

"""Exaone4 model implementation in EasyDeL.

Implements LG AI Research's EXAONE 4.0 architecture featuring hybrid sliding-window
attention, NoPE (No Position Embedding) on global attention layers when hybrid,
per-head Q/K RMSNorm, and post-sublayer RMSNorm residual blocks.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import RMSNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .exaone4_configuration import Exaone4Config


class Exaone4MLP(GatedMLP):
    """Bias-free SwiGLU feed-forward block for Exaone4 models."""

    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32


class Exaone4Attention(UnifiedAttention):
    """Exaone4 attention with conditional RoPE (NoPE) and per-head Q/K RMSNorm."""

    def __init__(
        self,
        config: Exaone4Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Exaone4 attention layer."""
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=True,
        )

    def _create_rotary(self, config: Exaone4Config, dtype: jnp.dtype):
        """Skip RoPE on global layers of hybrid models (NoPE); apply RoPE otherwise."""
        if not self.is_sliding and getattr(config, "sliding_window", None) is not None:
            return lambda query, key, positions=None, frequencies=None: (query, key)
        return super()._create_rotary(config, dtype)

    def _create_q_norm(self, config: Exaone4Config, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        del dtype
        return RMSNorm(
            dim=config.head_dim, eps=config.rms_norm_eps, dtype=param_dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _create_k_norm(self, config: Exaone4Config, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        del dtype
        return RMSNorm(
            dim=config.head_dim, eps=config.rms_norm_eps, dtype=param_dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply per-head Q/K RMSNorm."""
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states


class Exaone4DecoderLayer(TransformerDecoderLayer):
    """Post-sublayer RMSNorm decoder block for Exaone4 models."""

    _norm_topology = "post"
    _attn_class = Exaone4Attention
    _mlp_class = Exaone4MLP
    _attn_pre_norm_attr = None
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = None
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del dtype, param_dtype, precision, rngs
        self.is_full_attention = config.is_full_attention_layer(layer_idx)


@register_module(TaskType.BASE_MODULE, config=Exaone4Config, model_type="exaone4")
class Exaone4Model(BaseDecoderModel):
    """Exaone4 transformer decoder backbone."""

    _layer_class = Exaone4DecoderLayer
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32


@register_module(TaskType.CAUSAL_LM, config=Exaone4Config, model_type="exaone4")
class Exaone4ForCausalLM(BaseCausalLMModule[Exaone4Model, Exaone4Config]):  # type: ignore
    """Exaone4 model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "exaone4"
    _config_class = Exaone4Config
    _base_model_class = Exaone4Model
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Exaone4Config, model_type="exaone4")
class Exaone4ForSequenceClassification(BaseSequenceClassificationModule[Exaone4Model, Exaone4Config]):  # type: ignore
    """Exaone4 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "exaone4"
    _config_class = Exaone4Config
    _base_model_class = Exaone4Model
    _default_dtype = jnp.float32
    _default_param_dtype = jnp.float32
