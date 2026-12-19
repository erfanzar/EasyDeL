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

"""Phi model implementation for EasyDeL."""

import copy
import functools
from typing import ClassVar

import jax
import spectrax as spx
from jax import numpy as jnp

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .phi_configuration import PhiConfig


class PhiMLP(UngatedMLP):
    """Two-layer feed-forward block for Phi models (``fc1`` -> ``act`` -> ``fc2``)."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _use_bias = True
    _act_attr_name = "act"
    _checkpoint_names = (None, "mlp_gate", "mlp_down", "mlp_output")


class PhiAttention(UnifiedAttention):
    """Causal multi-head attention with partial RoPE and optional per-head Q/K LayerNorm."""

    norms_mapping: ClassVar[dict[str, str]] = {
        "query_normalization": "q_layernorm",
        "key_normalization": "k_layernorm",
    }
    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "dense",
        "query_key_value_projection": "qkv_proj",
    }

    def __init__(
        self,
        config: PhiConfig,
        layer_idx: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Phi attention with partial RoPE and optional Q/K LayerNorm."""
        self.qk_layernorm = config.qk_layernorm
        attention_config = copy.copy(config)
        attention_config.attention_bias = True
        # The decoder owns residual dropout for both parallel branches.
        attention_config.resid_pdrop = 0.0
        super().__init__(
            attention_config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx if layer_idx is not None else -1,
            attention_type="standard",
            causal=True,
            use_qk_norm=config.qk_layernorm,
        )
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.partial_rotary_factor = config.partial_rotary_factor
        self.is_causal = True

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Create per-head query LayerNorm with bias matching HF Phi."""
        return LayerNorm(
            self.head_dim,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=True,
            rngs=rngs,
        )

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Create per-head key LayerNorm with bias matching HF Phi."""
        return LayerNorm(
            self.head_dim,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=True,
            rngs=rngs,
        )

    def _create_rotary(self, config, dtype):
        """Create partial rotary position embedding module."""
        return config.get_basic_rope(dtype, head_size=self.head_dim, rotary_dim=self.head_dim)

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply optional per-head Q/K LayerNorm before RoPE."""
        if self.use_qk_norm:
            return self.query_normalization(query_states), self.key_normalization(key_states), value_states
        return query_states, key_states, value_states


class PhiDecoderLayer(TransformerDecoderLayer):
    """Single Phi decoder layer with parallel attention/MLP residuals and LayerNorm."""

    _norm_topology = "parallel"
    _attn_class = PhiAttention
    _mlp_class = PhiMLP
    _mlp_takes_layer_idx = True
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _attn_pre_norm_attr = "input_layernorm"
    _mlp_pre_norm_attr = None
    _resid_dropout_attr = "resid_dropout"
    _resid_dropout_rate_attr = "resid_pdrop"
    _apply_norm_sharding = True


@register_module(TaskType.BASE_MODULE, config=PhiConfig, model_type="phi")
class PhiModel(BaseDecoderModel):
    """Phi decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = PhiDecoderLayer
    _norm_attr = "final_layernorm"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _embed_dropout_attr = "embed_dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _stack_layers_when_scanned = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Store padding and vocabulary metadata."""
        del dtype, param_dtype, precision, rngs
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

    @functools.cached_property
    def frequencies(self):
        """Compute rotary position embedding frequencies for partial RoPE."""
        return self.config.get_basic_frequencies(head_size=self.config.head_dim, rotary_dim=self.config.head_dim)


@register_module(TaskType.CAUSAL_LM, config=PhiConfig, model_type="phi")
class PhiForCausalLM(BaseCausalLMModule[PhiModel, PhiConfig]):
    """Phi backbone + biased LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "phi"
    _config_class = PhiConfig
    _base_model_class = PhiModel
    _lm_head_bias = True
