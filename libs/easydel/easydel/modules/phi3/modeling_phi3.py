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

"""Phi-3 model implementation for EasyDeL."""

import functools
from typing import ClassVar

import jax
import spectrax as spx
from jax import numpy as jnp

from easydel.infra.factory import TaskType, register_module
from easydel.layers import ColumnParallelLinear, dense_qkv_layout
from easydel.layers import RMSNorm as RMSNorm
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .phi3_configuration import Phi3Config


class Phi3MLP(GatedMLP):
    """Pre-fused ``gate_up_proj`` SwiGLU feed-forward block for Phi-3."""

    _source_is_fused = True
    _include_bias_in_reform = False


class Phi3Attention(UnifiedAttention):
    """Causal GQA attention with pre-fused ``qkv_proj`` and optional sliding window."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "output_projection": "o_proj",
        "query_key_value_projection": "qkv_proj",
    }

    def __init__(
        self,
        config: Phi3Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Phi-3 attention with fused QKV projection and sliding window."""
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

    def define_network(
        self,
        config: Phi3Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ):
        """Create pre-fused ``qkv_proj`` matching HF Phi-3 checkpoints."""
        q_size = config.num_attention_heads * self.head_dim
        kv_size = config.num_key_value_heads * self.head_dim

        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            (q_size, kv_size, kv_size),
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=dense_qkv_layout(q_size, kv_size, source_is_fused=True),
        )
        self.o_proj = self._create_o_proj(config, dtype, param_dtype, precision, rngs)
        self.attention_performer = self._create_attention_performer(config, rngs)
        self.rotary = self._create_rotary(config, dtype)

    def _create_rotary(self, config: Phi3Config, dtype: jnp.dtype):
        """Create NeoX-style rotary position embedding for Phi-3."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            base=config.rope_theta,
            is_neox_style=True,
        )


class Phi3DecoderLayer(TransformerDecoderLayer):
    """Single Phi-3 pre-norm RMSNorm decoder layer with attention/MLP residual dropouts."""

    _attn_class = Phi3Attention
    _mlp_class = Phi3MLP
    _mlp_takes_layer_idx = True
    _attn_resid_dropout_attr = "resid_attn_dropout"
    _mlp_resid_dropout_attr = "resid_mlp_dropout"
    _resid_dropout_rate_attr = "resid_pdrop"
    _apply_norm_sharding = True


@register_module(TaskType.BASE_MODULE, config=Phi3Config, model_type="phi3")
class Phi3Model(BaseDecoderModel):
    """Phi-3 decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = Phi3DecoderLayer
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
        """Compute rotary position embedding frequencies."""
        return self.config.get_basic_frequencies(head_size=self.config.head_dim, base=self.config.rope_theta)


@register_module(TaskType.CAUSAL_LM, config=Phi3Config, model_type="phi3")
class Phi3ForCausalLM(BaseCausalLMModule[Phi3Model, Phi3Config]):
    """Phi-3 backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "phi3"
    _config_class = Phi3Config
    _base_model_class = Phi3Model
