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

"""OLMo-3 decoder model implementation in EasyDeL.

Extends OLMo-2 with hybrid sliding-window / full attention and per-attention-type
RoPE frequency tables.
"""

from functools import cached_property

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.modules._base import BaseCausalLMModule, BaseSequenceClassificationModule
from easydel.modules.olmo2.modeling_olmo2 import Olmo2Attention, Olmo2DecoderLayer, Olmo2MLP, Olmo2Model

from .olmo3_configuration import Olmo3Config


class Olmo3MLP(Olmo2MLP):
    """Bias-free SwiGLU feed-forward block for OLMo-3 decoder layers."""


class Olmo3Attention(Olmo2Attention):
    """OLMo-3 attention with flattened Q/K RMSNorm and per-layer sliding/full RoPE."""

    def __init__(
        self,
        config: Olmo3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize OLMo-3 attention with per-layer attention type and sliding window."""
        self.attention_type_name = config.layer_types[layer_idx]
        sliding_window = config.sliding_window if self.attention_type_name == "sliding_attention" else None
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            sliding_window=sliding_window,
        )

    def _create_rotary(self, config: Olmo3Config, dtype: jnp.dtype):
        """Build RoPE using this layer's local or global parameters."""
        return super()._create_rotary(config.get_layer_rope_config(self.attention_type_name), dtype)


class Olmo3DecoderLayer(Olmo2DecoderLayer):
    """Post-sublayer RMSNorm decoder block for OLMo-3 with per-layer RoPE selection."""

    _attn_class = Olmo3Attention
    _mlp_class = Olmo3MLP

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del dtype, param_dtype, precision, rngs
        self.is_full_attention = config.is_full_attention_layer(layer_idx)

    def _resolve_frequencies(self, frequencies, default_frequencies=None):
        del default_frequencies
        if isinstance(frequencies, dict):
            return frequencies[self.self_attn.attention_type_name]
        return frequencies


@register_module(TaskType.BASE_MODULE, config=Olmo3Config, model_type="olmo3")
class Olmo3Model(Olmo2Model):
    """OLMo-3 transformer decoder backbone with per-attention-type RoPE caches."""

    _layer_class = Olmo3DecoderLayer

    @cached_property
    def frequencies(self):
        """Cache frequency tables separately for each configured attention type."""
        return {
            layer_type: self.config.get_layer_rope_config(layer_type).get_basic_frequencies()
            for layer_type in dict.fromkeys(self.config.layer_types)
        }


@register_module(TaskType.CAUSAL_LM, config=Olmo3Config, model_type="olmo3")
class Olmo3ForCausalLM(BaseCausalLMModule[Olmo3Model, Olmo3Config]):  # type: ignore
    """OLMo-3 model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "olmo3"
    _config_class = Olmo3Config
    _base_model_class = Olmo3Model


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Olmo3Config, model_type="olmo3")
class Olmo3ForSequenceClassification(BaseSequenceClassificationModule[Olmo3Model, Olmo3Config]):  # type: ignore
    """OLMo-3 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "olmo3"
    _config_class = Olmo3Config
    _base_model_class = Olmo3Model
    _ignore_apply_lm_head = True
