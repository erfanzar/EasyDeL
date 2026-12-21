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

"""OLMo (Open Language Model) implementation.

Implements AI2's OLMo decoder family - a LLaMA-like architecture with
non-parametric LayerNorm (no learnable affine), SwiGLU MLPs, RoPE, optional
grouped-query attention, and optional QKV clipping (``clip_qkv``).

Exports:
    - ``OlmoMLP``: SwiGLU feed-forward block.
    - ``OlmoAttention``: standard attention with optional QKV clipping.
    - ``OlmoDecoderLayer``: a single transformer block.
    - ``OlmoModel``: base transformer trunk.
    - ``OlmoForCausalLM``: causal LM head wrapper.
    - ``OlmoForSequenceClassification``: classification head wrapper.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .olmo_configuration import OlmoConfig


class OlmoMLP(GatedMLP):
    """SwiGLU FFN for OLMo decoder layers."""


class OlmoAttention(UnifiedAttention):
    """OLMo attention: standard MHA/GQA + RoPE + optional symmetric QKV clipping."""

    def __init__(
        self,
        config: OlmoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize OLMo attention layer with optional QKV clipping."""
        self.clip_qkv = getattr(config, "clip_qkv", None)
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

    def _preprocess_qkv(
        self,
        query_states: jnp.ndarray,
        key_states: jnp.ndarray,
        value_states: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Clamp Q/K/V projections to ``[-clip_qkv, clip_qkv]`` when configured."""
        query_states, key_states, value_states = super()._preprocess_qkv(query_states, key_states, value_states)
        if self.clip_qkv is not None:
            clip_val = self.clip_qkv
            query_states = jnp.clip(query_states, -clip_val, clip_val)
            key_states = jnp.clip(key_states, -clip_val, clip_val)
            value_states = jnp.clip(value_states, -clip_val, clip_val)
        return query_states, key_states, value_states


class OlmoDecoderLayer(TransformerDecoderLayer):
    """Pre-norm OLMo decoder block with non-parametric LayerNorm."""

    _attn_class = OlmoAttention
    _mlp_class = OlmoMLP
    _mlp_takes_layer_idx = True
    _norm_class = LayerNorm
    _norm_eps_attr = ""
    _apply_output_sharding = False

    def _norm_kwargs(self, config, role):
        del config, role
        return {"use_bias": False, "use_scale": False}


@register_module(TaskType.BASE_MODULE, config=OlmoConfig, model_type="olmo")
class OlmoModel(BaseDecoderModel):
    """OLMo-1 base trunk with non-parametric final LayerNorm."""

    _layer_class = OlmoDecoderLayer
    _norm_class = LayerNorm
    _norm_eps_attr = ""
    _stack_layers_when_scanned = True

    def _norm_kwargs(self, config):
        del config
        return {"use_bias": False, "use_scale": False}


@register_module(TaskType.CAUSAL_LM, config=OlmoConfig, model_type="olmo")
class OlmoForCausalLM(BaseCausalLMModule[OlmoModel, OlmoConfig]):  # type: ignore
    """OLMo model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "olmo"
    _config_class = OlmoConfig
    _base_model_class = OlmoModel


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=OlmoConfig, model_type="olmo")
class OlmoForSequenceClassification(BaseSequenceClassificationModule[OlmoModel, OlmoConfig]):  # type: ignore
    """OLMo model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "olmo"
    _config_class = OlmoConfig
    _base_model_class = OlmoModel
