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

"""Spectrax implementation of Google's Gemma 1 decoder-only language model.

Gemma 1 is a pre-norm decoder transformer with GeGLU MLP, ``(1 + w)`` RMSNorm,
full-head-dim RoPE, and ``sqrt(hidden_size)``-scaled token embeddings.

Exports:
    - :class:`GemmaRMSNorm`: Unit-offset RMSNorm with float32 scale accumulation.
    - :class:`GemmaAttention`: Causal MHA/GQA with full-head RoPE.
    - :class:`GemmaMLP`: GeGLU feed-forward block.
    - :class:`GemmaDecoderLayer`: Pre-norm decoder layer.
    - :class:`GemmaModel`: Bare backbone returning hidden states.
    - :class:`GemmaForCausalLM`: Causal LM head wrapper.
    - :class:`GemmaForSequenceClassification`: Pooled sequence classifier.
"""

import warnings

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

from .gemma_configuration import GemmaConfig


class GemmaRMSNorm(RMSNorm):
    """Gemma RMSNorm (HF ``GemmaRMSNorm``): ``(1 + w)`` scale, float32 stats/scale, one cast."""

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(self, config: GemmaConfig, dtype: jnp.dtype = jnp.float32, param_dtype: jnp.dtype | None = None):
        super().__init__(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=dtype if param_dtype is None else param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=dtype,
        )


class GemmaAttention(UnifiedAttention):
    """Causal multi-head / grouped-query attention block for Gemma."""

    def __init__(
        self,
        config: GemmaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Gemma attention layer."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
        )

    def _create_rotary(self, config: GemmaConfig, dtype: jnp.dtype):
        """Build full-head-dim RoPE using ``config.rope_theta``."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=config.rope_theta,
        )


class GemmaMLP(GatedMLP):
    """Gated MLP (GeGLU) feedforward network for Gemma models."""

    def __init__(
        self,
        config: GemmaConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Construct the gated projections and resolve Gemma's approximate GeLU activation."""
        inner_dim = config.intermediate_size if config.intermediate_size is not None else 4 * config.hidden_size
        if config.hidden_activation is None:
            warnings.warn(
                "Gemma's activation function should be approximate GeLU and not exact GeLU. "
                "Changing the activation function to `gelu_pytorch_tanh`."
                f"if you want to use the legacy `{config.hidden_act}`, "
                f"edit the `model.config` to set `hidden_activation={config.hidden_act}` ",
                stacklevel=1,
            )
            hidden_activation = "gelu_pytorch_tanh"
        else:
            hidden_activation = config.hidden_activation

        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=inner_dim,
            hidden_act=hidden_activation,
            layer_idx=layer_idx,
        )


class GemmaDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder block for Gemma models."""

    _attn_class = GemmaAttention
    _mlp_class = GemmaMLP
    _mlp_takes_layer_idx = True
    _norm_class = GemmaRMSNorm
    _apply_norm_sharding = True
    _apply_mid_sharding = True


@register_module(TaskType.BASE_MODULE, config=GemmaConfig, model_type="gemma")
class GemmaModel(BaseDecoderModel):
    """Gemma 1 decoder backbone with ``sqrt(hidden_size)``-scaled embeddings."""

    _layer_class = GemmaDecoderLayer
    _norm_class = GemmaRMSNorm
    _use_tied_embedding_sharding_layout = True
    _stack_layers_when_scanned = True

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        del input_ids, inputs_embeds_provided, position_ids, mask_info
        return hidden_states * (self.config.hidden_size**0.5)


@register_module(TaskType.CAUSAL_LM, config=GemmaConfig, model_type="gemma")
class GemmaForCausalLM(BaseCausalLMModule[GemmaModel, GemmaConfig]):  # type: ignore
    """Gemma model with a language modeling head for causal language modeling tasks."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma"
    _config_class = GemmaConfig
    _base_model_class = GemmaModel
    _ce_only_forward = True


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=GemmaConfig, model_type="gemma")
class GemmaForSequenceClassification(BaseSequenceClassificationModule[GemmaModel, GemmaConfig]):  # type: ignore
    """Gemma model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "gemma"
    _config_class = GemmaConfig
    _base_model_class = GemmaModel
