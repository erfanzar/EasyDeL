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

"""GLM (General Language Model) architecture implementation in EasyDeL.

Provides the pre-norm GLM decoder stack with GPT-J interleaved partial RoPE,
biasless attention output projection, and pre-fused ``gate_up_proj`` MLP.
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers import RowParallelLinear
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .glm_configuration import GlmConfig


class GlmMLP(GatedMLP):
    """Gated MLP with a pre-fused ``[gate; up]`` first projection (HF GLM layout)."""

    _source_is_fused = True
    _include_bias_in_reform = False


class GlmAttention(UnifiedAttention):
    """Causal GQA attention with partial GPT-J RoPE and biasless output projection."""

    def __init__(
        self,
        config: GlmConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        use_qk_norm: bool = False,
    ):
        """Initialize GLM attention layer."""
        self.layer_idx = layer_idx
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            use_qk_norm=use_qk_norm,
        )

    def _create_rotary(self, config: GlmConfig, dtype: jnp.dtype):
        """Create GLM rotary embedding with GPT-J interleaved pairing."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=getattr(config, "rope_theta", 10000.0),
            is_neox_style=False,
        )

    def _create_o_proj(
        self,
        config: GlmConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> RowParallelLinear:
        """GLM output projection has no bias (unlike Q/K/V projections)."""
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
        )


class GlmDecoderLayer(TransformerDecoderLayer):
    """Pre-norm causal decoder block for GLM."""

    _attn_class = GlmAttention
    _mlp_class = GlmMLP


@register_module(TaskType.BASE_MODULE, config=GlmConfig, model_type="glm")
class GlmModel(BaseDecoderModel):
    """GLM transformer decoder backbone."""

    _layer_class = GlmDecoderLayer
    _stack_layers_when_scanned = True


@register_module(TaskType.CAUSAL_LM, config=GlmConfig, model_type="glm")
class GlmForCausalLM(BaseCausalLMModule[GlmModel, GlmConfig]):  # type: ignore
    """GLM model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm"
    _config_class = GlmConfig
    _base_model_class = GlmModel


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=GlmConfig, model_type="glm")
class GlmForSequenceClassification(BaseSequenceClassificationModule[GlmModel, GlmConfig]):  # type: ignore
    """GLM model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "glm"
    _config_class = GlmConfig
    _base_model_class = GlmModel
