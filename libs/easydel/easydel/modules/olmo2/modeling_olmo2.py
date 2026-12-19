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

"""OLMo-2 decoder model implementation in EasyDeL.

Implements AI2's OLMo-2 architecture featuring flattened Q/K RMSNorm and
post-sublayer RMSNorm residual blocks (``x + post_norm(sublayer(x))``).
"""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import FlattenedQKNormMixin, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .olmo2_configuration import Olmo2Config


class Olmo2MLP(GatedMLP):
    """Bias-free SwiGLU feed-forward block for OLMo-2 decoder layers."""


class Olmo2Attention(FlattenedQKNormMixin, UnifiedAttention):
    """Multi-head / GQA attention with flattened Q/K RMSNorm for OLMo-2."""

    def __init__(
        self,
        config: Olmo2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        sliding_window: int | None = None,
    ):
        """Initialize OLMo-2 attention layer with Q/K normalization."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=sliding_window,
            use_qk_norm=True,
        )


class Olmo2DecoderLayer(TransformerDecoderLayer):
    """Post-sublayer RMSNorm decoder block for OLMo-2 models."""

    _norm_topology = "post"
    _attn_class = Olmo2Attention
    _mlp_class = Olmo2MLP
    _attn_pre_norm_attr = None
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = None
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _apply_mid_sharding = True


@register_module(TaskType.BASE_MODULE, config=Olmo2Config, model_type="olmo2")
class Olmo2Model(BaseDecoderModel):
    """OLMo-2 transformer decoder backbone."""

    _layer_class = Olmo2DecoderLayer


@register_module(TaskType.CAUSAL_LM, config=Olmo2Config, model_type="olmo2")
class Olmo2ForCausalLM(BaseCausalLMModule[Olmo2Model, Olmo2Config]):  # type: ignore
    """OLMo-2 model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "olmo2"
    _config_class = Olmo2Config
    _base_model_class = Olmo2Model


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Olmo2Config, model_type="olmo2")
class Olmo2ForSequenceClassification(BaseSequenceClassificationModule[Olmo2Model, Olmo2Config]):  # type: ignore
    """OLMo-2 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "olmo2"
    _config_class = Olmo2Config
    _base_model_class = Olmo2Model
    _ignore_apply_lm_head = True
