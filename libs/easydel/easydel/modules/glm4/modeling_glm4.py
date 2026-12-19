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

"""GLM-4 model implementation in EasyDeL.

Extends the GLM decoder stack with 4-norm sandwich decoder layers
(``input_layernorm``, ``post_self_attn_layernorm``, ``post_attention_layernorm``,
and ``post_mlp_layernorm``).
"""

from easydel.infra.factory import TaskType, register_module
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)
from easydel.modules.glm.modeling_glm import GlmAttention, GlmMLP, GlmModel

from .glm4_configuration import Glm4Config


class Glm4MLP(GlmMLP):
    """Gated MLP with pre-fused ``[gate; up]`` projection (GLM-4 layout)."""


class Glm4Attention(GlmAttention):
    """Causal GQA attention with partial GPT-J RoPE and biasless output projection (GLM-4)."""


class Glm4DecoderLayer(TransformerDecoderLayer):
    """Four-norm sandwich decoder block for GLM-4."""

    _norm_topology = "sandwich_4norm"
    _attn_class = Glm4Attention
    _mlp_class = Glm4MLP
    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_self_attn_layernorm"
    _mlp_pre_norm_attr = "post_attention_layernorm"
    _mlp_post_norm_attr = "post_mlp_layernorm"


@register_module(TaskType.BASE_MODULE, config=Glm4Config, model_type="glm4")
class Glm4Model(GlmModel):
    """GLM-4 transformer decoder backbone."""

    _layer_class = Glm4DecoderLayer


@register_module(TaskType.CAUSAL_LM, config=Glm4Config, model_type="glm4")
class Glm4ForCausalLM(BaseCausalLMModule[Glm4Model, Glm4Config]):  # type: ignore
    """GLM-4 model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm4"
    _config_class = Glm4Config
    _base_model_class = Glm4Model


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Glm4Config, model_type="glm4")
class Glm4ForSequenceClassification(BaseSequenceClassificationModule[Glm4Model, Glm4Config]):  # type: ignore
    """GLM-4 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "glm4"
    _config_class = Glm4Config
    _base_model_class = Glm4Model
