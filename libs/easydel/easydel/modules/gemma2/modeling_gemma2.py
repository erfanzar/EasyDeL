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

"""Spectrax implementation of Google's Gemma 2 decoder-only language model.

Gemma 2 extends Gemma 1 with alternating sliding-window/full attention,
``query_pre_attn_scalar**-0.5`` softmax scaling, attention and final logit
soft-capping, and 4-norm sandwich decoder layers.

Exports:
    - :class:`Gemma2RMSNorm`: Unit-offset RMSNorm with float32 scale accumulation.
    - :class:`Gemma2Attention`: Alternating sliding/full GQA with logit soft-capping.
    - :class:`Gemma2MLP`: GeGLU feed-forward block.
    - :class:`Gemma2DecoderLayer`: 4-norm sandwich decoder block.
    - :class:`Gemma2Model`: Bare backbone returning hidden states.
    - :class:`Gemma2ForCausalLM`: Causal LM with final logit soft-capping.
    - :class:`Gemma2ForSequenceClassification`: Pooled sequence classifier.
"""

from copy import copy

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import SoftCappedAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import RMSNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .gemma2_configuration import Gemma2Config


class Gemma2RMSNorm(RMSNorm):
    """Gemma-2 RMSNorm (HF ``Gemma2RMSNorm``): ``(1 + w)`` scale, float32 stats/scale, one cast."""

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(self, config: Gemma2Config, dtype: jnp.dtype = jnp.float32):
        super().__init__(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=dtype,
        )


# Public performer name, shared with the common implementation.
Gemma2SoftCappedAttentionModule = SoftCappedAttentionModule


class Gemma2Attention(UnifiedAttention):
    """Gemma2 attention with alternating sliding/full layers and custom softmax scale/softcap."""

    def __init__(
        self,
        config: Gemma2Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        causal: bool = True,
        is_cross_attention: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Resolve per-layer sliding window and initialize Gemma2 attention."""
        self.is_cross_attention = is_cross_attention
        self.attention_softmax_in_fp32 = jnp.dtype(dtype) != jnp.dtype(jnp.float32)

        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=causal,
            sliding_window=(
                config.sliding_window
                if config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
        )

    def _create_rotary(self, config: Gemma2Config, dtype: jnp.dtype):
        """Build Gemma2 full-head-dim RoPE."""
        return config.get_basic_rope(dtype, self.head_dim, self.head_dim, True)

    def _create_attention_performer(self, config: Gemma2Config, rngs: spx.Rngs):
        """Build the soft-capped attention performer with ``query_pre_attn_scalar**-0.5``."""
        performer_config = config
        if self.attention_softmax_in_fp32:
            performer_config = copy(config)
            performer_config.attn_softmax_dtype = jnp.float32
        return Gemma2SoftCappedAttentionModule(
            rngs=rngs,
            base_config=performer_config,
            softmax_scale=config.query_pre_attn_scalar**-0.5,
            dropout_prob=config.attention_dropout,
            logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
        )


class Gemma2MLP(GatedMLP):
    """Gated MLP (GeGLU) feedforward network for Gemma2 models."""

    def __init__(
        self,
        config: Gemma2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Gemma2 MLP block."""
        inner_dim = config.intermediate_size if config.intermediate_size is not None else 4 * config.hidden_size
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=inner_dim,
            hidden_act=config.hidden_activation,
        )


class Gemma2DecoderLayer(TransformerDecoderLayer):
    """Four-norm sandwich decoder block for Gemma2 models."""

    _norm_topology = "sandwich_4norm"
    _attn_class = Gemma2Attention
    _mlp_class = Gemma2MLP
    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = "pre_feedforward_layernorm"
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _apply_norm_sharding = True
    _apply_mid_sharding = True

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del dtype, param_dtype, precision, rngs
        self.is_sliding = config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"

    def _build_norm(self, config, dtype, param_dtype, rngs, *, role):
        del param_dtype, rngs, role
        return Gemma2RMSNorm(config, dtype=dtype)


@register_module(TaskType.BASE_MODULE, config=Gemma2Config, model_type="gemma2")
class Gemma2Model(BaseDecoderModel):
    """Gemma 2 decoder backbone with ``sqrt(hidden_size)``-scaled embeddings."""

    _layer_class = Gemma2DecoderLayer
    _use_tied_embedding_sharding_layout = True
    _stack_layers_when_scanned = True

    def _build_norm(self, config, dtype, param_dtype, rngs):
        del param_dtype, rngs
        return Gemma2RMSNorm(config, dtype=dtype)

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        del input_ids, inputs_embeds_provided, position_ids, mask_info
        return hidden_states * (self.config.hidden_size**0.5)


@register_module(TaskType.CAUSAL_LM, config=Gemma2Config, model_type="gemma2")
class Gemma2ForCausalLM(BaseCausalLMModule[Gemma2Model, Gemma2Config]):  # type: ignore
    """Gemma2 model with a causal LM head and optional final logit soft-capping."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gemma2"
    _config_class = Gemma2Config
    _base_model_class = Gemma2Model
    _ce_only_forward = True
    _use_final_logit_softcapping = True


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Gemma2Config, model_type="gemma2")
class Gemma2ForSequenceClassification(BaseSequenceClassificationModule[Gemma2Model, Gemma2Config]):  # type: ignore
    """Gemma2 model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "gemma2"
    _config_class = Gemma2Config
    _base_model_class = Gemma2Model
