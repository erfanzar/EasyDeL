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

"""Spectrax implementation of the Cohere Command R2 (Cohere2) decoder-only LLM."""

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.norms import LayerNorm
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)
from easydel.modules.cohere.modeling_cohere import CohereMLP

from .cohere2_configuration import Cohere2Config


class Cohere2Attention(UnifiedAttention):
    """Causal GQA attention with layer-specific sliding window and conditional RoPE."""

    def __init__(
        self,
        config: Cohere2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        """Initialize Cohere2 attention with layer-specific sliding window."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=(
                config.sliding_window
                if config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
        )

    def _create_rotary(self, config: Cohere2Config, dtype: jnp.dtype):
        """Build interleaved RoPE for Cohere2 sliding-attention layers."""
        return config.get_basic_rope(dtype, self.head_dim, self.head_dim, False)

    def _create_attention_performer(self, config: Cohere2Config, rngs: spx.Rngs):
        """Create attention performer with Cohere2's configured attention dropout."""
        return FlexibleAttentionModule(
            rngs=rngs,
            dropout_prob=config.attention_dropout,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
        )

    def _apply_rotary(self, query_states, key_states, position_ids, frequencies):
        """Apply RoPE only on sliding-window layers (NoPE on full-attention layers)."""
        if self.sliding_window is not None:
            return self.rotary(
                query=query_states,
                key=key_states,
                positions=position_ids,
                frequencies=frequencies,
            )
        return query_states, key_states


class Cohere2MLP(CohereMLP):
    """SwiGLU feed-forward block for Cohere2 decoder layers."""


class Cohere2Block(TransformerDecoderLayer):
    """Single Cohere2 decoder layer with parallel attention/MLP residuals."""

    _norm_topology = "parallel"
    _attn_class = Cohere2Attention
    _mlp_class = Cohere2MLP
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _attn_pre_norm_attr = "input_layernorm"
    _mlp_pre_norm_attr = None
    _apply_norm_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _norm_kwargs(self, config, role):
        """Match HF Cohere2 bias-free float32-stats LayerNorm."""
        del config, role
        return {"use_bias": False, "use_fast_variance": False, "fp32_stats": True}


@register_module(TaskType.BASE_MODULE, config=Cohere2Config, model_type="cohere2")
class Cohere2Model(BaseDecoderModel):
    """Cohere2 decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = Cohere2Block
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _norm_kwargs(self, config):
        """Match HF Cohere2 bias-free float32-stats final LayerNorm."""
        del config
        return {"use_bias": False, "use_fast_variance": False, "fp32_stats": True}


@register_module(TaskType.CAUSAL_LM, config=Cohere2Config, model_type="cohere2")
class Cohere2ForCausalLM(BaseCausalLMModule[Cohere2Model, Cohere2Config]):
    """Cohere2 backbone + scaled LM head (scales before clipping)."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "cohere2"
    _config_class = Cohere2Config
    _base_model_class = Cohere2Model

    def __init__(
        self,
        config: Cohere2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Cohere2 causal LM and record ``logit_scale``."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.logit_scale = self.config.logit_scale

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Project hidden states and apply Cohere2's logit scale before clipping."""
        lm_logits = super().apply_lm_head(hidden_states)
        if self.logit_scale is not None:
            lm_logits = lm_logits * self.logit_scale
        return lm_logits

    def get_lm_logit_postprocess(self):
        """Capture Cohere2's optional scale followed by base clipping."""
        clip_fn = self.get_base_lm_logit_postprocess()
        scale = self.logit_scale
        if scale is None:
            return clip_fn

        def _postprocess(logits: Array) -> Array:
            """Scale raw projected logits before applying the base cap."""
            logits = logits * scale
            return clip_fn(logits) if clip_fn is not None else logits

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Trace-safe projection with scaling before base clipping."""
        base_fn = EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        postprocess = self.get_lm_logit_postprocess()
        if postprocess is None:
            return base_fn

        def _project(hidden_states):
            """Apply exactly one ordered logit post-processing stage."""
            return postprocess(base_fn(hidden_states))

        return _project


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Cohere2Config, model_type="cohere2")
class Cohere2ForSequenceClassification(BaseSequenceClassificationModule[Cohere2Model, Cohere2Config]):
    """Cohere2 backbone + linear sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "cohere2"
    _config_class = Cohere2Config
    _base_model_class = Cohere2Model
