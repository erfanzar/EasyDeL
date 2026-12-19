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

"""Spectrax implementation of the Cohere Command decoder-only LLM."""

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.infra.factory import TaskType, register_module
from easydel.infra.utils import ArrayParam
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .cohere_configuration import CohereConfig as CohereConfig


class CohereLayerNorm(spx.Module):
    """Cohere bias-free float32 LayerNorm with optional per-head weight transpose."""

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        dim: int | tuple,
        eps: float = 1e-5,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        do_t: bool = False,
        rngs: spx.Rngs | None = None,
    ):
        """Initialize CohereLayerNorm with optional 2-D weight transpose."""
        super().__init__()
        if rngs is None:
            rngs = spx.Rngs(0)
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.do_t = do_t
        self.weight = ArrayParam.bound(
            shape=(self.dim,) if isinstance(self.dim, int) else self.dim,
            dtype=self.param_dtype,
            init_method="ones",
            key=rngs.parameters,
        )

    def _norm(self, x: jnp.ndarray) -> jnp.ndarray:
        """Mean-centre and variance-normalise ``x`` over its last axis."""
        mean = jnp.mean(x, -1, keepdims=True)
        variance = jnp.mean(jnp.square(x - mean), -1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(variance + self.eps)

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply bias-free LayerNorm in float32 and cast back to ``self.dtype``."""
        x = x.astype(jnp.float32)
        weight = self.weight.value.astype(jnp.float32)
        if self.do_t:
            weight = weight.T
        return (self._norm(x) * weight).astype(self.dtype)


class CohereAttention(UnifiedAttention):
    """Causal GQA attention with interleaved RoPE and optional per-head Q/K-norm."""

    def __init__(
        self,
        config: CohereConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        """Initialize Cohere attention with optional Q/K normalization."""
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
        if config.use_qk_norm:
            self.q_norm = CohereLayerNorm(
                dim=(self.head_dim, self.config.num_attention_heads),
                eps=config.layer_norm_eps,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                do_t=True,
            )
            self.k_norm = CohereLayerNorm(
                dim=(self.head_dim, self.config.num_key_value_heads),
                eps=config.layer_norm_eps,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                do_t=True,
            )

    def _create_rotary(self, config: CohereConfig, dtype: jnp.dtype):
        """Build interleaved (GPT-J style) RoPE matching HF Cohere."""
        return config.get_basic_rope(dtype, self.head_dim, self.head_dim, False)

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply optional per-head Q/K LayerNorm before RoPE."""
        if self.config.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)
        return query_states, key_states, value_states


class CohereMLP(GatedMLP):
    """SwiGLU feed-forward block for Cohere decoder layers."""

    def __init__(
        self,
        config: CohereConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize Cohere SwiGLU MLP block."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            act_fn=jax.nn.silu,
        )


class CohereBlock(TransformerDecoderLayer):
    """Single Cohere decoder layer with parallel attention/MLP residuals."""

    _norm_topology = "parallel"
    _attn_class = CohereAttention
    _mlp_class = CohereMLP
    _mlp_takes_layer_idx = True
    _attn_pre_norm_attr = "input_layernorm"
    _mlp_pre_norm_attr = None
    _apply_norm_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_norm(self, config, dtype, param_dtype, rngs, *, role):
        """Build Cohere bias-free LayerNorm."""
        del role
        return CohereLayerNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )


@register_module(TaskType.BASE_MODULE, config=CohereConfig, model_type="cohere")
class CohereModel(BaseDecoderModel):
    """Cohere Command-family backbone (registered as ``BASE_MODULE``)."""

    _layer_class = CohereBlock
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _build_norm(self, config, dtype, param_dtype, rngs):
        """Build final Cohere bias-free LayerNorm."""
        del rngs
        return CohereLayerNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
        )


@register_module(TaskType.CAUSAL_LM, config=CohereConfig, model_type="cohere")
class CohereForCausalLM(BaseCausalLMModule[CohereModel, CohereConfig]):
    """Cohere backbone + scaled LM head for autoregressive generation."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "cohere"
    _config_class = CohereConfig
    _base_model_class = CohereModel
    # This concrete head adds only logit scaling, never an auxiliary objective.
    _ce_only_forward = True
    _logit_scale_attr = "logit_scale"


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=CohereConfig, model_type="cohere")
class CohereForSequenceClassification(BaseSequenceClassificationModule[CohereModel, CohereConfig]):
    """Cohere backbone + linear classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "cohere"
    _config_class = CohereConfig
    _base_model_class = CohereModel
