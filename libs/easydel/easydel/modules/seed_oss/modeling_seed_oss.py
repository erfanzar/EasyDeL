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

"""Seed-OSS model implementation for EasyDeL.

Implements ByteDance's Seed-OSS dense decoder-only language model with pre-norm
RMSNorm, SwiGLU MLP, GQA with configurable output-projection bias, full RoPE,
and optional per-layer sliding-window attention via ``layer_types``.

Exposes :class:`SeedOssModel`, :class:`SeedOssForCausalLM`, and
:class:`SeedOssForSequenceClassification`.
"""

from __future__ import annotations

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

from .seed_oss_configuration import SeedOssConfig


class SeedOssMLP(GatedMLP):
    """SwiGLU feed-forward block for Seed-OSS models."""

    _use_bias_attr = "mlp_bias"
    _dropout_rate_attr = "resid_pdrop"


class SeedOssAttention(UnifiedAttention[SeedOssConfig]):
    """Seed-OSS attention with configurable output bias and optional sliding window."""

    def __init__(
        self,
        config: SeedOssConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Seed-OSS attention layer."""
        self.layer_idx = layer_idx
        if config.layer_types is not None and layer_idx < len(config.layer_types):
            self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        else:
            self.sliding_window = None

        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=self.sliding_window,
        )

    def _create_o_proj(
        self,
        config: SeedOssConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> RowParallelLinear:
        """Create the output projection using ``config.attention_out_bias``."""
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=self.config.attention_out_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )


class SeedOssDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for Seed-OSS models."""

    _attn_class = SeedOssAttention
    _mlp_class = SeedOssMLP
    _checkpoint_layer_output = False


@register_module(TaskType.BASE_MODULE, config=SeedOssConfig, model_type="seed_oss")
class SeedOssModel(BaseDecoderModel):
    """Seed-OSS transformer decoder backbone."""

    _layer_class = SeedOssDecoderLayer
    _embed_dropout_attr = "dropout"
    _embed_dropout_rate_attr = "embd_pdrop"


@register_module(TaskType.CAUSAL_LM, config=SeedOssConfig, model_type="seed_oss")
class SeedOssForCausalLM(BaseCausalLMModule[SeedOssModel, SeedOssConfig]):  # type: ignore
    """Seed-OSS model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "seed_oss"
    _config_class = SeedOssConfig
    _base_model_class = SeedOssModel


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=SeedOssConfig, model_type="seed_oss")
class SeedOssForSequenceClassification(BaseSequenceClassificationModule[SeedOssModel, SeedOssConfig]):  # type: ignore
    """Seed-OSS model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "seed_oss"
    _config_class = SeedOssConfig
    _base_model_class = SeedOssModel
