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

"""Spectrax implementation of the EXAONE decoder-only LLM."""

import functools
from typing import ClassVar

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Float, Int
from spectrax import common_types

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.layers import ColumnParallelLinear
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .exaone_configuration import ExaoneConfig


class ExaoneGatedMLP(GatedMLP):
    """Unfused SwiGLU feed-forward block using EXAONE ``c_fc_0``/``c_fc_1``/``c_proj`` names."""

    _fused_gate_up = False
    _gate_proj_name = "c_fc_0"
    _up_proj_name = "c_fc_1"
    _down_proj_name = "c_proj"
    _hidden_act_attr = "activation_function"


class ExaoneAttentionInner(UnifiedAttention):
    """Causal MHA with partial RoPE and EXAONE ``out_proj`` naming."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "out_proj",
        "qkv_projection": "qkv_proj",
    }

    def __init__(
        self,
        config: ExaoneConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize inner EXAONE attention layer."""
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

    def _create_rotary(self, config: ExaoneConfig, dtype: jnp.dtype):
        """Build NeoX-style RoPE with optional partial rotary factor."""
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        head_dim = config.hidden_size // config.num_attention_heads
        return config.get_basic_rope(
            dtype=dtype,
            head_size=head_dim,
            rotary_dim=int(head_dim * partial_rotary_factor),
            is_neox_style=True,
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create output projection under EXAONE's ``out_proj`` naming."""
        return ColumnParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            use_bias=getattr(config, "attention_bias", False),
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
        )


class ExaoneAttention(spx.Module):
    """Outer attention wrapper preserving HF EXAONE's nested ``attn.attention.*`` path."""

    def __init__(
        self,
        config: ExaoneConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize nested EXAONE attention wrapper."""
        super().__init__()
        self.attention = ExaoneAttentionInner(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ):
        """Delegate forward pass to ``self.attention``."""
        return self.attention(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )


class ExaoneDecoderLayer(TransformerDecoderLayer):
    """Single EXAONE pre-norm RMSNorm decoder layer."""

    _attn_class = ExaoneAttention
    _mlp_class = ExaoneGatedMLP
    _attn_attr = "attn"
    _attn_pre_norm_attr = "ln_1"
    _mlp_pre_norm_attr = "ln_2"
    _norm_eps_attr = "layer_norm_epsilon"
    _checkpoint_residual = False
    _checkpoint_layer_output = False


@register_module(TaskType.BASE_MODULE, ExaoneConfig, model_type="exaone")
class ExaoneModel(BaseDecoderModel):
    """EXAONE decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = ExaoneDecoderLayer
    _embed_attr = "wte"
    _layers_attr = "h"
    _norm_attr = "ln_f"
    _embed_dropout_attr = "drop"
    _embed_dropout_rate_attr = "embed_dropout"
    _norm_eps_attr = "layer_norm_epsilon"
    _apply_input_sharding = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    @functools.cached_property
    def frequencies(self):
        """Precomputed partial rotary position embedding frequencies."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        partial = self.config.partial_rotary_factor if hasattr(self.config, "partial_rotary_factor") else 1.0
        return self.config.get_basic_frequencies(head_size=head_dim, rotary_dim=int(head_dim * partial))


@register_module(TaskType.CAUSAL_LM, ExaoneConfig, model_type="exaone")
class ExaoneForCausalLM(BaseCausalLMModule[ExaoneModel, ExaoneConfig]):
    """EXAONE backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "exaone"
    _config_class = ExaoneConfig
    _base_model_class = ExaoneModel
    _base_model_name = "transformer"


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=ExaoneConfig, model_type="exaone")
class ExaoneForSequenceClassification(BaseSequenceClassificationModule[ExaoneModel, ExaoneConfig]):
    """EXAONE backbone + linear sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "exaone"
    _config_class = ExaoneConfig
    _base_model_class = ExaoneModel
