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

"""Spectrax implementation of EleutherAI's GPT-J decoder-only language model."""

from functools import cached_property
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.mixins.looping import materialize_missing_loop_state
from easydel.layers import ColumnParallelLinear
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .gpt_j_configuration import GPTJConfig as GPTJConfig

logger = get_logger(__name__)


class GPTJAttention(UnifiedAttention):
    """GPT-J multi-head self-attention with partial interleaved RoPE and ``out_proj``."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "out_proj",
        "qkv_projection": "qkv_proj",
        "mla_q_proj": "q_proj",
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
    }

    def __init__(
        self,
        config: GPTJConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize GPT-J attention module."""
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

    def _create_rotary(self, config: GPTJConfig, dtype: jnp.dtype):
        """Create GPT-J interleaved partial rotary embedding."""
        return config.get_basic_rope(
            dtype,
            head_size=self.head_dim,
            rotary_dim=config.rotary_dim,
            base=10000,
            is_neox_style=False,
        )

    def _create_attention_performer(self, config: GPTJConfig, rngs: spx.Rngs):
        """Create attention performer with GPT-J attention dropout."""
        return FlexibleAttentionModule(
            rngs=rngs,
            dropout_prob=config.attn_pdrop,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create GPT-J output projection named ``out_proj``."""
        self.out_proj = ColumnParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        return self.out_proj

    def define_network(
        self,
        config: GPTJConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ):
        """Build standard projections plus GPT-J residual dropout."""
        super().define_network(config, dtype, param_dtype, precision, rngs)
        self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)


class GPTJMLP(UngatedMLP):
    """Two-layer GPT-J feed-forward block (``fc_in`` -> ``act`` -> ``fc_out`` -> ``dropout``)."""

    _up_proj_name = "fc_in"
    _down_proj_name = "fc_out"
    _use_bias = True
    _hidden_act_attr = "activation_function"
    _act_attr_name = "act"
    _intermediate_size_attr = "n_inner"
    _intermediate_multiplier = 4
    _dropout_rate_attr = "resid_pdrop"
    _checkpoint_names = (None, "mlp_gate", None, "mlp_output")

    def __init__(
        self,
        config: GPTJConfig,
        intermediate_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GPT-J MLP with optional explicit ``intermediate_size``."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=intermediate_size,
        )


class GPTJBlock(TransformerDecoderLayer):
    """Single GPT-J decoder block with parallel attention/FFN residuals."""

    _norm_topology = "parallel"
    _attn_class = GPTJAttention
    _mlp_class = GPTJMLP
    _attn_attr = "attn"
    _attn_pre_norm_attr = "ln_1"
    _mlp_pre_norm_attr = None
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_epsilon"


@register_module(TaskType.BASE_MODULE, config=GPTJConfig, model_type="gptj")
class GPTJModel(BaseDecoderModel):
    """GPT-J decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = GPTJBlock
    _embed_attr = "wte"
    _layers_attr = "h"
    _norm_attr = "ln_f"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_epsilon"
    _embed_dropout_attr = "dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _apply_input_sharding = False

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Expose ``embed_dim`` alias matching GPT-J conventions."""
        del dtype, param_dtype, precision, rngs
        self.embed_dim = config.hidden_size

    @cached_property
    def frequencies(self):
        """Compute sinusoidal frequencies for partial RoPE."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return self.config.get_basic_frequencies(rotary_dim=self.config.rotary_dim, head_size=head_dim, base=10000)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        extra_embedding: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass through GPT-J supporting optional ``extra_embedding``."""
        return self._run_decoder(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            extra_embedding=extra_embedding,
        )


@register_module(TaskType.CAUSAL_LM, config=GPTJConfig, model_type="gptj")
class GPTJForCausalLM(BaseCausalLMModule[GPTJModel, GPTJConfig]):  # type: ignore
    """GPT-J backbone + biased LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gptj"
    _config_class = GPTJConfig
    _base_model_class = GPTJModel
    _base_model_name = "transformer"
    _lm_head_bias = True

    def _upgrade_legacy_native_state(self, state: dict, expected_leaves: dict) -> dict:
        """Give native saves from before the ``lm_head`` bias existed a zero bias."""
        for key, leaf in expected_leaves.items():
            if key not in state and tuple(str(part) for part in key[-2:]) == ("lm_head", "bias"):
                state[key] = jnp.zeros(leaf.shape, leaf.dtype)
                logger.warning("Native GPT-J checkpoint has no lm_head bias (saved before it was loaded); using zeros.")
        return materialize_missing_loop_state(self.config, state, expected_leaves)
