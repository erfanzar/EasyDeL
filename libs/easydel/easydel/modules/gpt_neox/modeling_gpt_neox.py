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

"""Spectrax implementation of EleutherAI's GPT-NeoX decoder-only language model."""

import functools
from typing import ClassVar

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types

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
from easydel.layers import ColumnParallelLinear, dense_qkv_layout
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .gpt_neox_configuration import GPTNeoXConfig as GPTNeoXConfig


class GPTNeoXAttention(UnifiedAttention):
    """GPT-NeoX multi-head self-attention with pre-fused ``query_key_value`` and partial RoPE."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "query_projection": "q_proj",
        "key_projection": "k_proj",
        "value_projection": "v_proj",
        "output_projection": "dense",
        "query_key_value_projection": "query_key_value",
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
        config: GPTNeoXConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize GPT-NeoX attention module."""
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

    def _create_fused_qkv_proj(self, config: GPTNeoXConfig, dtype, param_dtype, precision, rngs):
        """Build the pre-fused ``query_key_value`` projection matching HF checkpoints."""
        qkv_layout = dense_qkv_layout(
            self.num_heads * self.head_dim,
            self.num_key_value_heads * self.head_dim,
            source_is_fused=True,
        )
        return ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            rngs=rngs,
            use_bias=bool(getattr(config, "attention_bias", True)),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=qkv_layout,
        )

    @property
    def reform_param(self):
        """Reorder HF per-head ``query_key_value`` into contiguous ``[Q | K | V]``."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        rules = self.query_key_value_projection.build_reform_param(
            qkv_attr,
            config=self.config,
            include_bias=bool(getattr(self.config, "attention_bias", True)),
        )
        heads, head_dim = self.num_heads, self.head_dim

        def _per_head_to_contiguous(tensor):
            rest = tensor.shape[1:]
            return tensor.reshape(heads, 3, head_dim, *rest).transpose(0, 1).reshape(tensor.shape)

        def _contiguous_to_per_head(tensor):
            rest = tensor.shape[1:]
            return tensor.reshape(3, heads, head_dim, *rest).transpose(0, 1).reshape(tensor.shape)

        for rule in rules.values():
            split, inverse = rule["splits"][0]["spliter"], rule["inverse_spliter"]
            rule["splits"][0]["spliter"] = lambda tensor, split=split: split(_per_head_to_contiguous(tensor))
            rule["inverse_spliter"] = lambda torch, tensor, inverse=inverse: _contiguous_to_per_head(
                inverse(torch, tensor)
            ).contiguous()
        return rules

    def _create_rotary(self, config: GPTNeoXConfig, dtype: jnp.dtype):
        """Create GPT-NeoX partial rotary embedding."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=int(self.head_dim * config.rotary_pct),
            base=config.rotary_emb_base,
        )

    def _create_attention_performer(self, config: GPTNeoXConfig, rngs: spx.Rngs):
        """Create attention performer with GPT-NeoX dropout."""
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
        )


class GPTNeoXMlp(UngatedMLP):
    """Two-layer GPT-NeoX feed-forward block (``dense_h_to_4h`` -> ``act`` -> ``dense_4h_to_h``)."""

    _up_proj_name = "dense_h_to_4h"
    _down_proj_name = "dense_4h_to_h"
    _use_bias = True
    _act_attr_name = "act"
    _checkpoint_names = ("mlp_up", None, "mlp_down", None)


class GPTNeoXBlock(TransformerDecoderLayer):
    """Single GPT-NeoX decoder block supporting dual-LN parallel or sequential pre-norm."""

    _attn_class = GPTNeoXAttention
    _mlp_class = GPTNeoXMlp
    _mlp_takes_layer_idx = True
    _attn_attr = "attention"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _parallel_dual_norm = True
    _apply_output_sharding = False
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Record ``use_parallel_residual`` flag on the block."""
        del layer_idx, dtype, param_dtype, precision, rngs
        self.use_parallel_residual = config.use_parallel_residual

    def _get_norm_topology(self):
        """Select dual-LN parallel vs sequential pre-norm topology."""
        return "parallel" if self.use_parallel_residual else "pre"


@register_module(TaskType.BASE_MODULE, config=GPTNeoXConfig, model_type="gpt_neox")
class GPTNeoXModel(BaseDecoderModel):
    """GPT-NeoX decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = GPTNeoXBlock
    _embed_attr = "embed_in"
    _norm_attr = "final_layer_norm"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _embed_dropout_attr = "emb_dropout"
    _embed_dropout_rate_attr = "hidden_dropout"
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    @functools.cached_property
    def frequencies(self):
        """Compute and cache partial rotary position embedding frequencies."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return self.config.get_basic_frequencies(
            head_size=head_dim,
            rotary_dim=int(head_dim * self.config.rotary_pct),
            base=self.config.rotary_emb_base,
        )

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
        trace: bool = False,
    ):
        """Forward pass through GPT-NeoX supporting optional ``extra_embedding``."""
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
            trace=trace,
        )


@register_module(TaskType.CAUSAL_LM, config=GPTNeoXConfig, model_type="gpt_neox")
class GPTNeoXForCausalLM(BaseCausalLMModule[GPTNeoXModel, GPTNeoXConfig]):  # type: ignore
    """GPT-NeoX backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "gpt_neox"
    _config_class = GPTNeoXConfig
    _base_model_class = GPTNeoXModel
    _base_model_name = "gpt_neox"
    _lm_head_name = "lm_head"

    def _upgrade_legacy_native_state(self, state: dict, expected_leaves: dict) -> dict:
        """Move legacy native saves' ``embed_out`` head leaves onto ``lm_head``."""
        for key in [k for k in state if isinstance(k, tuple) and "embed_out" in (str(p) for p in k)]:
            new_key = tuple("lm_head" if str(p) == "embed_out" else p for p in key)
            if new_key in expected_leaves and new_key not in state:
                state[new_key] = state.pop(key)
        if self is None:
            return state
        return materialize_missing_loop_state(self.config, state, expected_leaves)
