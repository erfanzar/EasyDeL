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

"""StableLM model implementation for EasyDeL."""

from functools import cached_property
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import common_types, nn

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.layers import build_fused_qkv_projection, split_fused_qkv_projection
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .stablelm_configuration import StableLmConfig


class StableLmMLP(GatedMLP):
    """SwiGLU feed-forward block for StableLM decoder layers."""


class StableLmLayerNormPerHead(spx.Module):
    """Per-head LayerNorm applied independently to each attention head."""

    def __init__(
        self,
        head_dim: int,
        num_heads: int,
        eps: float = 1e-5,
        bias: bool = False,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize one LayerNorm per attention head."""
        self.norms = nn.ModuleList(
            [
                LayerNorm(
                    head_dim,
                    epsilon=eps,
                    use_bias=bias,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(num_heads)
            ]
        )

    def forward(self, hidden_states):
        """Apply layer normalization independently to each head."""
        states_per_heads = jnp.split(hidden_states, len(self.norms), axis=1)
        return jnp.concatenate(
            [norm(state) for norm, state in zip(self.norms, states_per_heads, strict=True)],
            axis=1,
        )


class StableLmAttention(UnifiedAttention):
    """Causal attention with partial RoPE and optional per-head Q/K LayerNorm."""

    norms_mapping: ClassVar = {
        "query_normalization": "q_layernorm",
        "key_normalization": "k_layernorm",
    }

    def __init__(
        self,
        config: StableLmConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize StableLM attention with optional per-head Q/K LayerNorm."""
        self.qk_layernorm = config.qk_layernorm
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            use_qk_norm=config.qk_layernorm,
        )

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        """Build the fused QKV projection with StableLM's ``use_qkv_bias`` setting."""
        return build_fused_qkv_projection(
            config=config,
            q_size=self.num_heads * self.head_dim,
            kv_size=self.num_key_value_heads * self.head_dim,
            rngs=rngs,
            use_bias=bool(getattr(config, "use_qkv_bias", False)),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            target_prefix=self._projection_attr("query_key_value_projection"),
            query_prefix=self.projection_mapping["query_projection"],
            key_prefix=self.projection_mapping["key_projection"],
            value_prefix=self.projection_mapping["value_projection"],
        )

    @property
    def reform_param(self) -> dict[str, dict[str, object]]:
        """Fused-QKV reform rules, carrying q/k/v biases when ``use_qkv_bias`` is set."""
        qkv_attr = self._projection_attr("query_key_value_projection")
        return self.query_key_value_projection.build_reform_param(
            qkv_attr,
            config=self.config,
            include_bias=bool(getattr(self.config, "use_qkv_bias", False)),
        )

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Create per-head query LayerNorm when ``qk_layernorm`` is enabled."""
        if not self.qk_layernorm:
            return None
        return StableLmLayerNormPerHead(
            head_dim=self.head_dim,
            num_heads=config.num_attention_heads,
            eps=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Create per-head key LayerNorm when ``qk_layernorm`` is enabled."""
        if not self.qk_layernorm:
            return None
        return StableLmLayerNormPerHead(
            head_dim=self.head_dim,
            num_heads=config.num_key_value_heads,
            eps=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _create_rotary(self, config, dtype):
        """Create partial rotary position embeddings (scaled internally by ``partial_rotary_factor``)."""
        return config.get_basic_rope(
            dtype,
            head_size=config.hidden_size // config.num_attention_heads,
            base=config.rope_theta,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Apply fused QKV projection, optional per-head Q/K LayerNorm, partial RoPE, and attention."""
        batch_size, sequence_length = hidden_states.shape[:2]
        q_size = self.config.num_attention_heads * self.head_dim
        kv_size = self.config.num_key_value_heads * self.head_dim
        qkv_states = checkpoint_name(self.qkv_proj(hidden_states), "attn_qkv")
        query_states, key_states, value_states = split_fused_qkv_projection(
            qkv_states,
            q_size=q_size,
            kv_size=kv_size,
            config=self.config,
        )
        query_states = query_states.reshape(batch_size, sequence_length, self.config.num_attention_heads, self.head_dim)
        key_states = key_states.reshape(batch_size, sequence_length, self.config.num_key_value_heads, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, self.config.num_key_value_heads, self.head_dim)

        if self.qk_layernorm:
            query_states = self.query_normalization(query_states.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
            key_states = self.key_normalization(key_states.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            causal=True,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

        attn_output = self.shard_attention_prod(self._merge_heads(attn_raw))
        attn_output = checkpoint_name(self.output_projection(attn_output), "attn_output")
        attn_output = self.shard_attention_prod(attn_output)

        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return layer_out, captured_kv
        return layer_out


class StableLmDecoderLayer(TransformerDecoderLayer):
    """Single StableLM decoder layer supporting sequential pre-norm or parallel residuals."""

    _attn_class = StableLmAttention
    _mlp_class = StableLmMLP
    _mlp_takes_layer_idx = True
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _mlp_resid_dropout_attr = "dropout"
    _mlp_resid_dropout_rate_attr = "hidden_dropout"
    _apply_norm_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _should_create_norm(self, role: str) -> bool:
        """Omit ``post_attention_layernorm`` when ``use_parallel_residual`` is enabled."""
        if role == "mlp_pre":
            return not self.config.use_parallel_residual
        return True

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Record ``use_parallel_residual`` flag on the layer."""
        del layer_idx, dtype, param_dtype, precision, rngs
        self.use_parallel_residual = config.use_parallel_residual

    def _get_norm_topology(self):
        """Select parallel vs sequential pre-norm topology from config."""
        return "parallel" if self.use_parallel_residual else "pre"


@register_module(TaskType.BASE_MODULE, config=StableLmConfig, model_type="stablelm")
class StableLmModel(BaseDecoderModel):
    """StableLM decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = StableLmDecoderLayer
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_eps"
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Store padding and vocabulary metadata."""
        del dtype, param_dtype, precision, rngs
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

    @cached_property
    def frequencies(self):
        """Precomputed partial rotary position embedding frequencies."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return self.config.get_basic_frequencies(head_size=head_dim, rotary_dim=head_dim)


@register_module(TaskType.CAUSAL_LM, config=StableLmConfig, model_type="stablelm")
class StableLmForCausalLM(BaseCausalLMModule[StableLmModel, StableLmConfig]):
    """StableLM backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "stablelm"
    _config_class = StableLmConfig
    _base_model_class = StableLmModel
