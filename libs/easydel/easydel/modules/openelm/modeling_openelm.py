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

"""OpenELM (Open Efficient Language Model) implementation."""

import typing
from copy import copy
from functools import cached_property, lru_cache, wraps

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput
from easydel.infra.utils import ACT2FN, get_gradient_checkpoint_policy
from easydel.layers import (
    ColumnParallelLinear,
    RMSNorm,
    RowParallelLinear,
    dense_qkv_layout,
    split_fused_qkv_projection,
)
from easydel.layers.attention import UnifiedAttention
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .openelm_configuration import OpenELMConfig, make_divisible


def _openelm_decoder_layer_block(config: OpenELMConfig) -> type["OpenELMDecoderLayer"]:
    """Return plain or stable rematerialized ``OpenELMDecoderLayer`` class."""
    policy = getattr(config, "gradient_checkpointing", None)
    policy_value = getattr(policy, "value", policy)
    if policy is None or str(policy_value).lower() in {"", "none"}:
        return OpenELMDecoderLayer
    return OpenELMDecoderLayerRemat


class OpenELMMultiHeadCausalAttention(UnifiedAttention):
    """Per-layer-scaled causal GQA attention with pre-fused ``qkv_proj`` and optional QK RMSNorm."""

    projection_mapping: typing.ClassVar = dict(UnifiedAttention.projection_mapping)
    projection_mapping.update(
        {
            "query_key_value_projection": "qkv_proj",
            "output_projection": "out_proj",
        }
    )

    def __init__(
        self,
        config: OpenELMConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize OpenELM attention with per-layer head counts."""
        self.layer_idx = layer_idx
        self.num_q_heads = config.num_query_heads[layer_idx]
        self.num_k_heads = config.num_kv_heads[layer_idx]
        self.num_v_heads = config.num_kv_heads[layer_idx]
        self.head_dim = config.head_dim
        layer_config = copy(config)
        layer_config.num_attention_heads = self.num_q_heads
        layer_config.num_key_value_heads = self.num_k_heads
        super().__init__(
            config=layer_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            use_gqa=True,
        )
        self.num_heads = self.num_q_heads
        self.num_key_value_heads = self.num_k_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.transformer_dim = config.model_dim

    def define_network(
        self,
        config: OpenELMConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        """Create pre-fused ``qkv_proj``, ``out_proj``, optional Q/K norms, RoPE, and performer."""
        self.qkv_proj = ColumnParallelLinear(
            config.model_dim,
            (
                self.num_q_heads * self.head_dim,
                self.num_k_heads * self.head_dim,
                self.num_v_heads * self.head_dim,
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
            layout=dense_qkv_layout(
                self.num_q_heads * self.head_dim,
                self.num_k_heads * self.head_dim,
                source_is_fused=True,
            ),
        )
        self.out_proj = RowParallelLinear(
            self.num_q_heads * self.head_dim,
            config.model_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        if config.normalize_qk_projections:
            self.q_norm = RMSNorm(dim=self.head_dim, dtype=dtype, param_dtype=param_dtype, eps=1e-6, rngs=rngs)
            self.k_norm = RMSNorm(dim=self.head_dim, dtype=dtype, param_dtype=param_dtype, eps=1e-6, rngs=rngs)
        else:
            self.q_norm = None
            self.k_norm = None
        self.rotary = self._create_rotary(config, dtype)
        self.attention_performer = self._create_attention_performer(config, rngs)

    def _postprocess_qkv(
        self,
        query_states: jnp.ndarray,
        key_states: jnp.ndarray,
        value_states: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Apply optional Q/K RMSNorm before RoPE."""
        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states)
        return query_states, key_states, value_states

    def _create_rotary(self, config: OpenELMConfig, dtype: jnp.dtype):
        """Create RoPE using OpenELM's ``rope_freq_constant``."""
        return config.get_basic_rope(
            dtype,
            head_size=config.head_dim,
            rotary_dim=config.head_dim,
            base=config.rope_freq_constant,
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
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Run fused-QKV per-layer-shaped GQA attention."""
        del alibi
        batch_size, sequence_length = hidden_states.shape[:2]
        qkv = checkpoint_name(self.query_key_value_projection(hidden_states), "attn_qkv")
        query_states, key_states, value_states = split_fused_qkv_projection(
            qkv,
            q_size=self.num_q_heads * self.head_dim,
            kv_size=self.num_k_heads * self.head_dim,
            config=self.config,
        )
        query_states = query_states.reshape(batch_size, sequence_length, self.num_q_heads, self.head_dim)
        key_states = key_states.reshape(batch_size, sequence_length, self.num_k_heads, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, self.num_v_heads, self.head_dim)

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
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
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

        attn_output = self.shard_attention_prod(self._merge_heads(attn_raw))
        attn_output = self.shard_attention_prod(checkpoint_name(self.output_projection(attn_output), name="attn_output"))

        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return layer_out, captured_kv
        return layer_out


class OpenELMFeedForwardNetwork(spx.Module):
    """Per-layer-scaled FFN supporting both GLU and plain MLP layouts."""

    def __init__(
        self,
        config: OpenELMConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize OpenELM per-layer-width FFN."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.layer_idx = layer_idx
        intermediate_dim = int(
            make_divisible(config.ffn_multipliers[layer_idx] * config.model_dim, divisor=config.ffn_dim_divisor)
        )
        self.ffn_with_glu = bool(config.ffn_with_glu)
        proj_1_out = 2 * intermediate_dim if self.ffn_with_glu else intermediate_dim
        self.proj_1 = ColumnParallelLinear(
            config.model_dim,
            proj_1_out,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.proj_2 = RowParallelLinear(
            intermediate_dim,
            config.model_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.act = ACT2FN[config.activation_fn_name]

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply GLU or plain FFN transformation."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        if self.ffn_with_glu:
            y_12 = checkpoint_name(self.proj_1(hidden_states), "mlp_gate")
            y_1, y_2 = jnp.split(y_12, 2, axis=-1)
            hidden_states = checkpoint_name(self.proj_2(self.act(y_1) * y_2), "mlp_down")
        else:
            proj_1_out = checkpoint_name(self.proj_1(hidden_states), "mlp_up")
            hidden_states = checkpoint_name(self.proj_2(self.act(proj_1_out)), "mlp_down")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(hidden_states, "mlp_output")


class OpenELMDecoderLayer(TransformerDecoderLayer):
    """Single OpenELM pre-norm RMSNorm decoder layer with per-layer-scaled attention & FFN."""

    _attn_class = OpenELMMultiHeadCausalAttention
    _mlp_class = OpenELMFeedForwardNetwork
    _mlp_takes_layer_idx = True
    _attn_attr = "attn"
    _mlp_attr = "ffn"
    _attn_pre_norm_attr = "attn_norm"
    _mlp_pre_norm_attr = "ffn_norm"
    _norm_dim_attr = "model_dim"

    def _build_norm(self, config, dtype, param_dtype, rngs, *, role):
        """Build OpenELM RMSNorm with fixed ``eps=1e-6``."""
        del role
        return RMSNorm(config.model_dim, dtype=dtype, param_dtype=param_dtype, eps=1e-6, rngs=rngs)


@lru_cache(maxsize=32)
def _rematerialized_decoder_forward(policy, targets):
    """Cache a functional remat wrapper without modifying ``OpenELMDecoderLayer``."""
    if not callable(policy):
        policy = get_gradient_checkpoint_policy(policy, list(targets), list(targets))
    return spx.remat(OpenELMDecoderLayer.forward, policy=policy, mutable=["rng"])


class OpenELMDecoderLayerRemat(OpenELMDecoderLayer):
    """Stable graph-resolvable checkpointed decoder, with per-model policy selection."""

    @wraps(OpenELMDecoderLayer.forward)
    def forward(self, *args, **kwargs):
        policy = self.config.gradient_checkpointing
        targets = tuple(self.config.gradient_checkpointing_targets or ())
        return _rematerialized_decoder_forward(policy, targets)(self, *args, **kwargs)


@register_module(TaskType.BASE_MODULE, config=OpenELMConfig, model_type="openelm")
class OpenELMModel(BaseDecoderModel):
    """OpenELM decoder backbone (registered as ``BASE_MODULE``)."""

    requires_generation_compatible_graph: typing.ClassVar[bool] = True

    _embed_attr = "token_embeddings"
    _embed_dim_attr = "model_dim"
    _num_layers_attr = "num_transformer_layers"
    _max_position_embeddings_attr = "max_context_length"
    _use_auto_remat = False

    def _build_layer_class(self, config):
        """Return plain or stable rematerialized OpenELM decoder layer class."""
        return _openelm_decoder_layer_block(config)

    def _build_norm(self, config, dtype, param_dtype, rngs):
        """Build final OpenELM RMSNorm with fixed ``eps=1e-6``."""
        return RMSNorm(config.model_dim, dtype=dtype, param_dtype=param_dtype, eps=1e-6, rngs=rngs)

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        """Record ``num_transformer_layers`` on the model."""
        del dtype, param_dtype, precision, rngs
        self.num_transformer_layers = config.num_transformer_layers

    def _can_scan_looped(self, *, trace: bool, needs_trace_cache: bool) -> bool:
        """Unroll looped passes when heterogeneous KV heads use ``hybrid_sliding_window``."""
        use_hybrid_kv = getattr(self.config, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window"
        return not trace and not needs_trace_cache and not use_hybrid_kv

    @cached_property
    def frequencies(self):
        """Compute and cache RoPE frequencies using ``rope_freq_constant``."""
        return self.config.get_basic_frequencies(
            head_size=self.config.head_dim,
            rotary_dim=self.config.head_dim,
            base=self.config.rope_freq_constant,
        )


@register_module(TaskType.CAUSAL_LM, config=OpenELMConfig, model_type="openelm")
class OpenELMForCausalLM(BaseCausalLMModule[OpenELMModel, OpenELMConfig]):
    """OpenELM backbone + LM head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "openelm"
    _config_class = OpenELMConfig
    _base_model_class = OpenELMModel
    _base_model_name = "transformer"
    requires_generation_compatible_graph: typing.ClassVar[bool] = True
