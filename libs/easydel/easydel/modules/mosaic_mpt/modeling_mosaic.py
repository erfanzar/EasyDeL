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

"""MosaicML Pretrained Transformer (MPT) implementation."""

import math
from functools import cached_property, partial

import jax
import spectrax as spx
from einops import rearrange
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    OperationsMetadata,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput, DecoderLayerOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers import ColumnParallelLinear, RowParallelLinear
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.attention._unified import (
    _has_packed_segments,
    _op_supports_alibi_slopes,
    _segment_local_positions,
)
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import build_alibi_bias, compute_alibi_slopes
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .mosaic_configuration import MptConfig as MptConfig


class MptMLP(spx.Module):
    """Two-layer exact-GELU FFN for MPT returning ``dropout(down(gelu(up(x)))) + residual``."""

    def __init__(
        self,
        config: MptConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize MPT MLP block."""
        del layer_idx
        self.config = config
        linear_class = partial(
            ColumnParallelLinear,
            kernel_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            use_bias=config.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.up_proj = linear_class(config.hidden_size, config.expansion_ratio * config.hidden_size, rngs=rngs)
        self.down_proj = linear_class(config.expansion_ratio * config.hidden_size, config.hidden_size, rngs=rngs)
        self.hidden_dropout = nn.Dropout(config.attn_config.attn_pdrop, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        residual: Float[Array, "batch seq_len hidden_dim"],
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply ``hidden_dropout(down_proj(gelu(up_proj(x)))) + residual``."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        up = jax.nn.gelu(checkpoint_name(self.up_proj(hidden_states), name="mlp_up"), approximate=False)
        hidden_states = checkpoint_name(self.down_proj(up), name="mlp_down")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return self.hidden_dropout(hidden_states) + residual


class MptAttention(UnifiedAttention):
    """MPT multi-head attention with fused ``Wqkv``, optional QKV clipping, and ALiBi."""

    def __init__(
        self,
        config: MptConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize MPT ALiBi attention."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="alibi",
            causal=True,
        )

    def define_network(
        self,
        config: MptConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ):
        """Build fused ``Wqkv``, ``out_proj``, performer, and ALiBi slopes."""
        self.Wqkv = ColumnParallelLinear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            use_bias=config.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.out_proj = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            use_bias=config.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.rngs = rngs
        self.attention_performer = self._create_attention_performer(config, rngs)
        self._create_alibi_slopes(config)

    def _create_attention_performer(self, config: MptConfig, rngs: spx.Rngs):
        """Create attention performer with MPT's softmax scale and dropout."""
        softmax_scale = config.attn_config.softmax_scale
        if softmax_scale is None:
            softmax_scale = 1 / math.sqrt(self.head_dim)
        return FlexibleAttentionModule(
            rngs=rngs,
            dropout_prob=float(config.attn_config.attn_pdrop) if config.attn_config.attn_pdrop is not None else 0.0,
            base_config=config,
            softmax_scale=softmax_scale,
        )

    def _create_alibi_slopes(self, config: MptConfig) -> None:
        """Precompute MPT's geometric ALiBi slopes."""
        self.alibi_slopes = mpt_alibi_slopes(config.n_heads, config.attn_config.alibi_bias_max)

    def _compute_alibi_bias(
        self,
        sequence_length: int,
        *,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        mask_info: MaskInfo | None = None,
        per_key: bool = False,
    ) -> Array:
        """Compute O(B * H * K) per-key MPT ALiBi positional bias tensor."""
        del q_positions, per_key
        config: MptConfig = self.config
        if kv_positions is None and _has_packed_segments(mask_info):
            kv_seg = getattr(mask_info, "_kv_segment_ids", None)
            if kv_seg is None:
                kv_seg = getattr(mask_info, "_q_segment_ids", None)
            kv_positions = _segment_local_positions(kv_seg)[:, :sequence_length]
        if kv_positions is not None:
            pos = jnp.asarray(kv_positions, dtype=jnp.int32)[:, None, None, :sequence_length]
            return pos * self.alibi_slopes[None, :, None, None]
        return build_mpt_alibi_tensor(config.n_heads, sequence_length, config.attn_config.alibi_bias_max)

    def forward_alibi(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
    ) -> AttentionLayerOutput:
        """Run fused-QKV ALiBi attention with optional ``clip_qkv`` clamping."""
        batch_size, sequence_length = hidden_states.shape[:2]
        mixed_qkv = checkpoint_name(self.Wqkv(hidden_states), "attn_qkv")
        clip_qkv = getattr(self.config.attn_config, "clip_qkv", None)
        if clip_qkv:
            mixed_qkv = jnp.clip(mixed_qkv, -clip_qkv, clip_qkv)
        query_width = self.num_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        query_states, key_states, value_states = jnp.split(mixed_qkv, (query_width, query_width + kv_width), -1)

        query_states = rearrange(query_states, "b s (h d) -> b s h d", h=self.num_heads)
        key_states = rearrange(key_states, "b s (h d) -> b s h d", h=self.num_key_value_heads)
        value_states = rearrange(value_states, "b s (h d) -> b s h d", h=self.num_key_value_heads)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        key_states, value_states, mask_info, _, cache_view, cache_metadata = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            mask_info=mask_info,
        )

        causal_for_kernel = self.causal
        if mask_info is not None and (
            getattr(mask_info, "_causal_baked", False) or getattr(mask_info, "causal_mask_baked_in", False)
        ):
            causal_for_kernel = False

        sliding_window_for_kernel = self.sliding_window
        if mask_info is not None and getattr(mask_info, "sliding_window_baked_in", False):
            sliding_window_for_kernel = None

        attention = self._run_alibi_attention(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=mode,
            mask_info=mask_info,
            position_ids=position_ids,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            init_attention_bias=None,
            causal_for_kernel=causal_for_kernel,
            sliding_window_for_kernel=sliding_window_for_kernel,
            softmax_aux=None,
            output_attentions=output_attentions,
            alibi=alibi,
            deterministic=not self.training,
            dropout_rng=self.rngs.key("dropout") if self.training and self.attention_performer.dropout_prob else None,
        )
        if attention.cache_view is not None:
            cache_view = attention.cache_view

        attn_output = self.shard_attention_prod(
            attention.attention_outputs.reshape(batch_size, sequence_length, self.config.hidden_size)
        )
        attn_output = self.shard_attention_prod(checkpoint_name(self.out_proj(attn_output), name="attn_output"))

        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attention.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )


class MptBlock(spx.Module):
    """Single MPT pre-norm decoder block with ALiBi attention and residual-adding FFN."""

    def __init__(
        self,
        config: MptConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize MPT decoder block."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        ln = partial(
            LayerNorm,
            config.hidden_size,
            epsilon=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=config.use_norm_bias,
        )
        self.norm_1 = ln(rngs=rngs)
        self.attn = MptAttention(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.norm_2 = ln(rngs=rngs)
        self.ffn = MptMLP(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.dropout_rate = config.attn_config.attn_pdrop
        self.resid_attn_dropout = nn.Dropout(self.dropout_rate, rngs=rngs)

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
        position_bias: Float[Array, "batch heads seq_len seq_len"] | None = None,
    ) -> DecoderLayerOutput:
        """Apply pre-norm ALiBi attention and GELU FFN with residual connections."""
        attn_outputs = self.attn(
            self.norm_1(hidden_states),
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            alibi=position_bias,
        )
        hidden_states = self.resid_attn_dropout(attn_outputs.attention_output) + hidden_states
        feed_forward_input = self.norm_2(hidden_states)
        if self.config.use_scan_mlp:
            output = (
                blockwise_ffn(
                    lambda _h: self.ffn(_h, jnp.zeros_like(_h)),
                    feed_forward_input,
                    self.config.scan_mlp_chunk_size,
                )
                + hidden_states
            )
        else:
            output = self.ffn(feed_forward_input, hidden_states)

        return DecoderLayerOutput(
            hidden_states=output,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )


def mpt_alibi_slopes(num_heads: int, alibi_bias_max: int = 8) -> Float[Array, "num_heads"]:
    """Compute MPT's per-head geometric ALiBi slopes."""
    return compute_alibi_slopes(num_heads, style="mpt", alibi_bias_max=alibi_bias_max)


def build_mpt_alibi_tensor(num_heads, sequence_length, alibi_bias_max=8):
    """Precompute MPT's per-head ALiBi position-bias tensor."""
    return build_alibi_bias(num_heads, style="mpt", sequence_length=sequence_length, alibi_bias_max=alibi_bias_max)


@register_module(TaskType.BASE_MODULE, config=MptConfig, model_type="mpt")
class MptModel(BaseDecoderModel):
    """MPT decoder backbone with cached ALiBi biases (registered as ``BASE_MODULE``)."""

    _layer_class = MptBlock
    _embed_attr = "wte"
    _layers_attr = "blocks"
    _norm_attr = "norm_f"
    _embed_dim_attr = "d_model"
    _num_layers_attr = "n_layers"
    _norm_class = LayerNorm
    _norm_eps_attr = "layer_norm_epsilon"
    _use_frequencies = False
    _supports_hybrid_loop_kv = False
    _apply_input_sharding = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    def _norm_kwargs(self, config):
        """Pass MPT's ``use_norm_bias`` to final LayerNorm."""
        return {"use_bias": config.use_norm_bias}

    @cached_property
    def alibi(self):
        """Compute and cache the per-key ALiBi positional bias tensor."""
        return build_mpt_alibi_tensor(
            sequence_length=self.config.max_seq_len,
            num_heads=self.config.n_heads,
            alibi_bias_max=self.config.attn_config.alibi_bias_max,
        )

    def _make_extra_layer_kwargs(
        self,
        *,
        hidden_states,
        attention_mask,
        mask_info,
        position_ids,
        mode,
        past_key_values,
        views,
        has_cache_views,
        output_attentions,
        output_router_logits,
        frequencies,
        default_frequencies,
    ):
        """Resolve per-step ALiBi bias tensor (None for native-slope/paged kernels)."""
        del attention_mask, position_ids, mode, past_key_values, output_attentions
        del output_router_logits, frequencies, default_frequencies
        sequence_length = hidden_states.shape[1]
        first_impl = self.blocks[0].attn.attention_performer.impl if len(self.blocks) > 0 else None
        ragged_serving = (bool(views) and isinstance(views[0], RaggedPagesCacheView)) or (
            first_impl is not None and _op_supports_alibi_slopes(first_impl)
        )
        raw_kv_pos = getattr(mask_info, "kv_positions", None)
        if ragged_serving:
            alibi = None
        elif not has_cache_views and (_has_packed_segments(mask_info) or raw_kv_pos is not None):
            if raw_kv_pos is not None and raw_kv_pos.shape[-1] >= sequence_length:
                alibi_kv_positions = jnp.asarray(raw_kv_pos, dtype=jnp.int32)[:, :sequence_length]
            else:
                kv_seg = getattr(mask_info, "_kv_segment_ids", None)
                if kv_seg is None:
                    kv_seg = getattr(mask_info, "_q_segment_ids", None)
                alibi_kv_positions = _segment_local_positions(kv_seg)[:, :sequence_length]
            slopes = mpt_alibi_slopes(self.config.n_heads, self.config.attn_config.alibi_bias_max)
            alibi = alibi_kv_positions[:, None, None, :].astype(jnp.float32) * slopes[None, :, None, None]
        else:
            alibi = self.alibi
        return {"position_bias": alibi}


@register_module(TaskType.CAUSAL_LM, config=MptConfig, model_type="mpt")
class MptForCausalLM(BaseCausalLMModule[MptModel, MptConfig]):
    """MPT backbone + LM head with optional numeric or ``inv_sqrt_d_model`` logit scaling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mpt"
    _config_class = MptConfig
    _base_model_class = MptModel
    _base_model_name = "transformer"
    _lm_head_bias_config_attr = "use_bias"

    def _resolved_logit_scale(self) -> float:
        """Resolve the documented numeric or inverse-square-root logit scale."""
        scale = self.config.logit_scale
        if scale is None:
            return 1.0
        if scale == "inv_sqrt_d_model":
            return self.config.d_model**-0.5
        if isinstance(scale, str):
            raise ValueError(f"Unsupported MPT logit_scale: {scale!r}")
        return float(scale)

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        """Project and clip logits, then apply MPT's configured output scale."""
        return super().compute_lm_logits(hidden_states) * self._resolved_logit_scale()

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Build a trace-safe projection with the same MPT logit scaling."""
        project = super().make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        scale = self._resolved_logit_scale()

        def scaled_project(hidden_states):
            return project(hidden_states) * scale

        return scaled_project

    def get_lm_logit_postprocess(self):
        """Capture clipping and scaling for an exported split LM head."""
        clip = self.get_base_lm_logit_postprocess()
        scale = self._resolved_logit_scale()
        if scale == 1.0:
            return clip

        def postprocess(logits):
            if clip is not None:
                logits = clip(logits)
            return logits * scale

        return postprocess
