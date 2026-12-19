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
"""Llama4 multimodal model implementation (MoE text decoder + pixel-shuffle ViT)."""

import math
import typing as tp
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    DecoderLayerOutput,
    EncoderLayerOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ACT2FN, ArrayParam, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    GatedMoEExperts,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RowParallelLinear,
    dense_qkv_layout,
    moe_down_projection_reform_param,
    moe_fused_gate_up_reform_param,
)
from easydel.layers import RMSNorm as Llama4TextRMSNorm
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP, UngatedMLP
from easydel.layers.norms import LayerNorm, RMSNorm
from easydel.layers.rotary import AxialVisionRotaryEmbedding, apply_rope_interleaved
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseSequenceClassificationModule,
    BaseVisionLanguageModule,
    pixel_unshuffle_grid,
)
from easydel.modules._base.decoder_model import BaseDecoderModel
from easydel.modules._base.vision_module import BaseViTEncoder
from easydel.utils.compiling_utils import ejit

from .llama4_configuration import Llama4Config, Llama4TextConfig, Llama4VisionConfig


@dataclass
class _Llama4OutputFields:
    """Seed legacy loss-first field ordering before :class:`VLMCausalLMOutput` adds fields."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


@auto_pytree
class Llama4CausalLMOutputWithPast(VLMCausalLMOutput, _Llama4OutputFields):
    """Causal LM output for Llama4 multimodal generation."""


@ejit(static_argnums=(0, 1, 2, 3))  # pyright: ignore[reportUntypedFunctionDecorator]
def _vision_freqs(idx, hidden_size, num_attention_heads, rope_theta):
    """Compute complex 2-D rotary frequencies for an ``idx x idx`` patch grid plus CLS sentinel."""
    rope = AxialVisionRotaryEmbedding(
        dim=hidden_size // num_attention_heads,
        num_axes=2,
        theta=rope_theta,
        axis_freq_layout="shared",
        interleave_axes=False,
        axis_order=("w", "h"),
        coord_offset=1,
        cls_token="last",
    )
    return rope.grid_complex([(idx, idx)])[:, None, :]


class Llama4TextExperts(GatedMoEExperts):
    """Batched SwiGLU expert bank with Llama4 non-transposed HF ``reform_param`` rules."""

    def __init__(
        self,
        config: Llama4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 text experts module."""
        super().__init__(
            config=config,
            num_experts=config.num_local_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.expert_dim = self.intermediate_size

    @property
    def reform_param(self):
        """Return non-transposed HF expert gate-up and down checkpoint rules."""
        return {
            **moe_fused_gate_up_reform_param(config=self.config, transpose_weight=False),
            **moe_down_projection_reform_param(transpose_weight=False),
        }


class Llama4TextL2Norm(RMSNorm):
    """Parameter-free fp32 L2 normalization used for optional Q/K norm."""

    def __init__(self, eps: float = 1e-6) -> None:
        """Initialize scale-free L2 normalization layer."""
        super().__init__(dim=1, eps=eps, with_scale=False, fp32_scale=True)
        # Keep ``weight`` absent so ``_sequential_init`` skips this module.
        del self.weight


class Llama4TextMLP(GatedMLP):
    """Dense SwiGLU FFN used as dense layers and the shared expert in Llama4 MoE."""

    def __init__(
        self,
        config: Llama4Config,
        intermediate_size=None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 text MLP block."""
        super().__init__(
            config=config,
            intermediate_size=intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class Llama4TextMoe(BaseMoeModule):
    """Sparse MoE FFN with sigmoid top-k input scaling and an always-on shared expert."""

    def __init__(
        self,
        config: Llama4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 Mixture-of-Experts block."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_local_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.top_k = config.num_experts_per_tok
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_experts

        self.experts = Llama4TextExperts(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.router = ColumnParallelLinear(
            config.hidden_size,
            config.num_local_experts,
            use_bias=False,
            precision=precision,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.shared_expert = Llama4TextMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

        def _sigmoid_topk_weights(logits: jax.Array) -> jax.Array:
            _, top_idx = jax.lax.top_k(logits, k=self.num_experts_per_tok)
            sigmoid_weights = jax.nn.sigmoid(logits.astype(jnp.float32))
            mask = jnp.zeros_like(logits, dtype=jnp.bool_).at[jnp.arange(logits.shape[0])[:, None], top_idx].set(True)
            return jnp.where(mask, sigmoid_weights, 0.0).astype(logits.dtype)

        self.moe_hooks = self.moe_hooks.replace(
            normalize_gate_logits=_sigmoid_topk_weights,
            refine_weights_hook=lambda weights: weights,
            scale_replicated_inputs=lambda inputs, weights: inputs * weights[:, None],
            output_weights_hook=jnp.ones_like,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        training: bool = False,
        layer_idx: int | None = None,
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Route tokens through shared and routed experts and return ``(output, router_logits)``."""
        del training
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.router,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            ffn_activation=lambda gate, up: self.experts.act_fn(gate) * up,
            layer_idx=layer_idx,
            shared_expert=self.shared_expert,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")  # pyright: ignore[reportReturnType]


class _Llama4ChunkedAttentionModule(FlexibleAttentionModule):
    """Attention performer that forwards Llama4's chunk size to ragged paged kernels."""

    def __init__(self, *args, chunk_size: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk_size = chunk_size

    def forward(self, *args, cache_view=None, **kwargs):
        """Run attention, injecting ``chunk_size`` for ragged paged caches."""
        if self.chunk_size is not None and isinstance(cache_view, UnifiedAttentionCacheView):
            raise NotImplementedError(
                "Llama4 chunked local attention is not supported by the unified-attention paged cache; "
                "serve with attn_mechanism='ragged_page_attention_v3'."
            )
        if self.chunk_size is not None and isinstance(cache_view, RaggedPagesCacheView):
            kwargs["chunk_size"] = self.chunk_size
        return super().forward(*args, cache_view=cache_view, **kwargs)


class Llama4TextAttention(UnifiedAttention):
    """Llama4 text attention with per-layer NoPE schedule, QK L2-norm, and temperature tuning."""

    def __init__(
        self,
        config: Llama4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Llama4 text attention layer."""
        self.use_rope = bool(config.no_rope_layers[layer_idx])
        self.attn_scale = config.attn_scale
        self.floor_scale = config.floor_scale
        self.attn_temperature_tuning = config.attn_temperature_tuning
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
        )
        self.qk_norm = Llama4TextL2Norm(config.rms_norm_eps) if config.use_qk_norm and self.use_rope else None
        self._cached_position_ids: Int[Array, "batch seq_len"] | None = None

    def _create_attention_performer(self, config: Llama4TextConfig, rngs: spx.Rngs):
        layer_types = getattr(config, "layer_types", None)
        is_chunked = layer_types is not None and layer_types[self.layer_idx] == "chunked_attention"
        return _Llama4ChunkedAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            chunk_size=int(config.attention_chunk_size) if is_chunked else None,
        )

    def _create_rotary(self, config: Llama4TextConfig, dtype: jnp.dtype):
        return None if not self.use_rope else super()._create_rotary(config, dtype)

    def _apply_rotary(
        self,
        query_states: Float[Array, "batch seq_len num_heads head_dim"],
        key_states: Float[Array, "batch seq_len num_kv_heads head_dim"],
        position_ids: Int[Array, "batch seq_len"],
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> tuple[Float[Array, "batch seq_len num_heads head_dim"], Float[Array, "batch seq_len num_kv_heads head_dim"]]:
        if not self.use_rope:
            return query_states, key_states
        if frequencies is not None:
            return self.apply_complex_rotary(query_states, key_states, frequencies)
        return super()._apply_rotary(query_states, key_states, position_ids, frequencies)

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch seq_len num_heads head_dim"],
        key_states: Float[Array, "batch seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch seq_len num_kv_heads head_dim"],
    ):
        if self.qk_norm is not None:
            query_states = self.qk_norm(query_states)
            key_states = self.qk_norm(key_states)
        if self.attn_temperature_tuning and not self.use_rope and self._cached_position_ids is not None:
            attn_scales = (
                jnp.log(jnp.floor((self._cached_position_ids.astype("f4") + 1.0) / self.floor_scale) + 1.0)
                * self.attn_scale
                + 1.0
            )
            query_states = (query_states * attn_scales.reshape((*attn_scales.shape, 1, 1))).astype(query_states.dtype)
        return query_states, key_states, value_states

    def concatenate(
        self,
        *,
        query: Array,
        key: Array,
        value: Array,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | common_types.EMPTY_VAL = common_types.NOT_GIVEN,  # type:ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        causal: bool = True,
    ):
        """Respect pre-baked dense cache masks so cache alignment does not double-apply causality."""
        if mask_info is not None and getattr(mask_info, "_causal_baked", False):
            causal = False
        return super().concatenate(
            query=query,
            key=key,
            value=value,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            sliding_window=sliding_window,
            causal=causal,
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
        """Stash absolute cache positions for NoPE temperature tuning and delegate to ``UnifiedAttention``."""
        cache_position = position_ids
        indexes = _cache_view_indexes(cache_view)
        if indexes is not None:
            cache_position = (
                jnp.asarray(indexes, jnp.int32).reshape(-1, 1)
                + jnp.arange(hidden_states.shape[1], dtype=jnp.int32)[None, :]
            )
        elif cache_view is None:
            cache_position = jnp.arange(hidden_states.shape[1], dtype=jnp.int32)[None, :]
        object.__setattr__(self, "_cached_position_ids", cache_position)
        try:
            return super().forward(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                alibi,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
        finally:
            object.__setattr__(self, "_cached_position_ids", None)


def _cache_view_indexes(cache_view) -> Int[Array, "batch"] | None:
    """Return the dense-cache write index of ``cache_view``, or ``None`` for paged/uncached views."""
    if cache_view is None:
        return None
    indexes = getattr(cache_view, "indexes", None)
    if indexes is None:
        indexes = getattr(getattr(cache_view, "transformer", None), "indexes", None)
    return indexes


def _llama4_layer_mask_infos(
    mask_info: MaskInfo,
    past_key_values,
    attention_chunk_size: int,
    query_len: int | None = None,
) -> tuple[MaskInfo, MaskInfo]:
    """Build full-context (NoPE) and chunk-local (RoPE) ``MaskInfo`` objects."""
    indexes = None
    cache_kv_len = None
    for view in getattr(past_key_values, "views", None) or ():
        indexes = _cache_view_indexes(view)
        if indexes is not None:
            key = getattr(view, "key", None)
            if key is None:
                key = getattr(getattr(view, "transformer", None), "key", None)
            cache_kv_len = None if key is None else int(key.shape[1])
            break
    if indexes is None:
        return mask_info, mask_info.apply_chunked(attention_chunk_size)

    base = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
    if cache_kv_len is not None and base.shape[-1] < cache_kv_len:
        pad_k = cache_kv_len - base.shape[-1]
        kv_seg = getattr(mask_info, "_kv_segment_ids", None)
        if kv_seg is not None and kv_seg.shape[-1] == base.shape[-1]:
            kv_seg = jnp.pad(jnp.asarray(kv_seg, jnp.int32), ((0, 0), (0, pad_k)), constant_values=0)
            mask_info = mask_info.replace(kv_segment_ids=kv_seg)
        base = jnp.pad(base, ((0, 0), (0, 0), (0, 0), (0, pad_k)), constant_values=True)
    kv_len, q_len = base.shape[-1], base.shape[-2]
    rows = jnp.arange(q_len, dtype=jnp.int32)[None, :]
    if query_len is None or q_len == query_len:
        pos = (jnp.asarray(indexes, jnp.int32).reshape(-1, 1) + rows)[:, :, None]
    else:
        pos = jnp.broadcast_to(rows, (base.shape[0], q_len))[:, :, None]
    kv_idx = jnp.arange(kv_len, dtype=jnp.int32)[None, None, :]
    causal = kv_idx <= pos
    same_chunk = (kv_idx // attention_chunk_size) == (pos // attention_chunk_size)
    mask_info_full = mask_info.replace(attention_mask=base & causal[:, None, :, :], causal_mask_baked_in=True)
    mask_info_chunked = mask_info.replace(
        attention_mask=base & (causal & same_chunk)[:, None, :, :],
        causal_mask_baked_in=True,
        chunked_mask_baked_in=True,
    )
    object.__setattr__(mask_info_full, "_causal_baked", True)
    object.__setattr__(mask_info_chunked, "_causal_baked", True)
    return mask_info_full, mask_info_chunked


class Llama4TextDecoderLayer(spx.Module):
    """Pre-norm Llama4 text decoder block with RoPE/NoPE attention and dense/MoE FFN."""

    def __init__(
        self,
        config: Llama4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Llama4 text decoder layer."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.self_attn = Llama4TextAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.use_chunked_attention = int(config.layer_types[layer_idx] == "chunked_attention")
        self.is_full_attention = not bool(self.use_chunked_attention)
        self.is_moe_layer = layer_idx in config.moe_layers
        if self.is_moe_layer:
            self.feed_forward = Llama4TextMoe(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        else:
            self.feed_forward = Llama4TextMLP(
                config=config,
                intermediate_size=config.intermediate_size_mlp,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        self.input_layernorm = Llama4TextRMSNorm(
            dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.post_attention_layernorm = Llama4TextRMSNorm(
            dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run pre-norm attention and dense/MoE FFN with residual connections."""
        attn_res = self.self_attn(
            self.input_layernorm(hidden_states),
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        hidden_states = hidden_states + attn_outputs.attention_output
        feed_forward_input = self.post_attention_layernorm(hidden_states)
        if self.is_moe_layer:
            feed_forward_hidden_states, router_logits = self.feed_forward(feed_forward_input)
        else:
            feed_forward_hidden_states = (
                blockwise_ffn(self.feed_forward, feed_forward_input, self.config.scan_mlp_chunk_size)
                if self.config.use_scan_mlp
                else self.feed_forward(feed_forward_input)
            )
            router_logits = None
        hidden_states = hidden_states + feed_forward_hidden_states.reshape(feed_forward_input.shape)
        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=Llama4TextConfig, model_type="llama4_text")
class Llama4TextModel(BaseDecoderModel):
    """Llama4 text decoder trunk with interleaved RoPE/NoPE and dense/MoE blocks."""

    _layer_class = Llama4TextDecoderLayer
    _norm_class = Llama4TextRMSNorm
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _use_frequencies = False

    def _make_extra_layer_kwargs(
        self,
        *,
        hidden_states: Array,
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mask_info: MaskInfo,
        position_ids: Array,
        mode: tp.Any,
        past_key_values: tp.Any,
        views: tp.Any,
        has_cache_views: bool,
        output_attentions: bool,
        output_router_logits: bool,
        frequencies: tp.Any,
        default_frequencies: tp.Any,
    ) -> dict[str, tp.Any]:
        del attention_mask, mode, views, has_cache_views, output_attentions, frequencies, default_frequencies
        mask_info_full, mask_info_chunked = _llama4_layer_mask_infos(
            mask_info, past_key_values, self.config.attention_chunk_size, query_len=hidden_states.shape[1]
        )
        return {
            "mask_info": mask_info_full,
            "_mask_info_chunked": mask_info_chunked,
            "frequencies": self.compute_complex_rotary(position_ids),
            "output_router_logits": output_router_logits,
        }

    def _select_layer_call_kwargs(self, block: spx.Module, layer_kwargs: dict[str, tp.Any]) -> dict[str, tp.Any]:
        call_kwargs = dict(layer_kwargs)
        mask_info_chunked = call_kwargs.pop("_mask_info_chunked")
        if block.use_chunked_attention:
            call_kwargs["mask_info"] = mask_info_chunked
        return call_kwargs

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeModelOutput:
        """Run Llama4 text decoder and return :class:`MoeModelOutput`."""
        return self._run_decoder(  # pyright: ignore[reportReturnType]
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
            output_router_logits=output_router_logits,
        )


@register_module(TaskType.CAUSAL_LM, config=Llama4TextConfig, model_type="llama4_text")
class Llama4ForCausalLM(BaseCausalLMModule[Llama4TextModel, Llama4TextConfig]):
    """Llama4 text model with causal LM head and masked MoE router auxiliary loss."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "llama4_text"
    _config_class = Llama4TextConfig

    def __init__(
        self,
        config: Llama4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 causal LM."""
        super().__init__(
            config=config,
            base_model_class=Llama4TextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=config.router_aux_loss_coef,
        )

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        mask_info=None,
        position_ids=None,
        mode=None,
        past_key_values=None,
        cache_metadata=None,
        apply_lm_head=True,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
    ) -> MoeCausalLMOutput:
        """Return token logits and configured per-MoE-layer router diagnostics."""
        return self.forward_moe(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Llama4TextConfig, model_type="llama4_text")
class Llama4ForSequenceClassification(BaseSequenceClassificationModule[Llama4TextModel, Llama4TextConfig]):
    """Llama4 text model with linear sequence-classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "llama4_text"
    _config_class = Llama4TextConfig

    def __init__(
        self,
        config: Llama4TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 sequence classifier."""
        super().__init__(
            config=config,
            base_model_class=Llama4TextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            classifier_name="score",
            classifier_bias=False,
        )


class Llama4MultiModalProjector(spx.Module):
    """Bias-free linear projection from vision-adapter width to text decoder hidden width."""

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 multimodal projector."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.linear_1 = RowParallelLinear(
            config.vision_config.vision_output_dim,
            config.get_text_config().hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Project vision features into text embedding space."""
        return self.linear_1(hidden_states)


def pixel_shuffle(input_tensor, shuffle_ratio):
    """Space-to-depth rearrange flattened vision tokens by ``shuffle_ratio``."""
    batch_size, num_patches, _ = input_tensor.shape
    side = int(math.sqrt(num_patches))
    shuffled = pixel_unshuffle_grid(
        input_tensor.reshape(batch_size, side, side, -1), int(side * shuffle_ratio), int(side * shuffle_ratio)
    )
    return shuffled.reshape(batch_size, -1, shuffled.shape[-1])


class Llama4VisionPixelShuffleMLP(spx.Module):
    """Pixel-shuffle spatial downsampler followed by :class:`Llama4VisionMLP2`."""

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 pixel-shuffle vision adapter."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.pixel_shuffle_ratio = config.pixel_shuffle_ratio
        self.inner_dim = int(config.projector_input_dim // (self.pixel_shuffle_ratio**2))
        self.output_dim = config.projector_output_dim
        self.mlp = Llama4VisionMLP2(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(self, encoded_patches: Array) -> Array:
        """Apply pixel shuffle and two-layer GELU projection."""
        return tp.cast(Array, self.mlp(pixel_shuffle(encoded_patches, self.pixel_shuffle_ratio)))


def reshape_for_broadcast(frequencies: jax.Array, query: jax.Array) -> jax.Array:
    """Reshape complex rotary frequencies to broadcast across ``query``."""
    ndim = query.ndim
    return jnp.reshape(frequencies, [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(query.shape)])


def vision_apply_rotary_emb(
    query: jax.Array,
    key: jax.Array,
    frequencies: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply complex 2-D interleaved RoPE to vision queries and keys in float32."""
    frequencies_broadcast = reshape_for_broadcast(frequencies, query[..., ::2])
    cos, sin = jnp.real(frequencies_broadcast), jnp.imag(frequencies_broadcast)
    query_out = apply_rope_interleaved(query.astype(jnp.float32), cos, sin)
    key_out = apply_rope_interleaved(key.astype(jnp.float32), cos, sin)
    return query_out.astype(query.dtype), key_out.astype(key.dtype)


class Llama4VisionAttention(AttentionModule):
    """Bidirectional multi-head self-attention with 2-D complex RoPE for Llama4 ViT."""

    def __init__(
        self,
        config: Llama4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Llama4 vision attention layer."""
        super().__init__(config=config)
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout

        qkv_dim = self.num_heads * self.head_dim
        qkv_layout = dense_qkv_layout(qkv_dim, qkv_dim)
        kernel_init = jax.nn.initializers.normal(config.initializer_range)
        self.qkv_proj = ColumnParallelLinear(
            self.embed_dim,
            qkv_layout.segment_sizes,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=True,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
            layout=qkv_layout,
        )
        self.o_proj = RowParallelLinear(
            qkv_dim,
            self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=True,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
        )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=self.config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for fused ``qkv_proj``."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        """Apply bidirectional multi-head attention with 2-D RoPE."""
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, key_states, value_states = self.qkv_proj.split(self.qkv_proj(hidden_states), config=self.config)
        query_states = query_states.reshape(*hidden_shape)
        key_states = key_states.reshape(*hidden_shape)
        value_states = value_states.reshape(*hidden_shape)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = vision_apply_rotary_emb(query_states, key_states, frequencies=frequencies)
        attentions = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            bias=None,
            cache_metadata=None,
            cache_view=None,
            init_bias=None,
            mask_info=None,
            causal=False,
        )
        attn_output = self.shard_attention_prod(
            attentions.attention_outputs.reshape(*input_shape, -1), pre_projection=True
        )
        attn_output = self.shard_attention_prod(self.o_proj(attn_output))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
        )


class Llama4VisionMLP2(spx.Module):
    """Post-shuffle bias-free two-layer GELU MLP (``fc1 -> GELU -> fc2 -> GELU``)."""

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize post-shuffle Llama4 vision MLP."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.activation_fn = ACT2FN["gelu"]
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        linear_class = partial(
            ColumnParallelLinear,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )
        shuffled_width = round(config.hidden_size / config.pixel_shuffle_ratio**2)
        self.fc1 = linear_class(shuffled_width, config.projector_input_dim)
        self.fc2 = linear_class(config.projector_input_dim, config.projector_output_dim)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Apply ``GELU(fc2(GELU(fc1(x))))``."""
        return self.activation_fn(self.fc2(self.activation_fn(self.fc1(hidden_states))))


class Llama4VisionMLP(UngatedMLP):
    """Biased two-layer GELU MLP inside :class:`Llama4VisionEncoderLayer`."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _up_proj_class = ColumnParallelLinear
    _down_proj_class = ColumnParallelLinear
    _use_bias = True
    _act_attr_name = "activation_fn"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 vision MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            hidden_act="gelu",
            kernel_init=jax.nn.initializers.normal(0.01),
        )


class Llama4VisionEncoderLayer(spx.Module):
    """Pre-LayerNorm ViT block with 2-D RoPE attention and GELU MLP."""

    def __init__(
        self,
        config: Llama4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Llama4 vision encoder layer."""
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.self_attn = Llama4VisionAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.mlp = Llama4VisionMLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.input_layernorm = LayerNorm(
            num_features=config.hidden_size, epsilon=0.00001, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.post_attention_layernorm = LayerNorm(
            num_features=config.hidden_size, epsilon=0.00001, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ):
        """Apply pre-norm attention and GELU MLP residuals."""
        pm = self.config.runtime_sharding_resolver
        residual = hidden_states
        normed = apply_logical_sharding(
            self.input_layernorm(hidden_states), dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        attn_outputs = self.self_attn(normed, frequencies, output_attentions)
        hidden_states = residual + attn_outputs.attention_output
        mlp_in = self.post_attention_layernorm(hidden_states)
        mlp_out = (
            blockwise_ffn(self.mlp, mlp_in, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(mlp_in)
        )
        hidden_states = apply_logical_sharding(
            hidden_states + mlp_out, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        return EncoderLayerOutput(hidden_states=hidden_states, attention_weight=attn_outputs.attention_weight)


class Llama4VisionEncoder(BaseViTEncoder):
    """Scan-friendly stack of :class:`Llama4VisionEncoderLayer` blocks."""

    _layer_class = Llama4VisionEncoderLayer
    _layer_takes_layer_idx = True
    _scan_scope = "vision"

    def forward(
        self,
        hidden_states: jax.Array,
        frequencies: jax.Array,
        attention_mask: jax.Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Run all vision encoder layers with shared 2-D RoPE frequencies."""
        del attention_mask
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        def _layer_loop(encoder_layer, carry):
            hs, es, aa, idx = carry
            if output_hidden_states:
                assert es is not None
                es = (*es, hs)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = encoder_layer(
                    hidden_states=hs, output_attentions=output_attentions, frequencies=frequencies
                )
            if output_attentions:
                assert aa is not None
                aa = (*aa, layer_outputs.attention_weight)
            hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
            return hs, es, aa, idx + 1

        hidden_states, encoder_states, all_attentions, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, encoder_states, all_attentions, 0),
            trace=output_hidden_states
            or output_attentions
            or not self.config.scan_layers
            or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        if output_hidden_states:
            assert encoder_states is not None
            encoder_states = (*encoder_states, hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions)


class Llama4UnfoldConvolution(spx.Module):
    """Im2col-style patchify stem using ``conv_general_dilated_patches`` + linear."""

    def __init__(
        self,
        config: Llama4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize unfold patch projection."""
        patch_size_val = config.patch_size
        self.kernel_size: tuple[int, int] = (
            (patch_size_val, patch_size_val) if isinstance(patch_size_val, int) else patch_size_val
        )
        self.stride = (config.patch_size, config.patch_size) if isinstance(config.patch_size, int) else config.patch_size
        self.num_channels: int = config.num_channels
        self.hidden_size: int = config.hidden_size
        self.linear = ColumnParallelLinear(
            in_features=self.num_channels * self.kernel_size[0] * self.kernel_size[1],
            out_features=self.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jax.Array:
        """Unfold NCHW images into patches and linearly embed each patch."""
        batch_size = hidden_states.shape[0]
        patches = jax.lax.conv_general_dilated_patches(
            lhs=jnp.transpose(hidden_states, (0, 2, 3, 1)),
            filter_shape=self.kernel_size,
            window_strides=self.stride,
            padding="VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        return self.linear(jnp.reshape(patches, (batch_size, patches.shape[1] * patches.shape[2], -1)))


@register_module(TaskType.BASE_VISION, config=Llama4VisionConfig, model_type="llama4_vision_model")
@register_module(TaskType.BASE_MODULE, config=Llama4VisionConfig, model_type="llama4_vision_model")
@register_module(TaskType.BASE_VISION, config=Llama4VisionConfig, model_type="llama4_vision")
@register_module(TaskType.BASE_MODULE, config=Llama4VisionConfig, model_type="llama4_vision")
class Llama4VisionModel(EasyDeLBaseModule):
    """Llama4 ViT vision tower: unfold patchify, trailing CLS, 2-D RoPE encoder, and pixel-shuffle adapter."""

    def __init__(
        self,
        config: Llama4VisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 vision model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.hidden_size = config.hidden_size
        self.num_channels = config.num_channels
        self.num_patches = (self.image_size // self.patch_size) ** 2 + 1
        self.scale = config.hidden_size**-0.5

        self.patch_embedding = Llama4UnfoldConvolution(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.class_embedding = ArrayParam.bound(
            shape=(self.hidden_size,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": self.scale},
            key=rngs.parameters,
        )
        self.positional_embedding_vlm = ArrayParam.bound(
            shape=(self.num_patches, self.hidden_size),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": self.scale},
            key=rngs.parameters,
        )
        self.layernorm_pre = LayerNorm(
            num_features=self.hidden_size, epsilon=0.00001, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.layernorm_post = LayerNorm(
            num_features=self.hidden_size, epsilon=0.00001, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.model = Llama4VisionEncoder(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.vision_adapter = Llama4VisionPixelShuffleMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.vision_idx = self.config.image_size // self.config.patch_size

    def forward(
        self,
        pixel_values: jax.Array,
        attention_mask: jax.Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Encode image tiles into pixel-shuffled vision features."""
        del attention_mask
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        batch_tiles = pixel_values.shape[0]
        hidden_states = self.patch_embedding(pixel_values)
        _, num_patches, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(batch_tiles, num_patches, hidden_dim)
        class_embedding = jnp.broadcast_to(self.class_embedding.value, (hidden_states.shape[0], 1, hidden_dim))
        hidden_states = jnp.concatenate([hidden_states, class_embedding], axis=1)
        hidden_states = self.layernorm_pre(
            hidden_states.reshape(batch_tiles, 1, num_patches + 1, hidden_dim) + self.positional_embedding_vlm
        ).reshape(batch_tiles, -1, hidden_dim)
        output = self.model(
            hidden_states,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            frequencies=_vision_freqs(
                self.vision_idx, self.config.hidden_size, self.config.num_attention_heads, self.config.rope_theta
            ),
        )
        hidden_states = self.vision_adapter(self.layernorm_post(output.last_hidden_state)[:, :-1, :])
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=output.hidden_states if output_hidden_states else None,
            attentions=output.attentions,
        )

    def get_encoder(self):
        """Return ``self`` as the vision encoder."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the unfold patch embedding layer."""
        return self.patch_embedding


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Llama4Config, model_type="llama4")
class Llama4ForConditionalGeneration(BaseVisionLanguageModule[Llama4ForCausalLM, Llama4Config]):  # type: ignore
    """End-to-end Llama4 vision-language model pairing :class:`Llama4VisionModel` with :class:`Llama4ForCausalLM`."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "llama4"
    _config_class = Llama4Config
    _auto_register = False
    _supports_video = True
    _uses_mrope = False

    _vision_tower_name = "vision_model"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Llama4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Llama4 vision-language model."""
        language_model = Llama4ForCausalLM(
            config=config.get_text_config(), dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=language_model,
            base_model_name="language_model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=getattr(config, "vision_feature_layer", -1),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", "default"),
            image_token_index=getattr(config, "image_token_id", None),
            video_token_index=getattr(config, "video_token_id", None),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            create_lm_head=False,
            lm_head_bias=False,
        )
        self.vision_model = Llama4VisionModel(
            config=config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.multi_modal_projector = Llama4MultiModalProjector(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.vocab_size = config.get_text_config().vocab_size
        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1

    def get_image_features(self, pixel_values: Array, **kwargs) -> Array:
        """Extract vision features from ``vision_model``."""
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self.vision_model(pixel_values, output_hidden_states=False, **kwargs).last_hidden_state

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        **kwargs,
    ) -> Array:
        """Embed text tokens and merge projected image features at placeholder positions."""
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        image_token_id = self.config.image_token_id
        llm_input_ids = (
            jnp.where(input_ids == image_token_id, 0, input_ids) if image_token_id >= self.vocab_size else input_ids
        )
        inputs_embeds = super().compute_embedding(llm_input_ids)
        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values, **kwargs)
        if image_features is not None:
            projected = self.multi_modal_projector(image_features.reshape(-1, image_features.shape[-1])).astype(
                inputs_embeds.dtype
            )
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=projected,
                placeholder_token_id=image_token_id,
            )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        apply_lm_head: bool = True,
    ):
        """Run Llama4 multimodal forward pass and return :class:`Llama4CausalLMOutputWithPast`."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if pixel_values is not None and input_ids is None:
            raise ValueError("`input_ids` must be provided when `pixel_values` is not None.")
        image_features = self.get_image_features(pixel_values) if pixel_values is not None else None
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(input_ids, image_features=image_features)
        outputs = self.language_model(
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            apply_lm_head=apply_lm_head,
        )
        return Llama4CausalLMOutputWithPast(
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=getattr(outputs, "last_hidden_state", None),
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
            router_logits=getattr(outputs, "router_logits", None),
            aux_loss=getattr(outputs, "aux_loss", None),
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Initialize KV cache via ``language_model``."""
        return self.language_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ):
        """Prepare generation inputs including ``pixel_values``."""
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs["pixel_values"] = pixel_values
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance generation state and strip one-shot ``pixel_values``."""
        model_kwargs = self.language_model.update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("pixel_values", None)
        return model_kwargs

    def get_encoder(self):
        """Return the vision tower."""
        return self.vision_model

    def get_decoder(self):
        """Return the text decoder."""
        return self.language_model.get_decoder()

    def get_lm_head(self):
        """Return the language model head."""
        return self.language_model.get_lm_head()

    def get_embedding(self):
        """Return the token embedding layer."""
        return self.language_model.get_embedding()

    def get_vision_tower(self) -> spx.Module:
        """Return the vision tower."""
        return self.vision_model

    def get_projector(self) -> spx.Module:
        """Return the multimodal projector."""
        return self.multi_modal_projector

    def get_language_model(self) -> spx.Module:
        """Return the language model backbone."""
        return self.language_model
