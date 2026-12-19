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
"""MiniMax M3 VL model implementation (3-D RoPE CLIP tower + MoE/sparse-indexer decoder)."""

import typing as tp
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    DecoderLayerOutput,
    ModelOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    MoeFusedHooks,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RowParallelLinear,
    RowParallelMoELinear,
    dense_gate_up_layout,
    dense_qkv_layout,
    gated_mlp_forward,
    moe_down_projection_reform_param,
    moe_fused_gate_up_reform_param,
    split_fused_gate_up_projection,
    swiglu_oai,
)
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule, UnifiedAttention
from easydel.layers.attention._unified import resolve_dense_encoder_attn_mechanism, run_dense_encoder_attention
from easydel.layers.embeddings._vision import VisionPatchEmbed as Qwen2VLPatchEmbed
from easydel.layers.indexer import BlockMaxIndexer, BlockMaxIndexerConfig, warn_unsupported_scoring_kernel
from easydel.layers.indexer._block_max import block_sparse_attention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.moe import TopKRouter, moe_group_topk_select
from easydel.layers.norms import LayerNorm, RMSNorm
from easydel.layers.rotary import apply_rope_split_half, vision_grid_position_ids
from easydel.modules._base import BaseCausalLMModule, BaseVisionLanguageModule
from easydel.modules._base.decoder_model import BaseDecoderModel

from .minimax_m3_vl_configuration import MiniMaxM3VLConfig, MiniMaxM3VLTextConfig, MiniMaxM3VLVisionConfig

_SPARSE_CACHE_ERROR = (
    "MiniMax M3 sparse-attention layers ('minimax_m3_sparse' in config.layer_types) do not support "
    "KV-cache decoding yet: the Lightning Indexer's key history is not cached. Run stateless forwards "
    "or use a full-attention configuration."
)


class MiniMaxM3VLRMSNorm(RMSNorm):
    """Gemma-style ``(1 + w)`` RMSNorm computed in fp32 with zero-initialized weights."""

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        param_dtype: jnp.dtype = jnp.float32,
        dim: int | None = None,
        epsilon: float | None = None,
    ):
        """Initialize MiniMax-M3-VL RMSNorm."""
        super().__init__(
            config.hidden_size if dim is None else dim,
            eps=config.rms_norm_eps if epsilon is None else epsilon,
            dtype=param_dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
            output_dtype=param_dtype,
        )


_swiglu_oai = swiglu_oai


def _apply_partial_rotary(x: Array, cos: Array, sin: Array) -> Array:
    """Rotate leading ``cos.shape[-1]`` channels using non-interleaved split-half RoPE."""
    return apply_rope_split_half(x, cos, sin, unsqueeze_dim=None, compute_dtype=None)


def _gather_cos_sin(
    frequencies: Array,
    position_ids: Int[Array, "batch seq_len"],
    width: int | None = None,
) -> tuple[Array, Array]:
    """Gather HF-layout duplicated ``(cos, sin)`` tables from an EasyDeL frequency cache."""
    freq = frequencies.value if hasattr(frequencies, "value") else frequencies
    cos_half, sin_half = jnp.split(freq[position_ids].astype(jnp.float32), 2, axis=-1)
    cos = jnp.concatenate([cos_half, cos_half], axis=-1)
    sin = jnp.concatenate([sin_half, sin_half], axis=-1)
    if width is not None:
        cos, sin = cos[..., :width], sin[..., :width]
    return cos, sin


class MiniMaxM3VLDenseMLP(spx.Module):
    """Dense clamped SwiGLU-OAI MLP (also used as the shared expert in MoE layers)."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        intermediate_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize dense SwiGLU-OAI MLP."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.fused_act_name = "swiglu_oai"
        self.fused_act_params = (float(config.swiglu_alpha), float(config.swiglu_limit))
        intermediate_size = intermediate_size if intermediate_size is not None else config.dense_intermediate_size
        kernel_init = jax.nn.initializers.normal(config.initializer_range)
        self.gate_up_proj = ColumnParallelLinear(
            config.hidden_size,
            (intermediate_size, intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
            layout=dense_gate_up_layout(intermediate_size, source_is_fused=True),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Return checkpoint-reform rules for pre-fused ``gate_up_proj``."""
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config, include_bias=False)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jnp.ndarray:
        """Apply clamped SwiGLU-OAI feed-forward transformation."""
        return gated_mlp_forward(self, hidden_states)


class MiniMaxM3VLExperts(spx.Module):
    """Stacked routed-expert clamped SwiGLU-OAI MLPs for MoE layers."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize expert bank."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        kernel_init = jax.nn.initializers.normal(config.initializer_range)
        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=config.hidden_size,
            out_features=2 * config.intermediate_size,
            rngs=rngs,
            kernel_init=kernel_init,
            use_bias=False,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=config.intermediate_size,
            out_features=config.hidden_size,
            rngs=rngs,
            use_bias=False,
            kernel_init=kernel_init,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Return reform rules for HF stacked expert tensors."""
        return {**moe_fused_gate_up_reform_param(config=self.config), **moe_down_projection_reform_param()}

    def forward(
        self,
        hidden_states: Float[Array, "tokens hidden_dim"],
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply clamped SwiGLU-OAI through grouped experts."""
        gate, up = split_fused_gate_up_projection(
            self.gate_up_proj(hidden_states, group_sizes, sorted_experts), config=self.config
        )
        intermediate = _swiglu_oai(gate, up, alpha=self.swiglu_alpha, limit=self.swiglu_limit)
        return self.down_proj(intermediate, group_sizes, sorted_experts)


class MiniMaxM3VLTopKRouter(TopKRouter):
    """Router projection with fp32 ``e_score_correction_bias`` buffer."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax-M3-VL router."""
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.num_local_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=None,
            input_cast_mode="to_weight",
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.config = config


class MiniMaxM3VLSparseMoeBlock(BaseMoeModule):
    """Sigmoid bias-corrected top-k MoE block with an always-on shared SwiGLU-OAI expert."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize sparse MoE block."""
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
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = MiniMaxM3VLTopKRouter(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.experts = MiniMaxM3VLExperts(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.shared_experts = MiniMaxM3VLDenseMLP(
            config=config,
            intermediate_size=config.shared_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.moe_hooks = MoeFusedHooks(
            normalize_gate_logits=lambda x: x,
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=config.num_local_experts,
                score_fn="sigmoid",
                e_score_correction_bias=None,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=config.routed_scaling_factor,
                norm_eps=0.0,
            ),
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Route tokens through experts and add the shared expert."""
        hooks = self.moe_hooks.replace(
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=self.config.num_local_experts,
                score_fn="sigmoid",
                e_score_correction_bias=self.gate.e_score_correction_bias.value,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=self.routed_scaling_factor,
                norm_eps=0.0,
            )
        )
        alpha, limit = self.experts.swiglu_alpha, self.experts.swiglu_limit
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            ffn_activation=lambda w0, w1: _swiglu_oai(w0, w1, alpha=alpha, limit=limit),
            hooks=hooks,
            shared_expert=self.shared_experts,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class MiniMaxM3VLIndexer(BlockMaxIndexer):
    """MiniMax norm/RoPE adapter for grouped max-pooled block selection."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax block-max Lightning Indexer."""
        super().__init__(
            BlockMaxIndexerConfig(
                hidden_size=config.hidden_size,
                num_heads=config.index_n_heads,
                head_dim=config.index_head_dim,
                block_size=config.index_block_size,
                topk_blocks=config.index_topk_blocks,
                local_blocks=config.index_local_blocks,
                initializer_range=config.initializer_range,
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            norm_factory=partial(MiniMaxM3VLRMSNorm, config, param_dtype=param_dtype, dim=config.index_head_dim),
            gather_cos_sin=_gather_cos_sin,
            apply_rotary=_apply_partial_rotary,
        )
        self.mesh_source = config
        self.config = config
        warn_unsupported_scoring_kernel(config, "MiniMax-M3 block-max")


class MiniMaxM3VLAttention(UnifiedAttention):
    """GQA with Gemma-style Q/K norm, partial RoPE, and optional Lightning block-sparse indexer."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize MiniMax M3 attention layer."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=None,
            use_qk_norm=True,
        )
        self.layer_idx = layer_idx
        self.is_sparse = config.layer_types[layer_idx] == "minimax_m3_sparse"
        self.indexer = (
            MiniMaxM3VLIndexer(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
            if self.is_sparse
            else None
        )

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        del dtype, rngs
        return MiniMaxM3VLRMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        del dtype, rngs
        return MiniMaxM3VLRMSNorm(config, param_dtype=param_dtype, dim=self.head_dim)

    def _postprocess_qkv(self, query_states, key_states, value_states):
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states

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
        alibi: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Dispatch to standard GQA or stateless block-sparse Lightning Indexer attention."""
        if self.indexer is None:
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
        if shared_global_kv is not None or return_shared_kv:
            raise NotImplementedError(
                "MiniMaxM3VLAttention sparse indexer layers ('minimax_m3_sparse') do not support "
                "loop_kv_cache_mode='hybrid_sliding_window'; use loop_kv_cache_mode='separate'."
            )
        return self.forward_block_sparse(
            hidden_states, mask_info, position_ids, mode, cache_view, cache_metadata, output_attentions, frequencies
        )

    def forward_block_sparse(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> AttentionLayerOutput:
        """Stateless block-sparse attention driven by :class:`MiniMaxM3VLIndexer`."""
        if cache_view is not None:
            raise NotImplementedError(
                "MiniMax M3 sparse-attention layers do not support KV-cache decoding yet; "
                "run stateless forwards (past_key_values=None) or use a full-attention config."
            )
        batch_size, sequence_length = hidden_states.shape[:2]
        q_segment_ids = mask_info.q_segment_ids if mask_info is not None else None
        kv_segment_ids = mask_info.kv_segment_ids if mask_info is not None else None
        if q_segment_ids is not None and q_segment_ids.ndim == 3:
            q_segment_ids = q_segment_ids[:, 0, :]
        if kv_segment_ids is not None and kv_segment_ids.ndim == 3:
            kv_segment_ids = kv_segment_ids[:, 0, :]
        has_custom_4d_mask = (
            mask_info is not None
            and getattr(mask_info, "_attention_mask", None) is not None
            and not getattr(mask_info, "padding_only", False)
        )
        is_packed = mask_info is not None and not getattr(mask_info, "padding_only", False) and q_segment_ids is not None

        query_states, key_states, value_states = self._preprocess_qkv(*self._project_qkv(hidden_states))
        query_states = query_states.reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        key_states = key_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        query_states, key_states, value_states = self.apply_qkv_shardings(
            *self._postprocess_qkv(query_states, key_states, value_states)
        )
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        if output_attentions or has_custom_4d_mask:
            block_bias = self.indexer.compute_block_bias(
                hidden_states,
                position_ids,
                frequencies,
                num_attention_heads=self.num_heads,
                bias_dtype=jnp.promote_types(self.dtype, jnp.float32),
                segment_ids=q_segment_ids if is_packed else None,
            )
            key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
            )
            attentions = self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=block_bias,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=self.causal,
                output_attentions=output_attentions,
            )
            attention_outputs = attentions.attention_outputs
            attention_weights = attentions.attention_weights if output_attentions else None
        else:
            block_selection = self.indexer.select_blocks(
                hidden_states, position_ids, frequencies, segment_ids=q_segment_ids if is_packed else None
            )
            block_starts = jnp.where(block_selection.indices >= 0, block_selection.indices * self.indexer.block_size, -1)
            q_phys = jnp.broadcast_to(
                jnp.arange(sequence_length, dtype=jnp.int32)[None, :], (batch_size, sequence_length)
            )
            softmax_dtype = self.attention_performer.metadata.runtime_softmax_dtype
            attention_outputs = block_sparse_attention(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                block_starts=block_starts,
                block_size=self.indexer.block_size,
                softmax_scale=self.attention_performer.softmax_scale,
                causal=self.causal,
                q_positions=position_ids,
                kv_positions=position_ids if is_packed else None,
                q_phys_indices=q_phys,
                q_segment_ids=q_segment_ids,
                kv_segment_ids=kv_segment_ids,
                softmax_dtype=jnp.float32 if softmax_dtype is None else softmax_dtype,
                precision=self.precision,
            )
            attention_weights = None

        attn_output = self.shard_attention_prod(self._merge_heads(attention_outputs))
        attn_output = self.shard_attention_prod(checkpoint_name(self.output_projection(attn_output), "attn_output"))
        return AttentionLayerOutput(
            attention_output=attn_output, attention_weight=attention_weights, cache_view=cache_view
        )


class MiniMaxM3VLDecoderLayer(spx.Module):
    """Pre-norm MiniMax M3 decoder block with Gemma-style RMSNorm and dense/MoE FFN."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize decoder layer."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.self_attn = MiniMaxM3VLAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.is_full_attention = not self.self_attn.is_sparse
        self.is_moe = config.mlp_layer_types[layer_idx] == "sparse"
        self.mlp = (
            MiniMaxM3VLSparseMoeBlock(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            if self.is_moe
            else MiniMaxM3VLDenseMLP(
                config=config,
                intermediate_size=config.dense_intermediate_size,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        )
        self.input_layernorm = MiniMaxM3VLRMSNorm(config, param_dtype=param_dtype)
        self.post_attention_layernorm = MiniMaxM3VLRMSNorm(config, param_dtype=param_dtype)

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
        hidden_states = checkpoint_name(hidden_states + attn_outputs.attention_output, "residual")
        feed_forward_input = self.post_attention_layernorm(hidden_states)

        router_logits = None
        if self.is_moe:
            feed_forward_hidden_states, router_logits = self.mlp(feed_forward_input)
        elif self.config.use_scan_mlp:
            feed_forward_hidden_states = blockwise_ffn(self.mlp, feed_forward_input, self.config.scan_mlp_chunk_size)
        else:
            feed_forward_hidden_states = self.mlp(feed_forward_input)

        hidden_states = checkpoint_name(hidden_states + feed_forward_hidden_states, "residual")
        decoder_out = DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=MiniMaxM3VLTextConfig, model_type="minimax_m3_vl_text")
class MiniMaxM3VLTextModel(BaseDecoderModel):
    """MiniMax M3 text decoder trunk."""

    _layer_class = MiniMaxM3VLDecoderLayer
    _output_router_logits_supported = True
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def _build_norm(self, config: MiniMaxM3VLTextConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        del dtype, rngs
        return MiniMaxM3VLRMSNorm(config, param_dtype=param_dtype)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> MoeModelOutput:
        """Run MiniMax M3 text decoder and return :class:`MoeModelOutput`."""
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

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Initialize KV cache (disallowed when sparse indexer layers are configured)."""
        if any(t == "minimax_m3_sparse" for t in self.config.layer_types):
            raise NotImplementedError(_SPARSE_CACHE_ERROR)
        return super().init_cache(batch_size, max_length, starts, shardings, pad_token_id)


@register_module(TaskType.CAUSAL_LM, config=MiniMaxM3VLTextConfig, model_type="minimax_m3_vl_text")
class MiniMaxM3VLForCausalLM(BaseCausalLMModule[MiniMaxM3VLTextModel, MiniMaxM3VLTextConfig]):  # type: ignore
    """MiniMax M3 text decoder with language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "minimax_m3_vl_text"
    _config_class = MiniMaxM3VLTextConfig
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax M3 causal LM."""
        super().__init__(
            config=config,
            base_model_class=MiniMaxM3VLTextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Initialize KV cache (disallowed when sparse indexer layers are configured)."""
        if any(t == "minimax_m3_sparse" for t in self.config.layer_types):
            raise NotImplementedError(_SPARSE_CACHE_ERROR)
        return super().init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Run MiniMax M3 causal LM forward pass."""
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


def _vision_rope_tables(
    grid_thw,
    head_dim: int,
    theta: float,
    spatial_merge_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3-D (T/H/W) rotary ``(cos, sin)`` tables for MiniMax M3 vision patches."""
    grid_thw = np.asarray(grid_thw)
    axis_dim = 2 * (((2 * (head_dim // 2)) // 3) // 2)
    inv_freq = 1.0 / (theta ** (np.arange(0, axis_dim, 2, dtype=np.float32) / axis_dim))
    hw_coords = vision_grid_position_ids(grid_thw, spatial_merge_size)
    t_coords = np.concatenate([np.repeat(np.arange(t), h * w) for t, h, w in grid_thw.tolist()], axis=0)
    coords = np.concatenate([t_coords[:, None], hw_coords], axis=-1).astype(np.float32)
    freqs = (coords[:, :, None] * inv_freq[None, None, :]).reshape(coords.shape[0], -1)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb), np.sin(emb)


class MiniMaxM3VLVisionAttention(AttentionModule):
    """Biased CLIP-style vision self-attention with 3-D rotary embeddings."""

    def __init__(
        self,
        config: MiniMaxM3VLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax M3 vision attention."""
        super().__init__(config=config)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"hidden_size must be divisible by num_attention_heads (got `hidden_size`: {self.embed_dim} "
                f"and `num_attention_heads`: {self.num_heads})."
            )
        linear_class = partial(
            ColumnParallelLinear,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        qkv_layout = dense_qkv_layout(self.embed_dim, self.embed_dim)
        self.qkv_proj = linear_class(self.embed_dim, qkv_layout.segment_sizes, layout=qkv_layout)
        self.out_proj = linear_class(self.embed_dim, self.embed_dim)
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for ``qkv_proj``."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config, include_bias=True)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        position_embeddings: tuple[Array, Array],
    ) -> Array:
        """Apply bidirectional vision attention with 3-D partial RoPE."""
        qkv = checkpoint_name(self.qkv_proj(hidden_states), name="attn_qkv")
        query, key, value = self.qkv_proj.split(qkv, config=self.config)
        shape = (*hidden_states.shape[:2], self.num_heads, self.head_dim)
        query, key, value = query.reshape(shape), key.reshape(shape), value.reshape(shape)
        cos, sin = position_embeddings
        cos, sin = cos[None, :, None, :].astype(query.dtype), sin[None, :, None, :].astype(query.dtype)
        query, key = _apply_partial_rotary(query, cos, sin), _apply_partial_rotary(key, cos, sin)
        attentions = run_dense_encoder_attention(
            self.attention_performer,
            query_states=query,
            key_states=key,
            value_states=value,
            mask_info=None,
            causal=False,
            precision=self.precision,
        )
        attn_output = self.shard_attention_prod(
            attentions.attention_outputs.reshape(*hidden_states.shape[:2], self.embed_dim)
        )
        return self.shard_attention_prod(checkpoint_name(self.out_proj(attn_output), name="attn_output"))


class MiniMaxM3VLVisionMLP(UngatedMLP):
    """CLIP-style two-layer GELU MLP (``fc1``/``fc2``) for MiniMax M3 vision layers."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _up_proj_class = ColumnParallelLinear
    _down_proj_class = ColumnParallelLinear
    _use_bias = True
    _act_attr_name = "activation_fn"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)


class MiniMaxM3VLVisionEncoderLayer(spx.Module):
    """Pre-LayerNorm CLIP encoder layer with 3-D RoPE attention."""

    def __init__(
        self,
        config: MiniMaxM3VLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize vision encoder layer."""
        self.self_attn = MiniMaxM3VLVisionAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.mlp = MiniMaxM3VLVisionMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.layer_norm1 = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.layer_norm2 = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        position_embeddings: tuple[Array, Array],
    ) -> Array:
        """Apply pre-norm attention and MLP residuals."""
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), position_embeddings)
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


@register_module(TaskType.BASE_VISION, config=MiniMaxM3VLVisionConfig, model_type="minimax_m3_vl_vision")
class MiniMaxM3VLVisionModel(EasyDeLBaseModule):
    """MiniMax M3 VL vision tower: Conv3d patch embed + 3-D RoPE CLIP encoder."""

    config_class = MiniMaxM3VLVisionConfig

    def __init__(
        self,
        config: MiniMaxM3VLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax M3 VL vision tower."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = Qwen2VLPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.num_channels,
            embed_dim=config.hidden_size,
            precision=precision,
            dtype=dtype,
            param_dtype=param_dtype,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
        )
        self.pre_layrnorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        block = auto_remat(
            MiniMaxM3VLVisionEncoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList(
            [
                block(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.head_dim = config.hidden_size // config.num_attention_heads

    def forward(
        self,
        pixel_values: Float[Array, "num_patches patch_features"],
        grid_thw,
        output_hidden_states: bool = False,
    ) -> BaseModelOutput:
        """Encode flattened image/video patches with 3-D RoPE."""
        cos, sin = _vision_rope_tables(
            grid_thw,
            head_dim=self.head_dim,
            theta=self.config.rope_theta,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        position_embeddings = (jnp.asarray(cos, dtype=self.dtype), jnp.asarray(sin, dtype=self.dtype))
        hidden_states = self.pre_layrnorm(self.embeddings(pixel_values))[None, ...]
        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states = layer(hidden_states, position_embeddings)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)


class MiniMaxM3VLMultiModalProjector(spx.Module):
    """Two-stage GELU projector with ``spatial_merge_size**2`` patch merging."""

    def __init__(
        self,
        config: MiniMaxM3VLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize two-stage multimodal projector."""
        self.config = config
        text_hidden = config.text_config.hidden_size
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        linear_class = partial(
            ColumnParallelLinear,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.02),
        )
        self.linear_1 = linear_class(config.vision_config.hidden_size, config.projector_hidden_size)
        self.linear_2 = linear_class(config.projector_hidden_size, text_hidden)
        self.merge_linear_1 = linear_class(config.merged_hidden_size, config.projector_hidden_size)
        self.merge_linear_2 = linear_class(config.projector_hidden_size, text_hidden)
        self.act = ACT2FN["gelu"]
        self.merge_act = ACT2FN["gelu"]

    def forward(self, image_features: Float[Array, "num_patches vision_hidden"]) -> Array:
        """Project and spatially merge vision features into text tokens."""
        hidden_states = self.linear_2(self.act(self.linear_1(image_features)))
        hidden_states = hidden_states.reshape(hidden_states.shape[0] // (self.spatial_merge_size**2), -1)
        return self.merge_linear_2(self.merge_act(self.merge_linear_1(hidden_states)))


@auto_pytree
class MiniMaxM3VLModelOutputWithPast(ModelOutput):
    """Output bundle returned by :class:`MiniMaxM3VLModel`."""

    last_hidden_state: Array | None = None
    past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None
    router_logits: tuple[Array, ...] | None = None
    image_hidden_states: Array | None = None
    video_hidden_states: Array | None = None


@register_module(TaskType.VISION_LM, config=MiniMaxM3VLConfig, model_type="minimax_m3_vl")
class MiniMaxM3VLModel(EasyDeLBaseModule):
    """MiniMax M3 VL backbone: vision tower + patch-merge projector + MoE text decoder."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: MiniMaxM3VLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax M3 VL backbone."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.vision_tower = MiniMaxM3VLVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.multi_modal_projector = MiniMaxM3VLMultiModalProjector(
            config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.language_model = MiniMaxM3VLTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def get_image_features(self, pixel_values: Array, image_grid_thw=None, **kwargs) -> Array:
        """Encode and project image patches."""
        del kwargs
        return self.multi_modal_projector(
            self.vision_tower(pixel_values=pixel_values, grid_thw=image_grid_thw).last_hidden_state[0]
        )

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw=None, **kwargs) -> Array:
        """Encode and project video patches."""
        del kwargs
        return self.multi_modal_projector(
            self.vision_tower(pixel_values=pixel_values_videos, grid_thw=video_grid_thw).last_hidden_state[0]
        )

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        video_features: Array | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw=None,
        video_grid_thw=None,
        **kwargs,
    ) -> Array:
        """Embed text tokens and merge projected image/video features at placeholder positions."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        vocab_size = self.config.get_text_config().vocab_size
        image_token_index = self.config.image_token_index
        video_token_index = self.config.video_token_index
        llm_input_ids = input_ids
        if image_token_index >= vocab_size:
            llm_input_ids = jnp.where(llm_input_ids == image_token_index, 0, llm_input_ids)
        if video_token_index >= vocab_size:
            llm_input_ids = jnp.where(llm_input_ids == video_token_index, 0, llm_input_ids)
        inputs_embeds = super().compute_embedding(llm_input_ids)
        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values, image_grid_thw=image_grid_thw)
        if video_features is None and pixel_values_videos is not None:
            video_features = self.get_video_features(pixel_values_videos, video_grid_thw=video_grid_thw)
        for feats, placeholder in ((image_features, image_token_index), (video_features, video_token_index)):
            if feats is not None:
                inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=feats.reshape(-1, feats.shape[-1]).astype(inputs_embeds.dtype),
                    placeholder_token_id=placeholder,
                )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw=None,
        video_grid_thw=None,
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
        **lm_kwargs,
    ) -> MiniMaxM3VLModelOutputWithPast:
        """Run multimodal backbone forward pass."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if (pixel_values is not None or pixel_values_videos is not None) and input_ids is None:
            raise ValueError("`input_ids` must be provided when pixel inputs are given.")
        image_features = (
            self.get_image_features(pixel_values, image_grid_thw=image_grid_thw) if pixel_values is not None else None
        )
        video_features = (
            self.get_video_features(pixel_values_videos, video_grid_thw=video_grid_thw)
            if pixel_values_videos is not None
            else None
        )
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids, image_features=image_features, video_features=video_features
            )
        outputs = self.language_model(
            input_ids=None,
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
            **lm_kwargs,
        )
        return MiniMaxM3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_hidden_states=image_features,
            video_hidden_states=video_features,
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
        pixel_values_videos: Array | None = None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ):
        """Prepare generation inputs including image/video tensors and grids."""
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs["pixel_values"] = pixel_values
        model_inputs["pixel_values_videos"] = pixel_values_videos
        model_inputs["image_grid_thw"] = image_grid_thw
        model_inputs["video_grid_thw"] = video_grid_thw
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance generation state and strip one-shot image/video inputs."""
        model_kwargs = self.language_model.update_inputs_for_generation(model_outputs, model_kwargs)
        for key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
            model_kwargs.pop(key, None)
        return model_kwargs

    def get_encoder(self):
        """Return the vision tower."""
        return self.vision_tower

    def get_decoder(self):
        """Return the text decoder."""
        return self.language_model.get_decoder()

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since the backbone has no LM head."""
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Return the text embedding layer."""
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=MiniMaxM3VLConfig, model_type="minimax_m3_vl")
class MiniMaxM3VLForConditionalGeneration(BaseVisionLanguageModule[MiniMaxM3VLModel, MiniMaxM3VLConfig]):  # type: ignore
    """MiniMax M3 VL model with LM head for multimodal conditional generation."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "minimax_m3_vl"
    _config_class = MiniMaxM3VLConfig
    _auto_register = False
    _supports_video = True
    _uses_mrope = False

    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"
    loss_type = "ForCausalLM"
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: MiniMaxM3VLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MiniMax M3 VL conditional generation model."""
        super().__init__(
            config=config,
            base_model_class=MiniMaxM3VLModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=config.image_token_index,
            video_token_index=config.video_token_index,
            spatial_merge_size=config.vision_config.spatial_merge_size,
            router_aux_loss_coef=getattr(config.text_config, "router_aux_loss_coef", None),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            lm_head_bias=False,
        )
        self.vocab_size = config.text_config.vocab_size

    @property
    def vision_tower(self):
        """Return the vision tower from the base model."""
        return self.base_model.vision_tower

    @property
    def multi_modal_projector(self):
        """Return the multimodal projector from the base model."""
        return self.base_model.multi_modal_projector

    @property
    def language_model(self):
        """Return the text decoder from the base model."""
        return self.base_model.language_model

    def get_image_features(self, pixel_values: Array, image_grid_thw=None, **kwargs):
        """Extract projected image features via the base model."""
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw=image_grid_thw)

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw=None, **kwargs):
        """Extract projected video features via the base model."""
        del kwargs
        return self.base_model.get_video_features(pixel_values_videos, video_grid_thw=video_grid_thw)

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Compute multimodal embeddings via the base model."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run MiniMax M3 VL conditional generation forward pass."""
        del kwargs
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        lm_logits = self.apply_logit_cap(self.compute_lm_logits(hidden_states)) if apply_lm_head else None
        return VLMCausalLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_hidden_states=outputs.image_hidden_states,
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Initialize KV cache via the backbone."""
        return self.base_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)


__all__ = [
    "MiniMaxM3VLForCausalLM",
    "MiniMaxM3VLForConditionalGeneration",
    "MiniMaxM3VLModel",
    "MiniMaxM3VLTextModel",
    "MiniMaxM3VLVisionModel",
]
