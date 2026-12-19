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

"""GLM-MoE-DSA (MLA + Dynamic Sparse Attention indexer + grouped MoE) implementation."""

from collections.abc import Iterable
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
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
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeModelOutput, SparseDecoderLayerOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers.attention import DeepSeekSparseAttention
from easydel.layers.indexer import (
    IndexerLayerNorm,
    TokenIndexer,
    TokenIndexerConfig,
    warn_unsupported_scoring_kernel,
)
from easydel.modules._base import BaseCausalLMModule, TransformerDecoderLayer
from easydel.modules.deepseek_v2.modeling_deepseek import (
    _create_expanded_mla_ragged_cache_config,
    _MLADecoderModelBase,
)
from easydel.modules.glm4_moe_lite.modeling_glm4_moe_lite import (
    Glm4MoeLiteMLP,
    Glm4MoeLiteMLPStack,
    Glm4MoeLiteMoE,
    Glm4MoeLiteTopKRouter,
)

from .glm_moe_dsa_configuration import GlmMoeDsaConfig

logger = get_logger(__name__)

# Public family name, shared with the common implementation.
GlmMoeDsaLayerNorm = IndexerLayerNorm


class GlmMoeDsaMLP(Glm4MoeLiteMLP):
    """Dense gated MLP used in dense GLM-MoE-DSA layers and as shared experts."""


class GlmMoeDsaMLPStack(Glm4MoeLiteMLPStack):
    """Stacked SwiGLU MoE expert bank for GLM-MoE-DSA."""


class GlmMoeDsaTopKRouter(Glm4MoeLiteTopKRouter):
    """fp32 router projection for GLM-MoE-DSA grouped top-k expert selection."""


class GlmMoeDsaMoE(Glm4MoeLiteMoE):
    """Grouped top-k sparse MoE block with optional shared experts for GLM-MoE-DSA."""

    _gate_class = GlmMoeDsaTopKRouter
    _experts_class = GlmMoeDsaMLPStack
    _shared_expert_class = GlmMoeDsaMLP


class GlmMoeDsaIndexer(TokenIndexer):
    """GLM-MoE-DSA config/norm adapter for the operation-backed token indexer."""

    def __init__(
        self,
        config: GlmMoeDsaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the GLM-MoE-DSA token indexer."""
        super().__init__(
            TokenIndexerConfig(
                hidden_size=config.hidden_size,
                q_input_dim=config.q_lora_rank if config.q_lora_rank is not None else config.hidden_size,
                num_heads=config.index_n_heads,
                head_dim=config.index_head_dim,
                topk=config.index_topk,
                rope_dim=config.qk_rope_head_dim,
                rope_interleave=bool(getattr(config, "indexer_rope_interleave", False)),
                initializer_range=config.initializer_range,
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            base_config=config,
            norm_factory=partial(
                IndexerLayerNorm, config.index_head_dim, eps=1e-6, rngs=rngs, dtype=dtype, param_dtype=param_dtype
            ),
        )
        self.config = config
        warn_unsupported_scoring_kernel(config, "GLM-MoE-DSA token")


class GlmMoeDsaAttention(DeepSeekSparseAttention):
    """Split-RoPE MLA restricted by the per-token :class:`GlmMoeDsaIndexer`."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "mla_q_proj": "q_proj",
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
        "output_projection": "o_proj",
    }

    def _create_indexer(self, config, dtype, param_dtype, precision, rngs) -> GlmMoeDsaIndexer:
        return GlmMoeDsaIndexer(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _mla_norm_eps(self, config) -> float:
        del config
        return 1e-6


class GlmMoeDsaDecoderLayer(TransformerDecoderLayer):
    """Pre-norm MLA+DSA decoder layer with per-layer dense/sparse FFN schedule."""

    _attn_class = GlmMoeDsaAttention

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        is_sparse = (
            config.mlp_layer_types is not None
            and config.mlp_layer_types[layer_idx] == "sparse"
            and config.n_routed_experts is not None
            and config.num_experts_per_tok is not None
        )
        cls = GlmMoeDsaMoE if is_sparse else GlmMoeDsaMLP
        return cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: tuple[Array, Array] | None = None,
        previous_topk_indices: Array | None = None,
        return_topk_indices: bool = False,
    ) -> DecoderLayerOutput:
        """Execute pre-norm MLA+DSA attention and dense/MoE FFN."""
        residual = hidden_states
        hidden_states = self._apply_hidden_sharding(self.input_layernorm(hidden_states))
        if return_topk_indices:
            attn_outputs, topk_indices = self.self_attn.forward_mla(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                previous_topk_indices=previous_topk_indices,
                return_topk_indices=True,
            )
        else:
            attn_outputs = self.self_attn(
                hidden_states,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
            )
        hidden_states = residual + attn_outputs.attention_output

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.config.use_scan_mlp and isinstance(self.mlp, GlmMoeDsaMLP):
            feed_forward_hidden_states = blockwise_ffn(self.mlp, hidden_states, self.config.scan_mlp_chunk_size)
        else:
            feed_forward_hidden_states = self.mlp(hidden_states)
        router_logits = None
        if isinstance(feed_forward_hidden_states, tuple):
            feed_forward_hidden_states, router_logits = feed_forward_hidden_states
        hidden_states = self._apply_hidden_sharding(residual + feed_forward_hidden_states)

        result = SparseDecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
            router_logits=router_logits,
            indexer_aux_loss=attn_outputs.indexer_aux_loss,
        )
        return (result, topk_indices) if return_topk_indices else result


class _GlmMoeDsaIndexerCacheMixin:
    """Allocate position-aligned token indexer features with ordinary MLA KV."""

    def create_transformer_cache_config(self, batch_size, max_length, pad_token_id=None, layer_idx=None):
        """Retain standard geometry and request persistent float32 indexer keys."""
        config = super().create_transformer_cache_config(batch_size, max_length, pad_token_id, layer_idx)
        return config.replace(auxiliary_dim=self.config.get_text_config().index_head_dim)


@register_module(TaskType.BASE_MODULE, config=GlmMoeDsaConfig, model_type="glm_moe_dsa")
class GlmMoeDsaModel(_GlmMoeDsaIndexerCacheMixin, _MLADecoderModelBase):
    """GLM-MoE-DSA decoder backbone with MLA, DSA token indexing, and sparse MoE."""

    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = GlmMoeDsaDecoderLayer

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
        """Run the GLM-MoE-DSA backbone with shared-indexer and indexer aux-loss tracking."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids.astype("i4"))
        sequence_length = inputs_embeds.shape[1]
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError(
                f"Maximum Position Embedding Reached: {sequence_length} > {self.config.max_position_embeddings}."
            )

        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        all_router_logits = () if output_router_logits else None

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(self.config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        aux_active = not has_cache_views and self.config.indexer_aux_loss_coef > 0.0
        has_shared_indexers = "shared" in self.config.indexer_types
        trace_layers = self._layer_scan_trace(
            has_shared_indexers,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or bool(output_router_logits) or self.config.is_looped,
        )
        cache_views = views if trace_layers else None
        frequencies = self.frequencies

        if self.config.is_looped:
            if getattr(self.config, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window":
                raise NotImplementedError(
                    "GlmMoeDsaModel (MLA+DSA) does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                    "use loop_kv_cache_mode='separate'."
                )
            prev_topk = None
            indexer_aux = jnp.zeros((), dtype=jnp.float32) if aux_active else None

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                nonlocal prev_topk, indexer_aux
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        "GlmMoeDsaModel (MLA+DSA) does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                layer_outputs = block(
                    hidden_states=h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    frequencies=frequencies,
                    **({"previous_topk_indices": prev_topk, "return_topk_indices": True} if has_shared_indexers else {}),
                )
                if has_shared_indexers:
                    layer_outputs, prev_topk = layer_outputs
                if aux_active and layer_outputs.indexer_aux_loss is not None:
                    indexer_aux = indexer_aux + layer_outputs.indexer_aux_loss
                return layer_outputs

            hidden_states, all_hidden_states, all_attentions, all_router_logits = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not needs_trace_cache and not has_shared_indexers and not aux_active,
                scan_scope="text",
                output_hidden_states=bool(output_hidden_states),
                output_attentions=bool(output_attentions),
                output_router_logits=bool(output_router_logits),
            )
            indexer_aux_loss = indexer_aux if aux_active else None
        else:

            def _layer_loop(block, carry):
                if aux_active:
                    carry, indexer_aux = carry[:-1], carry[-1]
                if has_shared_indexers:
                    hs, cv, ah, aa, ar, idx, prev_topk = carry
                else:
                    hs, cv, ah, aa, ar, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = block(
                        hidden_states=hs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        frequencies=frequencies,
                        **(
                            {"previous_topk_indices": prev_topk, "return_topk_indices": True}
                            if has_shared_indexers
                            else {}
                        ),
                    )
                    if has_shared_indexers:
                        layer_outputs, prev_topk = layer_outputs
                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                if output_attentions:
                    aa = (*aa, layer_outputs.attention_weight)
                if output_router_logits and layer_outputs.router_logits is not None:
                    ar = (*ar, layer_outputs.router_logits)
                cv = self._layer_cache_view_update(
                    cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                )
                result = (hs, cv, ah, aa, ar, idx + 1)
                if has_shared_indexers:
                    result = (*result, prev_topk)
                if aux_active:
                    if layer_outputs.indexer_aux_loss is not None:
                        indexer_aux = indexer_aux + layer_outputs.indexer_aux_loss
                    result = (*result, indexer_aux)
                return result

            initial = (hidden_states, cache_views, all_hidden_states, all_attentions, all_router_logits, 0)
            if has_shared_indexers:
                initial = (*initial, None)
            if aux_active:
                initial = (*initial, jnp.zeros((), dtype=jnp.float32))
            final = self.layers.scan(_layer_loop, initial, trace=trace_layers, **self._layer_scan_kwargs("text"))
            hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = final[:6]
            indexer_aux_loss = final[-1] if aux_active else None

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            router_logits=all_router_logits,
            past_key_values=past_key_values,
            indexer_aux_loss=indexer_aux_loss,
        )


@register_module(TaskType.CAUSAL_LM, config=GlmMoeDsaConfig, model_type="glm_moe_dsa")
class GlmMoeDsaForCausalLM(_GlmMoeDsaIndexerCacheMixin, BaseCausalLMModule[GlmMoeDsaModel, GlmMoeDsaConfig]):  # type: ignore
    """GLM-MoE-DSA model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm_moe_dsa"
    _config_class = GlmMoeDsaConfig
    _base_model_class = GlmMoeDsaModel
    _router_aux_loss_coef_attr = "router_aux_loss_coef"
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def create_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create paged cache configuration for MLA or DSA-indexed MLA attention."""
        text_config = self.config.get_text_config()
        attn_mechanism = getattr(text_config, "attn_mechanism", None)
        mech_val = getattr(attn_mechanism, "value", attn_mechanism)
        kw = dict(
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        if str(mech_val) in ("multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"):
            return self._create_mla_ragged_page_cache_config(
                **kw,
                indexer_page_kwargs=dict(
                    indexer_key_dim=int(self.config.index_head_dim), indexer_gate_dim=0, indexer_kpool=1
                ),
            )
        return _create_expanded_mla_ragged_cache_config(self, **kw)

    def create_unified_attention_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        layer_indices: Iterable[int] | None = None,
        max_cache_tokens: int | None = None,
        num_hidden_layers_override: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create unified-attention cache configuration sized for MLA key width."""
        from easydel.caching import UnifiedAttentionCacheConfig

        text_config = self.config.get_text_config()
        q_head_dim = self.config.qk_nope_head_dim + self.config.qk_rope_head_dim
        if dtype is None:
            dtype = text_config.kvdtype
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        total_cache_layers = int(self.config.num_cache_layers)
        if num_hidden_layers_override is not None:
            num_hidden_layers = max(1, int(num_hidden_layers_override))
        elif layer_indices is not None:
            resolved_indices = [int(idx) for idx in layer_indices]
            num_hidden_layers = max(
                1,
                int(self._pp_stage_cache_layer_count(resolved_indices, total_layers=total_cache_layers))
                if hasattr(self, "_pp_stage_cache_layer_count")
                else len(resolved_indices),
            )
        else:
            num_hidden_layers = max(
                1,
                int(self._pp_stage_cache_layer_count(list(range(total_cache_layers)), total_layers=total_cache_layers))
                if hasattr(self, "_pp_stage_cache_layer_count")
                else total_cache_layers,
            )

        return UnifiedAttentionCacheConfig.create(
            mesh=self.mesh,
            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
            kvdtype=dtype,
            num_hidden_layers=num_hidden_layers,
            num_kv_heads=self.config.num_attention_heads,
            max_model_length=max_length,
            head_dim=q_head_dim,
            hbm_utilization=hbm_utilization,
            page_size=page_size,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )


__all__ = ["GlmMoeDsaForCausalLM", "GlmMoeDsaModel"]
