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

"""Spectrax implementation of GLM-5-Next (KDA linear + k-pool DSA/MLA sparse + mHC + MoE)."""

import functools
import typing
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    MLARaggedPagesCacheView,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.mixins.looping import materialize_missing_loop_state
from easydel.infra.modeling_outputs import (
    CausalLMOutput,
    DecoderLayerOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
    SparseDecoderLayerOutput,
)
from easydel.infra.sharding import is_mpmd_mesh
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    MoeFusedHooks,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    clamped_swiglu,
    dense_gate_up_layout,
    gated_mlp_forward,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import DeepSeekSparseAttention, dsa_segment_pool_scope
from easydel.layers.indexer import IndexerConfig, IndexerKind, SparseIndexer, resolve_index_scoring_kernel
from easydel.layers.linear_attention import KernelDeltaAttention, unnest_legacy_kda_forget_gate
from easydel.layers.moe import TopKRouter, moe_group_topk_select
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.layers.residual import (
    HyperStreamSharding,
    ManifoldHyperConnection,
    ManifoldHyperConnectionConfig,
    mean_hyper_head,
)
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map

from .glm5_next_configuration import LINEAR_ATTENTION_LAYER_TYPE, Glm5NextTextConfig

logger = get_logger(__name__)


class Glm5NextTextMLP(spx.Module):
    """Dense gated MLP with the GLM-5 clamped SwiGLU activation."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.hidden_size = hidden_size or config.hidden_size
        self.intermediate_size = intermediate_size or config.intermediate_size
        self.limit = float(config.swiglu_limit)
        if str(config.hidden_act).lower() in ("silu", "swish"):
            self.fused_act_name = "clamped_swiglu"
            self.fused_act_params = (self.limit,)
        init = jax.nn.initializers.normal(config.initializer_range)
        self.gate_up_proj = ColumnParallelLinear(
            self.hidden_size,
            (self.intermediate_size, self.intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=init,
            precision=precision,
            rngs=rngs,
            layout=dense_gate_up_layout(self.intermediate_size),
        )
        self.down_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=init,
            precision=precision,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Apply the clamped gated MLP transformation."""
        if getattr(self, "fused_act_name", None) is not None:
            return gated_mlp_forward(self, hidden_states)
        gate_up = checkpoint_name(self.gate_up_proj(hidden_states), "mlp_gate_up")
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        return checkpoint_name(
            self.down_proj(clamped_swiglu(gate, up, limit=self.limit, act_fn=self.act_fn)), "mlp_down"
        )


class Glm5NextTextExperts(spx.Module):
    """Stacked routed experts with clamped SwiGLU activation and split gate/up kernels."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.limit = float(config.swiglu_limit)
        if str(config.hidden_act).lower() in ("silu", "swish"):
            self.fused_act_name = "clamped_swiglu"
            self.fused_act_params = (self.limit,)
        moe_kwargs = dict(
            num_experts=self.num_experts,
            rngs=rngs,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.gate_proj = ColumnParallelMoELinear(
            in_features=self.hidden_size, out_features=self.intermediate_size, **moe_kwargs
        )
        self.up_proj = ColumnParallelMoELinear(
            in_features=self.hidden_size, out_features=self.intermediate_size, **moe_kwargs
        )
        self.down_proj = RowParallelMoELinear(
            in_features=self.intermediate_size, out_features=self.hidden_size, **moe_kwargs
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Split rules for HF fused ``gate_up_proj`` and transposed ``down_proj``."""
        intermediate_size = self.intermediate_size
        return {
            "gate_up_proj$": {
                "splits": [
                    {"name": "gate_proj.weight", "spliter": lambda x: x[:, :intermediate_size, :].permute(0, 2, 1)},
                    {"name": "up_proj.weight", "spliter": lambda x: x[:, intermediate_size:, :].permute(0, 2, 1)},
                ],
                "inverse_spliter": lambda torch, gate, up: torch.cat(
                    (gate.permute(0, 2, 1), up.permute(0, 2, 1)), dim=1
                ),
            },
            "down_proj$": {
                "splits": [{"name": "down_proj.weight", "spliter": lambda x: x.permute(0, 2, 1)}],
                "inverse_spliter": lambda torch, down: down.permute(0, 2, 1),
            },
        }

    def forward(self, hidden_states: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply clamped SwiGLU expert FFN over grouped tokens."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate = checkpoint_name(self.gate_proj(hidden_states, group_sizes, sorted_experts), name="mlp_gate_up")
        up = checkpoint_name(self.up_proj(hidden_states, group_sizes, sorted_experts), name="mlp_gate_up")
        activated = clamped_swiglu(gate, up, limit=self.limit, act_fn=self.act_fn)
        return typing.cast(
            Array,
            apply_logical_sharding(
                checkpoint_name(self.down_proj(activated, group_sizes, sorted_experts), name="mlp_down"),
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            ),
        )


class Glm5NextTextTopKRouter(TopKRouter):
    """Routing gate for GLM-5 grouped sigmoid top-k expert selection."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.config = config
        self.n_routed_experts = config.n_routed_experts


class Glm5NextTextMoE(SharedExpertMoeBlock):
    """Grouped sigmoid top-k MoE block with clamped SwiGLU and shared experts for GLM-5."""

    _num_experts_attr = "n_routed_experts"
    _experts_class = Glm5NextTextExperts
    _gate_class = Glm5NextTextTopKRouter
    _gate_up_proj_attr = None
    _wi_proj_attr = "gate_proj"
    _wu_proj_attr = "up_proj"
    _down_proj_attr = "down_proj"
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = Glm5NextTextMLP
    _shared_expert_count_attr = "n_shared_experts"
    _shared_expert_optional = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        super()._post_init(config, dtype, param_dtype, precision, rngs)
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.group_topk_k = min(2, (config.n_routed_experts or 0) // max(config.n_group, 1))
        if not hasattr(self, "shared_experts"):
            self.shared_experts = None
        self.moe_hooks = MoeFusedHooks(normalize_gate_logits=lambda x: x)

    def _select_hook(self):
        """Bind grouped top-k selector to this layer's live ``e_score_correction_bias``."""
        return partial(
            moe_group_topk_select,
            n_routed_experts=self.n_routed_experts,
            score_fn="sigmoid",
            e_score_correction_bias=self.gate.e_score_correction_bias.value,
            n_group=self.config.n_group,
            topk_group=self.config.topk_group,
            group_topk_k=self.group_topk_k,
            group_score="topk_sum",
            norm_topk_prob=self.config.norm_topk_prob,
            routed_scaling_factor=self.config.routed_scaling_factor,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        *,
        post_write_gate: Float[Array, "batch seq_len hc"] | None = None,
    ) -> tuple[Array, Array]:
        """Route tokens through experts and shared experts, optionally fusing ``post_write_gate``."""
        hooks = self.moe_hooks.replace(select_hook=self._select_hook())
        limit = self.config.swiglu_limit
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            **self._extract_expert_kernels(self.experts),
            act_fn=self.experts.act_fn,
            ffn_activation=lambda gate, up: clamped_swiglu(gate, up, limit=limit, act_fn=self.experts.act_fn),
            hooks=hooks,
            shared_expert=self.shared_experts,
            post_write_gate=post_write_gate,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Glm5NextHyperConnection(ManifoldHyperConnection):
    """GLM-5 configuration adapter for shared manifold hyper-connections."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            ManifoldHyperConnectionConfig.from_model_config(config),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            mesh_source=config,
        )
        self.config = config


def _hc_head_collapse(hidden_streams: Float[Array, "batch seq hc hidden"]) -> Array:
    """Collapse mHC streams to a single sequence with an unweighted mean."""
    return mean_hyper_head(hidden_streams)


class Glm5NextLinearAttention(KernelDeltaAttention):
    """GLM-5-Next KDA linear-attention layer with bounded forget gate and fused HF conv split."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config,
            layer_idx,
            dtype,
            param_dtype,
            precision,
            gate_lower_bound=config.linear_lower_bound,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Split HF's fused depthwise ``conv1d.weight`` into ``q/k/v_conv1d``."""
        qkv = self.key_dim
        return {
            "conv1d.weight$": {
                "splits": [
                    {"name": "q_conv1d.weight", "spliter": lambda x: x[:qkv].permute(2, 1, 0)},
                    {"name": "k_conv1d.weight", "spliter": lambda x: x[qkv : 2 * qkv].permute(2, 1, 0)},
                    {"name": "v_conv1d.weight", "spliter": lambda x: x[2 * qkv :].permute(2, 1, 0)},
                ],
                "inverse_spliter": lambda torch, q, k, v: torch.cat(
                    [q.permute(2, 1, 0), k.permute(2, 1, 0), v.permute(2, 1, 0)], dim=0
                ),
            },
        }


class Glm5NextIndexer(SparseIndexer):
    """GLM-5 k-pool DSA indexer on the unified :class:`SparseIndexer` layer."""

    _spx_scan_safe_static_fields: ClassVar[frozenset[str]] = frozenset({"layer_idx"})

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int = 0,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            IndexerConfig(
                kind=IndexerKind.POOL,
                index_n_heads=config.index_n_heads,
                index_head_dim=config.index_head_dim,
                index_topk=config.index_topk,
                hidden_size=config.hidden_size,
                q_input_dim=config.q_lora_rank if config.q_lora_rank is not None else config.hidden_size,
                score_activation="relu",
                head_reduction="weighted",
                query_source="q_lora",
                rope_style="none",
                norm_eps=1e-6,
                packed_state="key_gate_valid",
                stop_gradient=True,
                kpool_size=config.index_kpool,
                select_tail=config.index_kpool_always_select_tail,
                initializer_range=config.initializer_range,
                scoring_kernel=resolve_index_scoring_kernel(config.index_scoring_kernel),
            ),
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.mesh_source = config


class Glm5NextDSAAttention(DeepSeekSparseAttention):
    """GLM-5-Next DSA attention: NoPE MLA restricted by :class:`Glm5NextIndexer`."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
        "output_projection": "o_proj",
    }

    def _create_indexer(self, config, dtype, param_dtype, precision, rngs) -> Glm5NextIndexer:
        return Glm5NextIndexer(
            config=config, layer_idx=self.layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def _mla_softmax_scale(self, config) -> float:
        del config
        return self.q_head_dim**-0.5


class Glm5NextDecoderLayer(spx.Module):
    """Single GLM-5 decoder layer with KDA/DSA attention, dense/MoE FFN, and two mHC sites."""

    _spx_scan_safe_static_fields: ClassVar[frozenset[str]] = frozenset({"layer_idx"})

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]

        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        attention_cls = (
            Glm5NextLinearAttention if self.block_type == LINEAR_ATTENTION_LAYER_TYPE else Glm5NextDSAAttention
        )
        self.self_attn = attention_cls(layer_idx=layer_idx, **common)

        is_sparse = (
            config.mlp_layer_types is not None
            and config.mlp_layer_types[layer_idx] == "sparse"
            and config.n_routed_experts is not None
            and config.num_experts_per_tok is not None
        )
        self.mlp = Glm5NextTextMoE(**common) if is_sparse else Glm5NextTextMLP(**common)

        norm_kwargs = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.attn_hc = Glm5NextHyperConnection(**common)
        self.ffn_hc = Glm5NextHyperConnection(**common)

    @property
    def reform_param(self):
        """Map HF flat mHC parameter names (``hc_attn_*``/``hc_ffn_*``) to nested modules."""
        return {
            f"hc_{site}_{leaf}$": {
                "splits": [{"name": f"{site}_hc.{leaf}", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            }
            for site in ("attn", "ffn")
            for leaf in ("fn", "base", "scale")
        }

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hc hidden"],
        mask_info: MaskInfo,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view=None,
        cache_metadata=None,
        output_attentions: bool = False,
        frequencies=None,
        previous_topk_indices: Array | None = None,
        return_topk_indices: bool = False,
    ) -> DecoderLayerOutput:
        """Run one GLM-5 decoder block over the mHC residual streams."""
        post, comb, collapsed = self.attn_hc(hidden_states)
        attn_input = apply_logical_sharding(
            self.input_layernorm(collapsed),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        topk_indices = previous_topk_indices
        if self.block_type == LINEAR_ATTENTION_LAYER_TYPE:
            attn_outputs = self.self_attn(
                hidden_states=attn_input, mask_info=mask_info, cache_view=cache_view, cache_metadata=cache_metadata
            )
        elif return_topk_indices:
            attn_outputs, topk_indices = self.self_attn.forward_mla(
                attn_input,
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
                attn_input, mask_info, position_ids, mode, cache_view, cache_metadata, output_attentions, frequencies
            )
        hidden_states = self.attn_hc.residual_write(hidden_states, attn_outputs.attention_output, post, comb)

        post, comb, collapsed = self.ffn_hc(hidden_states)
        mlp_input = self.post_attention_layernorm(collapsed)
        router_logits = None
        if self.config.use_scan_mlp and isinstance(self.mlp, Glm5NextTextMLP):
            feed_forward_hidden_states = blockwise_ffn(self.mlp, mlp_input, self.config.scan_mlp_chunk_size)
        elif isinstance(self.mlp, Glm5NextTextMoE):
            feed_forward_hidden_states, router_logits = self.mlp(
                mlp_input, post_write_gate=self.ffn_hc.fused_post_write_gate(hidden_states, post, comb)
            )
        else:
            feed_forward_hidden_states = self.mlp(mlp_input)
            if isinstance(feed_forward_hidden_states, tuple):
                feed_forward_hidden_states, router_logits = feed_forward_hidden_states
        hidden_states = apply_logical_sharding(
            self.ffn_hc.residual_write(hidden_states, feed_forward_hidden_states, post, comb),
            dynamic_axes=HyperStreamSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        result = SparseDecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
            router_logits=router_logits,
            indexer_aux_loss=getattr(attn_outputs, "indexer_aux_loss", None),
        )
        return (result, topk_indices) if return_topk_indices else result


class _Glm5NextIndexerCacheMixin:
    """Preallocate pooled indexer features alongside ordinary MLA KV storage."""

    def create_transformer_cache_config(self, batch_size, max_length, pad_token_id=None, layer_idx=None):
        config = super().create_transformer_cache_config(batch_size, max_length, pad_token_id, layer_idx)
        return config.replace(auxiliary_dim=2 * self.config.get_text_config().index_head_dim + 1)


class _Glm5NextLegacyStateUpgrader:
    """Descriptor upgrading legacy KDA forget-gate paths and missing loop leaves."""

    def __get__(self, instance, owner=None):
        def _upgrade(state: dict, expected_leaves: dict) -> dict:
            state = unnest_legacy_kda_forget_gate(state, expected_leaves)
            if instance is not None:
                state = materialize_missing_loop_state(instance.config, state, expected_leaves)
            return state

        return _upgrade


@register_module(TaskType.BASE_MODULE, config=Glm5NextTextConfig, model_type="glm5_next_text")
class Glm5NextTextModel(_Glm5NextIndexerCacheMixin, BaseDecoderModel):
    """GLM-5-Next text backbone with mHC residual streams and KDA/DSA layers."""

    _layer_class = Glm5NextDecoderLayer
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _upgrade_legacy_native_state = _Glm5NextLegacyStateUpgrader()

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del config, dtype, param_dtype, precision
        self.rngs = rngs

    @functools.cached_property
    def frequencies(self):
        """Always ``None`` (GLM-5-Next is fully NoPE)."""
        return None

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
        """Forward pass through the GLM-5-Next mHC backbone."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")
        sequence_length = inputs_embeds.shape[1]
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError(
                f"Maximum Position Embedding Reached: {sequence_length} > {self.config.max_position_embeddings}."
            )

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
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
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            jnp.broadcast_to(
                inputs_embeds[:, :, None, :],
                (inputs_embeds.shape[0], sequence_length, self.config.hc_mult, inputs_embeds.shape[-1]),
            ).astype(inputs_embeds.dtype),
            dynamic_axes=HyperStreamSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        has_shared_indexers = "shared" in self.config.indexer_types
        indexer_aux_active = float(getattr(self.config, "indexer_aux_loss_coef", 0.0) or 0.0) > 0.0
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=(
                needs_trace_cache
                or bool(output_router_logits)
                or has_shared_indexers
                or indexer_aux_active
                or self.config.is_looped
            ),
        )
        cache_views = views if trace_layers else None

        precompute_dsa_layout = (
            bool(getattr(self.config, "dsa_pool_training", False))
            and not is_mpmd_mesh(self.config.mesh)
            and not needs_trace_cache
            and not output_attentions
            and not has_shared_indexers
            and not indexer_aux_active
            and any(t != LINEAR_ATTENTION_LAYER_TYPE for t in self.config.layer_types)
        )
        with dsa_segment_pool_scope(
            mask_info, seq_len=sequence_length, kpool=self.config.index_kpool, enabled=precompute_dsa_layout
        ):
            if self.config.is_looped:
                if getattr(self.config, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window":
                    raise NotImplementedError(
                        "Glm5NextTextModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                frequencies = self.frequencies
                prev_topk = None
                indexer_aux = None

                def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                    nonlocal prev_topk, indexer_aux
                    if shared_global_kv is not None or return_shared_kv:
                        raise NotImplementedError(
                            "Glm5NextTextModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                            "use loop_kv_cache_mode='separate'."
                        )
                    extra = (
                        {"previous_topk_indices": prev_topk, "return_topk_indices": True} if has_shared_indexers else {}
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
                        **extra,
                    )
                    if has_shared_indexers:
                        layer_outputs, prev_topk = layer_outputs
                    if layer_outputs.indexer_aux_loss is not None:
                        indexer_aux = (
                            layer_outputs.indexer_aux_loss
                            if indexer_aux is None
                            else indexer_aux + layer_outputs.indexer_aux_loss
                        )
                    return layer_outputs

                hidden_states, all_hidden_states, all_attentions, all_router_logits = self._run_looped_layers(
                    layers=self.layers,
                    hidden_states=hidden_states,
                    step_fn=_loop_step,
                    mask_info=mask_info,
                    cache_views=cache_views,
                    past_key_values=past_key_values,
                    trace_layers=trace_layers,
                    can_scan=not needs_trace_cache and not has_shared_indexers and not indexer_aux_active,
                    scan_scope="text",
                    output_hidden_states=bool(output_hidden_states),
                    output_attentions=bool(output_attentions),
                    output_router_logits=bool(output_router_logits),
                )
                indexer_aux_loss = indexer_aux
            else:

                def _layer_loop(block, carry):
                    hs, cv, all_hs, all_attn, all_rl, idx, prev_topk, indexer_aux = carry
                    if output_hidden_states:
                        all_hs += (hs,)
                    extra = (
                        {"previous_topk_indices": prev_topk, "return_topk_indices": True} if has_shared_indexers else {}
                    )
                    with self._layer_stage_context(idx, layers=self.layers):
                        layer_outputs = block(
                            hidden_states=hs,
                            mask_info=mask_info,
                            position_ids=position_ids,
                            mode=mode,
                            cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                            cache_metadata=cache_metadata,
                            output_attentions=output_attentions,
                            frequencies=self.frequencies,
                            **extra,
                        )
                        if has_shared_indexers:
                            layer_outputs, prev_topk = layer_outputs

                    hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                    if output_attentions:
                        all_attn += (layer_outputs.attention_weight,)
                    if output_router_logits and layer_outputs.router_logits is not None:
                        all_rl += (layer_outputs.router_logits,)
                    cv = self._layer_cache_view_update(
                        cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                    )
                    if layer_outputs.indexer_aux_loss is not None:
                        indexer_aux = (
                            layer_outputs.indexer_aux_loss
                            if indexer_aux is None
                            else indexer_aux + layer_outputs.indexer_aux_loss
                        )
                    return (hs, cv, all_hs, all_attn, all_rl, idx + 1, prev_topk, indexer_aux)

                initial = (
                    hidden_states,
                    cache_views,
                    all_hidden_states,
                    all_attentions,
                    all_router_logits,
                    0,
                    None,
                    None,
                )
                hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _, _, indexer_aux_loss = (
                    self.layers.scan(_layer_loop, initial, trace=trace_layers, **self._layer_scan_kwargs("text"))
                )

        hidden_states = self.norm(_hc_head_collapse(hidden_states))
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            router_logits=all_router_logits,
            past_key_values=past_key_values,
            indexer_aux_loss=indexer_aux_loss,
        )


GLM5_NEXT_KEY_RULES = KeyRuleSet(
    [
        Map(r"model\.visual\..*", None),
        Map(r"model\.language_model\.(?P<rest>.*)", "model.{rest}"),
    ],
    otherwise=KEEP,
    name="glm5_next",
)


@register_module(TaskType.CAUSAL_LM, config=Glm5NextTextConfig, model_type="glm5_next_text")
class Glm5NextForCausalLM(_Glm5NextIndexerCacheMixin, BaseCausalLMModule[Glm5NextTextModel, Glm5NextTextConfig]):  # type: ignore
    """GLM-5-Next model with a causal language-modeling head and optional MTP support."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm5_next_text"
    _config_class = Glm5NextTextConfig
    _upgrade_legacy_native_state = _Glm5NextLegacyStateUpgrader()

    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    checkpoint_key_rules: ClassVar[KeyRuleSet] = GLM5_NEXT_KEY_RULES

    def __init__(
        self,
        config: Glm5NextTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=Glm5NextTextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )

    def num_draft_cache_layers(self) -> int:
        """One paged view for an attached nextn head writing the target's paged pool, else 0."""
        return 1 if self.has_mtp() and bool(getattr(self.mtp, "paged_pool", False)) else 0

    def _nextn_cache_view(self, past_key_values):
        """Return the MTP layer's MLA view allocated after the decoder layers, or ``None``."""
        if past_key_values is None or not hasattr(past_key_values, "views"):
            return None
        views = past_key_values.views
        index = self.config.num_cache_layers
        if len(views) <= index or not isinstance(views[index], MLARaggedPagesCacheView):
            return None
        return views[index]

    @staticmethod
    def _nextn_metadata(cache_metadata):
        """Shorten ragged-page metadata by one token per request for the next-token MTP step."""
        if cache_metadata is None:
            return None

        def _shorten(inner):
            query_start_loc = jnp.asarray(inner.query_start_loc)
            query_start_loc = query_start_loc - jnp.arange(query_start_loc.shape[0], dtype=query_start_loc.dtype)
            changes = {"query_start_loc": query_start_loc}
            scheduled = getattr(inner, "scheduled_full", None)
            if scheduled is not None:
                changes["scheduled_full"] = jnp.maximum(jnp.asarray(scheduled) - 1, 0)
            context = getattr(inner, "context_lens", None)
            if context is not None:
                changes["context_lens"] = jnp.maximum(jnp.asarray(context) - 1, 0)
            return inner.replace(**changes)

        if isinstance(cache_metadata, OperationsMetadata) and cache_metadata.ragged is not None:
            return cache_metadata.replace(ragged=_shorten(cache_metadata.ragged))
        if isinstance(cache_metadata, RaggedPagesMetadata):
            return _shorten(cache_metadata)
        return cache_metadata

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
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ):
        """Run the backbone, update optional paged MTP cache view, and compute LM logits."""
        base_model_kwargs = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "mask_info": mask_info,
            "mode": mode,
            "past_key_values": past_key_values,
            "cache_metadata": cache_metadata,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
        }
        if inputs_embeds is not None:
            base_model_kwargs["inputs_embeds"] = inputs_embeds
        else:
            base_model_kwargs["input_ids"] = input_ids
        outputs = self.base_model(**base_model_kwargs)

        if self.has_mtp() and outputs.last_hidden_state.shape[1] > 1:
            mtp_view = self._nextn_cache_view(outputs.past_key_values)
            if mtp_view is not None:
                next_embeds = (
                    inputs_embeds[:, 1:] if inputs_embeds is not None else self.base_model.embed_tokens(input_ids)[:, 1:]
                )
                _, new_view = self.mtp.forward(
                    prev_hidden_states=outputs.last_hidden_state[:, :-1],
                    next_token_embeds=next_embeds,
                    position_ids=None if position_ids is None else position_ids[:, :-1],
                    mode=mode,
                    cache_view=mtp_view,
                    cache_metadata=self._nextn_metadata(cache_metadata),
                    return_cache=True,
                )
                outputs.past_key_values.views[-1] = new_view

        lm_logits = (
            self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
        )
        aux_loss = self.compute_aux_loss(outputs, attention_mask=attention_mask)
        if aux_loss is not None or hasattr(outputs, "all_router_losses"):
            return MoeCausalLMOutput(
                logits=lm_logits,
                hidden_states=outputs.hidden_states,
                last_hidden_state=outputs.last_hidden_state,
                attentions=outputs.attentions,
                past_key_values=outputs.past_key_values,
                aux_loss=aux_loss,
                router_logits=getattr(outputs, "router_logits", None),
                all_router_losses=getattr(outputs, "all_router_losses", None),
                indexer_aux_loss=getattr(outputs, "indexer_aux_loss", None),
            )
        return CausalLMOutput(
            logits=lm_logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def has_mtp(self) -> bool:
        """Whether a nextn (MTP) head is attached as ``self.mtp``."""
        return getattr(self, "mtp", None) is not None

    def drafter(
        self,
        method: str = "auto",
        *,
        nextn_checkpoint: str | None = None,
        nextn_cache_length: int | None = None,
        **kwargs: typing.Any,
    ) -> typing.Any:
        """Build a speculative-decoding drafter, optionally loading the checkpoint's nextn layer first."""
        from .modeling_glm5_next_mtp import DEFAULT_MTP_CACHE_LENGTH, load_glm5_next_mtp_checkpoint

        if nextn_checkpoint is not None:
            if self.has_mtp():
                raise ValueError("A nextn head is already attached; pass nextn_checkpoint only to load one.")
            load_glm5_next_mtp_checkpoint(
                self,
                str(nextn_checkpoint),
                param_dtype=self.param_dtype,
                precision=self.precision,
                max_cache_length=int(nextn_cache_length or DEFAULT_MTP_CACHE_LENGTH),
            )
        elif nextn_cache_length is not None and self.has_mtp():
            self.mtp.max_cache_length = int(nextn_cache_length)
        return super().drafter(method, **kwargs)


@register_module(TaskType.CAUSAL_LM, config=Glm5NextTextConfig, model_type="glm5_next")
class Glm5NextCompositeCausalLM(Glm5NextForCausalLM):
    """Registry alias for composite ``glm5_next`` multimodal checkpoints serving the text stack."""


__all__ = ["Glm5NextCompositeCausalLM", "Glm5NextForCausalLM", "Glm5NextTextModel"]
