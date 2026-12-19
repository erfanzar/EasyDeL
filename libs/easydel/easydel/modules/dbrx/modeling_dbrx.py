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

"""Databricks DBRX fine-grained Mixture-of-Experts transformer implementation."""

from functools import cached_property
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
import spectrax as spx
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
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import auxiliary_load_balancing_loss_func
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    DecoderLayerOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
    SequenceClassifierOutput,
)
from easydel.infra.sharding import is_mpmd_mesh
from easydel.infra.utils import ACT2FN, ArrayParam
from easydel.layers import (
    ColumnParallelLinear,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    ParallelLinear,
    RowParallelLinear,
)
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, BaseSequenceClassificationModule

from .dbrx_configuration import DbrxConfig


def _config_uses_mpmd(config) -> bool:
    """Return ``True`` when the resolved mesh or declared axis dims use pipeline parallelism."""
    mesh = getattr(config, "_hidden_mesh", None) or getattr(config, "mesh", None)
    if is_mpmd_mesh(mesh) or int(getattr(mesh, "shape", {}).get("pp", 1)) > 1:
        return True
    axis_names = tuple(getattr(config, "sharding_axis_names", ()))
    axis_dims = tuple(getattr(config, "sharding_axis_dims", ()))
    if "pp" not in axis_names:
        return False
    pp_index = axis_names.index("pp")
    return pp_index < len(axis_dims) and int(axis_dims[pp_index]) > 1


class DbrxAttention(UnifiedAttention):
    """DBRX multi-query/GQA attention with fused ``Wqkv`` projection and optional QKV clipping."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "output_projection": "out_proj",
        "query_key_value_projection": "Wqkv",
    }

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize DBRX attention."""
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
        self.rngs = rngs

    def define_network(self, config: DbrxConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, precision, rngs: spx.Rngs):
        """Create fused ``Wqkv`` and ``out_proj`` projections."""
        head_dim = config.hidden_size // config.num_attention_heads
        qkv_size = config.num_attention_heads * head_dim + 2 * config.num_key_value_heads * head_dim
        self.Wqkv = ColumnParallelLinear(
            config.hidden_size,
            qkv_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.out_proj = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.attention_performer = self._create_attention_performer(config, rngs)
        self.rotary = self._create_rotary(config, dtype)
        self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)

    def _create_rotary(self, config: DbrxConfig, dtype: jnp.dtype):
        head_dim = config.hidden_size // config.num_attention_heads
        return config.get_basic_rope(
            dtype=dtype,
            rotary_dim=head_dim,
            head_size=head_dim,
            is_neox_style=True,
            base=config.attn_config.rope_theta,
        )

    def _create_attention_performer(self, config: DbrxConfig, rngs: spx.Rngs):
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attn_config.attn_pdrop,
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
        """Apply fused-QKV clipped attention with RoPE."""
        del alibi
        batch_size, sequence_length = hidden_states.shape[:2]
        qkv_states = checkpoint_name(self.Wqkv(hidden_states), "attn_qkv")
        if self.config.attn_config.clip_qkv is not None:
            qkv_states = qkv_states.clip(min=-self.config.attn_config.clip_qkv, max=self.config.attn_config.clip_qkv)
        query_size = self.hidden_size
        key_size = self.num_key_value_heads * self.head_dim
        query_states = qkv_states[..., :query_size].reshape(batch_size, sequence_length, self.num_heads, self.head_dim)
        key_states = qkv_states[..., query_size : query_size + key_size].reshape(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        )
        value_states = qkv_states[..., query_size + key_size :].reshape(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        )
        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        if shared_global_kv is not None or return_shared_kv:
            attn_raw, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mask_info=mask_info,
                mode=mode,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                sliding_window=getattr(self, "sliding_window", None),
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
        else:
            key_states, value_states, mask_info, init_attention_bias, cache_view, cache_metadata = self.concatenate(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                mask_info=mask_info,
                sliding_window=getattr(self, "sliding_window", None),
            )
            attentions = self.attention_performer.forward(
                query_states=query_states,
                key_states=key_states,
                value_states=value_states,
                mode=mode,
                bias=None,
                cache_metadata=cache_metadata,
                cache_view=cache_view,
                init_bias=init_attention_bias,
                mask_info=mask_info,
                causal=self.causal,
                sliding_window=getattr(self, "sliding_window", None),
                deterministic=not self.training,
                dropout_rng=(self.rngs.dropout if self.training and self.config.attn_config.attn_pdrop > 0 else None),
            )
            attn_raw = attentions.attention_outputs
            attn_weights_out = attentions.attention_weights if output_attentions else None
            captured_kv = None

        attn_output = self.shard_attention_prod(self._merge_heads(attn_raw))
        attn_output = self.shard_attention_prod(checkpoint_name(self.out_proj(attn_output), name="attn_output"))
        layer_out = AttentionLayerOutput(
            attention_output=attn_output, attention_weight=attn_weights_out, cache_view=cache_view
        )
        return (layer_out, captured_kv) if return_shared_kv else layer_out

    def _get_output_proj(self):
        return self.out_proj


class DbrxNormAttentionNorm(spx.Module):
    """Pre/post LayerNorm wrapper around :class:`DbrxAttention`."""

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize ``norm_1``, ``attn``, ``norm_2``, and shared residual dropout."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.norm_1 = LayerNorm(
            config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, use_bias=False, rngs=rngs
        )
        self.attn = DbrxAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.norm_2 = LayerNorm(
            config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, use_bias=False, rngs=rngs
        )
        self.dropout = self.attn.resid_dropout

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
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run ``norm_1 -> attn -> dropout + residual -> norm_2``."""
        residual_states = hidden_states
        attn_res = self.attn(
            hidden_states=self.norm_1(hidden_states),
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            frequencies=frequencies,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        residual_states = self.dropout(attn_outputs.attention_output) + residual_states
        decoder_out = DecoderLayerOutput(
            hidden_states=self.norm_2(residual_states),
            residual_states=residual_states,
            attention_weight=attn_outputs.attention_weight,
            router_logits=None,
            gate_loss=None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


class DbrxExpertGLU(spx.Module):
    """Stacked ``(E * ffn_hidden_size, d_model)`` SwiGLU expert weights for DBRX."""

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize flattened ``w1``, ``v1``, and ``w2`` expert parameter matrices."""
        del layer_idx
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        shape = (config.ffn_config.moe_num_experts * config.ffn_config.ffn_hidden_size, config.d_model)
        self.w1 = ArrayParam.bound(shape=shape, dtype=param_dtype, init_method="normal", key=rngs.parameters)
        self.v1 = ArrayParam.bound(shape=shape, dtype=param_dtype, init_method="normal", key=rngs.parameters)
        self.w2 = ArrayParam.bound(shape=shape, dtype=param_dtype, init_method="normal", key=rngs.parameters)
        self.activation_fn = ACT2FN[config.ffn_config.ffn_act_fn["name"]]

    def forward(self, x: Array, expert_idx: int) -> Array:
        """Apply SwiGLU transformation for a single expert index."""
        expert_shape = (
            self.config.ffn_config.moe_num_experts,
            self.config.ffn_config.ffn_hidden_size,
            self.config.d_model,
        )
        expert_w1 = checkpoint_name(self.w1.value.reshape(expert_shape)[expert_idx], name="moe_expert_w1")
        expert_v1 = checkpoint_name(self.v1.value.reshape(expert_shape)[expert_idx], name="moe_expert_v1")
        expert_w2 = checkpoint_name(self.w2.value.reshape(expert_shape)[expert_idx], name="moe_expert_w2")
        x1 = self.activation_fn(jnp.matmul(x, jnp.expand_dims(expert_w1.T, 0), precision=self.precision))
        x2 = jnp.matmul(x, jnp.expand_dims(expert_v1.T, 0), precision=self.precision)
        return jnp.matmul(x1 * x2, jnp.expand_dims(expert_w2, 0), precision=self.precision)


class DbrxExperts(spx.Module):
    """Expert bank wrapper providing ragged-dot execution for ``DbrxExpertGLU``."""

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the DBRX expert stack wrapper."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.mlp = DbrxExpertGLU(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(self, rows: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply ragged-dot SwiGLU over expert-sorted token rows."""
        del sorted_experts
        expert_shape = (
            self.config.ffn_config.moe_num_experts,
            self.config.ffn_config.ffn_hidden_size,
            self.config.d_model,
        )
        wi = self.mlp.w1.value.reshape(expert_shape).swapaxes(-1, -2)
        wu = self.mlp.v1.value.reshape(expert_shape).swapaxes(-1, -2)
        wd = self.mlp.w2.value.reshape(expert_shape)
        group_sizes = group_sizes.astype(jnp.int32)
        gate = jax.lax.ragged_dot(rows, wi.astype(rows.dtype), group_sizes, precision=self.precision)
        up = jax.lax.ragged_dot(rows, wu.astype(rows.dtype), group_sizes, precision=self.precision)
        hidden = (self.mlp.activation_fn(gate) * up).astype(rows.dtype)
        return jax.lax.ragged_dot(hidden, wd.astype(rows.dtype), group_sizes, precision=self.precision)


class DbrxRouter(spx.Module):
    """Top-k softmax router with optional multiplicative jitter and Lp weight normalization."""

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the DBRX router projection."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.hidden_size = config.d_model
        self.moe_num_experts = config.ffn_config.moe_num_experts
        self.moe_top_k = config.ffn_config.moe_top_k
        self.moe_jitter_eps = config.ffn_config.moe_jitter_eps
        self.moe_normalize_expert_weights = config.ffn_config.moe_normalize_expert_weights
        self.uniform_expert_assignment = config.ffn_config.uniform_expert_assignment
        self.layer = ParallelLinear(
            config.hidden_size,
            self.moe_num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )

    def jitter(self, x: Array) -> Array:
        """Draw multiplicative ``U(1 - eps, 1 + eps)`` router jitter noise."""
        if self.moe_jitter_eps is None:
            raise RuntimeError("The router does not have moe_jitter_eps set.")
        return jax.random.uniform(
            self.rngs.parameters,
            x.shape,
            dtype=x.dtype,
            minval=1.0 - self.moe_jitter_eps,
            maxval=1.0 + self.moe_jitter_eps,
        )

    def forward(self, x: Array, deterministic: bool = True) -> tuple[Array, Array, Array]:
        """Compute ``(router_logits, top_weights, top_experts)``."""
        if not deterministic and self.moe_jitter_eps is not None:
            x = x * self.jitter(x)
        batch_size, sequence_length, hidden_dim = x.shape
        fp_dtype = jnp.promote_types(self.dtype, jnp.float32)
        router_logits_flat = self.layer(x.reshape(-1, hidden_dim).astype(fp_dtype))
        routing_weights_flat = jax.nn.softmax(router_logits_flat.astype(fp_dtype), axis=-1)
        top_weights_flat, top_experts_flat = jax.lax.top_k(routing_weights_flat, self.moe_top_k)

        if self.moe_normalize_expert_weights is not None:
            order = float(self.moe_normalize_expert_weights)
            denom = (
                jnp.sum(top_weights_flat, axis=-1, keepdims=True)
                if order == 1.0
                else jnp.linalg.norm(top_weights_flat, ord=order, axis=-1, keepdims=True)
            )
            top_weights_flat = top_weights_flat / denom

        if self.uniform_expert_assignment:
            top_experts_flat = jax.lax.stop_gradient(
                (jnp.arange(top_experts_flat.size, dtype=top_experts_flat.dtype) % self.moe_num_experts).reshape(
                    top_experts_flat.shape
                )
            )

        return (
            router_logits_flat.reshape(batch_size, sequence_length, self.moe_num_experts),
            top_weights_flat.reshape(batch_size, sequence_length, self.moe_top_k),
            top_experts_flat.reshape(batch_size, sequence_length, self.moe_top_k),
        )


class DbrxFFN(StandardSparseMoeBlock):
    """DBRX sparse MoE feedforward network over :class:`DbrxRouter` and :class:`DbrxExperts`."""

    _gate_attr = "router"
    _experts_attr = "experts"
    _hidden_size_attr = "d_model"
    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _routing_strategy = MoeRoutingStrategy.TOP_K_NDIV
    _load_balancing_strategy = MoeLoadBalancingStrategy.STANDARD
    _gate_class = DbrxRouter
    _experts_class = DbrxExperts

    def _resolve_num_experts(self, config: DbrxConfig) -> int:
        return int(config.ffn_config.moe_num_experts)

    def _resolve_top_k(self, config: DbrxConfig) -> int:
        return int(config.ffn_config.moe_top_k)

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        del config, dtype, param_dtype, precision
        self.rngs = rngs

    def forward(self, x: Array) -> tuple[Array, Array]:
        """Route tokens through DBRX experts and return ``(output, router_logits)``."""
        if not _config_uses_mpmd(self.config):
            x = apply_logical_sharding(
                x,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        def select_hook(scores: Array, _pre_bias: Array | None, k: int) -> tuple[Array, Array]:
            weights, indices = jax.lax.top_k(scores, k=k)
            norm_order = self.config.ffn_config.moe_normalize_expert_weights
            if norm_order is not None:
                order = float(norm_order)
                denom = (
                    jnp.sum(weights, axis=-1, keepdims=True)
                    if order == 1.0
                    else jnp.linalg.norm(weights, ord=order, axis=-1, keepdims=True)
                )
                weights = weights / denom
            if self.config.ffn_config.uniform_expert_assignment:
                indices = jax.lax.stop_gradient(
                    (jnp.arange(indices.size, dtype=indices.dtype) % self.n_routed_experts).reshape(indices.shape)
                )
            return weights, indices

        hooks = self.moe_hooks.replace(
            normalize_gate_logits=lambda logits: jax.nn.softmax(logits.astype(jnp.float32), axis=-1),
            select_hook=select_hook,
            refine_weights_hook=None,
        )

        def gate_layer(gate_input: Array) -> Array:
            if self.training and self.config.ffn_config.moe_jitter_eps is not None:
                gate_input = gate_input * self.router.jitter(gate_input)
            return self.router.layer(gate_input)

        experts = self.experts.mlp
        expert_shape = (
            self.config.ffn_config.moe_num_experts,
            self.config.ffn_config.ffn_hidden_size,
            self.config.d_model,
        )
        out, router_logits = self.moe_call(
            hidden_state=x,
            gate_layer=gate_layer,
            expert_layer=self.experts,
            wi_kernel=experts.w1.value.reshape(expert_shape).swapaxes(-1, -2),
            wu_kernel=experts.v1.value.reshape(expert_shape).swapaxes(-1, -2),
            wd_kernel=experts.w2.value.reshape(expert_shape),
            act_fn=experts.activation_fn,
            hooks=hooks,
        )
        router_logits = checkpoint_name(router_logits.reshape(x.shape[0], x.shape[1], -1), name="moe_router_logits")
        out = checkpoint_name(out, name="moe_expert_output")
        if not _config_uses_mpmd(self.config):
            out = apply_logical_sharding(
                out,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        return cast(Array, out), router_logits


class DbrxBlock(spx.Module):
    """Single DBRX decoder block combining :class:`DbrxNormAttentionNorm` and :class:`DbrxFFN`."""

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize a DBRX decoder block."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.hidden_size = config.d_model
        self.resid_pdrop = config.resid_pdrop
        self.resid_dropout = nn.Dropout(rate=self.resid_pdrop, rngs=rngs)
        self.norm_attn_norm = DbrxNormAttentionNorm(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.ffn = DbrxFFN(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES | None,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run norm-attention-norm followed by sparse MoE FFN and residual dropout."""
        norm_attn_res = self.norm_attn_norm(
            hidden_states,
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
        decoder_output, captured_kv = norm_attn_res if return_shared_kv else (norm_attn_res, None)
        ffn_out, router_logits = self.ffn(decoder_output.hidden_states)
        hidden_states = decoder_output.residual_states + self.resid_dropout(ffn_out, deterministic=not self.training)
        block_out = decoder_output.replace(
            hidden_states=hidden_states,
            router_logits=router_logits if output_router_logits else None,
        )
        return (block_out, captured_kv) if return_shared_kv else block_out


@register_module(TaskType.BASE_MODULE, config=DbrxConfig, model_type="dbrx")
class DbrxModel(BaseDecoderModel):
    """Databricks DBRX sparse MoE transformer decoder backbone."""

    _layer_class = DbrxBlock
    _norm_class = LayerNorm
    _embed_attr = "wte"
    _layers_attr = "blocks"
    _norm_attr = "norm_f"
    _embed_dropout_attr = "emb_dropout"
    _embed_dropout_rate_attr = "emb_pdrop"
    _embed_dim_attr = "d_model"
    _num_layers_attr = "n_layers"
    _output_router_logits_supported = True
    _validate_sequence_length = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _apply_input_sharding = False

    def _norm_kwargs(self, config):
        del config
        return {"use_bias": False}

    def _build_norm(self, config, dtype, param_dtype, rngs):
        return LayerNorm(
            config.hidden_size, epsilon=1e-5, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        del dtype, param_dtype, precision, rngs
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.emb_pdrop = config.emb_pdrop
        self._apply_post_layer_sharding = not _config_uses_mpmd(config)

    @cached_property
    def frequencies(self):
        """Compute and cache rotary position embedding frequencies."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        return self.config.get_basic_frequencies(
            rotary_dim=head_dim, head_size=head_dim, base=self.config.attn_config.rope_theta
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> MoeModelOutput:
        """Forward pass through the DBRX base model."""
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


@register_module(TaskType.CAUSAL_LM, config=DbrxConfig, model_type="dbrx")
class DbrxForCausalLM(BaseCausalLMModule[DbrxModel, DbrxConfig]):  # type: ignore
    """DBRX model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "dbrx"
    _config_class = DbrxConfig

    def __init__(
        self,
        config: DbrxConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize DBRX causal language model."""
        super().__init__(
            config=config,
            base_model_class=DbrxModel,
            base_model_name="transformer",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=(
                1.0 if getattr(config, "router_aux_loss_coef", None) is None else config.router_aux_loss_coef
            ),
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass through the DBRX causal language model."""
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

    def _router_top_k(self) -> int:
        """DBRX keeps the routing width under ``ffn_config.moe_top_k``."""
        return self.config.ffn_config.moe_top_k


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=DbrxConfig, model_type="dbrx")
class DbrxForSequenceClassification(BaseSequenceClassificationModule[DbrxModel, DbrxConfig]):  # type: ignore
    """DBRX model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "dbrx"
    _config_class = DbrxConfig
    _base_model_class = DbrxModel
    _base_model_name = "transformer"
    _router_aux_loss_coef_attr = "router_aux_loss_coef"

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
    ) -> SequenceClassifierOutput:
        """Forward pass through the DBRX sequence classification model."""
        if output_router_logits is None:
            output_router_logits = self.config.output_router_logits
        transformer_outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        logits = self.score(transformer_outputs.last_hidden_state)
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        if self.config.pad_token_id is None and attention_mask is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        pooled_logits = (
            logits[:, -1]
            if input_ids is None and attention_mask is None
            else self.pool_sequence(logits, input_ids=input_ids, attention_mask=attention_mask)
        )
        aux_loss = None
        if output_router_logits and transformer_outputs.router_logits is not None:
            aux_loss = (
                auxiliary_load_balancing_loss_func(
                    gate_logits=transformer_outputs.router_logits,
                    num_experts=self.config.ffn_config.moe_num_experts,
                    top_k=self.config.ffn_config.moe_top_k,
                    attention_mask=attention_mask,
                )
                * self.config.router_aux_loss_coef
            )
        return SequenceClassifierOutput(
            logits=pooled_logits,
            past_key_values=past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            aux_loss=aux_loss,
        )
