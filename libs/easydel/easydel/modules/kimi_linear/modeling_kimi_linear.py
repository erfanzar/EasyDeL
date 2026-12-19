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

"""Kimi Linear hybrid attention (MLA + KDA) + Sparse/Latent MoE model implementation."""

import functools
import typing
from functools import cached_property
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
    KDACacheView,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.mixins.looping import materialize_missing_loop_state
from easydel.infra.modeling_outputs import AttentionLayerOutput, DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    RMSNorm,
    RowParallelLinear,
    dense_gate_up_layout,
    gated_mlp_forward,
    split_fused_gate_up_projection,
)
from easydel.layers.linear_attention import KernelDeltaAttention
from easydel.layers.mlp import softcapped_swiglu
from easydel.layers.moe import GatedMoEExperts, TopKRouter
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.layers.residual import BlockAttentionResidual
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
from easydel.modules.deepseek_v2.modeling_deepseek import _MLAAttentionBase
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .kimi_linear_configuration import KimiLinearConfig

logger = get_logger(__name__)

SITU_ACTIVATION = "situ"


class KimiRMSNorm(RMSNorm):
    """Backward-compatible Kimi norm API using the shared fp32-scale RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(hidden_size, eps, dtype, param_dtype, fp32_scale=True, rngs=rngs)
        self.hidden_size = hidden_size


def _kimi_rms_norm(
    dim: int, config: KimiLinearConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs
) -> RMSNorm:
    return RMSNorm(dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, fp32_scale=True, rngs=rngs)


def _attn_res_stream(block_residuals: tuple[Array, ...], partial_block: Array | None) -> Array:
    """Return the full residual stream implied by Attention-Residuals state."""
    total = block_residuals[0]
    for residual in block_residuals[1:]:
        total = total + residual
    return total if partial_block is None else total + partial_block


class KimiAttentionResidual(BlockAttentionResidual):
    """Attention-Residuals depth-wise softmax mixer over RMS-normed residual candidates."""

    def __init__(
        self,
        config: KimiLinearConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            hidden_size=config.hidden_size,
            num_queries=1,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            with_norm_scale=True,
            score_scale=1.0,
            normalize_values=False,
            query_param_name="weight",
            preserve_input_dtype=True,
            apply_quant_rule=True,
            squeeze_single_query=True,
            candidates_axis=0,
            rngs=rngs,
        )

    def forward(
        self,
        candidates: (
            Float[Array, "num batch seq_len hidden_dim"] | typing.Sequence[Float[Array, "batch seq_len hidden_dim"]]
        ),
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Mix candidates with depth-wise softmax attention, short-circuiting singletons."""
        if isinstance(candidates, typing.Sequence):
            if not candidates:
                raise ValueError("KimiAttentionResidual requires at least one candidate tensor.")
            if len(candidates) == 1:
                return candidates[0]
        return super().forward(candidates)


def resolve_situ_params(config: KimiLinearConfig) -> tuple[float, float]:
    """Return the ``(beta, linear_beta)`` pair used by SITU activations."""
    beta = getattr(config, "activation_situ_beta", None)
    linear_beta = getattr(config, "activation_situ_linear_beta", None)
    beta = 1.0 if beta is None else float(beta)
    if beta <= 0.0:
        raise ValueError(f"activation_situ_beta must be > 0 (the SITU gate divides by it); got {beta}.")
    return beta, 0.0 if linear_beta is None else float(linear_beta)


def situ_and_mul(gate: jnp.ndarray, up: jnp.ndarray, *, beta: float, linear_beta: float | None) -> jnp.ndarray:
    """Apply the SITU gated activation used by Kimi K3."""
    return softcapped_swiglu(gate, up, gate_cap=beta, linear_beta=linear_beta)


def resolve_gated_activation(config: KimiLinearConfig) -> typing.Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Return the ``(gate, up) -> output`` activation callable for ``config``."""
    if config.hidden_act == SITU_ACTIVATION:
        beta, linear_beta = resolve_situ_params(config)
        return functools.partial(situ_and_mul, beta=beta, linear_beta=linear_beta)
    act_fn = ACT2FN[config.hidden_act]
    return lambda gate, up: act_fn(gate) * up


class KimiMLP(spx.Module):
    """Kimi Linear dense MLP module (supports standard SwiGLU and SITU)."""

    def __init__(
        self,
        config: KimiLinearConfig,
        intermediate_size: int | None = None,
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
        intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        init = jax.nn.initializers.normal(config.initializer_range)
        self.gate_up_proj = ColumnParallelLinear(
            config.hidden_size,
            (intermediate_size, intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=init,
            precision=precision,
            rngs=rngs,
            layout=dense_gate_up_layout(intermediate_size),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=init,
            precision=precision,
            rngs=rngs,
        )
        self.act_fn = resolve_gated_activation(config)
        if config.hidden_act == SITU_ACTIVATION:
            self.fused_act_name = "situ"
            self.fused_act_params = resolve_situ_params(config)

    @property
    def reform_param(self):
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jnp.ndarray:
        """Apply SwiGLU / SITU feedforward transformation."""
        if getattr(self, "fused_act_name", None) is not None:
            return gated_mlp_forward(self, hidden_states)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate_up = checkpoint_name(self.gate_up_proj(hidden_states), "mlp_gate_up")
        gate_raw, up = split_fused_gate_up_projection(gate_up, config=self.config)
        gate = checkpoint_name(self.act_fn(gate_raw, up), "mlp_gate")
        hidden_states = apply_logical_sharding(
            checkpoint_name(self.down_proj(gate), "mlp_down"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(hidden_states, "mlp_output")


class KimiMoEGate(TopKRouter):
    """Kimi Linear MoE routing gate with sigmoid activation and correction bias."""

    def __init__(
        self,
        config: KimiLinearConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        assert config.num_experts_per_token is not None, "num_experts_per_token must not be None"
        assert config.num_experts is not None, "num_experts must not be None"
        assert config.num_expert_group is not None, "num_expert_group must not be None"
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=True,
            init_method="kaiming_uniform",
            rngs=rngs,
        )
        self.config = config
        self.top_k = config.num_experts_per_token
        self.n_routed_experts = config.num_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.num_expert_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.moe_renormalize
        self.gating_dim = config.hidden_size


class KimiMLPMoE(GatedMoEExperts):
    """Kimi Linear MoE MLP using shared :class:`GatedMoEExperts`."""

    def __init__(
        self,
        config: KimiLinearConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        hidden_size: int | None = None,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size or config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            act_fn=resolve_gated_activation(config),
            binary_act=True,
            rngs=rngs,
        )


class KimiSparseMoeBlock(SharedExpertMoeBlock):
    """Sparse MoE / LatentMoE block with sigmoid grouped routing and shared experts."""

    _num_experts_attr = "num_experts"
    _top_k_attr = "num_experts_per_token"
    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _gate_class = KimiMoEGate
    _experts_class = KimiMLPMoE
    _identity_normalize_gate_logits = True
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = KimiMLP
    _shared_expert_count_attr = "num_shared_experts"
    _shared_expert_optional = True

    def _resolve_num_experts(self, config: KimiLinearConfig) -> int:
        assert config.num_experts is not None, "num_experts must not be None"
        return int(config.num_experts)

    def _resolve_top_k(self, config: KimiLinearConfig) -> int:
        assert config.num_experts_per_token is not None, "num_experts_per_token must not be None"
        return int(config.num_experts_per_token)

    def _resolve_hidden_size(self, config: KimiLinearConfig) -> int:
        latent = getattr(config, "routed_expert_hidden_size", None)
        return int(latent) if latent is not None else int(config.hidden_size)

    def _build_experts(self, config, dtype, param_dtype, precision, rngs):
        self.use_latent_moe = getattr(config, "routed_expert_hidden_size", None) is not None
        self.moe_hidden_size = self._resolve_hidden_size(config)
        return KimiMLPMoE(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=self.moe_hidden_size,
            rngs=rngs,
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        if self.use_latent_moe:
            init = jax.nn.initializers.normal(config.initializer_range)
            proj_kwargs = dict(
                use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, kernel_init=init, rngs=rngs
            )
            self.routed_expert_down_proj = ColumnParallelLinear(config.hidden_size, self.moe_hidden_size, **proj_kwargs)
            self.routed_expert_up_proj = RowParallelLinear(self.moe_hidden_size, config.hidden_size, **proj_kwargs)
            self.routed_expert_norm = (
                _kimi_rms_norm(self.moe_hidden_size, config, dtype, param_dtype, rngs)
                if getattr(config, "latent_moe_use_norm", False)
                else None
            )
        super()._post_init(config, dtype, param_dtype, precision, rngs)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Route tokens through top-k (optionally latent) experts plus shared experts."""
        expert_input = self.routed_expert_down_proj(hidden_states) if self.use_latent_moe else hidden_states
        n_group = self.gate.n_group if getattr(self.config, "use_grouped_topk", True) else 1
        hooks = self._make_group_topk_hooks(
            score_fn=self.config.moe_router_activation_func,
            n_group=n_group,
            topk_group=self.gate.topk_group if n_group > 1 else 1,
            group_topk_k=min(2, self.gate.n_routed_experts // max(n_group, 1)),
            norm_topk_prob=bool(self.gate.norm_topk_prob) and self.gate.top_k > 1,
            routed_scaling_factor=self.gate.routed_scaling_factor,
        )
        has_shared = self.config.num_shared_experts is not None and self.config.num_shared_experts > 0
        out, router_logits = self.moe_call(
            hidden_state=expert_input,
            gate_hidden_state=hidden_states if self.use_latent_moe else None,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            ffn_activation=self.experts.act_fn,
            act_fn=jax.nn.silu,
            hooks=hooks,
            shared_expert=self.shared_experts if (has_shared and not self.use_latent_moe) else None,
        )
        if self.use_latent_moe:
            if self.routed_expert_norm is not None:
                out = self.routed_expert_norm(out)
            out = self.routed_expert_up_proj(out)
            if has_shared:
                out = out + self.shared_experts(hidden_states)
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class KimiMLAAttention(_MLAAttentionBase):
    """Kimi-Linear Multi-Latent Attention block (DeepSeek-V3 MLA layout with fp32-scale norms)."""

    def __init__(
        self,
        config: KimiLinearConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config, dtype, param_dtype, precision, rngs=rngs, layer_idx=layer_idx)

    def define_network(self, config, dtype, param_dtype, precision, rngs):
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)
        if self.use_mla_lora:
            getattr(self, self.projection_mapping["mla_q_a_layernorm"]).fp32_scale = True
        getattr(self, self.projection_mapping["mla_kv_a_layernorm"]).fp32_scale = True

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
    ) -> AttentionLayerOutput:
        return self.forward_mla(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies,
            alibi=alibi,
        )


class KimiDeltaAttention(KernelDeltaAttention):
    """Kimi-Linear KDA linear-attention layer with softplus forget gate."""

    def __init__(
        self,
        config: KimiLinearConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config, layer_idx, dtype, param_dtype, precision, gate_lower_bound=None, rngs=rngs)

    @property
    def reform_param(self):
        """Moonshot checkpoint layout for ``A_log`` and per-stream ``q/k/v_conv1d``."""
        conv_rules = {
            f"{name}_conv1d.weight$": {
                "splits": [{"name": f"{name}_conv1d.weight", "spliter": lambda x: x.permute(2, 1, 0)}],
                "inverse_spliter": lambda torch, kernel: kernel.permute(2, 1, 0),
            }
            for name in ("q", "k", "v")
        }
        return {
            "A_log$": {
                "splits": [{"name": "A_log", "spliter": lambda x: x.reshape(-1)}],
                "inverse_spliter": lambda torch, a_log: a_log.reshape(1, 1, -1, 1),
            },
            **conv_rules,
        }


class KimiDecoderLayer(spx.Module):
    """Kimi Linear decoder layer combining MLA/KDA attention, MLP/MoE, and optional Attention Residuals."""

    def __init__(
        self,
        config: KimiLinearConfig,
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
        self.is_kda_layer = config.is_kda_layer(layer_idx)
        self.is_moe_layer = config.is_moe_layer(layer_idx)

        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if self.is_kda_layer:
            self.self_attn = KimiDeltaAttention(layer_idx=layer_idx, **common)
        elif config.is_mla:
            self.self_attn = KimiMLAAttention(layer_idx=layer_idx, **common)
        else:
            raise NotImplementedError

        self.mlp = KimiSparseMoeBlock(**common) if self.is_moe_layer else KimiMLP(**common)
        self.input_layernorm = _kimi_rms_norm(config.hidden_size, config, dtype, param_dtype, rngs)
        self.post_attention_layernorm = _kimi_rms_norm(config.hidden_size, config, dtype, param_dtype, rngs)

        if config.attn_res_block_size is not None:
            self.attn_res = KimiAttentionResidual(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
            self.mlp_res = KimiAttentionResidual(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        else:
            self.attn_res = None
            self.mlp_res = None

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | KDACacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesCacheView | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        block_residuals: tuple[Array, ...] | None = None,
    ) -> DecoderLayerOutput:
        """Apply pre-norm MLA/KDA attention and MLP/MoE (plain or Attention-Residual stream)."""
        use_attn_res = block_residuals is not None and self.attn_res is not None
        partial_block = hidden_states
        normed_hidden = self.input_layernorm(
            self._mix_residuals(self.attn_res, block_residuals, partial_block) if use_attn_res else hidden_states
        )

        if self.is_kda_layer:
            attn_outputs = self.self_attn(normed_hidden, mask_info, cache_view, cache_metadata)
        else:
            attn_outputs = self.self_attn.forward(
                normed_hidden,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
            )

        attn_output = attn_outputs.attention_output
        if use_attn_res:
            partial_block = checkpoint_name(
                attn_output if partial_block is None else partial_block + attn_output, "residual"
            )
            feed_forward_input = self.post_attention_layernorm(
                self._mix_residuals(self.mlp_res, block_residuals, partial_block)
            )
        else:
            hidden_states = checkpoint_name(hidden_states + attn_output, "residual")
            feed_forward_input = self.post_attention_layernorm(hidden_states)

        router_logits = None
        if self.is_moe_layer:
            feed_forward_output, router_logits = self.mlp(feed_forward_input)
        elif self.config.use_scan_mlp:
            feed_forward_output = blockwise_ffn(self.mlp, feed_forward_input, self.config.scan_mlp_chunk_size)
        else:
            feed_forward_output = self.mlp(feed_forward_input)

        base = partial_block if use_attn_res else hidden_states
        hidden_states = checkpoint_name(base + feed_forward_output, "residual")
        return DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )

    @staticmethod
    def _mix_residuals(
        mixer: "KimiAttentionResidual", block_residuals: tuple[Array, ...], partial_block: Array | None
    ) -> Array:
        return mixer(block_residuals if partial_block is None else (*block_residuals, partial_block))


KIMI_LINEAR_KEY_RULES = KeyRuleSet(
    [
        Rewrite(r"\.block_sparse_moe\.", ".mlp."),
        Map(
            r"(?P<path>.*\.experts\.\d+\.)(?P<w>w1|w2|w3)\.weight",
            "{path}{w}.weight",
            rename={"w": {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}},
        ),
    ],
    otherwise=KEEP,
    name="kimi_linear",
)


def _upgrade_legacy_kda_gate_state(self, state: dict, expected_leaves: dict) -> dict:
    """Widen per-head KDA gate leaves from older native checkpoints and materialize loop state."""
    upgraded = []
    for key, value in list(state.items()):
        expected = expected_leaves.get(key)
        shape = getattr(value, "shape", None)
        if expected is None or shape is None or tuple(shape) == tuple(expected.shape):
            continue
        tail = tuple(str(part) for part in key[-2:])
        if tail[-1] != "dt_bias" and tail != ("f_b_proj", "weight"):
            continue
        want = tuple(expected.shape)
        if len(shape) != len(want) or tuple(shape[:-1]) != want[:-1] or not shape[-1] or want[-1] % shape[-1]:
            continue
        state[key] = jnp.repeat(value, want[-1] // shape[-1], axis=-1)
        upgraded.append(key)
    if upgraded:
        logger.warning(
            f"Widened {len(upgraded)} per-head KDA gate leaves (f_b_proj/dt_bias) from a checkpoint saved before "
            "Kimi-Linear used per-channel decay. Re-convert or fine-tune from the Hugging Face weights for exact parity."
        )
    return materialize_missing_loop_state(self.config, state, expected_leaves)


@register_module(TaskType.BASE_MODULE, config=KimiLinearConfig, model_type="kimi_linear")
class KimiLinearModel(BaseDecoderModel):
    """Kimi Linear hybrid attention (MLA + KDA) base transformer model."""

    _layer_class = KimiDecoderLayer
    _output_router_logits_supported = True
    _supports_hybrid_loop_kv = False

    _upgrade_legacy_native_state = _upgrade_legacy_kda_gate_state
    checkpoint_key_rules: ClassVar[KeyRuleSet] = KIMI_LINEAR_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def _build_norm(self, config, dtype, param_dtype, rngs):
        return _kimi_rms_norm(config.hidden_size, config, dtype, param_dtype, rngs)

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del dtype, param_dtype, precision, rngs
        if config.is_looped and config.attn_res_block_size is not None:
            raise ValueError("Looped execution cannot be combined with attn_res_block_size (Attention Residuals).")

    @cached_property
    def frequencies(self):
        """RoPE frequencies for MLA layers (``None`` when ``mla_use_nope`` is set)."""
        if getattr(self.config, "mla_use_nope", False):
            return None
        return self.config.get_basic_frequencies(
            head_size=self.config.qk_rope_head_dim,
            rotary_dim=self.config.qk_rope_head_dim,
            base=self.config.rope_theta,
        )

    def _place_candidates_on_layer_stage(self, candidates: tuple[Array, ...], layer_idx: int) -> tuple[Array, ...]:
        """Place concrete Attention-Residual candidates on ``layer_idx``'s stage mesh in eager MPMD."""
        if self._pipeline_stage_count() <= 1 or not candidates:
            return candidates
        if any(isinstance(candidate, jax.core.Tracer) for candidate in candidates):
            return candidates
        mesh = getattr(self.config, "mesh", None)
        if mesh is None or not getattr(mesh, "is_mpmd", False) or mesh.mpmd_mesh.mpmd_dim <= 1:
            return candidates
        owner, _ = self._layer_physical_stage_assignment(int(layer_idx), len(self.layers))
        stage_mesh = mesh.mpmd_mesh.submesh(owner)
        target_devices = set(stage_mesh.devices.flat)
        replicated = jax.sharding.NamedSharding(stage_mesh, jax.sharding.PartitionSpec())
        return tuple(
            c
            if (getattr(getattr(c, "sharding", None), "device_set", None) == target_devices)
            else jax.device_put(c, replicated)
            for c in candidates
        )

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
        """Forward pass through the Kimi Linear decoder trunk."""
        attn_res_block_size = self.config.attn_res_block_size
        if attn_res_block_size is None:
            if past_key_values is None:
                past_key_values = HybridCache.init_empty(self.config.num_cache_layers)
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

        if self.config.is_looped:
            raise ValueError("Looped execution cannot be combined with attn_res_block_size (Attention Residuals).")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")

        sequence_length = inputs_embeds.shape[1]
        assert sequence_length <= self.config.max_position_embeddings, (
            f"Maximum Position Embedding Reached! "
            f"(Expected <= {self.config.max_position_embeddings} got {sequence_length})"
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        all_router_logits = () if output_router_logits else None
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None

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
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        views = past_key_values.views if past_key_values is not None else None
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=True,
        )
        cache_views = views if trace_layers else None
        frequencies = self.frequencies

        def _layer_loop(block, carry):
            hs, cv, all_hs, all_attn, all_rl, idx = carry
            candidates = self._place_candidates_on_layer_stage(hs, int(idx))
            if int(idx) % attn_res_block_size == 0:
                block_residuals, hs = candidates, None
            else:
                block_residuals, hs = candidates[:-1], candidates[-1]
            if output_hidden_states:
                all_hs += (_attn_res_stream(block_residuals, hs),)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = block(
                    hidden_states=hs,
                    block_residuals=block_residuals,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    output_router_logits=output_router_logits,
                    frequencies=frequencies,
                )
            hs = self._mark_layer_stage_boundary(
                (*block_residuals, layer_outputs.hidden_states), idx, layers=self.layers
            )
            if output_attentions:
                all_attn += (layer_outputs.attention_weight,)
            cv = self._layer_cache_view_update(
                cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
            )
            if output_router_logits and layer_outputs.router_logits is not None:
                all_rl += (layer_outputs.router_logits,)
            return hs, cv, all_hs, all_attn, all_rl, idx + 1

        hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = self.layers.scan(
            _layer_loop,
            ((hidden_states,), cache_views, all_hidden_states, all_attentions, all_router_logits, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("text"),
        )
        hidden_states = checkpoint_name(self.norm(_attn_res_stream(hidden_states, None)), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
        )


@register_module(TaskType.CAUSAL_LM, config=KimiLinearConfig, model_type="kimi_linear")
class KimiLinearForCausalLM(BaseCausalLMModule[KimiLinearModel, KimiLinearConfig]):  # type: ignore
    """Kimi Linear model with a causal language modeling head."""

    _upgrade_legacy_native_state = _upgrade_legacy_kda_gate_state
    _task_type = TaskType.CAUSAL_LM
    _model_type = "kimi_linear"
    _config_class = KimiLinearConfig

    checkpoint_key_rules: ClassVar[KeyRuleSet] = KIMI_LINEAR_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: KimiLinearConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=KimiLinearModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", 0.001),
        )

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
        """Forward pass with causal LM head and MoE auxiliary loss."""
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
        return self.config.num_experts_per_token


__all__ = [
    "KimiDecoderLayer",
    "KimiDeltaAttention",
    "KimiLinearConfig",
    "KimiLinearForCausalLM",
    "KimiLinearModel",
    "KimiMLAAttention",
    "KimiSparseMoeBlock",
]
