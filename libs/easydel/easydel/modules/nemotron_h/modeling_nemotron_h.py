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

"""Spectrax implementation of NVIDIA's Nemotron-H hybrid architecture family.

Supports:
- **NVIDIA-Nemotron-3-Nano-30B-A3B**: Interleaved Mamba-2 (``M``), NoPE GQA
  Attention (``*``), and non-gated squared-ReLU MoE (``E``) blocks.
- **NVIDIA-Nemotron-3-Super-120B-A12B**: Adds LatentMoE bottlenecks
  (``fc1_latent_proj`` / ``fc2_latent_proj`` around ``moe_latent_size``) and
  MTP checkpoint key filtering (``mtp.*``).
- **NVIDIA-Nemotron-3.5-Lightning-30B-A3B** and **Nemotron-3.5 VL text backbones**:
  Explicit ``layers_block_type`` schedules, both per-expert (``experts.{i}.{up,down}_proj.weight``)
  and stacked 3D (``experts.{up,down}_proj``) HF weight formats, and both
  ``backbone.*`` and ``model.*`` checkpoint prefixes.

Building blocks:
- :class:`NemotronHMamba2Mixer` - Mamba-2 selective state-space mixer using
  shared :class:`ChannelMajorConv1D` and :class:`RMSNormGated`, backed by
  :class:`OperationRegistry` (``"ssm2"``) with packed eSurge decode/prefill support.
- :class:`NemotronHAttention` - :class:`UnifiedAttention` subclass using NoPE GQA.
- :class:`NemotronHMLP` - ungated two-layer MLP (squared ReLU by default).
- :class:`NemotronHTopkRouter` - fp32 sigmoid grouped top-k router with
  ``e_score_correction_bias``.
- :class:`NemotronHExperts` - ungated stacked MoE expert bank.
- :class:`NemotronHMoE` - :class:`BaseMoeModule` supporting standard MoE and LatentMoE
  with shared experts.
- :class:`NemotronHBlock` - pre-norm residual wrapper around one of the four mixers.
- :class:`NemotronHModel` - base decoder trunk (``TaskType.BASE_MODULE``).
- :class:`NemotronHForCausalLM` - causal LM head (``TaskType.CAUSAL_LM``).
"""

from __future__ import annotations

import math
import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import PartitionAxis, apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    HybridCacheView,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheConfig,
    RecurrentCacheView,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
    UnifiedAttentionCacheView,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.utils import (
    _save_attn_proj_fwd_policy,
    _save_moe_dispatch_fwd_policy,
    _save_moe_up_down_fwd_policy,
    _save_moe_up_fwd_policy,
    _save_moe_up_proj_fwd_policy,
    _save_ssm_conv_fwd_policy,
    _save_ssm_full_fwd_policy,
    _save_ssm_fwd_policy,
    _save_ssm_inproj_fwd_policy,
    auto_remat,
    blockwise_ffn,
)
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    Embed,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    RowParallelLinear,
    TopKRouter,
    UngatedMLP,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.linear_attention import Mamba2Mixer
from easydel.layers.moe import UngatedMoEExperts, make_sigmoid_bias_select_hook
from easydel.modules._base import BaseCausalLMModule
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .nemotron_h_configuration import NemotronHConfig

# Checkpoint key normalization rules covering Nano-3 (``backbone.*``), Super-3
# (``backbone.*`` / ``model.*`` + ``mtp.*`` + legacy ``embedding.weight``),
# Lightning-3.5 (``model.*`` + ``mtp.*``), and upstream transformers v5.
NEMOTRON_H_CAUSAL_LM_KEY_RULES = KeyRuleSet(
    [
        Map(r"^mtp\..*", None),
        Rewrite(r"^backbone\.", "model."),
        Rewrite(r"^model\.embedding\.weight$", "model.embeddings.weight"),
    ],
    otherwise=KEEP,
    name="nemotron_h_causal_lm",
)

NEMOTRON_H_BASE_KEY_RULES = KeyRuleSet(
    [
        Map(r"^mtp\..*", None),
        Map(r"^lm_head\..*", None),
        Rewrite(r"^(?:backbone|model)\.", ""),
        Rewrite(r"^embedding\.weight$", "embeddings.weight"),
    ],
    otherwise=KEEP,
    name="nemotron_h_base",
)


class NemotronHMamba2Mixer(Mamba2Mixer):
    """Mamba-2 selective state-space dual (SSD) mixer for Nemotron-H ``M`` blocks.

    Thin :class:`~easydel.layers.linear_attention.Mamba2Mixer` specialization
    mapping Nemotron-H's ``mamba_*`` config attributes, grouped gated RMSNorm,
    S4D-real ``A_log`` initialization, and ``resure`` hook.
    """

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H Mamba-2 mixer.

        Args:
            config: Model configuration carrying Mamba-2 hyperparameters.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        raw_limit = (
            (float(config.time_step_limit[0]), float(config.time_step_limit[1]))
            if config.time_step_limit is not None
            else (0.0, float("inf"))
        )
        # ``softplus(...)`` is already bounded in ``[0, +inf)``, so the default
        # ``(0.0, inf)`` limit is a mathematical no-op. Passing ``None`` skips
        # redundant ``jnp.clip`` forward/backward select ops in training and
        # unnecessary clamp instructions in ``ragged_ssm2`` inference while
        # preserving any non-trivial user limit verbatim.
        time_step_limit = (
            None if (raw_limit[0] <= 0.0 and math.isinf(raw_limit[1]) and raw_limit[1] > 0.0) else raw_limit
        )
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=int(config.hidden_size),
            num_heads=int(config.mamba_num_heads),
            head_dim=int(config.mamba_head_dim),
            intermediate_size=int(config.mamba_num_heads) * int(config.mamba_head_dim),
            ssm_state_size=int(config.ssm_state_size),
            n_groups=int(config.n_groups),
            conv_kernel_size=int(config.conv_kernel),
            chunk_size=int(config.chunk_size),
            use_conv_bias=bool(config.use_conv_bias),
            use_bias=bool(config.use_bias),
            out_proj_bias=bool(config.use_bias),
            hidden_act=config.mamba_hidden_act,
            layer_norm_epsilon=float(config.layer_norm_epsilon),
            use_gated_rmsnorm=True,
            norm_before_gate=False,
            norm_n_groups=int(config.n_groups),
            a_log_init="s4d_real",
            time_step_min=float(config.time_step_min),
            time_step_max=float(config.time_step_max),
            time_step_floor=float(config.time_step_floor),
            time_step_limit=time_step_limit,
            use_config_time_step_limit=False,
            rescale_prenorm_residual=bool(config.rescale_prenorm_residual),
            rngs=rngs,
        )


class NemotronHAttention(UnifiedAttention):
    """NoPE grouped-query causal self-attention for Nemotron-H ``*`` blocks.

    Nemotron-H attention layers omit rotary position embeddings entirely (NoPE),
    relying on the interleaved Mamba-2 layers for positional structure. Subclassing
    :class:`UnifiedAttention` and returning ``None`` from :meth:`_create_rotary`
    disables RoPE while retaining fused QKV layouts, checkpoint ``reform_param``
    rules, and full EasyDeL/eSurge attention kernel dispatch.
    """

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a Nemotron-H NoPE GQA layer.

        Args:
            config: Model configuration with attention geometry.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window,
        )

    def _create_rotary(self, config: NemotronHConfig, dtype: jnp.dtype):
        """Disable RoPE (Nemotron-H uses NoPE attention)."""
        del config, dtype
        return None


class NemotronHMLP(UngatedMLP):
    """Ungated two-layer MLP (``down_proj(act_fn(up_proj(x)))``) for Nemotron-H.

    Thin :class:`~easydel.layers.UngatedMLP` subclass used for both standalone
    ``-`` MLP layers (with ``config.intermediate_size``) and MoE shared experts
    (with ``config.moe_shared_expert_intermediate_size``). Defaults to squared
    ReLU (``mlp_hidden_act="relu2"``).
    """

    def __init__(
        self,
        config: NemotronHConfig,
        intermediate_size: int | None = None,
        hidden_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        checkpoint_names: tuple[str | None, str | None, str | None, str | None] | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H ungated MLP.

        Args:
            config: Model configuration.
            intermediate_size: Hidden FFN width; defaults to ``config.intermediate_size``.
            hidden_size: Input/output width; defaults to ``config.hidden_size``.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            checkpoint_names: Optional override for ``(up, act, down, output)``
                checkpoint target tags.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_bias=config.mlp_bias,
            hidden_act=config.mlp_hidden_act,
            checkpoint_names=checkpoint_names,
            rngs=rngs,
        )


class NemotronHTopkRouter(TopKRouter):
    """Nemotron-H MoE router emitting fp32 logits plus ``e_score_correction_bias``.

    Thin :class:`TopKRouter` subclass preserving ``gate.weight`` and
    ``gate.e_score_correction_bias`` (fp32, replicated, standalone ``spx.Module``).
    """

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H MoE router.

        Args:
            config: Model configuration with MoE routing parameters.
            dtype: Compute dtype metadata.
            param_dtype: Storage dtype for the router weight matrix.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        self.config = config
        self.n_routed_experts = int(config.n_routed_experts)
        self.gating_dim = int(config.hidden_size)
        # When weights and activations share bf16/fp16 storage, accumulate directly
        # into fp32 via Tensor Core MMA (``weight_to_input``) instead of upcasting the
        # full ``(batch, seq_len, hidden_size)`` activation tensor to fp32 in fwd/remat
        # (bf16*bf16 products are exact in fp32 while eliminating ~1.4 GiB/layer of
        # ``loop_convert_fusion`` traffic at 131K context). Keep ``compute_dtype``
        # whenever router weights have higher precision than activations (e.g. fp32).
        router_cast_mode: tp.Literal["compute_dtype", "weight_to_input"] = (
            "weight_to_input"
            if jnp.dtype(param_dtype) == jnp.dtype(dtype)
            and jnp.dtype(param_dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
            else "compute_dtype"
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            input_cast_mode=router_cast_mode,
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )


class NemotronHExperts(UngatedMoEExperts):
    """Stacked ungated routed experts for Nemotron-H MoE / LatentMoE blocks.

    Thin :class:`~easydel.layers.moe.UngatedMoEExperts` specialization preserving
    Nemotron-H's ``experts.{up_proj,down_proj}`` HF parameter paths, LatentMoE
    input/output width (``config.moe_expert_hidden_size``), and checkpoint tags.
    """

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H stacked routed expert bank.

        Args:
            config: Model configuration.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            num_experts=config.n_routed_experts,
            hidden_size=int(config.moe_expert_hidden_size),
            intermediate_size=int(config.moe_intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=config.mlp_bias,
            hidden_act=config.mlp_hidden_act,
            transpose_reform_weights=True,
            use_post_expert_norm=False,
            apply_logical_sharding_in_forward=False,
            checkpoint_names=("mlp_up", "mlp_act", "mlp_down", "mlp_output"),
            rngs=rngs,
        )


class NemotronHMoE(BaseMoeModule):
    """Sparse MoE and LatentMoE block for Nemotron-H ``E`` layers.

    - Routes tokens on full-width ``hidden_states`` via :class:`NemotronHTopkRouter`
      and :func:`moe_group_topk_select` (sigmoid + ``e_score_correction_bias`` +
      optional grouped top-k + normalization + ``routed_scaling_factor``).
    - When ``config.moe_latent_size`` is set (Nemotron-3 Super LatentMoE), projects
      hidden states down via ``fc1_latent_proj`` before routing through ungated
      experts (``gated=False``) in latent space and projects back via
      ``fc2_latent_proj``.
    - Always adds the full-width ``shared_experts`` branch on the block input when
      ``config.n_shared_experts > 0``.
    """

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H MoE / LatentMoE block.

        Args:
            config: Model configuration with MoE / LatentMoE hyperparameters.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        expert_hidden_size = int(config.moe_expert_hidden_size)
        super().__init__(
            config=config,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=expert_hidden_size,
            lbl_coef=getattr(config, "router_aux_loss_coef", None),
            rzl_coef=getattr(config, "router_z_loss_coef", None),
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.experts = NemotronHExperts(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.gate = NemotronHTopkRouter(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        # The select hook applies sigmoid scoring itself on the fp32 router logits.
        self.moe_hooks = self.moe_hooks.replace(normalize_gate_logits=lambda x: x)

        if config.n_shared_experts > 0:
            self.shared_experts: NemotronHMLP | None = NemotronHMLP(
                config=config,
                intermediate_size=config.moe_shared_expert_intermediate_size,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                checkpoint_names=("moe_shared_up", "mlp_act", "mlp_down", "mlp_output"),
                rngs=rngs,
            )
        else:
            self.shared_experts = None

        if config.moe_latent_size is not None:
            self.fc1_latent_proj: ColumnParallelLinear | None = ColumnParallelLinear(
                config.hidden_size,
                config.moe_latent_size,
                use_bias=config.mlp_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                rngs=rngs,
            )
            self.fc2_latent_proj: RowParallelLinear | None = RowParallelLinear(
                config.moe_latent_size,
                config.hidden_size,
                use_bias=config.mlp_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
                rngs=rngs,
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_latent_proj = None

    @staticmethod
    def _select_hook(
        config: NemotronHConfig,
        e_score_correction_bias: Array | None,
    ) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
        """Build the Nemotron-H sigmoid grouped top-k selection hook bound to the live bias."""
        return make_sigmoid_bias_select_hook(
            n_routed_experts=config.n_routed_experts,
            e_score_correction_bias=e_score_correction_bias,
            n_group=config.n_group,
            topk_group=config.topk_group,
            group_topk_k=2,
            norm_topk_prob=bool(config.norm_topk_prob),
            routed_scaling_factor=config.routed_scaling_factor,
            norm_eps=1e-20,
        )

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Run routed experts (optionally in latent space) plus shared experts.

        Args:
            hidden_states: Input activations ``(batch, seq_len, hidden_size)``.

        Returns:
            Tuple ``(output, router_logits)`` where ``output`` has shape
            ``(batch, seq_len, hidden_size)`` and ``router_logits`` has shape
            ``(batch * seq_len, n_routed_experts)``.
        """
        residuals = hidden_states
        select_hook = self._select_hook(self.config, self.gate.e_score_correction_bias.value)
        hooks = self.moe_hooks.replace(select_hook=select_hook)

        wi_bias = self.experts.up_proj.bias.value if self.config.mlp_bias else None
        wd_bias = self.experts.down_proj.bias.value if self.config.mlp_bias else None

        if self.fc1_latent_proj is not None and self.fc2_latent_proj is not None:
            expert_input = checkpoint_name(self.fc1_latent_proj(hidden_states), "moe_latent_down")
            routed_out, router_logits = self.moe_call(
                hidden_state=expert_input,
                gate_hidden_state=hidden_states,
                gate_layer=self.gate,
                expert_layer=self.experts,
                wi_kernel=self.experts.up_proj.kernel_view(),
                wu_kernel=None,
                wd_kernel=self.experts.down_proj.kernel_view(),
                wi_bias=wi_bias,
                wd_bias=wd_bias,
                act_fn=self.experts.act_fn,
                gated=False,
                hooks=hooks,
                layer_idx=self.layer_idx,
                shared_expert=None,
            )
            out = checkpoint_name(self.fc2_latent_proj(routed_out), "moe_latent_up")
        else:
            out, router_logits = self.moe_call(
                hidden_state=hidden_states,
                gate_layer=self.gate,
                expert_layer=self.experts,
                wi_kernel=self.experts.up_proj.kernel_view(),
                wu_kernel=None,
                wd_kernel=self.experts.down_proj.kernel_view(),
                wi_bias=wi_bias,
                wd_bias=wd_bias,
                act_fn=self.experts.act_fn,
                gated=False,
                hooks=hooks,
                layer_idx=self.layer_idx,
                shared_expert=None,
            )

        if self.shared_experts is not None:
            shared_out = self.shared_experts(residuals)
            out = out + shared_out.astype(out.dtype)

        out = apply_logical_sharding(
            out,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class NemotronHBlock(spx.Module):
    """Single pre-norm residual decoder block in the Nemotron-H hybrid stack.

    Instantiates one mixer chosen by ``config.layers_block_type[layer_idx]``:
    - ``"linear_attention"`` -> :class:`NemotronHMamba2Mixer`
    - ``"full_attention"`` -> :class:`NemotronHAttention`
    - ``"mlp"`` -> :class:`NemotronHMLP`
    - ``"moe"`` -> :class:`NemotronHMoE`
    """

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a Nemotron-H decoder block.

        Args:
            config: Model configuration.
            layer_idx: Zero-based layer index selecting ``layers_block_type[layer_idx]``.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.

        Raises:
            ValueError: If ``layers_block_type[layer_idx]`` is unrecognized.
        """
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = bool(config.residual_in_fp32)
        self.block_type = config.layers_block_type[self.layer_idx]

        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            fp32_scale=True,
            output_dtype=dtype,
            rngs=rngs,
        )

        if self.block_type == "linear_attention":
            self.mixer: spx.Module = NemotronHMamba2Mixer(
                config=config,
                layer_idx=self.layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        elif self.block_type == "full_attention":
            self.mixer = NemotronHAttention(
                config=config,
                layer_idx=self.layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        elif self.block_type == "mlp":
            self.mixer = NemotronHMLP(
                config=config,
                intermediate_size=config.intermediate_size,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        elif self.block_type == "moe":
            self.mixer = NemotronHMoE(
                config=config,
                layer_idx=self.layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        else:
            raise ValueError(f"Unsupported Nemotron-H block_type {self.block_type!r} at layer {self.layer_idx}.")

    def _forward_impl(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Apply pre-norm, the block's single mixer, and residual addition."""
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.astype(jnp.float32)

        attention_weight = None
        router_logits = None
        updated_cache_view = cache_view

        if self.block_type == "linear_attention":
            mixer = tp.cast(NemotronHMamba2Mixer, self.mixer)
            hidden_states, updated_cache_view = mixer(
                hidden_states,
                mask_info=mask_info,
                cache_view=tp.cast("RecurrentCacheView | HybridCacheView | None", cache_view),
                cache_metadata=tp.cast("OperationsMetadata | None", cache_metadata),
            )
        elif self.block_type == "full_attention":
            attn = tp.cast(NemotronHAttention, self.mixer)
            attn_out = attn(
                hidden_states,
                mask_info=mask_info,
                position_ids=position_ids,
                mode=mode,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                frequencies=None,
            )
            hidden_states = attn_out.attention_output
            attention_weight = attn_out.attention_weight if output_attentions else None
            updated_cache_view = attn_out.cache_view
        elif self.block_type == "mlp":
            mlp = tp.cast(NemotronHMLP, self.mixer)
            if self.config.use_scan_mlp:
                hidden_states = blockwise_ffn(mlp, hidden_states, self.config.scan_mlp_chunk_size)
            else:
                hidden_states = mlp(hidden_states)
        elif self.block_type == "moe":
            moe = tp.cast(NemotronHMoE, self.mixer)
            hidden_states, moe_router_logits = moe(hidden_states)
            if output_router_logits:
                router_logits = moe_router_logits
        else:
            raise ValueError(f"Unsupported Nemotron-H block_type: {self.block_type!r}")

        hidden_states = residual + hidden_states
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attention_weight,
            router_logits=router_logits,
            cache_view=updated_cache_view,
        )

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Apply pre-norm, the block's single mixer, and residual addition.

        Args:
            hidden_states: Input activations ``(batch, seq_len, hidden_size)``.
            mask_info: Mask / packing metadata.
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode (train/prefill/decode).
            cache_view: Per-layer cache view (``None`` for stateless MLP/MoE blocks).
            cache_metadata: Runtime cache/eSurge metadata.
            output_attentions: Whether to return attention probabilities on attention blocks.
            output_router_logits: Whether to return router logits on MoE blocks.

        Returns:
            :class:`DecoderLayerOutput` with updated hidden states and optional cache/diagnostics.
        """
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematNothingBlock(NemotronHBlock):
    """Non-attention :class:`NemotronHBlock` specialization rematted with ``nothing_saveable``."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under ``nothing_saveable`` remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematAttnFwdBlock(NemotronHBlock):
    """Attention :class:`NemotronHBlock` specialization rematted with ``save_attn_fwd``."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under ``save_attn_fwd`` remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematSsmFwdBlock(NemotronHBlock):
    """Mamba-2 :class:`NemotronHBlock` specialization saving chunked SSM-2 forward outputs/states."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under SSM-2 forward remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematMoeUpFwdBlock(NemotronHBlock):
    """MoE :class:`NemotronHBlock` specialization saving routed up-projection GMM outputs."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under MoE up-projection remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematAttnProjFwdBlock(NemotronHBlock):
    """Attention :class:`NemotronHBlock` specialization saving attention outputs/LSE and QKV projections."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under attention + QKV projection remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


def _save_moe_up_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save routed MoE up-projection GMM outputs plus EP dispatch ``all_to_all`` activations."""
    return _save_moe_up_fwd_policy(prim, *avals, **params) or _save_moe_dispatch_fwd_policy(prim, *avals, **params)


def _save_moe_up_proj_dispatch_fwd_policy(prim, *avals, **params) -> bool:
    """Save routed + shared MoE up-projection outputs plus EP dispatch ``all_to_all`` activations."""
    return _save_moe_up_proj_fwd_policy(prim, *avals, **params) or _save_moe_dispatch_fwd_policy(prim, *avals, **params)


class _NemotronHRematMoeDispatchFwdBlock(NemotronHBlock):
    """MoE :class:`NemotronHBlock` specialization saving routed up-proj GMM and EP dispatch outputs."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under routed MoE up + EP dispatch remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematMoeUpProjDispatchFwdBlock(NemotronHBlock):
    """MoE :class:`NemotronHBlock` specialization saving routed + shared up-proj and EP dispatch outputs."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under full MoE up-proj + EP dispatch remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematMoeUpProjFwdBlock(NemotronHBlock):
    """MoE :class:`NemotronHBlock` specialization saving routed and shared-expert up projections."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under routed + shared MoE up-projection remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematSsmInProjFwdBlock(NemotronHBlock):
    """Mamba-2 :class:`NemotronHBlock` specialization saving SSM-2 fwd plus ``in_proj`` split residuals."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under SSM-2 + ``in_proj`` forward remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematSsmConvFwdBlock(NemotronHBlock):
    """Mamba-2 :class:`NemotronHBlock` specialization saving SSM-2, ``in_proj``, conv1d, and gated norm."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under SSM-2 + conv/norm forward remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematSsmFullFwdBlock(NemotronHBlock):
    """Mamba-2 :class:`NemotronHBlock` specialization saving full SSM-2 forward path."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under full SSM-2 forward remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHRematMoeUpDownFwdBlock(NemotronHBlock):
    """MoE :class:`NemotronHBlock` specialization saving routed up- and down-projection GMM outputs."""

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: (
            TransformerCacheView
            | RaggedPagesCacheView
            | UnifiedAttentionCacheView
            | RecurrentCacheView
            | HybridCacheView
            | None
        ) = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        """Delegate to :meth:`NemotronHBlock._forward_impl` under routed MoE up + down GMM remat."""
        return self._forward_impl(
            hidden_states=hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
        )


class _NemotronHCacheMixin:
    """Recurrent cache-geometry override for Nemotron-H's Mamba-2 layers.

    Stateless MoE/MLP layers (``view_class is None``) and per-layer cache view
    allocation are handled directly by :meth:`EasyGenerationMixin.init_operations_cache_config`
    and :meth:`EasyGenerationMixin.init_operations_cache`. This mixin supplies only
    Nemotron-H's Mamba-2 recurrent dimensions.
    """

    def create_recurrent_cache_config(self, batch_size: int) -> RecurrentCacheConfig:
        """Create a :class:`RecurrentCacheConfig` matching Nemotron-H's Mamba-2 geometry."""
        text_config: NemotronHConfig = self.config.get_text_config()  # type: ignore[attr-defined]
        partition_axis = getattr(text_config, "partition_axis", None) or PartitionAxis()
        num_hidden_layers = int(
            getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 1)
        )
        return RecurrentCacheConfig.create(
            num_hidden_layers=num_hidden_layers,
            partition_axis=partition_axis,
            batch_size=int(batch_size),
            conv_dim=int(text_config.mamba_conv_dim),
            conv_kernel_size=int(text_config.conv_kernel),
            recurrent_state_shape=(
                int(text_config.mamba_num_heads),
                int(text_config.mamba_head_dim),
                int(text_config.ssm_state_size),
            ),
        )


@register_module(TaskType.BASE_MODULE, config=NemotronHConfig, model_type="nemotron_h")
class NemotronHModel(_NemotronHCacheMixin, EasyDeLBaseModule):
    """Nemotron-H hybrid decoder backbone (registered as ``TaskType.BASE_MODULE``).

    Composes token embeddings, a heterogeneous stack of :class:`NemotronHBlock`
    layers (Mamba-2 / NoPE GQA / squared-ReLU MLP / MoE or LatentMoE), and a final
    fp32-scaled RMSNorm (``norm_f``).
    """

    checkpoint_key_rules: ClassVar[KeyRuleSet] = NEMOTRON_H_BASE_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H base decoder backbone.

        Args:
            config: Model configuration.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embeddings = Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        gc_policy = config.gradient_checkpointing
        gc_policy_name = gc_policy.value if hasattr(gc_policy, "value") else gc_policy
        remat_ssm_inproj_block = None
        remat_moe_quarter_block = None
        remat_moe_third_block = None
        remat_moe_five_twelfths_block = None
        remat_moe_half_block = None
        remat_moe_60pct_block = None
        remat_moe_65pct_block = None
        remat_moe_two_thirds_block = None
        remat_moe_70pct_block = None
        remat_moe_three_quarters_block = None
        remat_moe_most_block = None
        remat_moe_90pct_block = None
        remat_moe_near_all_block = None
        remat_moe_up_down_block = None
        remat_moe_half_dispatch_block = None
        if gc_policy_name in (
            "save_attn_fwd",
            "save_attn_moe_fwd",
            "save_attn_ssm_fwd",
            "save_attn_ssm_quarter_moe_fwd",
            "save_attn_ssm_third_moe_fwd",
            "save_attn_ssm_five_twelfths_moe_fwd",
            "save_attn_ssm_half_moe_fwd",
            "save_attn_ssm_half_moe_half_wy_fwd",
            "save_attn_ssm_half_moe_wy_fwd",
            "save_attn_ssm_60pct_moe_fwd",
            "save_attn_ssm_60pct_moe_quarter_wy_fwd",
            "save_attn_ssm_60pct_moe_half_wy_fwd",
            "save_attn_ssm_60pct_moe_wy_fwd",
            "save_attn_ssm_65pct_moe_fwd",
            "save_attn_ssm_two_thirds_moe_fwd",
            "save_attn_ssm_70pct_moe_fwd",
            "save_attn_ssm_three_quarters_moe_fwd",
            "save_attn_ssm_most_moe_fwd",
            "save_attn_ssm_90pct_moe_fwd",
            "save_attn_ssm_near_all_moe_fwd",
            "save_attn_ssm_moe_fwd",
            "save_attn_ssm_moe_half_dispatch_fwd",
            "save_attn_ssm_moe_dispatch_fwd",
            "save_attn_ssm_moe_half_wy_fwd",
            "save_attn_ssm_moe_two_thirds_wy_fwd",
            "save_attn_ssm_moe_70pct_wy_fwd",
            "save_attn_ssm_moe_three_quarters_wy_fwd",
            "save_attn_ssm_moe_80pct_wy_fwd",
            "save_attn_ssm_moe_90pct_wy_fwd",
            "save_attn_ssm_moe_wy_fwd",
            "save_attn_ssm_moe_proj_fwd",
            "save_attn_ssm_inproj_moe_fwd",
            "save_attn_ssm_moe_down_fwd",
            "save_attn_ssm_conv_moe_fwd",
            "save_attn_ssm_full_moe_fwd",
        ):
            remat_nothing_block = auto_remat(
                _NemotronHRematNothingBlock,
                policy="nothing_saveable",
            )
            remat_attn_block = (
                auto_remat(_NemotronHRematAttnProjFwdBlock, policy=_save_attn_proj_fwd_policy)
                if gc_policy_name
                in (
                    "save_attn_ssm_moe_proj_fwd",
                    "save_attn_ssm_inproj_moe_fwd",
                    "save_attn_ssm_moe_down_fwd",
                    "save_attn_ssm_conv_moe_fwd",
                    "save_attn_ssm_full_moe_fwd",
                )
                else auto_remat(_NemotronHRematAttnFwdBlock, policy="save_attn_fwd")
            )
            if gc_policy_name == "save_attn_ssm_conv_moe_fwd":
                remat_ssm_block = auto_remat(_NemotronHRematSsmConvFwdBlock, policy=_save_ssm_conv_fwd_policy)
            elif gc_policy_name == "save_attn_ssm_full_moe_fwd":
                remat_ssm_block = auto_remat(_NemotronHRematSsmFullFwdBlock, policy=_save_ssm_full_fwd_policy)
            elif gc_policy_name in (
                "save_attn_ssm_fwd",
                "save_attn_ssm_quarter_moe_fwd",
                "save_attn_ssm_third_moe_fwd",
                "save_attn_ssm_five_twelfths_moe_fwd",
                "save_attn_ssm_half_moe_fwd",
                "save_attn_ssm_half_moe_half_wy_fwd",
                "save_attn_ssm_half_moe_wy_fwd",
                "save_attn_ssm_60pct_moe_fwd",
                "save_attn_ssm_60pct_moe_quarter_wy_fwd",
                "save_attn_ssm_60pct_moe_half_wy_fwd",
                "save_attn_ssm_60pct_moe_wy_fwd",
                "save_attn_ssm_65pct_moe_fwd",
                "save_attn_ssm_two_thirds_moe_fwd",
                "save_attn_ssm_70pct_moe_fwd",
                "save_attn_ssm_three_quarters_moe_fwd",
                "save_attn_ssm_most_moe_fwd",
                "save_attn_ssm_90pct_moe_fwd",
                "save_attn_ssm_near_all_moe_fwd",
                "save_attn_ssm_moe_fwd",
                "save_attn_ssm_moe_half_dispatch_fwd",
                "save_attn_ssm_moe_dispatch_fwd",
                "save_attn_ssm_moe_half_wy_fwd",
                "save_attn_ssm_moe_two_thirds_wy_fwd",
                "save_attn_ssm_moe_70pct_wy_fwd",
                "save_attn_ssm_moe_three_quarters_wy_fwd",
                "save_attn_ssm_moe_80pct_wy_fwd",
                "save_attn_ssm_moe_90pct_wy_fwd",
                "save_attn_ssm_moe_wy_fwd",
                "save_attn_ssm_moe_proj_fwd",
                "save_attn_ssm_inproj_moe_fwd",
                "save_attn_ssm_moe_down_fwd",
            ):
                remat_ssm_block = auto_remat(_NemotronHRematSsmFwdBlock, policy=_save_ssm_fwd_policy)
            else:
                remat_ssm_block = remat_nothing_block
            if gc_policy_name == "save_attn_ssm_inproj_moe_fwd":
                remat_ssm_inproj_block = auto_remat(
                    _NemotronHRematSsmInProjFwdBlock,
                    policy=_save_ssm_inproj_fwd_policy,
                )
            if gc_policy_name == "save_attn_ssm_full_moe_fwd":
                remat_moe_block = auto_remat(
                    _NemotronHRematMoeUpProjDispatchFwdBlock,
                    policy=_save_moe_up_proj_dispatch_fwd_policy,
                )
            elif gc_policy_name in (
                "save_attn_ssm_moe_proj_fwd",
                "save_attn_ssm_conv_moe_fwd",
            ):
                remat_moe_block = auto_remat(_NemotronHRematMoeUpProjFwdBlock, policy=_save_moe_up_proj_fwd_policy)
            elif gc_policy_name == "save_attn_ssm_moe_dispatch_fwd":
                remat_moe_block = auto_remat(
                    _NemotronHRematMoeDispatchFwdBlock,
                    policy=_save_moe_up_dispatch_fwd_policy,
                )
            elif gc_policy_name in (
                "save_attn_moe_fwd",
                "save_attn_ssm_moe_fwd",
                "save_attn_ssm_moe_half_dispatch_fwd",
                "save_attn_ssm_moe_half_wy_fwd",
                "save_attn_ssm_moe_two_thirds_wy_fwd",
                "save_attn_ssm_moe_70pct_wy_fwd",
                "save_attn_ssm_moe_three_quarters_wy_fwd",
                "save_attn_ssm_moe_80pct_wy_fwd",
                "save_attn_ssm_moe_90pct_wy_fwd",
                "save_attn_ssm_moe_wy_fwd",
                "save_attn_ssm_inproj_moe_fwd",
                "save_attn_ssm_moe_down_fwd",
            ):
                remat_moe_block = auto_remat(_NemotronHRematMoeUpFwdBlock, policy=_save_moe_up_fwd_policy)
                if gc_policy_name == "save_attn_ssm_moe_half_dispatch_fwd":
                    remat_moe_half_dispatch_block = auto_remat(
                        _NemotronHRematMoeDispatchFwdBlock,
                        policy=_save_moe_up_dispatch_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_moe_down_fwd":
                    remat_moe_up_down_block = auto_remat(
                        _NemotronHRematMoeUpDownFwdBlock,
                        policy=_save_moe_up_down_fwd_policy,
                    )
            else:
                remat_moe_block = remat_nothing_block
                if gc_policy_name == "save_attn_ssm_quarter_moe_fwd":
                    remat_moe_quarter_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_third_moe_fwd":
                    remat_moe_third_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_five_twelfths_moe_fwd":
                    remat_moe_five_twelfths_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name in (
                    "save_attn_ssm_half_moe_fwd",
                    "save_attn_ssm_half_moe_half_wy_fwd",
                    "save_attn_ssm_half_moe_wy_fwd",
                ):
                    remat_moe_half_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name in (
                    "save_attn_ssm_60pct_moe_fwd",
                    "save_attn_ssm_60pct_moe_quarter_wy_fwd",
                    "save_attn_ssm_60pct_moe_half_wy_fwd",
                    "save_attn_ssm_60pct_moe_wy_fwd",
                ):
                    remat_moe_60pct_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_65pct_moe_fwd":
                    remat_moe_65pct_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_two_thirds_moe_fwd":
                    remat_moe_two_thirds_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_70pct_moe_fwd":
                    remat_moe_70pct_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_three_quarters_moe_fwd":
                    remat_moe_three_quarters_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_most_moe_fwd":
                    remat_moe_most_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_90pct_moe_fwd":
                    remat_moe_90pct_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
                elif gc_policy_name == "save_attn_ssm_near_all_moe_fwd":
                    remat_moe_near_all_block = auto_remat(
                        _NemotronHRematMoeUpFwdBlock,
                        policy=_save_moe_up_fwd_policy,
                    )
            block_cls_by_type = {
                "full_attention": remat_attn_block,
                "linear_attention": remat_ssm_block,
                "moe": remat_moe_block,
                "mlp": remat_nothing_block,
            }
        else:
            remat_block = auto_remat(
                NemotronHBlock,
                policy=gc_policy,
                save_names=config.gradient_checkpointing_targets,
                exclude_names=config.gradient_checkpointing_targets,
            )
            block_cls_by_type = {
                "full_attention": remat_block,
                "linear_attention": remat_block,
                "moe": remat_block,
                "mlp": remat_block,
            }

        self.layers = nn.ModuleList([])
        mamba_ordinal = 0
        moe_ordinal = 0
        for layer_idx in range(config.num_hidden_layers):
            block_type = config.layers_block_type[layer_idx]
            block_cls = block_cls_by_type[block_type]
            if block_type == "linear_attention":
                # 14 of 23 Mamba-2 layers on 52L Nemotron-3.5 (ordinals % 5 in {0, 2, 3})
                # = +35.22 GiB plus +6.75 GiB for 6x attn_qkv -> ~242.8 / 251.6 GiB on B300 @ 131K.
                if remat_ssm_inproj_block is not None and (mamba_ordinal % 5) in (0, 2, 3):
                    block_cls = remat_ssm_inproj_block
                mamba_ordinal += 1
            elif block_type == "moe":
                # 6 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 4 == 0).
                if remat_moe_quarter_block is not None and (moe_ordinal % 4) == 0:
                    block_cls = remat_moe_quarter_block
                # 8 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 3 == 0).
                elif remat_moe_third_block is not None and (moe_ordinal % 3) == 0:
                    block_cls = remat_moe_third_block
                # 10 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 5 in {0, 2}).
                elif remat_moe_five_twelfths_block is not None and (moe_ordinal % 5) in (0, 2):
                    block_cls = remat_moe_five_twelfths_block
                # 14 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 5 in {0, 2, 3})
                # = +40.9 GiB over save_attn_ssm_fwd -> ~231 / 251.6 GiB under streaming ZeRO-2.
                elif remat_moe_half_block is not None and (moe_ordinal % 5) in (0, 2, 3):
                    block_cls = remat_moe_half_block
                # 14 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 5 in {0, 2, 4}).
                elif remat_moe_60pct_block is not None and (moe_ordinal % 5) in (0, 2, 4):
                    block_cls = remat_moe_60pct_block
                # 15 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 20 not in {0, 3, 6, 9, 12, 15, 18}).
                elif remat_moe_65pct_block is not None and (moe_ordinal % 20) not in (0, 3, 6, 9, 12, 15, 18):
                    block_cls = remat_moe_65pct_block
                # 15 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 3 != 0).
                elif remat_moe_two_thirds_block is not None and (moe_ordinal % 3) != 0:
                    block_cls = remat_moe_two_thirds_block
                # 16 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 10 not in {0, 3, 7}).
                elif remat_moe_70pct_block is not None and (moe_ordinal % 10) not in (0, 3, 7):
                    block_cls = remat_moe_70pct_block
                # 17 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 4 != 0).
                elif remat_moe_three_quarters_block is not None and (moe_ordinal % 4) != 0:
                    block_cls = remat_moe_three_quarters_block
                # 19 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 5 != 4; skips 4, 9, 14, 19)
                # saves 5 more MoE layers (~60-75 ms/mb) while keeping ~5-8 GiB headroom for
                # 1-layer-pipelined ZeRO-2 RS on 251.6 GiB B300.
                elif remat_moe_most_block is not None and (moe_ordinal % 5) != 4:
                    block_cls = remat_moe_most_block
                # 21 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 12 != 0; skips 0, 12)
                # -> ~161.5 GiB temp vs 165.0 GiB free (+3.5 GiB margin on B300 ZeRO-2).
                elif remat_moe_90pct_block is not None and (moe_ordinal % 12) != 0:
                    block_cls = remat_moe_90pct_block
                # 22 of 23 MoE layers on 52L Nemotron-3.5 (ordinals >= 1; skips 0)
                # -> ~163.9 GiB temp vs 165.0 GiB free (+1.1 GiB margin on B300 ZeRO-2).
                elif remat_moe_near_all_block is not None and moe_ordinal >= 1:
                    block_cls = remat_moe_near_all_block
                elif remat_moe_half_dispatch_block is not None and (moe_ordinal % 2) == 0:
                    block_cls = remat_moe_half_dispatch_block
                # 9 of 23 MoE layers on 52L Nemotron-3.5 (ordinals % 5 in {0, 3})
                # = +35.44 GiB plus +6.75 GiB for 6x attn_qkv -> ~243.0 / 251.6 GiB on B300 @ 131K.
                elif remat_moe_up_down_block is not None and (moe_ordinal % 5) in (0, 3):
                    block_cls = remat_moe_up_down_block
                moe_ordinal += 1
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    block_cls(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

        with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
            self.norm_f = RMSNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
                fp32_scale=True,
                rngs=rngs,
            )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: HybridCache | TransformerCache | RaggedPagesCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeModelOutput:
        """Forward pass through the Nemotron-H decoder trunk.

        Args:
            input_ids: Token indices ``(batch, seq_len)``. Mutually exclusive with
                ``inputs_embeds``.
            inputs_embeds: Pre-computed embeddings ``(batch, seq_len, hidden_size)``.
            attention_mask: Token validity mask ``(batch, seq_len)``.
            mask_info: Pre-built :class:`MaskInfo` (overrides ``attention_mask``).
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode; inferred automatically when ``None``.
            past_key_values: Hybrid/Transformer/Paged cache threaded across layers.
            cache_metadata: Runtime cache or eSurge packed metadata.
            output_attentions: Whether to collect attention weights from attention blocks.
            output_hidden_states: Whether to collect hidden states before each block and
                after ``norm_f``.
            output_router_logits: Whether to collect router logits from MoE blocks.

        Returns:
            :class:`MoeModelOutput` containing ``last_hidden_state``, optional
            ``hidden_states`` / ``attentions`` / ``router_logits``, and updated
            ``past_key_values``.

        Raises:
            ValueError: If neither or both of ``input_ids`` and ``inputs_embeds`` are given.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )

        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embeddings(input_ids.astype("i4")), "embeddings")

        sequence_length = inputs_embeds.shape[1]
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids

        if mode is None:
            if sequence_length == 1 and past_key_values is not None:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN

        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        residual_dtype_changes = bool(self.config.residual_in_fp32 and hidden_states.dtype != jnp.float32)

        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=bool(output_hidden_states),
            output_attentions=bool(output_attentions),
            cache_views=views,
            extra=needs_trace_cache or bool(output_router_logits) or residual_dtype_changes,
        )
        cache_views = views if trace_layers else None

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        def _layer_loop(block, carry):
            hidden_states, cv, all_hidden_states, all_attentions, all_router_logits, idx = carry
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = block(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    output_attentions=bool(output_attentions),
                    output_router_logits=bool(output_router_logits),
                )

            hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)

            if output_attentions and layer_outputs.attention_weight is not None:
                all_attentions += (layer_outputs.attention_weight,)

            cv = self._layer_cache_view_update(
                cv,
                idx,
                layer_outputs.cache_view,
                enabled=trace_layers,
                cache=past_key_values,
            )

            if output_router_logits and layer_outputs.router_logits is not None:
                all_router_logits += (layer_outputs.router_logits,)

            return hidden_states, cv, all_hidden_states, all_attentions, all_router_logits, idx + 1

        hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, cache_views, all_hidden_states, all_attentions, all_router_logits, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("text"),
        )

        hidden_states = checkpoint_name(self.norm_f(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
        )

    def get_encoder(self):
        """Raise :class:`NotImplementedError` (Nemotron-H is decoder-only)."""
        raise NotImplementedError("Nemotron-H is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the decoder trunk."""
        return self

    def get_lm_head(self):
        """Raise :class:`NotImplementedError` (base backbone has no LM head)."""
        raise NotImplementedError("NemotronHModel does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding module."""
        return self.embeddings


@register_module(TaskType.CAUSAL_LM, config=NemotronHConfig, model_type="nemotron_h")
class NemotronHForCausalLM(_NemotronHCacheMixin, BaseCausalLMModule[NemotronHModel, NemotronHConfig]):  # type: ignore
    """Nemotron-H causal language model (registered as ``TaskType.CAUSAL_LM``).

    Wraps :class:`NemotronHModel` with an unbiased ``lm_head`` projection and
    supports Nano-3, Super-3 (LatentMoE), and Lightning-3.5 HF checkpoints via
    :data:`NEMOTRON_H_CAUSAL_LM_KEY_RULES` (renaming ``backbone.*`` -> ``model.*``
    and ignoring ``mtp.*`` weights).
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "nemotron_h"
    _config_class = NemotronHConfig

    checkpoint_key_rules: ClassVar[KeyRuleSet] = NEMOTRON_H_CAUSAL_LM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: NemotronHConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Nemotron-H causal LM.

        Args:
            config: Model configuration.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision setting.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=NemotronHModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=config.tie_word_embeddings,
            lm_head_name="lm_head",
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: HybridCache | TransformerCache | RaggedPagesCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass for causal language modeling with MoE diagnostics.

        Args:
            input_ids: Token indices ``(batch, seq_len)``.
            inputs_embeds: Pre-computed embeddings ``(batch, seq_len, hidden_size)``.
            attention_mask: Token validity mask ``(batch, seq_len)``.
            mask_info: Pre-built :class:`MaskInfo`.
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode.
            past_key_values: Hybrid/Transformer/Paged cache.
            cache_metadata: Runtime cache or eSurge packed metadata.
            apply_lm_head: Whether to project hidden states to vocabulary logits.
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return per-layer hidden states.
            output_router_logits: Whether to return MoE router logits.

        Returns:
            :class:`MoeCausalLMOutput` containing logits, hidden states, cache, and
            optional MoE router logits / auxiliary loss.
        """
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


__all__ = [
    "NEMOTRON_H_BASE_KEY_RULES",
    "NEMOTRON_H_CAUSAL_LM_KEY_RULES",
    "NemotronHAttention",
    "NemotronHBlock",
    "NemotronHExperts",
    "NemotronHForCausalLM",
    "NemotronHMLP",
    "NemotronHMamba2Mixer",
    "NemotronHMoE",
    "NemotronHModel",
    "NemotronHTopkRouter",
]
