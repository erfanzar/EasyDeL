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
- :class:`NemotronHConv1D` — depthwise causal 1D convolution for Mamba-2 mixers.
- :class:`NemotronHMambaRMSNormGated` — grouped gate-then-RMSNorm for Mamba-2 outputs.
- :class:`NemotronHMamba2Mixer` — Mamba-2 selective state-space mixer backed by
  :class:`OperationRegistry` (``"ssm2"``) with packed eSurge decode/prefill support.
- :class:`NemotronHAttention` — :class:`UnifiedAttention` subclass using NoPE GQA.
- :class:`NemotronHMLP` — ungated two-layer MLP (squared ReLU by default).
- :class:`NemotronHTopkRouter` — fp32 sigmoid grouped top-k router with
  ``e_score_correction_bias``.
- :class:`NemotronHExperts` — ungated stacked MoE expert bank.
- :class:`NemotronHMoE` — :class:`BaseMoeModule` supporting standard MoE and LatentMoE
  with shared experts.
- :class:`NemotronHBlock` — pre-norm residual wrapper around one of the four mixers.
- :class:`NemotronHModel` — base decoder trunk (``TaskType.BASE_MODULE``).
- :class:`NemotronHForCausalLM` — causal LM head (``TaskType.CAUSAL_LM``).
"""

from __future__ import annotations

import collections
import functools
import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from jax import lax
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
    UnifiedAttentionCacheConfig,
    UnifiedAttentionCacheView,
)
from easydel.caching.budget import cap_paged_cache_pages
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info, segmented_depthwise_causal_conv1d
from easydel.infra.sharding import sharding_for_layout
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    moe_down_projection_reform_param,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.linear_attention._masking import apply_mask_to_padding_states
from easydel.layers.linears import rescaled_residual_init
from easydel.layers.moe import moe_group_topk_select
from easydel.modules._base import BaseCausalLMModule
from easydel.operations import OperationMetadata, OperationRegistry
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


class NemotronHConv1D(spx.Module):
    """Depthwise causal 1D convolution layer for Nemotron-H Mamba-2 mixers.

    Stores parameters in EasyDeL's transposed convolution layout so HuggingFace
    ``nn.Conv1d`` weights of shape ``(channels, 1, kernel_size)`` map 1:1 via the
    generic 3D ``(2, 1, 0)`` transpose to ``(kernel_size, 1, channels)``.
    """

    def __init__(
        self,
        features: int,
        kernel_size: int,
        *,
        rngs: spx.Rngs,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        use_bias: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
    ):
        """Initialize the depthwise 1D convolution layer.

        Args:
            features: Number of input/output channels.
            kernel_size: Convolution kernel width along the sequence axis.
            rngs: Random number generator state.
            stride: Convolution stride. Defaults to ``1``.
            padding: Symmetric padding applied to both sides of the sequence axis.
            dilation: Kernel dilation factor. Defaults to ``1``.
            groups: Feature group count (set equal to ``features`` for depthwise conv).
            use_bias: Whether to allocate a per-channel bias vector.
            dtype: Computation dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul/conv precision hint.
        """
        self.features = int(features)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.use_bias = bool(use_bias)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.weight = ArrayParam.bound(
            shape=(self.kernel_size, 1, self.features),
            dtype=param_dtype,
            init_method="lecun_normal",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )
        if self.use_bias:
            self.bias = ArrayParam.bound(
                shape=(self.features,),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                sharding=sharding_for_layout(common_types.Replicated),
            )

    def forward(self, x: Array) -> Array:
        """Apply 1D convolution to a channel-major tensor ``(batch, channels, seq_len)``.

        Args:
            x: Input tensor of shape ``(batch, features, seq_len)``.

        Returns:
            Convolved tensor of shape ``(batch, features, out_seq_len)`` in ``x.dtype``.
        """
        rhs = jnp.asarray(jnp.swapaxes(self.weight.value, 0, 2), dtype=self.dtype)
        y = lax.conv_general_dilated(
            lhs=x.astype(self.dtype),
            rhs=rhs,
            window_strides=(self.stride,),
            padding=((self.padding, self.padding),),
            rhs_dilation=(self.dilation,),
            feature_group_count=self.groups,
            precision=self.precision,
        )
        if self.use_bias:
            y = y + jnp.asarray(self.bias.value.reshape(1, -1, 1), dtype=self.dtype)
        return y.astype(x.dtype)


class NemotronHMambaRMSNormGated(spx.Module):
    """Grouped gate-then-RMSNorm used at the tail of Nemotron-H Mamba-2 mixers.

    Computes ``weight * GroupRMSNorm(x * silu(gate), group_size=hidden_size // n_groups)``
    in ``float32`` before casting back to the input dtype, matching NVIDIA's
    ``MambaRMSNormGated`` / ``Zamba2RMSNormGated`` (``norm_before_gate=False``).
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        *,
        n_groups: int = 1,
        param_dtype: jnp.dtype = jnp.bfloat16,
        rngs: spx.Rngs,
    ):
        """Initialize grouped gated RMSNorm.

        Args:
            hidden_size: Total hidden width to normalize.
            eps: Numerical stability epsilon added to group variance.
            n_groups: Number of independent normalization groups dividing ``hidden_size``.
            param_dtype: Storage dtype for the learned scale vector.
            rngs: Random number generator state.

        Raises:
            ValueError: If ``hidden_size`` is not divisible by ``n_groups``.
        """
        if n_groups <= 0 or hidden_size % n_groups != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups}).")
        self.hidden_size = int(hidden_size)
        self.variance_epsilon = float(eps)
        self.n_groups = int(n_groups)
        self.group_size = self.hidden_size // self.n_groups
        self.param_dtype = param_dtype
        self.weight = ArrayParam.bound(
            shape=(self.hidden_size,),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )

    def forward(self, hidden_states: Array, gate: Array | None = None) -> Array:
        """Apply SiLU gating followed by grouped RMS normalization.

        Args:
            hidden_states: Input tensor ``(..., hidden_size)``.
            gate: Optional gate tensor broadcastable to ``hidden_states``.

        Returns:
            Normalized tensor with the same shape and dtype as ``hidden_states``.
        """
        input_dtype = hidden_states.dtype
        hs = hidden_states.astype(jnp.float32)
        if gate is not None:
            hs = hs * jax.nn.silu(gate.astype(jnp.float32))
        orig_shape = hs.shape
        hs = hs.reshape(*orig_shape[:-1], self.n_groups, self.group_size)
        variance = jnp.mean(jnp.square(hs), axis=-1, keepdims=True)
        hs = hs * lax.rsqrt(variance + self.variance_epsilon)
        hs = hs.reshape(orig_shape)
        hs = hs * self.weight.value.astype(jnp.float32)
        return hs.astype(input_dtype)


class NemotronHMamba2Mixer(spx.Module):
    """Mamba-2 selective state-space dual (SSD) mixer for Nemotron-H ``M`` blocks.

    Executes:
    1. ``in_proj`` producing ``(gate, x_B_C, dt)`` of widths
       ``(intermediate_size, intermediate_size + 2 * n_groups * ssm_state_size, num_heads)``.
    2. Depthwise causal ``conv1d`` + ``mamba_hidden_act`` (SiLU) on ``x_B_C``.
    3. Multi-head SSD scan via ``OperationRegistry.create("ssm2", metadata)``
       (or slot-major ``packed_ssm2_fwd`` under eSurge packed execution).
    4. Grouped gate-then-RMSNorm (:class:`NemotronHMambaRMSNormGated`).
    5. ``out_proj`` mapping back to ``hidden_size``.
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
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.mamba_num_heads)
        self.head_dim = int(config.mamba_head_dim)
        self.intermediate_size = self.num_heads * self.head_dim
        self.ssm_state_size = int(config.ssm_state_size)
        self.n_groups = int(config.n_groups)
        self.conv_kernel_size = int(config.conv_kernel)
        self.chunk_size = int(config.chunk_size)
        self.use_conv_bias = bool(config.use_conv_bias)
        self.activation = config.mamba_hidden_act
        self.act = ACT2FN[config.mamba_hidden_act]
        self.use_bias = bool(config.use_bias)

        # Match NVIDIA CUDA Mamba-2 kernels & Nemotron-H config: dt is clamped
        # by time_step_limit (default (0.0, inf)), while time_step_min/max/floor
        # govern dt_bias initialization.
        if config.time_step_limit is not None:
            self.time_step_limit = (float(config.time_step_limit[0]), float(config.time_step_limit[1]))
        else:
            self.time_step_limit = (0.0, float("inf"))

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = NemotronHConv1D(
            features=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            use_bias=self.use_conv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = ColumnParallelLinear(
            self.hidden_size,
            projection_size,
            use_bias=self.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.dt_bias = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=self._initial_dt_bias(rngs.parameters),
            sharding=sharding_for_layout(common_types.Replicated),
        )
        self.A_log = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=self._initial_a_log(),
            sharding=sharding_for_layout(common_types.Replicated),
        )
        self.D = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )

        self.norm = NemotronHMambaRMSNormGated(
            self.intermediate_size,
            eps=config.layer_norm_epsilon,
            n_groups=self.n_groups,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        out_proj_kwargs: dict[str, tp.Any] = {}
        if config.rescale_prenorm_residual:
            out_proj_kwargs["kernel_init"] = rescaled_residual_init(config.num_hidden_layers)
        self.out_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            use_bias=self.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            **out_proj_kwargs,
        )

        metadata = OperationMetadata(
            runtime_dtype=dtype,
            runtime_softmax_dtype=jnp.float32,
            base_config=config,
        )
        self.ssm_op = OperationRegistry.create("ssm2", metadata)

    def _initial_dt_bias(self, key: Array) -> Array:
        """Sample log-uniform time steps floored at ``time_step_floor`` and apply inverse softplus."""
        initial_dt = jnp.exp(
            jax.random.uniform(
                key,
                (self.num_heads,),
                dtype=jnp.float32,
                minval=jnp.log(self.config.time_step_min),
                maxval=jnp.log(self.config.time_step_max),
            )
        )
        initial_dt = jnp.maximum(initial_dt, self.config.time_step_floor)
        return (initial_dt + jnp.log(-jnp.expm1(-initial_dt))).astype(self.param_dtype)

    def _initial_a_log(self) -> Array:
        """Compute S4D-real log initialization ``log(1 .. num_heads)``."""
        return jnp.log(jnp.arange(1, self.num_heads + 1, dtype=jnp.float32)).astype(self.param_dtype)

    def resure(self, key: Array, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Rematerialize ``dt_bias`` and ``A_log`` after lazy initialization."""
        dt_bias = self._initial_dt_bias(key)
        a_log = self._initial_a_log()
        self.dt_bias.value = dt_bias if shard_fn is None else shard_fn(dt_bias)
        self.A_log.value = a_log if shard_fn is None else shard_fn(a_log)

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None = None,
        cache_view: RecurrentCacheView | HybridCacheView | None = None,
        cache_metadata: OperationsMetadata | None = None,
    ) -> tuple[Array, RecurrentCacheView | HybridCacheView | None]:
        """Run the Mamba-2 mixer over training, cached prefill/decode, or packed eSurge inputs.

        Args:
            hidden_states: Input activations ``(batch, seq_len, hidden_size)``.
            mask_info: Optional mask metadata supplying padding mask and packed
                document ``segment_ids``.
            cache_view: Per-layer recurrent cache view holding ``conv_state`` and
                ``recurrent_state``, or ``None``.
            cache_metadata: Optional eSurge packed step metadata (``query_start_loc``,
                ``num_seqs``).

        Returns:
            Tuple ``(contextualized_states, updated_cache_view)``.
        """
        dtype = hidden_states.dtype
        batch_size, seq_len, _ = hidden_states.shape

        q_mask: Array | None = None
        if mask_info is not None:
            q_mask = tp.cast("Array | None", mask_info.q_attention_mask)
            if q_mask is not None and q_mask.shape[1] != seq_len:
                q_mask = q_mask[:, :seq_len]
        segment_ids = packed_segment_ids_from_mask_info(mask_info, seq_len)

        hidden_states = apply_mask_to_padding_states(hidden_states, q_mask)
        projected_states = checkpoint_name(self.in_proj(hidden_states), name="ssm_input_proj")
        gate, hidden_states_b_c, dt = jnp.split(
            projected_states,
            [self.intermediate_size, self.intermediate_size + self.conv_dim],
            axis=-1,
        )

        if q_mask is not None:
            gate = apply_mask_to_padding_states(gate, q_mask)
            hidden_states_b_c = apply_mask_to_padding_states(hidden_states_b_c, q_mask)

        packed_query_start_loc = getattr(cache_metadata, "query_start_loc", None) if cache_metadata is not None else None
        packed_num_seqs = getattr(cache_metadata, "num_seqs", None) if cache_metadata is not None else None
        use_packed_state_updates = (
            cache_view is not None
            and cache_view.conv_state is not None
            and cache_view.recurrent_state is not None
            and batch_size == 1
            and packed_query_start_loc is not None
            and packed_num_seqs is not None
        )

        if use_packed_state_updates:
            from easydel.layers.compressed_window import grid_to_tokens, packed_row_of_token, tokens_to_grid
            from easydel.operations.kernels.ssm2 import packed_ssm2_fwd

            conv_states = cache_view.conv_state
            conv_state_dtype = conv_states.dtype
            ssm_state_dtype = cache_view.recurrent_state.dtype
            ssm_states = cache_view.recurrent_state.astype(jnp.float32)

            num_slots = conv_states.shape[0]
            token_index = jnp.arange(seq_len, dtype=jnp.int32)
            token_slots = packed_row_of_token(packed_query_start_loc, token_index, max_row=num_slots - 1)
            token_cols = token_index - packed_query_start_loc[token_slots]
            token_valid = token_index < packed_query_start_loc[packed_num_seqs]
            width = seq_len

            def _grid(x: Array) -> Array:
                return tokens_to_grid(x, token_slots, token_cols, num_slots, width)

            valid_grid = _grid(token_valid.astype(jnp.bool_))
            input_grid = _grid(hidden_states_b_c[0])
            dt_grid = _grid(dt[0])

            conv_window = jnp.concatenate(
                (conv_states.astype(input_grid.dtype).transpose(0, 2, 1), input_grid),
                axis=1,
            )
            kernel = self.conv1d.weight.value[:, 0, :].T.astype(conv_window.dtype)
            windows = jnp.stack(
                [conv_window[:, i + 1 : i + 1 + self.conv_kernel_size, :] for i in range(width)],
                axis=1,
            )
            conv_out = jnp.einsum("swki,ik->swi", windows, kernel, precision=self.precision)
            if self.use_conv_bias:
                conv_out = conv_out + self.conv1d.bias.value.astype(conv_out.dtype)
            conv_out = self.act(conv_out).astype(jnp.float32)

            groups_time_state_size = self.n_groups * self.ssm_state_size
            x_grid = conv_out[..., : self.intermediate_size].reshape(num_slots, width, self.num_heads, self.head_dim)
            b_grid = conv_out[..., self.intermediate_size : self.intermediate_size + groups_time_state_size].reshape(
                num_slots, width, self.n_groups, self.ssm_state_size
            )
            c_grid = conv_out[..., self.intermediate_size + groups_time_state_size :].reshape(
                num_slots, width, self.n_groups, self.ssm_state_size
            )
            dt_grid = jax.nn.softplus(dt_grid.astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
            dt_grid = jnp.clip(dt_grid, self.time_step_limit[0], self.time_step_limit[1])
            dt_grid = jnp.where(valid_grid[..., None], dt_grid, 0.0)
            x_grid = jnp.where(valid_grid[..., None, None], x_grid, 0.0)
            b_grid = jnp.where(valid_grid[..., None, None], b_grid, 0.0)
            c_grid = jnp.where(valid_grid[..., None, None], c_grid, 0.0)

            y_grid, ssm_states = packed_ssm2_fwd(
                x_grid,
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                b_grid,
                c_grid,
                self.D.value.astype(jnp.float32),
                dt_grid,
                valid_grid,
                ssm_states,
                self.n_groups,
            )
            y_grid = y_grid.reshape(num_slots, width, self.intermediate_size)
            token_outputs = grid_to_tokens(y_grid.swapaxes(0, 1), token_slots, token_cols, num_slots)

            lengths = jnp.sum(valid_grid, axis=1, dtype=jnp.int32)
            positions = lengths[:, None] + jnp.arange(self.conv_kernel_size, dtype=jnp.int32)[None, :]
            conv_tail = jnp.take_along_axis(conv_window, positions[..., None], axis=1).transpose(0, 2, 1)
            conv_states = jnp.where((lengths > 0)[:, None, None], conv_tail.astype(conv_state_dtype), conv_states)
            ssm_states = jnp.where(
                (lengths > 0)[:, None, None, None],
                ssm_states,
                cache_view.recurrent_state.astype(jnp.float32),
            )
            y = token_outputs.reshape(1, seq_len, self.intermediate_size)

            updated_cache_view = cache_view.replace(
                conv_state=conv_states,
                recurrent_state=ssm_states.astype(ssm_state_dtype),
            )
            scan_output = self.norm(y, gate)
            contextualized_states = checkpoint_name(self.out_proj(scan_output.astype(dtype)), name="ssm_output_proj")
            contextualized_states = apply_logical_sharding(
                contextualized_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            return tp.cast(Array, contextualized_states), updated_cache_view

        updated_cache_view = cache_view
        initial_conv_state = cache_view.conv_state if cache_view is not None else None
        if segment_ids is None:
            conv_input = hidden_states_b_c.transpose(0, 2, 1)
            if initial_conv_state is None:
                conv_window = conv_input
                offset = 0
            else:
                conv_window = jnp.concatenate((initial_conv_state.astype(conv_input.dtype), conv_input), axis=-1)
                offset = initial_conv_state.shape[-1]
            conv_out = self.conv1d(conv_window)[..., offset : offset + seq_len]
            conv_out = self.act(conv_out.swapaxes(1, 2)).astype(dtype)
            new_conv_state = jnp.pad(
                conv_window,
                ((0, 0), (0, 0), (max(0, self.conv_kernel_size - conv_window.shape[-1]), 0)),
            )[:, :, -self.conv_kernel_size :]
        else:
            kernel = jnp.asarray(self.conv1d.weight.value).squeeze(1).T
            conv_bias = self.conv1d.bias.value if self.use_conv_bias else None
            conv_out, new_conv_state = segmented_depthwise_causal_conv1d(
                hidden_states_b_c,
                kernel,
                segment_ids,
                bias=conv_bias,
                initial_state=initial_conv_state,
                activation=self.act,
                output_dtype=dtype,
            )
        if updated_cache_view is not None:
            conv_target_dtype = initial_conv_state.dtype if initial_conv_state is not None else dtype
            updated_cache_view = updated_cache_view.replace(conv_state=new_conv_state.astype(conv_target_dtype))

        if q_mask is not None:
            conv_out = apply_mask_to_padding_states(conv_out, q_mask)

        groups_time_state_size = self.n_groups * self.ssm_state_size
        x, ssm_b, ssm_c = jnp.split(
            conv_out,
            [self.intermediate_size, self.intermediate_size + groups_time_state_size],
            axis=-1,
        )

        x = x.reshape(batch_size, seq_len, self.num_heads, self.head_dim).astype(jnp.float32)
        ssm_b = ssm_b.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(jnp.float32)
        ssm_c = ssm_c.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(jnp.float32)

        x = apply_logical_sharding(
            x,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        dt = jax.nn.softplus(dt.astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
        dt = jnp.clip(dt, self.time_step_limit[0], self.time_step_limit[1])
        if q_mask is not None and seq_len > 1:
            dt = dt * q_mask[:, :, None].astype(dt.dtype)

        if cache_view is not None and cache_view.recurrent_state is not None:
            ssm_state0 = cache_view.recurrent_state.astype(jnp.float32)
            ssm_target_dtype = cache_view.recurrent_state.dtype
        else:
            ssm_state0 = None
            ssm_target_dtype = dtype

        ssm_output = self.ssm_op(
            x=x,
            A=self.A_log.value,
            B=ssm_b,
            C=ssm_c,
            D=self.D.value,
            dt=dt,
            gate=None,
            ssm_state=ssm_state0,
            segment_ids=segment_ids,
            n_groups=self.n_groups,
            use_gated_rmsnorm=False,
            precision=self.precision,
        )

        y = ssm_output.attention_outputs.reshape(batch_size, seq_len, self.intermediate_size)
        if updated_cache_view is not None:
            updated_cache_view = updated_cache_view.replace(
                recurrent_state=ssm_output.ssm_state.astype(ssm_target_dtype)
            )

        scan_output = self.norm(y, gate)
        scan_output = apply_logical_sharding(
            scan_output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        contextualized_states = checkpoint_name(self.out_proj(scan_output.astype(dtype)), name="ssm_output_proj")
        contextualized_states = apply_logical_sharding(
            contextualized_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return tp.cast(Array, contextualized_states), updated_cache_view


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


class NemotronHMLP(spx.Module):
    """Ungated two-layer MLP (``down_proj(act_fn(up_proj(x)))``) for Nemotron-H.

    Used for both standalone ``-`` MLP layers (with ``config.intermediate_size``)
    and MoE shared experts (with ``config.moe_shared_expert_intermediate_size``).
    Defaults to squared ReLU (``mlp_hidden_act="relu2"``).
    """

    def __init__(
        self,
        config: NemotronHConfig,
        intermediate_size: int | None = None,
        hidden_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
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
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.hidden_size = int(hidden_size or config.hidden_size)
        self.intermediate_size = int(intermediate_size or config.intermediate_size)

        self.up_proj = ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.down_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.mlp_hidden_act]

    def forward(self, hidden_states: Array) -> Array:
        """Apply ``down_proj(act_fn(up_proj(hidden_states)))``.

        Args:
            hidden_states: Input tensor ``(..., hidden_size)``.

        Returns:
            Output tensor with the same shape as ``hidden_states``.
        """
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        up = checkpoint_name(self.up_proj(hidden_states), "mlp_up")
        act = checkpoint_name(self.act_fn(up), "mlp_act")
        down = checkpoint_name(self.down_proj(act), "mlp_down")
        down = apply_logical_sharding(
            down,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(down, "mlp_output")


class NemotronHTopkRouter(spx.Module):
    """Nemotron-H MoE router emitting fp32 logits plus ``e_score_correction_bias``.

    Computes ``hidden_states @ weight`` in ``float32``. Sigmoid scoring,
    ``e_score_correction_bias`` selection bias, grouped top-k filtering, optional
    normalization, and ``routed_scaling_factor`` scaling are executed by
    :meth:`NemotronHMoE._select_hook` via :func:`moe_group_topk_select`.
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
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.n_routed_experts = int(config.n_routed_experts)
        self.gating_dim = int(config.hidden_size)

        self.weight = ArrayParam.bound(
            shape=(self.gating_dim, self.n_routed_experts),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )
        self.e_score_correction_bias = ArrayParam.bound(
            shape=(self.n_routed_experts,),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )

    def forward(self, hidden_states: Float[Array, "tokens hidden_dim"]) -> Array:
        """Compute fp32 router logits of shape ``(tokens, n_routed_experts)``."""
        return jnp.dot(
            hidden_states.astype(jnp.float32),
            self.weight.value.astype(jnp.float32),
            precision=self.precision,
        )


class NemotronHExperts(spx.Module):
    """Stacked ungated routed experts for Nemotron-H MoE / LatentMoE blocks.

    Each expert executes ``down_proj(act_fn(up_proj(x)))`` with input/output width
    ``config.moe_expert_hidden_size`` (``moe_latent_size`` when LatentMoE is enabled,
    otherwise ``hidden_size``). Declares ``reform_param`` rules so both upstream
    transformers v5 3D tensors (``experts.{up_proj,down_proj}``) and on-disk
    per-expert checkpoints (``experts.{i}.{up_proj,down_proj}.weight``) load cleanly.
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
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        expert_hidden_size = int(config.moe_expert_hidden_size)
        intermediate_size = int(config.moe_intermediate_size)
        self.up_proj = ColumnParallelMoELinear(
            num_experts=config.n_routed_experts,
            in_features=expert_hidden_size,
            out_features=intermediate_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.n_routed_experts,
            in_features=intermediate_size,
            out_features=expert_hidden_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.mlp_hidden_act]

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Checkpoint reform rules mapping 3D HF ``experts.{up_proj,down_proj}`` tensors."""
        return {
            **moe_down_projection_reform_param(target_prefix="up_proj", source_prefix="up_proj"),
            **moe_down_projection_reform_param(target_prefix="down_proj", source_prefix="down_proj"),
        }

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply ungated per-expert FFN on grouped tokens (``STANDARD_MOE`` fallback)."""
        up = checkpoint_name(self.up_proj(hidden_states, group_sizes, sorted_experts), "mlp_up")
        act = checkpoint_name(self.act_fn(up), "mlp_act")
        down = checkpoint_name(self.down_proj(act, group_sizes, sorted_experts), "mlp_down")
        return checkpoint_name(down, "mlp_output")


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
    def _select_hook(config: NemotronHConfig, e_score_correction_bias: Array | None) -> functools.partial:
        """Build the Nemotron-H sigmoid grouped top-k selection hook bound to the live bias."""
        return functools.partial(
            moe_group_topk_select,
            n_routed_experts=config.n_routed_experts,
            score_fn="sigmoid",
            e_score_correction_bias=e_score_correction_bias,
            n_group=config.n_group,
            topk_group=config.topk_group,
            group_topk_k=2,
            group_score="topk_sum",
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


class _NemotronHCacheMixin:
    """Cache-configuration overrides for Nemotron-H's mixed stateful + stateless layers.

    Nemotron-H interleaves stateful Mamba-2 (``RecurrentCacheView``) and Attention
    (``TransformerCacheView`` / ``RaggedPagesCacheView`` / ``UnifiedAttentionCacheView``)
    blocks with stateless MoE / MLP blocks that own no cache state (``None``). This
    mixin provides exact Mamba-2 recurrent dimensions and allocates ``None`` views for
    stateless layers across both :meth:`init_cache` and eSurge's
    :meth:`init_operations_cache`.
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

    def init_operations_cache_config(
        self,
        batch_size: int,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        ragged_config=None,
        unified_config=None,
        pipeline_plan=None,
    ) -> list[tp.Any]:
        """Build per-layer cache configs, leaving stateless MoE/MLP layers as ``None``."""
        from easydel.caching import RaggedPagesCacheConfig
        from easydel.layers.quantization import TurboQuantConfig

        text_config = self.config.get_text_config()  # type: ignore[attr-defined]
        cache_view_mapping = self.get_operations_cache_view()  # type: ignore[attr-defined]

        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        num_hidden_layers = int(
            getattr(text_config, "num_cache_layers", None) or getattr(text_config, "num_hidden_layers", 0)
        )

        def _stage_groups(layer_indices: list[int]) -> list[list[int]]:
            if pipeline_plan is None or not pipeline_plan.is_enabled:
                return self._pp_stage_groups_for_cache_budget(layer_indices, total_layers=num_hidden_layers)  # type: ignore[attr-defined]
            groups: dict[int, list[int]] = collections.defaultdict(list)
            for layer_idx in layer_indices:
                groups[int(pipeline_plan.layer_to_stage[int(layer_idx)])].append(int(layer_idx))
            return list(groups.values())

        def _stage_count(layer_indices: list[int]) -> int:
            return max((len(group) for group in _stage_groups(layer_indices)), default=1)

        def _is_ragged_cls(cls: tp.Any) -> bool:
            return isinstance(cls, type) and issubclass(cls, RaggedPagesCacheView)

        standard_ragged_indices = [int(idx) for idx, cls in cache_view_mapping.items() if _is_ragged_cls(cls)]
        unified_indices = [int(idx) for idx, cls in cache_view_mapping.items() if cls is UnifiedAttentionCacheView]
        needs_standard_ragged = bool(standard_ragged_indices)
        needs_unified = bool(unified_indices)

        shared_ragged_config = None
        if ragged_config is not None:
            if not isinstance(ragged_config, RaggedPagesCacheConfig):
                raise TypeError(f"`ragged_config` must be a RaggedPagesCacheConfig, got {type(ragged_config)}")
            shared_ragged_config = ragged_config
            needs_standard_ragged = True

        kv_quant_cfg = getattr(text_config, "kv_cache_quantization_config", None)
        if needs_standard_ragged and shared_ragged_config is None:
            if isinstance(kv_quant_cfg, TurboQuantConfig):
                from easydel.caching.turboquant_ragged_page import TurboQuantRaggedPagesCacheConfig

                shared_ragged_config = TurboQuantRaggedPagesCacheConfig.create(
                    mesh=text_config.mesh,
                    runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                    turboquant_config=kv_quant_cfg,
                    num_hidden_layers=max(1, _stage_count(standard_ragged_indices)),
                    num_kv_heads=text_config.num_key_value_heads,
                    max_model_length=max_length,
                    kv_head_dim_size=text_config.head_dim,
                    hbm_utilization=hbm_utilization,
                    page_size=page_size,
                )
            else:
                shared_ragged_config = self._create_standard_ragged_page_cache_config(  # type: ignore[attr-defined]
                    max_length=max_length,
                    page_size=page_size,
                    hbm_utilization=hbm_utilization,
                    dtype=dtype,
                    num_hidden_layers_override=max(1, _stage_count(standard_ragged_indices)),
                    max_cache_tokens=getattr(pipeline_plan, "max_cache_tokens", None),
                )

        shared_unified_config = None
        if needs_unified:
            if unified_config is not None and not isinstance(unified_config, UnifiedAttentionCacheConfig):
                raise TypeError(f"`unified_config` must be a UnifiedAttentionCacheConfig, got {type(unified_config)}")
            shared_unified_config = (
                unified_config
                if unified_config is not None
                else self.create_unified_attention_cache_config(  # type: ignore[attr-defined]
                    max_length=max_length,
                    page_size=page_size,
                    hbm_utilization=hbm_utilization,
                    dtype=dtype,
                    layer_indices=unified_indices,
                    num_hidden_layers_override=_stage_count(unified_indices),
                    max_cache_tokens=getattr(pipeline_plan, "max_cache_tokens", None),
                )
            )

        max_cache_tokens = getattr(pipeline_plan, "max_cache_tokens", None)

        def _cap_config(cfg):
            if cfg is None or max_cache_tokens is None:
                return cfg
            pages = cap_paged_cache_pages(
                cfg.num_pages,
                page_size=cfg.page_size,
                data_parallel_size=cfg.data_parallel_size,
                max_cache_tokens=max_cache_tokens,
            )
            return cfg if pages == cfg.num_pages else cfg.replace(num_pages=pages)

        shared_ragged_config = _cap_config(shared_ragged_config)
        shared_unified_config = _cap_config(shared_unified_config)

        views_config: list[tp.Any] = [None] * num_hidden_layers
        with self.mesh:  # type: ignore[attr-defined]
            for idx in range(num_hidden_layers):
                view_class = cache_view_mapping.get(idx)
                if view_class is None:
                    # Stateless MoE / MLP layer: owns no cache state.
                    continue
                if view_class is TransformerCacheView:
                    views_config[idx] = self.create_transformer_cache_config(  # type: ignore[attr-defined]
                        batch_size=batch_size,
                        max_length=max_length,
                        layer_idx=idx,
                    )
                elif isinstance(view_class, type) and issubclass(view_class, RecurrentCacheView):
                    views_config[idx] = self.create_recurrent_cache_config(batch_size=batch_size)
                elif _is_ragged_cls(view_class):
                    if shared_ragged_config is None:
                        raise ValueError(f"Missing RaggedPagesCacheConfig for layer {idx}.")
                    views_config[idx] = shared_ragged_config
                elif view_class is UnifiedAttentionCacheView:
                    if shared_unified_config is None:
                        raise ValueError(f"Missing UnifiedAttentionCacheConfig for layer {idx}.")
                    views_config[idx] = shared_unified_config
                else:
                    raise ValueError(f"Unsupported cache view class for Nemotron-H layer {idx}: {view_class}")

        return views_config

    def init_operations_cache(
        self,
        batch_size: int,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        quantizer=None,
        masking_details=None,
        starts: Array | None = None,
        ragged_config=None,
        unified_config=None,
        pipeline_plan=None,
    ) -> HybridCache:
        """Initialize a :class:`HybridCache` allocating views only for attention and Mamba-2 layers."""
        views_config = self.init_operations_cache_config(
            batch_size=batch_size,
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            ragged_config=ragged_config,
            unified_config=unified_config,
            pipeline_plan=pipeline_plan,
        )
        text_config = self.config.get_text_config()  # type: ignore[attr-defined]
        cache_view_mapping = self.get_operations_cache_view()  # type: ignore[attr-defined]

        if masking_details is None:
            masking_details = getattr(text_config, "get_mask_details", lambda: None)()

        if dtype is None:
            dtype = getattr(text_config, "kvdtype", jnp.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(jnp, dtype, jnp.bfloat16)

        recurrent_dtype_raw = getattr(text_config, "recurrent_cache_dtype", None) or getattr(
            text_config, "mamba_ssm_cache_dtype", None
        )
        if recurrent_dtype_raw is None:
            recurrent_cache_dtype = jnp.dtype(dtype)
        elif isinstance(recurrent_dtype_raw, str):
            recurrent_cache_dtype = jnp.dtype(getattr(jnp, recurrent_dtype_raw))
        else:
            recurrent_cache_dtype = jnp.dtype(recurrent_dtype_raw)

        num_hidden_layers = len(views_config)
        views: list[tp.Any] = [None] * num_hidden_layers

        with self.mesh:  # type: ignore[attr-defined]
            for idx, layer_cfg in enumerate(views_config):
                view_class = cache_view_mapping.get(idx)
                if view_class is None or layer_cfg is None:
                    continue

                if pipeline_plan is not None and pipeline_plan.is_enabled:
                    stage = int(pipeline_plan.layer_to_stage[idx])
                    cache_mesh = pipeline_plan.stage_meshes[stage]
                    stage_context = spx.assign_stage(total=int(pipeline_plan.mpmd_dim), current=stage)
                else:
                    cache_mesh = text_config.mesh
                    stage_context = self._layer_stage_context(idx, total_layers=num_hidden_layers)  # type: ignore[attr-defined]

                layer_masking = masking_details.get(idx) if isinstance(masking_details, dict) else masking_details

                with stage_context:
                    if view_class is TransformerCacheView:
                        views[idx] = TransformerCacheView.init(
                            config=layer_cfg,
                            layer_index=idx,
                            mesh=cache_mesh,
                            dtype=dtype,
                            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            quantizer=quantizer,
                            masking_details=layer_masking,
                            starts=starts,
                        )
                    elif isinstance(view_class, type) and issubclass(view_class, RecurrentCacheView):
                        views[idx] = view_class.init(
                            config=layer_cfg,
                            layer_index=idx,
                            dtype=recurrent_cache_dtype,
                        )
                    elif isinstance(view_class, type) and issubclass(view_class, RaggedPagesCacheView):
                        from easydel.caching.turboquant_ragged_page import (
                            TurboQuantRaggedPagesCacheConfig,
                            TurboQuantRaggedPagesCacheView,
                        )

                        if isinstance(layer_cfg, TurboQuantRaggedPagesCacheConfig):
                            views[idx] = TurboQuantRaggedPagesCacheView.init(
                                config=layer_cfg,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            )
                        else:
                            views[idx] = view_class.init(
                                config=layer_cfg,
                                layer_index=idx,
                                mesh=cache_mesh,
                                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                                quantizer=quantizer,
                            )
                    elif view_class is UnifiedAttentionCacheView:
                        views[idx] = UnifiedAttentionCacheView.init(
                            config=layer_cfg,
                            layer_index=idx,
                            mesh=cache_mesh,
                            runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                            quantizer=quantizer,
                        )
                    else:
                        raise ValueError(f"Unsupported cache view class for Nemotron-H layer {idx}: {view_class}")

        return HybridCache(views=views)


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

        remat_block = auto_remat(
            NemotronHBlock,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_block(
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
    "NemotronHConv1D",
    "NemotronHExperts",
    "NemotronHForCausalLM",
    "NemotronHMLP",
    "NemotronHMamba2Mixer",
    "NemotronHMambaRMSNormGated",
    "NemotronHMoE",
    "NemotronHModel",
    "NemotronHTopkRouter",
]
