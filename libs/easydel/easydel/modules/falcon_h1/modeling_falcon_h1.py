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

"""Spectrax implementation of FalconH1 — hybrid attention + SSM decoder.

Each FalconH1 decoder layer runs two mixers in parallel: a Mamba2-style
selective state-space mixer (with causal convolution and structured
discretization) and a RoPE grouped-query attention mixer. Their outputs are
summed into the residual before a SwiGLU MLP. The KV side uses a
:class:`HybridCache` that owns both the standard transformer cache and the
SSM state.

Helpers:

- :func:`compute_mup_vector` — broadcastable MuP scaling vector for the SSM
  projection.
- :func:`apply_mask_to_padding_states` — zero out padding rows so SSM scans
  see the same view as attention.

Building blocks:

- :class:`FalconH1Attention` — :class:`UnifiedAttention` subclass with the
  HF-compatible MuP knobs.
- :class:`FalconH1Mixer` — full Mamba2 mixer (in-proj, shared
  :class:`ChannelMajorConv1D`, dt/B/C splits, SSM scan, shared
  :class:`RMSNormGated`, out-proj).
- :class:`FalconH1MLP` — SwiGLU FFN.
- :class:`FalconH1DecoderLayer` — single hybrid decoder layer.

Public model classes (registered with the factory):

- :class:`FalconH1Model` — base decoder.
- :class:`FalconH1ForCausalLM` — causal LM head.
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Float
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import HybridCache, HybridCacheView, OperationsMetadata
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    BaseModelOutput,
    CausalLMOutput,
    DecoderLayerOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    RMSNorm,
    RowParallelLinear,
    dense_gate_up_layout,
    gated_mlp_forward,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.linear_attention import Mamba2Mixer, compute_mamba2_mup_vector
from easydel.modules._base import BaseCausalLMModule

from .falcon_h1_configuration import FalconH1Config


def compute_mup_vector(config: FalconH1Config) -> jnp.ndarray:
    """Compute the muP (maximal update parameterization) scaling vector for FalconH1 SSM.

    Delegates to :func:`~easydel.layers.linear_attention.compute_mamba2_mup_vector`
    with FalconH1's configured SSM geometry and ``ssm_multipliers``.

    Args:
        config (FalconH1Config): Model configuration containing SSM parameters.

    Returns:
        jnp.ndarray: Float32 scaling vector of shape ``(1, 1, projection_size)``.
    """
    intermediate_size = (
        int(config.mamba_d_ssm) if config.mamba_d_ssm is not None else int(config.mamba_expand * config.hidden_size)
    )
    return compute_mamba2_mup_vector(
        intermediate_size=intermediate_size,
        n_groups=int(config.mamba_n_groups),
        ssm_state_size=int(config.mamba_d_state),
        num_heads=int(config.mamba_n_heads),
        ssm_multipliers=config.ssm_multipliers,
    )


class FalconH1Attention(UnifiedAttention):
    """Multi-head attention layer for FalconH1 hybrid models.

    Implements grouped query attention (GQA) with rotary position embeddings (RoPE)
    for the FalconH1 architecture. This attention module applies muP-style key
    scaling via the key_multiplier parameter for improved training stability.

    Inherits from UnifiedAttention and customizes QKV post-processing to apply
    the key_multiplier scaling factor.

    Attributes:
        key_multiplier (float): Scaling factor applied to key states for muP.
    """

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize FalconH1 attention layer with RoPE and muP key scaling.

        Args:
            config (FalconH1Config): Model configuration with attention parameters.
            layer_idx (int): Index of this layer in the model stack.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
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
        )
        self.key_multiplier = float(config.key_multiplier)

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Apply muP key scaling after QKV projection.

        This hook is called after the QKV projections to apply the key_multiplier
        scaling factor for maximal update parameterization (muP). This scaling
        helps maintain consistent learning dynamics across different model widths.

        Args:
            query_states (Array): Query tensor of shape (batch, seq_len, num_heads, head_dim).
            key_states (Array): Key tensor of shape (batch, seq_len, num_kv_heads, head_dim).
            value_states (Array): Value tensor of shape (batch, seq_len, num_kv_heads, head_dim).

        Returns:
            tuple: A tuple of (query_states, scaled_key_states, value_states) where
                key_states has been multiplied by self.key_multiplier.
        """
        key_states = key_states * self.key_multiplier
        return query_states, key_states, value_states


class FalconH1Mixer(Mamba2Mixer):
    """Mamba2-style selective state space model (SSM) mixer for FalconH1 blocks.

    Thin :class:`~easydel.layers.linear_attention.Mamba2Mixer` specialization
    wiring FalconH1's ``mamba_*`` config fields, muP input/projection scaling,
    optional gated RMSNorm, ``projectors_bias`` on ``out_proj``, and zero-init
    ``A_log``.
    """

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the FalconH1 Mamba mixer.

        Args:
            config (FalconH1Config): Model configuration with SSM parameters.
            layer_idx (int): Index of this layer in the model stack.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
        """
        intermediate_size = (
            int(config.mamba_expand * config.hidden_size) if config.mamba_d_ssm is None else int(config.mamba_d_ssm)
        )
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            hidden_size=int(config.hidden_size),
            num_heads=int(config.mamba_n_heads),
            head_dim=int(config.mamba_d_head),
            intermediate_size=intermediate_size,
            ssm_state_size=int(config.mamba_d_state),
            n_groups=int(config.mamba_n_groups),
            conv_kernel_size=int(config.mamba_d_conv),
            chunk_size=int(config.mamba_chunk_size),
            use_conv_bias=bool(config.mamba_conv_bias),
            use_bias=bool(config.mamba_proj_bias),
            out_proj_bias=bool(config.projectors_bias),
            hidden_act=config.hidden_act,
            layer_norm_epsilon=float(config.rms_norm_eps),
            use_gated_rmsnorm=bool(config.mamba_rms_norm),
            norm_before_gate=bool(config.mamba_norm_before_gate),
            norm_n_groups=int(config.mamba_n_groups),
            a_log_init="zeros",
            time_step_min=float(config.time_step_min),
            time_step_max=float(config.time_step_max),
            time_step_floor=None,
            time_step_limit=getattr(config, "time_step_limit", None),
            rescale_prenorm_residual=False,
            ssm_in_multiplier=float(config.ssm_in_multiplier),
            ssm_multipliers=config.ssm_multipliers,
            rngs=rngs,
        )
        self.mamba_rms_norm = bool(config.mamba_rms_norm)


class FalconH1MLP(spx.Module):
    """SwiGLU Multi-Layer Perceptron for FalconH1 models.

    Implements a gated feedforward network using SwiGLU (Swish-Gated Linear Unit)
    activation. The architecture consists of parallel gate and up projections
    that are combined through element-wise multiplication with gating, followed
    by a down projection.

    The MLP applies muP-style scaling through gate_multiplier and down_multiplier
    parameters for improved training stability at scale.

    Attributes:
        config (FalconH1Config): Model configuration.
        dtype (jnp.dtype): Data type for computation.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: JAX precision setting for matmuls.
        gate_multiplier (float): Scaling factor for gate projection (muP).
        down_multiplier (float): Scaling factor for down projection output (muP).
    """

    def __init__(
        self,
        config: FalconH1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the SwiGLU MLP block.

        Args:
            config (FalconH1Config): Model configuration with MLP parameters including
                hidden_size, intermediate_size, mlp_bias, hidden_act, and mlp_multipliers.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.gate_up_proj = ColumnParallelLinear(
            config.hidden_size,
            (config.intermediate_size, config.intermediate_size),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=config.mlp_bias,
            rngs=rngs,
            layout=dense_gate_up_layout(config.intermediate_size),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=config.mlp_bias,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_multiplier, self.down_multiplier = config.mlp_multipliers
        # muP gate scaling folds into the declared combine; non-silu acts
        # keep the in-place composition below.
        if str(config.hidden_act).lower() in ("silu", "swish"):
            self.fused_act_name = "scaled_silu"
            self.fused_act_params = (float(self.gate_multiplier),)

    @property
    def reform_param(self):
        return self.gate_up_proj.build_reform_param(
            "gate_up_proj",
            config=self.config,
            include_bias=self.config.mlp_bias,
        )

    def forward(self, x: Array) -> Array:
        """Apply SwiGLU feedforward transformation with muP scaling.

        Computes: down_proj(up_proj(x) * act_fn(gate_proj(x) * gate_mul)) * down_mul

        Args:
            x (Array): Input tensor of shape (batch, seq_len, hidden_size).

        Returns:
            Array: Transformed tensor of shape (batch, seq_len, hidden_size).
        """
        if getattr(self, "fused_act_name", None) is not None:
            return tp.cast(Array, gated_mlp_forward(self, x, output_scale=self.down_multiplier))
        x = apply_logical_sharding(
            x,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate_up = self.gate_up_proj(x)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        y = up * self.act_fn(gate * self.gate_multiplier)
        y = self.down_proj(y) * self.down_multiplier
        y = apply_logical_sharding(
            y,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return tp.cast(Array, y)


class FalconH1DecoderLayer(spx.Module):
    """Single decoder layer for FalconH1 hybrid models.

    Implements a parallel hybrid architecture where the Mamba SSM mixer and
    transformer attention run in parallel on the same input, with their outputs
    summed together. This design combines the strengths of:
    - Mamba SSM: Efficient O(n) sequence modeling with selective state spaces
    - Transformer attention: Strong in-context learning and long-range dependencies

    Layer structure:
    1. Input LayerNorm
    2. Parallel computation:
       - Mamba SSM mixer (with muP scaling)
       - Multi-head attention (with muP key scaling)
    3. Sum of Mamba and attention outputs + residual
    4. Pre-FFN LayerNorm
    5. SwiGLU MLP + residual

    Attributes:
        config (FalconH1Config): Model configuration.
        layer_idx (int): Index of this layer in the model stack.
        attention_in_multiplier (float): muP scaling for attention input.
        ssm_out_multiplier (float): muP scaling for SSM output.
        attn_out_multiplier (float): muP scaling for attention output.
    """

    def __init__(
        self,
        config: FalconH1Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the FalconH1 decoder layer.

        Args:
            config (FalconH1Config): Model configuration with layer parameters.
            layer_idx (int): Index of this layer in the model stack.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.feed_forward = FalconH1MLP(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.mamba = FalconH1Mixer(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.self_attn = FalconH1Attention(
            config,
            layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.attention_in_multiplier = float(config.attention_in_multiplier)
        self.ssm_out_multiplier = float(config.ssm_out_multiplier)
        self.attn_out_multiplier = float(config.attention_out_multiplier)

        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.pre_ff_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: HybridCacheView | None = None,
        cache_metadata: OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Forward pass through the FalconH1 decoder layer.

        Processes input through parallel Mamba SSM and attention branches, combines
        their outputs with residual connection, then applies MLP with another residual.
        The cache is updated sequentially: first Mamba updates conv/recurrent states,
        then attention updates key/value states.

        Args:
            hidden_states (Array): Input tensor of shape (batch, seq_len, hidden_size).
            mask_info (MaskInfo | None): Mask information for attention and SSM,
                containing causal masks and padding information.
            position_ids (Array): Position indices for RoPE of shape (batch, seq_len).
            mode (RUNTIME_MODE_TYPES): Runtime mode controlling optimization paths:
                - MODE_TRAIN: Training mode with full sequence processing
                - MODE_PREFILL: Prefill phase for generation (parallel processing)
                - MODE_DECODE: Decode phase for generation (sequential single tokens)
            cache_view (HybridCacheView | None, optional): Cache view containing:
                - key_states, value_states: For attention KV cache
                - conv_state: For Mamba convolution state
                - recurrent_state: For Mamba SSM state
                Defaults to None.
            cache_metadata (OperationsMetadata | None, optional): Metadata for
                cache operations. Defaults to None.
            output_attentions (bool, optional): Whether to return attention weights.
                Defaults to False.
            frequencies (Array | None, optional): Precomputed RoPE frequencies of
                shape (seq_len, head_dim). Defaults to None.
            shared_global_kv (tuple | None, optional): Pass-1 global KV stream for dual-stream looping.
            return_shared_kv (bool, optional): When True, return ``(DecoderLayerOutput, captured_kv)``.

        Returns:
            DecoderLayerOutput (or ``(DecoderLayerOutput, captured_kv)`` when ``return_shared_kv=True``):
                - hidden_states: Output tensor of shape (batch, seq_len, hidden_size)
                - attention_weight: Attention weights if output_attentions=True, else None
                - cache_view: Updated HybridCacheView with new states
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Run Mamba SSM and attention in parallel (cache updates are sequential)
        # Mamba updates conv_state/recurrent_state
        mamba_hidden_states, updated_cache_view = self.mamba(
            hidden_states,
            mask_info=mask_info,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
        )
        mamba_hidden_states = mamba_hidden_states * self.ssm_out_multiplier

        # Pass updated_cache_view so attention can update key/value while preserving mamba's state
        attn_res = self.self_attn(
            hidden_states * self.attention_in_multiplier,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=updated_cache_view,  # Contains mamba's conv/recurrent state
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        if return_shared_kv:
            attn_output, captured_kv = attn_res
        else:
            attn_output, captured_kv = attn_res, None
        attn_hidden_states = attn_output.attention_output * self.attn_out_multiplier

        # Use attention's cache_view as it contains both mamba's updates and attention's KV updates
        if attn_output.cache_view is not None:
            updated_cache_view = attn_output.cache_view

        # Parallel combination: sum of mamba and attention outputs
        hidden_states = residual + (mamba_hidden_states + attn_hidden_states)

        residual = hidden_states
        hidden_states = self.pre_ff_layernorm(hidden_states)
        if self.config.use_scan_mlp:
            feed_forward_hidden_states = blockwise_ffn(
                self.feed_forward,
                hidden_states,
                self.config.scan_mlp_chunk_size,
            )
        else:
            feed_forward_hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + feed_forward_hidden_states

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_output.attention_weight if output_attentions else None,
            cache_view=updated_cache_view,
        )
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out


@register_module(TaskType.BASE_MODULE, config=FalconH1Config, model_type="falcon_h1")
class FalconH1Model(EasyDeLBaseModule):
    """FalconH1 base model implementing a parallel hybrid Mamba-Attention architecture.

    FalconH1 is a state-of-the-art language model that combines Mamba2 selective state
    space models with transformer attention in a parallel hybrid design. Each layer
    processes input through both Mamba SSM and attention branches simultaneously,
    combining their outputs for enhanced sequence modeling.

    Key features:
    - Parallel hybrid architecture: SSM and attention run concurrently in each layer
    - Mamba2 SSM: Efficient O(n) sequence modeling with selective state spaces
    - Grouped Query Attention (GQA): Memory-efficient attention with RoPE
    - muP (maximal update parameterization): Scaling factors for stable training
    - HybridCache: Unified caching for both KV states and SSM recurrent states

    Model structure:
    1. Token embeddings with embedding_multiplier scaling
    2. Stack of FalconH1DecoderLayer blocks
    3. Final RMSNorm

    Attributes:
        config (FalconH1Config): Model configuration.
        dtype (jnp.dtype): Data type for computation.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: JAX precision setting for matmuls.
        embedding_multiplier (float): muP scaling for embeddings.
        lm_head_multiplier (float): muP scaling for language model head output.
    """

    def __init__(
        self,
        config: FalconH1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the FalconH1 base model.

        Args:
            config (FalconH1Config): Model configuration containing architecture
                parameters including vocab_size, hidden_size, num_hidden_layers,
                and all Mamba/attention hyperparameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        layer_block = auto_remat(
            FalconH1DecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for i in range(config.num_hidden_layers):
            with self.assign_layer_stage(i, total_layers=config.num_hidden_layers):
                self.layers.append(
                    layer_block(
                        config=config,
                        layer_idx=i,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self._init_loop_modules(rngs=rngs)

        with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
            self.final_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )

        self.embedding_multiplier = float(config.embedding_multiplier)
        self.lm_head_multiplier = float(config.lm_head_multiplier)

    def forward(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        past_key_values: HybridCache | None = None,
        inputs_embeds: Array | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | None = None,
        **kwargs,
    ) -> BaseModelOutput:
        """Perform forward pass through the FalconH1 transformer model.

        Processes input tokens through embeddings and stacked hybrid decoder layers,
        combining Mamba SSM and transformer attention at each layer. Supports both
        training and inference modes with efficient caching for generation.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape
                (batch_size, sequence_length). Either this or inputs_embeds must
                be provided, but not both. Defaults to None.
            attention_mask (Array | None, optional): Boolean mask of shape
                (batch_size, sequence_length) where True indicates valid tokens
                and False indicates padding. Defaults to None.
            position_ids (Array | None, optional): Position indices for RoPE of
                shape (batch_size, sequence_length). Auto-generated from mask if
                not provided. Defaults to None.
            past_key_values (HybridCache | None, optional): Cache containing:
                - key_states, value_states: For attention KV cache
                - conv_state: For Mamba convolution state
                - recurrent_state: For Mamba SSM state
                Enables efficient autoregressive generation. Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed embeddings of shape
                (batch_size, sequence_length, hidden_size). Use instead of input_ids
                for custom embeddings. Defaults to None.
            use_cache (bool | None, optional): Whether to use and return cache for
                generation. Defaults to config.use_cache.
            output_attentions (bool | None, optional): Whether to return attention
                weights from all layers. Defaults to config.output_attentions.
            output_hidden_states (bool | None, optional): Whether to return hidden
                states from all layers. Defaults to config.output_hidden_states.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode:
                - MODE_TRAIN: Training with full sequences
                - MODE_PREFILL: Prefill phase for generation
                - MODE_DECODE: Token-by-token generation
                Auto-detected if None. Defaults to None.
            mask_info (MaskInfo | None, optional): Pre-computed mask information.
                If provided, overrides attention_mask. Defaults to None.
            cache_metadata (OperationsMetadata | None, optional): Metadata for
                cache operations. Defaults to None.
            **kwargs: Additional unused arguments (for compatibility).

        Returns:
            BaseModelOutput: Contains:
                - last_hidden_state: Final layer output of shape (batch, seq_len, hidden_size)
                - hidden_states: Tuple of all layer outputs if output_hidden_states=True
                - attentions: Tuple of attention weights if output_attentions=True
                - past_key_values: Updated HybridCache for next generation step

        Raises:
            ValueError: If neither input_ids nor inputs_embeds is provided, or both.
        """
        del kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids) * self.embedding_multiplier

        hidden_states = inputs_embeds
        _batch_size, seq_len = hidden_states.shape[:2]

        if mode is None:
            if past_key_values is not None and seq_len == 1:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        if position_ids is None:
            position_ids = mask_info.q_position_ids

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        # The HybridCache is threaded through the python carry via
        # ``get_view``/``update_view`` — a live cache forces the trace path.
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            extra=past_key_values is not None or self.config.is_looped,
        )

        if self.config.is_looped:
            if past_key_values is not None:
                past_key_values = past_key_values.replace(views=list(past_key_values.views))
            cache_views = past_key_values.views if (past_key_values is not None and trace_layers) else None

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                return block(
                    h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=past_key_values is None,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )
        else:

            def _layer_loop(layer, carry):
                """Per-layer step body for :meth:`nn.ModuleList.scan`.

                Threads ``(hidden_states, all_hidden_states, all_attentions,
                past_key_values, layer_idx)`` through one FalconH1 hybrid block
                (parallel attention + SSM mixers + SwiGLU MLP). Updates the
                layer's :class:`HybridCache` view in-place when caching is active
                and accumulates hidden states / attention weights as requested.
                """
                hidden_states, all_hidden_states, all_attentions, past_key_values, layer_idx = carry
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                cache_view = None
                if past_key_values is not None:
                    cache_view = past_key_values.get_view(layer_idx)

                with self._layer_stage_context(layer_idx, layers=self.layers):
                    layer_output = layer(
                        hidden_states,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=cache_view,
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                    )

                hidden_states = self._mark_layer_stage_boundary(
                    layer_output.hidden_states, layer_idx, layers=self.layers
                )

                if past_key_values is not None and layer_output.cache_view is not None:
                    past_key_values = past_key_values.update_view(layer_idx, layer_output.cache_view)

                if output_attentions and layer_output.attention_weight is not None:
                    all_attentions += (layer_output.attention_weight,)

                return hidden_states, all_hidden_states, all_attentions, past_key_values, layer_idx + 1

            hidden_states, all_hidden_states, all_attentions, past_key_values, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, all_hidden_states, all_attentions, past_key_values, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )
        hidden_states = self.final_layernorm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )

    def get_decoder(self):
        """Return the decoder layers of the model.

        Returns:
            list[FalconH1DecoderLayer]: List of decoder layer modules.
        """
        return self.layers

    def get_embedding(self):
        """Return the token embedding layer of the model.

        Returns:
            Embed: Token embedding layer.
        """
        return self.embed_tokens


@register_module(TaskType.CAUSAL_LM, config=FalconH1Config, model_type="falcon_h1")
class FalconH1ForCausalLM(BaseCausalLMModule[FalconH1Model, FalconH1Config]):  # type: ignore
    """FalconH1 model with a language modeling head for causal language modeling.

    This model combines the FalconH1 parallel hybrid architecture (Mamba2 SSM +
    transformer attention) with a language modeling head for autoregressive text
    generation. It supports efficient generation through HybridCache which maintains
    both attention KV states and Mamba recurrent states.

    Key features:
    - Parallel hybrid backbone: Mamba SSM and attention in each layer
    - muP (maximal update parameterization): Stable training at scale
    - HybridCache: Unified caching for efficient generation
    - Tied embeddings: Optional weight tying between embeddings and LM head

    Attributes:
        config (FalconH1Config): Model configuration.
        dtype (jnp.dtype): Data type for computation.
        param_dtype (jnp.dtype): Data type for parameters.
        precision: JAX precision setting for matmuls.
        model (FalconH1Model): The base transformer model.
        lm_head: Linear projection to vocabulary logits.
    """

    def __init__(
        self,
        config: FalconH1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the FalconH1 causal language model.

        Args:
            config (FalconH1Config): Model configuration containing all architecture
                parameters and generation settings.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for matmuls.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state for initialization.
        """
        super().__init__(
            config=config,
            base_model_class=FalconH1Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=config.tie_word_embeddings,
            lm_head_name="lm_head",
            lm_head_bias=False,
        )

    def forward(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        past_key_values: HybridCache | None = None,
        inputs_embeds: Array | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        mask_info: MaskInfo | None = None,
        cache_metadata: OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        **kwargs,
    ) -> CausalLMOutput:
        """Perform forward pass for causal language modeling.

        Processes input through the FalconH1 backbone and optionally applies the
        language modeling head to produce vocabulary logits. Supports efficient
        autoregressive generation with HybridCache.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape
                (batch_size, sequence_length). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask of shape
                (batch_size, sequence_length) for valid tokens. Defaults to None.
            position_ids (Array | None, optional): Position indices for RoPE.
                Defaults to None.
            past_key_values (HybridCache | None, optional): Cache containing
                attention KV states and Mamba recurrent states. Defaults to None.
            inputs_embeds (Array | None, optional): Pre-computed embeddings.
                Defaults to None.
            use_cache (bool | None, optional): Whether to use/return cache.
                Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention
                weights. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return all
                hidden states. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode for optimization.
                Defaults to None.
            mask_info (MaskInfo | None, optional): Pre-computed mask information.
                Defaults to None.
            cache_metadata (OperationsMetadata | None, optional): Cache operation
                metadata. Defaults to None.
            apply_lm_head (bool, optional): Whether to apply the LM head to produce
                logits. Set to False to get only hidden states. Defaults to True.
            **kwargs: Additional unused arguments (for compatibility).

        Returns:
            CausalLMOutput: Contains:
                - logits: Vocabulary logits of shape (batch, seq_len, vocab_size),
                  or None if apply_lm_head=False
                - hidden_states: Tuple of layer outputs if output_hidden_states=True
                - last_hidden_state: Final layer output
                - attentions: Tuple of attention weights if output_attentions=True
                - past_key_values: Updated HybridCache for next generation step
        """
        del kwargs
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
        )

        hidden_states = outputs.last_hidden_state
        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(self.prepare_lm_head_inputs(hidden_states))

        return CausalLMOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )

    def apply_lm_head(self, hidden_states: Array) -> Array:
        """Apply Falcon-H1's LM head with muP output scaling."""
        return super().apply_lm_head(hidden_states) * self.model.lm_head_multiplier

    def get_lm_logit_postprocess(self) -> tp.Callable[[Array], Array]:
        """Capture muP scaling followed by base clipping for split LM heads.

        This matches ``apply_lm_head`` followed by ``compute_lm_logits``:
        projection, multiplication by ``model.lm_head_multiplier``, then
        clipping. Only the scalar multiplier and scalar-only clipping
        function are captured, never the live model or its parameters.
        """
        multiplier = self.model.lm_head_multiplier
        clip_fn = self.get_base_lm_logit_postprocess()

        def _postprocess(logits: Array) -> Array:
            """Scale raw projected logits before applying the base cap."""
            logits = logits * multiplier
            return clip_fn(logits) if clip_fn is not None else logits

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Trace-safe projection with muP scaling before base clipping."""
        # BaseTaskModule's projection wrapper already clips. Start from the
        # raw trace-safe head so scaling precedes clipping, as in the full path.
        base_fn = EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        postprocess = self.get_lm_logit_postprocess()

        def _project(hidden_states):
            """Project and apply FalconH1's complete ordered logit transform."""
            return postprocess(base_fn(hidden_states))

        return _project

    def prepare_inputs_for_generation(
        self,
        input_ids: Array,
        max_length: int,
        pad_token_id: int,
        starts: Array | None = None,
        attention_mask: Array | None = None,
        **kwargs,
    ) -> dict[str, tp.Any]:
        """Prepare inputs for the first step of autoregressive generation.

        Initializes the HybridCache with appropriate layer types for the parallel
        hybrid architecture, computes mask information, and sets up position IDs.
        This method is called once at the beginning of generation.

        Args:
            input_ids (Array): Input token IDs of shape (batch_size, seq_len) for
                the prompt/prefix.
            max_length (int): Maximum total generation length (prompt + generated).
            pad_token_id (int): Token ID used for padding.
            starts (Array | None, optional): Starting positions for each sequence
                in the batch, used for variable-length prompts. Auto-computed from
                attention_mask if not provided. Defaults to None.
            attention_mask (Array | None, optional): Boolean mask of shape
                (batch_size, seq_len) indicating valid tokens. Defaults to None.
            **kwargs: Additional unused arguments (for compatibility).

        Returns:
            dict[str, tp.Any]: Dictionary containing prepared inputs:
                - past_key_values: Initialized HybridCache
                - mask_info: Padded MaskInfo for causal attention
                - position_ids: Position indices for RoPE
        """
        del kwargs
        batch_size, seq_length = input_ids.shape

        if starts is None:
            if attention_mask is not None:
                starts = self.compute_prefill_length_from_mask(attention_mask.astype(jnp.bool_))
            else:
                starts = self.compute_prefill_length(input_ids, pad_token_id)

        cache = self.init_operations_cache(
            batch_size=batch_size,
            max_length=max_length,
            starts=starts,
        )

        if attention_mask is not None:
            mask_info = MaskInfo.from_attention_mask(attention_mask)
        else:
            valid = input_ids != pad_token_id
            seg = jnp.where(valid, jnp.int32(0), jnp.int32(-1))
            mask_info = MaskInfo.from_segments(seg)
        mask_info = self._pad_maskinfo_to_maxlen(mask_info, max_length=max_length, make_causal=True)

        if attention_mask is not None:
            am = attention_mask.astype(jnp.bool_)
            position_ids = jnp.where(am, am.astype(jnp.int32).cumsum(axis=-1) - 1, 0)
        else:
            position_ids = jnp.broadcast_to(jnp.arange(seq_length, dtype=jnp.int32)[None, :], (batch_size, seq_length))

        return self.prepare_inputs_for_call(past_key_values=cache, mask_info=mask_info, position_ids=position_ids)

    def update_inputs_for_generation(
        self,
        model_outputs: CausalLMOutput,
        model_kwargs: dict[str, tp.Any],
    ) -> dict[str, tp.Any]:
        """Update model inputs for the next autoregressive generation step.

        Updates the cache and position IDs from the previous forward pass to prepare
        for generating the next token. This method is called after each token is
        generated during autoregressive decoding.

        Args:
            model_outputs (CausalLMOutput): Outputs from the previous forward pass,
                containing the updated cache with new KV states and Mamba recurrent states.
            model_kwargs (dict[str, tp.Any]): Current model keyword arguments including
                past_key_values and position_ids.

        Returns:
            dict[str, tp.Any]: Updated model keyword arguments with:
                - past_key_values: Updated HybridCache from model_outputs
                - position_ids: Incremented position for the next token
        """
        if model_outputs.past_key_values is not None:
            model_kwargs["past_key_values"] = model_outputs.past_key_values

        if "position_ids" in model_kwargs:
            position_ids = model_kwargs["position_ids"]
            model_kwargs["position_ids"] = position_ids[:, -1:] + 1

        return model_kwargs

    def get_decoder(self):
        """Return the decoder layers of the underlying model.

        Returns:
            list[FalconH1DecoderLayer]: List of decoder layer modules from the
                base FalconH1Model.
        """
        return self.model.get_decoder()

    def get_embedding(self):
        """Return the token embedding layer of the underlying model.

        Returns:
            Embed: Token embedding layer from the base FalconH1Model.
        """
        return self.model.get_embedding()
