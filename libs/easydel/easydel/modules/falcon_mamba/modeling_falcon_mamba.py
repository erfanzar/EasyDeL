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
"""Spectrax implementation of FalconMamba — pure-Mamba decoder-only LLM.

FalconMamba replaces attention entirely with Mamba selective state-space
mixers (SSMs). Each layer is a single SSM mixer + residual; there is no
attention, no RoPE, and no KV cache. Decoding uses EasyDeL's
:class:`RecurrentCache` to thread the SSM hidden state across steps.

The mixer's scale-free RMS norms on dt/B/C use the shared
:func:`easydel.layers.norms.rms_norm` (``upcast=True``).

Building blocks:

- :class:`Conv1D` — depthwise causal convolution used at the front of the
  Mamba mixer.
- :class:`FalconMambaMixer` — full Mamba mixer (in-proj, conv, dt/B/C
  projections, SSM scan, gated norm, out-proj).
- :class:`FalconMambaBlock` — single decoder layer (RMSNorm + mixer +
  residual).

Output dataclasses :class:`FalconMambaOutput` and
:class:`FalconMambaCausalLMOutput` extend the base output to carry the
recurrent cache through the call chain.

Public model classes (registered with the factory):

- :class:`FalconMambaModel` — base recurrent decoder.
- :class:`FalconMambaForCausalLM` — causal LM head.

HuggingFace reference:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/falcon_mamba/modeling_falcon_mamba.py
"""

import functools
from collections.abc import Callable
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from einops import repeat
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import OperationsMetadata, RecurrentCache, RecurrentCacheConfig, RecurrentCacheView
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, DecoderLayerOutput
from easydel.infra.sequence_packing import packed_segment_ids_from_mask_info, segmented_depthwise_causal_conv1d
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers import RMSNorm as FalconMambaRMSNorm
from easydel.layers.attention import MaskInfo
from easydel.layers.linear_attention import ChannelMajorConv1D
from easydel.layers.norms import rms_norm
from easydel.modules._base import BaseCausalLMModule
from easydel.operations import OperationMetadata, OperationRegistry
from easydel.operations.kernels import SSM1Op

from .falcon_mamba_configuration import FalconMambaConfig


@auto_pytree
class FalconMambaOutput(BaseModelOutput):
    """Output container for the base FalconMamba model with cached state.

    This class encapsulates the outputs from the FalconMamba backbone model,
    including the final hidden states and optional intermediate layer outputs.

    Attributes:
        last_hidden_state: The final hidden state tensor of shape
            (batch_size, sequence_length, hidden_size) after the last layer
            and final normalization.
        past_key_values: Alias for cache_params, for eSurge compatibility.
        cache_params: Recurrent cache containing the SSM states and convolution
            states for each layer, used during autoregressive generation.
        hidden_states: Optional tuple of hidden states at each layer when
            output_hidden_states=True, including the final normalized output.
    """

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


@auto_pytree
class FalconMambaCausalLMOutput(BaseModelOutput):
    """Causal LM output including logits and cache for FalconMamba decoding.

    This class encapsulates the outputs from the FalconMamba causal language model,
    including vocabulary logits for next token prediction.

    Attributes:
        last_hidden_state: The final hidden state from the backbone before the LM
            head, shape (batch_size, sequence_length, hidden_size).
        logits: The language model logits of shape (batch_size, sequence_length,
            vocab_size) for next token prediction. None if apply_lm_head=False.
        cache_params: Recurrent cache containing the SSM states and convolution
            states for each layer, used during autoregressive generation.
        hidden_states: Optional tuple of hidden states at each layer when
            output_hidden_states=True, including the final normalized output.
    """

    last_hidden_state: Array = None
    past_key_values: RecurrentCache | None = None
    logits: Array = None
    cache_params: RecurrentCache | None = None
    hidden_states: tuple[Array] | None = None


# FalconMamba mixer front-end convolution: the shared channel-major layer (same parameter names/layout).
Conv1D = ChannelMajorConv1D


class FalconMambaMixer(spx.Module):
    """Selective state space model (SSM) mixer used by FalconMamba blocks.

    This module implements the core Mamba selective SSM mechanism adapted for
    the FalconMamba architecture. The implementation follows the reference
    algorithm:
    - Causal depthwise convolution over the expanded hidden stream.
    - Input-dependent discretization parameters (dt, B, C) from projections.
    - Recurrent scan over sequence to update the SSM state.
    - RMS normalization on the SSM parameters for stability.

    The "fast path" (CUDA kernels / mamba-ssm) is not implemented here; this
    version is intended for correctness and portability across JAX backends.

    Attributes:
        config: FalconMamba model configuration.
        layer_idx: Index of this mixer layer in the model.
        dtype: Data type for computation.
        param_dtype: Data type for parameters.
        precision: Numerical precision for matrix operations.
        conv1d: Depthwise causal 1D convolution layer.
        activation: Name of the activation function.
        act: Activation function callable.
        rms_eps: Epsilon for RMS normalization of SSM parameters.
        in_proj: Input projection to expand hidden size.
        x_proj: Projection to compute time step and SSM parameters.
        dt_proj: Time step projection layer.
        out_proj: Output projection to contract back to hidden size.
        A_log: Learnable log of the state transition matrix A.
        D: Learnable skip connection parameter.
        ssm_state_size: Size of the SSM state dimension.
        intermediate_size: Size of the expanded hidden dimension.
        conv_kernel_size: Kernel size for the causal convolution.
        time_step_rank: Rank of the time step projection.
        ssm_op: SSM operation module for efficient state space computation.
    """

    esurge_recurrent_slot_contract: ClassVar[str] = "slots"

    def __init__(
        self,
        config: FalconMambaConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the FalconMamba selective SSM mixer.

        Args:
            config: FalconMamba model configuration containing SSM parameters.
            layer_idx: Index of this layer in the model stack.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        hidden_size = config.hidden_size
        ssm_state_size = config.state_size
        assert config.intermediate_size is not None, "intermediate_size must not be None"
        intermediate_size = config.intermediate_size
        time_step_rank = int(config.time_step_rank)
        conv_kernel_size = config.conv_kernel

        self.conv1d = Conv1D(
            features=intermediate_size,
            use_bias=config.use_conv_bias,
            kernel_size=config.conv_kernel,
            groups=intermediate_size,
            padding=config.conv_kernel - 1,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.rms_eps = config.mixer_rms_eps

        dt_init_std = time_step_rank**-0.5 * config.time_step_scale
        if config.time_step_init_scheme == "constant":
            init_kernel_dt = jax.nn.initializers.constant(dt_init_std, dtype=param_dtype)
        elif config.time_step_init_scheme == "random":

            def init_kernel_dt(key, shape, dtype):
                """Symmetric uniform init for the dt projection kernel.

                Samples in ``[-dt_init_std, +dt_init_std]`` to match the
                ``time_step_init_scheme="random"`` branch of the HF Falcon-Mamba
                reference implementation.
                """
                return (
                    jax.nn.initializers.uniform(scale=dt_init_std * 2, dtype=param_dtype)(key, shape, dtype)
                    - dt_init_std
                )

        else:
            init_kernel_dt = jax.nn.initializers.normal(config.initializer_range, param_dtype)

        def init_bias_dt(key, shape, dtype):
            """Initializer for the dt projection bias matching HF Falcon-Mamba.

            Samples ``dt`` uniformly in ``[time_step_min, time_step_max]``,
            clamps to ``time_step_floor``, then inverts a softplus so that
            ``softplus(bias) == dt``. This produces a stable distribution of
            discretized SSM time-steps at initialization.
            """
            # Match HF init: sample dt uniformly in [min, max] then invert softplus.
            dt = jnp.exp(
                jax.random.uniform(
                    key=key,
                    shape=shape,
                    dtype=jnp.float32,
                )
                * (jnp.log(config.time_step_max) - jnp.log(config.time_step_min))
                + jnp.log(config.time_step_min)
            )
            dt = jnp.clip(dt, min=config.time_step_floor)
            inv_dt = dt + jnp.log(-jnp.expm1(-dt))
            return inv_dt.astype(dtype)

        column_linear = functools.partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
        self.in_proj = column_linear(
            hidden_size,
            intermediate_size * 2,
            use_bias=config.use_bias,
            rngs=rngs,
        )
        self.x_proj = column_linear(
            intermediate_size,
            time_step_rank + ssm_state_size * 2,
            use_bias=False,
            rngs=rngs,
        )
        self.dt_proj = column_linear(
            time_step_rank,
            intermediate_size,
            use_bias=True,
            kernel_init=init_kernel_dt,
            bias_init=init_bias_dt,
            rngs=rngs,
        )
        # Contracting projection is typically sharded ROW-wise.
        self.out_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=config.use_bias,
            rngs=rngs,
        )

        A = repeat(jnp.arange(1, ssm_state_size + 1, dtype=jnp.float32), "n -> d n", d=intermediate_size)
        self.A_log = ArrayParam.bound(
            shape=A.shape,
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=jnp.log(A).astype(param_dtype),
        )
        self.D = ArrayParam.bound(
            shape=(intermediate_size,),
            dtype=param_dtype,
            init_method="ones",
            key=None,
        )

        self.ssm_state_size = ssm_state_size
        self.intermediate_size = intermediate_size
        self.conv_kernel_size = conv_kernel_size
        self.time_step_rank = time_step_rank

        metadata = OperationMetadata(
            runtime_dtype=dtype,
            runtime_softmax_dtype=jnp.float32,
            base_config=config,
        )
        self.ssm_op = SSM1Op(metadata)

    def resure(self, key: Array, shard_fn: Callable[[Array], Array] | None = None) -> None:
        """Restore the deterministic SSM spectrum after sequential initialization.

        Args:
            key: Initialization key (unused for the deterministic spectrum).
            shard_fn: Optional placement function supplied by sequential_init.
        """
        spectrum = jnp.broadcast_to(
            jnp.log(jnp.arange(1, self.ssm_state_size + 1, dtype=jnp.float32)),
            (self.intermediate_size, self.ssm_state_size),
        ).astype(self.param_dtype)
        self.A_log.value = spectrum if shard_fn is None else shard_fn(spectrum)

    def forward(
        self,
        input_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: OperationsMetadata | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Apply selective SSM transformation to input hidden states.

        Supports three modes:
        - Prefill: Full sequence convolution + SSM.
        - Decode (standard): Single-token convolution + SSM step.
        - Decode (packed / eSurge): ``batch=1`` with multiple tokens packed
          into seq_len.  Uses ``fori_loop`` to update each token's slot state.

        Args:
            input_states: Input hidden states ``(batch, seq_len, hidden_size)``.
            cache_params: Optional cache view with SSM + conv state per slot.
            cache_position: Optional position indices (unused).
            attention_mask: Optional mask ``(batch, seq_len)``.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).

        Returns:
            ``(output, updated_cache_view)``
        """
        batch_size, seq_len, _ = input_states.shape
        dtype = input_states.dtype

        projected_states = checkpoint_name(self.in_proj(input_states), name="ssm_input_proj")
        projected_states = jnp.swapaxes(projected_states, 2, 1)
        hidden_states, gate = jnp.split(projected_states, 2, axis=1)
        # hidden_states: [B, I, L], gate: [B, I, L]

        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
        if ragged_meta is None:
            ragged_meta = cache_metadata
        packed_query_start_loc = getattr(ragged_meta, "query_start_loc", None) if ragged_meta is not None else None
        packed_num_seqs = getattr(ragged_meta, "num_seqs", None) if ragged_meta is not None else None
        packed_request_distribution = (
            getattr(ragged_meta, "request_distribution", None) if ragged_meta is not None else None
        )
        packed_recurrent_state_indices = (
            getattr(ragged_meta, "recurrent_state_indices", None) if ragged_meta is not None else None
        )
        has_packed_count = packed_num_seqs is not None or packed_request_distribution is not None
        use_packed_state_updates = (
            cache_params is not None
            and cache_params.conv_state is not None
            and cache_params.recurrent_state is not None
            and batch_size == 1
            and packed_query_start_loc is not None
            and getattr(packed_query_start_loc, "ndim", 1) == 1
            and has_packed_count
        )

        if use_packed_state_updates:
            from easydel.layers.compressed_window import grid_to_tokens, packed_row_of_token, tokens_to_grid
            from easydel.operations.kernels.ssm1 import packed_ssm1_fwd

            conv_states = cache_params.conv_state
            ssm_states = cache_params.recurrent_state
            ssm_state_dtype = ssm_states.dtype
            num_pool_slots = conv_states.shape[0]
            width = seq_len

            qsl = jnp.asarray(packed_query_start_loc, dtype=jnp.int32).reshape(-1)
            num_rows = qsl.shape[0] - 1
            if packed_request_distribution is not None:
                distribution = jnp.asarray(packed_request_distribution, dtype=jnp.int32).reshape(-1)[:3]
            else:
                num_seqs_scalar = jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[0]
                distribution = jnp.stack([jnp.int32(0), jnp.int32(0), num_seqs_scalar])

            num_valid_seqs = jnp.clip(distribution[2], 0, num_rows)
            effective_qsl = jnp.where(
                jnp.arange(num_rows + 1, dtype=jnp.int32) <= num_valid_seqs,
                qsl,
                qsl[num_valid_seqs],
            )

            if packed_recurrent_state_indices is not None:
                raw_slots = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)
                if raw_slots.shape[0] >= num_rows:
                    row_slots = raw_slots[:num_rows]
                else:
                    row_slots = jnp.pad(raw_slots, (0, num_rows - raw_slots.shape[0]), constant_values=-1)
            else:
                row_slots = jnp.arange(num_rows, dtype=jnp.int32)

            slot_ok = (row_slots >= 0) & (row_slots < num_pool_slots)
            safe_slots = jnp.clip(row_slots, 0, num_pool_slots - 1)

            conv_in_flat = hidden_states[0].swapaxes(0, 1)  # [seq_len, I]
            gate_flat = gate[0].swapaxes(0, 1)  # [seq_len, I]
            conv_kernel = jnp.asarray(self.conv1d.weight)[:, 0, :].T  # [I, K]
            use_conv_bias = bool(getattr(self.conv1d, "use_bias", self.config.use_conv_bias))
            fuse_silu = (not use_conv_bias) and self.activation in ("silu", "swish")
            ragged_conv_op = OperationRegistry.create(
                "ragged_causal_conv1d",
                getattr(self.ssm_op, "metadata", None) or OperationMetadata.from_config(self.config),
            )
            conv_out_flat, updated_conv_states = ragged_conv_op(
                conv_in_flat,
                conv_states,
                conv_kernel,
                effective_qsl,
                row_slots,
                distribution,
                d_conv=self.conv_kernel_size,
                apply_silu=fuse_silu,
            )

            token_index = jnp.arange(seq_len, dtype=jnp.int32)
            total_valid_tokens = effective_qsl[num_valid_seqs]
            token_valid = token_index < total_valid_tokens
            if use_conv_bias:
                conv_bias = jnp.asarray(self.conv1d.bias).astype(conv_out_flat.dtype)
                conv_out_flat = conv_out_flat + conv_bias[None, :]
            if not fuse_silu:
                conv_out_flat = self.act(conv_out_flat)
            conv_out_flat = jnp.where(token_valid[:, None], conv_out_flat.astype(dtype), 0.0)

            x_proj_flat = checkpoint_name(self.x_proj(conv_out_flat), name="ssm_x_proj")
            time_step_flat, b_flat, c_flat = jnp.split(
                x_proj_flat,
                [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
                axis=-1,
            )
            time_step_flat = rms_norm(time_step_flat, eps=self.rms_eps, upcast=True)
            b_flat = rms_norm(b_flat, eps=self.rms_eps, upcast=True)
            c_flat = rms_norm(c_flat, eps=self.rms_eps, upcast=True)
            dt_flat = jax.nn.softplus(
                checkpoint_name(self.dt_proj(time_step_flat), name="ssm_dt_proj").astype(jnp.float32)
            )

            token_rows = packed_row_of_token(effective_qsl, token_index, max_row=num_rows - 1)
            token_cols = token_index - effective_qsl[token_rows]
            token_slot_ok = token_valid & (token_rows < num_valid_seqs) & (token_cols >= 0) & (token_cols < width)
            scatter_rows = jnp.where(token_slot_ok, token_rows, num_rows)
            scatter_cols = jnp.where(token_slot_ok, token_cols, 0)

            def _grid(x):
                return tokens_to_grid(x, scatter_rows, scatter_cols, num_rows, width)

            valid_grid = _grid(token_slot_ok)
            x_grid = _grid(conv_out_flat.astype(jnp.float32))
            b_grid = _grid(b_flat.astype(jnp.float32))
            c_grid = _grid(c_flat.astype(jnp.float32))
            dt_grid = _grid(jnp.where(token_slot_ok[:, None], dt_flat, 0.0))

            row_ssm_states = jnp.where(
                slot_ok[:, None, None],
                ssm_states[safe_slots],
                jnp.zeros((), dtype=ssm_state_dtype),
            ).astype(jnp.float32)

            y_grid, new_row_ssm_states = packed_ssm1_fwd(
                x_grid,
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                b_grid,
                c_grid,
                self.D.value.astype(jnp.float32),
                dt_grid,
                valid_grid,
                row_ssm_states,
                use_associative_scan=bool(getattr(self.config, "use_associative_scan", True)),
            )
            token_outputs = grid_to_tokens(y_grid.swapaxes(0, 1), scatter_rows, scatter_cols, num_rows)
            token_outputs = jnp.where(
                token_slot_ok[:, None],
                token_outputs * self.act(gate_flat.astype(jnp.float32)),
                0.0,
            )

            row_lengths = effective_qsl[1:] - effective_qsl[:-1]
            active_rows = (jnp.arange(num_rows, dtype=jnp.int32) < num_valid_seqs) & (row_lengths > 0) & slot_ok
            write_slots = jnp.where(active_rows, row_slots, num_pool_slots)
            updated_ssm_states = ssm_states.at[write_slots].set(
                new_row_ssm_states.astype(ssm_state_dtype),
                mode="drop",
                wrap_negative_indices=False,
            )
            y = token_outputs.reshape(1, seq_len, self.intermediate_size)
            cache_view = cache_params.replace(
                conv_state=updated_conv_states,
                recurrent_state=updated_ssm_states,
            )

            contextualized_states = checkpoint_name(self.out_proj(y.astype(dtype)), name="ssm_output_proj")
            contextualized_states = apply_logical_sharding(
                contextualized_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            return cast(Array, contextualized_states), cache_view

        cache_view = cache_params
        if cache_params is not None and cache_params.recurrent_state is not None:
            ssm_state0 = cache_params.recurrent_state.astype(jnp.float32)
        else:
            ssm_state0 = jnp.zeros((batch_size, self.intermediate_size, self.ssm_state_size), dtype=jnp.float32)

        conv_input = hidden_states
        initial_conv_state = cache_params.conv_state if cache_params is not None else None
        if segment_ids is None:
            # Consume the rolling history for every cached chunk, not just
            # single-token decode. Causal padding is already supplied by Conv1D.
            conv_window = (
                conv_input if initial_conv_state is None else jnp.concatenate((initial_conv_state, conv_input), axis=-1)
            )
            offset = 0 if initial_conv_state is None else initial_conv_state.shape[-1]
            conv_out = self.conv1d(conv_window)[..., offset : offset + seq_len]
            hidden_states = self.act(conv_out).astype(dtype)
            new_conv_state = jnp.pad(
                conv_window, ((0, 0), (0, 0), (max(0, self.conv_kernel_size - conv_window.shape[-1]), 0))
            )[:, :, -self.conv_kernel_size :]
        else:
            kernel = jnp.asarray(self.conv1d.weight).squeeze(1).T
            bias = self.conv1d.bias if self.config.use_conv_bias else None
            conv_out, new_conv_state = segmented_depthwise_causal_conv1d(
                conv_input.swapaxes(1, 2),
                kernel,
                segment_ids,
                bias=bias,
                initial_state=initial_conv_state,
                activation=self.act,
                output_dtype=dtype,
            )
            hidden_states = conv_out.swapaxes(1, 2)
        if cache_view is not None:
            cache_view = cache_view.replace(conv_state=new_conv_state)

        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        ssm_parameters = checkpoint_name(self.x_proj(jnp.swapaxes(hidden_states, 2, 1)), name="ssm_x_proj")
        time_step, ssm_b, ssm_c = jnp.split(
            ssm_parameters,
            [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
            axis=-1,
        )

        ssm_b = rms_norm(ssm_b, eps=self.rms_eps, upcast=True)
        ssm_c = rms_norm(ssm_c, eps=self.rms_eps, upcast=True)
        time_step = rms_norm(time_step, eps=self.rms_eps, upcast=True)

        discrete_time_step = checkpoint_name(self.dt_proj(time_step), name="ssm_dt_proj")
        discrete_time_step = jax.nn.softplus(discrete_time_step)

        hidden_states_t = jnp.swapaxes(hidden_states, 1, 2)
        gate_t = jnp.swapaxes(gate, 1, 2)

        hidden_states_t = apply_logical_sharding(
            hidden_states_t,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        ssm_output = self.ssm_op(
            hidden_states=hidden_states_t,
            A=self.A_log.value,
            B=ssm_b,
            C=ssm_c,
            D=self.D.value,
            discrete_time_step=discrete_time_step,
            gate=gate_t,
            ssm_state=ssm_state0,
            segment_ids=segment_ids,
            activation=self.activation,
            use_associative_scan=bool(getattr(self.config, "use_associative_scan", True)),
        )

        y = jnp.swapaxes(ssm_output.attention_outputs, 1, 2)

        if cache_view is not None:
            cache_view = cache_view.replace(recurrent_state=ssm_output.ssm_state.astype(dtype))

        y_t = jnp.swapaxes(y, 2, 1)
        y_t = apply_logical_sharding(
            y_t,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        contextualized_states = checkpoint_name(self.out_proj(y_t), name="ssm_output_proj")
        contextualized_states = apply_logical_sharding(
            contextualized_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return cast(Array, contextualized_states), cache_view


class FalconMambaBlock(spx.Module):
    """Single FalconMamba layer applying normalization, mixer, and residual connection.

    This block constitutes one layer of the FalconMamba model, combining:
    - Pre-normalization with RMSNorm.
    - Selective SSM mixer for sequence modeling.
    - Residual connection for gradient flow.

    Attributes:
        config: FalconMamba model configuration.
        layer_idx: Index of this layer in the model stack.
        dtype: Data type for computation.
        param_dtype: Data type for parameters.
        precision: Numerical precision for operations.
        residual_in_fp32: Whether to compute residual in float32 for stability.
        norm: RMSNorm layer for pre-normalization.
        mixer: FalconMamba selective SSM mixer module.
    """

    def __init__(
        self,
        config: FalconMambaConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a FalconMamba block.

        Args:
            config: FalconMamba model configuration.
            layer_idx: Index of this layer in the model stack.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = FalconMambaRMSNorm(
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        block = auto_remat(
            FalconMambaMixer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.mixer = block(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )

    def forward(
        self,
        hidden_states: Array,
        cache_params: RecurrentCacheView | None = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: "OperationsMetadata | None" = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, RecurrentCacheView | None]:
        """Process hidden states through the FalconMamba block.

        Applies pre-normalization, selective SSM mixing, and residual connection.

        Args:
            hidden_states: Input hidden states of shape
                (batch_size, sequence_length, hidden_size).
            cache_params: Optional cache view containing SSM state and convolution
                state from previous steps for autoregressive generation.
            cache_position: Optional position indices for cache update.
            attention_mask: Optional attention mask of shape (batch_size, sequence_length)
                to mask padded positions.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).

        Returns:
            A tuple containing:
                - hidden_states: Output hidden states of shape
                    (batch_size, sequence_length, hidden_size) with residual added.
                - cache_params: Updated cache view with new SSM and convolution states.
        """
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.astype(jnp.float32)
        hidden_states, cache_params = self.mixer(
            hidden_states,
            cache_params,
            cache_position,
            attention_mask,
            cache_metadata=cache_metadata,
            segment_ids=segment_ids,
        )
        hidden_states = residual + hidden_states
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_states, cache_params


@register_module(TaskType.BASE_MODULE, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaModel(EasyDeLBaseModule):
    """FalconMamba backbone model with token embeddings and stacked mixer blocks.

    This is the base FalconMamba model that outputs raw hidden states without
    a language modeling head. It combines the Falcon architecture with the
    Mamba selective state space model for efficient sequence modeling.

    The model consists of:
    - Token embedding layer.
    - Stack of FalconMamba blocks with selective SSM mixers.
    - Final RMSNorm layer.

    Attributes:
        config: FalconMamba model configuration.
        embeddings: Token embedding layer.
        layers: List of FalconMamba blocks.
        norm_f: Final RMSNorm layer applied to the output.

    Example:
        ```python
        from easydel.modules.falcon_mamba import FalconMambaConfig, FalconMambaModel
        import spectrax as spx
        from spectrax import nn

        config = FalconMambaConfig(
            vocab_size=32000,
            hidden_size=2560,
            num_hidden_layers=64,
        )
        model = FalconMambaModel(config, rngs=spx.Rngs(0))
        ```
    """

    def __init__(
        self,
        config: FalconMambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the FalconMamba base model.

        Args:
            config: FalconMamba model configuration specifying architecture parameters.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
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
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    FalconMambaBlock(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self._init_loop_modules(rngs=rngs)
        with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
            self.norm_f = FalconMambaRMSNorm(
                config.hidden_size,
                eps=config.layer_norm_epsilon,
                dtype=dtype,
                param_dtype=param_dtype,
            )

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: RecurrentCache | None = None,
        past_key_values=None,
        output_hidden_states: bool | None = None,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        mask_info: MaskInfo | None = None,
        cache_metadata: "OperationsMetadata | None" = None,
        **kwargs,
    ) -> tuple | FalconMambaOutput:
        """Process input through the FalconMamba backbone.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
                Mutually exclusive with inputs_embeds.
            inputs_embeds: Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Mutually exclusive
                with input_ids.
            cache_params: Optional recurrent cache containing SSM and convolution
                states from previous generation steps.
            past_key_values: Alternative cache input (e.g. HybridCache from eSurge).
                Used when cache_params is None.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config.output_hidden_states.
            cache_position: Optional position indices for cache update (unused).
            position_ids: Optional token position indices (aliased to
                ``cache_position`` for eSurge serving parity).
            attention_mask: Optional attention mask of shape (batch_size, sequence_length).
                If not provided, will be inferred from pad_token_id in input_ids.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            FalconMambaOutput containing:
                - last_hidden_state: Final hidden states after all layers and normalization.
                - cache_params: Updated recurrent cache for autoregressive generation.
                - hidden_states: Optional tuple of per-layer hidden states.

        Raises:
            ValueError: If both or neither of input_ids and inputs_embeds are provided.
        """
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        all_hidden_states = () if output_hidden_states else None

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        if cache_params is None and past_key_values is not None:
            cache_params = past_key_values
        if cache_position is None and position_ids is not None:
            cache_position = position_ids
        if cache_params is None:
            cache_params = RecurrentCache.init_empty(self.config.num_cache_layers)
        if attention_mask is None:
            ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
            if ragged_meta is None:
                ragged_meta = cache_metadata
            has_packed_metadata = ragged_meta is not None and getattr(ragged_meta, "query_start_loc", None) is not None
            if not has_packed_metadata and input_ids is not None and input_ids.shape[1] > 1:
                pad_id = getattr(self.config, "pad_token_id", None)
                if pad_id is None:
                    eos_id = getattr(self.config, "eos_token_id", None)
                    if isinstance(eos_id, (list, tuple)) and eos_id:
                        eos_id = eos_id[0]
                    pad_id = eos_id

                if pad_id is not None:
                    pad_id = int(pad_id)
                    valid = input_ids != pad_id
                    starts = jnp.sum(jnp.cumsum(valid, axis=-1) == 0, axis=-1)
                    positions = jnp.arange(input_ids.shape[1], dtype=jnp.int32)[None, :]
                    attention_mask = (positions >= starts[:, None]).astype("i4")
                else:
                    attention_mask = jnp.ones(inputs_embeds.shape[:2], dtype="i4")
            else:
                attention_mask = jnp.ones(inputs_embeds.shape[:2], dtype="i4")

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        segment_ids = packed_segment_ids_from_mask_info(mask_info, inputs_embeds.shape[1])
        hidden_states = inputs_embeds

        # Live recurrent-cache views are read/written by python index — any
        # allocated cache forces the trace path; the fresh ``init_empty``
        # placeholder (all-``None`` views) can ride the lax.scan path.
        views = cache_params.views if cache_params is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            cache_views=views,
            extra=self.config.is_looped,
        )
        cache_views = views if trace_layers else None

        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                if shared_global_kv is not None or return_shared_kv:
                    raise NotImplementedError(
                        "FalconMambaModel does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                        "use loop_kv_cache_mode='separate'."
                    )
                h_out, updated_view = block(
                    hidden_states=h,
                    cache_params=cache_view,
                    cache_position=cache_position,
                    attention_mask=attention_mask,
                    cache_metadata=cache_metadata,
                    segment_ids=segment_ids,
                )
                return DecoderLayerOutput(hidden_states=h_out, cache_view=updated_view)

            hidden_states, all_hidden_states, _, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=cache_params,
                trace_layers=trace_layers,
                can_scan=(
                    not has_cache_views and not (self.config.residual_in_fp32 and hidden_states.dtype != jnp.float32)
                ),
                scan_scope="text",
                output_hidden_states=output_hidden_states,
            )
        else:

            def _layer_loop(block, carry):
                """Per-layer step body for :meth:`nn.ModuleList.scan`.

                Threads ``(hidden_states, all_hidden_states, idx)`` through one
                FalconMamba :class:`FalconMambaBlock` (RMSNorm + Mamba mixer with
                residual). Optionally records the pre-layer hidden state and
                propagates the recurrent SSM cache view in-place on
                ``cache_params`` on the trace path.
                """
                hidden_states, all_hidden_states, idx = carry
                if output_hidden_states:
                    assert all_hidden_states is not None
                    all_hidden_states = (*all_hidden_states, hidden_states)
                with self._layer_stage_context(idx, layers=self.layers):
                    hidden_states, cache_view = block(
                        hidden_states=hidden_states,
                        cache_params=cache_params.views[idx] if trace_layers else None,
                        cache_position=cache_position,
                        attention_mask=attention_mask,
                        cache_metadata=cache_metadata,
                        segment_ids=segment_ids,
                    )
                hidden_states = self._mark_layer_stage_boundary(hidden_states, idx, layers=self.layers)
                if trace_layers:
                    cache_params[idx] = cache_view

                return hidden_states, all_hidden_states, idx + 1

            hidden_states, all_hidden_states, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, all_hidden_states, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )
        hidden_states = self.norm_f(hidden_states)
        if output_hidden_states:
            assert all_hidden_states is not None
            all_hidden_states = (*all_hidden_states, hidden_states)

        return FalconMambaOutput(
            last_hidden_state=hidden_states,
            past_key_values=cache_params,
            cache_params=cache_params,
            hidden_states=all_hidden_states,
        )

    def get_encoder(self):
        """Returns the encoder part of the model.

        Raises:
            NotImplementedError: FalconMamba is a decoder-only model without an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Returns the decoder part of the model.

        Returns:
            The model itself, as FalconMamba is a decoder-only architecture.
        """
        return self

    def get_lm_head(self):
        """Returns the language model head.

        Raises:
            NotImplementedError: The base model does not have a language model head.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        """Returns the token embedding layer.

        Returns:
            The token embedding module used by this model.
        """
        return self.embeddings


@register_module(TaskType.CAUSAL_LM, config=FalconMambaConfig, model_type="falcon_mamba")
class FalconMambaForCausalLM(BaseCausalLMModule[FalconMambaModel, FalconMambaConfig]):  # type: ignore
    """FalconMamba model with a causal language modeling head.

    This model combines the FalconMamba backbone with a language modeling head
    for next token prediction. It is suitable for text generation tasks and
    can be used with autoregressive decoding.

    The model uses the Mamba selective state space architecture for efficient
    sequence modeling with linear complexity in sequence length.

    Attributes:
        backbone: The FalconMamba base model.
        lm_head: Linear layer projecting hidden states to vocabulary logits.

    Example:
        ```python
        from easydel.modules.falcon_mamba import FalconMambaConfig, FalconMambaForCausalLM
        import spectrax as spx
        from spectrax import nn

        config = FalconMambaConfig(
            vocab_size=32000,
            hidden_size=2560,
            num_hidden_layers=64,
        )
        model = FalconMambaForCausalLM(config, rngs=spx.Rngs(0))

        # Generate text
        output = model(input_ids)
        logits = output.logits
        ```
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "falcon_mamba"
    _config_class = FalconMambaConfig

    def __init__(
        self,
        config: FalconMambaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the FalconMamba causal language model.

        Args:
            config: FalconMamba model configuration specifying architecture parameters.
            dtype: Data type for computation. Defaults to jnp.bfloat16.
            param_dtype: Data type for parameters. Defaults to jnp.bfloat16.
            precision: Numerical precision for matrix operations. Defaults to None.
            rngs: Random number generator state for parameter initialization.
        """
        super().__init__(
            config=config,
            base_model_class=FalconMambaModel,
            base_model_name="backbone",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
        )

    def forward(
        self,
        input_ids: Array | None = None,
        inputs_embeds: Array | None = None,
        cache_params: RecurrentCache | None = None,
        past_key_values=None,
        output_hidden_states: bool | None = None,
        apply_lm_head: bool = True,
        cache_position: Array | None = None,
        position_ids: Array | None = None,
        attention_mask: Array | None = None,
        cache_metadata: "OperationsMetadata | None" = None,
        mask_info: MaskInfo | None = None,
        **kwargs,
    ) -> tuple | FalconMambaCausalLMOutput:
        """Process input and compute language modeling logits.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
                Mutually exclusive with inputs_embeds.
            inputs_embeds: Pre-computed input embeddings of shape
                (batch_size, sequence_length, hidden_size). Mutually exclusive
                with input_ids.
            cache_params: Optional recurrent cache containing SSM and convolution
                states from previous generation steps.
            past_key_values: Alternative cache input (e.g. HybridCache from eSurge).
                Used when cache_params is None.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config.output_hidden_states.
            apply_lm_head: Whether to apply the language model head to compute
                vocabulary logits. Set to False to get only hidden states.
                Defaults to True.
            cache_position: Optional position indices for cache update (unused).
            position_ids: Optional token position indices (aliased to
                ``cache_position`` for eSurge serving parity).
            attention_mask: Optional attention mask of shape (batch_size, sequence_length).
            mask_info: Optional mask information; packed segment ids derived from it
                keep the conv and SSM state from leaking across packed documents.
            cache_metadata: eSurge packed metadata (query_start_loc, num_seqs).

        Returns:
            FalconMambaCausalLMOutput containing:
                - logits: Vocabulary logits for next token prediction, or None if
                    apply_lm_head=False.
                - cache_params: Updated recurrent cache for autoregressive generation.
                - hidden_states: Optional tuple of per-layer hidden states.
        """
        outputs = self.backbone(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache_params=cache_params,
            past_key_values=past_key_values,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
            cache_metadata=cache_metadata,
        )

        logits = None
        if apply_lm_head:
            logits = self.compute_lm_logits(outputs.last_hidden_state)

        return FalconMambaCausalLMOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            logits=logits,
            cache_params=outputs.cache_params,
            hidden_states=outputs.hidden_states,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Update model kwargs for the next generation step.

        Extracts and updates the cache from model outputs for autoregressive
        generation.

        Args:
            model_outputs: Output from the previous generation step.
            model_kwargs: Current model keyword arguments.

        Returns:
            Updated model_kwargs with the new cache_params.
        """
        model_kwargs["cache_params"] = model_outputs.cache_params
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        **kwargs,
    ):
        """Prepare inputs for autoregressive text generation.

        Initializes the recurrent cache if not provided and prepares all
        required inputs for the generation loop.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            max_length: Maximum length of the generated sequence.
            pad_token_id: Token ID used for padding.
            starts: Optional starting position for generation.
            **kwargs: Additional arguments including cache_params, attention_mask,
                and cache_position.

        Returns:
            Dictionary of prepared inputs for the model call.
        """
        from spectrax import PartitionAxis

        cache_params = kwargs.get("cache_params", None)
        attention_mask = kwargs.get("attention_mask", None)
        cache_position = kwargs.get("cache_position", None)
        if cache_params is None:
            partition_axis = getattr(self.config, "partition_axis", None) or PartitionAxis()
            cache_config = RecurrentCacheConfig.create_for_mamba(
                num_hidden_layers=int(self.config.num_cache_layers),
                partition_axis=partition_axis,
                batch_size=int(input_ids.shape[0]),
                intermediate_size=int(self.config.intermediate_size),
                ssm_state_size=int(self.config.state_size),
                conv_kernel_size=int(self.config.conv_kernel),
            )
            cache_params = RecurrentCache.init_cache(cache_config, dtype=self.dtype)

        return self.prepare_inputs_for_call(
            cache_params=cache_params,
            attention_mask=attention_mask,
            cache_position=cache_position,
        )

    def get_encoder(self):
        """Returns the encoder part of the model.

        Raises:
            NotImplementedError: FalconMamba is a decoder-only model without an encoder.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Returns the decoder part of the model.

        Returns:
            The backbone decoder module.
        """
        return self.backbone.get_decoder()

    def get_lm_head(self):
        """Returns the language model head.

        Returns:
            The linear layer used to project hidden states to vocabulary logits.
        """
        return self.lm_head

    def get_embedding(self):
        """Returns the token embedding layer.

        Returns:
            The token embedding module from the backbone model.
        """
        return self.backbone.get_embedding()
