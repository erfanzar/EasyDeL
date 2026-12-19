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

"""Shared Mamba-1 (S6) and Mamba-2 (SSD) selective state-space mixers."""

from __future__ import annotations

import functools
import typing as tp

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array
from spectrax import apply_logical_sharding, common_types

from easydel.infra.sequence_packing import (
    packed_segment_ids_from_mask_info,
    segmented_depthwise_causal_conv1d,
)
from easydel.infra.sharding import sharding_for_layout
from easydel.layers.linears import ColumnParallelLinear, RowParallelLinear, rescaled_residual_init
from easydel.layers.norms import RMSNormGated, rms_norm

from ._depthwise_conv import ChannelMajorConv1D
from ._masking import apply_mask_to_padding_states

if tp.TYPE_CHECKING:
    from ejkernel.types import MaskInfo

    from easydel.infra.base_config import EasyDeLBaseConfig

__all__ = (
    "Mamba1Mixer",
    "Mamba2Mixer",
    "compute_mamba2_mup_vector",
)

_UNSET = object()


def _cfg_get(config: tp.Any, override: tp.Any, *names: str, default: tp.Any = _UNSET) -> tp.Any:
    if override is not None:
        return override
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    if default is not _UNSET:
        return default
    raise AttributeError(f"Config missing all of {names}")


def compute_mamba2_mup_vector(
    *,
    intermediate_size: int,
    n_groups: int,
    ssm_state_size: int,
    num_heads: int,
    ssm_multipliers: tp.Sequence[float],
) -> Array:
    """Build the 5-region muP scaling vector ``(z, x, B, C, dt)`` for a Mamba-2 ``in_proj`` output."""
    mults = [float(v) for v in ssm_multipliers]
    if len(mults) != 5:
        raise ValueError(f"ssm_multipliers must contain 5 entries (z, x, B, C, dt), got {len(mults)}.")
    groups_state, inter, heads = int(n_groups) * int(ssm_state_size), int(intermediate_size), int(num_heads)
    vec = jnp.ones((1, 1, 2 * inter + 2 * groups_state + heads), dtype=jnp.float32)
    spans = (
        0,
        inter,
        2 * inter,
        2 * inter + groups_state,
        2 * inter + 2 * groups_state,
        2 * inter + 2 * groups_state + heads,
    )
    for mult, lo, hi in zip(mults, spans[:-1], spans[1:], strict=True):
        vec = vec.at[:, :, lo:hi].multiply(mult)
    return vec


def _resolve_packed_metadata(cache_view: tp.Any, cache_metadata: tp.Any, batch_size: int):
    """Detect eSurge packed recurrent execution and extract normalized slot metadata."""
    ragged_meta = getattr(cache_metadata, "ragged", None) if cache_metadata is not None else None
    if ragged_meta is None:
        ragged_meta = cache_metadata
    packed_qsl = getattr(ragged_meta, "query_start_loc", None) if ragged_meta is not None else None
    packed_num_seqs = getattr(ragged_meta, "num_seqs", None) if ragged_meta is not None else None
    packed_dist = getattr(ragged_meta, "request_distribution", None) if ragged_meta is not None else None
    packed_slots = getattr(ragged_meta, "recurrent_state_indices", None) if ragged_meta is not None else None
    if not (
        cache_view is not None
        and getattr(cache_view, "conv_state", None) is not None
        and getattr(cache_view, "recurrent_state", None) is not None
        and batch_size == 1
        and packed_qsl is not None
        and getattr(packed_qsl, "ndim", 1) == 1
        and (packed_num_seqs is not None or packed_dist is not None)
    ):
        return None

    num_pool_slots = cache_view.conv_state.shape[0]
    qsl = jnp.asarray(packed_qsl, dtype=jnp.int32).reshape(-1)
    num_rows = qsl.shape[0] - 1
    if packed_dist is not None:
        distribution = jnp.asarray(packed_dist, dtype=jnp.int32).reshape(-1)[:3]
    else:
        distribution = jnp.stack(
            [jnp.int32(0), jnp.int32(0), jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[0]]
        )

    num_valid_seqs = jnp.clip(distribution[2], 0, num_rows)
    effective_qsl = jnp.where(jnp.arange(num_rows + 1, dtype=jnp.int32) <= num_valid_seqs, qsl, qsl[num_valid_seqs])
    if packed_slots is not None:
        raw_slots = jnp.asarray(packed_slots, dtype=jnp.int32).reshape(-1)
        row_slots = (
            raw_slots[:num_rows]
            if raw_slots.shape[0] >= num_rows
            else jnp.pad(raw_slots, (0, num_rows - raw_slots.shape[0]), constant_values=-1)
        )
    else:
        row_slots = jnp.arange(num_rows, dtype=jnp.int32)

    slot_ok = (row_slots >= 0) & (row_slots < num_pool_slots)
    return (
        num_pool_slots,
        num_rows,
        distribution,
        num_valid_seqs,
        effective_qsl,
        row_slots,
        slot_ok,
        jnp.clip(row_slots, 0, num_pool_slots - 1),
    )


def _run_packed_conv1d(
    ragged_conv_op: tp.Any,
    conv1d: ChannelMajorConv1D,
    conv_in_flat: Array,
    conv_states: Array,
    effective_qsl: Array,
    row_slots: Array,
    distribution: Array,
    num_valid_seqs: Array,
    *,
    d_conv: int,
    activation: str,
    act_fn: tp.Callable[[Array], Array],
    use_conv_bias: bool,
    output_dtype: jnp.dtype,
) -> tuple[Array, Array, Array, Array]:
    """Run cached ``ragged_causal_conv1d`` on a packed token buffer with optional bias/activation."""
    conv_kernel = jnp.asarray(conv1d.weight.value)[:, 0, :].T
    fuse_silu = (not use_conv_bias) and activation in ("silu", "swish")
    conv_out_flat, updated_conv_states = ragged_conv_op(
        conv_in_flat,
        conv_states,
        conv_kernel,
        effective_qsl,
        row_slots,
        distribution,
        d_conv=d_conv,
        apply_silu=fuse_silu,
    )
    token_index = jnp.arange(conv_in_flat.shape[0], dtype=jnp.int32)
    token_valid = token_index < effective_qsl[num_valid_seqs]
    if use_conv_bias:
        conv_out_flat = conv_out_flat + jnp.asarray(conv1d.bias.value).astype(conv_out_flat.dtype)[None, :]
    if not fuse_silu:
        conv_out_flat = act_fn(conv_out_flat)
    return (
        jnp.where(token_valid[:, None], conv_out_flat.astype(output_dtype), 0.0),
        updated_conv_states,
        token_index,
        token_valid,
    )


def _build_packed_grid_mapping(
    effective_qsl: Array, token_index: Array, token_valid: Array, num_rows: int, num_valid_seqs: Array, width: int
):
    from easydel.layers.compressed_window import packed_row_of_token, tokens_to_grid

    token_rows = packed_row_of_token(effective_qsl, token_index, max_row=num_rows - 1)
    token_cols = token_index - effective_qsl[token_rows]
    token_slot_ok = token_valid & (token_rows < num_valid_seqs) & (token_cols >= 0) & (token_cols < width)
    scatter_rows = jnp.where(token_slot_ok, token_rows, num_rows)
    scatter_cols = jnp.where(token_slot_ok, token_cols, 0)
    return (
        token_slot_ok,
        scatter_rows,
        scatter_cols,
        lambda x: tokens_to_grid(x, scatter_rows, scatter_cols, num_rows, width),
    )


def _scatter_packed_ssm_states(
    ssm_states: Array,
    new_row_ssm_states: Array,
    effective_qsl: Array,
    row_slots: Array,
    slot_ok: Array,
    *,
    num_rows: int,
    num_valid_seqs: Array,
    num_pool_slots: int,
    ssm_state_dtype: jnp.dtype,
) -> Array:
    active_rows = (
        (jnp.arange(num_rows, dtype=jnp.int32) < num_valid_seqs)
        & ((effective_qsl[1:] - effective_qsl[:-1]) > 0)
        & slot_ok
    )
    write_slots = jnp.where(active_rows, row_slots, num_pool_slots)
    return ssm_states.at[write_slots].set(
        new_row_ssm_states.astype(ssm_state_dtype), mode="drop", wrap_negative_indices=False
    )


def _project_ssm_output(out_proj: tp.Any, x: Array, resolver: tp.Any) -> Array:
    out = checkpoint_name(out_proj(x), name="ssm_output_proj")
    return tp.cast(
        Array, apply_logical_sharding(out, dynamic_axes=common_types.HiddenStateSharding, partition_manager=resolver)
    )


def _unpacked_conv1d(
    conv1d: tp.Any,
    conv_in_bcs: Array,
    initial_conv_state: Array | None,
    segment_ids: Array | None,
    *,
    seq_len: int,
    conv_kernel_size: int,
    act_fn: tp.Callable[[Array], Array],
    dtype: jnp.dtype,
    use_conv_bias: bool,
    input_is_bsc: bool = False,
) -> tuple[Array, Array]:
    """Run unpacked (dense or segmented) causal Conv1D and return ``(conv_out_bsc, new_conv_state)``."""
    if segment_ids is None:
        conv_in = conv_in_bcs.transpose(0, 2, 1) if input_is_bsc else conv_in_bcs
        offset = 0 if initial_conv_state is None else initial_conv_state.shape[-1]
        conv_window = (
            conv_in
            if initial_conv_state is None
            else jnp.concatenate((initial_conv_state.astype(conv_in.dtype), conv_in), axis=-1)
        )
        conv_out = act_fn(conv1d(conv_window)[..., offset : offset + seq_len]).astype(dtype)
        if conv_window.shape[-1] >= conv_kernel_size:
            new_conv_state = conv_window[:, :, -conv_kernel_size:]
        else:
            new_conv_state = jnp.pad(conv_window, ((0, 0), (0, 0), (conv_kernel_size - conv_window.shape[-1], 0)))
        return (conv_out.swapaxes(1, 2) if input_is_bsc else conv_out), new_conv_state

    conv_weight = getattr(conv1d.weight, "value", conv1d.weight)
    kernel = jnp.asarray(conv_weight).squeeze(1).T
    bias = getattr(conv1d.bias, "value", conv1d.bias) if use_conv_bias else None
    x_bsc = conv_in_bcs if input_is_bsc else conv_in_bcs.swapaxes(1, 2)
    conv_out_bsc, new_conv_state = segmented_depthwise_causal_conv1d(
        x_bsc, kernel, segment_ids, bias=bias, initial_state=initial_conv_state, activation=act_fn, output_dtype=dtype
    )
    return (conv_out_bsc if input_is_bsc else conv_out_bsc.swapaxes(1, 2)), new_conv_state


class Mamba1Mixer(spx.Module):
    """Shared Mamba-1 (S6) selective state-space mixer for ``mamba`` and ``falcon_mamba``."""

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        rms_eps: float | None = None,
        use_row_parallel_out_proj: bool = False,
        rescale_prenorm_residual: bool | None = None,
        ssm_state_float32: bool = False,
        rngs: spx.Rngs,
    ) -> None:
        from easydel.infra.utils import ACT2FN, ArrayParam
        from easydel.operations import OperationMetadata, OperationRegistry

        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        hidden_size, ssm_state_size = int(config.hidden_size), int(config.state_size)
        if config.intermediate_size is None:
            raise ValueError("Mamba1Mixer requires config.intermediate_size to be set.")
        intermediate_size = int(config.intermediate_size)
        time_step_rank = int(config.time_step_rank)
        conv_kernel_size = int(config.conv_kernel)
        use_bias = bool(config.use_bias)

        self.conv1d = ChannelMajorConv1D(
            features=intermediate_size,
            use_bias=bool(config.use_conv_bias),
            kernel_size=conv_kernel_size,
            groups=intermediate_size,
            padding=conv_kernel_size - 1,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.rms_eps: float | None = getattr(config, "mixer_rms_eps", None) if rms_eps is None else rms_eps
        self.ssm_state_float32 = bool(ssm_state_float32)

        dt_init_std = time_step_rank**-0.5 * config.time_step_scale
        if config.time_step_init_scheme == "constant":
            init_kernel_dt = jax.nn.initializers.constant(dt_init_std, dtype=param_dtype)
        elif config.time_step_init_scheme == "random":
            init_kernel_dt = lambda key, shape, dtype=param_dtype: (  # noqa: E731
                jax.nn.initializers.uniform(scale=dt_init_std * 2, dtype=param_dtype)(key, shape, dtype) - dt_init_std
            )
        else:
            init_kernel_dt = jax.nn.initializers.normal(config.initializer_range, param_dtype)

        def init_bias_dt(key, shape, dtype=param_dtype):
            v = jax.lax.clamp(
                config.time_step_floor,
                jnp.exp(
                    jax.random.uniform(key=key, shape=shape, dtype=jnp.float32)
                    * (jnp.log(config.time_step_max) - jnp.log(config.time_step_min))
                    + jnp.log(config.time_step_min)
                ),
                config.time_step_max,
            )
            return (v + jnp.log(-jnp.expm1(-v))).astype(dtype)

        column_linear = functools.partial(
            ColumnParallelLinear, dtype=dtype, param_dtype=param_dtype, precision=precision
        )
        self.in_proj = column_linear(hidden_size, intermediate_size * 2, use_bias=use_bias, rngs=rngs)
        self.x_proj = column_linear(intermediate_size, time_step_rank + ssm_state_size * 2, use_bias=False, rngs=rngs)
        self.dt_proj = column_linear(
            time_step_rank,
            intermediate_size,
            use_bias=True,
            kernel_init=init_kernel_dt,
            bias_init=init_bias_dt,
            rngs=rngs,
        )

        do_rescale = (
            bool(getattr(config, "rescale_prenorm_residual", False))
            if rescale_prenorm_residual is None
            else bool(rescale_prenorm_residual)
        )
        out_kw = {"kernel_init": rescaled_residual_init(config.num_hidden_layers)} if do_rescale else {}
        out_cls = RowParallelLinear if use_row_parallel_out_proj else ColumnParallelLinear
        self.out_proj = out_cls(
            intermediate_size,
            hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            use_bias=use_bias,
            rngs=rngs,
            **out_kw,
        )

        replicated = sharding_for_layout(common_types.Replicated)
        a_log_val = jnp.broadcast_to(
            jnp.log(jnp.arange(1, ssm_state_size + 1, dtype=jnp.float32))[None, :], (intermediate_size, ssm_state_size)
        ).astype(param_dtype)
        self.A_log = ArrayParam.bound(
            shape=(intermediate_size, ssm_state_size),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=a_log_val,
            sharding=replicated,
        )
        self.D = ArrayParam.bound(
            shape=(intermediate_size,), dtype=param_dtype, init_method="ones", key=None, sharding=replicated
        )

        self.ssm_state_size = ssm_state_size
        self.intermediate_size = intermediate_size
        self.conv_kernel_size = conv_kernel_size
        self.time_step_rank = time_step_rank

        metadata = OperationMetadata(runtime_dtype=dtype, runtime_softmax_dtype=jnp.float32, base_config=config)
        self.ssm_op = OperationRegistry.create("ssm1", metadata)
        self.ragged_conv_op = OperationRegistry.create("ragged_causal_conv1d", metadata, requires_cache=False)

    def resure(self, key: Array, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Restore the deterministic SSM spectrum ``log(1 .. N)`` after ``sequential_init``."""
        del key
        spectrum = jnp.broadcast_to(
            jnp.log(jnp.arange(1, self.ssm_state_size + 1, dtype=jnp.float32))[None, :],
            (self.intermediate_size, self.ssm_state_size),
        ).astype(self.param_dtype)
        self.A_log.value = spectrum if shard_fn is None else shard_fn(spectrum)

    def _maybe_rms_norm_params(self, time_step: Array, ssm_b: Array, ssm_c: Array) -> tuple[Array, Array, Array]:
        rms_eps = getattr(self, "rms_eps", None)
        if rms_eps is None:
            return time_step, ssm_b, ssm_c
        return tuple(rms_norm(x, eps=rms_eps, upcast=True) for x in (time_step, ssm_b, ssm_c))

    def forward(
        self,
        input_states: Array,
        cache_params: tp.Any = None,
        cache_position: Array | None = None,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
        cache_metadata: tp.Any = None,
    ) -> tuple[Array, tp.Any]:
        """Run the Mamba-1 selective scan over training, cached decode/prefill, or packed eSurge inputs."""
        del cache_position
        batch_size, seq_len, _ = input_states.shape
        dtype = input_states.dtype

        projected_states = jnp.swapaxes(checkpoint_name(self.in_proj(input_states), name="ssm_input_proj"), 2, 1)
        hidden_states, gate = jnp.split(projected_states, 2, axis=1)
        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        packed = _resolve_packed_metadata(cache_params, cache_metadata, batch_size)
        if packed is not None:
            from easydel.layers.compressed_window import grid_to_tokens
            from easydel.operations.kernels.ssm1 import packed_ssm1_fwd

            num_pool_slots, num_rows, distribution, num_valid_seqs, effective_qsl, row_slots, slot_ok, safe_slots = (
                packed
            )
            ssm_states = cache_params.recurrent_state
            conv_out_flat, updated_conv_states, token_index, token_valid = _run_packed_conv1d(
                self.ragged_conv_op,
                self.conv1d,
                hidden_states[0].swapaxes(0, 1),
                cache_params.conv_state,
                effective_qsl,
                row_slots,
                distribution,
                num_valid_seqs,
                d_conv=self.conv_kernel_size,
                activation=self.activation,
                act_fn=self.act,
                use_conv_bias=bool(getattr(self.conv1d, "use_bias", self.config.use_conv_bias)),
                output_dtype=dtype,
            )
            time_step_flat, b_flat, c_flat = jnp.split(
                checkpoint_name(self.x_proj(conv_out_flat), name="ssm_x_proj"),
                [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
                axis=-1,
            )
            time_step_flat, b_flat, c_flat = Mamba1Mixer._maybe_rms_norm_params(self, time_step_flat, b_flat, c_flat)
            dt_flat = jax.nn.softplus(
                checkpoint_name(self.dt_proj(time_step_flat), name="ssm_dt_proj").astype(jnp.float32)
            )

            token_slot_ok, scatter_rows, scatter_cols, to_grid = _build_packed_grid_mapping(
                effective_qsl, token_index, token_valid, num_rows, num_valid_seqs, seq_len
            )
            row_ssm_states = jnp.where(
                slot_ok[:, None, None], ssm_states[safe_slots], jnp.zeros((), dtype=ssm_states.dtype)
            ).astype(jnp.float32)
            y_grid, new_row_ssm_states = packed_ssm1_fwd(
                to_grid(conv_out_flat.astype(jnp.float32)),
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                to_grid(b_flat.astype(jnp.float32)),
                to_grid(c_flat.astype(jnp.float32)),
                self.D.value.astype(jnp.float32),
                to_grid(jnp.where(token_slot_ok[:, None], dt_flat, 0.0)),
                to_grid(token_slot_ok),
                row_ssm_states,
                use_associative_scan=bool(getattr(self.config, "use_associative_scan", True)),
            )
            token_outputs = jnp.where(
                token_slot_ok[:, None],
                grid_to_tokens(y_grid.swapaxes(0, 1), scatter_rows, scatter_cols, num_rows)
                * self.act(gate[0].swapaxes(0, 1).astype(jnp.float32)),
                0.0,
            )
            updated_ssm_states = _scatter_packed_ssm_states(
                ssm_states,
                new_row_ssm_states,
                effective_qsl,
                row_slots,
                slot_ok,
                num_rows=num_rows,
                num_valid_seqs=num_valid_seqs,
                num_pool_slots=num_pool_slots,
                ssm_state_dtype=ssm_states.dtype,
            )
            cache_view = cache_params.replace(conv_state=updated_conv_states, recurrent_state=updated_ssm_states)
            return _project_ssm_output(
                self.out_proj,
                token_outputs.reshape(1, seq_len, self.intermediate_size).astype(dtype),
                self.config.runtime_sharding_resolver,
            ), cache_view

        cache_view = cache_params
        ssm_state_float32 = bool(getattr(self, "ssm_state_float32", False))
        if cache_params is not None and cache_params.recurrent_state is not None:
            ssm_state = (
                cache_params.recurrent_state.astype(jnp.float32) if ssm_state_float32 else cache_params.recurrent_state
            )
        else:
            ssm_state = jnp.zeros(
                (batch_size, self.intermediate_size, self.ssm_state_size),
                dtype=jnp.float32 if ssm_state_float32 else dtype,
            )

        initial_conv_state = cache_params.conv_state if cache_params is not None else None
        if seq_len == 1 and segment_ids is None and initial_conv_state is not None:
            conv_state, _, cache_view = cache_params.concatenate_to_cache(conv_state=hidden_states[:, :, 0])
            kernel = jnp.swapaxes(self.conv1d.weight.value, 0, 2).astype(dtype)[:, 0, :]
            conv_out = jnp.sum(conv_state * kernel[None, :, :], axis=-1)
            if self.conv1d.use_bias:
                conv_out = conv_out + self.conv1d.bias.value.astype(dtype)[None, :]
            hidden_states = jnp.expand_dims(self.act(conv_out).astype(dtype), -1)
        else:
            hidden_states, new_conv_state = _unpacked_conv1d(
                self.conv1d,
                hidden_states,
                initial_conv_state,
                segment_ids,
                seq_len=seq_len,
                conv_kernel_size=getattr(self, "conv_kernel_size", self.conv1d.weight.shape[-1]),
                act_fn=self.act,
                dtype=dtype,
                use_conv_bias=self.conv1d.use_bias,
            )
            if cache_view is not None:
                cache_view = cache_view.replace(conv_state=new_conv_state)

        if attention_mask is not None:
            hidden_states = hidden_states * jnp.expand_dims(attention_mask, 1)

        time_step, ssm_b, ssm_c = jnp.split(
            checkpoint_name(self.x_proj(jnp.swapaxes(hidden_states, 2, 1)), name="ssm_x_proj"),
            [self.time_step_rank, self.time_step_rank + self.ssm_state_size],
            axis=-1,
        )
        time_step, ssm_b, ssm_c = Mamba1Mixer._maybe_rms_norm_params(self, time_step, ssm_b, ssm_c)
        discrete_time_step = jax.nn.softplus(checkpoint_name(self.dt_proj(time_step), name="ssm_dt_proj"))

        resolver = self.config.runtime_sharding_resolver
        hidden_states_t = apply_logical_sharding(
            jnp.swapaxes(hidden_states, 1, 2), dynamic_axes=common_types.HiddenStateSharding, partition_manager=resolver
        )
        ssm_kwargs: dict[str, tp.Any] = {
            "use_associative_scan": bool(getattr(self.config, "use_associative_scan", True))
        }
        if hasattr(self.config, "use_mambapy"):
            ssm_kwargs["use_mambapy"] = bool(self.config.use_mambapy)

        ssm_output = self.ssm_op(
            hidden_states=hidden_states_t,
            A=self.A_log.value,
            B=ssm_b,
            C=ssm_c,
            D=self.D.value,
            discrete_time_step=discrete_time_step,
            gate=jnp.swapaxes(gate, 1, 2),
            ssm_state=ssm_state,
            segment_ids=segment_ids,
            activation=self.activation,
            **ssm_kwargs,
        )
        if cache_view is not None:
            cache_view = cache_view.replace(
                recurrent_state=ssm_output.ssm_state.astype(dtype) if ssm_state_float32 else ssm_output.ssm_state
            )
        scan_output_t = apply_logical_sharding(
            ssm_output.attention_outputs, dynamic_axes=common_types.HiddenStateSharding, partition_manager=resolver
        )
        return _project_ssm_output(self.out_proj, scan_output_t, resolver), cache_view


class Mamba2Mixer(spx.Module):
    """Shared Mamba-2 (SSD) selective state-space mixer for ``mamba2``, ``falcon_h1``, and ``nemotron_h``."""

    esurge_recurrent_slot_contract: tp.ClassVar[str] = "slots"

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        hidden_size: int | None = None,
        num_heads: int | None = None,
        head_dim: int | None = None,
        intermediate_size: int | None = None,
        ssm_state_size: int | None = None,
        n_groups: int | None = None,
        conv_kernel_size: int | None = None,
        chunk_size: int | None = None,
        use_conv_bias: bool | None = None,
        use_bias: bool | None = None,
        out_proj_bias: bool | None = None,
        hidden_act: str | None = None,
        layer_norm_epsilon: float | None = None,
        use_gated_rmsnorm: bool = True,
        norm_before_gate: bool = False,
        norm_n_groups: int | None = None,
        norm_rms_norm: bool = True,
        norm_dtype: jnp.dtype | None = None,
        a_log_init: tp.Literal["s4d_real", "zeros"] = "s4d_real",
        time_step_min: float | None = None,
        time_step_max: float | None = None,
        time_step_floor: float | None = None,
        time_step_limit: tuple[float, float] | None = None,
        use_config_time_step_limit: bool = True,
        rescale_prenorm_residual: bool | None = None,
        ssm_in_multiplier: float = 1.0,
        ssm_multipliers: tp.Sequence[float] | None = None,
        rngs: spx.Rngs,
    ) -> None:
        from easydel.infra.utils import ACT2FN, ArrayParam
        from easydel.operations import OperationMetadata, OperationRegistry

        if a_log_init not in ("s4d_real", "zeros"):
            raise ValueError(f"a_log_init must be 's4d_real' or 'zeros', got {a_log_init!r}.")

        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.hidden_size = int(_cfg_get(config, hidden_size, "hidden_size"))
        self.num_heads = int(_cfg_get(config, num_heads, "num_heads", "mamba_n_heads", "mamba_num_heads", default=0))
        self.head_dim = int(_cfg_get(config, head_dim, "head_dim", "mamba_d_head", "mamba_head_dim", default=0))
        self.ssm_state_size = int(
            _cfg_get(config, ssm_state_size, "state_size", "mamba_d_state", "ssm_state_size", default=0)
        )
        self.n_groups = int(_cfg_get(config, n_groups, "n_groups", "mamba_n_groups", default=1))
        self.conv_kernel_size = int(_cfg_get(config, conv_kernel_size, "conv_kernel", "mamba_d_conv", default=4))
        self.chunk_size = int(_cfg_get(config, chunk_size, "chunk_size", "mamba_chunk_size", default=256))
        self.intermediate_size = int(self.num_heads * self.head_dim if intermediate_size is None else intermediate_size)

        if self.n_groups <= 0 or self.num_heads % self.n_groups != 0:
            raise ValueError(
                f"Expected num_heads ({self.num_heads}) to be divisible by positive n_groups ({self.n_groups})."
            )
        if self.intermediate_size != self.num_heads * self.head_dim:
            raise ValueError(
                f"Expected intermediate_size ({self.intermediate_size}) == num_heads * head_dim ({self.num_heads * self.head_dim})."
            )

        self.use_conv_bias = bool(_cfg_get(config, use_conv_bias, "use_conv_bias", "mamba_conv_bias", default=True))
        self.use_bias = bool(_cfg_get(config, use_bias, "use_bias", "mamba_proj_bias", default=False))
        resolved_out_bias = self.use_bias if out_proj_bias is None else bool(out_proj_bias)
        act_name = _cfg_get(config, hidden_act, "mamba_hidden_act", "hidden_act")
        self.activation = act_name
        self.act = ACT2FN[act_name]

        self.layer_norm_epsilon = float(
            _cfg_get(config, layer_norm_epsilon, "layer_norm_epsilon", "rms_norm_eps", default=1e-5)
        )
        self.use_gated_rmsnorm = bool(use_gated_rmsnorm)
        self.norm_before_gate = bool(norm_before_gate)
        self.a_log_init = a_log_init

        self.time_step_min = float(_cfg_get(config, time_step_min, "time_step_min", default=0.001))
        self.time_step_max = float(_cfg_get(config, time_step_max, "time_step_max", default=0.1))
        if not 0.0 < self.time_step_min <= self.time_step_max:
            raise ValueError(
                f"Expected 0 < time_step_min <= time_step_max, got ({self.time_step_min}, {self.time_step_max})."
            )
        self.time_step_floor: float | None = (
            getattr(config, "time_step_floor", None) if time_step_floor is None else float(time_step_floor)
        )
        resolved_limit = (
            time_step_limit
            if time_step_limit is not None
            else (getattr(config, "time_step_limit", None) if use_config_time_step_limit else None)
        )
        self.time_step_limit: tuple[float, float] | None = (
            None if resolved_limit is None else (float(resolved_limit[0]), float(resolved_limit[1]))
        )
        self.ssm_in_multiplier = float(ssm_in_multiplier)
        self.ssm_multipliers: tuple[float, ...] | None = (
            None if ssm_multipliers is None else tuple(float(v) for v in ssm_multipliers)
        )
        if self.ssm_multipliers is not None and len(self.ssm_multipliers) != 5:
            raise ValueError(f"ssm_multipliers must have length 5, got {len(self.ssm_multipliers)}.")

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = ChannelMajorConv1D(
            features=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            stride=1,
            padding=self.conv_kernel_size - 1,
            use_bias=self.use_conv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.in_proj = ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size + self.conv_dim + self.num_heads,
            use_bias=self.use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        replicated = sharding_for_layout(common_types.Replicated)
        self.dt_bias = ArrayParam.bound(
            shape=(self.num_heads,),
            dtype=param_dtype,
            init_method="zeros",
            key=None,
            value=self._initial_dt_bias(rngs.parameters),
            sharding=replicated,
        )
        if self.a_log_init == "s4d_real":
            self.A_log = ArrayParam.bound(
                shape=(self.num_heads,),
                dtype=param_dtype,
                init_method="zeros",
                key=None,
                value=self._initial_a_log(),
                sharding=replicated,
            )
        else:
            self.A_log = ArrayParam.bound(
                shape=(self.num_heads,), dtype=param_dtype, init_method="zeros", key=rngs.parameters, sharding=replicated
            )
        self.D = ArrayParam.bound(
            shape=(self.num_heads,), dtype=param_dtype, init_method="ones", key=rngs.parameters, sharding=replicated
        )

        if self.use_gated_rmsnorm:
            self.norm = RMSNormGated(
                self.intermediate_size,
                eps=self.layer_norm_epsilon,
                dtype=dtype if norm_dtype is None else norm_dtype,
                param_dtype=param_dtype,
                n_groups=self.n_groups if norm_n_groups is None else int(norm_n_groups),
                norm_before_gate=self.norm_before_gate,
                rms_norm=norm_rms_norm,
                rngs=rngs,
            )

        do_rescale = (
            bool(getattr(config, "rescale_prenorm_residual", False))
            if rescale_prenorm_residual is None
            else bool(rescale_prenorm_residual)
        )
        out_kw = {"kernel_init": rescaled_residual_init(config.num_hidden_layers)} if do_rescale else {}
        self.out_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            use_bias=resolved_out_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            **out_kw,
        )

        metadata = OperationMetadata(runtime_dtype=dtype, runtime_softmax_dtype=jnp.float32, base_config=config)
        self.ssm_op = OperationRegistry.create("ssm2", metadata)
        self.ragged_conv_op = OperationRegistry.create("ragged_causal_conv1d", metadata, requires_cache=False)

    def _initial_dt_bias(self, key: Array) -> Array:
        initial_dt = jnp.exp(
            jax.random.uniform(
                key,
                (self.num_heads,),
                dtype=jnp.float32,
                minval=jnp.log(self.time_step_min),
                maxval=jnp.log(self.time_step_max),
            )
        )
        if self.time_step_floor is not None:
            initial_dt = jnp.maximum(initial_dt, self.time_step_floor)
        return (initial_dt + jnp.log(-jnp.expm1(-initial_dt))).astype(self.param_dtype)

    def _initial_a_log(self) -> Array:
        return jnp.log(jnp.arange(1, self.num_heads + 1, dtype=jnp.float32)).astype(self.param_dtype)

    def resure(self, key: Array, shard_fn: tp.Callable[[Array], Array] | None = None) -> None:
        """Rematerialize ``dt_bias`` (and ``A_log`` for S4D-real init) after ``sequential_init``."""
        dt_bias = self._initial_dt_bias(key)
        self.dt_bias.value = dt_bias if shard_fn is None else shard_fn(dt_bias)
        if self.a_log_init == "s4d_real":
            a_log = self._initial_a_log()
            self.A_log.value = a_log if shard_fn is None else shard_fn(a_log)

    def _finish_output(self, y: Array, gate: Array, dtype: jnp.dtype) -> Array:
        scan_output = (
            self.norm(y, gate)
            if self.use_gated_rmsnorm and hasattr(self, "norm")
            else y * jax.nn.silu(gate.astype(jnp.float32))
        )
        resolver = self.config.runtime_sharding_resolver
        scan_output = apply_logical_sharding(
            scan_output, dynamic_axes=common_types.HiddenStateSharding, partition_manager=resolver
        )
        return _project_ssm_output(self.out_proj, scan_output.astype(dtype), resolver)

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo | None = None,
        cache_view: tp.Any = None,
        cache_metadata: tp.Any = None,
        *,
        attention_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, tp.Any]:
        """Run the Mamba-2 SSD mixer over training, cached decode/prefill, or packed eSurge inputs."""
        dtype = hidden_states.dtype
        batch_size, seq_len, _ = hidden_states.shape

        q_mask: Array | None = None
        if mask_info is not None:
            q_mask = tp.cast("Array | None", mask_info.q_attention_mask)
            if q_mask is not None and q_mask.shape[1] != seq_len:
                q_mask = q_mask[:, :seq_len]
            if segment_ids is None:
                segment_ids = packed_segment_ids_from_mask_info(mask_info, seq_len)
        elif attention_mask is not None and attention_mask.shape[:2] == (batch_size, seq_len) and seq_len > 1:
            q_mask = attention_mask

        hidden_states = apply_mask_to_padding_states(hidden_states, q_mask)
        if self.ssm_in_multiplier != 1.0:
            hidden_states = hidden_states * self.ssm_in_multiplier

        projected_states = checkpoint_name(self.in_proj(hidden_states), name="ssm_input_proj")
        if self.ssm_multipliers is not None:
            mup = compute_mamba2_mup_vector(
                intermediate_size=self.intermediate_size,
                n_groups=self.n_groups,
                ssm_state_size=self.ssm_state_size,
                num_heads=self.num_heads,
                ssm_multipliers=self.ssm_multipliers,
            ).astype(projected_states.dtype)
            projected_states = projected_states * mup

        extra = projected_states.shape[-1] - self.intermediate_size - self.conv_dim - self.num_heads
        if extra > 0:
            d_mlp = extra // 2
            _, _, gate, hidden_states_b_c, dt = jnp.split(
                projected_states,
                [
                    d_mlp,
                    2 * d_mlp,
                    2 * d_mlp + self.intermediate_size,
                    2 * d_mlp + self.intermediate_size + self.conv_dim,
                ],
                axis=-1,
            )
        else:
            gate, hidden_states_b_c, dt = jnp.split(
                projected_states, [self.intermediate_size, self.intermediate_size + self.conv_dim], axis=-1
            )

        if q_mask is not None:
            gate = apply_mask_to_padding_states(gate, q_mask)
            hidden_states_b_c = apply_mask_to_padding_states(hidden_states_b_c, q_mask)

        groups_state = self.n_groups * self.ssm_state_size
        packed = _resolve_packed_metadata(cache_view, cache_metadata, batch_size)
        if packed is not None:
            from easydel.layers.compressed_window import grid_to_tokens
            from easydel.operations.kernels.ssm2 import packed_ssm2_fwd

            num_pool_slots, num_rows, distribution, num_valid_seqs, effective_qsl, row_slots, slot_ok, safe_slots = (
                packed
            )
            ssm_states = cache_view.recurrent_state
            conv_out_flat, updated_conv_states, token_index, token_valid = _run_packed_conv1d(
                self.ragged_conv_op,
                self.conv1d,
                hidden_states_b_c[0],
                cache_view.conv_state,
                effective_qsl,
                row_slots,
                distribution,
                num_valid_seqs,
                d_conv=self.conv_kernel_size,
                activation=self.activation,
                act_fn=self.act,
                use_conv_bias=self.use_conv_bias,
                output_dtype=jnp.float32,
            )
            token_slot_ok, scatter_rows, scatter_cols, to_grid = _build_packed_grid_mapping(
                effective_qsl, token_index, token_valid, num_rows, num_valid_seqs, seq_len
            )
            x_flat = conv_out_flat[:, : self.intermediate_size].reshape(seq_len, self.num_heads, self.head_dim)
            b_flat = conv_out_flat[:, self.intermediate_size : self.intermediate_size + groups_state].reshape(
                seq_len, self.n_groups, self.ssm_state_size
            )
            c_flat = conv_out_flat[:, self.intermediate_size + groups_state :].reshape(
                seq_len, self.n_groups, self.ssm_state_size
            )
            dt_flat = jax.nn.softplus(dt[0].astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
            if self.time_step_limit is not None:
                dt_flat = jnp.clip(dt_flat, self.time_step_limit[0], self.time_step_limit[1])
            row_ssm_states = jnp.where(
                slot_ok[:, None, None, None], ssm_states[safe_slots], jnp.zeros((), dtype=ssm_states.dtype)
            ).astype(jnp.float32)
            y_grid, new_row_ssm_states = packed_ssm2_fwd(
                to_grid(x_flat),
                -jnp.exp(self.A_log.value.astype(jnp.float32)),
                to_grid(b_flat),
                to_grid(c_flat),
                self.D.value.astype(jnp.float32),
                to_grid(jnp.where(token_slot_ok[:, None], dt_flat, 0.0)),
                to_grid(token_slot_ok),
                row_ssm_states,
                self.n_groups,
            )
            token_outputs = jnp.where(
                token_slot_ok[:, None],
                grid_to_tokens(
                    y_grid.reshape(num_rows, seq_len, self.intermediate_size).swapaxes(0, 1),
                    scatter_rows,
                    scatter_cols,
                    num_rows,
                ),
                0.0,
            )
            updated_ssm_states = _scatter_packed_ssm_states(
                ssm_states,
                new_row_ssm_states,
                effective_qsl,
                row_slots,
                slot_ok,
                num_rows=num_rows,
                num_valid_seqs=num_valid_seqs,
                num_pool_slots=num_pool_slots,
                ssm_state_dtype=ssm_states.dtype,
            )
            updated_cache_view = cache_view.replace(conv_state=updated_conv_states, recurrent_state=updated_ssm_states)
            return self._finish_output(
                token_outputs.reshape(1, seq_len, self.intermediate_size), gate, dtype
            ), updated_cache_view

        updated_cache_view = cache_view
        initial_conv_state = cache_view.conv_state if cache_view is not None else None
        conv_out, new_conv_state = _unpacked_conv1d(
            self.conv1d,
            hidden_states_b_c,
            initial_conv_state,
            segment_ids,
            seq_len=seq_len,
            conv_kernel_size=self.conv_kernel_size,
            act_fn=self.act,
            dtype=dtype,
            use_conv_bias=self.use_conv_bias,
            input_is_bsc=True,
        )
        if updated_cache_view is not None:
            conv_target_dtype = initial_conv_state.dtype if initial_conv_state is not None else dtype
            updated_cache_view = updated_cache_view.replace(conv_state=new_conv_state.astype(conv_target_dtype))
        if q_mask is not None:
            conv_out = apply_mask_to_padding_states(conv_out, q_mask)

        x, ssm_b, ssm_c = jnp.split(conv_out, [self.intermediate_size, self.intermediate_size + groups_state], axis=-1)
        x = apply_logical_sharding(
            x.reshape(batch_size, seq_len, self.num_heads, self.head_dim).astype(jnp.float32),
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        ssm_b = ssm_b.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(jnp.float32)
        ssm_c = ssm_c.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).astype(jnp.float32)

        dt = jax.nn.softplus(dt.astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32))
        if self.time_step_limit is not None:
            dt = jnp.clip(dt, self.time_step_limit[0], self.time_step_limit[1])
        if q_mask is not None and seq_len > 1:
            dt = dt * q_mask[:, :, None].astype(dt.dtype)

        has_rec = cache_view is not None and cache_view.recurrent_state is not None
        ssm_state0 = cache_view.recurrent_state.astype(jnp.float32) if has_rec else None
        ssm_target_dtype = cache_view.recurrent_state.dtype if has_rec else dtype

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
        if updated_cache_view is not None:
            updated_cache_view = updated_cache_view.replace(
                recurrent_state=ssm_output.ssm_state.astype(ssm_target_dtype)
            )
        return self._finish_output(
            ssm_output.attention_outputs.reshape(batch_size, seq_len, self.intermediate_size), gate, dtype
        ), updated_cache_view
