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

"""Channel-major 1D convolution and SP-safe dilated depthwise causal convolutions."""

from __future__ import annotations

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax.common_types import Replicated

from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    exchange_sp_left_halo,
    resolve_sp_halo_context,
)
from easydel.infra.sharding import sharding_for_layout

__all__ = (
    "ChannelMajorConv1D",
    "dilated_depthwise_causal_conv",
    "dynamic_update_rows",
    "packed_depthwise_causal_conv",
)


def dynamic_update_rows(buffer: Array, values: Array, starts: Array, axis: int = 0) -> Array:
    """Update each batch row of ``buffer`` at its per-row offset ``starts`` along single-row ``axis``."""
    if buffer.shape[0] != values.shape[0]:
        raise ValueError(f"buffer/value batch mismatch: {buffer.shape[0]} != {values.shape[0]}")

    def update(row: Array, value: Array, start: Array) -> Array:
        indices = [0] * row.ndim
        indices[axis] = start
        return jax.lax.dynamic_update_slice(row, value, tuple(indices))

    return jax.vmap(update)(buffer, values, starts.astype(jnp.int32))


def dilated_depthwise_causal_conv(
    hidden_states: Array,
    kernel: Array,
    *,
    segment_ids: Array | None = None,
    dilation: int = 1,
    sp_axis: str = "sp",
) -> Array:
    """Length-preserving dilated depthwise causal conv with SP halo exchange and segment isolation."""
    seq_len, width, dilation = int(hidden_states.shape[1]), int(kernel.shape[0]), int(dilation)
    acc_dtype = jnp.promote_types(jnp.promote_types(hidden_states.dtype, kernel.dtype), jnp.float32)
    kernel_f32 = kernel[:, 0, :].astype(acc_dtype)
    max_lag = (width - 1) * dilation

    def _run_local(
        local_x: Array, w_local: Array, local_seg: Array | None, halo_x: Array | None, halo_seg: Array | None
    ) -> Array:
        local_len = int(local_x.shape[1])
        out = jnp.zeros(local_x.shape, acc_dtype)
        for kernel_idx in range(width):
            lag, w = dilation * (width - 1 - kernel_idx), w_local[kernel_idx]
            if lag == 0:
                term = (
                    jnp.where((local_seg >= 0)[..., None], local_x.astype(acc_dtype), 0.0)
                    if local_seg is not None
                    else local_x.astype(acc_dtype)
                )
            elif halo_x is not None:
                shifted = jnp.concatenate([halo_x[:, -lag:, :], local_x[:, : local_len - lag, :]], axis=1)
                if local_seg is not None and halo_seg is not None:
                    shifted_seg = jnp.concatenate([halo_seg[:, -lag:], local_seg[:, : local_len - lag]], axis=1)
                    term = jnp.where(
                        ((local_seg >= 0) & (shifted_seg == local_seg))[..., None], shifted.astype(acc_dtype), 0.0
                    )
                else:
                    term = shifted.astype(acc_dtype)
            elif lag < local_len:
                shifted = jnp.pad(local_x[:, : local_len - lag, :], ((0, 0), (lag, 0), (0, 0)))
                if local_seg is not None:
                    same_seg = jnp.pad(
                        (local_seg[:, : local_len - lag] == local_seg[:, lag:]) & (local_seg[:, lag:] >= 0),
                        ((0, 0), (lag, 0)),
                        constant_values=False,
                    )
                    term = jnp.where(same_seg[..., None], shifted.astype(acc_dtype), 0.0)
                else:
                    term = shifted.astype(acc_dtype)
            else:
                continue
            out = out + term * w
        return out

    extra = ((segment_ids, 1),) if segment_ids is not None else ()
    mesh_for_shmap, active_sp, sp_size, already_manual = resolve_sp_halo_context(
        hidden_states, seq_len, max_lag, seq_dim=1, sp_axis=sp_axis, extra_seq_arrays=extra
    )
    if active_sp is None:
        if hidden_states.dtype == acc_dtype and (segment_ids is not None or width <= 8):
            from easydel.operations import resolve_operation

            return resolve_operation("causal_conv1d", runtime_dtype=acc_dtype)(
                hidden_states, kernel_f32.T, segment_ids=segment_ids, dilation=dilation
            )
        return _run_local(hidden_states, kernel_f32, segment_ids, None, None)

    def _sp_body(local_x: Array, w_local: Array, local_seg: Array | None = None) -> Array:
        halo_x = exchange_sp_left_halo(
            local_x, halo_len=max_lag, sp_axis=active_sp, sp_size=sp_size, seq_dim=1, fill_value=0
        )
        halo_seg = (
            exchange_sp_left_halo(
                local_seg, halo_len=max_lag, sp_axis=active_sp, sp_size=sp_size, seq_dim=1, fill_value=-2
            )
            if local_seg is not None
            else None
        )
        return _run_local(local_x, w_local, local_seg, halo_x, halo_seg)

    if already_manual:
        return _sp_body(hidden_states, kernel_f32, segment_ids)

    x_spec = PartitionSpec(None, active_sp, None)
    args = (hidden_states, kernel_f32) + ((segment_ids,) if segment_ids is not None else ())
    in_specs = (x_spec, PartitionSpec()) + ((PartitionSpec(None, active_sp),) if segment_ids is not None else ())
    return jax.shard_map(
        _sp_body,
        mesh=mesh_for_shmap,
        in_specs=in_specs,
        out_specs=x_spec,
        axis_names=frozenset({active_sp}),
        check_vma=False,
    )(*args)


def packed_depthwise_causal_conv(
    hidden_states: Array,
    kernel: Array,
    segment_ids: Array,
    dilation: int,
    *,
    sp_axis: str = "sp",
) -> Array:
    """Depthwise causal convolution that never crosses packed document boundaries."""
    return dilated_depthwise_causal_conv(
        hidden_states, kernel, segment_ids=segment_ids, dilation=dilation, sp_axis=sp_axis
    )


class ChannelMajorConv1D(spx.Module):
    """1D convolution over ``(batch, channels, seq_len)`` inputs matching HF ``[kernel_size, 1, features]`` layout."""

    def __init__(
        self,
        features: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        use_bias: bool = True,
        num_spatial_dims: int = 1,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | lax.Precision | None = None,
        *,
        sequence_axis_name: str = "sp",
        rngs: spx.Rngs,
    ):
        from easydel.infra.utils import ArrayParam

        features, kernel_size = int(features), int(kernel_size)
        replicated = sharding_for_layout(Replicated)
        self.weight = ArrayParam.bound(
            shape=(kernel_size, 1, features),
            dtype=param_dtype,
            init_method="lecun_normal",
            key=rngs.parameters,
            sharding=replicated,
        )
        if use_bias:
            self.bias = ArrayParam.bound(
                shape=(features,),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                sharding=replicated,
            )
        self.features = features
        self.kernel_size = kernel_size
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.use_bias = bool(use_bias)
        self.num_spatial_dims = int(num_spatial_dims)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.sequence_axis_name = str(sequence_axis_name)

    def forward(self, x: Array) -> Array:
        """Convolve ``x`` ``(batch, channels, seq_len)`` and cast back to ``x.dtype``."""
        unbatched_rank = self.num_spatial_dims + 2
        if x.ndim != unbatched_rank:
            raise ValueError(f"Input to `Conv` needs to have rank {unbatched_rank}, but input has shape {x.shape}.")
        org_x_dtype = x.dtype
        is_causal_depthwise = (
            self.num_spatial_dims == 1
            and self.groups == self.features
            and self.stride == 1
            and self.dilation == 1
            and self.padding == self.kernel_size - 1
            and int(x.shape[1]) == self.features
        )
        if is_causal_depthwise:
            _, sp_axis, _, _ = resolve_sp_halo_context(
                x, int(x.shape[2]), self.kernel_size - 1, seq_dim=2, sp_axis=self.sequence_axis_name
            )
            if sp_axis is not None:
                return causal_depthwise_conv1d_sp(
                    x,
                    self.weight.value,
                    seq_dim=2,
                    bias=self.bias.value if self.use_bias else None,
                    compute_dtype=self.dtype,
                    accum_dtype=jnp.promote_types(self.dtype, jnp.float32),
                    output_dtype=org_x_dtype,
                    sp_axis=self.sequence_axis_name,
                )
            from easydel.operations import resolve_operation

            out_btd = resolve_operation("causal_conv1d", runtime_dtype=self.dtype)(
                x.astype(self.dtype).transpose(0, 2, 1),
                self.weight.value[:, 0, :].T.astype(self.dtype),
                bias=self.bias.value.astype(self.dtype) if self.use_bias else None,
                dilation=self.dilation,
                precision=self.precision,
            )
            return out_btd.transpose(0, 2, 1).astype(org_x_dtype)

        x = lax.conv_general_dilated(
            lhs=x.astype(self.dtype),
            rhs=jnp.asarray(jnp.swapaxes(self.weight.value, 0, 2), dtype=self.dtype),
            window_strides=(self.stride,),
            padding=((self.padding, self.padding),),
            rhs_dilation=(self.dilation,),
            feature_group_count=self.groups,
            precision=self.precision,
        )
        if self.use_bias:
            x = x + jnp.asarray(self.bias.value.reshape(1, -1, 1), dtype=self.dtype)
        return x.astype(org_x_dtype)
