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
    """Update each batch row of ``buffer`` at its own dynamic offset.

    ``axis`` is relative to a single row (the leading batch axis is mapped by
    :func:`jax.vmap`). Keeping this operation shared prevents continuous-batching
    cache writes from accidentally reusing row zero's offset.

    Args:
        buffer: Target buffer ``[batch, ...]`` to update.
        values: Slice values ``[batch, ...]`` with the same leading batch size.
        starts: Per-row starting index ``[batch]`` along ``axis`` (within each row).
        axis: Zero-based axis index within a single row along which to slice-update.
            Defaults to ``0``.

    Returns:
        Updated copy of ``buffer`` with each row updated at its respective offset.

    Raises:
        ValueError: If ``buffer`` and ``values`` disagree on the leading batch dimension.
    """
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
    """Length-preserving dilated depthwise causal conv with SP halo & segment isolation.

    Keeps ``hidden_states`` in its native activation dtype until per-tap fp32
    accumulation (avoiding an upfront ``[B, C, L]`` fp32 copy and avoiding
    ``L + state_len`` sequence-breaking pads). Under active sequence parallelism
    (``sp > 1``), exchanges only the trailing ``(K - 1) * dilation`` boundary
    tokens via 1-hop ``lax.ppermute``.

    Args:
        hidden_states: Input activations of shape ``[batch, seq_len, channels]``.
        kernel: Depthwise convolution kernel of shape ``[kernel_size, 1, channels]``.
        segment_ids: Optional packed-document segment IDs ``[batch, seq_len]``
            (negative entries mark padding; taps never cross segment boundaries).
        dilation: Kernel dilation factor. Defaults to ``1``.
        sp_axis: Sequence-parallel mesh axis name for halo exchange. Defaults to ``"sp"``.

    Returns:
        Convolved activations of shape ``[batch, seq_len, channels]`` accumulated
        in ``jnp.promote_types(jnp.promote_types(hidden_states.dtype, kernel.dtype), jnp.float32)``.
    """
    seq_len = int(hidden_states.shape[1])
    width = int(kernel.shape[0])
    dilation = int(dilation)
    acc_dtype = jnp.promote_types(jnp.promote_types(hidden_states.dtype, kernel.dtype), jnp.float32)
    kernel_f32 = kernel[:, 0, :].astype(acc_dtype)
    max_lag = (width - 1) * dilation

    def _run_local(
        local_x: Array,
        w_local: Array,
        local_seg: Array | None,
        halo_x: Array | None,
        halo_seg: Array | None,
    ) -> Array:
        local_len = int(local_x.shape[1])
        out = jnp.zeros(local_x.shape, acc_dtype)
        for kernel_idx in range(width):
            lag = dilation * (width - 1 - kernel_idx)
            w = w_local[kernel_idx]
            if lag == 0:
                if local_seg is not None:
                    term = jnp.where((local_seg >= 0)[..., None], local_x.astype(acc_dtype), 0.0)
                else:
                    term = local_x.astype(acc_dtype)
                out = out + term * w
            elif halo_x is not None:
                shifted = jnp.concatenate([halo_x[:, -lag:, :], local_x[:, : local_len - lag, :]], axis=1)
                if local_seg is not None and halo_seg is not None:
                    shifted_seg = jnp.concatenate([halo_seg[:, -lag:], local_seg[:, : local_len - lag]], axis=1)
                    valid = (local_seg >= 0) & (shifted_seg == local_seg)
                    term = jnp.where(valid[..., None], shifted.astype(acc_dtype), 0.0)
                else:
                    term = shifted.astype(acc_dtype)
                out = out + term * w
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
                out = out + term * w
        return out

    extra = ((segment_ids, 1),) if segment_ids is not None else ()
    mesh_for_shmap, active_sp, sp_size, already_manual = resolve_sp_halo_context(
        hidden_states,
        seq_len,
        max_lag,
        seq_dim=1,
        sp_axis=sp_axis,
        extra_seq_arrays=extra,
    )
    if active_sp is None:
        if hidden_states.dtype == acc_dtype and (segment_ids is not None or width <= 8):
            from easydel.operations import resolve_operation

            conv_op = resolve_operation("causal_conv1d", runtime_dtype=acc_dtype)
            return conv_op(
                hidden_states,
                kernel_f32.T,
                segment_ids=segment_ids,
                dilation=dilation,
            )
        return _run_local(hidden_states, kernel_f32, segment_ids, None, None)

    def _sp_body(local_x: Array, w_local: Array, local_seg: Array | None) -> Array:
        halo_x = exchange_sp_left_halo(
            local_x,
            halo_len=max_lag,
            sp_axis=active_sp,
            sp_size=sp_size,
            seq_dim=1,
            fill_value=0,
        )
        halo_seg = (
            exchange_sp_left_halo(
                local_seg,
                halo_len=max_lag,
                sp_axis=active_sp,
                sp_size=sp_size,
                seq_dim=1,
                fill_value=-2,
            )
            if local_seg is not None
            else None
        )
        return _run_local(local_x, w_local, local_seg, halo_x, halo_seg)

    if already_manual:
        return _sp_body(hidden_states, kernel_f32, segment_ids)

    x_spec = PartitionSpec(None, active_sp, None)
    w_spec = PartitionSpec()
    if segment_ids is not None:
        seg_spec = PartitionSpec(None, active_sp)
        return jax.shard_map(
            _sp_body,
            mesh=mesh_for_shmap,
            in_specs=(x_spec, w_spec, seg_spec),
            out_specs=x_spec,
            axis_names=frozenset({active_sp}),
            check_vma=False,
        )(hidden_states, kernel_f32, segment_ids)
    return jax.shard_map(
        lambda lx, lw: _sp_body(lx, lw, None),
        mesh=mesh_for_shmap,
        in_specs=(x_spec, w_spec),
        out_specs=x_spec,
        axis_names=frozenset({active_sp}),
        check_vma=False,
    )(hidden_states, kernel_f32)


def packed_depthwise_causal_conv(
    hidden_states: Array,
    kernel: Array,
    segment_ids: Array,
    dilation: int,
    *,
    sp_axis: str = "sp",
) -> Array:
    """Depthwise causal convolution that never crosses packed document boundaries.

    Args:
        hidden_states: Input activations of shape ``[batch, seq_len, channels]``.
        kernel: Depthwise convolution kernel of shape ``[kernel_size, 1, channels]``.
        segment_ids: Packed-document segment IDs ``[batch, seq_len]``.
        dilation: Kernel dilation factor.
        sp_axis: Sequence-parallel mesh axis name for halo exchange. Defaults to ``"sp"``.

    Returns:
        Convolved activations of shape ``[batch, seq_len, channels]``.
    """
    return dilated_depthwise_causal_conv(
        hidden_states,
        kernel,
        segment_ids=segment_ids,
        dilation=dilation,
        sp_axis=sp_axis,
    )


class ChannelMajorConv1D(spx.Module):
    """1D convolution over ``(batch, channels, seq_len)`` inputs (Mamba / Mamba2 / FalconMamba / FalconH1 / Nemotron-H).

    Parameter layout matches HuggingFace after conversion: ``weight`` is ``[kernel_size, 1, features]`` (transposed
    to the ``OIW`` conv kernel at apply time) and ``bias`` is ``[features]``. When configured as a causal depthwise
    convolution (``groups == features``, ``stride == 1``, ``dilation == 1``, ``padding == kernel_size - 1``), output
    length is preserved at ``seq_len`` (no ``L + kernel_size - 1`` right-padding) and active sequence parallelism
    (``sp > 1``) exchanges only ``kernel_size - 1`` boundary tokens via ``lax.ppermute``.

    Attributes:
        weight: Kernel ``[kernel_size, 1, features]``.
        bias: Optional per-channel bias ``[features]``.
    """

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
        """Initialize the convolution.

        Args:
            features: Number of output channels.
            kernel_size: Kernel width.
            stride: Convolution stride.
            padding: Zero padding width (for causal depthwise ``padding == kernel_size - 1``,
                left-only causal padding preserves exact length ``seq_len``).
            dilation: Kernel dilation.
            groups: Feature groups (``features`` for depthwise).
            use_bias: Whether to add a learnable per-channel bias.
            num_spatial_dims: Spatial dimensions (always 1).
            dtype: Compute dtype.
            param_dtype: Parameter storage dtype.
            precision: Convolution precision.
            sequence_axis_name: Sequence-parallel mesh axis name for boundary halo exchange.
            rngs: Random number generators.
        """
        # Imported lazily: ``easydel.infra.utils`` imports ``easydel.layers``.
        from easydel.infra.utils import ArrayParam

        features = int(features)
        kernel_size = int(kernel_size)
        replicated_sharding = sharding_for_layout(Replicated)
        self.weight = ArrayParam.bound(
            shape=(kernel_size, 1, features),
            dtype=param_dtype,
            init_method="lecun_normal",
            key=rngs.parameters,
            sharding=replicated_sharding,
        )
        if use_bias:
            self.bias = ArrayParam.bound(
                shape=(features,),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
                sharding=replicated_sharding,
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
        """Convolve ``x`` ``(batch, channels, seq_len)``; the result is cast back to ``x.dtype``.

        Raises:
            ValueError: If ``x`` does not have rank ``num_spatial_dims + 2``.
        """
        unbatched_rank = self.num_spatial_dims + 2
        if x.ndim != unbatched_rank:
            raise ValueError(
                f"Input to `Conv` needs to have rank {unbatched_rank}, but input has shape {x.shape}.",
            )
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
                x,
                int(x.shape[2]),
                self.kernel_size - 1,
                seq_dim=2,
                sp_axis=self.sequence_axis_name,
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

            conv_op = resolve_operation("causal_conv1d", runtime_dtype=self.dtype)
            out_btd = conv_op(
                x.astype(self.dtype).transpose(0, 2, 1),
                self.weight.value[:, 0, :].T.astype(self.dtype),
                bias=self.bias.value.astype(self.dtype) if self.use_bias else None,
                dilation=self.dilation,
                precision=self.precision,
            )
            return out_btd.transpose(0, 2, 1).astype(org_x_dtype)

        conv_padding = ((self.padding, 0),) if is_causal_depthwise else ((self.padding, self.padding),)
        x = lax.conv_general_dilated(
            lhs=x.astype(self.dtype),
            rhs=jnp.asarray(jnp.swapaxes(self.weight.value, 0, 2), dtype=self.dtype),
            window_strides=(self.stride,),
            padding=conv_padding,
            rhs_dilation=(self.dilation,),
            feature_group_count=self.groups,
            precision=self.precision,
        )
        if self.use_bias:
            x = x + jnp.asarray(self.bias.value.reshape(1, -1, 1), dtype=self.dtype)
        return x.astype(org_x_dtype)
