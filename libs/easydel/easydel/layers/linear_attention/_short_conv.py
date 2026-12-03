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

"""Residual short causal convolutions (static depthwise and dynamic per-head taps).

Provides reusable float32 short causal convolution modules with variance-scaled
residual connections, packed-sequence segment isolation, sequence-parallel
``lax.ppermute`` boundary halo exchange, and rolling cache-state updates
compatible with :class:`~easydel.caching.ConvKVCacheView`:

- :class:`ResidualShortConvolution`: static float32 depthwise causal 1-D
  convolution returning ``(conv(x) + x) / sqrt(K + 1)``.
- :class:`DynamicResidualShortConvolution`: combines static per-channel taps
  with input-conditioned per-head dynamic taps returning
  ``(conv(x) + x) / sqrt(2 * K + 1)``.
"""

from __future__ import annotations

import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import nn

from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    exchange_sp_left_halo,
    resolve_sp_halo_context,
)

from ..linears import ColumnParallelLinear

if tp.TYPE_CHECKING:
    from easydel.caching import ConvKVCacheView

__all__ = (
    "DynamicResidualShortConvolution",
    "ResidualShortConvolution",
)


def _apply_conv_mask(hidden_states_fp32: Array, conv_mask: Array | None) -> Array:
    """Zero out padded token positions prior to causal convolution."""
    if conv_mask is None:
        return hidden_states_fp32
    return hidden_states_fp32 * conv_mask[:, :, None].astype(hidden_states_fp32.dtype)


def _lagged_slice(
    local_x: Array,
    local_seq_idx: Array | None,
    *,
    lag: int,
    halo_x: Array | None = None,
    halo_seq: Array | None = None,
) -> Array:
    """Shift ``local_x`` causally by ``lag`` steps while preserving exact sequence length."""
    seq_len = int(local_x.shape[1])
    if halo_x is not None:
        shifted = jnp.concatenate([halo_x[:, -lag:, :], local_x[:, : seq_len - lag, :]], axis=1)
        if local_seq_idx is not None and halo_seq is not None:
            shifted_seq = jnp.concatenate([halo_seq[:, -lag:], local_seq_idx[:, : seq_len - lag]], axis=1)
            shifted = jnp.where((shifted_seq == local_seq_idx)[:, :, None], shifted, 0.0)
        return shifted

    shifted = jnp.pad(local_x[:, : seq_len - lag, :], ((0, 0), (lag, 0), (0, 0)))
    if local_seq_idx is not None:
        same_seg = jnp.pad(
            local_seq_idx[:, : seq_len - lag] == local_seq_idx[:, lag:],
            ((0, 0), (lag, 0)),
            constant_values=False,
        )
        shifted = jnp.where(same_seg[:, :, None], shifted, 0.0)
    return shifted


def _dynamic_causal_conv(
    local_x: Array,
    local_dyn: Array,
    static_w: Array,
    local_seq_idx: Array | None,
    *,
    num_heads: int,
    head_dim: int,
    sp_axis: str | None = None,
    sp_size: int = 1,
) -> Array:
    """Length-preserving 4-D dynamic + static causal conv without 5-D window/weight stacks."""
    batch_size, seq_len, hidden_size = local_x.shape
    k = int(static_w.shape[0])
    acc = local_x.reshape(batch_size, seq_len, num_heads, head_dim) * (static_w[0] + local_dyn[:, :, :, 0:1])
    if k <= 1:
        return acc.reshape(batch_size, seq_len, hidden_size)

    if sp_axis is not None:
        halo_x = exchange_sp_left_halo(
            local_x,
            halo_len=k - 1,
            sp_axis=sp_axis,
            sp_size=sp_size,
            seq_dim=1,
            fill_value=0,
        )
        halo_seq = (
            exchange_sp_left_halo(
                local_seq_idx,
                halo_len=k - 1,
                sp_axis=sp_axis,
                sp_size=sp_size,
                seq_dim=1,
                fill_value=-2,
            )
            if local_seq_idx is not None
            else None
        )
        for lag in range(1, k):
            shifted = _lagged_slice(local_x, local_seq_idx, lag=lag, halo_x=halo_x, halo_seq=halo_seq)
            shifted_4d = shifted.reshape(batch_size, seq_len, num_heads, head_dim)
            acc = acc + shifted_4d * (static_w[lag] + local_dyn[:, :, :, lag : lag + 1])
        return acc.reshape(batch_size, seq_len, hidden_size)

    for lag in range(1, min(k, int(seq_len))):
        shifted = _lagged_slice(local_x, local_seq_idx, lag=lag)
        shifted_4d = shifted.reshape(batch_size, seq_len, num_heads, head_dim)
        acc = acc + shifted_4d * (static_w[lag] + local_dyn[:, :, :, lag : lag + 1])
    return acc.reshape(batch_size, seq_len, hidden_size)


class ResidualShortConvolution(spx.Module):
    """Static float32 depthwise causal short convolution with scaled residual ``(conv + x) / sqrt(K + 1)``."""

    def __init__(
        self,
        hidden_size: int,
        conv_kernel_size: int,
        layer_idx: int,
        conv_idx: int,
        *,
        sequence_axis_name: str = "sp",
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the static depthwise short convolution.

        Args:
            hidden_size: Channel count (one depthwise filter per channel).
            conv_kernel_size: Causal kernel width ``K``.
            layer_idx: Owning decoder layer index.
            conv_idx: Index of this convolution's buffer inside ``cache_view.conv_states``.
            sequence_axis_name: Sequence-parallel mesh axis name used for boundary halo
                exchange when ``sp > 1``.
            rngs: Random number generator container.
        """
        self.hidden_size = int(hidden_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.layer_idx = int(layer_idx)
        self.conv_idx = int(conv_idx)
        self.sequence_axis_name = str(sequence_axis_name)
        self._out_scale = 1.0 / math.sqrt(self.conv_kernel_size + 1)
        # Depthwise causal Conv1d stored in float32; weight layout is (K, 1, C).
        self.conv1d = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.hidden_size,
            padding="VALID",
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len dim"],
        dynamic_input: Array | None = None,
        cache_view: ConvKVCacheView | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
    ) -> tuple[Array, ConvKVCacheView | None]:
        """Run the causal short convolution and optionally update ``cache_view``."""
        del dynamic_input
        input_dtype = hidden_states.dtype
        x = hidden_states.astype(jnp.float32)
        residual = x
        masked_x = _apply_conv_mask(x, conv_mask)

        if cache_view is not None:
            context, cache_view = cache_view.update_conv_state(self.conv_idx, masked_x)
            conv_out = self.conv1d(context)
        else:
            conv_out = causal_depthwise_conv1d_sp(
                masked_x,
                self.conv1d.weight.value,
                seq_dim=1,
                segment_ids=seq_idx,
                compute_dtype=jnp.float32,
                accum_dtype=jnp.float32,
                output_dtype=jnp.float32,
                sp_axis=self.sequence_axis_name,
            )

        out = (conv_out + residual) * self._out_scale
        return out.astype(input_dtype), cache_view


class DynamicResidualShortConvolution(spx.Module):
    """Short causal convolution with static per-channel taps plus dynamic per-head taps.

    Tap index ``0`` weights the current token (backward distance ``lag``). The
    output includes a variance-normalized residual ``(conv + x) / sqrt(2K + 1)``.
    """

    def __init__(
        self,
        hidden_size: int,
        input_size: int,
        num_heads: int,
        conv_kernel_size: int,
        layer_idx: int,
        conv_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        initializer_range: float = 0.02,
        *,
        sequence_axis_name: str = "sp",
        rngs: spx.Rngs,
    ) -> None:
        """Initialize the dynamic + static short convolution.

        Args:
            hidden_size: Total feature width ``num_heads * head_dim`` being convolved.
            input_size: Width of ``dynamic_input`` conditioning the per-head taps.
            num_heads: Number of heads sharing dynamic taps.
            conv_kernel_size: Causal kernel width ``K``.
            layer_idx: Owning decoder layer index.
            conv_idx: Index of this convolution's buffer inside ``cache_view.conv_states``.
            dtype: Activation dtype for ``weight_proj``.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision for ``weight_proj``.
            initializer_range: Standard deviation for ``weight_proj`` init.
            sequence_axis_name: Sequence-parallel mesh axis name used for boundary halo
                exchange when ``sp > 1``.
            rngs: Random number generator container.
        """
        from easydel.infra.utils import ArrayParam

        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel_size = int(conv_kernel_size)
        self.layer_idx = int(layer_idx)
        self.conv_idx = int(conv_idx)
        self.sequence_axis_name = str(sequence_axis_name)
        self._out_scale = 1.0 / math.sqrt(2 * self.conv_kernel_size + 1)

        self.static_weight = ArrayParam.bound(
            shape=(self.conv_kernel_size, self.hidden_size),
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.param,
        )
        self.weight_proj = ColumnParallelLinear(
            input_size,
            self.num_heads * self.conv_kernel_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(initializer_range),
            precision=precision,
            rngs=rngs,
        )

    @property
    def reform_param(self) -> dict[str, tp.Any]:
        """Protect 2-D ``static_weight`` from generic linear-weight transposition on load/export."""
        return {
            "static_weight$": {
                "splits": [{"name": "static_weight", "spliter": lambda x: x}],
                "inverse_spliter": lambda x: x,
            }
        }

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len dim"],
        dynamic_input: Float[Array, "batch seq_len input_dim"],
        cache_view: ConvKVCacheView | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
    ) -> tuple[Array, ConvKVCacheView | None]:
        """Run the dynamic + static causal short convolution and optionally update ``cache_view``."""
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        k = self.conv_kernel_size

        dynamic_weights = self.weight_proj(dynamic_input).astype(jnp.float32)
        dynamic_weights = dynamic_weights.reshape(batch_size, seq_len, self.num_heads, k)
        static_w = self.static_weight.value.astype(jnp.float32).reshape(k, self.num_heads, self.head_dim)

        x = hidden_states.astype(jnp.float32)
        residual = x
        masked_x = _apply_conv_mask(x, conv_mask)

        if cache_view is not None:
            context, cache_view = cache_view.update_conv_state(self.conv_idx, masked_x)
            # Accumulate across lags in 4-D (no 5-D [B, L, Hkv, Dh, K] windows/weights buffers).
            acc = context[:, k - 1 : k - 1 + seq_len, :].reshape(batch_size, seq_len, self.num_heads, self.head_dim) * (
                static_w[0] + dynamic_weights[:, :, :, 0:1]
            )
            for lag in range(1, k):
                start = (k - 1) - lag
                shifted = context[:, start : start + seq_len, :].reshape(
                    batch_size, seq_len, self.num_heads, self.head_dim
                )
                acc = acc + shifted * (static_w[lag] + dynamic_weights[:, :, :, lag : lag + 1])
            conv_out = acc.reshape(batch_size, seq_len, hidden_size)
        else:
            mesh, sp_axis, sp_size, already_manual = resolve_sp_halo_context(
                masked_x,
                int(seq_len),
                k - 1,
                seq_dim=1,
                sp_axis=self.sequence_axis_name,
                extra_seq_arrays=(dynamic_weights, seq_idx),
            )
            num_heads = self.num_heads
            head_dim = self.head_dim
            if sp_axis is None:
                conv_out = _dynamic_causal_conv(
                    masked_x,
                    dynamic_weights,
                    static_w,
                    seq_idx,
                    num_heads=num_heads,
                    head_dim=head_dim,
                )
            elif already_manual:
                conv_out = _dynamic_causal_conv(
                    masked_x,
                    dynamic_weights,
                    static_w,
                    seq_idx,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    sp_axis=sp_axis,
                    sp_size=sp_size,
                )
            elif seq_idx is None:

                def _sp_dyn_no_seq(local_x: Array, local_dyn: Array, local_static_w: Array) -> Array:
                    return _dynamic_causal_conv(
                        local_x,
                        local_dyn,
                        local_static_w,
                        None,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        sp_axis=sp_axis,
                        sp_size=sp_size,
                    )

                conv_out = jax.shard_map(
                    _sp_dyn_no_seq,
                    mesh=mesh,
                    in_specs=(
                        PartitionSpec(None, sp_axis, None),
                        PartitionSpec(None, sp_axis, None, None),
                        PartitionSpec(),
                    ),
                    out_specs=PartitionSpec(None, sp_axis, None),
                    axis_names=frozenset({sp_axis}),
                    check_vma=False,
                )(masked_x, dynamic_weights, static_w)
            else:

                def _sp_dyn_with_seq(
                    local_x: Array,
                    local_dyn: Array,
                    local_static_w: Array,
                    local_seq: Array,
                ) -> Array:
                    return _dynamic_causal_conv(
                        local_x,
                        local_dyn,
                        local_static_w,
                        local_seq,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        sp_axis=sp_axis,
                        sp_size=sp_size,
                    )

                conv_out = jax.shard_map(
                    _sp_dyn_with_seq,
                    mesh=mesh,
                    in_specs=(
                        PartitionSpec(None, sp_axis, None),
                        PartitionSpec(None, sp_axis, None, None),
                        PartitionSpec(),
                        PartitionSpec(None, sp_axis),
                    ),
                    out_specs=PartitionSpec(None, sp_axis, None),
                    axis_names=frozenset({sp_axis}),
                    check_vma=False,
                )(masked_x, dynamic_weights, static_w, seq_idx)

        out = (conv_out + residual) * self._out_scale
        return out.astype(input_dtype), cache_view
