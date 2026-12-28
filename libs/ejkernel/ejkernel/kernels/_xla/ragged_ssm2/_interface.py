# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""XLA registry entry for packed/ragged Mamba-2 (SSM-2) inference."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import ragged_ssm2 as _ragged_ssm2_xla


@kernel_registry.register("ragged_ssm2", Platform.XLA, Backend.ANY)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_ssm2(
    conv_in: Float[Array, "num_tokens conv_dim"] | None,
    dt_raw: Float[Array, "num_tokens num_heads"] | None,
    gate: Float[Array, "num_tokens intermediate_size"] | None,
    conv_state: Float[Array, "num_slots conv_dim d_conv_state"],
    ssm_state: Float[Array, "num_slots num_heads head_dim ssm_state_size"],
    conv_weight: Float[Array, "conv_dim d_conv_kernel"] | Float[Array, "d_conv_kernel conv_dim"],
    conv_bias: Float[Array, "conv_dim"] | None,
    A_log: Float[Array, "num_heads"],
    D: Float[Array, "num_heads"],
    dt_bias: Float[Array, "num_heads"] | None,
    norm_weight: Float[Array, "intermediate_size"] | None,
    query_start_loc: Int[Array, "num_requests_plus_1"],
    state_indices: Int[Array, "num_requests"],
    distribution: Int[Array, "three"],
    *,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int = 4,
    time_step_limit: tuple[float, float] | None = None,
    norm_eps: float = 1e-5,
    norm_n_groups: int | None = None,
    norm_before_gate: bool = False,
    is_decode: bool = False,
    chunk_size: int = 64,
    projected_in_proj: Float[Array, "num_tokens proj_dim"] | None = None,
    proj_offsets: tuple[int, int, int] | None = None,
) -> tuple[
    Float[Array, "num_tokens intermediate_size"],
    Float[Array, "num_slots conv_dim d_conv_state"],
    Float[Array, "num_slots num_heads head_dim ssm_state_size"],
]:
    """Run packed/ragged Mamba-2 (SSM-2) inference on the XLA reference backend.

    Args:
        conv_in: Packed pre-conv ``[x | B | C]`` stream, shape
            ``(num_tokens, conv_dim)`` where
            ``conv_dim = num_heads * head_dim + 2 * n_groups * ssm_state_size``,
            or ``None`` when ``projected_in_proj`` supplies it directly.
        dt_raw: Raw pre-softplus time step inputs, shape ``(num_tokens, num_heads)``,
            or ``None`` when ``projected_in_proj`` supplies it directly.
        gate: Optional output gate tensor ``(num_tokens, intermediate_size)``.
        conv_state: Per-slot rolling convolution state pool, shape
            ``(num_slots, conv_dim, d_conv)``.
        ssm_state: Per-slot SSM recurrent state pool, shape
            ``(num_slots, num_heads, head_dim, ssm_state_size)``.
        conv_weight: Depthwise convolution weights, shape ``(conv_dim, d_conv)``
            or coalesced ``(d_conv, conv_dim)``.
        conv_bias: Optional depthwise convolution bias, shape ``(conv_dim,)``.
        A_log: Per-head log-space decay parameter ``(num_heads,)``; effective
            decay rate is ``A_real = -exp(A_log)``.
        D: Per-head skip connection weight, shape ``(num_heads,)``.
        dt_bias: Optional per-head bias added to ``dt_raw`` before softplus,
            shape ``(num_heads,)``.
        norm_weight: Optional grouped ``RMSNormGated`` scale weight, shape
            ``(intermediate_size,)``. When ``None``, applies ``y * silu(gate)``
            if ``gate`` is provided or returns ``y`` unnormalized.
        query_start_loc: Cumulative CSR token offsets, shape ``(num_requests + 1,)``.
        state_indices: Request-to-slot mapping, shape ``(num_requests,)``.
        distribution: ``(decode_end, prefill_end, mixed_end)`` int32 triple;
            ``distribution[2]`` gives the count of valid requests.
        n_groups: Number of ``B``/``C`` groups (must divide ``num_heads``).
        head_dim: Per-head channel width ``P``.
        ssm_state_size: SSM state dimension ``N``.
        d_conv: Convolution window width (default ``4``).
        time_step_limit: Optional ``(min_dt, max_dt)`` clip applied to ``dt``.
        norm_eps: Epsilon for grouped ``RMSNormGated`` (default ``1e-5``).
        norm_n_groups: Number of norm groups (defaults to ``n_groups`` when ``None``).
        norm_before_gate: If ``True``, apply RMSNorm before multiplying by
            ``silu(gate)``; if ``False`` (default), gate before normalizing.
        is_decode: If ``True``, caller guarantees at most 1 token per active
            request and enables the single-step decode fast path.
        chunk_size: Execution chunk size hint for chunked backends (default ``64``).
        projected_in_proj: Optional packed ``in_proj`` output
            ``(num_tokens, proj_dim)`` sliced via ``proj_offsets``.
        proj_offsets: Optional ``(gate_offset, conv_offset, dt_offset)`` column
            offsets into ``projected_in_proj`` (``gate_offset < 0`` disables
            gating).

    Returns:
        Tuple ``(output, updated_conv_state, updated_ssm_state)``.
    """
    return _ragged_ssm2_xla(
        conv_in,
        dt_raw,
        gate,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=d_conv,
        time_step_limit=time_step_limit,
        norm_eps=norm_eps,
        norm_n_groups=norm_n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=is_decode,
        chunk_size=chunk_size,
        projected_in_proj=projected_in_proj,
        proj_offsets=proj_offsets,
    )


__all__ = ("ragged_ssm2",)
