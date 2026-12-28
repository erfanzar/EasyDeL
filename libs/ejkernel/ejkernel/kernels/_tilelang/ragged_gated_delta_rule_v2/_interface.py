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

"""Public TileLang GPU interface and registry entry for ragged GDN v2.

Registers :func:`ragged_gated_delta_rule_v2` under
``("ragged_gated_delta_rule_v2", Platform.TILELANG, Backend.GPU)`` with exact
signature parity against the ``Platform.XLA`` and TPU ``Platform.PALLAS``
implementations.
"""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._impl import ragged_gated_delta_rule_v2_tilelang


@kernel_registry.register("ragged_gated_delta_rule_v2", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_gated_delta_rule_v2(
    mixed_qkv: Float[Array, "num_tokens mixed_dim"],
    b: Float[Array, "num_tokens num_value_heads"],
    a: Float[Array, "num_tokens num_value_heads"],
    recurrent_state: Float[Array, "num_slots num_value_heads qk_head_dim v_head_dim"],
    A_log: Float[Array, "num_value_heads"],
    dt_bias: Float[Array, "num_value_heads"],
    query_start_loc: Int[Array, "num_requests_plus_1"],
    state_indices: Int[Array, "num_requests"],
    distribution: Int[Array, "three"],
    has_initial_state: Bool[Array, "num_requests"] | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    chunk_size: int = 64,
    use_qk_norm_in_gdn: bool = True,
    apply_silu_in_gdr: bool = False,
    use_recurrent_scan_prefill: bool = False,
    mask_initial_state: bool = False,
    kernel_tile_policy: str = "auto",
    use_fused_gdn_decode: bool = False,
    runtime_dtype: object | None = None,
) -> tuple[
    Float[Array, "num_slots num_value_heads qk_head_dim v_head_dim"],
    Float[Array, "num_tokens out_dim"],
]:
    """Run the packed-inference ragged Gated Delta Rule (GDN) v2 TileLang GPU kernel.

    Registered entry point for ``(Platform.TILELANG, Backend.GPU)``. Fuses
    mixed-QKV unpacking, optional SiLU, GQA head expansion, beta/decay gate
    evaluation, ``distribution[2]`` clamping, and optional initial-state
    zeroing before dispatching to the WY-chunked Tensor-Core prefill and
    ``Dv``-tiled direct decode TileLang kernels.

    Args:
        mixed_qkv: Interleaved query/key/value projections in a single flat
            feature axis, shape ``(num_tokens, mixed_dim)`` where
            ``mixed_dim == 2 * n_kq * d_k + n_v * d_v``.
        b: Pre-sigmoid beta (gating) source, shape
            ``(num_tokens, num_value_heads)``.
        a: Pre-softplus alpha (decay) source, shape
            ``(num_tokens, num_value_heads)``.
        recurrent_state: Global recurrent state pool, shape
            ``(num_slots, num_value_heads, qk_head_dim, v_head_dim)``. Keeps
            its storage dtype in and out.
        A_log: Per-value-head log-decay parameter, shape
            ``(num_value_heads,)``.
        dt_bias: Per-value-head delta-time bias, shape ``(num_value_heads,)``.
        query_start_loc: Cumulative per-request token offsets describing
            request boundaries in the packed stream, shape
            ``(num_requests + 1,)``.
        state_indices: Per-request mapping into ``recurrent_state``, shape
            ``(num_requests,)``.
        distribution: ``int32`` triple ``(decode_end, prefill_end, total)``;
            ``decode_end == total`` routes pure decode batches directly to the
            single-launch ``Dv``-tiled decode kernel, and ``total`` bounds the
            active request prefix.
        has_initial_state: Optional boolean flags per request indicating which
            carry a non-empty initial recurrent state, shape
            ``(num_requests,)``. Consumed when ``mask_initial_state=True``.
        n_kq: Number of key/query heads before GQA-style head expansion.
        n_v: Number of value heads after head expansion (``num_value_heads``).
        d_k: Per-head key/query dimension (``qk_head_dim``).
        d_v: Per-head value dimension (``v_head_dim``).
        chunk_size: Prefill chunk tile size hint (default 64).
        use_qk_norm_in_gdn: Whether to L2-normalize queries and keys before the
            recurrence. Defaults to True.
        apply_silu_in_gdr: When True, applies SiLU to ``mixed_qkv`` before it is
            split into Q/K/V. Defaults to False.
        use_recurrent_scan_prefill: Accepted for API compatibility with TPU
            Pallas; ignored on GPU.
        mask_initial_state: If ``True``, use ``has_initial_state`` to zero stale
            recurrent slots for fresh active requests. Defaults to ``False``.
        kernel_tile_policy: Accepted for API compatibility with TPU Pallas;
            ignored on GPU.
        use_fused_gdn_decode: Accepted for API compatibility with TPU Pallas;
            ignored on GPU.
        runtime_dtype: Optional dtype for ``mixed_qkv``, ``a``, ``b``, and
            output activations. Defaults to ``mixed_qkv.dtype``.

    Returns:
        tuple: ``(updated_recurrent_state, output)`` where
        ``updated_recurrent_state`` has shape
        ``(num_slots, num_value_heads, qk_head_dim, v_head_dim)`` in
        ``recurrent_state.dtype`` and ``output`` has shape
        ``(num_tokens, n_v * d_v)`` in ``runtime_dtype``.
    """
    _ = use_recurrent_scan_prefill, kernel_tile_policy, use_fused_gdn_decode
    return ragged_gated_delta_rule_v2_tilelang(
        mixed_qkv=mixed_qkv,
        b=b,
        a=a,
        recurrent_state=recurrent_state,
        A_log=A_log,
        dt_bias=dt_bias,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        distribution=distribution,
        has_initial_state=has_initial_state,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        chunk_size=chunk_size,
        use_qk_norm_in_gdn=use_qk_norm_in_gdn,
        apply_silu_in_gdr=apply_silu_in_gdr,
        mask_initial_state=mask_initial_state,
        runtime_dtype=runtime_dtype,
    )


__all__ = ["ragged_gated_delta_rule_v2"]
