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

"""TileLang Ragged Gated Delta Rule - public interface.

Registers :func:`ragged_gated_delta_rule` with the ejkernel kernel registry
under ``("ragged_gated_delta_rule", Platform.TILELANG, Backend.GPU)`` and
delegates to :func:`~._impl.ragged_gdr_tilelang` which routes prefill sequences
(``q_len >= 16``) through the Chunked WY Tensor-Core path (honoring
``chunk_size``) and short/decode sequences (``q_len < 16``) through the
``Dv``-tiled direct recurrence kernel.
"""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._impl import ragged_gdr_tilelang


@kernel_registry.register("ragged_gated_delta_rule", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_gated_delta_rule(
    query: Float[Array, "num_tokens num_heads qk_head_dim"],
    key: Float[Array, "num_tokens num_heads qk_head_dim"],
    value: Float[Array, "num_tokens num_heads v_head_dim"],
    beta: Float[Array, "num_tokens num_heads"],
    decay: Float[Array, "num_tokens num_heads"] | None,
    recurrent_state: Float[Array, "num_slots num_heads qk_head_dim v_head_dim"],
    query_start_loc: Int[Array, "num_requests_plus_1"],
    state_indices: Int[Array, "num_requests"],
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "num_tokens num_heads v_head_dim"],
    Float[Array, "num_slots num_heads qk_head_dim v_head_dim"],
]:
    """Ragged Gated Delta Rule recurrence with dynamic CSR routing.

    Applies the GDR step to a batch of variable-length token sequences. The
    recurrent state pool ``recurrent_state`` is updated in-place (via
    ``input_output_aliases``) and the updated pool is returned alongside the
    output activations.

    Always honors ``query_start_loc`` dynamically, including batches where
    ``num_tokens == num_requests`` with empty or multi-token rows. Empty CSR
    rows (``q_len == 0``) ignore their slot index and leave the state pool
    untouched; negative or out-of-range slot indices start from zero state and
    skip state writeback.

    Prefill sequences (``q_len >= 16`` with Tensor-Core aligned ``Dq, Dv``)
    execute via the Chunked WY Tensor-Core path (``BT in {32, 64}`` selected
    from ``chunk_size``), while decode / short sequences (``1 <= q_len < 16``)
    run in the ``Dv``-tiled direct register kernel.

    Args:
        query: ``[num_tokens, num_heads, qk_head_dim]``.
        key: ``[num_tokens, num_heads, qk_head_dim]``.
        value: ``[num_tokens, num_heads, v_head_dim]``.
        beta: Per-token, per-head scalar gate ``beta in (0, 1]``,
            shape ``[num_tokens, num_heads]``.
        decay: Optional per-token, per-head log-space decay ``g``,
            shape ``[num_tokens, num_heads]``. ``None`` means ``exp(g) = 1``
            (no decay); a dummy buffer (equal to ``beta``) is passed to the kernel
            so the shapes remain fixed.
        recurrent_state: Float32 state pool of shape
            ``[num_slots, num_heads, qk_head_dim, v_head_dim]``. Updated in-place.
        query_start_loc: CSR-style row-pointer array of length
            ``num_requests + 1``; nondecreasing from zero to ``num_tokens``.
            Request ``r`` owns tokens in ``[query_start_loc[r], query_start_loc[r + 1])``.
        state_indices: Mapping from request index to slot index in
            ``recurrent_state``, shape ``[num_requests]``. Nonempty rows must
            use distinct in-range slots; negative/out-of-range indices skip
            state pool reads/writes. Empty rows ignore their indices.
        chunk_size: Prefill chunk tile size hint (default 64; selects 32 or 64
            for the Tensor-Core WY prefill path).
        use_qk_l2norm: If ``True`` (default), L2-normalise ``query`` and ``key``
            before the inner product.

    Returns:
        A tuple ``(output, updated_state)`` where:

        * ``output``: ``[num_tokens, num_heads, v_head_dim]`` in the input dtype.
        * ``updated_state``: ``[num_slots, num_heads, qk_head_dim, v_head_dim]``
          float32 - the state pool after applying all token updates.
    """
    return ragged_gdr_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        recurrent_state,
        query_start_loc,
        state_indices,
        chunk_size=chunk_size,
        use_qk_l2norm=use_qk_l2norm,
    )


__all__ = ["ragged_gated_delta_rule"]
