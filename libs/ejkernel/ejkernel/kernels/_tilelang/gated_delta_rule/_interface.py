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

"""TileLang GPU registry entry for Gated Delta Rule (``gated_delta_rule``)."""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from ._impl import delta_rule_tilelang


@kernel_registry.register("gated_delta_rule", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_delta_rule(
    query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
    key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
    value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
    beta: Float[Array, "batch seq_len num_value_heads"],
    decay: Float[Array, "batch seq_len num_value_heads"] | None = None,
    *,
    chunk_size: int = 256,
    initial_state: Float[Array, "batch num_value_heads qk_head_dim v_head_dim"] | None = None,
    use_qk_l2norm: bool = True,
    use_chunked: bool = True,
    use_input_dtype_phase1_outputs: bool = False,
    use_input_dtype_state: bool = False,
    seg_ids: Int[Array, "batch seq_len"] | None = None,
) -> tuple[
    Float[Array, "batch seq_len num_value_heads v_head_dim"],
    Float[Array, "batch num_value_heads qk_head_dim v_head_dim"],
]:
    """Run Gated Delta Rule on Blackwell SM100 GPUs via TileLang, falling back to XLA otherwise.

    Args:
        query: Query tensor ``[batch, seq_len, num_qk_heads, qk_head_dim]``.
        key: Key tensor ``[batch, seq_len, num_qk_heads, qk_head_dim]``.
        value: Value tensor ``[batch, seq_len, num_value_heads, v_head_dim]``.
        beta: Per-timestep update gate ``[batch, seq_len, num_value_heads]``.
        decay: Optional per-timestep log-decay ``[batch, seq_len, num_value_heads]``.
        chunk_size: Chunk tile size (SM100 TMEM path executes with ``BT=64``).
        initial_state: Optional initial hidden state ``[batch, num_value_heads, qk_head_dim, v_head_dim]``.
        use_qk_l2norm: Whether to L2-normalise query and key vectors inside the kernel.
        use_chunked: Whether to execute the chunked WY representation.
        use_input_dtype_phase1_outputs: TPU/Pallas phase-1 flag; falls back to XLA when ``True``.
        use_input_dtype_state: If ``True``, cast ``final_state`` to ``query.dtype``.
        seg_ids: Optional packed sequence ids; falls back to XLA when provided.

    Returns:
        ``(output, final_state)`` matching the XLA ``gated_delta_rule`` contract.

    Raises:
        EjkernelRuntimeError: If ``chunk_size <= 0`` or ``use_chunked`` is not a bool.
    """
    if chunk_size <= 0:
        raise EjkernelRuntimeError("tile-lang gated_delta_rule requires chunk_size > 0.")
    if not isinstance(use_chunked, bool):
        raise EjkernelRuntimeError("tile-lang gated_delta_rule requires use_chunked to be a bool.")
    return delta_rule_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        initial_state=initial_state,
        softmax_scale=None,
        use_qk_l2norm=use_qk_l2norm,
        chunk_size=int(chunk_size),
        use_chunked=use_chunked,
        use_input_dtype_phase1_outputs=use_input_dtype_phase1_outputs,
        use_input_dtype_state=use_input_dtype_state,
        seg_ids=seg_ids,
    )


__all__ = ["gated_delta_rule"]
