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

"""TileLang interface for the Gated Delta Rule (GDR) Chunked WY Tensor-Core kernel.

Registers ``gated_delta_rule`` under ``Platform.TILELANG / Backend.GPU`` in the
ejkernel registry.  The underlying implementation is
:func:`ejkernel.kernels._tilelang.gated_delta_rule._impl.delta_rule_tilelang`.
"""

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
    """Run the Gated Delta Rule on GPU via TileLang (Chunked WY Tensor-Core or fast serial path).

    Implements the per-timestep update::

        h_t = decay_t * h_{t-1} + k_t * (beta_t * (v_t - k_t^T (decay_t * h_{t-1})))
        o_t = h_t^T q_t

    where ``decay_t = exp(decay[t])`` when ``decay`` is provided, otherwise 1.
    Supports both MHA (``num_qk_heads == num_value_heads``) and grouped Qwen4
    GDR (``num_value_heads % num_qk_heads == 0``).

    When ``use_chunked=True`` and ``seq_len > 16`` with Tensor-Core tileable head
    dimensions (``32 <= Dq <= 128``, ``Dv >= 32``, multiples of 32), executes the
    3-stage WY-representation Tensor-Core chunked algorithm (forward + backward).
    Short sequences (``seq_len <= 16``), ``use_chunked=False``, or small/unaligned
    head dimensions execute the fast serial scan.

    Args:
        query: Query tensor ``[batch, seq_len, num_qk_heads, qk_head_dim]``.
        key: Key tensor ``[batch, seq_len, num_qk_heads, qk_head_dim]``.
        value: Value tensor ``[batch, seq_len, num_value_heads, v_head_dim]``.
        beta: Per-timestep update gate ``[batch, seq_len, num_value_heads]``.
        decay: Optional per-timestep log-decay ``[batch, seq_len, num_value_heads]``.
        chunk_size: Chunk tile hint (selects 32 or 64 internally for Tensor-Core WY).
        initial_state: Optional float32 initial hidden state
            ``[batch, num_value_heads, qk_head_dim, v_head_dim]``.
        use_qk_l2norm: Whether to L2-normalise query and key vectors inside the kernel.
        use_chunked: Whether to use the Tensor-Core Chunked WY algorithm.
        use_input_dtype_phase1_outputs: TPU/Pallas phase-1 handoff flag; unsupported
            on TileLang (raises ``NotImplementedError`` when ``True``).
        use_input_dtype_state: If ``True``, cast the returned ``final_state`` to
            ``query.dtype`` (matching XLA semantics).
        seg_ids: Sequence packing ids; unsupported on TileLang (raises ``NotImplementedError``).

    Returns:
        ``(output, final_state)`` where ``output`` has shape
        ``[batch, seq_len, num_value_heads, v_head_dim]`` and ``final_state``
        has shape ``[batch, num_value_heads, qk_head_dim, v_head_dim]`` (float32).

    Raises:
        EjkernelRuntimeError: If ``chunk_size <= 0`` or ``use_chunked`` is not a bool.
        NotImplementedError: If ``seg_ids`` is provided.
    """
    if seg_ids is not None:
        raise NotImplementedError(
            "TileLang GDR does not support sequence packing (seg_ids); the packed path uses the XLA backend."
        )
    if use_input_dtype_phase1_outputs:
        raise NotImplementedError(
            "TileLang GDR does not have a TPU/Pallas phase-1 handoff buffer; "
            "use_input_dtype_phase1_outputs=True is unsupported."
        )
    if chunk_size <= 0:
        raise EjkernelRuntimeError("tile-lang gated_delta_rule requires chunk_size > 0.")
    if not isinstance(use_chunked, bool):
        raise EjkernelRuntimeError("tile-lang gated_delta_rule requires use_chunked to be a bool.")
    out, final_state = delta_rule_tilelang(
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
    )
    if use_input_dtype_state:
        final_state = final_state.astype(query.dtype)
    return out, final_state


__all__ = ["gated_delta_rule"]
