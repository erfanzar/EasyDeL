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

"""CUTLASS CuTe DSL registry entry for Blackwell SM100/SM103 ``moe_row_scatter``."""

from __future__ import annotations

import jax
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._cute_impl import moe_row_scatter_cute


@kernel_registry.register("moe_row_scatter", Platform.CUTE, Backend.GPU, priority=20)
def moe_row_scatter(
    x: Float[Array, "tokens hidden"],
    dst_indices: Int[Array, "tokens k"],
    num_out_rows: int,
    scale: Float[Array, "tokens k"] | None = None,
    dot_with: Float[Array, "out_rows hidden"] | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
    valid_out_mask: Bool[Array, "out_rows"] | None = None,
) -> tuple[Float[Array, "out_rows hidden"], Float[Array, "tokens k"] | None]:
    """Token-stationary MoE scatter ``out[dst[t, j]] = scale[t, j] * x[t]`` and optional ``dot[t, j]`` via CuTe SM100.

    Args:
        x: ``[tokens, hidden]`` source token rows.
        dst_indices: ``[tokens, k]`` unique destination row ids in ``[0, num_out_rows)`` (or negative if
            ``skip_negative=True``).
        num_out_rows: Static output row count.
        scale: Optional ``[tokens, k]`` per-slot scale applied in fp32 before casting to ``out_dtype``.
        dot_with: Optional ``[num_out_rows, hidden]`` rows; returns fp32 dot ``dot[t, j] = <x[t], dot_with[dst]>``.
        out_dtype: Optional output dtype override (defaults to ``x.dtype``).
        skip_negative: Treat negative destination indices as inactive slots with no read/write.
        valid_out_mask: Optional ``[num_out_rows]`` boolean mask marking rows written by live destination indices.

    Returns:
        ``(out [num_out_rows, hidden], dot [tokens, k] fp32 or None)``.
    """
    return moe_row_scatter_cute(x, dst_indices, num_out_rows, scale, dot_with, out_dtype, skip_negative, valid_out_mask)


__all__ = ("moe_row_scatter",)
