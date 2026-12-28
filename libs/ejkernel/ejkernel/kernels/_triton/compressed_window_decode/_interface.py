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

"""Explicit Triton L2-resident two-stage specialization for DeepSeek-V4.1 compressed window."""

import jaxtyping
from beartype import beartype
from jax import numpy as jnp
from jaxtyping import Array, Float

from ....ops import FwdParams
from ..._registry import Backend, Platform, kernel_registry
from ._triton_impl_fwd import compressed_window_decode_triton


# Default GPU implementation (unsupported shapes/dtypes delegate cleanly to XLA).
@kernel_registry.register("compressed_window_decode", Platform.TRITON, Backend.GPU, priority=100)
@jaxtyping.jaxtyped(typechecker=beartype)
def compressed_window_decode(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    bias: Float[Array, "batch q_len kv_len"],
    softmax_aux: Float[Array, "num_heads"] | None = None,
    softmax_scale: float | None = None,
    fwd_params: FwdParams | None = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """L2-resident two-stage Triton kernel with IEEE ``libdevice.exp`` softmax for shared-KV decode.

    Handles BF16 queries/KV with FP32 additive bias and optional FP32 per-head
    sinks for ``q_len == 1``, ``head_dim in (128, 256, 512)``, ``num_heads <= 128``,
    and ``0 < kv_len <= 2048``. Unsupported shapes or dtypes delegate cleanly to
    the XLA reference.

    Args:
        query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
        kv: Shared key/value axis ``[batch, kv_len, head_dim]`` (``K == V``).
        bias: Additive fp32 mask ``[batch, q_len, kv_len]`` broadcast over heads.
        softmax_aux: Optional per-head sink logits ``[num_heads]``.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        fwd_params: Optional forward tiling parameters (unused; interface parity).

    Returns:
        Attention output ``[batch, num_heads, q_len, head_dim]`` in ``kv``'s dtype.
    """
    batch, heads, q_len, dim = query.shape
    length = kv.shape[1]
    supported = (
        0 < batch <= 65535
        and 0 < heads <= 128
        and q_len == 1
        and dim in (128, 256, 512)
        and 0 < length <= 2048
        and query.dtype == kv.dtype == jnp.bfloat16
        and bias.dtype == jnp.float32
        and (softmax_aux is None or softmax_aux.dtype == jnp.float32)
    )
    if not supported:
        reference = kernel_registry.get("compressed_window_decode", platform=Platform.XLA, backend=Backend.ANY)
        return reference(query, kv, bias, softmax_aux, softmax_scale, fwd_params)
    scale = float(dim**-0.5 if softmax_scale is None else softmax_scale)
    return compressed_window_decode_triton(query, kv, bias, softmax_aux, scale)
