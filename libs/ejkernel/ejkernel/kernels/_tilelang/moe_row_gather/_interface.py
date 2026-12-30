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

"""TileLang GPU registry entries and eligibility checks for MoE row gathers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ._impl import moe_row_gather_sum_tilelang, moe_row_gather_tilelang

_FLOAT_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_GATHER_OUT_DTYPES = frozenset(
    {jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32), jnp.dtype(jnp.int8)}
)


def _gpu_environment_unsupported_reason() -> str | None:
    """Check whether the current runtime can execute TileLang NVIDIA GPU kernels."""
    backend = jax.default_backend()
    if backend not in ("gpu", "cuda"):
        return f"backend is {backend}, not gpu"
    if not has_tilelang_ffi_support():
        return "TileLang TVM-FFI support is unavailable"
    is_nvidia = False
    try:
        for dev in jax.local_devices():
            kind = getattr(dev, "device_kind", "") or ""
            if isinstance(kind, str) and "NVIDIA" in kind.upper():
                is_nvidia = True
                break
    except Exception:
        is_nvidia = False
    if not is_nvidia:
        return "GPU device is not NVIDIA"
    return None


def row_gather_unsupported_reason(
    x, indices, scale=None, dot_with=None, out_dtype=None, *, skip_negative: bool = False
) -> str | None:
    """Why TileLang ``moe_row_gather`` cannot run for these arguments (``None``: it can).

    Only ``.shape`` / ``.dtype`` are read, so ``jax.ShapeDtypeStruct`` arguments work.
    """
    _ = skip_negative
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    if len(x.shape) != 2:
        return f"rank-{len(x.shape)} source (needs [rows, hidden])"
    src_rows, hidden = int(x.shape[0]), int(x.shape[1])
    if src_rows <= 0 or hidden <= 0:
        return f"source shape {(src_rows, hidden)} must have positive dimensions"
    if jnp.dtype(x.dtype) not in _FLOAT_DTYPES:
        return f"dtype {jnp.dtype(x.dtype).name} (needs float16/bfloat16/float32)"
    if len(indices.shape) != 1:
        return f"indices must be 1-D, got shape {tuple(indices.shape)}"
    rows = int(indices.shape[0])
    if scale is not None:
        if tuple(int(d) for d in scale.shape) != (rows,):
            return f"scale shape {tuple(scale.shape)} != ({rows},)"
        if jnp.dtype(scale.dtype) not in _FLOAT_DTYPES:
            return f"scale dtype {jnp.dtype(scale.dtype).name} (needs float16/bfloat16/float32)"
    if dot_with is not None:
        expected = (rows, *tuple(int(d) for d in x.shape[1:]))
        if tuple(int(d) for d in dot_with.shape) != expected:
            return f"dot_with shape {tuple(dot_with.shape)} != {expected}"
        if jnp.dtype(dot_with.dtype) not in _FLOAT_DTYPES:
            return f"dot_with dtype {jnp.dtype(dot_with.dtype).name} (needs float16/bfloat16/float32)"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _GATHER_OUT_DTYPES:
        return f"out_dtype {jnp.dtype(out_dtype).name} (needs float16/bfloat16/float32/int8)"
    return None


def row_gather_sum_unsupported_reason(y, indices, weights, out_dtype=None, *, skip_negative: bool = False) -> str | None:
    """Why TileLang ``moe_row_gather_sum`` cannot run for these arguments (``None``: it can).

    Only ``.shape`` / ``.dtype`` are read, so ``jax.ShapeDtypeStruct`` arguments work.
    """
    _ = skip_negative
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    if len(y.shape) != 2:
        return f"rank-{len(y.shape)} source (needs [rows, hidden])"
    src_rows, hidden = int(y.shape[0]), int(y.shape[1])
    if src_rows <= 0 or hidden <= 0:
        return f"source shape {(src_rows, hidden)} must have positive dimensions"
    if jnp.dtype(y.dtype) not in _FLOAT_DTYPES:
        return f"dtype {jnp.dtype(y.dtype).name} (needs float16/bfloat16/float32)"
    if len(indices.shape) != 2 or tuple(int(d) for d in weights.shape) != tuple(int(d) for d in indices.shape):
        return f"indices {tuple(indices.shape)} and weights {tuple(weights.shape)} must both be [tokens, k]"
    k = int(indices.shape[1])
    if k <= 0:
        return f"k must be positive, got {k}"
    if jnp.dtype(weights.dtype) not in _FLOAT_DTYPES:
        return f"weights dtype {jnp.dtype(weights.dtype).name} (needs float16/bfloat16/float32)"
    if out_dtype is not None and jnp.dtype(out_dtype) not in _FLOAT_DTYPES:
        return f"out_dtype {jnp.dtype(out_dtype).name} (needs float16/bfloat16/float32)"
    return None


@kernel_registry.register("moe_row_gather", Platform.TILELANG, Backend.GPU, priority=20)
def moe_row_gather(
    x: Float[Array, "src_rows hidden"],
    indices: Int[Array, "rows"],
    scale: Float[Array, "rows"] | None = None,
    dot_with: Float[Array, "rows hidden"] | None = None,
    out_dtype: jax.typing.DTypeLike | None = None,
    valid_rows: Int[Array, ""] | None = None,
    skip_negative: bool = False,
) -> tuple[Float[Array, "rows hidden"], Float[Array, "rows"] | None]:
    """``out[i] = scale[i] * x[indices[i]]`` and optionally ``dot[i] = <x[indices[i]], dot_with[i]>`` via TileLang GPU.

    Args:
        x: ``[src_rows, hidden]`` source rows (float16, bfloat16, or float32).
        indices: ``[rows]`` row ids (clamped to range; negative = inactive row under ``skip_negative``).
        scale: Optional ``[rows]`` fp32 factor applied before casting back to ``x.dtype``.
        dot_with: Optional ``[rows, hidden]``; returns the fp32 dot of each gathered (unscaled) row with it.
        out_dtype: Optional output dtype override (float16, bfloat16, float32, or int8).
        valid_rows: Optional scalar int32 prefix bound. When provided, only source rows ``[0, valid_rows)`` are
            read and output rows at or past ``valid_rows`` are skipped.
        skip_negative: When ``True``, negative indices issue zero source/dot reads and output exact zero.

    Returns:
        ``(out [rows, hidden], dot [rows] fp32 or None)``.
    """
    return moe_row_gather_tilelang(x, indices, scale, dot_with, out_dtype, valid_rows, skip_negative)


@kernel_registry.register("moe_row_gather_sum", Platform.TILELANG, Backend.GPU, priority=20)
def moe_row_gather_sum(
    y: Float[Array, "src_rows hidden"],
    indices: Int[Array, "tokens k"],
    weights: Float[Array, "tokens k"],
    out_dtype: jax.typing.DTypeLike | None = None,
    skip_negative: bool = False,
) -> Float[Array, "tokens hidden"]:
    """``out[t] = sum_j weights[t, j] * y[indices[t, j]]`` (fp32 accumulation) in one fused TileLang GPU kernel.

    Args:
        y: ``[src_rows, hidden]`` source rows (float16, bfloat16, or float32).
        indices: ``[tokens, k]`` row ids (clamped to range; negative = inactive slot under ``skip_negative``).
        weights: ``[tokens, k]`` combine weights.
        out_dtype: Output dtype (default ``y.dtype``).
        skip_negative: When ``True``, negative indices issue no row read and contribute exact zero.

    Returns:
        ``[tokens, hidden]`` in ``out_dtype``.
    """
    return moe_row_gather_sum_tilelang(y, indices, weights, out_dtype, skip_negative)


__all__ = (
    "moe_row_gather",
    "moe_row_gather_sum",
    "row_gather_sum_unsupported_reason",
    "row_gather_unsupported_reason",
)
