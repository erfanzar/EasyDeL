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

"""TileLang GPU registry entry and eligibility check for MoE route sorting."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ._impl import moe_route_sort_tilelang
from ._kernel import MAX_EXPERTS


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


def moe_route_sort_unsupported_reason(sort_keys, num_experts: int) -> str | None:
    """Why TileLang ``moe_route_sort`` cannot run for these arguments (``None``: it can).

    Only ``.shape``, ``.dtype``, and ``BatchTracer`` membership are read, so
    ``jax.ShapeDtypeStruct`` arguments work.
    """
    env_reason = _gpu_environment_unsupported_reason()
    if env_reason is not None:
        return env_reason
    batch_tracer_cls = getattr(getattr(jax, "interpreters", None), "batching", None)
    batch_tracer_cls = getattr(batch_tracer_cls, "BatchTracer", None)
    if batch_tracer_cls is not None and isinstance(sort_keys, batch_tracer_cls):
        return "BatchTracer (vmap) is unsupported by TileLang TVM-FFI"
    if len(sort_keys.shape) != 1:
        return f"rank-{len(sort_keys.shape)} sort_keys (needs 1-D [pairs])"
    if not jnp.issubdtype(jnp.dtype(sort_keys.dtype), jnp.integer):
        return f"dtype {jnp.dtype(sort_keys.dtype).name} (needs integer)"
    num_experts_int = int(num_experts)
    if num_experts_int < 1 or num_experts_int > MAX_EXPERTS:
        return f"num_experts {num_experts_int} outside [1, {MAX_EXPERTS}]"
    return None


@kernel_registry.register("moe_route_sort", Platform.TILELANG, Backend.GPU, priority=200)
def moe_route_sort(
    sort_keys: Int[Array, "pairs"],
    num_experts: int,
) -> tuple[Int[Array, "pairs"], Int[Array, "pairs"], Int[Array, "num_experts"]]:
    """Stable route sort, inverse permutation, and expert histogram via TileLang GPU.

    Keys outside ``[0, num_experts)`` are assigned to sentinel bucket
    ``num_experts`` (sorted stably after valid experts and excluded from
    ``group_sizes``).

    Args:
        sort_keys: 1-D integer routing keys of shape ``[pairs]``.
        num_experts: Positive number of valid expert buckets (``1 <= num_experts <= 1024``).

    Returns:
        Tuple ``(order, positions, group_sizes)``, all ``int32``.
    """
    return moe_route_sort_tilelang(sort_keys, num_experts)


__all__ = (
    "moe_route_sort",
    "moe_route_sort_unsupported_reason",
)
