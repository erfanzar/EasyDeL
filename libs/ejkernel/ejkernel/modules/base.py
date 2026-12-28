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


"""Base configuration for kernel modules.

Provides shared configuration infrastructure for kernel execution,
but does NOT provide a base Kernel class. Each kernel module should
implement its own custom Kernel subclass tailored to its specific needs.

Note:
    The ``create_default_executor()`` function is deprecated. Use
    ``Executor(ConfigSelectorChain(...))`` directly instead. See the
    function documentation for migration examples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax

from ejkernel.ops import (
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    PersistentCache,
)

from ..kernels._registry import Backend, Platform, kernel_registry

_GPU_AUTO_PLATFORMS: tuple[Platform, ...] = (
    Platform.CUTE,
    Platform.CUDA,
    Platform.TRITON,
    Platform.TILELANG,
)


def _is_gpu_platform_available(plat: Platform, *, is_nvidia: bool) -> bool:
    """Return whether a registered GPU platform is usable in the current runtime."""
    if plat == Platform.CUTE:
        if not is_nvidia:
            return False
        from ejkernel.callib._cute_ffi import has_cute_ffi_support

        return has_cute_ffi_support()
    if plat == Platform.CUDA:
        return is_nvidia
    if plat == Platform.TILELANG:
        if not is_nvidia:
            return False
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return has_tilelang_ffi_support()
    if plat == Platform.TRITON:
        from ejkernel.kernels import triton

        return triton is not None
    return False


def detect_platform(
    algorithm: str,
    platform: Platform | Literal["triton", "pallas", "cuda", "cute", "tilelang", "xla", "auto"] | None = "auto",
    prefer_pallas: bool = False,
    prefer_cuda: bool = False,
    prefer_triton: bool = False,
    prefer_cute: bool = False,
    prefer_tilelang: bool = False,
) -> Platform:
    """Detect the best platform for a given algorithm.

    Automatically selects the optimal platform based on:
        1. Explicit platform request (if provided)
        2. Available implementations for the algorithm and their registry priorities
        3. Current JAX backend (GPU/TPU/CPU) and runtime FFI availability
        4. Platform-specific preference flags

    The selection policy (when platform="auto"):
        - TPU backend + Pallas available -> Pallas
        - CPU / non-GPU backend -> XLA
        - GPU backend:
            * Filters out specs with ``spec.priority < 0`` (disabled from auto)
              and backends whose runtime FFI / library is unavailable
            * Honors explicit ``prefer_*`` flags when that backend is eligible
            * Otherwise selects the highest ``spec.priority`` available GPU
              backend, breaking priority ties in order
              ``CUTE -> CUDA -> TRITON -> TILELANG``
            * Falls back to ``XLA`` when no GPU backend is eligible

    Args:
        algorithm: The algorithm name to check for availability (e.g., "flash_attention")
        platform: Requested platform. Options:
            - "triton": Triton GPU kernels (CUDA/ROCm)
            - "pallas": Pallas kernels (TPU/GPU)
            - "cuda": CUDA-specific implementations
            - "cute": CUTLASS CuTe DSL implementations
            - "tilelang": TileLang GPU implementations
            - "xla": XLA compiler-based implementations
            - "auto" or None: Automatic selection (default)
        prefer_pallas: Prefer Pallas when available (GPU or TPU).
        prefer_cute: Prefer CUTE on NVIDIA GPUs when available.
        prefer_cuda: Prefer CUDA on NVIDIA GPUs when available.
        prefer_triton: Prefer Triton on GPU when available.
        prefer_tilelang: Prefer TileLang on GPU when available.

    Returns:
        The selected Platform enum value

    Raises:
        ValueError: If the requested platform is not available for the algorithm

    Example:
        >>>
        >>> platform = detect_platform("flash_attention", platform="auto")
        >>>
        >>>
        >>> platform = detect_platform("flash_attention", platform="triton")
        >>>
        >>>
        >>> print(f"Selected: {detect_platform('ring_attention')}")

    Note:
        On NVIDIA GPUs, auto-dispatch selects the highest-priority available
        GPU implementation (ignoring negative-priority opt-in entries), with
        ``CUTE -> CUDA -> TRITON -> TILELANG`` tie-breaking on equal priorities.
        XLA provides broader compatibility across hardware backends.
    """
    if platform not in ("auto", None):
        return Platform(platform) if isinstance(platform, str) else platform

    try:
        jax_backend = jax.default_backend()
    except Exception:
        jax_backend = "cpu"

    specs = kernel_registry.list_implementations(algorithm)
    has_pallas_tpu = any(
        spec.platform == Platform.PALLAS and spec.backend in (Backend.TPU, Backend.ANY) for spec in specs
    )
    has_pallas_gpu = any(
        spec.platform == Platform.PALLAS and spec.backend in (Backend.GPU, Backend.ANY) and spec.priority >= 0
        for spec in specs
    )

    if prefer_pallas:
        if has_pallas_tpu and jax_backend in ("tpu",):
            return Platform.PALLAS
        if has_pallas_gpu and jax_backend in ("gpu", "cuda"):
            return Platform.PALLAS

    if has_pallas_tpu and jax_backend in ("tpu",):
        return Platform.PALLAS

    if jax_backend not in ("gpu", "cuda"):
        return Platform.XLA

    is_nvidia = False
    try:
        for dev in jax.local_devices():
            kind = getattr(dev, "device_kind", "") or ""
            if isinstance(kind, str) and "NVIDIA" in kind.upper():
                is_nvidia = True
                break
    except Exception:
        is_nvidia = False

    best_priority: dict[Platform, int] = {}
    for spec in specs:
        if spec.platform not in _GPU_AUTO_PLATFORMS:
            continue
        if spec.backend not in (Backend.GPU, Backend.ANY):
            continue
        if spec.priority < 0:
            continue
        if not _is_gpu_platform_available(spec.platform, is_nvidia=is_nvidia):
            continue
        prev = best_priority.get(spec.platform)
        if prev is None or spec.priority > prev:
            best_priority[spec.platform] = spec.priority

    if prefer_cute and Platform.CUTE in best_priority:
        return Platform.CUTE

    if prefer_cuda and Platform.CUDA in best_priority:
        return Platform.CUDA

    if prefer_triton and Platform.TRITON in best_priority:
        return Platform.TRITON

    if prefer_tilelang and Platform.TILELANG in best_priority:
        return Platform.TILELANG

    if not best_priority:
        return Platform.XLA

    max_priority = max(best_priority.values())
    for candidate in _GPU_AUTO_PLATFORMS:
        if best_priority.get(candidate) == max_priority:
            return candidate

    return Platform.XLA


@dataclass
class KernelConfig:
    """Configuration for kernel execution with block size tuning.

    This is a shared configuration class that can be used by all kernel modules
    to specify block sizes for autotuning and performance optimization.

    Attributes:
        block_q: Query block size for tiling
        block_k: Key/value block size for tiling
        block_d: Head dimension block size (if applicable)
        num_warps: Number of warps for GPU kernels
        num_stages: Number of pipeline stages for overlapping compute/memory
        platform: Implementation platform (triton, pallas, cuda, cute, tilelang, xla, auto)
        backend: Target hardware backend (gpu, mps, tpu, cpu, any)
        algorithm: Specific algorithm variant if multiple exist
        priority: Selection priority when multiple configs match
    """

    block_q: int = 128
    block_k: int = 128
    block_d: int = 64
    num_warps: int = 4
    num_stages: int = 2
    platform: Platform | Literal["triton", "pallas", "cuda", "cute", "tilelang", "xla", "auto"] = "auto"
    backend: Backend | Literal["gpu", "mps", "tpu", "cpu", "any"] = Backend.ANY
    algorithm: str | None = None
    priority: int = 0

    def __post_init__(self):
        """Normalize backend when platform is XLA.

        XLA handles backend selection internally, so backend is forced
        to "any" when the platform is set to "xla".
        """
        if self.platform == "xla":
            self.backend = "any"


def create_default_executor(
    persistent_cache_path: str | None = None,
    enable_autotuning: bool = True,
    warmup_iterations: int = 2,
    timing_iterations: int = 5,
) -> Executor[KernelConfig, jax.Array | tuple[jax.Array, jax.Array]]:
    """Create a default executor with standard configuration.

    .. deprecated::
        Use ``Executor(ConfigSelectorChain(...))`` directly instead of ``create_default_executor()``.
        This function will be removed in a future version.

    Sets up an executor with in-memory and optional persistent caching,
    and autotuning enabled by default.

    Args:
        persistent_cache_path: Optional path for persistent cache storage.
            If None, only in-memory caching is used.
        enable_autotuning: Whether to enable automatic performance tuning.
            When enabled, the executor will benchmark different implementations.
        warmup_iterations: Number of warmup runs before timing measurements
        timing_iterations: Number of timing iterations to average over

    Returns:
        Configured Executor instance ready for kernel execution

    Example:
        >>>
        >>>
        >>> executor = create_default_executor("/tmp/kernel_cache")
        >>>
        >>>
        >>> from ejkernel.ops import Executor, ConfigSelectorChain, ConfigCache, AutotunePolicy, Tuner, PersistentCache
        >>> executor = Executor(
        ...     ConfigSelectorChain(
        ...         cache=ConfigCache(),
        ...         policy=AutotunePolicy(allow_autotune=True),
        ...         tuner=Tuner(warmup=2, iters=5),
        ...         persistent=PersistentCache("/tmp/kernel_cache")
        ...     )
        ... )
        >>>
        >>> from ejkernel.modules import FlashAttention
        >>> attn = FlashAttention()
        >>> output = executor(attn, q, k, v, causal=True)
    """
    import warnings

    warnings.warn(
        "create_default_executor() is deprecated. "
        "Use Executor(ConfigSelectorChain(...)) directly instead. "
        "See the documentation for migration examples.",
        DeprecationWarning,
        stacklevel=2,
    )

    from ejkernel.ops import AutotunePolicy, Tuner

    return Executor[KernelConfig, jax.Array | tuple[jax.Array, jax.Array]](
        ConfigSelectorChain(
            cache=ConfigCache(),
            policy=AutotunePolicy(allow_autotune=enable_autotuning),
            tuner=Tuner(warmup=warmup_iterations, iters=timing_iterations),
            persistent=PersistentCache(persistent_cache_path) if persistent_cache_path else None,
        )
    )


def mesh_to_jax_mesh(mesh: object) -> object:
    """Return a ``jax.sharding.Mesh`` compatible object from *mesh*.

    SpectraX wraps JAX meshes in ``SpxMesh``; ``jax.shard_map`` and other JAX
    APIs require the underlying ``jax.sharding.Mesh`` directly. This helper
    extracts ``mesh.jax_mesh`` when available and otherwise returns *mesh*
    unchanged.

    Args:
        mesh: A JAX mesh or a SpectraX mesh wrapping one.

    Returns:
        A value that can be passed to ``jax.shard_map`` as its ``mesh``
        argument.
    """
    if mesh is None:
        return None
    jax_mesh = getattr(mesh, "jax_mesh", None)
    return jax_mesh if jax_mesh is not None else mesh
