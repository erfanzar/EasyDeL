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


"""Grouped matrix multiplication kernel module with automatic optimization.

This module implements grouped matrix multiplication, an efficient operation for
batched matrix multiplication with variable group sizes. This is particularly
useful for mixture-of-experts models, grouped convolutions, and other scenarios
where different groups of inputs need to be multiplied with different weight matrices.

Key Features:
    - Variable group size support for dynamic routing
    - Configurable tiling (block_m, block_n, block_k) for cache optimization
    - Support for RHS transposition (for weight matrix layouts)
    - Optional output accumulation for multi-pass operations
    - Distributed execution via shard_map wrapper
    - Multiple platform support (Triton/Pallas/CUDA/XLA)

Unlike standard batched matrix multiplication which assumes uniform batch sizes,
grouped matmul handles variable-sized groups efficiently by:
    1. Processing groups of different sizes in a single operation
    2. Optimized memory access patterns for grouped computation
    3. Support for both transposed and non-transposed RHS matrices
    4. Optional accumulation into existing output tensors

Mathematical Formulation:
    Given:
        - lhs: [m, k] where m = sum(group_sizes)
        - rhs: [num_groups, k, n] (or [num_groups, n, k] if transposed)
        - group_sizes: [num_groups] defining partitions of lhs

    Output[i:j, :] = lhs[i:j, :] @ rhs[g, :, :]
    where i:j spans the g-th group

Use Cases:
    - Mixture-of-Experts (MoE) layers with dynamic token routing
    - Grouped linear layers with different weights per group
    - Dynamic routing architectures in transformers
    - Efficient expert parallelism in large models

Example:
    >>> from ejkernel.modules.operations import grouped_matmul
    >>> import jax.numpy as jnp
    >>>
    >>> # MoE-style grouped computation
    >>> lhs = jnp.ones((100, 64))  # 100 tokens, 64 features
    >>> rhs = jnp.ones((4, 64, 128))  # 4 experts, input->output
    >>> group_sizes = jnp.array([30, 25, 25, 20])  # tokens per expert
    >>> output = grouped_matmul(lhs, rhs, group_sizes)  # [100, 128]
    >>>
    >>> # With transposed weights
    >>> rhs_t = jnp.ones((4, 128, 64))  # transposed layout
    >>> output = grouped_matmul(lhs, rhs_t, group_sizes, transpose_rhs=True)

References:
    - Mixture of Experts (Switch Transformer): https://arxiv.org/abs/2101.03961
    - Megablocks: https://arxiv.org/abs/2211.15841
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from typing import Literal

import jax
from jax import numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, DTypeLike, Float, Int

from ejkernel.callib._cute_ffi import has_cute_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform, mesh_to_jax_mesh
from .configs import GroupedMatmulConfig

_GATED_FUSE_ACTS = frozenset({"swiglu", "geglu"})
_CUTE_CFG = GroupedMatmulConfig(block_m=0, block_n=0, block_k=0, platform="cute", backend="gpu")
_XLA_CFG = GroupedMatmulConfig(block_m=128, block_n=128, block_k=128, platform="xla", backend="any")


def _apply_fuse_act_f32(x: Array, act: str) -> Array:
    xf = x.astype(jnp.float32)
    if act == "relu2":
        return jnp.square(jnp.maximum(xf, 0.0))
    if act in ("silu", "gelu"):
        return jax.nn.silu(xf) if act == "silu" else jax.nn.gelu(xf, approximate=True)
    if act in _GATED_FUSE_ACTS:
        g, u = jnp.split(xf, 2, axis=-1)
        return (jax.nn.silu(g) if act == "swiglu" else jax.nn.gelu(g, approximate=True)) * u
    raise ValueError(f"Unsupported fuse_act: {act!r}")


def _is_nvidia_gpu() -> bool:
    try:
        return jax.default_backend() == "gpu" and any(
            "NVIDIA" in str(getattr(d, "device_kind", "")).upper() for d in jax.local_devices()
        )
    except Exception:
        return False


def _shard_divisor(spec, ms: dict[str, int]) -> int:
    if isinstance(spec, str):
        return max(1, int(ms.get(spec, 1)))
    if isinstance(spec, (tuple, list)):
        div = 1
        for a in spec:
            div *= max(1, int(ms.get(a, 1))) if isinstance(a, str) else 1
        return div
    return 1


def _local_problem_dims(inv: Invocation[GroupedMatmulConfig, Array] | None):
    if inv is None:
        return None
    a = getattr(inv, "args", ()) or ()
    lhs = a[0] if len(a) >= 1 else inv.kwargs.get("lhs")
    rhs = a[1] if len(a) >= 2 else inv.kwargs.get("rhs")
    gs = a[2] if len(a) >= 3 else inv.kwargs.get("group_sizes")
    if lhs is None or rhs is None or not all(hasattr(x, k) for x in (lhs, rhs) for k in ("shape", "dtype")):
        return None
    if len(lhs.shape) != 2 or len(rhs.shape) != 3:
        return None
    tr = bool(inv.kwargs.get("transpose_rhs", False))
    m_v, k_v, g_v, n_v = int(lhs.shape[0]), int(lhs.shape[1]), int(rhs.shape[0]), int(rhs.shape[1 if tr else 2])
    gs_len = int(gs.shape[0]) if (gs is not None and hasattr(gs, "shape") and len(gs.shape) >= 1) else g_v
    mesh, specs = inv.kwargs.get("mesh"), inv.kwargs.get("in_specs")
    if mesh is not None and specs is not None and len(specs) >= 2:
        ms = dict(getattr(mesh_to_jax_mesh(mesh), "shape", {}) or {})
        if ms:

            def _div(v, s, i):
                return max(1, v // _shard_divisor(s[i], ms)) if (s is not None and len(s) > i) else v

            m_v, k_v = _div(m_v, specs[0], 0), _div(k_v, specs[0], 1)
            g_v, n_v = _div(g_v, specs[1], 0), _div(n_v, specs[1], 1 if tr else 2)
            if len(specs) >= 3:
                gs_len = _div(gs_len, specs[2], 0)
    return m_v, k_v, n_v, g_v, gs_len, jnp.dtype(lhs.dtype), jnp.dtype(rhs.dtype)


def pad_rows_and_tile(
    lhs: Array,
    cfg: GroupedMatmulConfig,
    k_size: int,
    n_size: int,
    *,
    do_padding: bool,
    existing_out: Array | None = None,
) -> tuple[Array, Array | None, int, tuple[int, int, int] | None]:
    """Pad ``lhs`` rows to ``cfg.block_m`` and derive ``(tm, tk, tn)`` from the PADDED row count.

    The Pallas grouped matmul requires the row count it receives to be divisible by ``tm``.
    Clamping ``tm`` with the pre-padding row count while padding the rows to ``block_m`` gives
    ``tm = m`` for any ``m < block_m`` that does not divide ``block_m``: a 6-row decode step
    (one request at top-6) against ``block_m = 512`` failed at trace time with
    "512 must be divisible by x-dimension tile size (6)". Deriving ``tm`` from the padded row
    count makes padding and tiling consistent by construction.

    Args:
        lhs: Activation rows ``[m, k]``.
        cfg: Grouped-matmul config carrying ``block_m`` / ``block_k`` / ``block_n``.
        k_size: Contraction size of the problem.
        n_size: Output feature size of the problem.
        do_padding: Whether to pad ``m`` up to a multiple of ``block_m``.
        existing_out: Optional accumulator ``[m, n]``; padded in lockstep with ``lhs``.

    Returns:
        ``(lhs, existing_out, padded_size, tiling)``: the possibly padded ``lhs`` and
        ``existing_out``, the number of appended rows, and ``(tm, tk, tn)`` whose ``tm`` divides
        ``lhs.shape[0]`` when padding is on. ``tiling`` is ``None`` when ``block_k`` or
        ``block_n`` is ``<= 0`` (the sentinel that lets the kernel's own tiler run; only
        ``grouped_matmulv3`` accepts it).
    """
    m_size = lhs.shape[0]
    padded_size = 0
    if do_padding and cfg.block_m > 0 and m_size % cfg.block_m:
        padded_size = cfg.block_m - m_size % cfg.block_m
        lhs = jax.lax.pad(lhs, jnp.array(0.0, dtype=lhs.dtype), [(0, padded_size, 0), (0, 0, 0)])
        if existing_out is not None:
            existing_out = jax.lax.pad(
                existing_out,
                jnp.array(0.0, dtype=existing_out.dtype),
                [(0, padded_size, 0), (0, 0, 0)],
            )
    tiling = None
    if cfg.block_m > 0 and cfg.block_k > 0 and cfg.block_n > 0:
        tiling = (min(cfg.block_m, lhs.shape[0]), min(cfg.block_k, k_size), min(cfg.block_n, n_size))
    return lhs, existing_out, padded_size, tiling


class GroupedMatmul(Kernel[GroupedMatmulConfig, Array]):
    """Grouped Matrix Multiplication with custom optimization logic.

    Performs efficient matrix multiplication for grouped inputs, where each group
    can have a different size. This is essential for mixture-of-experts (MoE) models
    where tokens are dynamically routed to different experts.

    Features:
        - Variable group size support via group_sizes array
        - Configurable tiling for memory and compute efficiency
        - Support for RHS transposition
        - Optional output accumulation (for multi-pass operations)
        - Group offset for partial computation
        - Multiple platform support (Triton/Pallas/CUDA/XLA)

    Typical use cases:
        - MoE layer computation (different tokens to different experts)
        - Grouped linear layers
        - Dynamic routing architectures
    """

    def __init__(self, version: int = 1):
        """Initialize Grouped Matmul module.

        Sets up the kernel with the operation identifier for registry lookup
        and configuration management.

        Args:
            version: Grouped matmul implementation version to dispatch.
                Supported values are 1, 2, and 3.
        """
        match version:
            case 1:
                op_id = "grouped_matmul"
            case 2:
                op_id = "grouped_matmulv2"
            case 3:
                op_id = "grouped_matmulv3"
            case _:
                raise ValueError(f"Unsupported grouped matmul version: {version}")
        super().__init__(op_id=op_id)

    def _resolve_platform(self, cfg: GroupedMatmulConfig):
        plat = detect_platform(self.op_id, cfg.platform)
        if self.op_id == "grouped_matmul" and (cfg.platform == Platform.CUTE or plat == Platform.CUTE):
            ok = cfg.backend in (Backend.ANY, Backend.GPU) and has_cute_ffi_support() and jax.default_backend() == "gpu"
            return Platform.CUTE if ok else Platform.XLA
        return plat

    def get_impl(self, cfg: GroupedMatmulConfig):
        """Get kernel implementation from registry."""
        platform = self._resolve_platform(cfg)
        if platform == Platform.CUTE:
            import_module("ejkernel.kernels._cute.grouped_matmul")
            return kernel_registry.get(self.op_id, platform=Platform.CUTE, backend=Backend.GPU)
        return kernel_registry.get(
            self.op_id, platform=platform, backend=Backend.ANY if platform == Platform.XLA else cfg.backend
        )

    def create_shard_map_wrapper(
        self,
        lhs: Float[Array, "m k"],
        rhs: (
            Float[Array, "num_groups k n"]
            | Float[Array, "num_groups n k"]
            | Int[Array, "num_groups k n"]
            | Int[Array, "num_groups n k"]
        ),
        group_sizes: Int[Array, "num_groups_or_shards"],
        preferred_element_type: DTypeLike = jnp.float32,
        group_offset: Int[Array, "..."] | None = None,
        existing_out: Float[Array, "m out_n"] | None = None,
        rhs_scale: Float[Array, "num_groups num_blocks 1 n"] | None = None,
        rhs_bias: Float[Array, "num_groups 1 n"] | None = None,
        transpose_rhs: bool = False,
        interpret: bool = False,
        do_padding: bool = True,
        precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
        fuse_act: str | None = None,
        zero_initialize: bool = True,
        out_shard_callback: Callable[[Float[Array, "m out_n"]], Float[Array, "m out_n"]] | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        fuse_act_params: tuple[float, ...] = (),
        cfg: GroupedMatmulConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a shard_map wrapper for distributed grouped matmul execution.

        Wraps the grouped matrix multiplication operation for execution across
        a distributed device mesh using JAX's shard_map primitive.

        Args:
            lhs: Left-hand side matrix [m, k] (typically activations)
            rhs: Right-hand side grouped matrices [num_groups, k, n] or [num_groups, n, k]
            group_sizes: Size of each group [num_groups], sum(group_sizes) == m
            preferred_element_type: Preferred dtype for computation (default: float32)
            group_offset: Optional offset into groups for partial computation
            existing_out: Optional existing output to accumulate into [m, n]
            transpose_rhs: Whether RHS matrices are transposed
            interpret: Use interpreted mode (for debugging)
            do_padding: Whether to pad lhs to block_m alignment
            precision: Computation precision setting
            out_shard_callback: Optional callback to apply to output after computation
            platform: Platform to use for kernel execution
            cfg: Configuration for the kernel (block sizes, etc.)
            mesh: JAX device mesh for distributed execution
            in_specs: Input partition specs (must match length of tensor args)
            out_specs: Output partition spec
            check_vma: Whether to check for valid memory access patterns

        Returns:
            Tuple of (shard_map_fn, call_args, callback) where callback handles
            unpadding of the result if padding was applied
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        cfg = cfg or self.heuristic_cfg(None)

        # Pad per shard inside ``run``: padding global rows would shift row-shard boundaries.

        def _wrapped_grouped_matmul(
            lhs: Float[Array, "m k"],
            rhs: (
                Float[Array, "num_groups k n"]
                | Float[Array, "num_groups n k"]
                | Int[Array, "num_groups k n"]
                | Int[Array, "num_groups n k"]
            ),
            group_sizes: Int[Array, "num_groups_or_shards"],
        ) -> Float[Array, "m n"]:
            """Shard-local grouped matmul forwarding to self.run."""
            out = self.run(
                lhs=lhs,
                rhs=rhs,
                group_sizes=group_sizes,
                preferred_element_type=preferred_element_type,
                group_offset=group_offset,
                existing_out=existing_out,
                rhs_scale=rhs_scale,
                rhs_bias=rhs_bias,
                transpose_rhs=transpose_rhs,
                interpret=interpret,
                precision=precision,
                fuse_act=fuse_act,
                fuse_act_params=fuse_act_params,
                zero_initialize=zero_initialize,
                platform=platform,
                do_padding=do_padding,
                cfg=cfg,
            )
            if out_shard_callback is not None:
                out = out_shard_callback(out)
            return out

        call_args = (lhs, rhs, group_sizes)

        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        shard_map_fn = shard_map(
            _wrapped_grouped_matmul,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )

        def callback(out, cfg):
            """Identity: the shard-local ``run`` already stripped its row padding."""
            del cfg
            return out

        return shard_map_fn, call_args, callback

    def run(
        self,
        lhs: Float[Array, "m k"],
        rhs: (
            Float[Array, "num_groups k n"]
            | Float[Array, "num_groups n k"]
            | Int[Array, "num_groups k n"]
            | Int[Array, "num_groups n k"]
        ),
        group_sizes: Int[Array, "num_groups_or_shards"],
        preferred_element_type: DTypeLike = jnp.float32,
        group_offset: Int[Array, "..."] | None = None,
        existing_out: Float[Array, "m out_n"] | None = None,
        rhs_scale: Float[Array, "num_groups num_blocks 1 n"] | None = None,
        rhs_bias: Float[Array, "num_groups 1 n"] | None = None,
        transpose_rhs: bool = False,
        interpret: bool = False,
        do_padding: bool = True,
        precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
        fuse_act: str | None = None,
        zero_initialize: bool = True,
        out_shard_callback: Callable[[Float[Array, "m out_n"]], Float[Array, "m out_n"]] | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        fuse_act_params: tuple[float, ...] = (),
        cfg: GroupedMatmulConfig,
    ) -> Float[Array, "m out_n"]:
        """Execute grouped matrix multiplication.

        Tiling is computed internally from ``cfg.block_m/block_n/block_k``
        (clamped to the actual matrix dimensions). The ``lhs`` rows may be
        padded before the call and the padding is stripped from the output if
        ``do_padding=True``.

        Args:
            lhs: Left-hand side matrix [m, k] (activations).
            rhs: Right-hand side matrices [num_groups, k, n] or
                [num_groups, n, k] when ``transpose_rhs=True``.
            group_sizes: Number of rows per group [num_groups].
                Must satisfy ``sum(group_sizes) == m``.
            preferred_element_type: Accumulator/output dtype (default:
                ``jnp.float32``).
            group_offset: Optional scalar index of the first active group.
            existing_out: Optional pre-allocated output [m, n] to accumulate
                into.
            rhs_scale: Dequantisation scale, ``grouped_matmulv3`` only
                [num_groups, num_blocks, 1, n].
            rhs_bias: Per-group bias, ``grouped_matmulv3`` only
                [num_groups, 1, n].
            transpose_rhs: RHS is stored transposed (default: False).
            interpret: Pallas interpreted mode for debugging (default: False).
            do_padding: Pad lhs and trim output to block_m alignment
                (default: True).
            precision: JAX matmul precision (default: ``Precision.DEFAULT``).
            fuse_act: Optional fused gated activation name for ``grouped_matmulv3``
                (``"silu"``, ``"gelu"``, ``"swigluoai"``, or ``"situ"``).
            fuse_act_params: Optional tuple of float parameters for parameterized
                fused activations (e.g. ``(beta, linear_beta)`` for ``"situ"``).
            zero_initialize: Zero inactive output rows in ``grouped_matmulv3``.
            out_shard_callback: Callback applied to output shard inside
                ``shard_map``.
            platform: Optional platform override.
            cfg: Kernel configuration providing block sizes and platform.

        Returns:
            Matrix multiplication result [m, n].

        Raises:
            ValueError: If ``rhs_scale``/``rhs_bias`` are passed to a v1/v2
                kernel.
        """
        if preferred_element_type is None:
            preferred_element_type = jnp.float32

        normalized_fuse_act_params = tuple(float(p) for p in (fuse_act_params or ()))
        canonical_act = None if fuse_act is None else str(fuse_act).strip().lower()
        if (self.op_id not in ("grouped_matmul", "grouped_matmulv3") and fuse_act is not None) or (
            self.op_id != "grouped_matmulv3"
            and (
                rhs_scale is not None or rhs_bias is not None or bool(normalized_fuse_act_params) or not zero_initialize
            )
        ):
            raise ValueError("rhs_scale, rhs_bias, fuse_act_params, and zero_initialize=False require grouped_matmulv3.")

        if platform is not None:
            is_cute = platform == "cute" and self.op_id == "grouped_matmul"
            be = Backend.ANY if platform == "xla" else (Backend.GPU if is_cute else cfg.backend)
            cute_ov = (
                {"block_m": 0, "block_n": 0, "block_k": 0, "num_warps": None, "num_stages": None} if is_cute else {}
            )
            cfg = replace(cfg, platform=platform, backend=be, **cute_ov)

        resolved_platform = self._resolve_platform(cfg)
        impl = self.get_impl(cfg)
        tiling = None
        # ``rhs`` is [num_groups, k, n] normally but [num_groups, n, k] when
        # transpose_rhs is set, so the output feature (n) is on a different axis.
        # Using the wrong axis produces a too-large ``tn`` tiling hint that fails
        # Mosaic lowering on TPU ("E2002 CompileTimeMosaicMisalignedBlockAndTiling")
        # for small-n transposed grouped matmuls.
        mSize, kSize = lhs.shape[0], lhs.shape[1]
        nSize = rhs.shape[1] if transpose_rhs else rhs.shape[2]
        if fuse_act is not None and (self.op_id == "grouped_matmulv3" or canonical_act in _GATED_FUSE_ACTS):
            nSize //= 2
        padded_size = 0

        if (cfg.bypass_xla_tiling and resolved_platform == "xla") or resolved_platform == Platform.CUTE:
            ...
        else:
            # Padding and the row tile come from the same (padded) shape; block_k/block_n <= 0 is the
            # "let the kernel's own tiler run" sentinel (tiling=None, grouped_matmulv3 only).
            lhs, existing_out, padded_size, tiling = pad_rows_and_tile(
                lhs,
                cfg,
                kSize,
                nSize,
                do_padding=do_padding,
                existing_out=existing_out,
            )

        impl_kwargs = dict(
            lhs=lhs,
            rhs=rhs,
            group_sizes=group_sizes,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            group_offset=group_offset,
            existing_out=existing_out,
            transpose_rhs=transpose_rhs,
            interpret=interpret,
            precision=precision,
        )
        if self.op_id == "grouped_matmulv3":
            if tiling is None and cfg.block_m > 0 and resolved_platform == "pallas":
                impl_kwargs["tiling"] = (min(cfg.block_m, lhs.shape[0]), 0, 0)
            impl_kwargs["rhs_scale"] = rhs_scale
            impl_kwargs["rhs_bias"] = rhs_bias
            impl_kwargs["fuse_act"] = fuse_act
            impl_kwargs["fuse_act_params"] = normalized_fuse_act_params
            impl_kwargs["zero_initialize"] = zero_initialize
            out = impl(**impl_kwargs)
        elif self.op_id == "grouped_matmul" and canonical_act is not None:
            if resolved_platform == Platform.CUTE:
                impl_kwargs["fuse_act"] = canonical_act
                out = impl(**impl_kwargs)
            else:
                out_dtype = jnp.dtype(preferred_element_type)
                impl_kwargs["preferred_element_type"], impl_kwargs["existing_out"] = jnp.float32, None
                out = _apply_fuse_act_f32(impl(**impl_kwargs), canonical_act).astype(out_dtype)
                if existing_out is not None:
                    out = (out.astype(jnp.float32) + existing_out.astype(out_dtype).astype(jnp.float32)).astype(
                        out_dtype
                    )
        else:
            out = impl(**impl_kwargs)
        if do_padding and padded_size > 0:
            out = out[:mSize]
        return out

    def heuristic_cfg(self, inv: Invocation[GroupedMatmulConfig, Array]) -> GroupedMatmulConfig:
        """Provide default configuration with block sizes.

        Selects balanced block sizes suitable for typical grouped matmul workloads.
        The default 128x128x128 tiling provides good cache utilization for most
        problem sizes.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            Default configuration with 128x128x128 blocks, 4 warps, 2 stages
        """
        return GroupedMatmulConfig(
            block_m=128,
            block_n=128,
            block_k=128,
            num_warps=4,
            num_stages=2,
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[GroupedMatmulConfig, Array]):
        """Generate candidate configurations for autotuning.

        Creates configurations with different block sizes to explore the
        performance space. Grouped matmul benefits from various tile sizes
        depending on group size distribution and matrix dimensions.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            List of candidate configurations

        """
        block_configs = [
            (128, 128, 128),
            (256, 256, 128),
            (512, 512, 128),
            (512, 512, 256),
            (512, 512, 512),
            (1024, 1024, 128),
            (1024, 1024, 256),
            (1024, 1024, 512),
            (1024, 1024, 1024),
        ]

        candidates = []
        for block_m, block_n, block_k in block_configs:
            candidates.append(
                GroupedMatmulConfig(
                    block_m=block_m,
                    block_n=block_n,
                    block_k=block_k,
                    num_warps=None,
                    num_stages=None,
                    platform="auto",
                    backend="any",
                )
            )

        return candidates

    def _should_use_cute_gpu(self, inv: Invocation[GroupedMatmulConfig, Array] | None) -> bool:
        """Return True when Blackwell SM100+ ``platform='auto'`` should default to CuTe."""
        if self.op_id != "grouped_matmul" or not _is_nvidia_gpu():
            return False
        dims = _local_problem_dims(inv)
        if dims is None:
            return False
        m_v, k_v, n_v, g_v, gs_len, lhs_dt, rhs_dt = dims
        kw = inv.kwargs if inv is not None else {}
        pref = kw.get("preferred_element_type", jnp.float32)
        out_dt = jnp.dtype(pref) if pref is not None else lhs_dt
        opts = {k: kw.get(k) for k in ("fuse_act", "existing_out", "group_offset")}
        opts.update(precision=kw.get("precision", jax.lax.Precision.DEFAULT), interpret=bool(kw.get("interpret", False)))
        return _cute_gmm_mod("auto", m_v, k_v, n_v, g_v, gs_len, lhs_dt, rhs_dt, out_dt, **opts) is not None

    def heuristic_cfg_gpu(self, inv: Invocation[GroupedMatmulConfig, Array]) -> GroupedMatmulConfig:
        """Route eligible Blackwell SM100+ workloads to CuTe and fall back cleanly to XLA/TileLang."""
        req = inv.kwargs.get("platform") if inv is not None else None
        if req == "xla":
            return _XLA_CFG
        if req == "cute" and self.op_id == "grouped_matmul":
            return _CUTE_CFG
        if req == "tilelang":
            return GroupedMatmulConfig(
                block_m=128, block_n=128, block_k=64, num_warps=4, num_stages=2, platform="tilelang", backend="gpu"
            )
        if req in (None, "auto") and self.op_id == "grouped_matmul":
            return _CUTE_CFG if self._should_use_cute_gpu(inv) else _XLA_CFG
        return self.heuristic_cfg(inv)

    def candidate_cfgs_gpu(self, inv: Invocation[GroupedMatmulConfig, Array]):
        """Generate GPU candidates for grouped matmul across CuTe, TileLang, and XLA."""
        inv_args = getattr(inv, "args", ()) or ()
        gs_arg = inv_args[2] if len(inv_args) >= 3 else inv.kwargs.get("group_sizes")
        if isinstance(gs_arg, jax.core.Tracer):
            return [self.heuristic_cfg_gpu(inv)]
        requested = inv.kwargs.get("platform", None)
        if requested == "cute" and self.op_id == "grouped_matmul":
            return [_CUTE_CFG]
        platforms = ("cute", "tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        tilelang_configs = [
            (64, 128, 64, 4, 2),
            (128, 64, 64, 4, 2),
            (128, 128, 32, 4, 2),
            (128, 128, 64, 4, 2),
            (128, 128, 64, 8, 3),
            (128, 256, 64, 8, 3),
            (256, 128, 64, 8, 3),
            (256, 128, 32, 8, 3),
            (256, 256, 64, 8, 3),
            (128, 128, 128, 4, 3),
        ]
        xla_configs = [
            (128, 128, 128),
            (128, 256, 128),
            (256, 256, 128),
            (256, 256, 256),
            (512, 512, 128),
            (512, 512, 256),
            (1024, 1024, 256),
        ]
        candidates: list[GroupedMatmulConfig] = []
        if "cute" in platforms and self._should_use_cute_gpu(inv):
            candidates.append(_CUTE_CFG)
        if "tilelang" in platforms:
            for block_m, block_n, block_k, num_warps, num_stages in tilelang_configs:
                candidates.append(
                    GroupedMatmulConfig(
                        block_m=block_m,
                        block_n=block_n,
                        block_k=block_k,
                        num_warps=num_warps,
                        num_stages=num_stages,
                        platform="tilelang",
                        backend="gpu",
                    )
                )
        if "xla" in platforms:
            for block_m, block_n, block_k in xla_configs:
                candidates.append(
                    GroupedMatmulConfig(
                        block_m=block_m,
                        block_n=block_n,
                        block_k=block_k,
                        num_warps=None,
                        num_stages=None,
                        platform="xla",
                        backend="any",
                    )
                )
        return candidates or self.candidate_cfgs(inv)

    def heuristic_cfg_tpu(self, inv: Invocation[GroupedMatmulConfig, Array]) -> GroupedMatmulConfig:
        """Default TPU config: XLA ``ragged_dot`` with its own tiler (no tiling hint).

        On TPU the unhinted XLA tiler outperforms fixed Pallas and XLA tiles,
        forward and backward, from decode to training row counts. Explicit
        ``platform="pallas"`` requests keep the block sizes below. The v2/v3
        Pallas-only variants keep their generic default.
        """
        if self.op_id == "grouped_matmulv3":
            return GroupedMatmulConfig(
                block_m=128,
                block_n=0,
                block_k=0,
                num_warps=None,
                num_stages=None,
                platform="auto",
                backend="any",
            )
        if self.op_id != "grouped_matmul":
            return self.heuristic_cfg(inv)
        return GroupedMatmulConfig(
            block_m=128,
            block_n=128,
            block_k=128,
            num_warps=None,
            num_stages=None,
            platform="xla",
            backend="any",
            bypass_xla_tiling=True,
        )

    def candidate_cfgs_tpu(self, inv: Invocation[GroupedMatmulConfig, Array]):
        """Generate TPU candidates for Pallas and XLA grouped matmul."""
        block_configs = [
            (128, 128, 128),
            (256, 256, 128),
            (512, 512, 128),
            (512, 512, 256),
            (1024, 1024, 256),
        ]
        native = [self.heuristic_cfg_tpu(inv)] if self.op_id == "grouped_matmul" else []
        return native + [
            GroupedMatmulConfig(
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                num_warps=None,
                num_stages=None,
                platform=platform,
                backend=backend,
            )
            for platform, backend in (("pallas", "tpu"), ("xla", "any"))
            for block_m, block_n, block_k in block_configs
        ]


_grouped_matmul_executor: Executor[GroupedMatmulConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("grouped-matmul"),
    )
)


def grouped_matmul(
    lhs: Float[Array, "m k"],
    rhs: (
        Float[Array, "num_groups k n"]
        | Float[Array, "num_groups n k"]
        | Int[Array, "num_groups k n"]
        | Int[Array, "num_groups n k"]
    ),
    group_sizes: Int[Array, "num_groups_or_shards"],
    group_offset: Int[Array, "..."] | None = None,
    existing_out: Float[Array, "m out_n"] | None = None,
    /,
    *,
    preferred_element_type: DTypeLike = jnp.float32,
    rhs_scale: Float[Array, "num_groups num_blocks 1 n"] | None = None,
    rhs_bias: Float[Array, "num_groups 1 n"] | None = None,
    transpose_rhs: bool = False,
    interpret: bool = False,
    do_padding: bool = True,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
    fuse_act: str | None = None,
    fuse_act_params: tuple[float, ...] = (),
    zero_initialize: bool = True,
    use_v2: bool = False,
    use_v3: bool = False,
    out_shard_callback: Callable[[Float[Array, "m out_n"]], Float[Array, "m out_n"]] | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: GroupedMatmulConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "m out_n"]:
    """Execute grouped matrix multiplication with automatic optimization.

    Performs efficient batched matrix multiplication with variable group sizes,
    optimised for Mixture-of-Experts routing where different token groups are
    multiplied by different weight matrices.

    Tiling is derived automatically from ``cfg.block_m``, ``cfg.block_n``,
    and ``cfg.block_k`` (or the autotuned equivalent). LHS rows are optionally
    padded to ``block_m`` alignment before calling the kernel and trimmed
    from the output afterwards.

    Args:
        lhs: Left-hand side activation matrix [m, k], where
            ``m = sum(group_sizes)``.
        rhs: Right-hand side grouped weight matrices.
            Shape ``[num_groups, k, n]`` normally, or ``[num_groups, n, k]``
            when ``transpose_rhs=True``.
        group_sizes: Number of rows in ``lhs`` belonging to each group.
            Shape ``[num_groups]``.  Must sum to ``m``.
        group_offset: Optional scalar index of the first active group.
            Used for partial computation over a subset of groups.
        existing_out: Optional pre-allocated output buffer [m, n] to
            accumulate results into instead of allocating fresh storage.
        preferred_element_type: Dtype for the accumulator/output
            (default: ``jnp.float32``).
        rhs_scale: Per-block dequantisation scale used by ``grouped_matmulv3``
            only.  Shape ``[num_groups, num_blocks, 1, n]``.
            Raises ``ValueError`` if passed to v1/v2.
        rhs_bias: Per-group bias added after the matmul, used by
            ``grouped_matmulv3`` only.  Shape ``[num_groups, 1, n]``.
            Raises ``ValueError`` if passed to v1/v2.
        transpose_rhs: If True, ``rhs`` is stored as ``[num_groups, n, k]``
            and will be transposed before the matmul (default: False).
        interpret: Run in Pallas interpreted mode for debugging (default: False).
        do_padding: Pad ``lhs`` rows to ``block_m`` alignment before the
            kernel call and strip padding from the output (default: True).
        precision: JAX matmul precision (default: ``Precision.DEFAULT``).
        fuse_act: Optional fused gated activation name for ``grouped_matmulv3``
            (``"silu"``, ``"gelu"``, ``"swigluoai"``, or ``"situ"``).
        fuse_act_params: Optional tuple of float parameters for parameterized
            fused activations (e.g. ``(beta, linear_beta)`` for ``"situ"``).
        zero_initialize: Zero inactive output rows in ``grouped_matmulv3``.
        use_v2: Use ``grouped_matmulv2`` kernel (default: False).
        use_v3: Use ``grouped_matmulv3`` kernel with ``rhs_scale``/``rhs_bias``
            support (default: False).  Mutually exclusive with ``use_v2``.
        out_shard_callback: Optional function applied to the output shard
            inside ``shard_map`` before returning.
        platform: Force a specific platform
            (``"triton"``, ``"pallas"``, ``"cuda"``, ``"xla"``, ``"auto"``).
        cfg: Optional ``GroupedMatmulConfig`` override.
        mesh: JAX device mesh for ``shard_map`` distributed execution.
        in_specs: Input partition specs for ``shard_map``.
        out_specs: Output partition spec for ``shard_map``.

    Returns:
        Matrix multiplication result [m, n].

    Raises:
        ValueError: If both ``use_v2`` and ``use_v3`` are True, or if
            ``rhs_scale``/``rhs_bias`` are passed to a v1/v2 kernel.

    Example:
        >>> lhs = jnp.ones((100, 64))          # 100 tokens, 64 features
        >>> rhs = jnp.ones((4, 64, 128))        # 4 experts, 64→128
        >>> group_sizes = jnp.array([30, 25, 25, 20])
        >>>
        >>> out = grouped_matmul(lhs, rhs, group_sizes)            # [100, 128]
        >>>
        >>> rhs_t = jnp.ones((4, 128, 64))
        >>> out = grouped_matmul(lhs, rhs_t, group_sizes, transpose_rhs=True)
        >>>
        >>> out = grouped_matmul(lhs, rhs, group_sizes, existing_out=prev_out)
        >>>
        >>> out = grouped_matmul(lhs, rhs, group_sizes, platform="pallas")
    """

    if use_v2 and use_v3:
        raise ValueError("use_v2 and use_v3 are mutually exclusive.")

    version = 3 if use_v3 else 2 if use_v2 else 1
    if version == 1 and cfg is not None:
        cfg_p = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        if cfg_p == Platform.CUTE:
            platform = "cute" if platform is None else platform
            cfg = {**cfg, "platform": "auto"} if isinstance(cfg, dict) else replace(cfg, platform="auto")

    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    return _grouped_matmul_executor(
        GroupedMatmul(version=version),
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        preferred_element_type=preferred_element_type,
        group_offset=group_offset,
        existing_out=existing_out,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        transpose_rhs=transpose_rhs,
        interpret=interpret,
        do_padding=do_padding,
        precision=precision,
        fuse_act=fuse_act,
        fuse_act_params=tuple(float(p) for p in (fuse_act_params or ())),
        zero_initialize=zero_initialize,
        out_shard_callback=out_shard_callback,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


class GroupedMatmulChannelwise(Kernel[GroupedMatmulConfig, Array]):
    """Explicit CHANNELWISE dispatch using the standard kernel/executor contract."""

    def __init__(self):
        super().__init__(op_id="grouped_matmul_channelwise")

    def get_impl(self, cfg: GroupedMatmulConfig):
        return kernel_registry.get(self.op_id, platform=cfg.platform, backend=cfg.backend)

    def heuristic_cfg(self, inv):
        return GroupedMatmulConfig(block_m=128, block_k=128, block_n=128, platform="xla", backend="any")

    def candidate_cfgs(self, inv):
        return [self.heuristic_cfg(inv)]

    def run(
        self,
        lhs,
        codes,
        scales,
        group_sizes,
        *,
        activation_bits=16,
        preferred_element_type=jnp.bfloat16,
        tiling=None,
        mask_padding=True,
        lhs_scale=None,
        packed_pair_width=None,
        cfg: GroupedMatmulConfig,
    ):
        extra = {} if lhs_scale is None else {"lhs_scale": lhs_scale}
        if packed_pair_width is not None:
            extra["packed_pair_width"] = int(packed_pair_width)
        return self.get_impl(cfg)(
            lhs,
            codes,
            scales,
            group_sizes,
            activation_bits=activation_bits,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            mask_padding=mask_padding,
            **extra,
        )


_grouped_matmul_channelwise_executor = Executor(
    ConfigSelectorChain(cache=ConfigCache(), policy=AutotunePolicy(allow_autotune=False))
)


def grouped_matmul_channelwise(
    lhs: Array,
    codes: Array,
    scales: Array,
    group_sizes: Array,
    *,
    activation_bits: int = 16,
    preferred_element_type: DTypeLike = jnp.bfloat16,
    tiling: tuple[int, int, int] | None = None,
    platform: Literal["xla", "pallas"] = "xla",
    mask_padding: bool = True,
    lhs_scale: Array | None = None,
    packed_pair_width: int | None = None,
) -> Array:
    """Explicit W4A16/W8A16/W4A4/W8A8 CHANNELWISE grouped matmul.

    ``packed_pair_width=W`` (forward only, bfloat16 output) returns the output's
    bits as int32 ``[M * N / 256, 128]`` in the ``moe_row_gather_sum_packed``
    layout; with ``W`` from :func:`grouped_matmul_channelwise_packed_pair_width`
    the TPU Pallas A8 slab kernel writes it from its epilogue.

    With ``lhs_scale[M,1]`` (A8, forward only) ``lhs`` holds the int8 codes of
    :func:`grouped_matmul_channelwise_quantize_rows`, e.g. token rows quantized
    once before a dispatch gather; the result equals the float-``lhs`` call's
    bit for bit.

    Codes are signed int4/int8 [E,K,N], scales floating [E,1,N], lhs [M,K].
    Group sizes [E] must be nonnegative and sum to at most M. Empty groups
    and unassigned trailing padding rows are valid; padding outputs are zero.
    A16 performs no activation quantization. A4 requires int4 codes; A8 also
    accepts int4 codes via exact upcast. Output defaults to bf16.
    Integer codes are frozen; activation AD uses a represented-weight STE,
    while scale AD uses the actual forward (possibly quantized) activations.
    ``platform='xla'`` remains the default for every mode. Explicit
    ``platform='pallas'`` streams integer weights on TPU and requires BF16
    input. A16 accumulates in FP32; A4/A8 use row quantization followed by
    INT8 arithmetic with INT32 accumulation. A4 values are widened exactly;
    RHS INT4 storage remains packed in HBM. Scales apply after the dot.
    Tiling is (M,K,N): an XLA hint or explicit Pallas tiles. A16 uses full K
    on measured decode matrix families; A4/A8 choose M=32 and full K subject
    to the RHS buffer budget, and A8 with int8 codes streams one whole
    128-aligned (K, N) expert slab that fits 2 MiB, with both scales applied
    in the kernel, at up to 81,920 rows for any expert count, with a row tile
    chosen from the rows per expert (:func:`grouped_matmul_channelwise_slab_tiles`).
    Explicit tiles override these heuristics.
    ``mask_padding=False`` lets the rows past ``sum(group_sizes)`` be
    unspecified (possibly non-finite; forward use only, for consumers that
    never read them): the Pallas A8 slab path then writes its output dtype
    from the kernel and skips the tail mask and cast pass. Routed rows are
    unchanged.
    Pallas AD uses the XLA reference for activation/scale derivatives and
    may materialize floating weights: no backward memory saving is promised.
    There is no automatic mode or platform selection.
    """
    if platform not in ("xla", "pallas"):
        raise ValueError("platform must be 'xla' or 'pallas'")
    kernel = GroupedMatmulChannelwise()
    cfg = (
        kernel.heuristic_cfg(None)
        if platform == "xla"
        else GroupedMatmulConfig(
            block_m=16,
            block_k=512,
            block_n=1024,
            platform="pallas",
            backend="tpu",
        )
    )
    return _grouped_matmul_channelwise_executor(
        kernel,
        lhs=lhs,
        codes=codes,
        scales=scales,
        group_sizes=group_sizes,
        activation_bits=activation_bits,
        preferred_element_type=preferred_element_type,
        tiling=tiling,
        mask_padding=bool(mask_padding),
        _cfg=cfg,
        **({} if lhs_scale is None else {"lhs_scale": lhs_scale}),
        **({} if packed_pair_width is None else {"packed_pair_width": int(packed_pair_width)}),
    )


def grouped_matmul_channelwise_packed_pair_width(
    rows: int,
    codes_shape: tuple[int, int, int],
    codes_dtype: DTypeLike,
    *,
    activation_bits: int,
) -> int | None:
    """Pair width at which the TPU Pallas A8 slab path writes ``packed_pair_width`` output itself, or ``None``.

    The per-TensorCore output-column tile of the whole-slab kernel (:func:`grouped_matmul_channelwise_slab_tiles`).
    """
    import importlib

    impl = importlib.import_module("ejkernel.kernels._pallas.tpu.grouped_matmul_channelwise._interface")
    e, k, n = (int(d) for d in codes_shape)
    return impl.packed_pair_width_for(int(rows), int(activation_bits), e, k, n, jnp.dtype(codes_dtype))


def grouped_matmul_channelwise_quantize_rows(x: Array, activation_bits: int = 8) -> tuple[Array, Array]:
    """Row quantization of :func:`grouped_matmul_channelwise`'s A8 path, for rows quantized before a gather.

    Per row: an absmax (a max, so any reduction order gives the same value), then elementwise divide, round to
    nearest even and clip. Gathering rows of the result therefore equals quantizing the gathered rows bit for bit.

    Args:
        x: Floating rows ``[M, K]``.
        activation_bits: Activation bits; only ``8`` is supported.

    Returns:
        ``(codes int8 [M, K], scale float32 [M, 1])`` for ``grouped_matmul_channelwise(..., lhs_scale=scale)``.

    Raises:
        ValueError: ``activation_bits`` is not 8 or ``x`` is not a floating ``[M, K]`` array.
    """
    from ejkernel.kernels._xla.quantized_matmul._integer_quantization import quantize_rows

    if activation_bits != 8 or x.ndim != 2 or not jnp.issubdtype(x.dtype, jnp.floating):
        raise ValueError("expected floating rows [M, K] and activation_bits=8")
    # The barrier keeps ``x`` rounded to its own dtype. Without it XLA may fold an upstream f32 -> bf16 cast into the
    # quantization's bf16 -> f32 cast (excess precision), which never happens to the materialized rows the entry reads.
    codes, scale = quantize_rows(jax.lax.optimization_barrier(x), activation_bits)
    return codes.astype(jnp.int8), scale.astype(jnp.float32)


def grouped_matmul_channelwise_slab_tiles(
    rows: int,
    codes_shape: tuple[int, int, int],
    codes_dtype: DTypeLike,
    *,
    activation_bits: int,
) -> tuple[int, int, int] | None:
    """The whole-slab ``(tile_m, K, N)`` tiles of :func:`grouped_matmul_channelwise`'s TPU Pallas entry, or ``None``.

    The rule ``platform='pallas'`` applies when ``tiling`` is not given: A8 activations with int8 or int4 codes whose
    128-aligned ``(K, N)`` expert slab fits one 2 MiB RHS buffer at the codes' bit width, at up to 81,920 rows, for any
    expert count; the row tile follows the rows per expert. Pure shape policy: it queries no device.

    Args:
        rows: Rows of ``lhs`` (``M``).
        codes_shape: ``(E, K, N)`` of the expert codes.
        codes_dtype: Dtype of the codes.
        activation_bits: Activation precision of the call (4, 8 or 16).

    Returns:
        ``(tile_m, K, N)`` when the entry streams one whole slab per expert, else ``None`` (it streams partial slabs).
    """
    import importlib

    impl = importlib.import_module("ejkernel.kernels._pallas.tpu.grouped_matmul_channelwise._interface")
    e, k, n = (int(d) for d in codes_shape)
    return impl._a8_slab_tiles(int(rows), int(activation_bits), e, k, n, jnp.dtype(codes_dtype))


def grouped_matmul_channelwise_pallas_tiles(
    rows: int,
    codes_shape: tuple[int, int, int],
    codes_dtype: DTypeLike,
    *,
    activation_bits: int,
) -> tuple[int, int, int] | None:
    """Tiles of the measured-fast TPU Pallas path of :func:`grouped_matmul_channelwise` for a call, or ``None``.

    One rule per activation width, from the weight shape, the codes' bit width (``jax.dtypes.itemsize_bits``),
    128-alignment, the 2 MiB RHS buffer and row bounds only, for any expert count: A8 (int8 or int4 codes) the
    whole-slab tiles of :func:`grouped_matmul_channelwise_slab_tiles`; A16 full-K tiles with the widest 128-multiple
    ``N`` tile that divides ``N`` and fits the buffer, at up to 12,288 rows; A4 (int4 codes) the streaming tiles at up
    to 128 and at 1,280 ... 81,920 rows. A caller that chooses the platform per call asks this, so its selection and the
    kernel's tiles follow one rule. Pure shape policy: it queries no device.

    Args:
        rows: Rows of ``lhs`` (``M``).
        codes_shape: ``(E, K, N)`` of the expert codes.
        codes_dtype: Dtype of the codes.
        activation_bits: Activation precision of the call (4, 8 or 16).

    Returns:
        ``(tile_m, tile_k, tile_n)`` when the Pallas entry has a measured-fast path for the call, else ``None``.
    """
    import importlib

    impl = importlib.import_module("ejkernel.kernels._pallas.tpu.grouped_matmul_channelwise._interface")
    e, k, n = (int(d) for d in codes_shape)
    return impl._pallas_path_tiles(int(rows), int(activation_bits), e, k, n, jnp.dtype(codes_dtype))


def grouped_matmul_w8a8(
    lhs: Array,
    rhs_codes: Array,
    rhs_scales: Array,
    group_sizes: Array,
    *,
    preferred_element_type: jnp.dtype = jnp.bfloat16,
    tiling: tuple[int, int, int] | None = None,
) -> Array:
    """Grouped matmul with int8 weights and runtime-int8 activations.

    Resolves the ``grouped_matmul_w8a8`` kernel from the registry (XLA-only
    by design: TPU's native int8 ragged_dot custom call keeps its
    near-roofline expert-streaming pipeline while halving weight HBM
    traffic, so no Pallas variant is needed on the critical path).

    Args:
        lhs: Activations ``[m, k]``, rows sorted by group.
        rhs_codes: Per-group int8 weight codes ``[num_groups, k, n]``.
        rhs_scales: Per-group per-channel float32 scales ``[num_groups, 1, n]``.
        group_sizes: Rows per group ``[num_groups]`` int32.
        preferred_element_type: Output dtype.
        tiling: Optional ``(tm, tk, tn)`` hint forwarded as XLA metadata.

    Returns:
        Output ``[m, n]``.
    """
    from ejkernel.kernels._registry import Platform

    impl = kernel_registry.get("grouped_matmul_w8a8", platform=Platform.XLA, backend=Backend.ANY)
    return impl(
        lhs,
        rhs_codes,
        rhs_scales,
        group_sizes,
        preferred_element_type=preferred_element_type,
        tiling=tiling,
    )


def _cute_gmm_mod(plat: str | None, m: int, k: int, n: int, g: int, gs_len: int, dt_a, dt_b, out_dt, **opts):
    if plat not in (None, "auto", "cute") or not (has_cute_ffi_support() and jax.default_backend() == "gpu"):
        return None
    try:
        mod = import_module("ejkernel.kernels._cute.grouped_matmul")
        if mod.is_cute_grouped_matmul_eligible(
            m, k, n, g, gs_len, dt_a, dt_b, out_dt, require_large_m=(plat in (None, "auto")), **opts
        ):
            return mod
    except Exception:
        if plat == "cute":
            raise
    return None


def grouped_matmul_drhs(
    lhs: Float[Array, "m k"],
    dout: Float[Array, "m n"],
    group_sizes: Int[Array, "num_groups_or_shards"],
    *,
    num_groups: int,
    transpose_rhs: bool = False,
    preferred_element_type: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
    platform: Literal["cute", "triton", "tilelang", "pallas", "xla", "auto"] | None = None,
) -> Array:
    """Compute grouped weight gradient ``dRHS[g] = LHS[g]^T @ dY[g]`` via Blackwell CuTe or XLA."""
    out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
    eff_prec = jax.lax.Precision.DEFAULT if precision is None else precision
    m, k, n, g = int(lhs.shape[0]), int(lhs.shape[1]), int(dout.shape[1]), int(num_groups)
    plat = None if platform is None else str(platform).strip().lower()
    if (
        mod := _cute_gmm_mod(
            plat, m, k, n, g, int(group_sizes.shape[0]), lhs.dtype, dout.dtype, jnp.bfloat16, precision=eff_prec
        )
    ) is not None:
        try:
            res = mod.grouped_matmul_cute_drhs(lhs, dout, group_sizes, num_groups=g, transpose_rhs=bool(transpose_rhs))
            return res if jnp.dtype(res.dtype) == out_dtype else res.astype(out_dtype)
        except Exception:
            if plat == "cute":
                raise
    gs, (x_in, y_in) = jnp.asarray(group_sizes, dtype=jnp.int32)[:g], ((dout, lhs) if transpose_rhs else (lhs, dout))
    dnums = jax.lax.RaggedDotDimensionNumbers((((0,), (0,)), ((), ())), (0,), ())
    return jax.lax.ragged_dot_general(x_in, y_in, gs, dnums, precision=eff_prec, preferred_element_type=out_dtype)


def grouped_matmul_down_bwd_fused(
    g_sorted: Float[Array, "m k"],
    wd_kernel: Float[Array, "num_groups k n"] | Float[Array, "num_groups n k"],
    group_sizes: Int[Array, "num_groups_or_shards"],
    h: Float[Array, "m n"],
    w_sorted: Float[Array, "m"],
    *,
    transpose_rhs: bool = True,
    dh_act_bwd: Literal["relu2"] | None = None,
    preferred_element_type: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
    platform: Literal["cute", "triton", "tilelang", "pallas", "xla", "auto"] | None = None,
) -> tuple[Array, Array, Array]:
    """Compute fused MoE down-projection backward ``(dh, h_scaled, dw_sorted)`` via Blackwell CuTe or XLA."""
    dh_act = None if dh_act_bwd is None else str(dh_act_bwd).strip().lower()
    if dh_act not in (None, "relu2"):
        raise ValueError(f"Unsupported dh_act_bwd={dh_act_bwd!r}; expected None or 'relu2'.")
    out_dtype = jnp.dtype(h.dtype if preferred_element_type is None else preferred_element_type)
    eff_prec = jax.lax.Precision.DEFAULT if precision is None else precision
    m, k, g = int(g_sorted.shape[0]), int(g_sorted.shape[1]), int(wd_kernel.shape[0])
    n = int(wd_kernel.shape[1] if transpose_rhs else wd_kernel.shape[2])
    plat = None if platform is None else str(platform).strip().lower()
    ok_h = jnp.dtype(h.dtype) == jnp.bfloat16 and tuple(h.shape) == (m, n) and tuple(w_sorted.shape) == (m,)
    mod = (
        _cute_gmm_mod(
            plat,
            m,
            k,
            n,
            g,
            int(group_sizes.shape[0]),
            g_sorted.dtype,
            wd_kernel.dtype,
            jnp.bfloat16,
            precision=eff_prec,
        )
        if ok_h
        else None
    )
    if mod is not None:
        try:
            dh, hs, dw = mod.grouped_matmul_cute_down_bwd_fused(
                g_sorted, wd_kernel, group_sizes, h, w_sorted, transpose_rhs=bool(transpose_rhs), dh_act_bwd=dh_act
            )
            return dh.astype(out_dtype), hs.astype(out_dtype), dw
        except Exception:
            if plat == "cute":
                raise
    u = grouped_matmul(
        g_sorted,
        wd_kernel,
        group_sizes,
        preferred_element_type=out_dtype,
        transpose_rhs=bool(transpose_rhs),
        precision=eff_prec,
        platform=("xla" if plat in ("xla", "cute") else plat),
    )
    assigned = jnp.minimum(jnp.int32(m), jnp.sum(jnp.asarray(group_sizes, dtype=jnp.int32)[:g]))
    valid = jnp.arange(m, dtype=jnp.int32) < assigned
    u_f32, h_f32 = u.astype(jnp.float32), h.astype(jnp.float32)
    w_f32 = jnp.where(valid, w_sorted.astype(jnp.float32), jnp.float32(0.0))
    dw = jnp.where(valid, jnp.sum(u_f32 * h_f32, axis=-1), jnp.float32(0.0))
    dh_f32 = (
        w_f32[:, None] * u_f32 * (2.0 * jnp.sqrt(jnp.maximum(h_f32, jnp.float32(0.0))) if dh_act == "relu2" else 1.0)
    )
    dh = jnp.where(valid[:, None], dh_f32, jnp.float32(0.0)).astype(out_dtype)
    hs = jnp.where(valid[:, None], w_f32[:, None] * h_f32, jnp.float32(0.0)).astype(out_dtype)
    return dh, hs, dw
