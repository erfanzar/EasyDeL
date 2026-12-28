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

"""Public operation wrapper for packed/ragged Mamba-2 (SSM-2) inference.

Fuses ragged causal depthwise conv1d + bias + SiLU, discretization (``dt``
softplus + clip), Mamba-2 SSD recurrence over pooled ``ssm_state`` slots,
and optional grouped ``RMSNormGated`` output normalization directly on flat
``[total_tokens, ...]`` packed eSurge streams without materializing a 4D
``[num_rows, seq_len, num_heads, head_dim]`` scatter grid.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from ejkernel.callib import hash_fn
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

from ..base import detect_platform
from .configs import BaseOperationConfig

_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@functools.lru_cache(maxsize=1)
def _tilelang_runtime_available() -> bool:
    """Return whether TileLang FFI can execute in the active environment."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


@dataclass
class RaggedSSM2Config(BaseOperationConfig):
    """Configuration for packed/ragged Mamba-2 (SSM-2) inference.

    Args:
        chunk_size: Execution chunk size for Tensor-Core varlen SSD (default ``64``).
        platform: Target execution platform (``tilelang``/``xla``/``auto``).
        backend: Hardware backend selector (default ``"any"``).
    """

    chunk_size: int = 64

    __hash__ = hash_fn


class RaggedSSM2(Kernel[RaggedSSM2Config, tuple[Array, Array, Array]]):
    """Executor-driven wrapper for packed/ragged Mamba-2 (SSM-2) inference.

    Dispatches to native TileLang GPU kernels (specialized single-step decode
    and Tensor-Core virtual-chunk varlen SSD) on NVIDIA GPUs and falls back
    cleanly to the portable XLA reference everywhere else.
    """

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="ragged_ssm2"``."""
        super().__init__(op_id="ragged_ssm2")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]) -> bool:
        """Return whether the TileLang GPU backend supports this invocation."""
        if not _tilelang_runtime_available():
            return False
        for idx, name in (
            (0, "conv_in"),
            (1, "dt_raw"),
            (2, "gate"),
            (3, "conv_state"),
            (4, "ssm_state"),
            (5, "conv_weight"),
            (6, "conv_bias"),
            (7, "A_log"),
            (8, "D"),
            (9, "dt_bias"),
            (10, "norm_weight"),
            (-1, "projected_in_proj"),
        ):
            arr = inv.kwargs.get(name)
            if arr is None and idx >= 0 and len(inv.args) > idx:
                arr = inv.args[idx]
            raw_dtype = getattr(arr, "dtype", None)
            if raw_dtype is not None and jnp.dtype(raw_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        return True

    def get_impl(self, cfg: RaggedSSM2Config):
        """Resolve the backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.ragged_ssm2")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and _tilelang_runtime_available()
            and jax.default_backend() == "gpu"
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.ragged_ssm2")
        platform = detect_platform(self.op_id, requested)
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        conv_in: Float[Array, "num_tokens conv_dim"] | None,
        dt_raw: Float[Array, "num_tokens num_heads"] | None,
        gate: Float[Array, "num_tokens intermediate_size"] | None,
        conv_state: Float[Array, "num_slots conv_dim d_conv_state"],
        ssm_state: Float[Array, "num_slots num_heads head_dim ssm_state_size"],
        conv_weight: Float[Array, "conv_dim d_conv_kernel"] | Float[Array, "d_conv_kernel conv_dim"],
        conv_bias: Float[Array, "conv_dim"] | None,
        A_log: Float[Array, "num_heads"],
        D: Float[Array, "num_heads"],
        dt_bias: Float[Array, "num_heads"] | None,
        norm_weight: Float[Array, "intermediate_size"] | None,
        query_start_loc: Int[Array, "num_requests_plus_1"],
        state_indices: Int[Array, "num_requests"],
        distribution: Int[Array, "three"],
        *,
        n_groups: int,
        head_dim: int,
        ssm_state_size: int,
        d_conv: int = 4,
        time_step_limit: tuple[float, float] | None = None,
        norm_eps: float = 1e-5,
        norm_n_groups: int | None = None,
        norm_before_gate: bool = False,
        is_decode: bool = False,
        chunk_size: int | None = None,
        projected_in_proj: Float[Array, "num_tokens proj_dim"] | None = None,
        proj_offsets: tuple[int, int, int] | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: RaggedSSM2Config,
        **_,
    ) -> tuple[
        Float[Array, "num_tokens intermediate_size"],
        Float[Array, "num_slots conv_dim d_conv_state"],
        Float[Array, "num_slots num_heads head_dim ssm_state_size"],
    ]:
        """Execute packed/ragged Mamba-2 inference on the selected backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = RaggedSSM2Config(
                chunk_size=cfg.chunk_size,
                platform=platform,
                backend=resolved_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            conv_in,
            dt_raw,
            gate,
            conv_state,
            ssm_state,
            conv_weight,
            conv_bias,
            A_log,
            D,
            dt_bias,
            norm_weight,
            query_start_loc,
            state_indices,
            distribution,
            n_groups=int(n_groups),
            head_dim=int(head_dim),
            ssm_state_size=int(ssm_state_size),
            d_conv=int(d_conv),
            time_step_limit=time_step_limit,
            norm_eps=float(norm_eps),
            norm_n_groups=None if norm_n_groups is None else int(norm_n_groups),
            norm_before_gate=bool(norm_before_gate),
            is_decode=bool(is_decode),
            chunk_size=int(chunk_size if chunk_size is not None else cfg.chunk_size),
            projected_in_proj=projected_in_proj,
            proj_offsets=None if proj_offsets is None else tuple(int(v) for v in proj_offsets),
        )

    def heuristic_cfg(self, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]) -> RaggedSSM2Config:
        """Return default portable heuristic configuration."""
        cs = int(inv.kwargs.get("chunk_size") or 64)
        return RaggedSSM2Config(chunk_size=cs, platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]) -> RaggedSSM2Config:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA otherwise)."""
        cs = int(inv.kwargs.get("chunk_size") or 64)
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return RaggedSSM2Config(chunk_size=cs, platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return RaggedSSM2Config(chunk_size=cs, platform="tilelang", backend="gpu")
        return RaggedSSM2Config(chunk_size=cs, platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]) -> list[RaggedSSM2Config]:
        """Return default candidate list."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]
    ) -> list[RaggedSSM2Config]:
        """Return GPU autotuning candidates (TileLang chunk sizes + XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        is_decode = bool(inv.kwargs.get("is_decode", False))
        cs = int(inv.kwargs.get("chunk_size") or 64)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[RaggedSSM2Config] = []
        if "tilelang" in platforms:
            if is_decode:
                candidates.append(RaggedSSM2Config(chunk_size=cs, platform="tilelang", backend="gpu"))
            else:
                for cand_cs in (64, 32):
                    candidates.append(RaggedSSM2Config(chunk_size=cand_cs, platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(RaggedSSM2Config(chunk_size=cs, platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(
        self, inv: Invocation[RaggedSSM2Config, tuple[Array, Array, Array]]
    ) -> list[RaggedSSM2Config]:
        """Return TPU candidates (XLA fallback)."""
        cs = int(inv.kwargs.get("chunk_size") or 64)
        return [RaggedSSM2Config(chunk_size=cs, platform="xla", backend="any")]

    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs


_executor: Executor[RaggedSSM2Config, tuple[Array, Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("ragged_ssm2", cfg_type=RaggedSSM2Config),
    )
)


def ragged_ssm2(
    conv_in: Float[Array, "num_tokens conv_dim"] | None,
    dt_raw: Float[Array, "num_tokens num_heads"] | None,
    gate: Float[Array, "num_tokens intermediate_size"] | None,
    conv_state: Float[Array, "num_slots conv_dim d_conv_state"],
    ssm_state: Float[Array, "num_slots num_heads head_dim ssm_state_size"],
    conv_weight: Float[Array, "conv_dim d_conv_kernel"] | Float[Array, "d_conv_kernel conv_dim"],
    conv_bias: Float[Array, "conv_dim"] | None,
    A_log: Float[Array, "num_heads"],
    D: Float[Array, "num_heads"],
    dt_bias: Float[Array, "num_heads"] | None,
    norm_weight: Float[Array, "intermediate_size"] | None,
    query_start_loc: Int[Array, "num_requests_plus_1"],
    state_indices: Int[Array, "num_requests"],
    distribution: Int[Array, "three"],
    *,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    d_conv: int = 4,
    time_step_limit: tuple[float, float] | None = None,
    norm_eps: float = 1e-5,
    norm_n_groups: int | None = None,
    norm_before_gate: bool = False,
    is_decode: bool = False,
    chunk_size: int = 64,
    projected_in_proj: Float[Array, "num_tokens proj_dim"] | None = None,
    proj_offsets: tuple[int, int, int] | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RaggedSSM2Config | None = None,
) -> tuple[
    Float[Array, "num_tokens intermediate_size"],
    Float[Array, "num_slots conv_dim d_conv_state"],
    Float[Array, "num_slots num_heads head_dim ssm_state_size"],
]:
    """Execute packed/ragged Mamba-2 (SSM-2) inference through the eJKernel stack.

    Args:
        conv_in: Packed pre-conv ``[x | B | C]`` stream, shape
            ``(num_tokens, conv_dim)``, or ``None`` when ``projected_in_proj``
            supplies it directly.
        dt_raw: Raw pre-softplus time step inputs, shape ``(num_tokens, num_heads)``,
            or ``None`` when ``projected_in_proj`` supplies it directly.
        gate: Optional output gate tensor ``(num_tokens, intermediate_size)``.
        conv_state: Per-slot rolling convolution state pool, shape
            ``(num_slots, conv_dim, d_conv)``.
        ssm_state: Per-slot SSM recurrent state pool, shape
            ``(num_slots, num_heads, head_dim, ssm_state_size)``.
        conv_weight: Depthwise convolution weights, shape ``(conv_dim, d_conv)``
            or coalesced ``(d_conv, conv_dim)``.
        conv_bias: Optional depthwise convolution bias, shape ``(conv_dim,)``.
        A_log: Per-head log-space decay parameter ``(num_heads,)``.
        D: Per-head skip connection weight, shape ``(num_heads,)``.
        dt_bias: Optional per-head bias added to ``dt_raw`` before softplus.
        norm_weight: Optional grouped ``RMSNormGated`` scale weight.
        query_start_loc: Cumulative CSR token offsets, shape ``(num_requests + 1,)``.
        state_indices: Request-to-slot mapping, shape ``(num_requests,)``.
        distribution: ``(decode_end, prefill_end, mixed_end)`` int32 triple.
        n_groups: Number of ``B``/``C`` groups.
        head_dim: Per-head channel width ``P``.
        ssm_state_size: SSM state dimension ``N``.
        d_conv: Convolution window width (default ``4``).
        time_step_limit: Optional ``(min_dt, max_dt)`` clip applied to ``dt``.
        norm_eps: Epsilon for grouped ``RMSNormGated`` (default ``1e-5``).
        norm_n_groups: Number of norm groups (defaults to ``n_groups`` when ``None``).
        norm_before_gate: Whether to apply RMSNorm before gating.
        is_decode: If ``True``, run the single-step decode fast path.
        chunk_size: Tensor-Core SSD chunk size (default ``64``).
        projected_in_proj: Optional packed ``in_proj`` output
            ``(num_tokens, proj_dim)`` read zero-copy at ``proj_offsets``.
        proj_offsets: Optional ``(gate_offset, conv_offset, dt_offset)`` column
            offsets into ``projected_in_proj`` (``gate_offset < 0`` disables
            gating).
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`RaggedSSM2Config`.

    Returns:
        Tuple ``(output, updated_conv_state, updated_ssm_state)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    return _executor(
        RaggedSSM2(),
        conv_in,
        dt_raw,
        gate,
        conv_state,
        ssm_state,
        conv_weight,
        conv_bias,
        A_log,
        D,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        distribution,
        n_groups=n_groups,
        head_dim=head_dim,
        ssm_state_size=ssm_state_size,
        d_conv=d_conv,
        time_step_limit=time_step_limit,
        norm_eps=norm_eps,
        norm_n_groups=norm_n_groups,
        norm_before_gate=norm_before_gate,
        is_decode=is_decode,
        chunk_size=chunk_size,
        projected_in_proj=projected_in_proj,
        proj_offsets=proj_offsets,
        platform=platform,
        _cfg=cfg,
    )


ragged_ssm2_op = ragged_ssm2

__all__ = (
    "RaggedSSM2",
    "RaggedSSM2Config",
    "ragged_ssm2",
    "ragged_ssm2_op",
)
