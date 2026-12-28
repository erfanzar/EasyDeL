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

"""Public operation wrapper for fused MoE group top-k expert selection.

Dispatches to the single-launch native TileLang GPU kernel (with exact
single-launch ``custom_vjp`` backward) by default on NVIDIA GPUs when the
shape and dtype are within kernel limits, and falls back cleanly to the
portable XLA reference everywhere else.
"""

from __future__ import annotations

import functools
import os
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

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
from .configs import MoeGroupTopKSelectConfig

TILELANG_MAX_EXPERTS: int = 512
TILELANG_MAX_K: int = 16
TILELANG_MAX_GROUPS: int = 32

_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@functools.lru_cache(maxsize=1)
def moe_group_topk_select_tilelang_available() -> bool:
    """Return whether TileLang TVM-FFI support is available for MoE group top-k routing."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


class MoeGroupTopKSelect(Kernel[MoeGroupTopKSelectConfig, tuple[Array, Array]]):
    """Executor-driven operation wrapper for fused MoE group top-k routing."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="moe_group_topk_select"``."""
        super().__init__(op_id="moe_group_topk_select")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]]) -> bool:
        """Return whether the TileLang GPU kernel supports this invocation."""
        if not moe_group_topk_select_tilelang_available():
            return False

        gate_logits = inv.kwargs.get("gate_logits")
        if gate_logits is None and len(inv.args) > 0:
            gate_logits = inv.args[0]
        if gate_logits is None or getattr(gate_logits, "ndim", None) != 2:
            return False

        logits_dtype = getattr(gate_logits, "dtype", None)
        if logits_dtype is None or jnp.dtype(logits_dtype) not in _TILELANG_SUPPORTED_DTYPES:
            return False

        tokens, experts = (int(d) for d in gate_logits.shape)
        k = int(inv.kwargs.get("k", 1))
        n_group = int(inv.kwargs.get("n_group", 1))
        score_fn = inv.kwargs.get("score_fn", "sigmoid")
        group_score = inv.kwargs.get("group_score", "topk_sum")

        if not (1 <= experts <= TILELANG_MAX_EXPERTS):
            return False
        if not (1 <= k <= TILELANG_MAX_K and k <= experts):
            return False
        if not (1 <= n_group <= TILELANG_MAX_GROUPS and experts % n_group == 0):
            return False
        if score_fn not in ("sigmoid", "softmax", "none"):
            return False
        if n_group > 1 and group_score not in ("topk_sum", "max"):
            return False

        bias = inv.kwargs.get("e_score_correction_bias")
        if bias is None and len(inv.args) > 1:
            bias = inv.args[1]
        if bias is not None:
            bias_dtype = getattr(bias, "dtype", None)
            if bias_dtype is None or jnp.dtype(bias_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
            bias_shape = tuple(int(d) for d in bias.shape)
            if bias_shape not in ((experts,), (1, experts), (tokens, experts)):
                return False

        return True

    def get_impl(self, cfg: MoeGroupTopKSelectConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        import_module("ejkernel.kernels._xla.moe_group_topk_select")
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and moe_group_topk_select_tilelang_available()
            and jax.default_backend() == "gpu"
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.moe_group_topk_select")
        platform = detect_platform(self.op_id, requested)
        if platform == Platform.TILELANG and not tilelang_ok:
            platform = Platform.XLA
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        gate_logits: Float[Array, "tokens experts"],
        e_score_correction_bias: Float[Array, "experts"] | Float[Array, "tokens experts"] | None = None,
        *,
        k: int = 1,
        score_fn: Literal["sigmoid", "softmax", "none"] = "sigmoid",
        n_group: int = 1,
        topk_group: int = 1,
        group_topk_k: int = 2,
        group_score: Literal["topk_sum", "max"] = "topk_sum",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.0,
        norm_eps: float = 1e-20,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeGroupTopKSelectConfig,
        **_,
    ) -> tuple[Float[Array, "tokens k"], Int[Array, "tokens k"]]:
        """Execute fused MoE group top-k selection on the selected backend."""
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = MoeGroupTopKSelectConfig(
                num_warps=cfg.num_warps,
                platform=platform,
                backend=resolved_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            gate_logits,
            e_score_correction_bias,
            k=int(k),
            score_fn=score_fn,
            n_group=int(n_group),
            topk_group=int(topk_group),
            group_topk_k=int(group_topk_k),
            group_score=group_score,
            norm_topk_prob=bool(norm_topk_prob),
            routed_scaling_factor=float(routed_scaling_factor),
            norm_eps=float(norm_eps),
            num_warps=cfg.num_warps,
        )

    def heuristic_cfg(
        self,
        inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]],
    ) -> MoeGroupTopKSelectConfig:
        """Return portable default configuration (XLA on non-GPU backends)."""
        _ = inv
        return MoeGroupTopKSelectConfig(platform="xla", backend="any")

    def heuristic_cfg_gpu(
        self,
        inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]],
    ) -> MoeGroupTopKSelectConfig:
        """Return GPU heuristic configuration (TileLang on NVIDIA GPUs, XLA fallback)."""
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return MoeGroupTopKSelectConfig(platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return MoeGroupTopKSelectConfig(platform="tilelang", backend="gpu")
        return MoeGroupTopKSelectConfig(platform="xla", backend="any")

    def candidate_cfgs(
        self,
        inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]],
    ) -> list[MoeGroupTopKSelectConfig]:
        """Return default candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def candidate_cfgs_gpu(
        self,
        inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]],
    ) -> list[MoeGroupTopKSelectConfig]:
        """Return GPU autotuning candidates (adaptive + warp sweep on TileLang, plus XLA)."""
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[MoeGroupTopKSelectConfig] = []
        if "tilelang" in platforms:
            for warps in (None, 1, 2, 4):
                candidates.append(MoeGroupTopKSelectConfig(num_warps=warps, platform="tilelang", backend="gpu"))
        if "xla" in platforms:
            candidates.append(MoeGroupTopKSelectConfig(platform="xla", backend="any"))
        return candidates or [self.heuristic_cfg(inv)]

    def candidate_cfgs_tpu(
        self,
        inv: Invocation[MoeGroupTopKSelectConfig, tuple[Array, Array]],
    ) -> list[MoeGroupTopKSelectConfig]:
        """Return TPU candidates (XLA reference)."""
        _ = inv
        return [MoeGroupTopKSelectConfig(platform="xla", backend="any")]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs

    def create_shard_map_wrapper(
        self,
        gate_logits: Float[Array, "tokens experts"],
        e_score_correction_bias: Float[Array, "experts"] | Float[Array, "tokens experts"] | None = None,
        *,
        k: int = 1,
        score_fn: Literal["sigmoid", "softmax", "none"] = "sigmoid",
        n_group: int = 1,
        topk_group: int = 1,
        group_topk_k: int = 2,
        group_score: Literal["topk_sum", "max"] = "topk_sum",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.0,
        norm_eps: float = 1e-20,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeGroupTopKSelectConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for token-sharded execution."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        jax_mesh = mesh_to_jax_mesh(mesh)
        run_cfg = cfg if cfg is not None else MoeGroupTopKSelectConfig(platform=platform or "auto")
        resolved_out_specs = (out_specs, out_specs) if isinstance(out_specs, PartitionSpec) else out_specs

        if e_score_correction_bias is None:
            if len(in_specs) not in (1, 2):
                raise ValueError(f"in_specs must have 1 or 2 entries, got {len(in_specs)}")
            logits_spec = in_specs[0]

            def _wrapped_no_bias(gl_local):
                return self.run(
                    gl_local,
                    None,
                    k=k,
                    score_fn=score_fn,
                    n_group=n_group,
                    topk_group=topk_group,
                    group_topk_k=group_topk_k,
                    group_score=group_score,
                    norm_topk_prob=norm_topk_prob,
                    routed_scaling_factor=routed_scaling_factor,
                    norm_eps=norm_eps,
                    platform=platform,
                    cfg=run_cfg,
                )

            return (
                shard_map(
                    _wrapped_no_bias,
                    mesh=jax_mesh,
                    in_specs=(logits_spec,),
                    out_specs=resolved_out_specs,
                    check_vma=check_vma,
                ),
                (gate_logits,),
            )

        if len(in_specs) != 2:
            raise ValueError(f"in_specs must have 2 entries when e_score_correction_bias is given, got {len(in_specs)}")

        def _wrapped_with_bias(gl_local, bias_local):
            return self.run(
                gl_local,
                bias_local,
                k=k,
                score_fn=score_fn,
                n_group=n_group,
                topk_group=topk_group,
                group_topk_k=group_topk_k,
                group_score=group_score,
                norm_topk_prob=norm_topk_prob,
                routed_scaling_factor=routed_scaling_factor,
                norm_eps=norm_eps,
                platform=platform,
                cfg=run_cfg,
            )

        return (
            shard_map(
                _wrapped_with_bias,
                mesh=jax_mesh,
                in_specs=in_specs,
                out_specs=resolved_out_specs,
                check_vma=check_vma,
            ),
            (gate_logits, e_score_correction_bias),
        )


_executor: Executor[MoeGroupTopKSelectConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=3),
        persistent=PersistentCache("moe_group_topk_select", cfg_type=MoeGroupTopKSelectConfig),
    )
)


def moe_group_topk_select(
    gate_logits: Float[Array, "tokens experts"],
    e_score_correction_bias: Float[Array, "experts"] | Float[Array, "tokens experts"] | None = None,
    *,
    k: int = 1,
    score_fn: Literal["sigmoid", "softmax", "none"] = "sigmoid",
    n_group: int = 1,
    topk_group: int = 1,
    group_topk_k: int = 2,
    group_score: Literal["topk_sum", "max"] = "topk_sum",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    norm_eps: float = 1e-20,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeGroupTopKSelectConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | PartitionSpec | None = None,
) -> tuple[Float[Array, "tokens k"], Int[Array, "tokens k"]]:
    """Execute fused MoE group top-k expert selection through the eJKernel stack.

    Defaults to the single-launch TileLang GPU kernel on NVIDIA GPUs (with exact
    single-launch backward for training) and XLA everywhere else.

    Args:
        gate_logits: Router logits of shape ``(tokens, experts)``.
        e_score_correction_bias: Optional steering-only selection bias of shape
            ``(experts,)`` or ``(tokens, experts)``. Never added to returned
            weights and carries zero gradient.
        k: Number of routed experts selected per token.
        score_fn: Score activation applied in fp32 (``"sigmoid"``, ``"softmax"``,
            or ``"none"``).
        n_group: Number of equal-sized expert groups (``1`` disables grouping).
        topk_group: Number of groups kept per token when ``n_group > 1``.
        group_topk_k: Number of top members summed per group under ``"topk_sum"``.
        group_score: Group scoring reduction (``"topk_sum"`` or ``"max"``).
        norm_topk_prob: Whether to row-normalize selected weights.
        routed_scaling_factor: Final scalar multiplier on returned weights.
        norm_eps: Denominator epsilon for normalization.
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeGroupTopKSelectConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``gate_logits`` (and optional bias).
        out_specs: Output partition spec(s) for ``(topk_weights, topk_indices)``.

    Returns:
        Tuple ``(topk_weights, topk_indices)`` with shapes ``(tokens, k)`` and
        dtypes ``(float32, int32)``.
    """
    if platform is None and cfg is not None and cfg.platform not in (None, "auto"):
        platform = cfg.platform
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _executor(
        MoeGroupTopKSelect(),
        gate_logits,
        e_score_correction_bias,
        k=k,
        score_fn=score_fn,
        n_group=n_group,
        topk_group=topk_group,
        group_topk_k=group_topk_k,
        group_score=group_score,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


moe_group_topk_select_op = moe_group_topk_select

__all__ = (
    "TILELANG_MAX_EXPERTS",
    "TILELANG_MAX_GROUPS",
    "TILELANG_MAX_K",
    "MoeGroupTopKSelect",
    "MoeGroupTopKSelectConfig",
    "moe_group_topk_select",
    "moe_group_topk_select_op",
    "moe_group_topk_select_tilelang_available",
)
