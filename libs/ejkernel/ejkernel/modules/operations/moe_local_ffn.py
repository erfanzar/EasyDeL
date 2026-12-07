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

"""Public operation wrapper for dropless local-expert MoE FFN."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Literal

from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from ejkernel.kernels._pallas.tpu.moe_local_ffn import local_ffn_unsupported_reason
from ejkernel.kernels._registry import Backend, kernel_registry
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
from .configs import MoeLocalFfnConfig

_CFG_FIELDS = frozenset(getattr(MoeLocalFfnConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: MoeLocalFfnConfig | dict | None) -> MoeLocalFfnConfig:
    if cfg is None:
        return MoeLocalFfnConfig()
    if isinstance(cfg, dict):
        return MoeLocalFfnConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class MoeLocalFfn(Kernel[MoeLocalFfnConfig, Array]):
    """Local-expert dropless MoE FFN with dynamic row windows and custom VJP (Pallas TPU + XLA fallback)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="moe_local_ffn"``."""
        super().__init__(op_id="moe_local_ffn")

    def get_impl(self, cfg: MoeLocalFfnConfig):
        """Resolve the registry implementation for ``cfg``.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``moe_local_ffn`` callable.
        """
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        x: Float[Array, "tokens hidden"],
        weights: Float[Array, "tokens k"],
        experts: Int[Array, "tokens k"],
        w_gate: Float[Array, "experts hidden inter"],
        w_up: Float[Array, "experts hidden inter"],
        w_down: Float[Array, "experts inter hidden"],
        activation: Callable[[Array, Array], Array] | None = None,
        tokens_per_chunk: int | None = None,
        rows_per_window: int | None = None,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeLocalFfnConfig,
    ) -> Float[Array, "tokens hidden"]:
        """Execute local-expert MoE FFN on the selected backend.

        Args:
            x: Token rows ``[tokens, hidden]``.
            weights: Routing combine weights ``[tokens, k]``.
            experts: Local expert ids ``[tokens, k]``.
            w_gate: Gate projection ``[experts, hidden, inter]``.
            w_up: Up projection ``[experts, hidden, inter]``.
            w_down: Down projection ``[experts, inter, hidden]``.
            activation: Optional ``(gate, up) -> hidden`` combine; defaults to ``silu(gate) * up``.
            tokens_per_chunk: Optional outer token chunk size override.
            rows_per_window: Optional inner row-window size override.
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            Partial MoE output ``[tokens, hidden]`` in ``x.dtype``.
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = MoeLocalFfnConfig(
                tokens_per_chunk=cfg.tokens_per_chunk,
                rows_per_window=cfg.rows_per_window,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        tpc = cfg.tokens_per_chunk if tokens_per_chunk is None else tokens_per_chunk
        rpw = cfg.rows_per_window if rows_per_window is None else rows_per_window
        return impl(
            x,
            weights,
            experts,
            w_gate,
            w_up,
            w_down,
            activation=activation,
            tokens_per_chunk=tpc,
            rows_per_window=rpw,
        )

    def heuristic_cfg(self, inv: Invocation[MoeLocalFfnConfig, Array]) -> MoeLocalFfnConfig:
        """Return default heuristic configuration."""
        return MoeLocalFfnConfig(tokens_per_chunk=None, rows_per_window=None, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[MoeLocalFfnConfig, Array]) -> list[MoeLocalFfnConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        x: Float[Array, "tokens hidden"],
        weights: Float[Array, "tokens k"],
        experts: Int[Array, "tokens k"],
        w_gate: Float[Array, "experts hidden inter"],
        w_up: Float[Array, "experts hidden inter"],
        w_down: Float[Array, "experts inter hidden"],
        activation: Callable[[Array, Array], Array] | None = None,
        tokens_per_chunk: int | None = None,
        rows_per_window: int | None = None,
        *,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: MoeLocalFfnConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper for distributed execution.

        Args:
            x: Token rows ``[tokens, hidden]``.
            weights: Routing combine weights ``[tokens, k]``.
            experts: Local expert ids ``[tokens, k]``.
            w_gate: Gate projection ``[experts, hidden, inter]``.
            w_up: Up projection ``[experts, hidden, inter]``.
            w_down: Down projection ``[experts, inter, hidden]``.
            activation: Optional two-branch activation callable.
            tokens_per_chunk: Optional outer token chunk size.
            rows_per_window: Optional inner row-window size.
            platform: Optional platform override.
            cfg: Kernel configuration.
            mesh: Device mesh.
            in_specs: Six partition specs for ``(x, weights, experts, w_gate, w_up, w_down)``.
            out_specs: Output partition spec.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 6:
            raise ValueError(f"in_specs must have 6 entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(x_l, w_l, e_l, wg_l, wu_l, wd_l):
            return self.run(
                x_l,
                w_l,
                e_l,
                wg_l,
                wu_l,
                wd_l,
                activation=activation,
                tokens_per_chunk=tokens_per_chunk,
                rows_per_window=rows_per_window,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, (x, weights, experts, w_gate, w_up, w_down)


_moe_local_ffn_executor: Executor[MoeLocalFfnConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("moe-local-ffn", cfg_type=MoeLocalFfnConfig),
    )
)


def moe_local_ffn(
    x: Float[Array, "tokens hidden"],
    weights: Float[Array, "tokens k"],
    experts: Int[Array, "tokens k"],
    w_gate: Float[Array, "experts hidden inter"],
    w_up: Float[Array, "experts hidden inter"],
    w_down: Float[Array, "experts inter hidden"],
    /,
    activation: Callable[[Array, Array], Array] | None = None,
    tokens_per_chunk: int | None = None,
    rows_per_window: int | None = None,
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: MoeLocalFfnConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "tokens hidden"]:
    """Compute this device's partial MoE output over its local experts.

    Args:
        x: Token rows ``[tokens, hidden]``.
        weights: Routing combine weights ``[tokens, k]``.
        experts: Local expert ids ``[tokens, k]``; out-of-range ids are ignored.
        w_gate: Gate projection ``[experts, hidden, inter]``.
        w_up: Up projection ``[experts, hidden, inter]``.
        w_down: Down projection ``[experts, inter, hidden]``.
        activation: Optional ``(gate, up) -> h`` combine; defaults to ``silu(gate) * up``.
        tokens_per_chunk: Optional outer token chunk size.
        rows_per_window: Optional inner row-window size.
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`MoeLocalFfnConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Six partition specs for ``(x, weights, experts, w_gate, w_up, w_down)``.
        out_specs: Output partition spec.

    Returns:
        Partial MoE output ``[tokens, hidden]`` in ``x.dtype``.
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _moe_local_ffn_executor(
        MoeLocalFfn(),
        x,
        weights,
        experts,
        w_gate,
        w_up,
        w_down,
        activation=activation,
        tokens_per_chunk=tokens_per_chunk,
        rows_per_window=rows_per_window,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "MoeLocalFfn",
    "MoeLocalFfnConfig",
    "local_ffn_unsupported_reason",
    "moe_local_ffn",
)
