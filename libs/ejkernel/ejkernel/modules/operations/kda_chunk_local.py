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

"""Public operation wrapper for per-channel KDA chunk-local intra-chunk matrices."""

from __future__ import annotations

import os
from typing import Literal

from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float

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
from .configs import KdaChunkLocalConfig

_CFG_FIELDS = frozenset(getattr(KdaChunkLocalConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: KdaChunkLocalConfig | dict | None) -> KdaChunkLocalConfig:
    if cfg is None:
        return KdaChunkLocalConfig()
    if isinstance(cfg, dict):
        return KdaChunkLocalConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class KdaChunkLocal(Kernel[KdaChunkLocalConfig, tuple[Array, Array]]):
    """Per-channel KDA intra-chunk matrices ``(attn, attn_qk)`` (Pallas TPU + XLA fallback)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize the operation under ``op_id="kda_chunk_local"``."""
        super().__init__(op_id="kda_chunk_local")

    def get_impl(self, cfg: KdaChunkLocalConfig):
        """Resolve the registry implementation for ``cfg``.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``kda_chunk_local`` callable.
        """
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        k_beta: Float[Array, "... chunk_size head_dim"],
        key: Float[Array, "... chunk_size head_dim"],
        query: Float[Array, "... chunk_size head_dim"],
        g_cumsum: Float[Array, "... chunk_size head_dim"],
        *,
        sub_block: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: KdaChunkLocalConfig,
    ) -> tuple[Float[Array, "... chunk_size chunk_size"], Float[Array, "... chunk_size chunk_size"]]:
        """Execute per-channel KDA chunk-local matrices on the selected backend.

        Args:
            k_beta: ``key * beta`` per chunk ``[..., cs, K]``.
            key: Keys ``[..., cs, K]``.
            query: Scaled queries ``[..., cs, K]``.
            g_cumsum: Within-chunk cumulative per-channel log-decay ``[..., cs, K]``.
            sub_block: Optional sub-block tile size override for Pallas TPU.
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            Tuple ``(attn, attn_qk)`` in float32.
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = KdaChunkLocalConfig(
                sub_block=cfg.sub_block,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        sb = int(cfg.sub_block if sub_block is None else sub_block)
        return impl(k_beta, key, query, g_cumsum, sub_block=sb)

    def heuristic_cfg(self, inv: Invocation[KdaChunkLocalConfig, tuple[Array, Array]]) -> KdaChunkLocalConfig:
        """Return default heuristic configuration."""
        return KdaChunkLocalConfig(sub_block=16, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[KdaChunkLocalConfig, tuple[Array, Array]]) -> list[KdaChunkLocalConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        k_beta: Float[Array, "... chunk_size head_dim"],
        key: Float[Array, "... chunk_size head_dim"],
        query: Float[Array, "... chunk_size head_dim"],
        g_cumsum: Float[Array, "... chunk_size head_dim"],
        *,
        sub_block: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: KdaChunkLocalConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over leading batch/head axes.

        Args:
            k_beta: ``key * beta`` per chunk ``[..., cs, K]``.
            key: Keys ``[..., cs, K]``.
            query: Scaled queries ``[..., cs, K]``.
            g_cumsum: Within-chunk cumulative log-decay ``[..., cs, K]``.
            sub_block: Optional sub-block tile override.
            platform: Optional platform override.
            cfg: Kernel configuration.
            mesh: Device mesh.
            in_specs: Partition specs for ``(k_beta, key, query, g_cumsum)``.
            out_specs: Partition specs for ``(attn, attn_qk)``.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 4:
            raise ValueError(f"in_specs must have 4 entries for (k_beta, key, query, g_cumsum), got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(kb_l, k_l, q_l, g_l):
            return self.run(
                kb_l,
                k_l,
                q_l,
                g_l,
                sub_block=sub_block,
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
        return shard_map_fn, (k_beta, key, query, g_cumsum)


_kda_chunk_local_executor: Executor[KdaChunkLocalConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("kda-chunk-local", cfg_type=KdaChunkLocalConfig),
    )
)


def kda_chunk_local(
    k_beta: Float[Array, "... chunk_size head_dim"],
    key: Float[Array, "... chunk_size head_dim"],
    query: Float[Array, "... chunk_size head_dim"],
    g_cumsum: Float[Array, "... chunk_size head_dim"],
    /,
    *,
    sub_block: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: KdaChunkLocalConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
) -> tuple[Float[Array, "... chunk_size chunk_size"], Float[Array, "... chunk_size chunk_size"]]:
    """Compute per-channel KDA intra-chunk matrices ``(attn, attn_qk)``.

    Args:
        k_beta: ``key * beta`` per chunk ``[..., cs, K]``.
        key: Keys ``[..., cs, K]``.
        query: Scaled queries ``[..., cs, K]``.
        g_cumsum: Within-chunk cumulative per-channel log-decay ``[..., cs, K]``.
        sub_block: Optional sub-block tile size for Pallas TPU (default: 16).
        platform: Optional platform override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`KdaChunkLocalConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(k_beta, key, query, g_cumsum)``.
        out_specs: Partition specs for ``(attn, attn_qk)``.

    Returns:
        Tuple ``(attn, attn_qk)`` in float32.
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _kda_chunk_local_executor(
        KdaChunkLocal(),
        k_beta,
        key,
        query,
        g_cumsum,
        sub_block=sub_block,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "KdaChunkLocal",
    "KdaChunkLocalConfig",
    "kda_chunk_local",
)
