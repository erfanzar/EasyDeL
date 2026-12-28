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

"""Compressed-window block-extend attention module (DeepSeek-V4 / DeepSeek-V4.1).

Shared-KV (``K == V``) block-extend attention for packed multi-request prefill
over shared ``token_keys`` (pre-block sliding-window ring + current block keys,
plus optional HCA entries) and optional zero-gather top-k selected ``entries``
with per-head attention sinks and dynamic ``valid`` slot/query skipping.

Defaults to the native TileLang GPU kernel (``priority=200``, dynamic shapes
across eSurge buckets) on NVIDIA GPUs when ``tilelang`` + ``jax_tvm_ffi`` are
available, and falls back cleanly to the exact XLA reference everywhere else.
"""

from __future__ import annotations

import os
from importlib import import_module
from importlib.util import find_spec
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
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
from .configs import CompressedWindowExtendConfig

_OP_ID = "compressed_window_extend"
_XLA_MODULE = f"ejkernel.kernels._xla.{_OP_ID}"
_TL_MODULE = f"ejkernel.kernels._tilelang.{_OP_ID}"

_CFG_FIELDS = frozenset(getattr(CompressedWindowExtendConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: CompressedWindowExtendConfig | dict | None) -> CompressedWindowExtendConfig:
    if cfg is None:
        return CompressedWindowExtendConfig()
    if isinstance(cfg, dict):
        return CompressedWindowExtendConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _ensure_xla_registered() -> None:
    if not any(s.platform == Platform.XLA for s in kernel_registry.list_implementations(_OP_ID)):
        import_module(_XLA_MODULE)


def _ensure_tilelang_registered() -> None:
    if not any(s.platform == Platform.TILELANG for s in kernel_registry.list_implementations(_OP_ID)):
        import_module(_TL_MODULE)


class CompressedWindowExtend(Kernel[CompressedWindowExtendConfig, Array]):
    """Zero-gather, slot-skipping compressed-window block-extend attention.

    Prefers the native Blackwell/Hopper TileLang GPU kernel on NVIDIA GPUs
    when available, with exact XLA fallback on TPU/CPU or unsupported shapes.
    """

    version = "1"

    def __init__(self) -> None:
        """Initialize the compressed-window block-extend attention kernel."""
        super().__init__(op_id=_OP_ID)

    def get_impl(self, cfg: CompressedWindowExtendConfig):
        """Resolve the registry implementation for ``cfg``.

        Args:
            cfg: Operation configuration selecting platform and backend.

        Returns:
            The registered ``compressed_window_extend`` callable.
        """
        _ensure_xla_registered()
        requested = cfg.platform
        try:
            is_gpu = jax.default_backend() in ("gpu", "cuda")
        except Exception:
            is_gpu = False
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and is_gpu
            and has_tilelang_ffi_support()
            and find_spec(_TL_MODULE) is not None
        )
        if requested in (Platform.TILELANG, "tilelang"):
            platform = Platform.XLA
            if tilelang_ok:
                _ensure_tilelang_registered()
                platform = Platform.TILELANG
        else:
            if requested in (None, "auto") and tilelang_ok:
                _ensure_tilelang_registered()
            platform = detect_platform(_OP_ID, requested, prefer_pallas=False, prefer_tilelang=tilelang_ok)
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(_OP_ID, platform=platform, backend=backend)

    def run(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        token_keys: Float[Array, "batch token_kv_len head_dim"],
        token_bias: Float[Array, "batch q_len token_kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,
        entries: Float[Array, "batch max_entries head_dim"] | None = None,
        top_k: Int[Array, "batch q_len k_sel"] | None = None,
        valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
        softmax_scale: float | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: CompressedWindowExtendConfig,
    ) -> Float[Array, "batch num_heads q_len head_dim"]:
        """Execute compressed-window block-extend attention.

        Args:
            query: Rotated queries ``[S, H, blk, D]``.
            token_keys: Shared token K/V keys ``[S, L_tok, D]``.
            token_bias: Additive fp32 bias ``[S, blk, L_tok]``.
            softmax_aux: Optional per-head sink logits ``[H]``.
            entries: Optional compressed-entry pool ``[S, E_max, D]``.
            top_k: Optional per-query selected entry indices ``[S, blk, K_sel]``.
            valid: Optional query validity mask ``[S, blk]``.
            softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
            precision: Optional JAX matmul precision hint (XLA fallback).
            platform: Optional platform override.
            cfg: Kernel configuration.

        Returns:
            Attention output ``[S, H, blk, D]`` in ``token_keys``' dtype.
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = CompressedWindowExtendConfig(
                fwd_params=cfg.fwd_params,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            token_keys=token_keys,
            token_bias=token_bias,
            softmax_aux=softmax_aux,
            entries=entries,
            top_k=top_k,
            valid=valid,
            softmax_scale=softmax_scale,
            precision=precision,
            fwd_params=cfg.fwd_params,
        )

    def heuristic_cfg(self, inv: Invocation[CompressedWindowExtendConfig, Array]) -> CompressedWindowExtendConfig:
        """Return default heuristic configuration."""
        _ = inv
        return CompressedWindowExtendConfig(fwd_params=None, platform="auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[CompressedWindowExtendConfig, Array]) -> list[CompressedWindowExtendConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_heads q_len head_dim"],
        token_keys: Float[Array, "batch token_kv_len head_dim"],
        token_bias: Float[Array, "batch q_len token_kv_len"],
        softmax_aux: Float[Array, "num_heads"] | None = None,
        entries: Float[Array, "batch max_entries head_dim"] | None = None,
        top_k: Int[Array, "batch q_len k_sel"] | None = None,
        valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
        softmax_scale: float | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: CompressedWindowExtendConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Build a ``shard_map`` wrapper for head-parallel (TP) / slot-parallel execution.

        The four leading operands ``(query, token_keys, token_bias, softmax_aux)``
        always occupy ``in_specs[0:4]``; optional array operands
        ``(entries, top_k, valid)`` ride after them in that order only when
        non-``None``, with one matching entry in ``in_specs`` each.

        Args:
            query: Queries ``[S, H, blk, D]``.
            token_keys: Shared token K/V keys ``[S, L_tok, D]``.
            token_bias: Additive fp32 bias ``[S, blk, L_tok]``.
            softmax_aux: Optional per-head sink logits ``[H]``.
            entries: Optional compressed-entry pool ``[S, E_max, D]``.
            top_k: Optional per-query selected entry indices ``[S, blk, K_sel]``.
            valid: Optional query validity mask ``[S, blk]``.
            softmax_scale: Logit scale.
            precision: Optional JAX matmul precision hint.
            platform: Optional platform override.
            cfg: Optional kernel configuration.
            mesh: Device mesh.
            in_specs: Partition specs for the fixed four operands plus any
                non-``None`` optional operands in ``(entries, top_k, valid)`` order.
            out_specs: Output partition spec.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            Tuple ``(shard_map_fn, call_args)``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        extras = [
            (name, value)
            for name, value in (
                ("entries", entries),
                ("top_k", top_k),
                ("valid", valid),
            )
            if value is not None
        ]
        n_operands = 4 + len(extras)
        if len(in_specs) != n_operands:
            raise ValueError(
                f"in_specs must have {n_operands} entries (optional operands given: {[n for n, _ in extras]})."
            )
        extra_names = tuple(name for name, _ in extras)
        run_cfg = _normalize_cfg(cfg)

        def _wrapper(q_l, tk_l, tb_l, sink_l, *rest):
            return self.run(
                query=q_l,
                token_keys=tk_l,
                token_bias=tb_l,
                softmax_aux=sink_l,
                softmax_scale=softmax_scale,
                precision=precision,
                platform=platform,
                cfg=run_cfg,
                **dict(zip(extra_names, rest, strict=True)),
            )

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (query, token_keys, token_bias, softmax_aux, *(value for _, value in extras))
        return shard_map_fn, call_args


_compressed_window_extend_executor: Executor[CompressedWindowExtendConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("compressed-window-extend", cfg_type=CompressedWindowExtendConfig),
    )
)


def compressed_window_extend(
    query: Float[Array, "batch num_heads q_len head_dim"],
    token_keys: Float[Array, "batch token_kv_len head_dim"],
    token_bias: Float[Array, "batch q_len token_kv_len"],
    softmax_aux: Float[Array, "num_heads"] | None = None,
    /,
    *,
    entries: Float[Array, "batch max_entries head_dim"] | None = None,
    top_k: Int[Array, "batch q_len k_sel"] | None = None,
    valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
    softmax_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: CompressedWindowExtendConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Zero-gather, slot-skipping shared-KV block-extend attention (DeepSeek-V4 / V4.1).

    Computes sink-augmented shared-KV (``K == V``) attention over shared
    ``token_keys`` (with ``token_bias``) and optional per-query top-k selected
    ``entries`` without materializing a ``[S, blk, K_sel, D]`` HBM gather
    buffer.

    Args:
        query: Rotated queries ``[S, H, blk, D]``.
        token_keys: Shared token K/V keys ``[S, L_tok, D]``.
        token_bias: Additive fp32 bias ``[S, blk, L_tok]`` (head-broadcast).
        softmax_aux: Optional per-head sink logits ``[H]``.
        entries: Optional compressed-entry pool ``[S, E_max, D]``.
        top_k: Optional per-query selected entry offsets ``[S, blk, K_sel]``
            (int32, ``-1`` = invalid).
        valid: Optional query validity mask ``[S, blk]``; invalid cells skip
            compute and emit zeros.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        precision: Optional JAX matmul precision hint (XLA fallback).
        platform: Optional platform override (``"tilelang"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`~.configs.CompressedWindowExtendConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``(query, token_keys, token_bias, softmax_aux)``
            followed by specs for any non-``None`` ``(entries, top_k, valid)``.
        out_specs: Output partition spec.

    Returns:
        Attention output ``[S, H, blk, D]`` in ``token_keys``' dtype.
    """
    if (entries is None) != (top_k is None):
        raise ValueError("compressed_window_extend requires `entries` and `top_k` together (or both None).")
    if cfg is not None:
        cfg_platform = cfg.get("platform") if isinstance(cfg, dict) else cfg.platform
        if platform is None and cfg_platform not in (None, "auto", Platform.AUTO):
            platform = str(cfg_platform)
        if platform == Platform.TILELANG:
            backend = cfg.get("backend", Backend.ANY) if isinstance(cfg, dict) else cfg.backend
            if backend not in (Backend.ANY, Backend.GPU):
                platform = "xla"
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _compressed_window_extend_executor(
        CompressedWindowExtend(),
        query=query,
        token_keys=token_keys,
        token_bias=token_bias,
        softmax_aux=softmax_aux,
        entries=entries,
        top_k=top_k,
        valid=valid,
        softmax_scale=softmax_scale,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "CompressedWindowExtend",
    "CompressedWindowExtendConfig",
    "compressed_window_extend",
)
