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

"""Public operation wrapper for Q/K-tiled online-softmax ALiBi attention."""

from __future__ import annotations

import os
from typing import Literal

import jax
from jax import numpy as jnp
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, DTypeLike, Float, Int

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
from ejkernel.types import MaskInfo

from ..base import detect_platform
from .configs import AlibiBlockwiseAttentionConfig

_CFG_FIELDS = frozenset(getattr(AlibiBlockwiseAttentionConfig, "__dataclass_fields__", ()))


def _normalize_cfg(cfg: AlibiBlockwiseAttentionConfig | dict | None) -> AlibiBlockwiseAttentionConfig:
    if cfg is None:
        return AlibiBlockwiseAttentionConfig()
    if isinstance(cfg, dict):
        return AlibiBlockwiseAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


def _extract_mask_info(
    mask_info: MaskInfo | None,
    attention_mask: Array | None,
    q_segment_ids: Array | None,
    kv_segment_ids: Array | None,
    q_positions: Array | None,
    kv_positions: Array | None,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
) -> tuple[
    Array | None,
    Array | None,
    Array | None,
    Array | None,
    Array | None,
    bool,
    int | tuple[int, int] | None,
]:
    if mask_info is None:
        return attention_mask, q_segment_ids, kv_segment_ids, q_positions, kv_positions, causal, sliding_window
    if attention_mask is None:
        attention_mask = getattr(mask_info, "_attention_mask", None)
    if q_segment_ids is None:
        q_segment_ids = getattr(mask_info, "_q_segment_ids", None)
    if kv_segment_ids is None:
        kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None)
    if q_positions is None:
        q_positions = getattr(mask_info, "q_positions", None)
    if kv_positions is None:
        kv_positions = getattr(mask_info, "kv_positions", None)
    if getattr(mask_info, "causal_mask_baked_in", False):
        causal = False
    if getattr(mask_info, "sliding_window_baked_in", False):
        sliding_window = None
    return attention_mask, q_segment_ids, kv_segment_ids, q_positions, kv_positions, causal, sliding_window


class AlibiBlockwiseAttention(Kernel[AlibiBlockwiseAttentionConfig, Array]):
    """Q/K-tiled online-softmax ALiBi attention (XLA reference and fallback)."""

    version = "1"

    def __init__(self) -> None:
        """Initialize under ``op_id="alibi_blockwise_attention"``."""
        super().__init__(op_id="alibi_blockwise_attention")

    def get_impl(self, cfg: AlibiBlockwiseAttentionConfig):
        """Resolve the registry implementation for ``cfg``."""
        platform = detect_platform(self.op_id, cfg.platform)
        return kernel_registry.get(self.op_id, platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        alibi_slopes: Float[Array, "..."] | None = None,
        alibi_bias: Float[Array, "..."] | None = None,
        attention_mask: Bool[Array, "..."] | None = None,
        q_segment_ids: Int[Array, "..."] | None = None,
        kv_segment_ids: Int[Array, "..."] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        mask_info: MaskInfo | None = None,
        *,
        softmax_scale: float | None = None,
        causal: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        query_chunk_size: int | None = None,
        key_chunk_size: int | None = None,
        softmax_dtype: DTypeLike = jnp.float32,
        out_dtype: DTypeLike | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: AlibiBlockwiseAttentionConfig,
    ) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
        """Execute Q/K-tiled online-softmax ALiBi attention on the selected backend."""
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            cfg = AlibiBlockwiseAttentionConfig(
                query_chunk_size=cfg.query_chunk_size,
                key_chunk_size=cfg.key_chunk_size,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        attention_mask, q_segment_ids, kv_segment_ids, q_positions, kv_positions, causal, sliding_window = (
            _extract_mask_info(
                mask_info,
                attention_mask,
                q_segment_ids,
                kv_segment_ids,
                q_positions,
                kv_positions,
                causal,
                sliding_window,
            )
        )
        impl = self.get_impl(cfg)
        return impl(
            query,
            key,
            value,
            alibi_slopes=alibi_slopes,
            alibi_bias=alibi_bias,
            attention_mask=attention_mask,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            softmax_aux=softmax_aux,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            query_chunk_size=int(cfg.query_chunk_size if query_chunk_size is None else query_chunk_size),
            key_chunk_size=int(cfg.key_chunk_size if key_chunk_size is None else key_chunk_size),
            softmax_dtype=softmax_dtype,
            out_dtype=out_dtype,
            precision=precision,
        )

    def heuristic_cfg(self, inv: Invocation[AlibiBlockwiseAttentionConfig, Array]) -> AlibiBlockwiseAttentionConfig:
        """Return default heuristic configuration."""
        return AlibiBlockwiseAttentionConfig(query_chunk_size=128, key_chunk_size=512, platform="auto", backend="any")

    def candidate_cfgs(
        self, inv: Invocation[AlibiBlockwiseAttentionConfig, Array]
    ) -> list[AlibiBlockwiseAttentionConfig]:
        """Return candidate configurations."""
        return [self.heuristic_cfg(inv)]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        alibi_slopes: Float[Array, "..."] | None = None,
        alibi_bias: Float[Array, "..."] | None = None,
        attention_mask: Bool[Array, "..."] | None = None,
        q_segment_ids: Int[Array, "..."] | None = None,
        kv_segment_ids: Int[Array, "..."] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        mask_info: MaskInfo | None = None,
        *,
        softmax_scale: float | None = None,
        causal: bool = False,
        sliding_window: int | tuple[int, int] | None = None,
        logits_soft_cap: float | None = None,
        query_chunk_size: int | None = None,
        key_chunk_size: int | None = None,
        softmax_dtype: DTypeLike = jnp.float32,
        out_dtype: DTypeLike | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: AlibiBlockwiseAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
    ):
        """Create a ``jax.shard_map`` wrapper over batch/head axes."""
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        attention_mask, q_segment_ids, kv_segment_ids, q_positions, kv_positions, causal, sliding_window = (
            _extract_mask_info(
                mask_info,
                attention_mask,
                q_segment_ids,
                kv_segment_ids,
                q_positions,
                kv_positions,
                causal,
                sliding_window,
            )
        )
        arrays = (
            query,
            key,
            value,
            alibi_slopes,
            alibi_bias,
            attention_mask,
            q_segment_ids,
            kv_segment_ids,
            q_positions,
            kv_positions,
            softmax_aux,
        )
        present = tuple(i for i, arr in enumerate(arrays) if arr is not None)
        if len(in_specs) == len(arrays):
            mapped_in_specs = tuple(in_specs[i] for i in present)
        elif len(in_specs) == len(present):
            mapped_in_specs = tuple(in_specs)
        else:
            raise ValueError(f"in_specs must have {len(arrays)} or {len(present)} entries, got {len(in_specs)}")
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*local):
            full: list[Array | None] = [None] * len(arrays)
            for i, arr in zip(present, local, strict=True):
                full[i] = arr
            return self.run(
                full[0],  # type: ignore[arg-type]
                full[1],  # type: ignore[arg-type]
                full[2],  # type: ignore[arg-type]
                alibi_slopes=full[3],
                alibi_bias=full[4],
                attention_mask=full[5],
                q_segment_ids=full[6],
                kv_segment_ids=full[7],
                q_positions=full[8],
                kv_positions=full[9],
                softmax_aux=full[10],
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                query_chunk_size=query_chunk_size,
                key_chunk_size=key_chunk_size,
                softmax_dtype=softmax_dtype,
                out_dtype=out_dtype,
                precision=precision,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=mapped_in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, tuple(arrays[i] for i in present)


_alibi_blockwise_attention_executor: Executor[AlibiBlockwiseAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=5),
        persistent=PersistentCache("alibi-blockwise-attention", cfg_type=AlibiBlockwiseAttentionConfig),
    )
)


def alibi_blockwise_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    alibi_slopes: Float[Array, "..."] | None = None,
    alibi_bias: Float[Array, "..."] | None = None,
    attention_mask: Bool[Array, "..."] | None = None,
    q_segment_ids: Int[Array, "..."] | None = None,
    kv_segment_ids: Int[Array, "..."] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    mask_info: MaskInfo | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    query_chunk_size: int | None = None,
    key_chunk_size: int | None = None,
    softmax_dtype: DTypeLike = jnp.float32,
    out_dtype: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: AlibiBlockwiseAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Q/K-tiled online-softmax ALiBi attention through the ejkernel executor.

    Args:
        query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        alibi_slopes: Optional per-head ALiBi slopes.
        alibi_bias: Optional additive ALiBi bias tensor.
        attention_mask: Optional boolean attention mask.
        q_segment_ids: Optional query packed-document segment ids.
        kv_segment_ids: Optional key/value packed-document segment ids.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``.
        softmax_aux: Optional attention sink logits.
        mask_info: Optional :class:`~ejkernel.types.MaskInfo` providing masks,
            segment ids, and baked-in mask flags.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to enforce causal masking.
        sliding_window: Optional sliding window size or ``(left, right)`` pair.
        logits_soft_cap: Optional tanh logit soft cap.
        query_chunk_size: Query tile size (default: 128).
        key_chunk_size: Key/value tile size (default: 512).
        softmax_dtype: Online-softmax accumulation dtype (default: ``jnp.float32``).
        out_dtype: Output dtype (defaults to ``query.dtype``).
        precision: Optional JAX matmul precision.
        platform: Optional platform override (``"xla"``, ``"auto"``).
        cfg: Optional :class:`AlibiBlockwiseAttentionConfig`.
        mesh: Optional device mesh for ``shard_map`` execution.
        in_specs: Partition specs for input arrays.
        out_specs: Partition spec for output.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    return _alibi_blockwise_attention_executor(
        AlibiBlockwiseAttention(),
        query,
        key,
        value,
        alibi_slopes=alibi_slopes,
        alibi_bias=alibi_bias,
        attention_mask=attention_mask,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        softmax_aux=softmax_aux,
        mask_info=mask_info,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        query_chunk_size=query_chunk_size,
        key_chunk_size=key_chunk_size,
        softmax_dtype=softmax_dtype,
        out_dtype=out_dtype,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )


__all__ = (
    "AlibiBlockwiseAttention",
    "AlibiBlockwiseAttentionConfig",
    "alibi_blockwise_attention",
)
