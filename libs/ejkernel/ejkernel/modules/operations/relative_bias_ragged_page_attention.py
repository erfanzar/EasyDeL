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

"""Relative-Bias + Per-Token-Sink Ragged Paged Attention module with platform dispatch.

Implements continuous-batching paged attention over standard 5-D packed
``RaggedPagesCacheView`` caches with fused KV writes, bounded low-rank backward
relative position bias (``rel_states @ rel_proj`` gathered at
``0 <= q_pos - k_pos < rel_extent``), and per-token or static ``softmax_aux``
attention sinks (used by Inkling 2 / Inkling 2 Loop eSurge serving).
"""

from __future__ import annotations

import os
from typing import Literal

from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int32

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
from .configs import RelativeBiasRaggedPageAttentionConfig

__all__ = ("RelativeBiasRaggedPageAttention", "relative_bias_ragged_page_attention")


class RelativeBiasRaggedPageAttention(Kernel[RelativeBiasRaggedPageAttentionConfig, tuple[Array, Array]]):
    """Ragged Paged Attention with bounded low-rank relative position bias and per-token sinks.

    Dispatches between the TPU Pallas Toeplitz MXU + far-block-skip kernel
    (``Platform.PALLAS / Backend.TPU``, priority 10) and the cross-platform XLA
    blocked online-softmax fallback (``Platform.XLA / Backend.ANY``, priority 0).
    """

    def __init__(self):
        """Initialize the relative-bias ragged paged attention kernel."""
        super().__init__(op_id="relative_bias_ragged_page_attention")

    def get_impl(self, cfg: RelativeBiasRaggedPageAttentionConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        platform = detect_platform("relative_bias_ragged_page_attention", cfg.platform, prefer_pallas=True)
        return kernel_registry.get("relative_bias_ragged_page_attention", platform=platform, backend=cfg.backend)

    def run(
        self,
        queries: Float[Array, "total_tokens num_q_heads head_dim"],
        keys: Float[Array, "total_tokens num_kv_heads head_dim"],
        values: Float[Array, "total_tokens num_kv_heads head_dim"],
        kv_cache: Float[
            Array,
            "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded",
        ],
        kv_lens: Int32[Array, "max_num_seqs"],
        block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
        query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
        distribution: Int32[Array, "3"],
        rel_states: Float[Array, "total_tokens num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | None = None,
        logits_soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        vmem_limit_bytes: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: RelativeBiasRaggedPageAttentionConfig,
    ) -> tuple[
        Float[Array, "total_tokens num_q_heads head_dim"],
        Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
    ]:
        """Execute relative-bias ragged paged attention with the resolved backend."""
        cfg_backend = getattr(cfg, "backend", Backend.ANY)
        if platform is not None:
            cfg = RelativeBiasRaggedPageAttentionConfig(
                chunk_prefill_size=cfg.chunk_prefill_size,
                num_kv_pages_per_block=cfg.num_kv_pages_per_block,
                num_queries_per_block=cfg.num_queries_per_block,
                vmem_limit_bytes=vmem_limit_bytes if vmem_limit_bytes is not None else cfg.vmem_limit_bytes,
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            queries=queries,
            keys=keys,
            values=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            block_tables=block_tables,
            query_start_loc=query_start_loc,
            distribution=distribution,
            rel_states=rel_states,
            rel_proj=rel_proj,
            softmax_aux=softmax_aux,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            logits_soft_cap=logits_soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            chunk_prefill_size=cfg.chunk_prefill_size,
            num_kv_pages_per_block=cfg.num_kv_pages_per_block,
            num_queries_per_block=cfg.num_queries_per_block,
            vmem_limit_bytes=vmem_limit_bytes if vmem_limit_bytes is not None else cfg.vmem_limit_bytes,
        )

    def heuristic_cfg(
        self,
        inv: Invocation[RelativeBiasRaggedPageAttentionConfig, tuple[Array, Array]] | None,
    ) -> RelativeBiasRaggedPageAttentionConfig:
        """Return default heuristic configuration."""
        del inv
        return RelativeBiasRaggedPageAttentionConfig(platform="auto", backend="any")

    def candidate_cfgs(
        self,
        inv: Invocation[RelativeBiasRaggedPageAttentionConfig, tuple[Array, Array]],
    ):
        """Return candidate configurations for optional autotuning."""
        return [
            self.heuristic_cfg(inv),
            RelativeBiasRaggedPageAttentionConfig(
                num_kv_pages_per_block=4,
                num_queries_per_block=32,
                platform="auto",
                backend="any",
            ),
            RelativeBiasRaggedPageAttentionConfig(
                num_kv_pages_per_block=8,
                num_queries_per_block=16,
                platform="auto",
                backend="any",
            ),
        ]

    def create_shard_map_wrapper(
        self,
        queries: Float[Array, "total_tokens num_q_heads head_dim"],
        keys: Float[Array, "total_tokens num_kv_heads head_dim"],
        values: Float[Array, "total_tokens num_kv_heads head_dim"],
        kv_cache: Float[
            Array,
            "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded",
        ],
        kv_lens: Int32[Array, "max_num_seqs"],
        block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
        query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
        distribution: Int32[Array, "3"],
        rel_states: Float[Array, "total_tokens num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Float[Array, "..."] | None = None,
        softmax_scale: float | None = None,
        sliding_window: int | None = None,
        logits_soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        vmem_limit_bytes: int | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: RelativeBiasRaggedPageAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
        check_vma: bool = False,
    ):
        """Build a ``shard_map`` wrapper over head / page mesh axes.

        ``in_specs`` covers the 8 required tensors plus optional
        ``(rel_states, rel_proj, softmax_aux)`` (8 to 11 entries; unused
        optional entries may be ``None``).
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if not (8 <= len(in_specs) <= 11):
            raise ValueError(f"Expected 8 to 11 in_specs entries, got {len(in_specs)}.")
        if (rel_states is None) != (rel_proj is None):
            raise ValueError("rel_states and rel_proj must either both be provided or both be None.")

        active_cfg = cfg or self.heuristic_cfg(None)
        has_rel = rel_states is not None and rel_proj is not None
        has_aux = softmax_aux is not None

        used_in_specs: list[PartitionSpec] = list(in_specs[:8])  # type: ignore[arg-type]
        extra_args: list[Array] = []
        if has_rel:
            if len(in_specs) < 10 or in_specs[8] is None or in_specs[9] is None:
                raise ValueError("in_specs[8] and in_specs[9] must be provided when rel_states/rel_proj are set.")
            used_in_specs.append(in_specs[8])
            used_in_specs.append(in_specs[9])
            extra_args.append(rel_states)
            extra_args.append(rel_proj)
        if has_aux:
            aux_idx = 10 if len(in_specs) >= 11 else 8
            if len(in_specs) <= aux_idx or in_specs[aux_idx] is None:
                raise ValueError("in_specs entry for softmax_aux must be provided when softmax_aux is set.")
            used_in_specs.append(in_specs[aux_idx])
            extra_args.append(softmax_aux)

        def _wrapper(q, k, v, cache, kv_l, bt, qsl, dist, *rest):
            it = iter(rest)
            rs = next(it) if has_rel else None
            rp = next(it) if has_rel else None
            aux = next(it) if has_aux else None
            return self.run(
                queries=q,
                keys=k,
                values=v,
                kv_cache=cache,
                kv_lens=kv_l,
                block_tables=bt,
                query_start_loc=qsl,
                distribution=dist,
                rel_states=rs,
                rel_proj=rp,
                softmax_aux=aux,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                vmem_limit_bytes=vmem_limit_bytes,
                platform=platform,
                cfg=active_cfg,
            )

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=tuple(used_in_specs),
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (queries, keys, values, kv_cache, kv_lens, block_tables, query_start_loc, distribution, *extra_args)
        return shard_map_fn, call_args


_relative_bias_rpa_executor: Executor[RelativeBiasRaggedPageAttentionConfig, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=2, iters=10),
        persistent=PersistentCache(
            "relative-bias-ragged-page-attention",
            cfg_type=RelativeBiasRaggedPageAttentionConfig,
        ),
    )
)


def relative_bias_ragged_page_attention(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    keys: Float[Array, "total_tokens num_kv_heads head_dim"],
    values: Float[Array, "total_tokens num_kv_heads head_dim"],
    kv_cache: Float[
        Array,
        "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded",
    ],
    kv_lens: Int32[Array, "max_num_seqs"],
    block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
    query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
    distribution: Int32[Array, "3"],
    rel_states: Float[Array, "total_tokens num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RelativeBiasRaggedPageAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, PartitionSpec] | None = None,
) -> tuple[
    Float[Array, "total_tokens num_q_heads head_dim"],
    Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
]:
    """Compute ragged paged attention with bounded relative position bias, per-token sinks, and fused KV write.

    Args:
        queries: Packed queries ``[total_tokens, num_q_heads, head_dim]``.
        keys: Packed keys ``[total_tokens, num_kv_heads, head_dim]`` written into ``kv_cache``.
        values: Packed values ``[total_tokens, num_kv_heads, head_dim]`` written into ``kv_cache``.
        kv_cache: Standard 5-D packed paged KV cache (donated).
        kv_lens: Per-sequence KV lengths including new tokens ``[max_num_seqs]``.
        block_tables: Flattened page table ``[max_num_seqs * pages_per_seq]``.
        query_start_loc: Cumulative token offsets ``[max_num_seqs + 1]``.
        distribution: Batch split ``[decode_end, prefill_end, total_seqs]``.
        rel_states: Optional per-token relative states ``[total_tokens, num_q_heads, d_rel]``.
        rel_proj: Optional distance projection matrix ``[d_rel, rel_extent]``.
        softmax_aux: Optional attention sinks (per-token ``[T, Hq]`` / ``[T, Hq, S]`` or static ``[Hq]``).
        softmax_scale: Logit scale (defaults to ``head_dim ** -0.5``).
        sliding_window: Optional causal sliding-window width ``W``.
        logits_soft_cap: Optional tanh logit soft cap.
        q_scale: Optional query scale.
        k_scale: Optional key scale.
        v_scale: Optional value scale.
        chunk_prefill_size: Optional prefill chunk size override.
        num_kv_pages_per_block: Optional KV pages per kernel block override.
        num_queries_per_block: Optional query tokens per kernel block override.
        vmem_limit_bytes: Optional TPU VMEM budget hint.
        platform: Optional backend override (``"pallas"``, ``"xla"``, ``"auto"``).
        cfg: Optional :class:`RelativeBiasRaggedPageAttentionConfig`.
        mesh: Optional JAX device mesh for ``shard_map`` execution.
        in_specs: Partition specs for ``shard_map`` inputs.
        out_specs: Partition specs ``(output_spec, kv_cache_spec)``.

    Returns:
        Tuple ``(attention_output, updated_kv_cache)``.
    """
    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    has_explicit_cfg = any(
        x is not None
        for x in (cfg, chunk_prefill_size, num_kv_pages_per_block, num_queries_per_block, vmem_limit_bytes, platform)
    )
    if has_explicit_cfg:
        base = (
            cfg if cfg is not None else RelativeBiasRaggedPageAttentionConfig(platform=platform or "auto", backend="any")
        )
        resolved_cfg: RelativeBiasRaggedPageAttentionConfig | None = RelativeBiasRaggedPageAttentionConfig(
            chunk_prefill_size=chunk_prefill_size if chunk_prefill_size is not None else base.chunk_prefill_size,
            num_kv_pages_per_block=(
                num_kv_pages_per_block if num_kv_pages_per_block is not None else base.num_kv_pages_per_block
            ),
            num_queries_per_block=(
                num_queries_per_block if num_queries_per_block is not None else base.num_queries_per_block
            ),
            vmem_limit_bytes=vmem_limit_bytes if vmem_limit_bytes is not None else base.vmem_limit_bytes,
            platform=platform or base.platform,
            backend=Backend.ANY if platform == "xla" else base.backend,
        )
    else:
        resolved_cfg = None

    return _relative_bias_rpa_executor(
        RelativeBiasRaggedPageAttention(),
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        block_tables=block_tables,
        query_start_loc=query_start_loc,
        distribution=distribution,
        rel_states=rel_states,
        rel_proj=rel_proj,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        vmem_limit_bytes=vmem_limit_bytes,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=resolved_cfg,
    )
