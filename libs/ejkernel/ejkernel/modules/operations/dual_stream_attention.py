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

"""Dual-Stream Hybrid Attention module with automatic platform dispatch.

Implements GLM-5.4-style dual-stream attention where queries attend
simultaneously over a global KV stream (e.g. Pass-1 cached keys/values) and a
local sliding-window KV stream (e.g. Pass-2 local keys/values of width ``W``)
under a single joint softmax normalizer.

On TPU, sequences meeting SplashAttention alignment run through two Pallas
SplashAttention kernels merged in fp32 with an exact ``custom_vjp`` backward
pass. Everywhere else (CPU/GPU, decode, explicit masks, or unaligned shapes)
the operation runs on the exact XLA blocked online-softmax fallback.
"""

from __future__ import annotations

import os
from typing import Literal

from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.ops import (
    AutotunePolicy,
    BwdParams,
    ConfigCache,
    ConfigSelectorChain,
    Executor,
    FwdParams,
    Invocation,
    Kernel,
    Tuner,
)
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from ._sequence_parallel import (
    build_hybrid_q_sequences,
    gather_sequence_metadata,
    hybrid_chunk_len_divisor,
    hybrid_kv_to_full_seq,
    hybrid_out_to_sharded,
    hybrid_q_group_index,
    hybrid_q_metadata_to_sub,
    hybrid_q_to_sub,
    local_head_count,
    plan_hybrid_ulysses_heads,
    plan_ulysses_heads,
    spec_uses_axis,
    ulysses_4d_pairwise_to_full_seq,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import DualStreamAttentionConfig

_OPTIONAL_ARRAY_FIELDS = (
    "g_q_seg",
    "g_kv_seg",
    "l_q_seg",
    "l_kv_seg",
    "global_mask",
    "local_mask",
)


class DualStreamAttention(Kernel[DualStreamAttentionConfig, Array]):
    """Dual-Stream Hybrid Attention kernel (global + local sliding-window KV).

    Dispatches between the TPU Pallas SplashAttention dual-stream kernel and
    the cross-platform XLA blocked online-softmax fallback registered under
    ``"dual_stream_attention"``.
    """

    def __init__(self):
        """Initialize the dual-stream attention kernel."""
        super().__init__(op_id="dual_stream_attention")

    def get_impl(self, cfg: DualStreamAttentionConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        platform = detect_platform("dual_stream_attention", cfg.platform, prefer_pallas=True)
        return kernel_registry.get("dual_stream_attention", platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch num_q_heads q_len head_dim"],
        k_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
        v_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
        k_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
        v_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
        g_q_seg: Int[Array, "batch q_len"] | None = None,
        g_kv_seg: Int[Array, "batch kv_g_len"] | None = None,
        l_q_seg: Int[Array, "batch q_len"] | None = None,
        l_kv_seg: Int[Array, "batch kv_l_len"] | None = None,
        global_mask: Bool[Array, "batch mask_heads q_len kv_g_len"] | None = None,
        local_mask: Bool[Array, "batch mask_heads q_len kv_l_len"] | None = None,
        softmax_scale: float | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: DualStreamAttentionConfig,
    ) -> Float[Array, "batch num_q_heads q_len head_dim"]:
        """Execute dual-stream attention with the resolved backend."""
        cfg_backend = getattr(cfg, "backend", Backend.ANY)
        if platform is not None:
            cfg = DualStreamAttentionConfig(
                fwd_params=getattr(cfg, "fwd_params", None),
                bwd_params=getattr(cfg, "bwd_params", None),
                sliding_window=int(getattr(cfg, "sliding_window", 128)),
                overlap=bool(getattr(cfg, "overlap", True)),
                q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
                kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 1024)),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            k_global=k_global,
            v_global=v_global,
            k_local=k_local,
            v_local=v_local,
            g_q_seg=g_q_seg,
            g_kv_seg=g_kv_seg,
            l_q_seg=l_q_seg,
            l_kv_seg=l_kv_seg,
            global_mask=global_mask,
            local_mask=local_mask,
            softmax_scale=softmax_scale,
            sliding_window=int(getattr(cfg, "sliding_window", 128)),
            overlap=bool(getattr(cfg, "overlap", True)),
            fwd_params=getattr(cfg, "fwd_params", None),
            bwd_params=getattr(cfg, "bwd_params", None),
            q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
            kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 1024)),
        )

    def heuristic_cfg(self, inv: Invocation[DualStreamAttentionConfig, Array]) -> DualStreamAttentionConfig:
        """Return default heuristic configuration."""
        del inv
        return DualStreamAttentionConfig(
            fwd_params=FwdParams(q_blocksize=512, kv_blocksize=512),
            bwd_params=BwdParams(q_blocksize=512, kv_blocksize=512),
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[DualStreamAttentionConfig, Array]):
        """Return candidate configurations for optional autotuning."""
        return [
            self.heuristic_cfg(inv),
            DualStreamAttentionConfig(
                fwd_params=FwdParams(q_blocksize=256, kv_blocksize=256),
                bwd_params=BwdParams(q_blocksize=256, kv_blocksize=256),
                platform="auto",
                backend="any",
            ),
        ]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_q_heads q_len head_dim"],
        k_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
        v_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
        k_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
        v_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
        g_q_seg: Int[Array, "batch q_len"] | None = None,
        g_kv_seg: Int[Array, "batch kv_g_len"] | None = None,
        l_q_seg: Int[Array, "batch q_len"] | None = None,
        l_kv_seg: Int[Array, "batch kv_l_len"] | None = None,
        global_mask: Bool[Array, "batch mask_heads q_len kv_g_len"] | None = None,
        local_mask: Bool[Array, "batch mask_heads q_len kv_l_len"] | None = None,
        softmax_scale: float | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: DualStreamAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a differentiable ``shard_map`` wrapper over ``(batch, head, seq)`` axes.

        Optional non-``None`` array operands (``g_q_seg``, ``g_kv_seg``,
        ``l_q_seg``, ``l_kv_seg``, ``global_mask``, ``local_mask``) ride after
        the five required tensors in that exact order, and ``in_specs`` must
        carry one :class:`PartitionSpec` per supplied operand.

        When ``sequence_axis_name`` shards the sequence axis (dim 2 in BHTD)
        with mesh size ``> 1``, the wrapper runs single-pass Ulysses
        ``all_to_all`` (``sp <-> heads``), gathering segment IDs and swapping
        or gathering GQA KV streams cleanly so the underlying Pallas/XLA kernel
        sees the full sequence on ``local_q_heads // sp_size`` heads.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        optional_values = {
            "g_q_seg": g_q_seg,
            "g_kv_seg": g_kv_seg,
            "l_q_seg": l_q_seg,
            "l_kv_seg": l_kv_seg,
            "global_mask": global_mask,
            "local_mask": local_mask,
        }
        extras = [(name, optional_values[name]) for name in _OPTIONAL_ARRAY_FIELDS if optional_values[name] is not None]
        n_operands = 5 + len(extras)
        if len(in_specs) != n_operands:
            raise ValueError(
                f"in_specs must have {n_operands} entries for 5 required operands + {[n for n, _ in extras]}, "
                f"got {len(in_specs)}."
            )
        extra_names = tuple(name for name, _ in extras)
        extra_specs = tuple(in_specs[5:])
        active_cfg = cfg or self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = DualStreamAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "dual_stream_attention",
            mesh,
            in_specs[0],
            seq_axis=2,
            sequence_axis_name=sequence_axis_name,
        )
        plan_g = None
        plan_l = None
        hybrid_g = None
        hybrid_l = None
        hybrid_q_sequences = None
        hybrid_chunk_len = 0
        local_q_heads = 0
        if use_sp:
            assert sequence_axis_name is not None
            if not spec_uses_axis(out_specs, 2, sequence_axis_name):
                raise ValueError(
                    f"dual_stream_attention sequence-parallel execution requires out_specs[2] to shard on "
                    f"{sequence_axis_name!r}, got {out_specs}."
                )
            local_q_heads = local_head_count(int(query.shape[1]), mesh, in_specs[0], head_axis=1)
            local_kv_g_heads = local_head_count(int(k_global.shape[1]), mesh, in_specs[1], head_axis=1)
            local_kv_l_heads = local_head_count(int(k_local.shape[1]), mesh, in_specs[3], head_axis=1)
            plan_g = plan_ulysses_heads(local_q_heads, local_kv_g_heads, sp_size, sequence_axis_name)
            plan_l = plan_ulysses_heads(local_q_heads, local_kv_l_heads, sp_size, sequence_axis_name)
            if plan_g is None or plan_l is None:
                # Fall back to Hybrid Ulysses (sp_h) x Zigzag Q-Shard (sp_q) on TPU Pallas SplashAttention.
                req_plat = platform or active_cfg.platform
                resolved_plat = detect_platform("dual_stream_attention", req_plat, prefer_pallas=True)
                total_q_len = int(query.shape[2])
                total_kv_g_len = int(k_global.shape[2])
                total_kv_l_len = int(k_local.shape[2])
                head_dim = int(query.shape[3])
                if (
                    resolved_plat == Platform.PALLAS
                    and global_mask is None
                    and local_mask is None
                    and total_q_len == total_kv_g_len == total_kv_l_len
                    and head_dim % 128 == 0
                ):
                    for allow_half_swap in (True, False):
                        cand_g = plan_hybrid_ulysses_heads(
                            local_q_heads,
                            local_kv_g_heads,
                            sp_size,
                            sequence_axis_name,
                            allow_half_swap=allow_half_swap,
                        )
                        cand_l = plan_hybrid_ulysses_heads(
                            local_q_heads,
                            local_kv_l_heads,
                            sp_size,
                            sequence_axis_name,
                            allow_half_swap=allow_half_swap,
                        )
                        if cand_g is None or cand_l is None:
                            continue
                        div = hybrid_chunk_len_divisor(cand_g)
                        q_sub = total_q_len // cand_g.sp_q
                        if (
                            total_q_len % div == 0
                            and total_q_len % cand_g.sp_q == 0
                            and (total_q_len // div) >= 128
                            and (total_q_len // div) % 128 == 0
                            and q_sub >= 128
                            and q_sub % 128 == 0
                        ):
                            hybrid_g = cand_g
                            hybrid_l = cand_l
                            hybrid_chunk_len = total_q_len // div
                            hybrid_q_sequences = build_hybrid_q_sequences(total_q_len, cand_g)
                            break
                if hybrid_g is None or hybrid_l is None:
                    raise ValueError(
                        "dual_stream_attention Ulysses sequence parallelism requires local query heads "
                        f"({local_q_heads}) to be divisible by {sequence_axis_name!r} size ({sp_size}) and by "
                        f"local KV heads (global={local_kv_g_heads}, local={local_kv_l_heads}), or TPU Pallas "
                        "Hybrid Ulysses x Zigzag Q-Shard alignment (seq_len // sp_size % 128 == 0, head_dim % 128 == 0)."
                    )

        use_hybrid = use_sp and hybrid_g is not None and hybrid_l is not None
        kg_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 2, sequence_axis_name)
        vg_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 2, sequence_axis_name)
        kl_seq_sharded = use_sp and spec_uses_axis(in_specs[3], 2, sequence_axis_name)
        vl_seq_sharded = use_sp and spec_uses_axis(in_specs[4], 2, sequence_axis_name)

        def _wrapper(q, kg, vg, kl, vl, *rest):
            if use_hybrid:
                assert sequence_axis_name is not None and hybrid_g is not None and hybrid_l is not None
                assert hybrid_q_sequences is not None
                from ejkernel.kernels._pallas.tpu.dual_stream_attention._pallas_impl_fwd import (
                    dual_stream_attention_tpu_with_q_sequences,
                )

                q_sub = hybrid_q_to_sub(q, hybrid_g, seq_axis=2, head_axis=1)
                # Fuse KV per stream (kg,vg) and (kl,vl) rather than across both streams
                # so XLA can overlap local-stream KV collectives with global-stream Splash compute.
                kg_u, vg_u = hybrid_kv_to_full_seq(
                    (kg, vg),
                    hybrid_g,
                    seq_axis=2,
                    head_axis=1,
                    is_seq_sharded=(kg_seq_sharded, vg_seq_sharded),
                )
                kl_u, vl_u = hybrid_kv_to_full_seq(
                    (kl, vl),
                    hybrid_l,
                    seq_axis=2,
                    head_axis=1,
                    is_seq_sharded=(kl_seq_sharded, vl_seq_sharded),
                )
                raw_extras = dict(zip(extra_names, rest, strict=True))
                raw_specs = dict(zip(extra_names, extra_specs, strict=True))
                gq_raw = raw_extras.get("g_q_seg")
                gkv_raw = raw_extras.get("g_kv_seg")
                lq_raw = raw_extras.get("l_q_seg")
                lkv_raw = raw_extras.get("l_kv_seg")

                gq_sub = (
                    hybrid_q_metadata_to_sub(
                        gq_raw,
                        hybrid_g,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["g_q_seg"], 1, sequence_axis_name),
                    )
                    if gq_raw is not None
                    else None
                )
                if gkv_raw is not None:
                    gkv_full = gather_sequence_metadata(
                        gkv_raw,
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["g_kv_seg"], 1, sequence_axis_name),
                    )
                elif gq_raw is not None:
                    gkv_full = gather_sequence_metadata(
                        gq_raw,
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["g_q_seg"], 1, sequence_axis_name),
                    )
                else:
                    gkv_full = None

                lq_sub = (
                    hybrid_q_metadata_to_sub(
                        lq_raw,
                        hybrid_l,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["l_q_seg"], 1, sequence_axis_name),
                    )
                    if lq_raw is not None
                    else gq_sub
                )
                if lkv_raw is not None:
                    lkv_full = gather_sequence_metadata(
                        lkv_raw,
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["l_kv_seg"], 1, sequence_axis_name),
                    )
                elif lq_raw is not None:
                    lkv_full = gather_sequence_metadata(
                        lq_raw,
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(raw_specs["l_q_seg"], 1, sequence_axis_name),
                    )
                else:
                    lkv_full = gkv_full

                out_sub = dual_stream_attention_tpu_with_q_sequences(
                    query=q_sub,
                    k_global=kg_u,
                    v_global=vg_u,
                    k_local=kl_u,
                    v_local=vl_u,
                    g_q_seg=gq_sub,
                    g_kv_seg=gkv_full,
                    l_q_seg=lq_sub,
                    l_kv_seg=lkv_full,
                    q_sequences=hybrid_q_sequences,
                    q_shard_idx=hybrid_q_group_index(hybrid_g),
                    num_q_shards=hybrid_g.sp_q,
                    chunk_len=hybrid_chunk_len,
                    softmax_scale=softmax_scale,
                    sliding_window=int(getattr(active_cfg, "sliding_window", 128)),
                    overlap=bool(getattr(active_cfg, "overlap", True)),
                    fwd_params=getattr(active_cfg, "fwd_params", None),
                    bwd_params=getattr(active_cfg, "bwd_params", None),
                )
                return hybrid_out_to_sharded(out_sub, hybrid_g, seq_axis=2, head_axis=1)

            if use_sp:
                assert sequence_axis_name is not None and plan_g is not None and plan_l is not None
                q_u = ulysses_to_full_seq(q, sequence_axis_name, seq_axis=2, head_axis=1)
                kg_u, vg_u = ulysses_secondary_tuple_to_full_seq(
                    (kg, vg),
                    plan_g,
                    seq_axis=2,
                    head_axis=1,
                    is_seq_sharded=(kg_seq_sharded, vg_seq_sharded),
                )
                kl_u, vl_u = ulysses_secondary_tuple_to_full_seq(
                    (kl, vl),
                    plan_l,
                    seq_axis=2,
                    head_axis=1,
                    is_seq_sharded=(kl_seq_sharded, vl_seq_sharded),
                )
                aligned_extras = {}
                for name, val, spec in zip(extra_names, rest, extra_specs, strict=True):
                    if name in ("global_mask", "local_mask"):
                        aligned_extras[name] = ulysses_4d_pairwise_to_full_seq(
                            val, spec, sequence_axis_name, sp_size=sp_size, local_q_heads=local_q_heads
                        )
                    else:
                        aligned_extras[name] = gather_sequence_metadata(
                            val,
                            sequence_axis_name,
                            seq_axis=1,
                            is_sharded=spec_uses_axis(spec, 1, sequence_axis_name),
                        )
                out_u = self.run(
                    query=q_u,
                    k_global=kg_u,
                    v_global=vg_u,
                    k_local=kl_u,
                    v_local=vl_u,
                    softmax_scale=softmax_scale,
                    platform=platform,
                    cfg=active_cfg,
                    **aligned_extras,
                )
                return ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=2, head_axis=1)
            return self.run(
                query=q,
                k_global=kg,
                v_global=vg,
                k_local=kl,
                v_local=vl,
                softmax_scale=softmax_scale,
                platform=platform,
                cfg=active_cfg,
                **dict(zip(extra_names, rest, strict=True)),
            )

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (query, k_global, v_global, k_local, v_local, *(val for _, val in extras))
        return shard_map_fn, call_args


_dual_stream_attention_executor: Executor[DualStreamAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=2, iters=10),
        persistent=PersistentCache("dual-stream-attention", cfg_type=DualStreamAttentionConfig),
    )
)


def dual_stream_attention(
    query: Float[Array, "batch num_q_heads q_len head_dim"],
    k_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
    v_global: Float[Array, "batch num_kv_heads kv_g_len head_dim"],
    k_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
    v_local: Float[Array, "batch num_kv_heads kv_l_len head_dim"],
    g_q_seg: Int[Array, "batch q_len"] | None = None,
    g_kv_seg: Int[Array, "batch kv_g_len"] | None = None,
    l_q_seg: Int[Array, "batch q_len"] | None = None,
    l_kv_seg: Int[Array, "batch kv_l_len"] | None = None,
    global_mask: Bool[Array, "batch mask_heads q_len kv_g_len"] | None = None,
    local_mask: Bool[Array, "batch mask_heads q_len kv_l_len"] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    overlap: bool | None = None,
    q_chunk_size: int | None = None,
    kv_chunk_size: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: DualStreamAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch num_q_heads q_len head_dim"]:
    """Compute exact joint-softmax attention over global + local sliding-window KV streams.

    Args:
        query: Queries ``[batch, num_q_heads, q_len, head_dim]``.
        k_global: Global-stream keys ``[batch, num_kv_heads, kv_g_len, head_dim]``.
        v_global: Global-stream values ``[batch, num_kv_heads, kv_g_len, head_dim]``.
        k_local: Local-stream keys ``[batch, num_kv_heads, kv_l_len, head_dim]``.
        v_local: Local-stream values ``[batch, num_kv_heads, kv_l_len, head_dim]``.
        g_q_seg: Optional global-stream query segment IDs ``[batch, q_len]``.
        g_kv_seg: Optional global-stream KV segment IDs ``[batch, kv_g_len]``.
        l_q_seg: Optional local-stream query segment IDs ``[batch, q_len]``.
        l_kv_seg: Optional local-stream KV segment IDs ``[batch, kv_l_len]``.
        global_mask: Optional explicit boolean mask ``[batch, 1|Hq, q_len, kv_g_len]``.
        local_mask: Optional explicit boolean mask ``[batch, 1|Hq, q_len, kv_l_len]``.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        sliding_window: Local sliding-window width ``W`` (default 128).
        overlap: If ``True`` (default), Stream 1 uses causal ``k <= q``; if ``False``,
            Stream 1 uses disjoint shifted causal ``k <= q - W``.
        q_chunk_size: Query chunk size for blocked XLA fallback (default 512).
        kv_chunk_size: Global-KV chunk size for blocked XLA fallback (default 1024).
        platform: Optional backend override (``"pallas"``, ``"xla"``, ...).
        cfg: Optional :class:`DualStreamAttentionConfig`.
        mesh: Optional JAX device mesh for ``shard_map`` execution.
        in_specs: Partition specs matching ``(query, k_global, v_global, k_local, v_local, *optional_non_none)``.
        out_specs: Output partition spec.
        sequence_axis_name: Optional mesh axis name for Ulysses ``all_to_all``
            sequence parallelism when inputs are sharded along sequence dim 2.

    Returns:
        Attention output ``[batch, num_q_heads, q_len, head_dim]``.
    """
    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    base = cfg if cfg is not None else DualStreamAttentionConfig(platform=platform or "auto", backend="any")
    resolved_cfg = DualStreamAttentionConfig(
        fwd_params=base.fwd_params,
        bwd_params=base.bwd_params,
        sliding_window=int(sliding_window) if sliding_window is not None else int(getattr(base, "sliding_window", 128)),
        overlap=bool(overlap) if overlap is not None else bool(getattr(base, "overlap", True)),
        q_chunk_size=int(q_chunk_size) if q_chunk_size is not None else int(getattr(base, "q_chunk_size", 512)),
        kv_chunk_size=int(kv_chunk_size) if kv_chunk_size is not None else int(getattr(base, "kv_chunk_size", 1024)),
        platform=platform or base.platform,
        backend=Backend.ANY if platform == "xla" else base.backend,
    )
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _dual_stream_attention_executor(
        DualStreamAttention(),
        query=query,
        k_global=k_global,
        v_global=v_global,
        k_local=k_local,
        v_local=v_local,
        g_q_seg=g_q_seg,
        g_kv_seg=g_kv_seg,
        l_q_seg=l_q_seg,
        l_kv_seg=l_kv_seg,
        global_mask=global_mask,
        local_mask=local_mask,
        softmax_scale=softmax_scale,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=resolved_cfg,
        **sp_kwargs,
    )
