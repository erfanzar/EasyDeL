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


"""Ring Attention module with automatic optimization.

This module implements Ring Attention, a distributed attention mechanism that enables
efficient processing of extremely long sequences by distributing computation across
multiple devices in a ring topology. Unlike standard attention which requires all KV
pairs to fit in a single device's memory, Ring Attention overlaps communication and
computation through pipelining.

Ring Attention is particularly valuable for:
    - Ultra-long sequence processing (100K+ tokens)
    - Training large language models with long contexts
    - Distributed inference scenarios
    - Memory-constrained environments requiring sequence parallelism

Key Innovation:
    Ring Attention partitions the KV pairs across devices and uses a ring-based
    communication pattern to stream KV blocks through each device. Each device:
    1. Computes attention with its local KV block
    2. Passes the KV block to the next device in the ring
    3. Receives the next KV block from the previous device
    4. Continues until all KV blocks have been processed

    This achieves O(N) memory per device while maintaining O(N^2) computation.

Mathematical Foundation:
    For a sequence of length N split across D devices:
    - Each device holds N/D query tokens
    - KV pairs are rotated through the ring
    - Attention is computed incrementally: softmax_i = exp(QK_i^T) / sum_j(exp(QK_j^T))
    - Running statistics (max, sum) are maintained for numerical stability

Communication Pattern:
    Device 0: KV_0 -> KV_1 -> ... -> KV_{D-1}
    Device 1: KV_1 -> KV_2 -> ... -> KV_0
    Device i: KV_i -> KV_{i+1} -> ... -> KV_{i-1} (mod D)

Performance Characteristics:
    - Memory: O(N/D) per device vs O(N) for standard attention
    - Computation: O(N^2/D) per device (same asymptotic cost)
    - Communication: O(N) per device (bandwidth-efficient with overlap)

References:
    Liu et al., "Ring Attention with Blockwise Transformers for Near-Infinite Context"
    https://arxiv.org/abs/2310.01889
"""

from __future__ import annotations

import os
import typing
from typing import Literal

from jax import lax, shard_map
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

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
from ejkernel.types.mask import MaskInfo

from ..base import detect_platform
from ._sequence_parallel import (
    gather_sequence_metadata,
    hybrid_kv_to_full_seq,
    hybrid_out_to_sharded,
    hybrid_q_group_index,
    hybrid_q_metadata_to_sub,
    hybrid_q_to_sub,
    hybrid_slice_softmax_aux,
    is_sequence_sharded,
    local_head_count,
    plan_ulysses_heads,
    resolve_pallas_hybrid_plan,
    resolve_splash_block_size,
    slice_softmax_aux_for_rank,
    spec_uses_axis,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import RingAttentionConfig

_RING_CONFIG_FIELDS = frozenset(getattr(RingAttentionConfig, "__dataclass_fields__", ()))
_resolve_splash_block_size = resolve_splash_block_size


def _normalize_ring_cfg(
    cfg: RingAttentionConfig | dict | None,
    default: RingAttentionConfig,
) -> RingAttentionConfig:
    """Restore executor-serialised ring configs before running ``shard_map``."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return RingAttentionConfig.from_dict({k: v for k, v in cfg.items() if k in _RING_CONFIG_FIELDS})
    return cfg


if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from ejkernel.kernels._pallas.tpu.blocksparse_attention._masks import Mask


class RingAttention(Kernel[RingAttentionConfig, Array]):
    """Ring Attention with custom optimization logic.

    Implements distributed attention using ring communication topology for
    processing ultra-long sequences across multiple devices with memory efficiency.

    Features:
        - Distributed KV processing via ring communication
        - Overlapped computation and communication for efficiency
        - Causal and non-causal attention support
        - Sliding window attention for local patterns
        - Attention sink mechanism for long-context stability
        - Configurable chunk sizes for memory-computation tradeoffs
        - Gradient checkpointing support for training
        - Multiple platform support (Triton/Pallas/CUDA/XLA)

    The implementation maintains numerical stability through:
        - Online softmax with running max/sum statistics
        - Logit soft capping to prevent overflow
        - Float32 logit accumulation (configurable)

    Typical Usage Patterns:
        - Multi-GPU training with sequence parallelism
        - Long-context inference on multiple devices
        - Blockwise transformer architectures
    """

    version = "1"

    def __init__(self):
        """Initialize Ring Attention module.

        Sets up the kernel with the operation identifier for registry lookup
        and distributed execution management.
        """
        super().__init__(op_id="ring_attention")

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
        q_position_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_position_ids: Int[Array, "batch seq_len_k"] | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        mask_builder: Callable[[int, int, int, int, int], Mask] | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        chunk_size: int | None = None,
        causal: bool = False,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        axis_name: str | None = None,
        fused_backward: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: RingAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
        sequence_axis_name: str | None = None,
    ):
        """Create a shard_map wrapper specifically for ring attention.

        When ``sequence_parallel_mode`` is ``"auto"`` (default) or ``"ulysses"``
        and the local query head count is divisible by the sequence-parallel
        axis size (with ``bias is None`` and ``mask_builder is None``), runs
        single-pass Ulysses ``all_to_all`` (``sp <-> heads``) instead of
        ``sp_size`` serialized ring ``ppermute`` steps. On TPU Pallas with
        SplashAttention-aligned full-sequence shapes, dispatches directly to
        native-dtype single-pass Pallas SplashAttention (avoiding both ring
        serialization and the Pallas ring path's FP32 QKV upcast).

        Args:
            query: Query tensor to be sharded
            key: Key tensor to be sharded
            value: Value tensor to be sharded
            q_segment_ids: Optional query segment IDs
            kv_segment_ids: Optional KV segment IDs
            softmax_aux: Optional attention sink logits
            bias: Optional bias tensor
            mask_builder: Optional custom mask builder function
            sliding_window: Window size for local attention
            chunk_size: Chunk size for chunked causal attention
            causal: Whether to use causal masking
            logits_soft_cap: Soft cap value for attention logits
            softmax_scale: Scaling factor for attention scores
            axis_name: Axis name for ring / sequence-parallel communication
            fused_backward: Whether to use fused backward kernel
            platform: Target platform
            cfg: Kernel configuration object
            mesh: JAX device mesh
            in_specs: Input partition specs
            out_specs: Output partition spec
            check_vma: Check for virtual memory access
            precision: JAX contraction precision; non-default requests use XLA.
            sequence_axis_name: Optional alias for ``axis_name``.

        Returns:
            Tuple of (shard_map_fn, call_args)
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        if sequence_axis_name is not None and axis_name is not None and sequence_axis_name != axis_name:
            raise ValueError(
                f"Conflicting sequence axis names: axis_name={axis_name!r} vs sequence_axis_name={sequence_axis_name!r}."
            )
        effective_axis = axis_name or sequence_axis_name

        call_args = (
            query,
            key,
            value,
            softmax_aux,
            bias,
            q_segment_ids,
            kv_segment_ids,
            q_position_ids,
            kv_position_ids,
        )
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        def _head_axis_shard_factor(spec) -> int:
            """Number of shards the head axis (dim 2, BTHD layout) of a QKV spec induces."""
            if spec is None or len(spec) < 3 or spec[2] is None:
                return 1
            axis_names = spec[2] if isinstance(spec[2], tuple) else (spec[2],)
            factor = 1
            for name in axis_names:
                factor *= int(mesh.shape[name])
            return factor

        num_kv_heads = key.shape[2]
        if num_kv_heads > 1:
            q_head_shards = _head_axis_shard_factor(in_specs[0])
            k_head_shards = _head_axis_shard_factor(in_specs[1])
            v_head_shards = _head_axis_shard_factor(in_specs[2])
            if q_head_shards != k_head_shards or q_head_shards != v_head_shards:
                raise ValueError(
                    "ring_attention shard_map specs shard the query-head axis "
                    f"{q_head_shards}-way but the key/value-head axes {k_head_shards}/"
                    f"{v_head_shards}-way (num_kv_heads={num_kv_heads}). The kernel "
                    "regroups query heads onto KV heads inside each shard "
                    "(local_h // (local_q_heads / local_kv_heads)), which is globally "
                    "incorrect under mismatched head shardings: shards attend query "
                    "heads to the wrong KV heads and silently produce garbage. "
                    "Shard the KV-head axis by the same factor as the query-head axis "
                    "(block-repeat KV heads first if the count does not divide), or "
                    "replicate the query-head axis."
                )

        active_cfg = _normalize_ring_cfg(cfg, self.heuristic_cfg(None))
        sp_mode = str(getattr(active_cfg, "sequence_parallel_mode", "auto"))
        if sp_mode not in ("auto", "ulysses", "ring"):
            raise ValueError(
                f"Invalid RingAttentionConfig.sequence_parallel_mode={sp_mode!r}; expected 'auto', 'ulysses', or 'ring'."
            )

        use_sp, sp_size = validate_sequence_sharding(
            "ring_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=effective_axis,
        )
        plan = None
        hybrid_plan = None
        hybrid_q_sequences = None
        hybrid_chunk_len = 0
        requested_platform = (
            "xla" if precision not in (lax.Precision.DEFAULT, "default") else (platform or active_cfg.platform)
        )
        resolved_platform = detect_platform("ring_attention", requested_platform)

        if use_sp and sp_mode != "ring":
            assert effective_axis is not None
            local_q_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
            local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)
            specs_ok = bias is None and mask_builder is None and spec_uses_axis(out_specs, 1, effective_axis)
            if specs_ok:
                plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, effective_axis)
                if (
                    plan is None
                    and resolved_platform == Platform.PALLAS
                    and q_position_ids is None
                    and kv_position_ids is None
                ):
                    resolved_hybrid = resolve_pallas_hybrid_plan(
                        local_q_heads,
                        local_kv_heads,
                        sp_size,
                        effective_axis,
                        total_q_len=int(query.shape[1]),
                        total_kv_len=int(key.shape[1]),
                        head_dim_qk=int(query.shape[3]),
                        head_dim_v=int(value.shape[3]),
                    )
                    if resolved_hybrid is not None:
                        hybrid_plan, hybrid_q_sequences, hybrid_chunk_len = resolved_hybrid
            if sp_mode == "ulysses" and plan is None and hybrid_plan is None:
                raise ValueError(
                    "ring_attention sequence_parallel_mode='ulysses' requires local query heads "
                    f"({local_q_heads}) to be divisible by {effective_axis!r} size ({sp_size}) and by "
                    f"local KV heads ({local_kv_heads}), with bias=None, mask_builder=None, and "
                    "sequence-sharded out_specs, or TPU Pallas Hybrid Ulysses x Zigzag Q-Shard alignment."
                )
        use_ulysses = use_sp and sp_mode != "ring" and plan is not None
        use_hybrid = use_sp and sp_mode != "ring" and hybrid_plan is not None
        sp_comm_active = use_ulysses or use_hybrid

        k_seq_sharded = sp_comm_active and spec_uses_axis(in_specs[1], 1, effective_axis)
        v_seq_sharded = sp_comm_active and spec_uses_axis(in_specs[2], 1, effective_axis)
        q_seg_sharded = sp_comm_active and spec_uses_axis(in_specs[5], 1, effective_axis)
        kv_seg_sharded = sp_comm_active and spec_uses_axis(in_specs[6], 1, effective_axis)
        q_pos_sharded = sp_comm_active and spec_uses_axis(in_specs[7], 1, effective_axis)
        kv_pos_sharded = sp_comm_active and spec_uses_axis(in_specs[8], 1, effective_axis)

        def _try_pallas_splash_bthd(q_bthd, k_bthd, v_bthd, aux_val, q_seg_val, kv_seg_val, q_pos_val, kv_pos_val):
            """Execute full-sequence BTHD attention via TPU SplashAttention when eligible, else return None."""
            if resolved_platform != Platform.PALLAS or bias is not None or mask_builder is not None:
                return None
            q_len_full = int(q_bthd.shape[1])
            kv_len_full = int(k_bthd.shape[1])
            qk_head_dim = int(q_bthd.shape[3])
            v_head_dim = int(v_bthd.shape[3])
            fwd_p = active_cfg.fwd_params
            bwd_p = active_cfg.bwd_params
            fwd_bq = _resolve_splash_block_size(q_len_full, getattr(fwd_p, "q_blocksize", None))
            fwd_bkv = _resolve_splash_block_size(kv_len_full, getattr(fwd_p, "kv_blocksize", None))
            bwd_bq = _resolve_splash_block_size(q_len_full, getattr(bwd_p, "q_blocksize", None))
            bwd_bkv = _resolve_splash_block_size(kv_len_full, getattr(bwd_p, "kv_blocksize", None))
            splash_ok = (
                q_len_full >= 128
                and q_len_full % 128 == 0
                and kv_len_full >= 128
                and kv_len_full % 128 == 0
                and qk_head_dim >= 128
                and qk_head_dim % 128 == 0
                and v_head_dim >= 128
                and v_head_dim % 128 == 0
                and fwd_bq is not None
                and fwd_bkv is not None
                and bwd_bq is not None
                and bwd_bkv is not None
                and q_pos_val is None
                and kv_pos_val is None
                and (
                    q_len_full == kv_len_full
                    or (
                        not causal
                        and sliding_window is None
                        and chunk_size is None
                        and (q_seg_val is None) == (kv_seg_val is None)
                    )
                )
            )
            if not splash_ok:
                return None
            q_seg_raw = q_seg_val if q_seg_val is not None else kv_seg_val
            kv_seg_raw = kv_seg_val if kv_seg_val is not None else q_seg_val
            q_seg_splash = (
                None if q_seg_raw is None else jnp.where(q_seg_raw < 0, jnp.int32(-1), q_seg_raw.astype(jnp.int32))
            )
            kv_seg_splash = (
                None if kv_seg_raw is None else jnp.where(kv_seg_raw < 0, jnp.int32(-2), kv_seg_raw.astype(jnp.int32))
            )
            splash_fwd_params = FwdParams(
                q_blocksize=fwd_bq,
                kv_blocksize=fwd_bkv,
                num_stages=getattr(fwd_p, "num_stages", 2) or 2,
                num_warps=getattr(fwd_p, "num_warps", 4) or 4,
            )
            splash_bwd_params = BwdParams(
                q_blocksize=bwd_bq,
                kv_blocksize=bwd_bkv,
                num_stages=getattr(bwd_p, "num_stages", 2) or 2,
                num_warps=getattr(bwd_p, "num_warps", 4) or 4,
            )
            splash_impl = kernel_registry.get("blocksparse_attention", platform=Platform.PALLAS, backend=Backend.TPU)
            out_bhtd = splash_impl(
                query=q_bthd.transpose(0, 2, 1, 3),
                key=k_bthd.transpose(0, 2, 1, 3),
                value=v_bthd.transpose(0, 2, 1, 3),
                q_segment_ids=q_seg_splash,
                kv_segment_ids=kv_seg_splash,
                q_positions=None,
                kv_positions=None,
                softmax_aux=aux_val,
                bias=None,
                attention_mask=None,
                sequence_parallelism_mesh_axis_name=None,
                logits_soft_cap=logits_soft_cap,
                qkv_layouts=None,
                softmax_scale=softmax_scale,
                fwd_params=splash_fwd_params,
                bwd_params=splash_bwd_params,
                mask_builder=None,
                sliding_window=sliding_window,
                chunk_size=chunk_size,
                causal=causal,
                fused_backward=fused_backward,
            )
            out_bthd = out_bhtd.transpose(0, 2, 1, 3)
            if q_seg_raw is not None:
                out_bthd = jnp.where(q_seg_raw[:, :, None, None] < 0, jnp.zeros((), dtype=out_bthd.dtype), out_bthd)
            return out_bthd

        def _wrapped_ring_attn(
            query: Float[Array, "batch seq_len_q num_heads head_dim"],
            key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
            value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
            softmax_aux: Float[Array, "num_sinks"] | None = None,
            bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
            q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
            kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
            q_position_ids: Int[Array, "batch seq_len_q"] | None = None,
            kv_position_ids: Int[Array, "batch seq_len_k"] | None = None,
        ) -> Float[Array, "batch seq_len_q num_heads head_dim"]:
            """Shard-map compatible wrapper using Ulysses / Hybrid Splash or ring rotation."""
            if use_hybrid:
                assert effective_axis is not None and hybrid_plan is not None and hybrid_q_sequences is not None
                from ejkernel.kernels._pallas.tpu.blocksparse_attention._kernel import (
                    splash_attention_with_q_sequences,
                )

                q_sub = hybrid_q_to_sub(query, hybrid_plan, seq_axis=1, head_axis=2)
                k_u, v_u = hybrid_kv_to_full_seq(
                    (key, value),
                    hybrid_plan,
                    seq_axis=1,
                    head_axis=2,
                    is_seq_sharded=(k_seq_sharded, v_seq_sharded),
                )
                aux_u = hybrid_slice_softmax_aux(
                    softmax_aux, hybrid_plan, allow_1d_kv_head=False, treat_1d_as_shared=True
                )
                q_seg_sub = hybrid_q_metadata_to_sub(q_segment_ids, hybrid_plan, seq_axis=1, is_sharded=q_seg_sharded)
                kv_seg_u = gather_sequence_metadata(
                    kv_segment_ids, effective_axis, seq_axis=1, is_sharded=kv_seg_sharded
                )
                if q_seg_sub is not None and kv_seg_u is None:
                    kv_seg_u = gather_sequence_metadata(
                        q_segment_ids, effective_axis, seq_axis=1, is_sharded=q_seg_sharded
                    )
                if kv_seg_u is not None and q_seg_sub is None:
                    q_seg_sub = hybrid_q_metadata_to_sub(
                        kv_segment_ids, hybrid_plan, seq_axis=1, is_sharded=kv_seg_sharded
                    )
                q_seg_splash = (
                    None if q_seg_sub is None else jnp.where(q_seg_sub < 0, jnp.int32(-1), q_seg_sub.astype(jnp.int32))
                )
                kv_seg_splash = (
                    None if kv_seg_u is None else jnp.where(kv_seg_u < 0, jnp.int32(-2), kv_seg_u.astype(jnp.int32))
                )
                out_bhtd = splash_attention_with_q_sequences(
                    query=q_sub.transpose(0, 2, 1, 3),
                    key=k_u.transpose(0, 2, 1, 3),
                    value=v_u.transpose(0, 2, 1, 3),
                    q_sequences=hybrid_q_sequences,
                    q_shard_idx=hybrid_q_group_index(hybrid_plan),
                    num_q_shards=hybrid_plan.sp_q,
                    chunk_len=hybrid_chunk_len,
                    q_segment_ids=q_seg_splash,
                    kv_segment_ids=kv_seg_splash,
                    softmax_aux=aux_u,
                    logits_soft_cap=logits_soft_cap,
                    softmax_scale=softmax_scale,
                    fwd_params=active_cfg.fwd_params,
                    bwd_params=active_cfg.bwd_params,
                    sliding_window=sliding_window,
                    chunk_size=chunk_size,
                    causal=causal,
                    fused_backward=fused_backward,
                )
                out_sub = out_bhtd.transpose(0, 2, 1, 3)
                if q_seg_sub is not None:
                    out_sub = jnp.where(q_seg_sub[:, :, None, None] < 0, jnp.zeros((), dtype=out_sub.dtype), out_sub)
                return hybrid_out_to_sharded(out_sub, hybrid_plan, seq_axis=1, head_axis=2)

            if use_ulysses:
                assert effective_axis is not None and plan is not None
                q_u = ulysses_to_full_seq(query, effective_axis, seq_axis=1, head_axis=2)
                k_u, v_u = ulysses_secondary_tuple_to_full_seq(
                    (key, value), plan, seq_axis=1, head_axis=2, is_seq_sharded=(k_seq_sharded, v_seq_sharded)
                )
                aux_u = slice_softmax_aux_for_rank(softmax_aux, plan, allow_1d_kv_head=False, treat_1d_as_shared=True)
                q_seg_u = gather_sequence_metadata(q_segment_ids, effective_axis, seq_axis=1, is_sharded=q_seg_sharded)
                kv_seg_u = gather_sequence_metadata(
                    kv_segment_ids, effective_axis, seq_axis=1, is_sharded=kv_seg_sharded
                )
                q_pos_u = gather_sequence_metadata(q_position_ids, effective_axis, seq_axis=1, is_sharded=q_pos_sharded)
                kv_pos_u = gather_sequence_metadata(
                    kv_position_ids, effective_axis, seq_axis=1, is_sharded=kv_pos_sharded
                )
                out_u = _try_pallas_splash_bthd(q_u, k_u, v_u, aux_u, q_seg_u, kv_seg_u, q_pos_u, kv_pos_u)
                if out_u is None:
                    out_u = self.run(
                        query=q_u,
                        key=k_u,
                        value=v_u,
                        q_segment_ids=q_seg_u,
                        kv_segment_ids=kv_seg_u,
                        q_position_ids=q_pos_u,
                        kv_position_ids=kv_pos_u,
                        softmax_aux=aux_u,
                        bias=None,
                        mask_builder=None,
                        sliding_window=sliding_window,
                        chunk_size=chunk_size,
                        causal=causal,
                        logits_soft_cap=logits_soft_cap,
                        softmax_scale=softmax_scale,
                        axis_name=None,
                        fused_backward=fused_backward,
                        platform="xla" if resolved_platform == Platform.PALLAS else platform,
                        cfg=active_cfg,
                        precision=precision,
                    )
                return ulysses_to_sharded_seq(out_u, effective_axis, seq_axis=1, head_axis=2)

            if not use_sp:
                aux_local = softmax_aux
                if aux_local is not None and aux_local.ndim == 1:
                    aux_local = jnp.broadcast_to(aux_local[None, :], (int(query.shape[2]), int(aux_local.shape[0])))
                out_splash = _try_pallas_splash_bthd(
                    query, key, value, aux_local, q_segment_ids, kv_segment_ids, q_position_ids, kv_position_ids
                )
                if out_splash is not None:
                    return out_splash

            return self.run(
                query=query,
                key=key,
                value=value,
                q_segment_ids=q_segment_ids,
                kv_segment_ids=kv_segment_ids,
                q_position_ids=q_position_ids,
                kv_position_ids=kv_position_ids,
                softmax_aux=softmax_aux,
                bias=bias,
                mask_builder=mask_builder,
                sliding_window=sliding_window,
                chunk_size=chunk_size,
                causal=causal,
                logits_soft_cap=logits_soft_cap,
                softmax_scale=softmax_scale,
                axis_name=effective_axis if use_sp else None,
                fused_backward=fused_backward,
                platform=platform,
                cfg=active_cfg,
                precision=precision,
            )

        shard_map_fn = shard_map(
            _wrapped_ring_attn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )

        return shard_map_fn, call_args

    def get_impl(self, cfg: RingAttentionConfig):
        """Get kernel implementation from registry.

        Args:
            cfg: Configuration specifying platform and backend preferences

        Returns:
            Callable kernel implementation for ring attention

        Raises:
            ValueError: If no matching implementation is found for the configuration
        """
        platform = detect_platform("ring_attention", cfg.platform)
        return kernel_registry.get("ring_attention", platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch seq_len_q num_heads head_dim"],
        key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
        q_segment_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_segment_ids: Int[Array, "batch seq_len_k"] | None = None,
        q_position_ids: Int[Array, "batch seq_len_q"] | None = None,
        kv_position_ids: Int[Array, "batch seq_len_k"] | None = None,
        softmax_aux: Float[Array, "num_sinks"] | None = None,
        bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
        mask_builder: Callable[[int, int, int, int, int], Mask] | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        chunk_size: int | None = None,
        causal: bool = False,
        logits_soft_cap: float | None = None,
        softmax_scale: float | None = None,
        axis_name: str | None = None,
        fused_backward: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: RingAttentionConfig,
        precision: lax.PrecisionLike = lax.Precision.DEFAULT,
    ) -> Float[Array, "batch seq_len_q num_heads head_dim"]:
        """Execute ring attention with distributed KV processing.

        Computes attention across devices using ring communication pattern,
        enabling efficient processing of sequences that don't fit in single device memory.

        Args:
            query: Query tensor [batch, seq_len_q, num_heads, head_dim]
            key: Key tensor [batch, seq_len_k, num_kv_heads, head_dim] (distributed)
            value: Value tensor [batch, seq_len_k, num_kv_heads, head_dim] (distributed)
            q_segment_ids: Optional query segment IDs [batch, seq_len_q]
            kv_segment_ids: Optional KV segment IDs [batch, seq_len_k]
            softmax_aux: Optional attention sink logits for long-context stability
            bias: Optional attention bias [batch, num_heads, seq_len_q, seq_len_k]
            mask_builder: Custom mask builder function(q_len, kv_len, num_heads, head_idx, num_reps) -> Mask
            sliding_window: Window size for local attention (int or (left, right) tuple)
            chunk_size: Chunk size for chunked causal attention (Llama4 style)
            causal: Whether to use causal masking
            logits_soft_cap: Soft cap value to bound attention logits
            softmax_scale: Scaling factor for attention scores (default: 1/sqrt(head_dim))
            axis_name: Name of the axis for collective operations (required for multi-device)
            fused_backward: Whether to use fused backward kernel
            precision: JAX contraction precision in the forward and Q/K/V VJP.
                Non-default requests use the registered XLA ring implementation.
            platform: Optional platform override ("triton", "pallas", "cuda", "xla")
            cfg: Kernel configuration object

        Returns:
            Attention output [batch, seq_len_q, num_heads, head_dim]

        Note:
            Ring attention requires proper device mesh setup with the specified axis_name.
            Each device processes a slice of the sequence and communicates KV pairs
            through the ring topology.

        Example:
            >>>
            >>> mesh = jax.sharding.Mesh(devices, axis_names=['sp'])
            >>>
            >>>
            >>> with mesh:
            ...     out = ring_attention(q, k, v, axis_name='sp')
        """

        # Fused backends do not expose JAX's contraction-precision control.
        # Preserve their existing DEFAULT path, and honor explicit precision
        # through the registered XLA ring (including its collective/VJP path).
        precision_kwargs = {}
        if precision not in (lax.Precision.DEFAULT, "default"):
            platform = "xla"
            precision_kwargs["precision"] = precision

        if platform is not None:
            cfg = RingAttentionConfig(
                fwd_params=cfg.fwd_params,
                bwd_params=cfg.bwd_params,
                sequence_parallel_mode=getattr(cfg, "sequence_parallel_mode", "auto"),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg.backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            key=key,
            value=value,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_position_ids=q_position_ids,
            kv_position_ids=kv_position_ids,
            softmax_aux=softmax_aux,
            bias=bias,
            mask_builder=mask_builder,
            sliding_window=sliding_window,
            chunk_size=chunk_size,
            causal=causal,
            logits_soft_cap=logits_soft_cap,
            softmax_scale=softmax_scale,
            axis_name=axis_name,
            fwd_params=cfg.fwd_params,
            bwd_params=cfg.bwd_params,
            fused_backward=fused_backward,
            **precision_kwargs,
        )

    def heuristic_cfg(self, inv: Invocation[RingAttentionConfig, Array]) -> RingAttentionConfig:
        """Provide default configuration optimized for ring attention.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            Default RingAttentionConfig with block sizes balanced for communication
            and computation overlap in distributed settings
        """
        try:
            q_len = int(inv.kwargs["query"].shape[1])
            kv_len = int(inv.kwargs["key"].shape[1])
        except Exception:
            q_len = 512
            kv_len = 512

        def _largest_pow2_divisor(n: int, *, max_block: int = 512) -> int:
            """Return the largest power-of-2 divisor of n that is <= max_block."""
            n = max(1, int(n))
            for b in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
                if b <= max_block and b <= n and n % b == 0:
                    return b
            return 1

        block_q = _largest_pow2_divisor(q_len)
        block_kv = _largest_pow2_divisor(kv_len)
        return RingAttentionConfig(
            fwd_params=FwdParams(q_blocksize=block_q, kv_blocksize=block_kv, num_stages=2, num_warps=4),
            bwd_params=BwdParams(q_blocksize=block_q, kv_blocksize=block_kv, num_stages=2, num_warps=4),
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[RingAttentionConfig, Array]):
        """Generate candidate configurations for autotuning.

        Creates configurations optimized for different sequence lengths and
        device counts, balancing chunk size with communication overhead.

        Args:
            inv: Invocation object containing arguments and metadata

        Returns:
            List of candidate configurations to benchmark during autotuning

        Note:
            Ring attention performance is sensitive to chunk sizes relative
            to sequence length per device and communication bandwidth.
        """
        candidates = []
        for block_q, block_k in [(128, 128), (256, 256), (512, 512)]:
            candidates.append(
                RingAttentionConfig(
                    fwd_params=FwdParams(q_blocksize=block_q, kv_blocksize=block_k, num_stages=2, num_warps=4),
                    bwd_params=BwdParams(q_blocksize=block_q, kv_blocksize=block_k, num_stages=2, num_warps=4),
                    platform="auto",
                    backend="any",
                )
            )

        return candidates

    def candidate_cfgs_gpu(self, inv: Invocation[RingAttentionConfig, Array]):
        """Generate GPU candidates for Triton, TileLang, and XLA ring attention.

        Ring attention shards the KV axis across devices; per-device tiles
        see ``seq_len_k / ring_size`` effectively. The candidates below
        cover both small per-device shards (``<=4K``) and large
        ones (``>=16K``). Backward uses smaller tiles (extra GEMMs per
        iteration → higher register pressure).
        """
        requested = inv.kwargs.get("platform", None)
        platforms = ("triton", "tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        block_configs = [
            (64, 64, 4, 2),
            (128, 128, 4, 2),
            (128, 128, 4, 3),
            (256, 128, 8, 2),
            (128, 256, 8, 2),
            (256, 256, 8, 2),
            (512, 512, 8, 2),
        ]
        candidates: list[RingAttentionConfig] = []
        for platform, backend in (("triton", "gpu"), ("tilelang", "gpu"), ("xla", "any")):
            if platform not in platforms:
                continue
            for block_q, block_k, num_warps, num_stages in block_configs:
                candidates.append(
                    RingAttentionConfig(
                        fwd_params=FwdParams(
                            q_blocksize=block_q,
                            kv_blocksize=block_k,
                            num_stages=num_stages,
                            num_warps=num_warps,
                        ),
                        bwd_params=BwdParams(
                            q_blocksize=max(32, block_q // 2),
                            kv_blocksize=max(32, block_k // 2),
                            num_stages=num_stages,
                            num_warps=num_warps,
                        ),
                        platform=platform,
                        backend=backend,
                    )
                )
        return candidates or self.candidate_cfgs(inv)

    def candidate_cfgs_tpu(self, inv: Invocation[RingAttentionConfig, Array]):
        """Generate TPU-optimized candidate configurations for autotuning.

        TPU/Pallas kernels benefit from larger blocks for ring attention.

        Args:
            inv: Invocation object with arguments and metadata

        Returns:
            Iterable of TPU-optimized candidate configurations
        """
        block_configs = [
            (128, 128, 4, 1),
            (256, 256, 8, 2),
            (512, 512, 8, 2),
        ]

        candidates = []
        for platform, backend in (("pallas", "tpu"), ("xla", "any")):
            for block_q, block_k, num_warps, num_stages in block_configs:
                fwd = FwdParams(q_blocksize=block_q, kv_blocksize=block_k, num_stages=num_stages, num_warps=num_warps)
                bwd = BwdParams(q_blocksize=block_q, kv_blocksize=block_k, num_stages=num_stages, num_warps=num_warps)
                candidates.append(
                    RingAttentionConfig(
                        fwd_params=fwd,
                        bwd_params=bwd,
                        platform=platform,
                        backend=backend,
                    )
                )

        return candidates

    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu


_ring_executor: Executor[RingAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "autotune"),
            validate_backward=True,
        ),
        tuner=Tuner(warmup=5, iters=100),
        persistent=PersistentCache("ring-attention", cfg_type=RingAttentionConfig),
    )
)


def ring_attention(
    query: Float[Array, "batch seq_len_q num_heads head_dim"],
    key: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
    value: Float[Array, "batch seq_len_k num_kv_heads head_dim"],
    softmax_aux: Float[Array, "num_sinks"] | None = None,
    bias: Float[Array, "batch num_heads seq_len_q seq_len_k"] | None = None,
    /,
    *,
    mask_info: MaskInfo | None = None,
    mask_builder: Callable[[int, int, int, int, int], Mask] | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    chunk_size: int | None = None,
    causal: bool = False,
    logits_soft_cap: float | None = None,
    softmax_scale: float | None = None,
    axis_name: str | None = None,
    fused_backward: bool = False,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RingAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    precision: lax.PrecisionLike = lax.Precision.DEFAULT,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch seq_len_q num_heads head_dim"]:
    """Execute ring attention with automatic optimization.

    Ring attention distributes attention computation across devices in a ring topology,
    enabling efficient processing of very long sequences through communication-efficient
    parallelization.

    Args:
        query: Query tensor [batch, seq_len_q, num_heads, head_dim]
        key: Key tensor [batch, seq_len_k, num_kv_heads, head_dim]
        value: Value tensor [batch, seq_len_k, num_kv_heads, head_dim]
        softmax_aux: Optional attention sink logits for long-context stability
        bias: Optional attention bias tensor
        mask_info: Optional MaskInfo containing attention mask and/or segment IDs
        mask_builder: Custom mask builder function(q_len, kv_len, num_heads, head_idx, num_reps) -> Mask
        sliding_window: Window size for local attention (int or (left, right) tuple)
        chunk_size: Chunk size for chunked causal attention (Llama4 style)
        causal: Whether to use causal masking
        logits_soft_cap: Soft capping value for logits
        softmax_scale: Scaling factor for attention scores (default: 1/sqrt(head_dim))
        axis_name: Name of the axis for collective operations
        fused_backward: Whether to use fused backward kernel
        platform: Specific platform to use ("triton", "pallas", "cuda", or "xla")
        cfg: Optional configuration override
        mesh: JAX device mesh for shard_map execution (optional)
        in_specs: Input partition specs for shard_map (optional)
        out_specs: Output partition spec for shard_map (optional)
        precision: JAX contraction precision for forward and backward products.
            Defaults to ``lax.Precision.DEFAULT`` and retains existing backend
            selection. Non-default precision uses the registered XLA ring.

    Returns:
        Attention output with same shape as query

    Example:
        >>>
        >>> out = ring_attention(query, key, value, causal=True, axis_name="sp")
        >>>
        >>>
        >>> out = ring_attention(
        ...     query, key, value,
        ...     causal=True,
        ...     sliding_window=1024,
        ...     axis_name="sp",
        ... )
        >>>
        >>>
        >>> out = ring_attention(..., platform="triton")
    """

    if sequence_axis_name is not None and axis_name is not None and sequence_axis_name != axis_name:
        raise ValueError(
            f"Conflicting sequence axis names: axis_name={axis_name!r} vs sequence_axis_name={sequence_axis_name!r}."
        )
    effective_axis = axis_name or sequence_axis_name

    q_segment_ids = None
    kv_segment_ids = None
    q_positions = None
    kv_positions = None
    local_mask_info = None
    if mask_info is not None:
        # Operate on a shallow copy so lazy derivation never mutates the caller's MaskInfo.
        local_mask_info = mask_info.replace()
        has_explicit_positions = local_mask_info.q_positions is not None or local_mask_info.kv_positions is not None
        q_segment_ids, kv_segment_ids = local_mask_info.get_or_compute_segment_ids()
        if has_explicit_positions or query.shape[1] != key.shape[1]:
            q_positions, kv_positions = local_mask_info.get_or_compute_positions()

    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"
        if local_mask_info is None:
            in_specs = (*in_specs, None, None, None, None)
        else:
            sp_active, _ = is_sequence_sharded(mesh, in_specs[0], seq_axis=1, sequence_axis_name=effective_axis)
            if sp_active:
                assert local_mask_info.sequence_axis_name == effective_axis, "mismatch between two sequence axis names!"
            mask_sp = bool(sp_active and local_mask_info.sequence_axis_name == effective_axis)
            shardings = local_mask_info.get_shardings(mask_sp, mesh=mesh)
            in_specs = (
                *in_specs,
                shardings.q_segment_ids if q_segment_ids is not None else None,
                shardings.kv_segment_ids if kv_segment_ids is not None else None,
                shardings.q_positions if q_positions is not None else None,
                shardings.kv_positions if kv_positions is not None else None,
            )

    return _ring_executor(
        RingAttention(),
        query=query,
        key=key,
        value=value,
        softmax_aux=softmax_aux,
        bias=bias,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_position_ids=q_positions,
        kv_position_ids=kv_positions,
        mask_builder=mask_builder,
        sliding_window=sliding_window,
        chunk_size=chunk_size,
        causal=causal,
        logits_soft_cap=logits_soft_cap,
        softmax_scale=softmax_scale,
        axis_name=effective_axis,
        fused_backward=fused_backward,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
    )
