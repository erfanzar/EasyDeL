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

"""Tiled Relative-Position-Bias + Per-Token-Sink Attention module with automatic dispatch.

Provides the public :class:`RelativeBiasAttention` kernel wrapper and
:func:`relative_bias_attention` functional entry point supporting:

- Low-rank bounded backward relative bias ``(rel_states [B, Q, Hq, d_rel],
  rel_proj [d_rel, rel_extent])`` computed on the fly per tile without ever
  materializing ``[B, H, Q, K]`` or ``[B, H, Q, rel_extent]`` tensors.
- 1-D, 2-D, 3-D, and 4-D per-token attention sinks (``softmax_aux``).
- Causal and sliding-window masking, GQA, packed ``q_segment_ids`` /
  ``kv_segment_ids``, explicit ``q_positions`` / ``kv_positions``, and
  Ulysses ``all_to_all`` sequence parallelism (``sp > 1``) via ``shard_map``.
"""

from __future__ import annotations

import os
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._registry import Backend, kernel_registry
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
    gather_sequence_metadata,
    local_head_count,
    plan_ulysses_heads,
    slice_heads_for_rank,
    spec_uses_axis,
    ulysses_secondary_to_full_seq,
    ulysses_secondary_tuple_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import RelativeBiasAttentionConfig

_OPTIONAL_ARRAY_FIELDS = (
    "rel_states",
    "rel_proj",
    "softmax_aux",
    "q_segment_ids",
    "kv_segment_ids",
    "q_positions",
    "kv_positions",
    "attention_mask",
)


class RelativeBiasAttention(Kernel[RelativeBiasAttentionConfig, Array]):
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention kernel.

    Dispatches between the TPU Pallas near-window + far-SplashAttention kernel
    and the cross-platform bounded-memory tiled XLA fallback registered under
    ``"relative_bias_attention"``.
    """

    def __init__(self):
        """Initialize the relative-bias attention kernel."""
        super().__init__(op_id="relative_bias_attention")

    def get_impl(self, cfg: RelativeBiasAttentionConfig):
        """Resolve the registered backend implementation for ``cfg``."""
        platform = detect_platform("relative_bias_attention", cfg.platform, prefer_pallas=True)
        return kernel_registry.get("relative_bias_attention", platform=platform, backend=cfg.backend)

    def run(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: (
            Float[Array, "sb sq sh ns"] | Float[Array, "sb sq sh"] | Float[Array, "sh ns"] | Float[Array, "ns"] | None
        ) = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        attention_mask: Bool[Array, "mb mh mq mk"] | Bool[Array, "mb mq mk"] | Bool[Array, "mb mk"] | None = None,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: RelativeBiasAttentionConfig,
    ) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
        """Execute relative-bias attention with the resolved backend."""
        cfg_backend = getattr(cfg, "backend", Backend.ANY)
        if platform is not None:
            cfg = RelativeBiasAttentionConfig(
                fwd_params=getattr(cfg, "fwd_params", None),
                bwd_params=getattr(cfg, "bwd_params", None),
                q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
                kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 512)),
                platform=platform,
                backend=Backend.ANY if platform == "xla" else cfg_backend,
            )
        impl = self.get_impl(cfg)
        return impl(
            query=query,
            key=key,
            value=value,
            rel_states=rel_states,
            rel_proj=rel_proj,
            softmax_aux=softmax_aux,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            attention_mask=attention_mask,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            precision=precision,
            fwd_params=getattr(cfg, "fwd_params", None),
            bwd_params=getattr(cfg, "bwd_params", None),
            q_chunk_size=int(getattr(cfg, "q_chunk_size", 512)),
            kv_chunk_size=int(getattr(cfg, "kv_chunk_size", 512)),
        )

    def heuristic_cfg(self, inv: Invocation[RelativeBiasAttentionConfig, Array] | None) -> RelativeBiasAttentionConfig:
        """Return default heuristic configuration."""
        del inv
        return RelativeBiasAttentionConfig(
            fwd_params=FwdParams(q_blocksize=512, kv_blocksize=512),
            bwd_params=BwdParams(q_blocksize=512, kv_blocksize=512),
            q_chunk_size=512,
            kv_chunk_size=512,
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[RelativeBiasAttentionConfig, Array]):
        """Return candidate configurations for optional autotuning."""
        return [
            self.heuristic_cfg(inv),
            RelativeBiasAttentionConfig(
                fwd_params=FwdParams(q_blocksize=1024, kv_blocksize=1024),
                bwd_params=BwdParams(q_blocksize=1024, kv_blocksize=512),
                q_chunk_size=512,
                kv_chunk_size=512,
                platform="auto",
                backend="any",
            ),
        ]

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch q_len num_q_heads head_dim"],
        key: Float[Array, "batch kv_len num_kv_heads head_dim"],
        value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
        rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
        rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
        softmax_aux: Array | None = None,
        q_segment_ids: Int[Array, "batch q_len"] | None = None,
        kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
        q_positions: Int[Array, "batch q_len"] | None = None,
        kv_positions: Int[Array, "batch kv_len"] | None = None,
        attention_mask: Array | None = None,
        softmax_scale: float | None = None,
        causal: bool = True,
        sliding_window: int | tuple[int, int] | None = None,
        precision: jax.lax.PrecisionLike = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        *,
        cfg: RelativeBiasAttentionConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: PartitionSpec | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a differentiable ``shard_map`` wrapper supporting TP + Ulysses ``sp > 1``.

        Optional non-``None`` array operands ride after ``(query, key, value)``
        in the exact order ``(rel_states, rel_proj, softmax_aux, q_segment_ids,
        kv_segment_ids, q_positions, kv_positions, attention_mask)``, with one
        entry in ``in_specs`` per supplied operand.

        When ``sequence_axis_name`` shards the sequence axis (dim 1 in BTHD)
        with mesh size ``> 1``, executes single-pass Ulysses ``all_to_all``
        swapping ``(seq <-> head)`` across ``query``, ``rel_states``,
        per-token ``softmax_aux``, and ``(key, value)`` while keeping
        ``rel_proj`` replicated and gathering sequence metadata.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        optional_values = {
            "rel_states": rel_states,
            "rel_proj": rel_proj,
            "softmax_aux": softmax_aux,
            "q_segment_ids": q_segment_ids,
            "kv_segment_ids": kv_segment_ids,
            "q_positions": q_positions,
            "kv_positions": kv_positions,
            "attention_mask": attention_mask,
        }
        extras = [(name, optional_values[name]) for name in _OPTIONAL_ARRAY_FIELDS if optional_values[name] is not None]
        n_operands = 3 + len(extras)
        if len(in_specs) != n_operands:
            raise ValueError(
                f"in_specs must have {n_operands} entries for (query, key, value) + {[n for n, _ in extras]}, "
                f"got {len(in_specs)}."
            )
        extra_names = tuple(name for name, _ in extras)
        extra_specs = tuple(in_specs[3:])
        active_cfg = cfg or self.heuristic_cfg(None)
        if isinstance(active_cfg, dict):
            active_cfg = RelativeBiasAttentionConfig.from_dict(active_cfg)

        use_sp, sp_size = validate_sequence_sharding(
            "relative_bias_attention",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        plan = None
        local_q_heads = 0
        local_kv_heads = 0
        if use_sp:
            assert sequence_axis_name is not None
            if not spec_uses_axis(out_specs, 1, sequence_axis_name):
                raise ValueError(
                    f"relative_bias_attention sequence-parallel execution requires out_specs[1] to shard on "
                    f"{sequence_axis_name!r}, got {out_specs}."
                )
            if attention_mask is not None:
                raise ValueError(
                    "relative_bias_attention Ulysses sequence parallelism does not support dense attention_mask; "
                    "pass q_segment_ids/kv_segment_ids instead."
                )
            local_q_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
            local_kv_heads = local_head_count(int(key.shape[2]), mesh, in_specs[1], head_axis=2)
            plan = plan_ulysses_heads(local_q_heads, local_kv_heads, sp_size, sequence_axis_name)
            if plan is None:
                raise ValueError(
                    "relative_bias_attention Ulysses sequence parallelism requires local query heads "
                    f"({local_q_heads}) to be divisible by {sequence_axis_name!r} size ({sp_size}) and by "
                    f"local KV heads ({local_kv_heads})."
                )

        k_seq_sharded = use_sp and spec_uses_axis(in_specs[1], 1, sequence_axis_name)
        v_seq_sharded = use_sp and spec_uses_axis(in_specs[2], 1, sequence_axis_name)

        def _wrapper(q, k, v, *rest):
            raw_extras = dict(zip(extra_names, rest, strict=True))
            if not use_sp:
                return self.run(
                    query=q,
                    key=k,
                    value=v,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    sliding_window=sliding_window,
                    precision=precision,
                    platform=platform,
                    cfg=active_cfg,
                    **raw_extras,
                )

            assert sequence_axis_name is not None and plan is not None
            raw_specs = dict(zip(extra_names, extra_specs, strict=True))

            q_u = ulysses_to_full_seq(q, sequence_axis_name, seq_axis=1, head_axis=2)
            k_u, v_u = ulysses_secondary_tuple_to_full_seq(
                (k, v),
                plan,
                seq_axis=1,
                head_axis=2,
                is_seq_sharded=(k_seq_sharded, v_seq_sharded),
            )

            rs_u = raw_extras.get("rel_states")
            if rs_u is not None:
                rs_spec = raw_specs["rel_states"]
                if spec_uses_axis(rs_spec, 1, sequence_axis_name):
                    rs_u = ulysses_to_full_seq(rs_u, sequence_axis_name, seq_axis=1, head_axis=2)
                else:
                    rs_u = slice_heads_for_rank(rs_u, sequence_axis_name, head_axis=2, sp_size=sp_size)

            aux_u = raw_extras.get("softmax_aux")
            if aux_u is not None:
                aux_spec = raw_specs["softmax_aux"]
                if aux_u.ndim in (3, 4):
                    aux_seq_sharded = spec_uses_axis(aux_spec, 1, sequence_axis_name)
                    h_dim = aux_u.shape[2]
                    if aux_seq_sharded:
                        if h_dim == local_q_heads:
                            aux_u = ulysses_to_full_seq(aux_u, sequence_axis_name, seq_axis=1, head_axis=2)
                        elif h_dim == 1:
                            aux_u = gather_sequence_metadata(aux_u, sequence_axis_name, seq_axis=1, is_sharded=True)
                        elif h_dim == local_kv_heads:
                            aux_u = ulysses_secondary_to_full_seq(
                                aux_u, plan, seq_axis=1, head_axis=2, is_seq_sharded=True
                            )
                    elif h_dim == local_q_heads:
                        aux_u = slice_heads_for_rank(aux_u, sequence_axis_name, head_axis=2, sp_size=sp_size)
                    elif h_dim == local_kv_heads and local_kv_heads > 1:
                        aux_u = ulysses_secondary_to_full_seq(aux_u, plan, seq_axis=1, head_axis=2, is_seq_sharded=False)
                elif aux_u.ndim in (1, 2):
                    if aux_u.shape[0] == local_q_heads:
                        aux_u = slice_heads_for_rank(aux_u, sequence_axis_name, head_axis=0, sp_size=sp_size)
                    elif aux_u.ndim == 2 and aux_u.shape[0] == local_kv_heads and local_kv_heads > 1:
                        aux_u = ulysses_secondary_to_full_seq(
                            aux_u[None, None, ...],
                            plan,
                            seq_axis=1,
                            head_axis=2,
                            is_seq_sharded=False,
                        )[0, 0]

            sp_extras = dict(raw_extras)
            if "rel_states" in sp_extras:
                sp_extras["rel_states"] = rs_u
            if "softmax_aux" in sp_extras:
                sp_extras["softmax_aux"] = aux_u
            for meta_key in ("q_segment_ids", "kv_segment_ids", "q_positions", "kv_positions"):
                if meta_key in sp_extras:
                    meta_spec = raw_specs[meta_key]
                    sp_extras[meta_key] = gather_sequence_metadata(
                        sp_extras[meta_key],
                        sequence_axis_name,
                        seq_axis=1,
                        is_sharded=spec_uses_axis(meta_spec, 1, sequence_axis_name),
                    )

            out_u = self.run(
                query=q_u,
                key=k_u,
                value=v_u,
                softmax_scale=softmax_scale,
                causal=causal,
                sliding_window=sliding_window,
                precision=precision,
                platform=platform,
                cfg=active_cfg,
                **sp_extras,
            )
            return ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2)

        shard_map_fn = shard_map(
            _wrapper,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        call_args = (query, key, value, *(val for _, val in extras))
        return shard_map_fn, call_args


_relative_bias_attention_executor: Executor[RelativeBiasAttentionConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=2, iters=10),
        persistent=PersistentCache("relative-bias-attention", cfg_type=RelativeBiasAttentionConfig),
    )
)


def relative_bias_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: (
        Float[Array, "sb sq sh ns"] | Float[Array, "sb sq sh"] | Float[Array, "sh ns"] | Float[Array, "ns"] | None
    ) = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    attention_mask: Bool[Array, "mb mh mq mk"] | Bool[Array, "mb mq mk"] | Bool[Array, "mb mk"] | None = None,
    /,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int | None = None,
    kv_chunk_size: int | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RelativeBiasAttentionConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | None = None,
    sequence_axis_name: str | None = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Compute tiled attention with low-rank bounded relative bias and optional per-token sinks.

    Args:
        query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        rel_states: Optional low-rank query relative states ``[batch, q_len, num_q_heads, d_rel]``.
        rel_proj: Optional distance projection ``[d_rel, rel_extent]``.
        softmax_aux: Optional 1-D, 2-D, 3-D, or 4-D attention sink logits.
        q_segment_ids: Optional query segment IDs ``[batch, q_len]`` (negative = padding).
        kv_segment_ids: Optional KV segment IDs ``[batch, kv_len]`` (negative = padding).
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional KV positions ``[batch, kv_len]``.
        attention_mask: Optional explicit boolean mask.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Apply causal masking ``kv_pos <= q_pos``. Defaults to ``True``.
        sliding_window: Optional HF window size ``W`` or ``(left, right)`` inclusive bounds.
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Query tile size for bounded-memory tiled XLA fallback.
        kv_chunk_size: KV tile size for bounded-memory tiled XLA fallback.
        platform: Optional backend override (``"pallas"``, ``"xla"``, ...).
        cfg: Optional :class:`RelativeBiasAttentionConfig`.
        mesh: Optional JAX device mesh for ``shard_map`` execution.
        in_specs: Partition specs matching ``(query, key, value, *optional_non_none)``.
        out_specs: Output partition spec.
        sequence_axis_name: Optional mesh axis name for Ulysses ``all_to_all``
            sequence parallelism when inputs are sharded along sequence dim 1.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
    """
    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    base = cfg if cfg is not None else RelativeBiasAttentionConfig(platform=platform or "auto", backend="any")
    resolved_cfg = RelativeBiasAttentionConfig(
        fwd_params=base.fwd_params,
        bwd_params=base.bwd_params,
        q_chunk_size=int(q_chunk_size) if q_chunk_size is not None else int(getattr(base, "q_chunk_size", 512)),
        kv_chunk_size=int(kv_chunk_size) if kv_chunk_size is not None else int(getattr(base, "kv_chunk_size", 512)),
        platform=platform or base.platform,
        backend=Backend.ANY if platform == "xla" else base.backend,
    )
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _relative_bias_attention_executor(
        RelativeBiasAttention(),
        query=query,
        key=key,
        value=value,
        rel_states=rel_states,
        rel_proj=rel_proj,
        softmax_aux=softmax_aux,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        precision=precision,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=resolved_cfg,
        **sp_kwargs,
    )
