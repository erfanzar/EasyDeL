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

"""Fused chunked KDA with per-channel decay (``kda_chunk``).

Provides native accelerator implementations alongside the XLA reference:

* **TPU (Pallas/Mosaic)**: whole inter-chunk recurrence runs in one Pallas TPU ``pallas_call`` whose grid walks the
  chunks with fp32 state in VMEM, paired with a reverse-sweep backward ``pallas_call``.
* **GPU (TileLang Tensor-Core WGMMA)**: 3-stage Chunked WY + 2-level packed Block-16 per-channel decay Tensor-Core
  forward and backward (unconditionally overflow-free, supporting both ``precision="highest"`` via ``bf16x3`` and
  ``precision="default"`` via single-pass ``bf16``), with a native serial fallback for small/unaligned shapes.
* **XLA**: rematerialised ``lax.scan`` over chunks (reference and fallback).

A Mosaic or TileLang custom call cannot be GSPMD-partitioned: on a multi-device mesh pass ``mesh`` / ``in_specs`` /
``out_specs`` so the executor runs the kernel under ``jax.shard_map`` over the batch and head axes (the recurrence
is independent per row and per head, so no collectives are needed).
"""

from __future__ import annotations

import importlib
from typing import Literal

import jax
from jax import shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.kda_chunk._xla_impl import pairwise_sub_block
from ejkernel.ops import AutotunePolicy, ConfigCache, ConfigSelectorChain, Executor, Invocation, Kernel, Tuner
from ejkernel.ops.config.persistent import PersistentCache

from ..base import detect_platform
from ._sequence_parallel import (
    active_sharded_axes,
    gather_heads_across_sp,
    gather_sequence_metadata,
    is_sequence_sharded,
    local_head_count,
    plan_ulysses_heads,
    slice_heads_for_rank,
    spec_uses_axis,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
)
from .configs import KdaChunkConfig

_CFG_FIELDS = frozenset(getattr(KdaChunkConfig, "__dataclass_fields__", ()))

AUTO_BLOCK_H_TILE = 8 * 64 * 128
"""Largest ``block_h * chunk_size * max(k_dim, v_dim)`` that ``block_h=None`` picks: 8 heads of 64-token chunks with
128-wide keys and values.

Measured on TPU v5p with GLM-5.3-Flash's KDA layers (16 heads per device, 64-token chunks, 128-wide keys and values,
log-decay bounded by -5, so the factored pairwise form) on 16 sequences of 131072 tokens: a 12-layer forward and
backward took 10.06 s with 8 heads per grid step and 10.67 s with 1, and a 45-layer training grad step took 54.24 s
with 8 and 59.13 s with 16.
"""


def auto_block_h(num_heads: int, k_dim: int, v_dim: int, chunk_size: int, *, factored_pairwise: bool) -> int:
    """Heads per Pallas grid step for ``KdaChunkConfig.block_h=None``.

    With the factored (MXU) pairwise decay, the largest of 8, 4, 2 and 1 that divides ``num_heads`` and keeps a grid
    step's head block within :data:`AUTO_BLOCK_H_TILE`. With the dense ``[cs, cs, K]`` form, whose temporaries grow
    with the heads per step, 1 (only the factored form was timed with more).

    Args:
        num_heads: Heads of the call (inside a ``shard_map``, the local heads).
        k_dim: Key width.
        v_dim: Value width.
        chunk_size: Chunk length.
        factored_pairwise: Whether the call takes the factored pairwise decay (``pairwise="auto"`` with a
            ``decay_lower_bound`` that allows it).

    Returns:
        Heads per grid step.
    """
    if not factored_pairwise:
        return 1
    tile = int(chunk_size) * max(int(k_dim), int(v_dim))
    for block_h in (8, 4, 2):
        if int(num_heads) % block_h == 0 and block_h * tile <= AUTO_BLOCK_H_TILE:
            return block_h
    return 1


def _normalize_cfg(cfg: KdaChunkConfig | dict | None) -> KdaChunkConfig:
    """Restore an executor-serialised config (or build the default)."""
    if cfg is None:
        return KdaChunkConfig()
    if isinstance(cfg, dict):
        return KdaChunkConfig.from_dict({k: v for k, v in cfg.items() if k in _CFG_FIELDS})
    return cfg


class KdaChunk(Kernel[KdaChunkConfig, tuple[Array, ...]]):
    """Chunked per-channel-decay KDA (Pallas TPU & TileLang GPU forward + backward; XLA fallback)."""

    version = "1"

    def __init__(self):
        """Initialize the operation under ``op_id="kda_chunk"``."""
        super().__init__(op_id="kda_chunk")

    def get_impl(self, cfg: KdaChunkConfig):
        """Resolve the registry implementation for the config's platform/backend.

        Automatically selects TileLang (Blackwell SM100 TMEM + ``tcgen05`` /
        Hopper WGMMA) on NVIDIA GPUs when ``has_tilelang_ffi_support()`` is
        available, Pallas on TPU, and XLA fallback otherwise.

        Args:
            cfg: Operation config.

        Returns:
            The registered ``kda_chunk`` callable.
        """
        tl_supported = has_tilelang_ffi_support()
        if cfg.platform in (Platform.TILELANG, "tilelang"):
            importlib.import_module("ejkernel.kernels._tilelang.kda_chunk")
        elif cfg.platform in (None, "auto") and tl_supported:
            try:
                if jax.default_backend() in ("gpu", "cuda"):
                    importlib.import_module("ejkernel.kernels._tilelang.kda_chunk")
            except Exception:
                pass
        platform = detect_platform(self.op_id, cfg.platform, prefer_tilelang=tl_supported)
        backend = (
            Backend.ANY if platform == Platform.XLA else (Backend.GPU if platform == Platform.TILELANG else cfg.backend)
        )
        return kernel_registry.get(self.op_id, platform=platform, backend=backend)

    def run(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch num_heads seq_len head_dim"],
        value: Float[Array, "batch num_heads seq_len v_dim"],
        beta: Float[Array, "batch num_heads seq_len"],
        decay: Float[Array, "batch num_heads seq_len head_dim"],
        initial_state: Float[Array, "batch num_heads head_dim v_dim"] | None = None,
        segment_ids: Int[Array, "batch seq_len"] | None = None,
        *,
        chunk_size: int = 64,
        use_qk_l2norm: bool = True,
        continue_initial_state: bool = False,
        return_chunk_states: bool = False,
        precision: str = "highest",
        decay_lower_bound: float | None = None,
        platform: Literal["pallas", "tilelang", "xla", "auto"] | None = None,
        cfg: KdaChunkConfig,
        **_,
    ) -> tuple[Array, ...]:
        """Execute the selected backend.

        Args:
            query: Queries ``[B, H, L, K]``.
            key: Keys ``[B, H, L, K]``.
            value: Values ``[B, H, L, V]``.
            beta: Delta-rule gates ``[B, H, L]``.
            decay: Per-channel log-decay ``[B, H, L, K]``.
            initial_state: Optional ``[B, H, K, V]``.
            segment_ids: Optional packed-row ids ``[B, L]``.
            chunk_size: Chunk length.
            use_qk_l2norm: L2-normalise queries and keys.
            continue_initial_state: Cached-continuation packed-row semantics.
            return_chunk_states: Also return the state after every chunk.
            precision: Precision of the non-inverse dots.
            decay_lower_bound: Promise that every log-decay ``decay >= decay_lower_bound`` (enables the factored
                MXU pairwise decay under ``cfg.pairwise="auto"``), or ``None``.
            platform: Optional platform override (``"pallas"`` / ``"tilelang"`` / ``"xla"`` / ``"auto"``).
            cfg: Operation config (block_h, backward, bwd_reduce, pairwise).

        Returns:
            ``(out, final_state)`` (+ ``chunk_states``).
        """
        cfg = _normalize_cfg(cfg)
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = KdaChunkConfig(
                block_h=cfg.block_h,
                backward=cfg.backward,
                bwd_reduce=cfg.bwd_reduce,
                pairwise=cfg.pairwise,
                platform=platform,
                backend=resolved_backend,
            )
        impl = self.get_impl(cfg)
        block_h = cfg.block_h
        if block_h is None:
            factored = cfg.pairwise == "auto" and pairwise_sub_block(decay_lower_bound, chunk_size) > 0
            block_h = auto_block_h(
                query.shape[1], query.shape[-1], value.shape[-1], chunk_size, factored_pairwise=factored
            )
        return impl(
            query,
            key,
            value,
            beta,
            decay,
            initial_state,
            segment_ids,
            chunk_size=chunk_size,
            use_qk_l2norm=use_qk_l2norm,
            continue_initial_state=continue_initial_state,
            return_chunk_states=return_chunk_states,
            precision=precision,
            block_h=block_h,
            backward=cfg.backward,
            bwd_reduce=cfg.bwd_reduce,
            decay_lower_bound=decay_lower_bound,
            pairwise=cfg.pairwise,
        )

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch num_heads seq_len head_dim"],
        key: Float[Array, "batch num_heads seq_len head_dim"],
        value: Float[Array, "batch num_heads seq_len v_dim"],
        beta: Float[Array, "batch num_heads seq_len"],
        decay: Float[Array, "batch num_heads seq_len head_dim"],
        initial_state: Float[Array, "batch num_heads head_dim v_dim"] | None = None,
        segment_ids: Int[Array, "batch seq_len"] | None = None,
        *,
        chunk_size: int = 64,
        use_qk_l2norm: bool = True,
        continue_initial_state: bool = False,
        return_chunk_states: bool = False,
        precision: str = "highest",
        decay_lower_bound: float | None = None,
        platform: Literal["pallas", "tilelang", "xla", "auto"] | None = None,
        cfg: KdaChunkConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: tuple[PartitionSpec, ...] | None = None,
        check_vma: bool = False,
        sequence_axis_name: str | None = None,
    ):
        """Build a ``shard_map`` wrapper over batch, head, and optional sequence axes.

        ``in_specs`` has one entry per positional array ``(query, key, value, beta, decay, initial_state,
        segment_ids)``; entries for ``None`` arrays are ignored. Feature axis (dim 3) must be unsharded;
        sequence axis (dim 2) must be unsharded unless ``sequence_axis_name`` is provided, in which case
        single-pass Ulysses ``all_to_all`` (``sp <-> heads``) runs whenever ``sp_size > 1``.

        Args:
            query: Queries ``[B, H, L, K]``.
            key: Keys ``[B, H, L, K]``.
            value: Values ``[B, H, L, V]``.
            beta: Gates ``[B, H, L]``.
            decay: Per-channel log-decay ``[B, H, L, K]``.
            initial_state: Optional ``[B, H, K, V]``.
            segment_ids: Optional ``[B, L]``.
            chunk_size: Chunk length.
            use_qk_l2norm: L2-normalise queries and keys.
            continue_initial_state: Cached-continuation packed-row semantics.
            return_chunk_states: Also return the per-chunk states.
            precision: Precision of the non-inverse dots.
            decay_lower_bound: Promised lower bound of the log-decay, or ``None`` (see :meth:`run`).
            platform: Optional platform override.
            cfg: Operation config.
            mesh: Device mesh.
            in_specs: Seven input specs (see above).
            out_specs: Output specs ``(out, final_state[, chunk_states])``.
            check_vma: Forwarded to ``jax.shard_map``.
            sequence_axis_name: Optional mesh axis name for Ulysses ``all_to_all``
                sequence parallelism when inputs are sharded along sequence dim 2.

        Returns:
            ``(shard_map_fn, call_args)``.

        Raises:
            ValueError: If the spec count is wrong, feature/sequence axes are
                invalidly sharded, or local heads are not divisible by ``sp_size``.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"
        if len(in_specs) != 7:
            raise ValueError(f"in_specs must have 7 entries, got {len(in_specs)}")
        q_spec = tuple(in_specs[0]) + (None,) * (4 - len(tuple(in_specs[0])))
        if q_spec[3] is not None:
            raise ValueError(f"kda_chunk shard_map requires unsharded sequence/feature axes, got query spec {q_spec}")
        if q_spec[2] is not None:
            if sequence_axis_name is None or not spec_uses_axis(in_specs[0], 2, sequence_axis_name):
                raise ValueError(
                    f"kda_chunk shard_map requires unsharded sequence/feature axes, got query spec {q_spec}"
                )
            extra_seq = [a for a in active_sharded_axes(mesh, in_specs[0], 2) if a != sequence_axis_name]
            if extra_seq:
                raise ValueError(
                    f"kda_chunk shard_map sequence axis has unhandled mesh axes {extra_seq} in query spec {q_spec}"
                )

        use_sp, sp_size = is_sequence_sharded(mesh, in_specs[0], seq_axis=2, sequence_axis_name=sequence_axis_name)
        chunk_states_seq_sharded = False
        if use_sp:
            assert sequence_axis_name is not None
            local_heads = local_head_count(int(query.shape[1]), mesh, in_specs[0], head_axis=1)
            plan = plan_ulysses_heads(local_heads, local_heads, sp_size, sequence_axis_name)
            if plan is None:
                raise ValueError(
                    f"kda_chunk Ulysses sequence parallelism requires local heads ({local_heads}) "
                    f"to be divisible by {sequence_axis_name!r} size ({sp_size})."
                )
            for idx, name in ((1, "key"), (2, "value"), (3, "beta"), (4, "decay")):
                if not spec_uses_axis(in_specs[idx], 2, sequence_axis_name):
                    raise ValueError(
                        f"kda_chunk Ulysses sequence parallelism requires {name} spec dim 2 to shard on "
                        f"{sequence_axis_name!r}, got {in_specs[idx]}."
                    )
            if initial_state is not None and spec_uses_axis(in_specs[5], 1, sequence_axis_name):
                raise ValueError(
                    f"kda_chunk Ulysses sequence parallelism requires initial_state to be unsharded on "
                    f"{sequence_axis_name!r}, got {in_specs[5]}."
                )
            if not spec_uses_axis(out_specs[0], 2, sequence_axis_name):
                raise ValueError(
                    f"kda_chunk Ulysses sequence parallelism requires out_specs[0][2] to shard on "
                    f"{sequence_axis_name!r}, got {out_specs[0]}."
                )
            if len(out_specs) > 1 and spec_uses_axis(out_specs[1], 1, sequence_axis_name):
                raise ValueError(
                    f"kda_chunk Ulysses sequence parallelism requires final_state out_specs[1] to be unsharded on "
                    f"{sequence_axis_name!r}, got {out_specs[1]}."
                )
            if return_chunk_states and len(out_specs) > 2:
                chunk_states_seq_sharded = spec_uses_axis(out_specs[2], 1, sequence_axis_name)
                if chunk_states_seq_sharded:
                    total_chunks = (int(query.shape[2]) + int(chunk_size) - 1) // int(chunk_size)
                    if total_chunks % sp_size != 0:
                        raise ValueError(
                            f"kda_chunk chunk_states sequence sharding requires total chunks ({total_chunks}) "
                            f"to be divisible by {sequence_axis_name!r} size ({sp_size})."
                        )

        seg_is_sharded = use_sp and segment_ids is not None and spec_uses_axis(in_specs[6], 1, sequence_axis_name)
        arrays = (query, key, value, beta, decay, initial_state, segment_ids)
        present = tuple(i for i, a in enumerate(arrays) if a is not None)
        run_cfg = _normalize_cfg(cfg)

        def _wrapped(*local):
            full = [None] * 7
            for i, a in zip(present, local, strict=True):
                full[i] = a
            if use_sp:
                assert sequence_axis_name is not None
                q_l, k_l, v_l, b_l, d_l, s0_l, seg_l = full
                q_u = ulysses_to_full_seq(q_l, sequence_axis_name, seq_axis=2, head_axis=1)
                k_u = ulysses_to_full_seq(k_l, sequence_axis_name, seq_axis=2, head_axis=1)
                v_u = ulysses_to_full_seq(v_l, sequence_axis_name, seq_axis=2, head_axis=1)
                b_u = ulysses_to_full_seq(b_l, sequence_axis_name, seq_axis=2, head_axis=1)
                d_u = ulysses_to_full_seq(d_l, sequence_axis_name, seq_axis=2, head_axis=1)
                s0_u = slice_heads_for_rank(s0_l, sequence_axis_name, head_axis=1, sp_size=sp_size)
                seg_u = gather_sequence_metadata(seg_l, sequence_axis_name, seq_axis=1, is_sharded=seg_is_sharded)
                outputs = self.run(
                    q_u,
                    k_u,
                    v_u,
                    b_u,
                    d_u,
                    s0_u,
                    seg_u,
                    chunk_size=chunk_size,
                    use_qk_l2norm=use_qk_l2norm,
                    continue_initial_state=continue_initial_state,
                    return_chunk_states=return_chunk_states,
                    precision=precision,
                    decay_lower_bound=decay_lower_bound,
                    platform=platform,
                    cfg=run_cfg,
                )
                out = ulysses_to_sharded_seq(outputs[0], sequence_axis_name, seq_axis=2, head_axis=1)
                final_state = gather_heads_across_sp(outputs[1], sequence_axis_name, head_axis=1)
                if return_chunk_states and len(outputs) > 2:
                    if chunk_states_seq_sharded:
                        chunk_states = ulysses_to_sharded_seq(outputs[2], sequence_axis_name, seq_axis=1, head_axis=2)
                    else:
                        chunk_states = gather_heads_across_sp(outputs[2], sequence_axis_name, head_axis=2)
                    return (out, final_state, chunk_states)
                return (out, final_state)

            return self.run(
                *full,
                chunk_size=chunk_size,
                use_qk_l2norm=use_qk_l2norm,
                continue_initial_state=continue_initial_state,
                return_chunk_states=return_chunk_states,
                precision=precision,
                decay_lower_bound=decay_lower_bound,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped,
            mesh=mesh,
            in_specs=tuple(in_specs[i] for i in present),
            out_specs=tuple(out_specs),
            check_vma=check_vma,
        )
        return shard_map_fn, tuple(arrays[i] for i in present)

    def heuristic_cfg(self, inv: Invocation[KdaChunkConfig, tuple[Array, ...]]) -> KdaChunkConfig:
        """Return the default config: heads per grid step from :func:`auto_block_h`, Pallas backward, VPU
        reductions, auto pairwise."""
        return KdaChunkConfig(
            block_h=None,
            backward="pallas",
            bwd_reduce="vpu",
            pairwise="auto",
            platform="auto",
            backend="any",
        )

    def candidate_cfgs(self, inv: Invocation[KdaChunkConfig, tuple[Array, ...]]):
        """Return the candidate configs (the heuristic only; nothing is autotuned)."""
        return [self.heuristic_cfg(inv)]

    def heuristic_cfg_gpu(self, inv: Invocation[KdaChunkConfig, tuple[Array, ...]]) -> KdaChunkConfig:
        """Return GPU heuristic config: TileLang SM100 TMEM / WGMMA by default on NVIDIA GPUs."""
        requested = inv.kwargs.get("platform", None) if inv is not None else None
        if requested == "xla":
            return KdaChunkConfig(
                block_h=1,
                backward="xla",
                bwd_reduce="vpu",
                pairwise="auto",
                platform="xla",
                backend="any",
            )
        if requested in (None, "auto", "tilelang") and has_tilelang_ffi_support():
            return KdaChunkConfig(
                block_h=1,
                backward="pallas",
                bwd_reduce="vpu",
                pairwise="auto",
                platform="tilelang",
                backend="gpu",
            )
        return self.heuristic_cfg(inv)

    def candidate_cfgs_gpu(self, inv: Invocation[KdaChunkConfig, tuple[Array, ...]]):
        """Return GPU candidate configs spanning TileLang Tensor-Core WGMMA and XLA."""
        requested = inv.kwargs.get("platform", None)
        platforms = ("tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        candidates: list[KdaChunkConfig] = []
        if "tilelang" in platforms:
            candidates.append(
                KdaChunkConfig(
                    block_h=1,
                    backward="pallas",
                    bwd_reduce="vpu",
                    pairwise="auto",
                    platform="tilelang",
                    backend="gpu",
                )
            )
        if "xla" in platforms:
            candidates.append(
                KdaChunkConfig(
                    block_h=1,
                    backward="xla",
                    bwd_reduce="vpu",
                    pairwise="auto",
                    platform="xla",
                    backend="any",
                )
            )
        return candidates or self.candidate_cfgs(inv)

    heuristic_cfg_shard_map = heuristic_cfg
    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map = candidate_cfgs
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu


_kda_chunk_executor: Executor[KdaChunkConfig, tuple[Array, ...]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback="heuristics",
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=1),
        persistent=PersistentCache("kda-chunk", cfg_type=KdaChunkConfig),
    )
)


def kda_chunk(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len v_dim"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len head_dim"],
    initial_state: Float[Array, "batch num_heads head_dim v_dim"] | None = None,
    segment_ids: Int[Array, "batch seq_len"] | None = None,
    /,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    continue_initial_state: bool = False,
    return_chunk_states: bool = False,
    precision: str = "highest",
    decay_lower_bound: float | None = None,
    platform: Literal["pallas", "tilelang", "xla", "auto"] | None = None,
    cfg: KdaChunkConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: tuple[PartitionSpec, ...] | None = None,
    sequence_axis_name: str | None = None,
) -> tuple[Array, ...]:
    """Chunked KDA with per-channel decay through the ejkernel executor.

    Per row and head, ``S_t = diag(exp(g_t)) S_{t-1} + k_t (beta_t (v_t - k_t^T diag(exp(g_t)) S_{t-1}))^T`` and
    ``o_t = S_t^T q_t`` (queries scaled by ``K**-0.5``, optionally L2-normalised with the keys), evaluated in chunks.

    Args:
        query: Queries ``[B, H, L, K]``.
        key: Keys ``[B, H, L, K]``.
        value: Values ``[B, H, L, V]``.
        beta: Delta-rule gates ``[B, H, L]``.
        decay: Per-token per-channel log-decay ``[B, H, L, K]`` (``<= 0``).
        initial_state: Optional state ``[B, H, K, V]``.
        segment_ids: Optional packed-row ids ``[B, L]``; the state resets when the id changes, negative ids are
            padding.
        chunk_size: Chunk length (power of two in ``[8, 128]`` for the Pallas kernel).
        use_qk_l2norm: L2-normalise queries and keys first.
        continue_initial_state: With ``segment_ids``: padding does not break a run and the first live run inherits
            ``initial_state``.
        return_chunk_states: Also return the state after every chunk ``[B, C, H, K, V]``.
        precision: ``"highest"`` or ``"default"`` for the non-inverse dots.
        decay_lower_bound: Promise that every log-decay ``decay >= decay_lower_bound`` (e.g. a safe-gate bound).
            With ``cfg.pairwise="auto"`` (default) a tight enough bound selects the factored MXU pairwise decay: no
            ``[cs, cs, K]`` tensor, and the chunk inverse and backward reductions run at bf16x3 below ``"highest"``.
            ``None`` keeps the dense form. Values below the bound are a contract violation (possible overflow).
        platform: Optional platform override (``"pallas"`` / ``"tilelang"`` / ``"xla"`` / ``"auto"``).
        cfg: Optional :class:`KdaChunkConfig`.
        mesh: Optional mesh for ``shard_map`` execution (required for the Pallas kernel on a multi-device mesh).
        in_specs: Seven input specs ``(query, key, value, beta, decay, initial_state, segment_ids)``.
        out_specs: Output specs ``(out, final_state[, chunk_states])``.
        sequence_axis_name: Optional mesh axis name for Ulysses ``all_to_all`` sequence parallelism when inputs
            are sharded along sequence dim 2.

    Returns:
        ``(out [B, H, L, V] fp32, final_state [B, H, K, V] fp32)`` (+ ``chunk_states``).
    """
    method = "shard_map" if mesh is not None and in_specs is not None and out_specs is not None else None
    sp_kwargs = {"sequence_axis_name": sequence_axis_name} if (method == "shard_map" and sequence_axis_name) else {}
    return _kda_chunk_executor(
        KdaChunk(),
        query,
        key,
        value,
        beta,
        decay,
        initial_state,
        segment_ids,
        chunk_size=chunk_size,
        use_qk_l2norm=use_qk_l2norm,
        continue_initial_state=continue_initial_state,
        return_chunk_states=return_chunk_states,
        precision=precision,
        decay_lower_bound=decay_lower_bound,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        _cfg=cfg,
        **sp_kwargs,
    )


__all__ = ("KdaChunk", "kda_chunk")
