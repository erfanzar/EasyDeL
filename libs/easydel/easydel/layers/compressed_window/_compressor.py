# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Softmax-gated KV compressor with incremental decode and block-extend steps."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from easydel.layers.linears import ColumnParallelLinear
from easydel.layers.norms import RMSNorm
from easydel.operations.kernels.gated_pool_compress import (
    BlockGroupLayout,
    block_group_layout,
    gather_group_members,
    last_closed_overlap,
    overlap_group_slots,
    refresh_group_state,
)

__all__ = (
    "BlockGroupLayout",
    "GatedPoolCompressor",
    "GatedPoolCompressorConfig",
    "advance_compressor_stream",
    "block_group_layout",
    "compress_windows",
    "gather_group_members",
    "last_closed_overlap",
    "overlap_group_slots",
    "record_stream_trace",
    "refresh_group_state",
    "trace_compressor_stream",
)


def record_stream_trace(
    trace_kv: Array | None,
    trace_gate: Array | None,
    trace_overlap_kv: Array | None,
    trace_overlap_gate: Array | None,
    *,
    buffer_kv: Array,
    buffer_gate: Array,
    kv_blk: Array,
    gate_blk: Array,
    positions: Int[Array, "batch block"],
    valid: Bool[Array, "batch block"] | None,
    rate: int,
    head_dim: int,
    position_bias: Array | None = None,
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
    """Record a block of one compressor stream's tokens for replay-free speculative rollback."""
    if trace_kv is None:
        return trace_kv, trace_gate, trace_overlap_kv, trace_overlap_gate
    positions = positions.astype(jnp.int32)
    valid = jnp.ones(positions.shape, dtype=bool) if valid is None else valid
    rows, length = jnp.arange(positions.shape[0])[:, None], trace_kv.shape[1]
    fresh_kv, fresh_gate = kv_blk.astype(buffer_kv.dtype), gate_blk.astype(buffer_gate.dtype)
    slot = jnp.where(valid, positions % length, length)
    trace_kv = trace_kv.at[rows, slot].set(fresh_kv.astype(trace_kv.dtype), mode="drop")
    trace_gate = trace_gate.at[rows, slot].set(fresh_gate.astype(trace_gate.dtype), mode="drop")
    if trace_overlap_kv is not None:
        if position_bias is None:
            raise ValueError("record_stream_trace needs position_bias to record two-series overlaps.")
        layout = block_group_layout(positions, valid, rate)
        kv_members = gather_group_members(layout, buffer_kv, fresh_kv)
        gate_members = gather_group_members(layout, buffer_gate, fresh_gate).astype(jnp.float32) + position_bias.astype(
            jnp.float32
        )
        windows = trace_overlap_kv.shape[1]
        window_slot = jnp.where(layout.closed, layout.entry % windows, windows)
        trace_overlap_kv = trace_overlap_kv.at[rows, window_slot].set(
            kv_members[..., :head_dim].astype(trace_overlap_kv.dtype), mode="drop"
        )
        trace_overlap_gate = trace_overlap_gate.at[rows, window_slot].set(
            gate_members[..., :head_dim].astype(trace_overlap_gate.dtype), mode="drop"
        )
    return trace_kv, trace_gate, trace_overlap_kv, trace_overlap_gate


def trace_compressor_stream(
    view: tp.Any,
    prefix: str,
    *,
    kv: Array,
    gate: Array,
    positions: Int[Array, "batch block"],
    valid: Bool[Array, "batch block"] | None,
    rate: int,
    head_dim: int,
    position_bias: Array | None = None,
) -> tp.Any:
    """Apply :func:`record_stream_trace` to the ``<prefix>_*`` stream of a cache view (no-op without traces)."""
    if getattr(view, f"{prefix}_trace_kv", None) is None:
        return view
    names = (f"{prefix}_trace_kv", f"{prefix}_trace_gate", f"{prefix}_trace_overlap_kv", f"{prefix}_trace_overlap_gate")
    traces = record_stream_trace(
        *(getattr(view, name, None) for name in names),
        buffer_kv=getattr(view, f"{prefix}_buffer_kv"),
        buffer_gate=getattr(view, f"{prefix}_buffer_gate"),
        kv_blk=kv,
        gate_blk=gate,
        positions=positions,
        valid=valid,
        rate=rate,
        head_dim=head_dim,
        position_bias=position_bias,
    )
    return view.replace(**{name: value for name, value in zip(names, traces, strict=True) if value is not None})


def _gated_pool_op():
    from easydel.operations import resolve_operation

    return resolve_operation("gated_pool_compress", runtime_dtype=jnp.float32, runtime_softmax_dtype=jnp.float32)


def compress_windows(
    kv: Float[Array, "batch length feat"],
    gate: Float[Array, "batch length feat"],
    rate: int,
    *,
    position_bias: Array | None = None,
    series_dim: int | None = None,
):
    """Pool complete ``rate``-token groups through the ``gated_pool_compress`` operation."""
    return _gated_pool_op()("windows", kv, gate, rate, position_bias=position_bias, series_dim=series_dim)


def advance_compressor_stream(
    *,
    kv: Array,
    gate: Array,
    buffer_kv: Array,
    buffer_gate: Array,
    entries: Array,
    rate: int,
    finalize: tp.Callable[[Array, Array], Array],
    position: Int[Array, " batch"] | None = None,
    positions: Int[Array, "batch block"] | None = None,
    valid: Array | None = None,
    position_bias: Array | None = None,
    overlap_kv: Array | None = None,
    overlap_gate: Array | None = None,
) -> tuple[Array, Array, Array, Array | None, Array | None]:
    """Advance a cached compressor stream (decode or block extend) and write every closing entry."""
    decode = positions is None
    out = _gated_pool_op()(
        "decode" if decode else "extend",
        kv,
        gate,
        rate,
        position_bias=position_bias,
        buffer_kv=buffer_kv,
        buffer_gate=buffer_gate,
        position=position,
        positions=positions,
        valid=valid,
        overlap_kv=overlap_kv,
        overlap_gate=overlap_gate,
    )
    pooled, closed, entry = (
        (out.pooled[:, None], out.closed[:, None], out.entry[:, None]) if decode else (out.pooled, out.closed, out.entry)
    )
    n_slots = entries.shape[1]
    target = jnp.where(closed, jnp.clip(entry, 0, n_slots - 1), n_slots)
    entries = entries.at[jnp.arange(entries.shape[0])[:, None], target].set(
        finalize(pooled, entry).astype(entries.dtype), mode="drop"
    )
    return entries, out.buffer_kv, out.buffer_gate, out.overlap_kv, out.overlap_gate


@dataclass(frozen=True)
class GatedPoolCompressorConfig:
    """Scalar settings of :class:`GatedPoolCompressor`, independent of model configs."""

    hidden_size: int
    head_dim: int
    ratio: int
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02

    def __post_init__(self):
        if self.ratio < 1:
            raise ValueError(f"ratio must be >= 1, got {self.ratio}.")


class GatedPoolCompressor(spx.Module):
    """Pools ``ratio`` consecutive tokens into one pre-RoPE KV latent."""

    def __init__(
        self,
        config: GatedPoolCompressorConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.ratio = config.ratio
        kwargs = dict(
            use_bias=False,
            dtype=jnp.float32 if self.ratio > 1 else dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.kv_proj = ColumnParallelLinear(config.hidden_size, config.head_dim, **kwargs)
        self.gate_proj = ColumnParallelLinear(config.hidden_size, config.head_dim, **kwargs) if self.ratio > 1 else None
        self.kv_norm = RMSNorm(
            dim=config.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def project(self, hidden_states: Float[Array, "batch seq hidden"]) -> tuple[Array, Array]:
        """Return fp32 kv and gate-score projections ``[B, S, head_dim]`` (ratio > 1 only)."""
        x = hidden_states.astype(jnp.float32)
        return self.kv_proj(x).astype(jnp.float32), self.gate_proj(x).astype(jnp.float32)

    def forward(self, hidden_states: Float[Array, "batch seq hidden"]) -> Array | None:
        """Return the pre-RoPE latent ``[B, S // ratio, head_dim]``, or ``None`` if no group is complete."""
        groups = hidden_states.shape[1] // self.ratio
        if groups == 0:
            return None
        if self.ratio == 1:
            return self.kv_norm(self.kv_proj(hidden_states))
        kv, score = self.project(hidden_states[:, : groups * self.ratio])
        return self.kv_norm(compress_windows(kv, score, self.ratio).pooled.astype(hidden_states.dtype))

    def _incremental_step(
        self,
        mode: str,
        hidden_states: Array,
        kv_state: Array | None,
        score_state: Array | None,
        projections: tuple[Array, Array] | None,
        **op_kwargs,
    ):
        kv_t, score_t = self.project(hidden_states) if projections is None else projections
        out = _gated_pool_op()(mode, kv_t, score_t, self.ratio, buffer_kv=kv_state, buffer_gate=score_state, **op_kwargs)
        latent = self.kv_norm(out.pooled.astype(hidden_states.dtype))
        return (latent[:, None] if mode == "decode" else latent), out.buffer_kv, out.buffer_gate, out.closed, out.entry

    def decode_step(
        self,
        hidden_states: Float[Array, "batch 1 hidden"],
        kv_state: Float[Array, "batch ratio dim"] | None,
        score_state: Float[Array, "batch ratio dim"] | None,
        position: Int[Array, " batch"],
        projections: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array | None, Array | None, Bool[Array, " batch"], Int[Array, " batch"]]:
        """Advance the compressor by one token per row."""
        if self.ratio == 1:
            return self(hidden_states), kv_state, score_state, jnp.ones((hidden_states.shape[0],), dtype=bool), position
        return self._incremental_step("decode", hidden_states, kv_state, score_state, projections, position=position)

    def extend_step(
        self,
        hidden_states: Float[Array, "batch block hidden"],
        kv_state: Float[Array, "batch ratio dim"] | None,
        score_state: Float[Array, "batch ratio dim"] | None,
        positions: Int[Array, "batch block"],
        valid: Bool[Array, "batch block"],
        projections: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array | None, Array | None, Bool[Array, "batch groups"], Int[Array, "batch groups"]]:
        """Advance the compressor by a block of tokens per row in one pass."""
        positions = positions.astype(jnp.int32)
        if self.ratio == 1:
            return self(hidden_states), kv_state, score_state, valid, positions
        return self._incremental_step(
            "extend", hidden_states, kv_state, score_state, projections, positions=positions, valid=valid
        )
