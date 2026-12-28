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

"""Gated Delta Rule (GDR) operation module with automatic optimization.

This module provides the GatedDeltaRule operation, a linear attention
mechanism that combines gated delta rule updates with learnable decay.
GDR achieves O(N) complexity while supporting efficient incremental inference.

Key characteristics of GDR:
    - Memory matrix: [num_heads, head_dim, value_dim] per batch
    - Gated delta updates: Selective memory modification
    - Learnable decay: Controls memory retention over time
    - Beta parameter: Per-token gating for updates

The core recurrence:
    h_t = exp(decay_t) * h_{t-1} + k_t (x) (beta_t * (v_t - h_{t-1} @ k_t))
    o_t = h_t @ q_t

Algorithm modes:
    - Chunked (default): Parallel exact solve within chunks
    - Recurrent: Pure sequential scan for memory efficiency
    - Single-step: Optimized path for autoregressive generation

Features:
    - Automatic platform selection (XLA primary)
    - Configuration caching for consistent performance
    - L2 normalization option for stability
    - State passthrough for incremental inference
    - Custom VJP with analytical backward for numerical stability

Example:
    >>> from ejkernel.modules.operations import gated_delta_rule
    >>>
    >>> # Training forward pass
    >>> output = gated_delta_rule(
    ...     query, key, value, beta, decay,
    ...     use_chunked=True,
    ... )
    >>>
    >>> # Inference with state
    >>> output, state = gated_delta_rule(
    ...     query, key, value, beta, decay,
    ...     return_state=True,
    ... )
    >>> # Next token
    >>> output_new, state_new = gated_delta_rule(
    ...     q_new, k_new, v_new, beta_new, decay_new,
    ...     initial_state=state, return_state=True,
    ... )

References:
    - Qwen3Next: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/
"""

from __future__ import annotations

import dataclasses
import functools
import os
import typing
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, PartitionSpec
from jaxtyping import Array, Float, Int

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
from ._sequence_parallel import (
    gather_heads_across_sp,
    gather_sequence_metadata,
    local_head_count,
    plan_ulysses_heads,
    slice_heads_for_rank,
    spec_axis_shard_factor,
    spec_uses_axis,
    ulysses_secondary_to_full_seq,
    ulysses_to_full_seq,
    ulysses_to_sharded_seq,
    validate_sequence_sharding,
)
from .configs import GatedDeltaRuleConfig

_GDR_CONFIG_FIELDS = frozenset(getattr(GatedDeltaRuleConfig, "__dataclass_fields__", ()))
_TILELANG_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@functools.lru_cache(maxsize=1)
def _tilelang_runtime_available() -> bool:
    """Return whether TileLang TVM-FFI can execute in the active environment."""
    try:
        from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

        return bool(has_tilelang_ffi_support())
    except Exception:
        return False


def _normalize_backend_for_platform(platform: Platform, backend: Backend | str) -> Backend:
    """Resolve ``Backend.ANY`` to the concrete hardware backend expected by the registry."""
    resolved = Backend(backend) if isinstance(backend, str) else backend
    if platform == Platform.XLA:
        return Backend.ANY
    if resolved == Backend.ANY:
        if platform in (Platform.TILELANG, Platform.TRITON, Platform.CUDA, Platform.CUTE):
            return Backend.GPU
        if platform == Platform.PALLAS:
            return Backend.TPU
    return resolved


def _normalize_gdr_config(cfg: GatedDeltaRuleConfig | dict | None) -> GatedDeltaRuleConfig:
    """Restore executor-serialized GDR configs before calling ``run``."""
    if cfg is None:
        return GatedDeltaRuleConfig(chunk_size=64, platform="auto", backend="any")
    if isinstance(cfg, dict):
        return GatedDeltaRuleConfig.from_dict({key: value for key, value in cfg.items() if key in _GDR_CONFIG_FIELDS})
    return cfg


class GatedDeltaRule(Kernel[GatedDeltaRuleConfig, Array]):
    """Gated Delta Rule (GDR) operation.

    A linear attention mechanism using gated delta rule updates to maintain
    an associative memory matrix. Supports both training (chunked) and
    inference (single-step) modes with O(N) complexity.

    The operation maintains a [head_dim, value_dim] memory matrix per head
    that stores key-value associations. The gated delta update mechanism
    ensures only novel information is added, improving memory efficiency.

    Attributes:
        op_id: Operation identifier for registry lookup ("gated_delta_rule"),
            set in ``__init__``.
        version: Schema version string ("2") used for configuration-cache
            compatibility.
    """

    version = "2"

    def __init__(self):
        """Initialize GatedDeltaRule operation.

        Sets up the kernel with operation identifier for registry lookup
        and configuration management.
        """
        super().__init__(op_id="gated_delta_rule")

    def create_shard_map_wrapper(
        self,
        query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
        beta: Float[Array, "batch seq_len num_value_heads"],
        decay: Float[Array, "batch seq_len num_value_heads"] | None = None,
        initial_state: Float[Array, "batch num_value_heads qk_head_dim v_head_dim"] | None = None,
        *,
        use_qk_l2norm: bool = True,
        use_chunked: bool = True,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: GatedDeltaRuleConfig | None = None,
        mesh: Mesh | None = None,
        in_specs: tuple[PartitionSpec | None, ...] | None = None,
        out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
        check_vma: bool = False,
        seg_ids: Int[Array, "batch seq_len"] | None = None,
        sequence_axis_name: str | None = None,
        **_,
    ):
        """Create a ``jax.shard_map`` wrapper for distributed GDR execution.

        Builds a closure that keeps the public ``[batch, seq_len, num_heads, dim]``
        (BTHD) layout and delegates to ``self.run`` inside each device shard, then
        wraps it with ``jax.shard_map`` using the supplied mesh and partition specs.

        The positional argument tuple passed to the wrapped function is
        ``(query, key, value, beta, decay, initial_state)``, with ``seg_ids``
        appended as a final entry only when it is not ``None``. ``in_specs`` must
        have exactly the same length as that tuple.

        Args:
            query: Query tensor, shape ``[batch, seq_len, num_heads, qk_head_dim]``.
            key: Key tensor, shape ``[batch, seq_len, num_heads, qk_head_dim]``.
            value: Value tensor, shape ``[batch, seq_len, num_heads, v_head_dim]``.
            beta: Per-token delta-update gate, shape ``[batch, seq_len, num_heads]``.
            decay: Optional per-token log-space decay,
                shape ``[batch, seq_len, num_heads]``, or ``None``.
            initial_state: Optional initial memory state,
                shape ``[batch, num_heads, qk_head_dim, v_head_dim]``, or ``None``.
            use_qk_l2norm: If True, L2-normalize queries and keys before attention.
            use_chunked: If True, use the chunked algorithm; if False, the
                recurrent scan.
            return_state: If True, the wrapped call returns ``(output, state)``.
            platform: Optional platform override forwarded to ``self.run``.
            cfg: Optional configuration; defaults inside the closure to
                ``GatedDeltaRuleConfig(chunk_size=64, platform="auto", backend="any")``.
            mesh: JAX device mesh used to shard the computation. Must not be None.
            in_specs: Per-input ``PartitionSpec`` tuple; length must equal the
                number of positional arguments described above. Must not be None.
            out_specs: Output ``PartitionSpec`` (or tuple of specs when
                ``return_state=True``). Must not be None.
            check_vma: Forwarded to ``jax.shard_map`` (varying-manual-axis check).
            seg_ids: Optional packed-sequence segment ids,
                shape ``[batch, seq_len]``; when provided it is appended to the
                call arguments and its spec must be the last entry of ``in_specs``.
            **_: Additional keyword arguments are accepted and ignored.

        Returns:
            A tuple ``(shard_map_fn, call_args)`` where ``shard_map_fn`` is the
            sharded callable and ``call_args`` is the positional argument tuple to
            invoke it with.

        Raises:
            AssertionError: If ``mesh``, ``in_specs`` or ``out_specs`` is None, or
                if ``len(in_specs)`` does not match the number of call arguments.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        call_args = (
            query,
            key,
            value,
            beta,
            decay,
            initial_state,
        )
        if seg_ids is not None:
            call_args = (*call_args, seg_ids)

        assert len(in_specs) == len(call_args), (
            f"in_specs length {len(in_specs)} != call_args length {len(call_args)} "
            "(when seg_ids is provided, in_specs must include its sharding as the last entry)"
        )

        # Gate sequence parallelism on the actual mesh axis size and refuse
        # silently running a serial recurrence over unhandled sequence shards.
        use_sequence_parallel, sp_size = validate_sequence_sharding(
            "gated_delta_rule",
            mesh,
            in_specs[0],
            seq_axis=1,
            sequence_axis_name=sequence_axis_name,
        )
        run_cfg = _normalize_gdr_config(cfg)
        truncate_sp_state_grad = bool(getattr(run_cfg, "sequence_parallel_truncate_state_gradient", False))
        sp_forward_only = bool(getattr(run_cfg, "sequence_parallel_forward_only", False))
        sp_mode = str(getattr(run_cfg, "sequence_parallel_mode", "auto"))
        if sp_mode not in ("auto", "ulysses", "affine"):
            raise ValueError(
                f"Invalid GatedDeltaRuleConfig.sequence_parallel_mode={sp_mode!r}; "
                "expected 'auto', 'ulysses', or 'affine'."
            )

        num_qk_heads = int(query.shape[2])
        q_head_shards = spec_axis_shard_factor(mesh, in_specs[0], 2)
        k_head_shards = spec_axis_shard_factor(mesh, in_specs[1], 2)
        v_head_shards = spec_axis_shard_factor(mesh, in_specs[2], 2)
        if num_qk_heads > 1 and (q_head_shards != k_head_shards or q_head_shards != v_head_shards):
            raise ValueError(
                "gated_delta_rule shard_map specs shard the query/key-head axes "
                f"{q_head_shards}/{k_head_shards}-way but the value-head axis {v_head_shards}-way "
                f"(num_qk_heads={num_qk_heads}, num_value_heads={int(value.shape[2])}). "
                "The kernel regroups Q/K heads onto V heads inside each shard, which is globally "
                "incorrect under mismatched head shardings. Shard Q, K, and V heads by the same "
                "factor or replicate the head axis."
            )

        out_spec_main = out_specs[0] if return_state and isinstance(out_specs, tuple) else out_specs
        state_out_spec = out_specs[1] if return_state and isinstance(out_specs, tuple) and len(out_specs) > 1 else None
        seg_is_sharded = seg_ids is not None and spec_uses_axis(in_specs[6], 1, sequence_axis_name)

        ulysses_plan = None
        if use_sequence_parallel and sp_mode != "affine":
            assert sequence_axis_name is not None
            beta_head_shards = spec_axis_shard_factor(mesh, in_specs[3], 2)
            decay_head_shards = v_head_shards if decay is None else spec_axis_shard_factor(mesh, in_specs[4], 2)
            specs_ok = (
                spec_uses_axis(in_specs[1], 1, sequence_axis_name)
                and spec_uses_axis(in_specs[2], 1, sequence_axis_name)
                and spec_uses_axis(in_specs[3], 1, sequence_axis_name)
                and (decay is None or spec_uses_axis(in_specs[4], 1, sequence_axis_name))
                and spec_uses_axis(out_spec_main, 1, sequence_axis_name)
                and (initial_state is None or not spec_uses_axis(in_specs[5], 1, sequence_axis_name))
                and (not return_state or not spec_uses_axis(state_out_spec, 1, sequence_axis_name))
                and beta_head_shards == v_head_shards
                and decay_head_shards == v_head_shards
            )
            if specs_ok:
                local_qk_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
                local_v_heads = local_head_count(int(value.shape[2]), mesh, in_specs[2], head_axis=2)
                ulysses_plan = plan_ulysses_heads(local_v_heads, local_qk_heads, sp_size, sequence_axis_name)
            if sp_mode == "ulysses" and ulysses_plan is None:
                local_qk_heads = local_head_count(int(query.shape[2]), mesh, in_specs[0], head_axis=2)
                local_v_heads = local_head_count(int(value.shape[2]), mesh, in_specs[2], head_axis=2)
                raise ValueError(
                    "gated_delta_rule sequence_parallel_mode='ulysses' requires local value heads "
                    f"({local_v_heads}) to be divisible by {sequence_axis_name!r} size ({sp_size}) "
                    f"and by local QK heads ({local_qk_heads}), with sequence-sharded Q/K/V/beta/decay/output."
                )
        use_ulysses = use_sequence_parallel and sp_mode != "affine" and ulysses_plan is not None

        def _ulysses_sequence_parallel_gdr(
            query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
            key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
            value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
            beta: Float[Array, "batch seq_len num_value_heads"],
            decay: Float[Array, "batch seq_len num_value_heads"] | None,
            initial_state: Float[Array, "batch num_value_heads qk_head_dim v_head_dim"] | None,
            seg_ids: Int[Array, "batch seq_len"] | None = None,
        ):
            """Single-pass Ulysses ``all_to_all`` sequence-parallel GDR.

            Swaps ``sp <-> heads`` so each rank runs one full-sequence GDR pass
            on ``H_v_local // sp_size`` heads with exact forward and backward
            gradients (zero second-pass affine overhead).
            """
            assert sequence_axis_name is not None and ulysses_plan is not None
            q_u = ulysses_secondary_to_full_seq(query, ulysses_plan, seq_axis=1, head_axis=2)
            k_u = ulysses_secondary_to_full_seq(key, ulysses_plan, seq_axis=1, head_axis=2)
            v_u = ulysses_to_full_seq(value, sequence_axis_name, seq_axis=1, head_axis=2)
            # Pack 3D (beta, decay) in T-minor [2*B, H_v, T_local] layout so TPU
            # avoids 12->128 lane padding on small H_v and keeps rank 3D (fast
            # XLA compile + single all_to_all for both fwd and bwd).
            if decay is not None and beta.shape == decay.shape and beta.dtype == decay.dtype:
                batch_local = beta.shape[0]
                bd = jnp.concatenate((jnp.swapaxes(beta, 1, 2), jnp.swapaxes(decay, 1, 2)), axis=0)
                bd_u = ulysses_to_full_seq(bd, sequence_axis_name, seq_axis=2, head_axis=1)
                beta_u = jnp.swapaxes(bd_u[:batch_local], 1, 2)
                decay_u = jnp.swapaxes(bd_u[batch_local:], 1, 2)
            else:
                beta_u = jnp.swapaxes(
                    ulysses_to_full_seq(jnp.swapaxes(beta, 1, 2), sequence_axis_name, seq_axis=2, head_axis=1),
                    1,
                    2,
                )
                decay_u = (
                    None
                    if decay is None
                    else jnp.swapaxes(
                        ulysses_to_full_seq(jnp.swapaxes(decay, 1, 2), sequence_axis_name, seq_axis=2, head_axis=1),
                        1,
                        2,
                    )
                )
            init_u = slice_heads_for_rank(initial_state, sequence_axis_name, head_axis=1, sp_size=sp_size)
            seg_u = gather_sequence_metadata(seg_ids, sequence_axis_name, seq_axis=1, is_sharded=seg_is_sharded)

            result = self.run(
                query=q_u,
                key=k_u,
                value=v_u,
                beta=beta_u,
                decay=decay_u,
                seg_ids=seg_u,
                initial_state=init_u,
                use_qk_l2norm=use_qk_l2norm,
                use_chunked=use_chunked,
                return_state=return_state,
                platform=platform,
                cfg=run_cfg,
            )
            if return_state:
                out_u, state_u = result
                output = ulysses_to_sharded_seq(out_u, sequence_axis_name, seq_axis=1, head_axis=2)
                final_state = gather_heads_across_sp(state_u, sequence_axis_name, head_axis=1)
                if sp_forward_only:
                    output = lax.stop_gradient(output)
                    final_state = lax.stop_gradient(final_state)
                return output, final_state

            output = ulysses_to_sharded_seq(result, sequence_axis_name, seq_axis=1, head_axis=2)
            if sp_forward_only:
                output = lax.stop_gradient(output)
            return output

        def _apply_affine_summary(
            summary_a: Float[Array, "batch num_heads qk_head_dim qk_head_dim"],
            state: Float[Array, "batch num_heads qk_head_dim v_head_dim"],
        ) -> Float[Array, "batch num_heads qk_head_dim v_head_dim"]:
            out = jnp.einsum(
                "bhkl,bhlv->bhkv",
                summary_a.astype(jnp.float32),
                state.astype(jnp.float32),
                precision=jax.lax.Precision.HIGHEST,
            )
            return jnp.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        def _finite_state(state: Array) -> Array:
            return jnp.nan_to_num(state.astype(jnp.float32), nan=0.0, posinf=0.0, neginf=0.0)

        def _segment_bounds(
            seg_ids: Int[Array, "batch seq_len"],
            num_heads: int,
        ) -> tuple[Int[Array, "batch num_heads"], Int[Array, "batch num_heads"], Array]:
            valid = seg_ids >= 0
            has_valid = jnp.any(valid, axis=1)
            positions = jnp.arange(seg_ids.shape[1], dtype=jnp.int32)
            first_idx = jnp.argmax(valid.astype(jnp.int32), axis=1)
            last_idx = jnp.max(jnp.where(valid, positions[None, :], 0), axis=1)
            first = jnp.take_along_axis(seg_ids, first_idx[:, None], axis=1)[:, 0]
            last = jnp.take_along_axis(seg_ids, last_idx[:, None], axis=1)[:, 0]
            return (
                jnp.broadcast_to(first[:, None], (seg_ids.shape[0], num_heads)),
                jnp.broadcast_to(last[:, None], (seg_ids.shape[0], num_heads)),
                jnp.broadcast_to(has_valid[:, None], (seg_ids.shape[0], num_heads)),
            )

        def _sequence_parallel_gdr(
            query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
            key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
            value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
            beta: Float[Array, "batch seq_len num_value_heads"],
            decay: Float[Array, "batch seq_len num_value_heads"] | None,
            initial_state: Float[Array, "batch num_heads qk_head_dim v_head_dim"] | None,
            seg_ids: Int[Array, "batch seq_len"] | None = None,
        ):
            """Run exact sequence-parallel GDR on one sequence shard.

            Each shard computes the affine transform ``state_out = A @ state_in + B``
            for its local token span.  The transforms are gathered over the
            sequence axis, composed to form the exclusive prefix state for the
            current shard, then applied to the zero-state outputs.  For packed
            batches, the prefix state is read only when the shard's first valid
            segment continues the previous shard's final segment.
            """
            batch, _seq, _q_heads, qk_dim = query.shape
            num_value_heads = value.shape[2]
            value_dim = value.shape[3]

            zero_out, summary_b = self.run(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                seg_ids=seg_ids,
                initial_state=None,
                use_qk_l2norm=use_qk_l2norm,
                use_chunked=use_chunked,
                return_state=True,
                platform=platform,
                cfg=run_cfg,
            )
            summary_b = _finite_state(summary_b)

            eye = jnp.eye(qk_dim, dtype=jnp.float32)
            identity_state = jnp.broadcast_to(eye[None, None, :, :], (batch, num_value_heads, qk_dim, qk_dim))
            zero_value = jnp.zeros((batch, query.shape[1], num_value_heads, qk_dim), dtype=value.dtype)
            affine_out, summary_a = self.run(
                query=query,
                key=key,
                value=zero_value,
                beta=beta,
                decay=decay,
                seg_ids=seg_ids,
                initial_state=identity_state,
                use_qk_l2norm=use_qk_l2norm,
                use_chunked=use_chunked,
                return_state=True,
                platform=platform,
                cfg=run_cfg,
            )
            affine_out = jnp.nan_to_num(affine_out.astype(jnp.float32), nan=0.0, posinf=0.0, neginf=0.0)
            summary_a = _finite_state(summary_a)
            if truncate_sp_state_grad:
                affine_out = lax.stop_gradient(affine_out)
                summary_a = lax.stop_gradient(summary_a)

            if initial_state is None:
                initial_state = jnp.zeros((batch, num_value_heads, qk_dim, value_dim), dtype=jnp.float32)
            else:
                initial_state = _finite_state(initial_state)

            summaries_a = lax.all_gather(summary_a, sequence_axis_name, axis=0, tiled=False)
            summaries_b = lax.all_gather(summary_b, sequence_axis_name, axis=0, tiled=False)
            shard_index = lax.axis_index(sequence_axis_name)
            num_sequence_shards = summaries_a.shape[0]

            correction_precision = (
                jax.lax.Precision.HIGHEST if jnp.dtype(value.dtype) == jnp.float32 else jax.lax.Precision.DEFAULT
            )
            if seg_ids is None:
                prefix_state = initial_state
                for i in range(num_sequence_shards):
                    prefix_state = lax.cond(
                        i < shard_index,
                        lambda state, i=i: _finite_state(_apply_affine_summary(summaries_a[i], state) + summaries_b[i]),
                        lambda state: state,
                        prefix_state,
                    )

                final_state = initial_state
                for i in range(num_sequence_shards):
                    final_state = _finite_state(_apply_affine_summary(summaries_a[i], final_state) + summaries_b[i])

                correction_state = lax.stop_gradient(prefix_state) if truncate_sp_state_grad else prefix_state
                correction = jnp.einsum(
                    "bthk,bhkv->bthv",
                    affine_out,
                    correction_state,
                    precision=correction_precision,
                    preferred_element_type=jnp.float32,
                )
            else:
                first_seg, last_seg, has_valid = _segment_bounds(seg_ids, num_value_heads)
                first_all = lax.all_gather(first_seg, sequence_axis_name, axis=0, tiled=False)
                last_all = lax.all_gather(last_seg, sequence_axis_name, axis=0, tiled=False)
                has_all = lax.all_gather(has_valid, sequence_axis_name, axis=0, tiled=False)

                prefix_state = initial_state
                prefix_seg = first_all[0]
                for i in range(num_sequence_shards):

                    def _update_prefix(carry, i=i):
                        state, state_seg = carry
                        same_segment = state_seg == first_all[i]
                        carried = jnp.where(
                            same_segment[:, :, None, None],
                            _apply_affine_summary(summaries_a[i], state),
                            0,
                        )
                        candidate_state = _finite_state(carried + summaries_b[i])
                        state = jnp.where(has_all[i][:, :, None, None], candidate_state, state)
                        state_seg = jnp.where(has_all[i], last_all[i], state_seg)
                        return state, state_seg

                    prefix_state, prefix_seg = lax.cond(
                        i < shard_index,
                        _update_prefix,
                        lambda carry: carry,
                        (prefix_state, prefix_seg),
                    )

                final_state = initial_state
                final_seg = first_all[0]
                for i in range(num_sequence_shards):
                    same_segment = final_seg == first_all[i]
                    carried = jnp.where(
                        same_segment[:, :, None, None],
                        _apply_affine_summary(summaries_a[i], final_state),
                        0,
                    )
                    candidate_state = _finite_state(carried + summaries_b[i])
                    final_state = jnp.where(has_all[i][:, :, None, None], candidate_state, final_state)
                    final_seg = jnp.where(has_all[i], last_all[i], final_seg)

                reads_prefix = (prefix_seg == first_seg) & has_valid
                correction_state = lax.stop_gradient(prefix_state) if truncate_sp_state_grad else prefix_state
                correction = jnp.einsum(
                    "bthk,bhkv->bthv",
                    affine_out,
                    correction_state,
                    precision=correction_precision,
                    preferred_element_type=jnp.float32,
                )
                correction = correction * reads_prefix[:, None, :, None].astype(correction.dtype)

            output = jnp.nan_to_num(
                zero_out.astype(jnp.float32) + correction.astype(jnp.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(value.dtype)
            final_state = _finite_state(final_state)
            if sp_forward_only:
                output = lax.stop_gradient(output)
                final_state = lax.stop_gradient(final_state)
            if return_state:
                return output, final_state
            return output

        def _wrapped_gdr(
            query: Float[Array, "batch seq_len num_heads qk_head_dim"],
            key: Float[Array, "batch seq_len num_heads qk_head_dim"],
            value: Float[Array, "batch seq_len num_heads v_head_dim"],
            beta: Float[Array, "batch seq_len num_heads"],
            decay: Float[Array, "batch seq_len num_heads"] | None,
            initial_state: Float[Array, "batch num_heads qk_head_dim v_head_dim"] | None,
            seg_ids: Int[Array, "batch seq_len"] | None = None,
        ):
            """Run GDR on a single shard by delegating to ``self.run``.

            Captures ``use_qk_l2norm``, ``use_chunked``, ``return_state``,
            ``platform`` and ``cfg`` from the enclosing scope and forwards the
            per-shard tensors to ``self.run``.

            Args:
                query: Per-shard query tensor,
                    shape ``[batch, seq_len, num_heads, qk_head_dim]``.
                key: Per-shard key tensor,
                    shape ``[batch, seq_len, num_heads, qk_head_dim]``.
                value: Per-shard value tensor,
                    shape ``[batch, seq_len, num_heads, v_head_dim]``.
                beta: Per-shard gate, shape ``[batch, seq_len, num_heads]``.
                decay: Per-shard log-space decay,
                    shape ``[batch, seq_len, num_heads]``, or ``None``.
                initial_state: Per-shard initial memory state,
                    shape ``[batch, num_heads, qk_head_dim, v_head_dim]``, or ``None``.
                seg_ids: Optional per-shard segment ids, shape ``[batch, seq_len]``.

            Returns:
                The output of ``self.run``: either the output array or, when
                ``return_state`` is True, an ``(output, final_state)`` tuple.
            """
            if use_ulysses:
                return _ulysses_sequence_parallel_gdr(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    initial_state=initial_state,
                    seg_ids=seg_ids,
                )
            if use_sequence_parallel:
                return _sequence_parallel_gdr(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta,
                    decay=decay,
                    initial_state=initial_state,
                    seg_ids=seg_ids,
                )
            return self.run(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                seg_ids=seg_ids,
                initial_state=initial_state,
                use_qk_l2norm=use_qk_l2norm,
                use_chunked=use_chunked,
                return_state=return_state,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = shard_map(
            _wrapped_gdr,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, call_args

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[GatedDeltaRuleConfig, Array]) -> bool:
        """Return whether the TileLang GPU backend supports this invocation."""
        if not _tilelang_runtime_available():
            return False
        args = getattr(inv, "args", ()) or ()
        kwargs = getattr(inv, "kwargs", {}) or {}
        seg_ids = kwargs.get("seg_ids")
        if seg_ids is None and len(args) > 5:
            seg_ids = args[5]
        if seg_ids is not None:
            return False
        for idx, name in ((0, "query"), (1, "key"), (2, "value"), (3, "beta"), (4, "decay")):
            arr = kwargs.get(name)
            if arr is None and len(args) > idx:
                arr = args[idx]
            if arr is None:
                continue
            raw_dtype = getattr(arr, "dtype", None)
            if raw_dtype is not None and jnp.dtype(raw_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        return True

    def get_impl(self, cfg: GatedDeltaRuleConfig):
        """Get kernel implementation from registry.

        Args:
            cfg: Configuration specifying platform and backend.

        Returns:
            Callable kernel implementation for GDR.

        Raises:
            ValueError: If no matching implementation is found.
        """
        cfg = _normalize_gdr_config(cfg)
        platform = self.resolve_platform(cfg)
        backend = _normalize_backend_for_platform(platform, cfg.backend)
        return kernel_registry.get("gated_delta_rule", platform=platform, backend=backend)

    def resolve_platform(self, cfg: GatedDeltaRuleConfig):
        """Resolve ``auto`` to the concrete registered GDR platform."""
        cfg = _normalize_gdr_config(cfg)
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and _tilelang_runtime_available()
            and jax.default_backend() == "gpu"
        )
        if cfg.platform in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.gated_delta_rule")
        resolved = detect_platform("gated_delta_rule", cfg.platform, prefer_tilelang=tilelang_ok)
        if resolved == Platform.TILELANG and cfg.platform in ("auto", None) and not tilelang_ok:
            resolved = Platform.XLA
        return resolved

    def run(
        self,
        query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
        key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
        value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
        beta: Float[Array, "batch seq_len num_value_heads"],
        decay: Float[Array, "batch seq_len num_value_heads"] | None = None,
        initial_state: Float[Array, "batch num_value_heads qk_head_dim v_head_dim"] | None = None,
        seg_ids: Int[Array, "batch seq_len"] | None = None,
        *,
        use_qk_l2norm: bool = True,
        use_chunked: bool = True,
        return_state: bool = False,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: GatedDeltaRuleConfig,
        **_,
    ) -> (
        Float[Array, "batch seq_len num_heads v_head_dim"]
        | tuple[
            Float[Array, "batch seq_len num_heads v_head_dim"],
            Float[Array, "batch num_heads qk_head_dim v_head_dim"],
        ]
    ):
        """Execute Gated Delta Rule operation.

        ``cfg.chunk_size`` takes precedence so the autotuner can sweep
        over chunk sizes transparently. ``use_qk_l2norm`` is read from
        the function call directly.

        Args:
            query: Query tensor for attention
                Shape: [batch, seq_len, num_heads, qk_head_dim]
            key: Key tensor for memory addressing
                Shape: [batch, seq_len, num_heads, qk_head_dim]
            value: Value tensor to store in memory
                Shape: [batch, seq_len, num_heads, v_head_dim]
            beta: Per-token gating for delta updates
                Shape: [batch, seq_len, num_heads]
            decay: Per-token decay for memory retention (should be <= 0)
                Shape: [batch, seq_len, num_heads]
            initial_state: Optional initial memory state
                Shape: [batch, num_heads, qk_head_dim, v_head_dim]
            use_qk_l2norm: Apply L2 normalization to queries and keys
            use_chunked: Use chunked (True) or recurrent (False) algorithm
            return_state: If True, return (output, state) tuple
            platform: Override platform selection
            cfg: Kernel configuration object

        Returns:
            If return_state is False:
                output: Attention output [batch, seq_len, num_heads, v_head_dim]
            If return_state is True:
                Tuple of (output, final_state) where final_state has shape
                [batch, num_heads, qk_head_dim, v_head_dim]
        """
        cfg = _normalize_gdr_config(cfg)
        cfg_use_chunked = bool(getattr(cfg, "use_chunked", True))
        use_input_dtype_phase1_outputs = bool(getattr(cfg, "use_input_dtype_phase1_outputs", False))
        use_input_dtype_state = bool(getattr(cfg, "use_input_dtype_state", False))
        sequence_parallel_truncate_state_gradient = bool(
            getattr(cfg, "sequence_parallel_truncate_state_gradient", False)
        )
        sequence_parallel_forward_only = bool(getattr(cfg, "sequence_parallel_forward_only", False))
        sequence_parallel_mode = str(getattr(cfg, "sequence_parallel_mode", "auto"))
        use_chunked = bool(use_chunked) and cfg_use_chunked
        if platform is not None:
            resolved_backend = (
                Backend.ANY
                if platform == "xla"
                else (
                    Backend.GPU
                    if platform in ("tilelang", "triton", "cuda", "cute")
                    else (Backend.TPU if platform == "pallas" else cfg.backend)
                )
            )
            cfg = GatedDeltaRuleConfig(
                chunk_size=cfg.chunk_size,
                use_chunked=cfg_use_chunked,
                use_input_dtype_phase1_outputs=use_input_dtype_phase1_outputs,
                use_input_dtype_state=use_input_dtype_state,
                sequence_parallel_truncate_state_gradient=sequence_parallel_truncate_state_gradient,
                sequence_parallel_forward_only=sequence_parallel_forward_only,
                sequence_parallel_mode=sequence_parallel_mode,
                platform=platform,
                backend=resolved_backend,
            )
        if not use_chunked and cfg.platform not in ("tilelang", Platform.TILELANG):
            cfg = GatedDeltaRuleConfig(
                chunk_size=cfg.chunk_size,
                use_chunked=False,
                use_input_dtype_phase1_outputs=use_input_dtype_phase1_outputs,
                use_input_dtype_state=use_input_dtype_state,
                sequence_parallel_truncate_state_gradient=sequence_parallel_truncate_state_gradient,
                sequence_parallel_forward_only=sequence_parallel_forward_only,
                sequence_parallel_mode=sequence_parallel_mode,
                platform="xla",
                backend=Backend.ANY,
            )

        resolved_platform = self.resolve_platform(cfg)
        grouped_heads = query.shape[2] != value.shape[2]
        if grouped_heads and value.shape[2] % query.shape[2] != 0:
            raise ValueError(
                f"grouped GDR requires value heads ({value.shape[2]}) to be a multiple of query heads ({query.shape[2]})"
            )
        auto_tilelang_unsupported = (
            resolved_platform == Platform.TILELANG
            and platform not in ("tilelang", Platform.TILELANG)
            and (
                seg_ids is not None
                or use_input_dtype_phase1_outputs
                or jnp.dtype(query.dtype) not in _TILELANG_SUPPORTED_DTYPES
                or jnp.dtype(value.dtype) not in _TILELANG_SUPPORTED_DTYPES
            )
        )
        if auto_tilelang_unsupported or (
            grouped_heads and resolved_platform not in (Platform.PALLAS, Platform.TILELANG, Platform.XLA)
        ):
            cfg = GatedDeltaRuleConfig(
                chunk_size=cfg.chunk_size,
                use_chunked=cfg_use_chunked,
                use_input_dtype_phase1_outputs=use_input_dtype_phase1_outputs,
                use_input_dtype_state=use_input_dtype_state,
                sequence_parallel_truncate_state_gradient=sequence_parallel_truncate_state_gradient,
                sequence_parallel_forward_only=sequence_parallel_forward_only,
                sequence_parallel_mode=sequence_parallel_mode,
                platform="xla",
                backend=Backend.ANY,
            )
            resolved_platform = Platform.XLA
        resolved_backend = _normalize_backend_for_platform(resolved_platform, cfg.backend)
        impl = kernel_registry.get("gated_delta_rule", platform=resolved_platform, backend=resolved_backend)
        impl_kwargs = dict(
            query=query,
            key=key,
            value=value,
            beta=beta,
            decay=decay,
            seg_ids=seg_ids,
            chunk_size=int(cfg.chunk_size),
            initial_state=initial_state,
            use_qk_l2norm=bool(use_qk_l2norm),
            use_chunked=use_chunked,
        )
        if resolved_platform in (Platform.XLA, Platform.PALLAS, Platform.TILELANG):
            impl_kwargs["use_input_dtype_state"] = use_input_dtype_state
        if resolved_platform == Platform.PALLAS:
            impl_kwargs["use_input_dtype_phase1_outputs"] = use_input_dtype_phase1_outputs
        out, final_state = impl(**impl_kwargs)

        if return_state:
            return out, final_state
        return out

    def heuristic_cfg(self, inv: Invocation[GatedDeltaRuleConfig, Array]) -> GatedDeltaRuleConfig:
        """Provide the default (non-autotuned) configuration for GDR.

        Returns a fixed heuristic config with ``chunk_size=256``,
        ``platform="auto"`` and ``backend="any"``. Used when autotuning is
        skipped or as the cache-miss fallback.

        Args:
            inv: Invocation object carrying the call's arrays and keyword
                arguments. Accepted for API compatibility; it is not inspected
                by this implementation.

        Returns:
            A ``GatedDeltaRuleConfig`` with ``chunk_size=256``.
        """
        return GatedDeltaRuleConfig(chunk_size=256, platform="auto", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[GatedDeltaRuleConfig, Array]) -> GatedDeltaRuleConfig:
        """Return the GPU heuristic config (TileLang on NVIDIA GPUs, XLA fallback otherwise)."""
        kwargs = getattr(inv, "kwargs", {}) or {}
        requested = kwargs.get("platform", None)
        if requested == "xla":
            return GatedDeltaRuleConfig(chunk_size=64, platform="xla", backend="any")
        if requested == "triton":
            return GatedDeltaRuleConfig(chunk_size=64, platform="triton", backend="gpu")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return GatedDeltaRuleConfig(chunk_size=64, platform="tilelang", backend="gpu")
        return GatedDeltaRuleConfig(chunk_size=64, platform="xla", backend="any")

    def candidate_cfgs(self, inv: Invocation[GatedDeltaRuleConfig, Array]):
        """Generate the platform-agnostic candidate configurations for chunk-size autotuning.

        Returns a fixed set of two candidates with chunk sizes ``128`` and
        ``256``, both targeting ``platform="auto"`` / ``backend="any"``. This is
        the fallback used when no device-specific candidate generator
        (``candidate_cfgs_gpu`` / ``candidate_cfgs_tpu``) applies.

        Args:
            inv: Invocation object carrying the call's arrays and keyword
                arguments. Accepted for API compatibility; it is not inspected
                by this implementation.

        Returns:
            A two-element list of ``GatedDeltaRuleConfig`` candidates to benchmark.
        """

        cands = [128, 256]
        return [GatedDeltaRuleConfig(chunk_size=c, platform="auto", backend="any") for c in cands]

    def candidate_cfgs_gpu(self, inv: Invocation[GatedDeltaRuleConfig, Array]):
        """Generate GPU autotuning candidates for GDR across TileLang and XLA.

        ``chunk_size`` is the dominant tuning knob: smaller chunks raise
        inter-chunk state-propagation cost while larger chunks raise intra-chunk
        attention-matrix memory. The XLA path sweeps ``{32, 64, 128, 256, 512}``;
        the TileLang chunked path sweeps ``{32, 64}`` (with ``64`` for SM100
        TMEM ``tcgen05``).

        The set of platforms considered is derived from the invocation's
        ``platform`` keyword: ``("tilelang", "xla")`` when it is ``None`` or
        ``"auto"``, otherwise just the explicitly requested platform.

        Args:
            inv: Invocation object whose ``kwargs`` are read for ``"platform"``
                (default ``None``) and ``"use_chunked"`` (default ``True``).

        Returns:
            A list of ``GatedDeltaRuleConfig`` candidates. Falls back to
            ``self.candidate_cfgs(inv)`` if no GPU-specific candidate matches the
            requested platform.
        """
        kwargs = getattr(inv, "kwargs", {}) or {}
        requested = kwargs.get("platform", None)
        use_chunked = bool(kwargs.get("use_chunked", True))
        chunk_choices = (32, 64, 128, 256, 512)
        platforms = ("tilelang", "xla") if requested in (None, "auto") else (str(requested),)
        candidates: list[GatedDeltaRuleConfig] = []
        if "tilelang" in platforms:
            tl_chunks = (32, 64) if use_chunked else (64,)
            for c in tl_chunks:
                candidates.append(GatedDeltaRuleConfig(chunk_size=c, platform="tilelang", backend="gpu"))
        if "triton" in platforms and use_chunked:
            for c in (32, 64):
                candidates.append(GatedDeltaRuleConfig(chunk_size=c, platform="triton", backend="gpu"))
        if "xla" in platforms:
            candidates.extend(GatedDeltaRuleConfig(chunk_size=c, platform="xla", backend="any") for c in chunk_choices)
        return candidates or self.candidate_cfgs(inv)

    def candidate_cfgs_tpu(self, inv: Invocation[GatedDeltaRuleConfig, Array]):
        """Generate TPU autotuning candidates for the Pallas and XLA GDR paths.

        Produces the cross product of chunk sizes ``{128, 256}`` with the two TPU
        execution paths: ``(platform="pallas", backend="tpu")`` and
        ``(platform="xla", backend="any")`` - four candidates total.

        Candidates deliberately leave ``use_input_dtype_phase1_outputs`` /
        ``use_input_dtype_state`` at their ``False`` defaults: the custom-VJP
        training core ignores them, so a ``True`` candidate would make no-grad
        forwards diverge from grad-path forwards of the same weights.

        Args:
            inv: Invocation object carrying the call's arrays and keyword
                arguments. Accepted for API compatibility; it is not inspected
                by this implementation.

        Returns:
            A four-element list of ``GatedDeltaRuleConfig`` candidates to benchmark.
        """
        cands = [128, 256]
        return [
            GatedDeltaRuleConfig(chunk_size=c, platform=platform, backend=backend)
            for platform, backend in (("pallas", "tpu"), ("xla", "any"))
            for c in cands
        ]

    heuristic_cfg_shard_map = heuristic_cfg
    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    candidate_cfgs_shard_map = candidate_cfgs
    candidate_cfgs_shard_map_xla = candidate_cfgs
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu


def _sanitize_persistent_gdr_cfg(raw):
    """Deserialize a persisted GDR config, dropping stale divergent dtype flags.

    Autotune candidates never set ``use_input_dtype_phase1_outputs`` /
    ``use_input_dtype_state`` (the custom-VJP training core ignores them, so a
    ``True`` value makes no-grad forwards diverge from grad-path forwards);
    any ``True`` in a persisted entry predates that change and is discarded.
    Unknown keys from older schema versions are dropped as well.
    """
    if isinstance(raw, dict):
        known = {f.name for f in dataclasses.fields(GatedDeltaRuleConfig)}
        raw = {k: v for k, v in raw.items() if k in known}
        raw["use_input_dtype_phase1_outputs"] = False
        raw["use_input_dtype_state"] = False
    return raw


_executor: Executor[GatedDeltaRuleConfig, Array] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=True,
            cache_miss_fallback=os.getenv("EJKERNEL_AUTOTUNE_POLICY", "heuristics"),
            validate_backward=False,
        ),
        tuner=Tuner(warmup=10, iters=40),
        persistent=PersistentCache(
            "gated_delta_rule",
            loader=_sanitize_persistent_gdr_cfg,
            cfg_type=GatedDeltaRuleConfig,
        ),
    )
)


def gated_delta_rule(
    query: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
    key: Float[Array, "batch seq_len num_qk_heads qk_head_dim"],
    value: Float[Array, "batch seq_len num_value_heads v_head_dim"],
    beta: Float[Array, "batch seq_len num_value_heads"],
    decay: Float[Array, "batch seq_len num_value_heads"] | None = None,
    seg_ids: Int[Array, "batch seq_len"] | None = None,
    initial_state: Float[Array, "batch num_value_heads qk_head_dim v_head_dim"] | None = None,
    /,
    *,
    autotune_chunk_candidates: tuple[int, ...] | list[int] | None = None,
    use_qk_l2norm: bool = True,
    use_chunked: bool = True,
    return_state: bool = False,
    platform: typing.Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: GatedDeltaRuleConfig | None = None,
    mesh: Mesh | None = None,
    in_specs: tuple[PartitionSpec | None, ...] | None = None,
    out_specs: PartitionSpec | tuple[PartitionSpec | None, ...] | None = None,
    sequence_axis_name: str | None = None,
) -> (
    Float[Array, "batch seq_len num_heads v_head_dim"]
    | tuple[
        Float[Array, "batch seq_len num_heads v_head_dim"],
        Float[Array, "batch num_heads qk_head_dim v_head_dim"],
    ]
):
    """Execute Gated Delta Rule (GDR) with automatic optimization.

    GDR is a linear attention variant that combines gated delta rule updates
    with learnable decay for efficient sequence processing. It is used in
    hybrid transformer architectures like Qwen3Next.

    The core recurrence:
        h_t = exp(decay_t) * h_{t-1} + k_t (x) (beta_t * (v_t - h_{t-1} @ k_t))
        o_t = h_t @ q_t

    Args:
        query: Query tensor for attention
            Shape: [batch, seq_len, num_heads, qk_head_dim]
        key: Key tensor for memory addressing
            Shape: [batch, seq_len, num_heads, qk_head_dim]
        value: Value tensor to store in memory
            Shape: [batch, seq_len, num_heads, v_head_dim]
        beta: Per-token gating for delta updates (typically in [0, 1])
            Shape: [batch, seq_len, num_heads]
        decay: Per-token decay for memory retention (values should be <= 0).
            Shape: [batch, seq_len, num_heads].
            If None, defaults to zeros (no decay, full memory retention).
        seg_ids: Optional packed-sequence segment ids,
            shape [batch, seq_len], used to reset the recurrence at sequence
            boundaries within a packed batch. As a backward-compatibility
            convenience, if ``initial_state`` is None and a 4-D array is passed
            here, it is reinterpreted as ``initial_state`` and ``seg_ids`` is set
            to None.
        initial_state: Optional initial memory state for incremental inference
            Shape: [batch, num_heads, qk_head_dim, v_head_dim]
        autotune_chunk_candidates: Optional list/tuple of chunk sizes intended
            to be benchmarked during autotuning. It is forwarded to the executor
            as a keyword argument; the candidate generators defined in this
            module (``candidate_cfgs``/``candidate_cfgs_gpu``/``candidate_cfgs_tpu``)
            return fixed chunk-size sets and do not read this value, so it has no
            effect on the candidates produced here.
        use_qk_l2norm: If True, apply L2 normalisation to queries and keys
            before attention (improves numerical stability; default: True).
        use_chunked: If True, use the chunked intra-chunk parallel algorithm
            (faster for training); if False, use the pure recurrent scan
            (more memory efficient but sequential; forces XLA platform).
        return_state: If True, return (output, final_state) tuple instead
            of just output.
        platform: Force a specific platform (``"triton"``, ``"pallas"``,
            ``"cuda"``, ``"xla"``, or ``"auto"``).  When ``use_chunked=False``,
            this is always overridden to ``"xla"``.
        cfg: Optional ``GatedDeltaRuleConfig`` override; ``chunk_size`` inside
            the config is the primary autotuned parameter.
        mesh: JAX device mesh for ``shard_map`` distributed execution.
        in_specs: Input partition specs for ``shard_map``; length must equal
            the number of positional args (query, key, value, beta, decay,
            initial_state).
        out_specs: Output partition spec for ``shard_map``; use a tuple when
            ``return_state=True``.
        sequence_axis_name: Optional mesh axis used for exact sequence-parallel
            execution.  When this axis appears on the sequence dimension of
            ``in_specs[0]`` with mesh size ``> 1``, shard-map execution uses a
            single-pass Ulysses ``all_to_all`` (``sp <-> heads``) fast path
            whenever local value heads are divisible by ``sp`` (and
            ``cfg.sequence_parallel_mode != "affine"``), falling back to exact
            two-pass affine summary composition otherwise.

    Returns:
        If return_state is False:
            output: Attention output [batch, seq_len, num_heads, v_head_dim]
        If return_state is True:
            Tuple of:
                - output: Attention output [batch, seq_len, num_heads, v_head_dim]
                - final_state: Final memory state
                    [batch, num_heads, qk_head_dim, v_head_dim]

    Note:
        When ``seq_len == 1`` **and** ``initial_state is not None`` the function
        bypasses the executor entirely and calls the optimised single-step XLA
        kernel ``_single_step_gdr_fwd`` directly.  This fast path does not go
        through autotuning or config caching.

    Example:
        >>> import jax.numpy as jnp
        >>> from jax import random
        >>>
        >>> # Training forward pass
        >>> batch, seq_len, num_heads, head_dim = 2, 64, 8, 32
        >>> key = random.PRNGKey(0)
        >>> q = random.normal(random.fold_in(key, 0), (batch, seq_len, num_heads, head_dim))
        >>> k = random.normal(random.fold_in(key, 1), (batch, seq_len, num_heads, head_dim))
        >>> v = random.normal(random.fold_in(key, 2), (batch, seq_len, num_heads, head_dim))
        >>> beta = jax.nn.sigmoid(random.normal(random.fold_in(key, 3), (batch, seq_len, num_heads)))
        >>> decay = random.normal(random.fold_in(key, 4), (batch, seq_len, num_heads)) * -0.01
        >>>
        >>> output = gated_delta_rule(q, k, v, beta, decay)
        >>> output.shape
        (2, 64, 8, 32)
        >>>
        >>> # Inference with state
        >>> output, state = gated_delta_rule(q, k, v, beta, decay, return_state=True)
        >>>
        >>> # Next token generation
        >>> q_new = random.normal(random.fold_in(key, 5), (batch, 1, num_heads, head_dim))
        >>> k_new = random.normal(random.fold_in(key, 6), (batch, 1, num_heads, head_dim))
        >>> v_new = random.normal(random.fold_in(key, 7), (batch, 1, num_heads, head_dim))
        >>> beta_new = jax.nn.sigmoid(random.normal(random.fold_in(key, 8), (batch, 1, num_heads)))
        >>> decay_new = random.normal(random.fold_in(key, 9), (batch, 1, num_heads)) * -0.01
        >>>
        >>> output_new, state_new = gated_delta_rule(
        ...     q_new, k_new, v_new, beta_new, decay_new,
        ...     initial_state=state, return_state=True,
        ... )
    """
    if initial_state is None and seg_ids is not None and getattr(seg_ids, "ndim", None) == 4:
        initial_state = seg_ids
        seg_ids = None

    if query.shape[1] == 1 and initial_state is not None:
        from ejkernel.kernels._xla.gated_delta_rule._xla_impl_fwd import (
            _single_step_gdr_fwd,
        )

        q = query.transpose(0, 2, 1, 3)
        k = key.transpose(0, 2, 1, 3)
        v = value.transpose(0, 2, 1, 3)
        b = beta.transpose(0, 2, 1)
        d = decay.transpose(0, 2, 1) if decay is not None else None
        if q.shape[1] != v.shape[1]:
            if v.shape[1] % q.shape[1] != 0:
                raise ValueError(
                    f"grouped GDR requires value heads ({v.shape[1]}) to be a multiple of query heads ({q.shape[1]})"
                )
            expand_ratio = v.shape[1] // q.shape[1]
            q = jnp.repeat(q, expand_ratio, axis=1)
            k = jnp.repeat(k, expand_ratio, axis=1)
        out, final_state = _single_step_gdr_fwd(
            query=q,
            key=k,
            value=v,
            beta=b,
            decay=d,
            recurrent_state=initial_state,
            use_qk_l2norm=use_qk_l2norm,
        )
        out = out.transpose(0, 2, 1, 3)
        if return_state:
            return out, final_state
        return out

    method = None
    if mesh is not None and in_specs is not None and out_specs is not None:
        method = "shard_map"

    return _executor(
        GatedDeltaRule(),
        query=query,
        key=key,
        value=value,
        beta=beta,
        decay=decay,
        seg_ids=seg_ids,
        initial_state=initial_state,
        autotune_chunk_candidates=autotune_chunk_candidates,
        use_qk_l2norm=use_qk_l2norm,
        use_chunked=use_chunked,
        return_state=return_state,
        platform=platform,
        method=method,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        sequence_axis_name=sequence_axis_name,
        _cfg=cfg,
    )
