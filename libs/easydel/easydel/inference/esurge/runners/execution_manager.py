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

"""Execution manager for high-performance model inference with fused step functions.

This module implements the ExecutionManager class, which handles compilation, caching,
and execution of fused inference steps. The manager pre-compiles functions for multiple
input configurations to eliminate runtime compilation overhead during serving.

Architecture:
    The manager uses a fused execution model where a single JIT-compiled function
    combines four sequential operations:

    1. Input preparation: Token gathering and position calculation
    2. Model forward pass: Transformer execution with paged attention
    3. Token sampling: Stochastic sampling with temperature/top-k/top-p
    4. State updates: Token buffer updates and sequence tracking

    This fusion minimizes host-device communication (single dispatch per step) and
    maximizes kernel fusion opportunities within JAX/XLA.

Compilation Modes:
    - AOT (Ahead-of-Time): Pre-compiles all configurations using lower().compile()
      for predictable latency and minimal warmup. Default for production.
    - JIT (Just-in-Time): Defers compilation to first execution. Faster initial
      setup but unpredictable first-step latency.

Performance Characteristics:
    - Single host-device round-trip per inference step
    - Automatic kernel fusion via XLA compiler
    - Bucketed compilation: O(log N) unique compilations for N request sizes
    - Compiled variants are retained until the cache is explicitly cleared

Example:
    >>> from easydel.inference.esurge.runners import ExecutionManager
    >>> executor = ExecutionManager(
    ...     model=model,
    ...     mesh=jax.sharding.Mesh(devices, ('dp', 'tp')),
    ...     kv_pages=cache,
    ...     use_aot_forward=True,
    ... )
    >>> executor.compile(
    ...     num_tokens_paddings=[128, 256, 512, 1024],
    ...     num_reqs_max_model_len=16,
    ...     max_pages_per_req=64,
    ...     max_num_reqs=32,
    ...     metadata=cache_metadata,
    ... )
    >>> result = executor.execute(
    ...     num_tokens=256,
    ...     device_state=state,
    ...     scheduled_full=scheduled,
    ...     req_num_tokens_full=req_tokens,
    ...     active_mask_full=active_mask,
    ...     input_ids_buf=input_buf,
    ...     position_ids_buf=pos_buf,
    ...     padded_num_reqs=16,
    ... )
"""

from __future__ import annotations

import dataclasses
import time
import typing
import typing as tp
from collections import OrderedDict
from functools import lru_cache

import jax
import numpy
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.ops import forward_autotune_only  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    HybridCache,
    KDACacheView,
    ParallelHybridCacheView,
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RecurrentCacheView,
    UnifiedAttentionCache,
    UnifiedAttentionCacheConfig,
)
from easydel.inference.sampling_processors import SamplingConstraints
from easydel.infra.sharding import replicated_named_sharding
from easydel.layers.quantization import TurboQuantConfig
from easydel.utils import flags

from ..multimodal.side_inputs import empty_side_inputs, prefill_embeds_dtype
from ..utils import model_uses_mrope
from .async_types import DeviceInputTokenHandoff, DeviceSpecWindowHandoff
from .execution_types import BatchMetadata, CacheGroupInputs, ModelStepOutputs, StepFunctionInputs
from .executors import BatchMetadataPreparer, ModelStepExecutor, SamplerExecutor, SamplerRuntime
from .executors.compile_orchestrator import CompileOrchestrator, _tree_hash, _tree_hash_diff
from .executors.model_executor import resolve_model_logits_dtype, resolve_serving_vocab_size
from .executors.pipeline_microbatch import PipelineMicrobatchExecutor
from .executors.sampler_executor import (
    _cpu_vector_size,
    _greedy_argmax_tokens,
    _mask_greedy_tokens,
    _padded_cpu_window,
    _scratch_copy,
    gather_handoff_tokens,
)
from .host_sync import host_payload_broadcast_needed, put_host_payload
from .pipeline_plan import PipelineInferencePlan, metadata_num_pages, set_metadata_num_pages
from .sequence_buffer import SequenceBuffer

DEBUG_MODE = False

if typing.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers

logger = get_logger("eSurge-ExecutionManager")

# Syncing inputs after host->device metadata transfer makes `prep_time` more accurate,
# but it adds a device round-trip that hurts throughput. Keep it opt-in.
SYNC_INPUTS_FOR_TIMING = flags.get_bool(flags.EASYDEL_SYNC_INPUTS_FOR_TIMING)


def _zero_rows_body(arrays: list[jax.Array], keep_mask: jax.Array) -> list[jax.Array]:
    """Zero masked rows of every array in ONE fused dispatch.

    Eager per-array ``jnp.where`` in a python loop over a hybrid model's ~100
    recurrent leaves costs one host dispatch each per slot-clear event; one
    jitted list call collapses that to a single dispatch.
    """
    return [jnp.where(keep_mask.reshape(-1, *([1] * (array.ndim - 1))), array, 0) for array in arrays]


def _permute_rows_body(arrays: list[jax.Array], gather_idx: jax.Array, keep_mask: jax.Array) -> list[jax.Array]:
    """Row-gather + keep-mask every array in ONE fused dispatch (see _zero_rows_body)."""
    out = []
    for array in arrays:
        gathered = array[gather_idx]
        out.append(jnp.where(keep_mask.reshape(-1, *([1] * (array.ndim - 1))), gathered, 0).astype(array.dtype))
    return out


@lru_cache(maxsize=32)
def _jit_zero_rows(output_shardings: tuple[jax.sharding.Sharding, ...]):
    """Compile the slot-clear transform pinned to the live cache layout.

    Pinning ``out_shardings`` to the leaves' own shardings keeps row
    maintenance inside the layout the AOT model executable captured. The
    row-gather in :func:`_jit_permute_rows` otherwise lets the partitioner
    all-gather its way to a replicated ``P()`` result, which the next
    compiled model call rejects. The clear path happens to preserve the
    layout on its own, but pinning both is uniform and costs nothing
    measurable.

    Args:
        output_shardings: Per-leaf shardings, in the order the leaves are
            passed to the returned function.

    Returns:
        A jitted callable ``(arrays, keep_mask) -> arrays``.
    """
    return jax.jit(_zero_rows_body, out_shardings=list(output_shardings))


@lru_cache(maxsize=1024)
def _jit_permute_rows(output_shardings: tuple[jax.sharding.Sharding, ...]):
    """Compile the slot-permute transform pinned to the live cache layout.

    Args:
        output_shardings: Per-leaf shardings, in the order the leaves are
            passed to the returned function.

    Returns:
        A jitted callable ``(arrays, gather_idx, keep_mask) -> arrays``.
    """
    return jax.jit(_permute_rows_body, out_shardings=list(output_shardings))


@lru_cache(maxsize=128)
def _jit_slot_sidecar_rows(output_shardings, fill_values):
    """Transform auxiliary slot leaves together while preserving AOT shardings."""

    def transform(arrays, gather, keep):
        return [
            jnp.where(keep.reshape(-1, *([1] * (array.ndim - 1))), array[gather], fill)
            for array, fill in zip(arrays, fill_values, strict=True)
        ]

    return jax.jit(transform, out_shardings=list(output_shardings))


_SNAPSHOT_DROP_INDEX = 2**30


def _snapshot_sharding(array: tp.Any, num_slots: int | None = None) -> jax.sharding.Sharding:
    """Sharding for a snapshot store of ``num_slots`` slots: the live leaf's layout.

    The slot axis keeps the live pool's slot-axis sharding when ``num_slots`` divides over it, so each device holds
    only its share of the slots (with ``dp`` ranks a replicated store held every rank's slots on every device). It
    is replicated otherwise, or when ``num_slots`` is not given.
    """
    sharding = array.sharding
    if isinstance(sharding, NamedSharding):
        spec = tuple(sharding.spec)[: array.ndim]
        spec = spec + (None,) * (array.ndim - len(spec))
        slot_axis = spec[0]
        if slot_axis is not None and num_slots is not None:
            names = slot_axis if isinstance(slot_axis, tuple) else (slot_axis,)
            size = 1
            for name in names:
                size *= int(sharding.mesh.shape[name])
            if size <= 1 or int(num_slots) % size != 0:
                slot_axis = None
        else:
            slot_axis = None
        return NamedSharding(sharding.mesh, PartitionSpec(slot_axis, *spec[1:]))
    return sharding


@lru_cache(maxsize=64)
def _jit_zero_rows_unified(
    output_shardings: tuple[jax.sharding.Sharding, ...],
    fill_values: tuple[int, ...],
    donate: bool = False,
):
    """Compile a single fused slot-clear transform covering state and sidecar leaves together."""

    def _body(arrays: tuple[jax.Array, ...], keep_mask: jax.Array) -> tuple[jax.Array, ...]:
        return tuple(
            jnp.where(
                keep_mask.reshape(-1, *([1] * (array.ndim - 1))),
                array,
                jnp.asarray(fill, dtype=array.dtype),
            )
            for array, fill in zip(arrays, fill_values, strict=True)
        )

    return jax.jit(
        _body,
        out_shardings=tuple(output_shardings),
        donate_argnums=(0,) if donate else (),
    )


@lru_cache(maxsize=64)
def _jit_permute_rows_unified(
    output_shardings: tuple[jax.sharding.Sharding, ...],
    fill_values: tuple[int, ...],
    donate: bool = False,
):
    """Compile a single fused slot-permute transform covering state and sidecar leaves together."""

    def _body(
        arrays: tuple[jax.Array, ...],
        gather_idx: jax.Array,
        keep_mask: jax.Array,
    ) -> tuple[jax.Array, ...]:
        return tuple(
            jnp.where(
                keep_mask.reshape(-1, *([1] * (array.ndim - 1))),
                array[gather_idx],
                jnp.asarray(fill, dtype=array.dtype),
            ).astype(array.dtype)
            for array, fill in zip(arrays, fill_values, strict=True)
        )

    return jax.jit(
        _body,
        out_shardings=tuple(output_shardings),
        donate_argnums=(0,) if donate else (),
    )


class _DirectAotRecurrentMaintCaller:
    """Direct PJRT execution fastpath for AOT-compiled recurrent slot-maintenance programs.

    Wraps an AOT-compiled ``(arrays_tuple, *extra_args) -> tuple_of_arrays`` executable
    (``clear_recurrent_slots`` and ``permute_recurrent_slots``), eliminating per-event Python
    ``jax.jit`` PyTree flattening, ``CallSignature`` hashing, and ``shard_arg`` dispatch across
    dozens of recurrent state and sidecar leaves. Falls back transparently to ``compiled(...)``
    on any precondition or argument mismatch.
    """

    __slots__ = (
        "_array_impl_type",
        "_array_slot_info",
        "_array_slots",
        "_bufs",
        "_compiled",
        "_extra_slot_info",
        "_extra_slots",
        "_handlers",
        "_jax_config",
        "_jax_core",
        "_jax_dispatch",
        "_n_arrays",
        "_n_extra",
        "_ok_array_shardings",
        "_ok_extra_shardings",
        "_preserves_in_formats",
        "_reuse_semantics",
        "_shard_args",
        "_xla_executable",
    )

    @classmethod
    def try_wrap(cls, compiled: tp.Any, *, n_arrays: int, n_extra: int) -> tp.Any:
        """Wrap an AOT ``jax.stages.Compiled`` recurrent-maintenance executable when preconditions hold."""
        try:
            from jax._src import config as jax_config
            from jax._src import core as jax_core
            from jax._src import dispatch as jax_dispatch
            from jax._src.interpreters import pxla
            from jax._src.lib import xla_client as xc
        except Exception:
            return compiled

        params = getattr(compiled, "_params", None)
        mesh_exe = getattr(compiled, "_executable", None)
        if params is None or mesh_exe is None or getattr(params, "is_high", False):
            return compiled

        unsafe_call = getattr(mesh_exe, "unsafe_call", None)
        if not isinstance(unsafe_call, pxla.ExecuteReplicated):
            return compiled
        if (
            unsafe_call.ordered_effects
            or unsafe_call.has_unordered_effects
            or unsafe_call.has_host_callbacks
            or unsafe_call.mut is not None
            or unsafe_call.pgle_profiler is not None
        ):
            return compiled

        xla_executable = getattr(unsafe_call, "xla_executable", None)
        in_handler = getattr(unsafe_call, "in_handler", None)
        out_handler = getattr(unsafe_call, "out_handler", None)
        if xla_executable is None or in_handler is None or out_handler is None:
            return compiled

        n_arr = int(n_arrays)
        n_ext = int(n_extra)
        handlers = getattr(out_handler, "handlers", None)
        if handlers is None or len(handlers) != n_arr:
            return compiled

        expected_out_tree = jax.tree_util.tree_structure(tuple([0] * n_arr))
        if getattr(params, "out_tree", None) != expected_out_tree:
            return compiled

        expected_in_tree = jax.tree_util.tree_structure(((tuple([0] * n_arr), *([0] * n_ext)), {}))
        if getattr(params, "in_tree", None) != expected_in_tree:
            return compiled

        kept_var_idx = getattr(unsafe_call, "kept_var_idx", None)
        if kept_var_idx is None:
            return compiled
        kept_sorted = sorted(int(i) for i in kept_var_idx)
        in_avals = getattr(mesh_exe, "in_avals", None)
        in_shardings = getattr(in_handler, "in_shardings", None)
        in_layouts = getattr(in_handler, "in_layouts", None)
        if (
            in_avals is None
            or in_shardings is None
            or in_layouts is None
            or not (len(kept_sorted) == len(in_avals) == len(in_shardings) == len(in_layouts))
        ):
            return compiled

        const_args = list(getattr(params, "const_args", ()))
        n_const = len(const_args)
        arr_end = n_const + n_arr
        ext_end = arr_end + n_ext
        const_slots: list[tuple[int, int]] = []
        array_slots: list[tuple[int, int]] = []
        extra_slots: list[tuple[int, int]] = []
        for pos, raw_idx in enumerate(kept_sorted):
            if raw_idx < n_const:
                const_slots.append((pos, raw_idx))
            elif raw_idx < arr_end:
                array_slots.append((pos, raw_idx - n_const))
            elif raw_idx < ext_end:
                extra_slots.append((pos, raw_idx - arr_end))
            else:
                return compiled

        bufs: list[tp.Any] = [None] * len(kept_sorted)
        reuse_semantics = xc.ArrayCopySemantics.REUSE_INPUT
        if const_slots:
            try:
                sharded_consts = mesh_exe.shard_const_args(const_args)
                c_vals = [sharded_consts[raw_idx] for _, raw_idx in const_slots]
                c_shardings = [in_shardings[pos] for pos, _ in const_slots]
                c_layouts = [in_layouts[pos] for pos, _ in const_slots]
                c_bufs = pxla.shard_args(c_shardings, c_layouts, [reuse_semantics] * len(const_slots), c_vals)
                for (pos, _), c_buf in zip(const_slots, c_bufs, strict=True):
                    bufs[pos] = c_buf
            except Exception:
                return compiled

        out_avals = getattr(mesh_exe, "out_avals", None)
        out_shardings = getattr(out_handler, "out_shardings", None)
        xla_in_layouts = getattr(mesh_exe, "_xla_in_layouts", None)
        xla_out_layouts = getattr(mesh_exe, "_xla_out_layouts", None)
        preserves_in_formats = False
        if (
            len(array_slots) == n_arr
            and out_avals is not None
            and out_shardings is not None
            and len(out_avals) == n_arr
            and len(out_shardings) == n_arr
        ):
            preserves_in_formats = all(
                tuple(out_avals[a_idx].shape) == tuple(in_avals[pos].shape)
                and out_avals[a_idx].dtype == in_avals[pos].dtype
                and out_shardings[a_idx] == in_shardings[pos]
                and (
                    (
                        in_layouts[pos] is None
                        and (
                            xla_in_layouts is None
                            or xla_out_layouts is None
                            or (
                                pos < len(xla_in_layouts)
                                and a_idx < len(xla_out_layouts)
                                and xla_out_layouts[a_idx] == xla_in_layouts[pos]
                            )
                        )
                    )
                    or (
                        in_layouts[pos] is not None
                        and xla_out_layouts is not None
                        and a_idx < len(xla_out_layouts)
                        and xla_out_layouts[a_idx] == in_layouts[pos]
                    )
                )
                for pos, a_idx in array_slots
            )

        in_shapes_t = tuple(tuple(a.shape) for a in in_avals)
        in_dtypes_t = tuple(a.dtype for a in in_avals)
        in_shardings_t = tuple(in_shardings)
        in_layouts_t = tuple(in_layouts)

        self = cls.__new__(cls)
        self._compiled = compiled
        self._xla_executable = xla_executable
        self._handlers = handlers
        self._bufs = bufs
        self._n_arrays = n_arr
        self._n_extra = n_ext
        self._array_slots = tuple(array_slots)
        self._extra_slots = tuple(extra_slots)
        self._array_slot_info = tuple(
            (k, pos, a_idx, in_shapes_t[pos], in_dtypes_t[pos], in_shardings_t[pos], in_layouts_t[pos])
            for k, (pos, a_idx) in enumerate(array_slots)
        )
        self._extra_slot_info = tuple(
            (k, pos, e_idx, in_shapes_t[pos], in_dtypes_t[pos], in_shardings_t[pos], in_layouts_t[pos])
            for k, (pos, e_idx) in enumerate(extra_slots)
        )
        self._ok_array_shardings = [in_shardings_t[pos] for pos, _ in array_slots]
        self._ok_extra_shardings = [in_shardings_t[pos] for pos, _ in extra_slots]
        self._preserves_in_formats = preserves_in_formats
        self._shard_args = pxla.shard_args
        self._reuse_semantics = reuse_semantics
        self._array_impl_type = xc.ArrayImpl
        self._jax_core = jax_core
        self._jax_dispatch = jax_dispatch
        self._jax_config = jax_config
        return self

    def _clear_dynamic_bufs(self) -> None:
        bufs = self._bufs
        for pos, _ in self._array_slots:
            bufs[pos] = None
        for pos, _ in self._extra_slots:
            bufs[pos] = None

    def call_fast(
        self,
        arrays_tuple: tuple[tp.Any, ...],
        extra_tuple: tuple[tp.Any, ...],
    ) -> tuple[tuple[tp.Any, ...], bool]:
        """Execute directly via PJRT, returning ``(outputs_tuple, preserves_in_formats)``."""
        if (
            len(arrays_tuple) != self._n_arrays
            or len(extra_tuple) != self._n_extra
            or not self._jax_core.trace_state_clean()
            or self._jax_dispatch.needs_check_special()
            or self._jax_config.no_execution.value
        ):
            return tuple(self._compiled(arrays_tuple, *extra_tuple)), False

        bufs = self._bufs
        arr_t = self._array_impl_type
        ok_arr_sh = self._ok_array_shardings
        miss_positions: list[int] | None = None
        miss_shardings: list[tp.Any] | None = None
        miss_layouts: list[tp.Any] | None = None
        miss_leaves: list[tp.Any] | None = None
        for k, pos, a_idx, exp_shape, exp_dtype, exp_sharding, exp_layout in self._array_slot_info:
            leaf = arrays_tuple[a_idx]
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != exp_shape
                or leaf.dtype != exp_dtype
            ):
                self._clear_dynamic_bufs()
                return tuple(self._compiled(arrays_tuple, *extra_tuple)), False
            leaf_sh = leaf.sharding
            if leaf_sh is ok_arr_sh[k] or leaf_sh is exp_sharding:
                sharding_ok = True
            elif leaf_sh == exp_sharding:
                ok_arr_sh[k] = leaf_sh
                sharding_ok = True
            else:
                sharding_ok = False
            if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                bufs[pos] = leaf
            elif miss_positions is None:
                miss_positions = [pos]
                miss_shardings = [exp_sharding]
                miss_layouts = [exp_layout]
                miss_leaves = [leaf]
            else:
                miss_positions.append(pos)
                miss_shardings.append(exp_sharding)
                miss_layouts.append(exp_layout)
                miss_leaves.append(leaf)

        ok_ext_sh = self._ok_extra_shardings
        for k, pos, e_idx, exp_shape, exp_dtype, exp_sharding, exp_layout in self._extra_slot_info:
            leaf = extra_tuple[e_idx]
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != exp_shape
                or leaf.dtype != exp_dtype
            ):
                self._clear_dynamic_bufs()
                return tuple(self._compiled(arrays_tuple, *extra_tuple)), False
            leaf_sh = leaf.sharding
            if leaf_sh is ok_ext_sh[k] or leaf_sh is exp_sharding:
                sharding_ok = True
            elif leaf_sh == exp_sharding:
                ok_ext_sh[k] = leaf_sh
                sharding_ok = True
            else:
                sharding_ok = False
            if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                bufs[pos] = leaf
            elif miss_positions is None:
                miss_positions = [pos]
                miss_shardings = [exp_sharding]
                miss_layouts = [exp_layout]
                miss_leaves = [leaf]
            else:
                miss_positions.append(pos)
                miss_shardings.append(exp_sharding)
                miss_layouts.append(exp_layout)
                miss_leaves.append(leaf)

        if miss_positions is not None:
            try:
                resharded = self._shard_args(
                    miss_shardings,
                    miss_layouts,
                    [self._reuse_semantics] * len(miss_positions),
                    miss_leaves,
                )
            except Exception:
                self._clear_dynamic_bufs()
                return tuple(self._compiled(arrays_tuple, *extra_tuple)), False
            for pos, buf in zip(miss_positions, resharded, strict=True):
                bufs[pos] = buf

        try:
            results = self._xla_executable.execute_sharded(bufs)
            out = results.consume_with_handlers(self._handlers)
        finally:
            self._clear_dynamic_bufs()
        return tuple(out), self._preserves_in_formats

    def __call__(self, arrays_tuple: tuple[tp.Any, ...], *extra_args: tp.Any) -> tuple[tp.Any, ...]:
        out, _ = self.call_fast(arrays_tuple, extra_args)
        return out

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._compiled, name)


_RECURRENT_MAINT_FALLBACK_CACHE: OrderedDict[tuple[tp.Any, ...], tp.Any] = OrderedDict()
_MAX_RECURRENT_MAINT_CALLERS = 64


def _get_recurrent_maint_caller(
    owner: tp.Any,
    *,
    op: str,
    arrays: tuple[tp.Any, ...],
    fill_values: tuple[int, ...],
    n_slots: int,
    donate: bool,
    flat_bucket_key: tuple[tp.Any, ...] | None = None,
) -> tuple[tp.Any, bool]:
    """Return a cached ``(_DirectAotRecurrentMaintCaller | compiled_fn, is_direct)`` for ``op``."""
    owner_dict = getattr(owner, "__dict__", None)
    if flat_bucket_key is not None and isinstance(owner_dict, dict):
        fast_cache = owner_dict.get("_recurrent_flat_bucket_callers")
        if fast_cache is not None:
            fast_entry = fast_cache.get(flat_bucket_key)
            if fast_entry is not None and fast_entry[0]._n_arrays == len(arrays):
                return fast_entry

    shardings = tuple(getattr(a, "sharding", None) for a in arrays)
    pool_sharding = _pool_replicated_sharding(arrays[0])
    shapes_dtypes = tuple((tuple(a.shape), jnp.dtype(a.dtype)) for a in arrays)
    if isinstance(owner_dict, dict):
        cache = owner_dict.get("_recurrent_maint_callers")
        if cache is None:
            cache = OrderedDict()
            owner_dict["_recurrent_maint_callers"] = cache
    else:
        cache = _RECURRENT_MAINT_FALLBACK_CACHE

    try:
        cache_key = (op, shapes_dtypes, shardings, fill_values, pool_sharding, int(n_slots), bool(donate))
        cached = cache.get(cache_key)
    except TypeError:
        cached = None
        cache_key = None

    if cached is not None:
        if cache_key is not None:
            cache.move_to_end(cache_key)
        is_direct = isinstance(cached, _DirectAotRecurrentMaintCaller)
        if is_direct and flat_bucket_key is not None and isinstance(owner_dict, dict):
            fast_cache = owner_dict.get("_recurrent_flat_bucket_callers")
            if fast_cache is None:
                fast_cache = {}
                owner_dict["_recurrent_flat_bucket_callers"] = fast_cache
            fast_cache[flat_bucket_key] = (cached, True)
        return cached, is_direct

    jit_fn = (
        _jit_zero_rows_unified(shardings, fill_values, donate=donate)
        if op == "zero"
        else _jit_permute_rows_unified(shardings, fill_values, donate=donate)
    )
    abstract_arrays = tuple(
        jax.ShapeDtypeStruct(shape, dtype, sharding=sh)
        for (shape, dtype), sh in zip(shapes_dtypes, shardings, strict=True)
    )
    keep_struct = jax.ShapeDtypeStruct((int(n_slots),), jnp.bool_, sharding=pool_sharding)
    try:
        if op == "zero":
            compiled = jit_fn.lower(abstract_arrays, keep_struct).compile()
            caller = _DirectAotRecurrentMaintCaller.try_wrap(compiled, n_arrays=len(arrays), n_extra=1)
        else:
            gather_struct = jax.ShapeDtypeStruct((int(n_slots),), jnp.int32, sharding=pool_sharding)
            compiled = jit_fn.lower(abstract_arrays, gather_struct, keep_struct).compile()
            caller = _DirectAotRecurrentMaintCaller.try_wrap(compiled, n_arrays=len(arrays), n_extra=2)
    except Exception:
        return jit_fn, False

    if cache_key is not None:
        cache[cache_key] = caller
        while len(cache) > _MAX_RECURRENT_MAINT_CALLERS:
            cache.popitem(last=False)
    is_direct = isinstance(caller, _DirectAotRecurrentMaintCaller)
    if is_direct and flat_bucket_key is not None and isinstance(owner_dict, dict):
        fast_cache = owner_dict.get("_recurrent_flat_bucket_callers")
        if fast_cache is None:
            fast_cache = {}
            owner_dict["_recurrent_flat_bucket_callers"] = fast_cache
        fast_cache[flat_bucket_key] = (caller, True)
    return caller, is_direct


@dataclasses.dataclass(frozen=True, slots=True)
class _PerSlotFlatLeaf:
    """Flat-KV coordinates for one logical per-slot recurrent state or sidecar leaf."""

    view_idx: int
    field_name: str
    read_loc: tuple[bool, int]
    write_locs: tuple[tuple[bool, int], ...]
    fill_value: int
    n_slots: int
    device_key: tuple[int, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class _RecurrentFlatBucket:
    """One ``(n_slots, device_key)`` group of flat-KV per-slot leaves for fused maintenance."""

    n_slots: int
    device_key: tuple[int, ...]
    read_locs: tuple[tuple[bool, int], ...]
    write_locs: tuple[tuple[tuple[bool, int], ...], ...]
    fill_values: tuple[int, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class _RecurrentFlatSlotPlan:
    """Precomputed flat-KV layout mapping for zero-unflatten recurrent slot and snapshot maintenance."""

    key: tuple[tp.Any, tuple[int, ...], tuple[int, ...]]
    buckets: tuple[_RecurrentFlatBucket, ...]
    snapshot_leaves: tuple[_PerSlotFlatLeaf, ...]


_NO_FLAT_PLAN = object()


def _read_flat_leaf(
    active_leaves: tuple[tp.Any, ...],
    ro_leaves: tuple[tp.Any, ...] | None,
    loc: tuple[bool, int],
) -> tp.Any:
    is_ro, pos = loc
    return ro_leaves[pos] if is_ro else active_leaves[pos]


def _write_flat_leaf(
    active_list: list[tp.Any],
    ro_list: list[tp.Any] | None,
    write_locs: tuple[tuple[bool, int], ...],
    value: tp.Any,
) -> None:
    for is_ro, pos in write_locs:
        if is_ro:
            ro_list[pos] = value
        else:
            active_list[pos] = value


def _collect_unified_per_slot_buckets(
    views,
) -> dict[tuple[int, tuple[int, ...]], list[tuple[int, str, tp.Any, int]]]:
    """Collect all per-slot state and sidecar leaves together, bucketed by ``(n_slots, device_key)``."""
    by_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, str, tp.Any, int]]] = {}
    for idx, _rec, leaves, n_slots in _recurrent_leaf_entries(views):
        for name, arr in leaves:
            if arr is not None:
                by_pool.setdefault((n_slots, _device_key(arr)), []).append((idx, name, arr, 0))
    for key, entries in _recurrent_sidecar_pools(views).items():
        by_pool.setdefault(key, []).extend(entries)
    return by_pool


def _build_recurrent_flat_slot_plan(
    kv_pages_template: tp.Any,
    treedef: tp.Any,
    active_indices: tuple[int, ...],
    readonly_indices: tuple[int, ...],
) -> _RecurrentFlatSlotPlan | None:
    """Map every per-slot recurrent leaf of ``HybridCache`` to flat active/readonly leaf coordinates."""
    if not isinstance(kv_pages_template, HybridCache):
        return None
    views = list(kv_pages_template.views)
    try:
        path_leaves, actual_treedef = jax.tree_util.tree_flatten_with_path(kv_pages_template)
    except Exception:
        return None
    if actual_treedef != treedef:
        return None

    total_leaves = len(path_leaves)
    all_idx_to_loc: list[tuple[bool, int] | None] = [None] * total_leaves
    if readonly_indices:
        if len(active_indices) + len(readonly_indices) != total_leaves:
            return None
        for pos, idx in enumerate(active_indices):
            all_idx_to_loc[idx] = (False, pos)
        for pos, idx in enumerate(readonly_indices):
            all_idx_to_loc[idx] = (True, pos)
    else:
        for idx in range(total_leaves):
            all_idx_to_loc[idx] = (False, idx)

    primary_by_key: dict[tuple[int, str], tuple[tuple[bool, int], tp.Any]] = {}
    mirrors_by_key: dict[tuple[int, str], list[tuple[tuple[bool, int], tp.Any]]] = {}
    for all_idx, (path, leaf) in enumerate(path_leaves):
        loc = all_idx_to_loc[all_idx]
        if loc is None or len(path) < 3 or getattr(path[0], "name", None) != "views":
            continue
        view_idx = getattr(path[1], "idx", None)
        if not isinstance(view_idx, int) or not (0 <= view_idx < len(views)):
            continue
        view = views[view_idx]
        attr2 = getattr(path[2], "name", None)
        if not isinstance(attr2, str):
            continue
        if isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
            if attr2 == "recurrent":
                if len(path) == 4 and isinstance(getattr(path[3], "name", None), str):
                    primary_by_key[(view_idx, path[3].name)] = (loc, leaf)
                elif (
                    len(path) == 5
                    and getattr(path[3], "name", None) == "conv_state"
                    and isinstance(getattr(path[4], "idx", None), int)
                ):
                    primary_by_key[(view_idx, f"conv_state:{path[4].idx}")] = (loc, leaf)
            elif attr2 in ("conv_state", "recurrent_state", "positions"):
                if len(path) == 3:
                    mirrors_by_key.setdefault((view_idx, attr2), []).append((loc, leaf))
                elif len(path) == 4 and attr2 == "conv_state" and isinstance(getattr(path[3], "idx", None), int):
                    mirrors_by_key.setdefault((view_idx, f"conv_state:{path[3].idx}"), []).append((loc, leaf))
        elif isinstance(view, (RecurrentCacheView, KDACacheView)):
            if len(path) == 3:
                primary_by_key[(view_idx, attr2)] = (loc, leaf)
            elif len(path) == 4 and attr2 == "conv_state" and isinstance(getattr(path[3], "idx", None), int):
                primary_by_key[(view_idx, f"conv_state:{path[3].idx}")] = (loc, leaf)

    # Canonical order matching _per_slot_state_leaves (state leaves first, then sidecars).
    ordered_specs: list[tuple[int, str, tp.Any, int]] = []
    for idx, _rec, entry_leaves, _n_slots in _recurrent_leaf_entries(views):
        for name, arr in entry_leaves:
            if arr is not None:
                ordered_specs.append((idx, name, arr, 0))
    for idx, view in enumerate(views):
        rec = view.recurrent if isinstance(view, ParallelHybridCacheView) else view
        if isinstance(rec, KDACacheView):
            if rec.positions is not None:
                ordered_specs.append((idx, "positions", rec.positions, 0))
        elif isinstance(rec, RecurrentCacheView):
            for name, fill in (
                ("positions", 0),
                ("ple_conv_state", 0),
                ("ple_token_context", 0),
                ("ple_segment_context", -1),
            ):
                arr = getattr(rec, name, None)
                if arr is not None:
                    ordered_specs.append((idx, name, arr, fill))

    snapshot_leaves: list[_PerSlotFlatLeaf] = []
    bucket_entries: dict[tuple[int, tuple[int, ...]], list[_PerSlotFlatLeaf]] = {}
    seen_read_locs: set[tuple[bool, int]] = set()
    for view_idx, field_name, arr, fill in ordered_specs:
        prim = primary_by_key.get((view_idx, field_name))
        if prim is None or prim[1] is not arr:
            return None
        read_loc = prim[0]
        if read_loc in seen_read_locs:
            return None
        seen_read_locs.add(read_loc)
        write_locs: list[tuple[bool, int]] = [read_loc]
        for m_loc, m_leaf in mirrors_by_key.get((view_idx, field_name), ()):
            if m_leaf is arr and m_loc not in write_locs:
                write_locs.append(m_loc)
        n_slots = int(arr.shape[0])
        dev_key = _device_key(arr)
        flat_leaf = _PerSlotFlatLeaf(
            view_idx=view_idx,
            field_name=field_name,
            read_loc=read_loc,
            write_locs=tuple(write_locs),
            fill_value=fill,
            n_slots=n_slots,
            device_key=dev_key,
        )
        snapshot_leaves.append(flat_leaf)
        bucket_entries.setdefault((n_slots, dev_key), []).append(flat_leaf)

    buckets = tuple(
        _RecurrentFlatBucket(
            n_slots=n_slots,
            device_key=dev_key,
            read_locs=tuple(item.read_loc for item in items),
            write_locs=tuple(item.write_locs for item in items),
            fill_values=tuple(item.fill_value for item in items),
        )
        for (n_slots, dev_key), items in bucket_entries.items()
    )
    return _RecurrentFlatSlotPlan(
        key=(treedef, active_indices, readonly_indices),
        buckets=buckets,
        snapshot_leaves=tuple(snapshot_leaves),
    )


def _ensure_flat_recurrent_plan(owner: tp.Any) -> _RecurrentFlatSlotPlan | None:
    """Return the cached flat-KV recurrent maintenance plan for ``owner``, promoting flat state if eligible."""
    d = getattr(owner, "__dict__", None)
    if not isinstance(d, dict):
        return None
    flat = d.get("_kv_pages_flat")
    if flat is not None:
        treedef = d.get("_kv_pages_treedef")
        active_indices = d.get("_kv_pages_active_indices", ())
        readonly_indices = d.get("_kv_pages_readonly_indices", ())
        if treedef is None:
            return None
        plan_key = (treedef, active_indices, readonly_indices)
        cached_plan = d.get("_recurrent_flat_slot_plan")
        if cached_plan is _NO_FLAT_PLAN and d.get("_recurrent_flat_slot_plan_key") == plan_key:
            return None
        if isinstance(cached_plan, _RecurrentFlatSlotPlan) and cached_plan.key == plan_key:
            return cached_plan
        # Build once from lazily reconstructed HybridCache; clears no flat state.
        kv_obj = getattr(owner, "kv_pages", None)
        plan = _build_recurrent_flat_slot_plan(kv_obj, treedef, active_indices, readonly_indices)
        d["_recurrent_flat_slot_plan_key"] = plan_key
        d["_recurrent_flat_slot_plan"] = plan if plan is not None else _NO_FLAT_PLAN
        return plan

    kv_obj = d.get("_kv_pages_obj")
    if not isinstance(kv_obj, HybridCache):
        return None
    me = d.get("_model_executor")
    if me is None or not getattr(me, "_flat_kv_args", False):
        return None
    treedef = getattr(me, "_kv_pages_treedef", None)
    if treedef is None:
        return None
    active_indices = getattr(me, "_kv_active_indices", ())
    readonly_indices = getattr(me, "_kv_readonly_indices", ())
    try:
        leaves, actual_treedef = jax.tree_util.tree_flatten(kv_obj)
    except Exception:
        return None
    if actual_treedef != treedef:
        return None
    if readonly_indices:
        active_leaves, ro_leaves = me.split_flat_kv_leaves(leaves)
        # Reconstruct template with promoted readonly leaves so plan device keys match runtime!
        merged: list[tp.Any] = [None] * len(leaves)
        for idx, leaf in zip(active_indices, active_leaves, strict=True):
            merged[idx] = leaf
        for idx, leaf in zip(readonly_indices, ro_leaves, strict=True):
            merged[idx] = leaf
        promoted_obj = jax.tree_util.tree_unflatten(treedef, merged)
    else:
        active_leaves = tuple(leaves)
        ro_leaves = None
        promoted_obj = kv_obj

    plan = _build_recurrent_flat_slot_plan(promoted_obj, treedef, active_indices, readonly_indices)
    if plan is None:
        return None
    d["_kv_pages_obj"] = None
    d["_kv_pages_flat"] = active_leaves
    d["_kv_pages_readonly"] = ro_leaves if readonly_indices else None
    d["_kv_pages_active_indices"] = active_indices
    d["_kv_pages_readonly_indices"] = readonly_indices
    d["_kv_pages_treedef"] = treedef
    d["_kv_pages_flat_source"] = None
    d["_recurrent_flat_slot_plan_key"] = plan.key
    d["_recurrent_flat_slot_plan"] = plan
    return plan


def _apply_recurrent_maint_caller(
    caller: tp.Any,
    is_direct: bool,
    arrays: tuple[tp.Any, ...],
    extra: tuple[tp.Any, ...],
) -> tuple[tuple[tp.Any, ...], bool]:
    """Dispatch a unified recurrent maintenance caller, returning ``(outputs, preserves_in_formats)``."""
    if is_direct:
        return caller.call_fast(arrays, extra)
    return tuple(caller(arrays, *extra)), False


@lru_cache(maxsize=32)
def _jit_snapshot_save(output_shardings: tuple[jax.sharding.Sharding, ...]):
    """``snapshots[slots] = pools[rows]`` for every leaf; padded slots are out of range and dropped."""

    def body(pools, snapshots, rows, slots):
        return [
            snapshot.at[slots].set(pool[rows].astype(snapshot.dtype), mode="drop")
            for pool, snapshot in zip(pools, snapshots, strict=True)
        ]

    return jax.jit(body, out_shardings=list(output_shardings), donate_argnums=(1,))


@lru_cache(maxsize=32)
def _jit_snapshot_restore(output_shardings: tuple[jax.sharding.Sharding, ...], donate: bool = False):
    """``pools[rows] = snapshots[slots]`` for every leaf; padded rows are out of range and dropped."""

    def body(pools, snapshots, rows, slots):
        return [
            pool.at[rows].set(snapshot[slots].astype(pool.dtype), mode="drop")
            for pool, snapshot in zip(pools, snapshots, strict=True)
        ]

    return jax.jit(body, out_shardings=list(output_shardings), donate_argnums=(0,) if donate else ())


def _slot_axis_size(mesh: jax.sharding.Mesh, slot_axis: typing.Any) -> int:
    """Return the product of mesh sizes along ``slot_axis``."""
    names = slot_axis if isinstance(slot_axis, tuple) else (slot_axis,)
    size = 1
    for name in names:
        size *= int(mesh.shape[name])
    return size


def _dp_snapshot_leaf_key(pool_sharding: typing.Any, snap_sharding: typing.Any, n_rows: int, n_slots: int):
    """Return ``(mesh, slot_axis, dp_size, rows_per_rank, slots_per_rank)`` if both leaves are DP-sharded on axis 0."""
    if not isinstance(pool_sharding, NamedSharding) or not isinstance(snap_sharding, NamedSharding):
        return None
    if pool_sharding.mesh != snap_sharding.mesh:
        return None
    if not pool_sharding.spec or not snap_sharding.spec:
        return None
    slot_axis = pool_sharding.spec[0]
    if slot_axis is None or snap_sharding.spec[0] != slot_axis:
        return None
    dp_size = _slot_axis_size(pool_sharding.mesh, slot_axis)
    if dp_size <= 1 or n_rows % dp_size != 0 or n_slots % dp_size != 0:
        return None
    return pool_sharding.mesh, slot_axis, dp_size, n_rows // dp_size, n_slots // dp_size


def _pack_dp_local_snapshot_indices(
    rows: list[int],
    slots: list[int],
    *,
    dp_size: int,
    rows_per_rank: int,
    slots_per_rank: int,
    pad_rows: bool,
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    """Pack rank-local ``(row, slot)`` pairs into ``[dp_size, per_rank_width]`` arrays, or ``None`` if cross-rank."""
    total_rows = dp_size * rows_per_rank
    total_slots = dp_size * slots_per_rank
    per_rank: list[list[tuple[int, int]]] = [[] for _ in range(dp_size)]
    for raw_r, raw_s in zip(rows, slots, strict=True):
        r = int(raw_r)
        s = int(raw_s)
        if not (0 <= r < total_rows and 0 <= s < total_slots):
            return None
        r_rank, r_loc = divmod(r, rows_per_rank)
        s_rank, s_loc = divmod(s, slots_per_rank)
        if r_rank != s_rank:
            return None
        per_rank[r_rank].append((r_loc, s_loc))
    width = max(rows_per_rank, max((len(items) for items in per_rank), default=0))
    rows_np = numpy.full((dp_size, width), _SNAPSHOT_DROP_INDEX if pad_rows else 0, dtype=numpy.int32)
    slots_np = numpy.full((dp_size, width), 0 if pad_rows else _SNAPSHOT_DROP_INDEX, dtype=numpy.int32)
    for rank, items in enumerate(per_rank):
        for idx, (r_loc, s_loc) in enumerate(items):
            rows_np[rank, idx] = r_loc
            slots_np[rank, idx] = s_loc
    return rows_np, slots_np


@lru_cache(maxsize=32)
def _jit_dp_snapshot_save(
    pool_shardings: tuple[NamedSharding, ...],
    snapshot_shardings: tuple[NamedSharding, ...],
    slot_axis: typing.Any,
):
    """Rank-local ``shard_map`` snapshot save; avoids cross-DP all-gather of recurrent state pools."""
    mesh = snapshot_shardings[0].mesh
    pool_specs = [s.spec for s in pool_shardings]
    snap_specs = [s.spec for s in snapshot_shardings]
    idx_spec = PartitionSpec(slot_axis, None)

    def _local_save(pools, snapshots, local_rows, local_slots):
        r_loc = local_rows[0]
        s_loc = local_slots[0]
        return [
            snapshot.at[s_loc].set(pool[r_loc].astype(snapshot.dtype), mode="drop")
            for pool, snapshot in zip(pools, snapshots, strict=True)
        ]

    mapped = jax.shard_map(
        _local_save,
        mesh=mesh,
        in_specs=(pool_specs, snap_specs, idx_spec, idx_spec),
        out_specs=snap_specs,
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=list(snapshot_shardings), donate_argnums=(1,))


@lru_cache(maxsize=32)
def _jit_dp_snapshot_restore(
    pool_shardings: tuple[NamedSharding, ...],
    snapshot_shardings: tuple[NamedSharding, ...],
    slot_axis: typing.Any,
    donate: bool = False,
):
    """Rank-local ``shard_map`` snapshot restore; avoids cross-DP all-gather of the snapshot store."""
    mesh = pool_shardings[0].mesh
    pool_specs = [s.spec for s in pool_shardings]
    snap_specs = [s.spec for s in snapshot_shardings]
    idx_spec = PartitionSpec(slot_axis, None)

    def _local_restore(pools, snapshots, local_rows, local_slots):
        r_loc = local_rows[0]
        s_loc = local_slots[0]
        return [
            pool.at[r_loc].set(snapshot[s_loc].astype(pool.dtype), mode="drop")
            for pool, snapshot in zip(pools, snapshots, strict=True)
        ]

    mapped = jax.shard_map(
        _local_restore,
        mesh=mesh,
        in_specs=(pool_specs, snap_specs, idx_spec, idx_spec),
        out_specs=pool_specs,
        check_vma=False,
    )
    return jax.jit(mapped, out_shardings=list(pool_shardings), donate_argnums=(0,) if donate else ())


@lru_cache(maxsize=32)
def _jit_snapshot_zeros(
    shapes: tuple[tuple[tuple[int, ...], typing.Any], ...], output_shardings: tuple[jax.sharding.Sharding, ...]
):
    """Allocate a zeroed snapshot store, one ``(shape, dtype)`` per leaf, placed with ``output_shardings``."""

    def make():
        return [jnp.zeros(shape, dtype) for shape, dtype in shapes]

    return jax.jit(make, out_shardings=list(output_shardings))


def _snapshot_zeros_key(leaves: list[tuple[int, str, typing.Any]], positions: list[int], num_slots: int):
    """``(shapes, shardings)`` of the snapshot arrays for the ``leaves`` at ``positions`` (one device group)."""
    shapes = tuple(((num_slots, *leaves[i][2].shape[1:]), jnp.dtype(leaves[i][2].dtype)) for i in positions)
    shardings = tuple(_snapshot_sharding(leaves[i][2], num_slots) for i in positions)
    return shapes, shardings


def _per_slot_state_leaves(views) -> list[tuple[int, str, typing.Any]]:
    """Every per-request recurrent leaf (state and sidecars) as ``(view_index, field_name, array)``."""
    leaves: list[tuple[int, str, typing.Any]] = []
    for idx, _rec, entry_leaves, _n_slots in _recurrent_leaf_entries(views):
        leaves.extend((idx, name, array) for name, array in entry_leaves if array is not None)
    for idx, view in enumerate(views):
        rec = view.recurrent if isinstance(view, ParallelHybridCacheView) else view
        if isinstance(rec, KDACacheView):
            names: tuple[str, ...] = ("positions",)
        elif isinstance(rec, RecurrentCacheView):
            names = ("positions", "ple_conv_state", "ple_token_context", "ple_segment_context")
        else:
            continue
        for name in names:
            array = getattr(rec, name, None)
            if array is not None:
                leaves.append((idx, name, array))
    return leaves


def _reassemble_conv_state_updates(rec: typing.Any, updates: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Fold expanded ``conv_state:{i}`` leaf replacements back into a tuple ``conv_state``."""
    existing_conv = getattr(rec, "conv_state", None)
    if not isinstance(existing_conv, tuple):
        return updates
    if not any(name.startswith("conv_state:") for name in updates):
        return updates
    bufs = list(existing_conv)
    resolved: dict[str, typing.Any] = {}
    for name, value in updates.items():
        if name.startswith("conv_state:"):
            bufs[int(name.split(":", 1)[1])] = value
        else:
            resolved[name] = value
    resolved["conv_state"] = tuple(bufs)
    return resolved


def _replace_per_slot_leaves(views: list, updates: dict[int, dict[str, typing.Any]]) -> None:
    """Write per-slot leaf replacements back into ``views``, keeping hybrid-wrapper mirrors in sync."""
    for idx, values in updates.items():
        view = views[idx]
        if isinstance(view, ParallelHybridCacheView):
            resolved = _reassemble_conv_state_updates(view.recurrent, values)
            mirrors = {
                name: resolved[name] for name in ("conv_state", "recurrent_state", "positions") if name in resolved
            }
            views[idx] = view.replace(recurrent=view.recurrent.replace(**resolved), **mirrors)
        else:
            resolved = _reassemble_conv_state_updates(view, values)
            views[idx] = view.replace(**resolved)


def _recurrent_leaf_entries(views):
    """Collect the per-slot state leaves row maintenance must move or zero.

    Returns ``(view_index, inner_view, leaves, n_slots)`` tuples where
    ``leaves`` is an ordered ``(field_name, array)`` sequence:
    ``conv_state``/``recurrent_state`` for a :class:`RecurrentCacheView` (or
    its ParallelHybridCacheView wrapper) and the q/k/v conv windows plus
    ``recurrent_state`` for a :class:`KDACacheView`, which extends
    BaseCacheView directly and owns four per-slot leaves. Order is
    significant: the fused dispatches bucket leaves in exactly this order and
    results are written back positionally.

    Args:
        views: HybridCache view list to scan.

    Returns:
        Collected entries; empty when no view carries per-slot state.
    """
    entries: list[tuple[int, typing.Any, tuple[tuple[str, jax.Array | None], ...], int]] = []
    for idx, view in enumerate(views):
        rec = None
        if isinstance(view, RecurrentCacheView):
            rec = view
        elif isinstance(view, ParallelHybridCacheView) and view.recurrent is not None:
            rec = view.recurrent
        elif isinstance(view, KDACacheView):
            rec = view
        else:
            continue
        if isinstance(rec, KDACacheView):
            leaves: tuple[tuple[str, jax.Array | None], ...] = (
                ("q_conv_state", rec.q_conv_state),
                ("k_conv_state", rec.k_conv_state),
                ("v_conv_state", rec.v_conv_state),
                ("recurrent_state", rec.recurrent_state),
            )
        elif isinstance(rec.conv_state, tuple):
            leaves = (
                *((f"conv_state:{i}", buf) for i, buf in enumerate(rec.conv_state)),
                ("recurrent_state", rec.recurrent_state),
            )
        else:
            leaves = (("conv_state", rec.conv_state), ("recurrent_state", rec.recurrent_state))
        n_slots = None
        for _name, arr in leaves:
            if arr is not None:
                n_slots = int(typing.cast(jax.Array, arr).shape[0])
                break
        if n_slots is None:
            continue
        entries.append((idx, rec, leaves, n_slots))
    return entries


def _sorted_device_ids(sharding: typing.Any) -> tuple[int, ...]:
    devices = getattr(sharding, "device_set", None)
    if not devices:
        return ()
    return tuple(sorted(int(device.id) for device in devices))


@lru_cache(maxsize=1024)
def _sharding_device_key(sharding: jax.sharding.Sharding) -> tuple[int, ...]:
    """:func:`_sorted_device_ids`, memoized per sharding.

    Row maintenance keys every recurrent leaf by its device set on each row-move event (a hybrid model has
    hundreds of such leaves, all sharing a handful of shardings), so rebuilding and sorting the id tuple each time
    was a measurable share of the host time between decode steps.
    """
    return _sorted_device_ids(sharding)


def _device_key(array: typing.Any) -> tuple[int, ...]:
    """Sorted device ids holding ``array``; PP stages own disjoint device sets."""
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        return ()
    try:
        return _sharding_device_key(sharding)
    except TypeError:  # an unhashable sharding: compute it uncached
        return _sorted_device_ids(sharding)


def _group_by_devices(leaves: list[tuple[int, str, typing.Any]]) -> dict[tuple[int, ...], list[int]]:
    """Positions of ``leaves`` grouped by device set, so each jitted copy stays on one PP stage mesh."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for position, (_idx, _name, array) in enumerate(leaves):
        groups.setdefault(_device_key(array), []).append(position)
    return groups


def _bucket_leaf_arrays(entries):
    """Group entry leaves by (pool size, device set), preserving per-entry leaf order.

    One jitted dispatch cannot mix arrays committed to different device sets, which is what
    pipeline-parallel stage meshes produce.
    """
    by_pool: dict[tuple[int, tuple[int, ...]], list[jax.Array]] = {}
    for _idx, _rec, leaves, n_slots in entries:
        for _name, arr in leaves:
            if arr is not None:
                by_pool.setdefault((n_slots, _device_key(arr)), []).append(arr)
    return by_pool


def _write_back_leaf_results(new_views, entries, results_by_pool) -> bool:
    """Rebuild views from transformed leaf pools; True when anything changed."""
    cursors = dict.fromkeys(results_by_pool, 0)
    changed = False
    for idx, rec, leaves, n_slots in entries:
        updates: dict[str, jax.Array] = {}
        for name, arr in leaves:
            if arr is None:
                continue
            key = (n_slots, _device_key(arr))
            results = results_by_pool.get(key)
            if results is None:
                continue
            updates[name] = results[cursors[key]]
            cursors[key] += 1
        if not updates:
            continue
        resolved = _reassemble_conv_state_updates(rec, updates)
        view = new_views[idx]
        if isinstance(view, ParallelHybridCacheView):
            new_views[idx] = view.replace(
                recurrent=rec.replace(**resolved),
                conv_state=resolved.get("conv_state", view.conv_state),
                recurrent_state=resolved.get("recurrent_state", view.recurrent_state),
            )
        else:
            new_views[idx] = rec.replace(**resolved)
        changed = True
    return changed


def _recurrent_sidecar_pools(views) -> dict[tuple[int, tuple[int, ...]], list[tuple[int, str, typing.Any, int]]]:
    """Per-slot sidecar leaves (positions, Qwen PLE continuation) as ``(view index, field, array, fill)``.

    Grouped by (pool size, device set). Paged attention leaves are intentionally
    excluded: their leading dimension indexes physical pages, not recurrent
    request slots. Segment padding uses -1 rather than zero, matching the PLE
    cache initialization contract. KDA views contribute only their
    ``positions`` sidecar here - their state leaves ride the fused zero/permute
    dispatches instead.
    """
    by_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, str, typing.Any, int]]] = {}
    for index, view in enumerate(views):
        rec = view.recurrent if isinstance(view, ParallelHybridCacheView) else view
        if isinstance(rec, KDACacheView):
            if rec.positions is not None:
                by_pool.setdefault((int(rec.positions.shape[0]), _device_key(rec.positions)), []).append(
                    (index, "positions", rec.positions, 0)
                )
            continue
        if not isinstance(rec, RecurrentCacheView):
            continue
        for name, fill in (
            ("positions", 0),
            ("ple_conv_state", 0),
            ("ple_token_context", 0),
            ("ple_segment_context", -1),
        ):
            array = getattr(rec, name, None)
            if array is not None:
                by_pool.setdefault((int(array.shape[0]), _device_key(array)), []).append((index, name, array, fill))
    return by_pool


_POOL_REPLICATED_SHARDING_CACHE: dict[int, tuple[tp.Any, NamedSharding]] = {}


def _pool_replicated_sharding(array: typing.Any) -> jax.sharding.Sharding | None:
    """Return a memoized replicated sharding on ``array``'s mesh/device set for host index/mask vectors."""
    sharding = getattr(array, "sharding", None)
    if isinstance(sharding, NamedSharding):
        mesh = sharding.mesh
        mesh_id = id(mesh)
        cached = _POOL_REPLICATED_SHARDING_CACHE.get(mesh_id)
        if cached is not None and cached[0] is mesh:
            return cached[1]
        repl = replicated_named_sharding(mesh)
        if len(_POOL_REPLICATED_SHARDING_CACHE) >= 32:
            _POOL_REPLICATED_SHARDING_CACHE.clear()
        _POOL_REPLICATED_SHARDING_CACHE[mesh_id] = (mesh, repl)
        return repl
    if isinstance(sharding, jax.sharding.Sharding):
        return sharding
    return None


def _place_recurrent_host_payload(
    values: typing.Any,
    array: typing.Any,
    *,
    host_payloads_replicated: bool | None = None,
) -> typing.Any:
    """Broadcast (when required) and place recurrent slot index/mask arrays onto ``array``'s mesh."""
    sharding = _pool_replicated_sharding(array)
    if host_payload_broadcast_needed(host_payloads_replicated):
        from jax.experimental import multihost_utils

        values = multihost_utils.broadcast_one_to_all(values)
        host_payloads_replicated = True
    if sharding is None:
        return values
    return put_host_payload(values, sharding, host_payloads_replicated=host_payloads_replicated)


def _transform_recurrent_sidecars(views, make_indices, *, host_payloads_replicated: bool | None = None):
    """Apply the native slot mapping to the sidecars of :func:`_recurrent_sidecar_pools`."""
    updates = {}
    for (n_slots, _devices), entries in _recurrent_sidecar_pools(views).items():
        indices = make_indices(n_slots)
        if indices is None:
            continue
        gather, keep = indices
        arrays = [entry[2] for entry in entries]
        transform = _jit_slot_sidecar_rows(
            tuple(array.sharding for array in arrays), tuple(entry[3] for entry in entries)
        )
        gather_dev, keep_dev = _place_recurrent_host_payload(
            (numpy.asarray(gather, numpy.int32), numpy.asarray(keep, bool)),
            arrays[0],
            host_payloads_replicated=host_payloads_replicated,
        )
        result = transform(arrays, gather_dev, keep_dev)
        for (index, name, _array, _fill), value in zip(entries, result, strict=True):
            updates.setdefault(index, {})[name] = value
    for index, values in updates.items():
        view = views[index]
        if isinstance(view, ParallelHybridCacheView):
            # The wrapper's post-init treats existing mirrored positions as
            # overrides, so update that handle with the inner recurrent view.
            mirrors = {"positions": values["positions"]} if "positions" in values else {}
            views[index] = view.replace(recurrent=view.recurrent.replace(**values), **mirrors)
        else:
            views[index] = view.replace(**values)
    return bool(updates)


class ExecutionManager:
    """Compilation and execution manager for fused inference step functions.

    The ExecutionManager pre-compiles and caches fused step functions for multiple
    input configurations, enabling low-latency serving without runtime compilation.
    It uses bucketed compilation (powers of 2) to reduce the number of unique
    variants while maintaining good hardware utilization.

    Architecture:
        The manager splits the model into (graphdef, graphstate, graphother) for
        efficient functional transformations. The graphstate (weights) can be
        updated without recompilation. Compiled functions are retained until
        the cache is explicitly cleared.

    Compilation Strategy:
        Request counts are bucketed into powers of 2 (up to min_input_pad, then
        nearest power of 2 above). Token counts use explicit padding values provided
        during compile(). This produces O(log N * M) compilations for N request
        sizes and M token configurations.

    Attributes:
        model: EasyDeL model instance (EasyDeLBaseModule).
        mesh: JAX sharding mesh for distributed execution across devices.
        kv_pages: Paged KV cache storage (RaggedPagesCache).
        use_aot_forward: If True, use AOT compilation via lower().compile().
            If False, use JIT compilation on first call. Default: True.
        min_input_pad: Minimum request count padding for bucketing. Default: 8.
        max_model_len: Maximum sequence length supported by model.
        max_num_reqs: Maximum concurrent requests.
        max_num_tokens: Maximum tokens per batch (defaults to max_model_len).
        metadata: KV cache config (ragged pages or unified attention).
        graphdef: Model graph definition (static structure).
        graphstate: Model graph state (weights, device-resident).
        graphother: Auxiliary model state (buffers, etc.).
        rng_key: JAX random key for sampling, threaded through steps.

    Private Attributes:
        _batch_preparer: CPU-first batch metadata builder and async transfer helper.
        _model_executor: Model-step executor with compiled-variant cache.
        _sampler_executor: Sampler executor with compiled-variant cache.
        _debug_baselines: Hash baselines for debugging recompilations.
        _empty_sharding: Default sharding (replicated across mesh).

    Example:
        >>> # Initialize manager
        >>> executor = ExecutionManager(
        ...     model=model,
        ...     kv_pages=cache,
        ...     use_aot_forward=True,
        ...     min_input_pad=8,
        ...     max_model_len=8192,
        ...     max_num_reqs=32,
        ... )
        >>>
        >>> # Pre-compile for expected configurations
        >>> executor.compile(
        ...     num_tokens_paddings=[128, 256, 512, 1024, 2048],
        ...     num_reqs_max_model_len=16,
        ...     max_pages_per_req=128,
        ...     max_num_reqs=32,
        ...     metadata=cache.metadata,
        ... )
        >>>
        >>> # Execute steps during serving
        >>> results = executor.execute(
        ...     num_tokens=512,
        ...     device_state=state,
        ...     scheduled_full=scheduled,
        ...     req_num_tokens_full=req_tokens,
        ...     active_mask_full=active,
        ...     input_ids_buf=input_buf,
        ...     position_ids_buf=pos_buf,
        ...     padded_num_reqs=16,
        ... )
    """

    def __init__(
        self,
        model: EasyDeLBaseModule,
        use_aot_forward: bool = True,
        min_input_pad: int = 8,
        max_model_len: int = 2**13,
        max_num_reqs: int = 16,
        max_num_tokens: int | None = None,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig | None = None,
        verbose: bool = False,
        mpmd_scheduler: MpMdSchedulers | None = None,
        pipeline_plan: PipelineInferencePlan | None = None,
        pp_microbatch_count: int | str | None = "auto",
        pp_microbatch_size: int | str | None = "auto",
        full_hidden_state_max_tokens: int = 0,
        return_hidden_states: bool = True,
        speculative_recurrent_state_tokens: int = 0,
        speculative_trace_tokens: int = 0,
        debug_mode: bool | None = None,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
        host_payloads_replicated: bool = False,
        request_seeds: tp.Mapping[int, int] | None = None,
        recurrent_slots_pooled: bool = False,
        recurrent_slot_group_size: int = 1,
    ):
        """Initialize the executor manager.

        Args:
            model: The EasyDeL model instance.
            use_aot_forward: Whether to use Ahead-of-Time (AOT) compilation for model
                execution. When True (default), functions are pre-compiled for better
                performance. When False, uses Just-In-Time (JIT) compilation with
                the graph definition passed as a static argument.
            min_input_pad: Minimum padding for inputs.
            max_model_len: Maximum model sequence length.
            max_num_reqs: Maximum number of requests.
            max_num_tokens: Maximum number of tokens for batching.
            metadata: Paged KV-cache config (ragged pages or unified attention).
            pp_microbatch_count: Expert PP decode wavefront policy. ``"auto"``
                keeps the built-in split, ``None`` or ``0`` disables
                microbatch wavefront execution, and a positive integer pins
                max microbatches per active window.
            pp_microbatch_size: Expert PP decode wavefront policy. ``"auto"``
                keeps the built-in split, ``None`` or ``0`` disables
                microbatch wavefront execution, and a positive integer pins
                rows per microbatch.
            full_hidden_state_max_tokens: Model-step buckets at or below this
                token count carry every hidden row. Used by runner-native
                speculative verification; standard decoding keeps compact
                sampled-row outputs.
            speculative_recurrent_state_tokens: Number of per-request recurrent
                candidate rows to allocate for speculative decode. Zero keeps
                the standard cache shape.
            speculative_trace_tokens: Verify-window width for which per-slot
                caches keep projection traces (replay-free speculative rollback
                of compressed-window caches). Zero allocates none.
            debug_mode: When true, every ``execute`` hashes the model/sampler inputs and diffs them against the
                compile-time baselines (recompilation diagnostics). ``None`` uses the module default ``DEBUG_MODE``.
            cache_group_configs: Independent pool configurations in runtime group order. Empty retains the
                single-table API. Supply these before compilation so warmup and runtime have identical PyTrees.
            layer_to_cache_group: Static model-layer to group-index mapping; required with grouped configs.
            host_payloads_replicated: Whether this manager's coordinator already replicates host payloads.
                Independent managers retain their own synchronization policy. Update this property between steps
                if the coordinator is initialized after the manager.
            request_seeds: Live mapping of global sequence-buffer rows to request seeds. Retained without copying
                so row moves and removals are visible to the sampler.
            recurrent_slots_pooled: Requests own stable pooled recurrent-state slots (recurrent layers that declare the
                eSurge slot contract, where rows can leave their window-local index), shipped with every step as
                ``cache_metadata.recurrent_state_indices``. Compressed-window caches are always pooled.
            recurrent_slot_group_size: Recurrent slots per request, ``W`` (``1 + K_max`` for speculative verify,
                else 1). The recurrent pools hold ``max_num_reqs * W`` slots.
        """
        if metadata is None:
            raise ValueError("ExecutionManager requires a paged cache config `metadata`.")

        _attn_mech = model.config.get_text_config().attn_mechanism
        _cache_ver = metadata.version
        _max_tok = max_num_tokens if max_num_tokens is not None else max_model_len
        logger.info(f"initializing eSurge-ExecutionManager {_attn_mech} (cache={_cache_ver}, max_tokens={_max_tok})")
        self.model = model
        self.mesh = model.mesh
        self.host_payloads_replicated = host_payloads_replicated

        self.use_aot_forward = use_aot_forward
        self.full_hidden_state_max_tokens = max(0, int(full_hidden_state_max_tokens))
        self.return_hidden_states = bool(return_hidden_states)
        self.mpmd_scheduler = mpmd_scheduler
        self.pipeline_plan = pipeline_plan
        self.pp_microbatch_count = pp_microbatch_count
        self.pp_microbatch_size = pp_microbatch_size
        self.speculative_recurrent_state_tokens = max(0, int(speculative_recurrent_state_tokens))
        self.recurrent_slot_group_size = max(1, int(recurrent_slot_group_size))
        # The [2, max_num_reqs] step payload carries the candidate-row commit (GDN candidate rows) or, with slot groups
        # of W > 1 slots, the tokens covered by every row's slot g (row 0; see _recurrent_slot_bases).
        self.enable_spec_recurrent_commit_metadata = (
            self.speculative_recurrent_state_tokens > 0 or self.recurrent_slot_group_size > 1
        )
        self._recurrent_base_cpu = numpy.zeros((2, int(max_num_reqs)), dtype=numpy.int32)
        self._recurrent_base_by_slot = numpy.zeros((int(max_num_reqs) * self.recurrent_slot_group_size,), numpy.int64)
        self._pending_recurrent_base_deltas: dict[int, tuple[jax.Array, int]] = {}
        self.speculative_trace_tokens = max(0, int(speculative_trace_tokens))
        # Requests with pooled state slots (compressed-window caches, recurrent layers that declare the slot contract)
        # receive the per-row physical state-slot ids in the batch metadata every step.
        self._slot_indexed_state = bool(recurrent_slots_pooled) or (
            getattr(model, "esurge_cache_family", None) == "compressed_window"
        )
        self.min_input_pad = min_input_pad
        self.max_model_len = max_model_len
        self.max_num_reqs = max_num_reqs
        if (
            bool(verbose)
            and self.pipeline_plan is not None
            and self.pipeline_plan.is_enabled
            and int(self.max_num_reqs) < int(self.pipeline_plan.mpmd_dim) * int(self.min_input_pad)
        ):
            logger.warning(
                "Forced PP inference is underfilled for decode wavefronts: pp=%d min_input_pad=%d "
                "requires at least %d active rows to fill the pipeline without shrinking buckets, "
                "but max_num_seqs=%d. Keeping PP enabled as requested; single-request/token latency "
                "will mostly measure serialized one-stage-per-chip execution.",
                int(self.pipeline_plan.mpmd_dim),
                int(self.min_input_pad),
                int(self.pipeline_plan.mpmd_dim) * int(self.min_input_pad),
                int(self.max_num_reqs),
            )
        self.max_num_tokens = max_num_tokens if max_num_tokens is not None else max_model_len
        self.metadata = metadata
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        self._validate_cache_group_mapping()
        self._metadata_version = metadata.version
        self._use_slot_mapping = metadata.version == "v2"
        self._use_request_distribution = not self._use_slot_mapping

        text_config = model.config.get_text_config()
        kv_quant_cfg = text_config.kv_cache_quantization_config
        _is_turboquant = isinstance(kv_quant_cfg, TurboQuantConfig)
        quantizer = model._quant_class(quantization_config=None if _is_turboquant else kv_quant_cfg)
        self._cache_quantizer = quantizer
        self._cache_masking_details = getattr(text_config, "get_mask_details", lambda: None)()

        # Prefer HybridCache (per-operation cache views) as the universal container.
        # Keep paged-cache parameters consistent with the scheduler config.
        self.kv_pages = self._init_operations_cache_with_retry(
            quantizer=self._cache_quantizer,
            masking_details=self._cache_masking_details,
        )

        self.graphdef, self.graphstate, self.graphother = model.split_module()
        self._last_graphdef_id: int | None = id(self.graphdef) if self.graphdef is not None else None
        self._compiled_graphstate_shardings = (
            spx.extract_sharding_structure(self.graphstate, mesh=self.mesh)
            if self.graphstate is not None and self.mesh is not None
            else None
        )
        self._compiled_graphother_shardings = (
            spx.extract_sharding_structure(self.graphother, mesh=self.mesh)
            if self.graphother is not None and self.mesh is not None
            else None
        )

        self.log_it = logger.info if verbose else logger.debug
        self._verbose = verbose

        self._empty_sharding = replicated_named_sharding(model.mesh)
        self._input_sharding = self._empty_sharding
        # Greedy-fastpath dispatch caches: in steady decode the valid mask
        # and total-token scalar are identical step over step, so the
        # host->device transfers they'd otherwise enqueue are pure waste.
        self._greedy_mask_cache: dict[bytes, jax.Array] = {}
        self._greedy_total_tokens_cache: dict[int, jax.Array] = {}
        self.last_hidden_layout: tp.Literal["tokens", "requests"] | None = None
        if int(getattr(metadata, "data_parallel_size", 1) or 1) > 1:
            resolver = getattr(metadata, "runtime_sharding_resolver", None) or text_config.runtime_sharding_resolver
            dp_jax_mesh = getattr(model.mesh, "jax_mesh", model.mesh)
            self._input_sharding = NamedSharding(
                dp_jax_mesh,
                PartitionSpec(resolve_attention_data_parallel_axis(resolver)),
            )

        self._sampler_sharding = self._empty_sharding
        self.rng_key = jax.device_put(jax.random.PRNGKey(0), self._sampler_sharding)

        self._debug_baselines = {}
        self._debug_mode = DEBUG_MODE if debug_mode is None else bool(debug_mode)

        is_spmd_mesh = self.model.mesh is not None and not bool(getattr(self.model.mesh, "is_mpmd", False))
        has_v2_cache = getattr(self.metadata, "version", "v3") == "v2" or any(
            getattr(cfg, "version", "v3") == "v2" for cfg in self.cache_group_configs
        )
        self._pack_step_i32 = is_spmd_mesh and not has_v2_cache
        self._pack_v2_step_i32 = is_spmd_mesh and has_v2_cache
        self._verified_variants_cache: set[tuple[int, int, int, bool, bool]] = set()
        self._batch_preparer = BatchMetadataPreparer(
            metadata=self.metadata,
            empty_sharding=self._empty_sharding,
            max_num_tokens=self.max_num_tokens,
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            min_input_pad=self.min_input_pad,
            enable_spec_recurrent_commit=self.enable_spec_recurrent_commit_metadata,
            input_sharding=self._input_sharding,
            slot_indexed_state=self._slot_indexed_state,
            recurrent_slot_group_size=self.recurrent_slot_group_size,
            cache_group_configs=self.cache_group_configs,
            layer_to_cache_group=self.layer_to_cache_group,
            host_payloads_replicated=self.host_payloads_replicated,
            pack_step_i32=self._pack_step_i32,
            pack_v2_step_i32=self._pack_v2_step_i32,
        )
        self._model_executor = ModelStepExecutor(
            model=self.model,
            mesh=self.mesh,
            metadata=self.metadata,
            kv_pages_template=self.kv_pages,
            graphstate_template=self.graphstate,
            graphother_template=self.graphother,
            max_num_reqs=self.max_num_reqs,
            graphdef=self.graphdef,
            empty_sharding=self._empty_sharding,
            use_aot_forward=self.use_aot_forward,
            mpmd_scheduler=self.mpmd_scheduler,
            pipeline_plan=self.pipeline_plan,
            full_hidden_state_max_tokens=self.full_hidden_state_max_tokens,
            return_hidden_states=self.return_hidden_states,
            enable_spec_recurrent_commit=self.enable_spec_recurrent_commit_metadata,
            input_sharding=self._input_sharding,
            slot_indexed_state=self._slot_indexed_state,
            recurrent_slot_group_size=self.recurrent_slot_group_size,
            cache_group_configs=self.cache_group_configs,
            layer_to_cache_group=self.layer_to_cache_group,
            pack_step_i32=self._pack_step_i32,
            max_num_tokens=self.max_num_tokens,
            pack_v2_step_i32=self._pack_v2_step_i32,
        )
        self._sampler_vocab_size = resolve_serving_vocab_size(self.model)
        # The sampler's [rows, vocab] logits arrive replicated on every device; split its rows over the whole mesh so
        # each device samples only its own rows (SPMD meshes only: an MPMD final stage keeps the replicated sampler).
        sampler_row_sharding = None
        if self.model.mesh is not None and not bool(getattr(self.model.mesh, "is_mpmd", False)):
            sampler_jax_mesh = getattr(self.model.mesh, "jax_mesh", self.model.mesh)
            if sampler_jax_mesh is not None and getattr(sampler_jax_mesh, "axis_names", None):
                sampler_row_sharding = NamedSharding(sampler_jax_mesh, PartitionSpec(tuple(sampler_jax_mesh.axis_names)))
        sampler_logits_sharding = (
            self._sampler_sharding
            if self._model_executor is None or self._model_executor._uses_mpmd_mesh()
            else self._model_executor._resolve_spmd_logits_sharding()[0]
        )
        self._sampler_executor = SamplerExecutor(
            model=self.model,
            max_model_len=self.max_model_len,
            empty_sharding=self._sampler_sharding,
            use_aot_forward=self.use_aot_forward,
            row_sharding=sampler_row_sharding,
            logits_sharding=sampler_logits_sharding,
        )
        self._sampler_min_input_pad = 1
        # Sampler runtime (phase 11.1): CPU scratch buffers, penalty-count state,
        # rebuild/scatter jits, compaction, and the sample_tokens wrapper live on
        # SamplerRuntime. ExecutionManager keeps thin delegators plus read-only
        # back-reference properties (below) for names read inline in execute().
        self.sampler_runtime = SamplerRuntime(
            sampler_executor=self._sampler_executor,
            vocab_size=self._sampler_vocab_size,
            max_num_reqs=self.max_num_reqs,
            min_input_pad=self._sampler_min_input_pad,
            sampler_sharding=self._sampler_sharding,
            empty_sharding=self._empty_sharding,
            host_payloads_replicated=self.host_payloads_replicated,
            request_seeds=request_seeds,
        )
        self._req_num_tokens_placeholder = jnp.zeros(
            (self.max_num_reqs,),
            dtype=jnp.int32,
            out_sharding=self._empty_sharding,
        )
        self._model_num_tokens_paddings: list[int] = []
        # PP decode microbatching (phase 11.2): wavefront scratch/caches and the
        # try-execute path live on PipelineMicrobatchExecutor; only built when
        # the pipeline plan is enabled.
        self._pp_microbatch: PipelineMicrobatchExecutor | None = None
        if self.pipeline_plan is not None and self.pipeline_plan.is_enabled:
            self._pp_microbatch = PipelineMicrobatchExecutor(self)

    @property
    def host_payloads_replicated(self) -> bool:
        """Whether this manager's coordinator guarantees identical host payloads (``False`` until set)."""
        return getattr(self, "_host_payloads_replicated", False)

    @host_payloads_replicated.setter
    def host_payloads_replicated(self, enabled: bool) -> None:
        """Update preparation and sampling policy together, between scheduler steps.

        Existing grouped and asynchronous preparers inherit the change through
        the batch preparer's policy setter. No other manager is affected.
        """
        self._host_payloads_replicated = bool(enabled)
        preparer = getattr(self, "_batch_preparer", None)
        if preparer is not None:
            preparer.host_payloads_replicated = self._host_payloads_replicated
        sampler = getattr(self, "sampler_runtime", None)
        if sampler is not None:
            sampler.host_payloads_replicated = self._host_payloads_replicated

    @property
    def kv_pages(self) -> HybridCache | RaggedPagesCache | UnifiedAttentionCache | None:
        """Live KV cache container, lazily reconstructed from flat SPMD leaves on demand."""
        obj = self.__dict__.get("_kv_pages_obj")
        if obj is not None:
            return obj
        flat = self.__dict__.get("_kv_pages_flat")
        treedef = self.__dict__.get("_kv_pages_treedef")
        if flat is not None and treedef is not None:
            readonly = self.__dict__.get("_kv_pages_readonly")
            ro_indices = self.__dict__.get("_kv_pages_readonly_indices")
            active_indices = self.__dict__.get("_kv_pages_active_indices")
            if readonly is not None and ro_indices and active_indices is not None:
                merged: list[typing.Any] = [None] * (len(active_indices) + len(ro_indices))
                for idx, leaf in zip(active_indices, flat, strict=True):
                    merged[idx] = leaf
                for idx, leaf in zip(ro_indices, readonly, strict=True):
                    merged[idx] = leaf
                obj = jax.tree_util.tree_unflatten(treedef, merged)
            else:
                obj = jax.tree_util.tree_unflatten(treedef, flat)
            self._kv_pages_obj = obj
            return obj
        return None

    @kv_pages.setter
    def kv_pages(self, value: HybridCache | RaggedPagesCache | UnifiedAttentionCache | None) -> None:
        self._kv_pages_obj = value
        self._kv_pages_flat = None
        self._kv_pages_readonly = None
        self._kv_pages_active_indices = ()
        self._kv_pages_readonly_indices = ()
        self._kv_pages_treedef = None
        self._kv_pages_flat_source = None
        self._recurrent_flat_slot_plan = None
        self._recurrent_flat_slot_plan_key = None
        self._recurrent_flat_bucket_callers = None

    def _init_operations_cache_with_retry(self, *, quantizer: tp.Any, masking_details: tp.Any) -> tp.Any:
        """Allocate the model's operations cache, shrinking pages on PP HBM-OOM.

        Wraps :meth:`EasyDeLBaseModule.init_operations_cache` with a bounded
        retry loop that only fires when (a) the active pipeline plan is
        enabled and (b) the failure looks like an XLA OOM
        (``RESOURCE_EXHAUSTED`` / ``RuntimeBufferAllocationFailure``). On
        each retry the page count carried on ``self.metadata`` is multiplied
        by 0.78 (subject to ``num_pages >= 1``) and the allocation is tried
        again. Non-PP allocations (and non-OOM exceptions) re-raise after
        the first attempt because their page count is already validated by
        :class:`PipelineInferencePlan`.

        Args:
            quantizer: KV-cache quantizer instance built from the model's
                ``kv_cache_quantization_config`` (``None`` for unquantized).
            masking_details: Optional mask metadata returned by the model's
                ``get_mask_details``; passed through to
                :meth:`init_operations_cache`.

        Returns:
            The freshly-allocated KV pages cache returned by
            :meth:`init_operations_cache`.

        Raises:
            Whatever the underlying allocation raises on the final attempt
            (or immediately for non-OOM / non-PP failures).
            RuntimeError: If the retry loop terminates without success or
                a raise (defensive - should never happen).
        """

        def _allocate() -> tp.Any:
            """Single attempt at building the operations cache via the model API."""
            # Every request owns a group of ``recurrent_slot_group_size`` recurrent-state slots.
            cache_batch_size = int(self.max_num_reqs) * int(getattr(self, "recurrent_slot_group_size", 1) or 1)
            if self.speculative_recurrent_state_tokens > 0:
                cache_batch_size += cache_batch_size * int(self.speculative_recurrent_state_tokens)
            extra: dict[str, tp.Any] = {}
            if self.speculative_trace_tokens > 0:
                extra["spec_trace_len"] = int(self.speculative_trace_tokens)
            return self.model.init_operations_cache(
                **extra,
                batch_size=cache_batch_size,
                max_length=int(self.max_model_len),
                page_size=int(getattr(self.metadata, "page_size", 128)),
                hbm_utilization=float(getattr(self.metadata, "hbm_utilization", 0.9)),
                dtype=getattr(self.metadata, "kvdtype", None),
                quantizer=quantizer,
                masking_details=masking_details,
                ragged_config=self.metadata if isinstance(self.metadata, RaggedPagesCacheConfig) else None,
                unified_config=self.metadata if isinstance(self.metadata, UnifiedAttentionCacheConfig) else None,
                pipeline_plan=self.pipeline_plan,
            )

        initial_pages = metadata_num_pages(self.metadata)
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        max_attempts = 10 if getattr(self.pipeline_plan, "is_enabled", False) else 1
        for attempt in range(max_attempts):
            try:
                cache = _allocate()
                model_executor = getattr(self, "_model_executor", None)
                if model_executor is not None and hasattr(model_executor, "refresh_kv_pages_template"):
                    model_executor.refresh_kv_pages_template(cache)
                if metadata_num_pages(self.metadata) != initial_pages:
                    preparer = getattr(self, "_batch_preparer", None)
                    if preparer is not None and hasattr(preparer, "invalidate_page_table_cache"):
                        preparer.invalidate_page_table_cache()
                    if model_executor is not None:
                        pipeline_runtime = getattr(model_executor, "pipeline_runtime", None)
                        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
                            pipeline_runtime.clear_prepare_cache()
                        carry_cache = getattr(model_executor, "_pipeline_kv_carry_map_cache", None)
                        if carry_cache is not None:
                            carry_cache.clear()
                return cache
            except Exception as exc:
                msg = str(exc)
                oom = "RESOURCE_EXHAUSTED" in msg or "RuntimeBufferAllocationFailure" in msg
                current_pages = metadata_num_pages(self.metadata)
                if not oom or current_pages is None or attempt + 1 >= max_attempts:
                    raise
                next_pages = max(1, int(current_pages * 0.78))
                if dp_size > 1:
                    next_pages = max(dp_size, (next_pages // dp_size) * dp_size)
                if next_pages >= current_pages:
                    raise
                logger.warning(
                    "PP cache allocation failed with num_pages=%s; retrying with num_pages=%s (%s/%s).",
                    current_pages,
                    next_pages,
                    attempt + 1,
                    max_attempts,
                )
                set_metadata_num_pages(self.metadata, next_pages)
                preparer = getattr(self, "_batch_preparer", None)
                if preparer is not None and getattr(preparer, "metadata", None) is not None:
                    if preparer.metadata is not self.metadata:
                        set_metadata_num_pages(preparer.metadata, next_pages)
                model_executor = getattr(self, "_model_executor", None)
                if model_executor is not None and getattr(model_executor, "metadata", None) is not None:
                    if model_executor.metadata is not self.metadata:
                        set_metadata_num_pages(model_executor.metadata, next_pages)

        raise RuntimeError("unreachable: cache allocation retry loop exhausted")

    def clear_cache(self) -> None:
        """Clear all cached compiled functions.

        Removes all cached compiled model and sampler functions, forcing
        recompilation on subsequent calls. Also clears debug hash baselines.

        Note:
            This is called automatically at the start of compile() when using
            AOT mode. May be called manually when model weights change
            significantly or when freeing memory is needed.
        """
        self._model_executor.clear_cache()
        self._sampler_executor.clear_cache()
        self._debug_baselines.clear()
        verified_cache = getattr(self, "_verified_variants_cache", None)
        if verified_cache is not None:
            verified_cache.clear()
        if self._pp_microbatch is not None:
            self._pp_microbatch.clear_cache()

    @property
    def main_hidden_enabled(self) -> bool:
        """Whether model steps include the auxiliary DSpark main-hidden rows."""
        return bool(self._model_executor.main_hidden_enabled)

    def set_main_hidden_enabled(self, enabled: bool = True) -> None:
        """Configure DSpark main-hidden output before compiling model steps.

        Args:
            enabled: Whether model steps also return the backbone's main hidden rows.

        Raises:
            RuntimeError: If changing the output layout after model compilation.
        """
        enabled = bool(enabled)
        if enabled == self._model_executor.main_hidden_enabled:
            return
        if self._model_executor.cache_keys():
            raise RuntimeError("Configure main-hidden output before compiling model steps")
        self._model_executor.main_hidden_enabled = enabled

    def project_hidden_rows(self, hidden_rows: jax.Array) -> jax.Array:
        """Project hidden rows through the LM head, compiling a missing row bucket.

        Uses the executor's live runtime graph arguments, including packed SPMD
        arguments and stage-local MPMD state. Callers pass only the LM-head hidden
        channels, not any auxiliary main-hidden channels returned for a drafter.

        Args:
            hidden_rows: Hidden states shaped ``[num_rows, hidden_dim]``.

        Returns:
            Vocabulary logits shaped ``[num_rows, vocab_size]``.

        Raises:
            RuntimeError: If model state has been released.
            ValueError: If the input is not a matrix.
        """
        if self.model is None or self.graphstate is None or self.graphother is None:
            raise RuntimeError("Restore model state with update_graphs before projecting hidden rows")
        if hidden_rows.ndim != 2:
            raise ValueError("hidden_rows must have shape [num_rows, hidden_dim]")
        num_rows = int(hidden_rows.shape[0])
        try:
            lm_head_fn = self._model_executor.get_lm_head(padded_num_reqs=num_rows)
        except KeyError:
            # LM-head compilation consumes only graph state and hidden rows; it
            # does not need a dummy KV cache, token buffer or batch metadata.
            self._model_executor.compile_lm_head(
                padded_num_reqs=num_rows,
                graphdef=self.graphdef,
                graphstate=self.graphstate,
                graphother=self.graphother,
                inputs=None,
                hidden_dim=int(hidden_rows.shape[1]),
                dtype=hidden_rows.dtype,
            )
            lm_head_fn = self._model_executor.get_lm_head(padded_num_reqs=num_rows)
        graphstate_arg, graphother_arg = self._model_executor.runtime_graph_args()
        return lm_head_fn(graphstate_arg, graphother_arg, hidden_rows)

    def destroy_kv_cache(self) -> None:
        """Drop live KV cache pages, recurrent snapshots, bases, device caches, and cached PP prepare plans."""
        self.kv_pages = None
        self.drop_recurrent_snapshots()
        self.last_batch_metadata = None
        self.last_spec_window_delta = None
        preparer = getattr(self, "_batch_preparer", None)
        if preparer is not None:
            if hasattr(preparer, "clear_device_caches"):
                preparer.clear_device_caches()
            elif hasattr(preparer, "invalidate_page_table_cache"):
                preparer.invalidate_page_table_cache()
        sampler_runtime = getattr(self, "sampler_runtime", None)
        if sampler_runtime is not None and hasattr(sampler_runtime, "release_device_buffers"):
            sampler_runtime.release_device_buffers()
        greedy_mask_cache = getattr(self, "_greedy_mask_cache", None)
        if isinstance(greedy_mask_cache, dict):
            greedy_mask_cache.clear()
        else:
            self._greedy_mask_cache = {}
        greedy_cache = getattr(self, "_greedy_total_tokens_cache", None)
        if greedy_cache is not None:
            greedy_cache.clear()
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is not None:
            if hasattr(model_executor, "refresh_kv_pages_template"):
                model_executor.refresh_kv_pages_template(None)
            carry_cache = getattr(model_executor, "_pipeline_kv_carry_map_cache", None)
            if carry_cache is not None:
                carry_cache.clear()
            pipeline_runtime = getattr(model_executor, "pipeline_runtime", None)
            if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
                pipeline_runtime.clear_prepare_cache()

    def release_model_state(self, *, clear_compiled_cache: bool = False) -> None:
        """Drop live model and runtime graph references from both executors.

        The runner must ensure requests are idle before calling this method.
        Restore state with :meth:`update_graphs` before executing again. Compiled
        executables and their extracted weight shardings are retained by default
        for reuse so a subsequent :meth:`update_graphs` can reshard restored
        weights back onto the compiled layout.

        Args:
            clear_compiled_cache: Whether to also discard compiled variants.
        """
        mesh = getattr(self, "mesh", None)
        if clear_compiled_cache:
            self.clear_cache()
            self._compiled_graphstate_shardings = None
            self._compiled_graphother_shardings = None
            self._last_graphdef_id = None
            clear_templates = getattr(self._model_executor, "clear_pipeline_templates", None)
            if callable(clear_templates):
                clear_templates()
        else:
            if self.graphstate is not None and mesh is not None:
                self._compiled_graphstate_shardings = spx.extract_sharding_structure(self.graphstate, mesh=mesh)
            if self.graphother is not None and mesh is not None:
                self._compiled_graphother_shardings = spx.extract_sharding_structure(self.graphother, mesh=mesh)
            if self.graphdef is not None:
                self._last_graphdef_id = id(self.graphdef)

        self.drop_recurrent_snapshots()
        self.last_batch_metadata = None
        self.last_spec_window_delta = None
        preparer = getattr(self, "_batch_preparer", None)
        if preparer is not None:
            if hasattr(preparer, "clear_device_caches"):
                preparer.clear_device_caches()
            elif hasattr(preparer, "invalidate_page_table_cache"):
                preparer.invalidate_page_table_cache()
        sampler_runtime = getattr(self, "sampler_runtime", None)
        if sampler_runtime is not None and hasattr(sampler_runtime, "release_device_buffers"):
            sampler_runtime.release_device_buffers()
        greedy_mask_cache = getattr(self, "_greedy_mask_cache", None)
        if isinstance(greedy_mask_cache, dict):
            greedy_mask_cache.clear()
        else:
            self._greedy_mask_cache = {}
        greedy_cache = getattr(self, "_greedy_total_tokens_cache", None)
        if greedy_cache is not None:
            greedy_cache.clear()
        self.model = None
        self.graphdef = None
        self.graphstate = None
        self.graphother = None
        self._model_executor.model = None
        self._model_executor.graphdef = None
        self._model_executor.clear_runtime_graph_args()
        pipeline_runtime = getattr(self._model_executor, "pipeline_runtime", None)
        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
            pipeline_runtime.clear_prepare_cache()
        self._sampler_executor.model = None

    def invalidate_sampler_penalty_state(
        self,
        token_ids_cpu: numpy.ndarray | None = None,
        seq_lens_cpu: numpy.ndarray | None = None,
    ) -> None:
        """Delegate to :meth:`SamplerRuntime.invalidate_sampler_penalty_state`.

        Kept as an ExecutionManager entrypoint because the runner calls it on
        every SequenceBuffer row reordering (swap_rows / condense / layout
        version change).
        """
        self.sampler_runtime.invalidate_sampler_penalty_state(token_ids_cpu, seq_lens_cpu)

    def overwrite_sampler_penalty_rows(self, rows) -> None:
        """Delegate to :meth:`SamplerRuntime.overwrite_sampler_penalty_rows`.

        Args:
            rows: ``(global_row, token_ids, counts)`` per sequence-buffer row to overwrite.
        """
        self.sampler_runtime.overwrite_sampler_penalty_rows(rows)

    def _prepare_compact_sampler_window(self, **kwargs) -> tuple[int, int, int]:
        """Delegate to :meth:`SamplerRuntime._prepare_compact_sampler_window`."""
        return self.sampler_runtime._prepare_compact_sampler_window(**kwargs)

    # CPU-window helpers moved to executors/sampler_executor.py (phase 11.1);
    # kept as staticmethod aliases for the call sites below and external users.
    _cpu_vector_size = staticmethod(_cpu_vector_size)
    _padded_cpu_window = staticmethod(_padded_cpu_window)

    # SamplerRuntime back-references (phase 11.1)
    # execute() and the PP microbatch path read the sampler scratch inline at
    # many sites. The numpy buffers are mutated in place by the runtime and
    # never rebound, so read-only property views preserve behavior exactly.
    # `_sampler_token_counts` is the only rebound leaf and gets a setter; the
    # single-writer rule (scheduler thread only) is unchanged.

    @property
    def _sampler_gather_positions_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_gather_positions_cpu

    @property
    def _sampler_sampling_seeds_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_sampling_seeds_cpu

    @property
    def _sampler_scatter_positions_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_scatter_positions_cpu

    @property
    def _sampler_window_row_indices_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_window_row_indices_cpu

    @property
    def _sampler_scheduled_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_scheduled_cpu

    @property
    def _sampler_seq_lens_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_seq_lens_cpu

    @property
    def _sampler_active_mask_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_active_mask_cpu

    @property
    def _sampler_temperature_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_temperature_cpu

    @property
    def _sampler_top_p_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_top_p_cpu

    @property
    def _sampler_top_k_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_top_k_cpu

    @property
    def _sampler_min_p_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_min_p_cpu

    @property
    def _sampler_frequency_penalties_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_frequency_penalties_cpu

    @property
    def _sampler_presence_penalties_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_presence_penalties_cpu

    @property
    def _sampler_repetition_penalties_cpu(self) -> numpy.ndarray:
        return self.sampler_runtime._sampler_repetition_penalties_cpu

    @property
    def _sampler_prefix_cpu_by_reqs(self) -> dict[int, numpy.ndarray]:
        return self.sampler_runtime._sampler_prefix_cpu_by_reqs

    @property
    def _sampler_zero_token_counts(self) -> jax.Array:
        if hasattr(self.sampler_runtime, "_get_zero_token_counts"):
            return self.sampler_runtime._get_zero_token_counts()
        return self.sampler_runtime._sampler_zero_token_counts

    @property
    def _sampler_token_counts(self) -> jax.Array | None:
        return self.sampler_runtime._sampler_token_counts

    @_sampler_token_counts.setter
    def _sampler_token_counts(self, value: jax.Array | None) -> None:
        self.sampler_runtime._sampler_token_counts = value

    def _pipeline_model_logits_bucket(
        self,
        *,
        padded_num_reqs: int,
        sampler_padded_num_reqs: int,
    ) -> int:
        """Return the fused PP model-step request bucket for compact logits.

        Sampler compaction can use tiny request buckets because top-k/top-p only
        needs rows that can emit a token. The fused PP model step belongs to the
        model request-bucket family, so it must still honor ``min_input_pad``.
        Without this floor, a one-row sampler window can select dead fused PP
        model variants such as ``8 tokens / 1 req`` even when the runner was
        configured with ``min_input_pad=4``.
        """
        padded_num_reqs = int(padded_num_reqs)
        sampler_padded_num_reqs = int(sampler_padded_num_reqs)
        if padded_num_reqs <= 0:
            return 0
        min_model_bucket = min(max(1, int(self.min_input_pad)), padded_num_reqs)
        return min(max(sampler_padded_num_reqs, min_model_bucket), padded_num_reqs)

    def _should_use_fused_pipeline_model_step(self, *, num_tokens: int, padded_num_reqs: int) -> bool:
        """Return whether a bucket should use the fused PP model-step executable.

        The fused PP path is a decode-latency optimization: it keeps the
        pipeline-parallel backbone, sampled hidden-row gather, and final-stage
        LM head in one SpectraX plan. It is only a good fit for decode-shaped
        windows where the token bucket is no wider than the request bucket
        (usually one new token per active request). Prefill-shaped windows such
        as ``16 tokens / 4 reqs`` carry multiple prompt tokens per request; those
        should use the split true-PP backbone plus the final-stage LM-head
        executable to avoid compiling a large fused prefill+projection graph.
        """
        if not self.model.mesh.is_mpmd:
            return False
        if not self._model_executor.supports_pipeline_model_step:
            return False
        return int(num_tokens) <= int(padded_num_reqs)

    @staticmethod
    def _is_decode_only_window(
        *,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        padded_num_reqs: int,
    ) -> bool:
        """Return whether every active scheduled row is a one-token decode row.

        Padding can make a prompt chunk look like a decode bucket: one request
        with four scheduled prompt tokens is represented as ``4 tokens / 4
        padded requests``. The resident PP runtime is only valid for the true
        decode case, where every active scheduled row contributes exactly one
        token. This predicate looks at the unpadded scheduler payload rather
        than the compile bucket. It also selects the SPMD single-token program
        (:func:`~easydel.infra.sharding.single_token_rows`), so every row the
        batch builder packs (each row up to the last live one, live or not)
        must schedule at most one token.
        """
        padded_num_reqs = int(padded_num_reqs)
        sched_arr = (
            scheduled_full_cpu
            if type(scheduled_full_cpu) is numpy.ndarray
            and scheduled_full_cpu.ndim == 1
            and scheduled_full_cpu.dtype == numpy.int32
            else numpy.asarray(scheduled_full_cpu, dtype=numpy.int32).reshape(-1)
        )
        active_arr = (
            active_mask_full_cpu
            if type(active_mask_full_cpu) is numpy.ndarray
            and active_mask_full_cpu.ndim == 1
            and active_mask_full_cpu.dtype == numpy.bool_
            else numpy.asarray(active_mask_full_cpu, dtype=numpy.bool_).reshape(-1)
        )
        if sched_arr.shape[0] >= padded_num_reqs and active_arr.shape[0] >= padded_num_reqs:
            if padded_num_reqs <= 0:
                return False
            scheduled_window = sched_arr[:padded_num_reqs]
            active_window = active_arr[:padded_num_reqs]
            if active_arr.shape[0] > padded_num_reqs and bool(active_arr[padded_num_reqs:].any()):
                return False
            sched_max = int(scheduled_window.max())
            if sched_max <= 0:
                return False
            if sched_max == 1:
                if bool(active_window.all()):
                    return True
                return bool((active_window & (scheduled_window == 1)).any())
            active_live = active_window & (scheduled_window > 0)
            if not bool(active_live.any()):
                return False
            if not bool(numpy.all(scheduled_window[active_live] == 1)):
                return False
            live_indices = numpy.flatnonzero(active_window)
            if live_indices.size == 0:
                return False
            return bool(numpy.all(scheduled_window[: int(live_indices[-1]) + 1] <= 1))
        scheduled_window = ExecutionManager._padded_cpu_window(
            scheduled_full_cpu,
            padded_num_reqs=padded_num_reqs,
            dtype=numpy.int32,
            fill_value=0,
        )
        active_window = ExecutionManager._padded_cpu_window(
            active_mask_full_cpu,
            padded_num_reqs=padded_num_reqs,
            dtype=numpy.bool_,
            fill_value=False,
        )
        active_scheduled = scheduled_window[active_window & (scheduled_window > 0)]
        if not (active_scheduled.size > 0 and numpy.all(active_scheduled == 1)):
            return False
        # The batch builder packs the scheduled tokens of every row up to the last live one and zeroes the rest.
        last_live = int(numpy.flatnonzero(active_arr)[-1])
        if last_live >= padded_num_reqs:
            return False
        return bool(numpy.all(scheduled_window[: last_live + 1] <= 1))

    @staticmethod
    def _window_emits_token(
        *,
        scheduled_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,
        req_num_tokens_full_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        padded_num_reqs: int,
    ) -> bool:
        """Return whether this scheduler window can produce a sampled token.

        Chunked prefill schedules prompt tokens before a request reaches its
        prompt target length. Intermediate chunks only need the backbone/cache
        update; projecting vocabulary logits and sampling them is wasted work.
        This mirrors the sampler's device-side validity condition:
        ``num_computed + scheduled >= req_num_tokens``.
        """
        pnr = int(padded_num_reqs)
        scheduled_window = ExecutionManager._padded_cpu_window(
            scheduled_full_cpu,
            padded_num_reqs=pnr,
            dtype=numpy.int32,
            fill_value=0,
        )
        active_window = ExecutionManager._padded_cpu_window(
            active_mask_full_cpu,
            padded_num_reqs=pnr,
            dtype=numpy.bool_,
            fill_value=False,
        )
        available_count = min(
            pnr,
            ExecutionManager._cpu_vector_size(scheduled_full_cpu),
            ExecutionManager._cpu_vector_size(active_mask_full_cpu),
            ExecutionManager._cpu_vector_size(req_num_tokens_full_cpu),
            ExecutionManager._cpu_vector_size(num_computed_tokens_cpu),
        )
        if available_count < pnr:
            active_window[available_count:] = False
        active_scheduled = active_window & (scheduled_window > 0)
        if not bool(numpy.any(active_scheduled)):
            return False
        seq_lens_now = (
            ExecutionManager._padded_cpu_window(
                num_computed_tokens_cpu,
                padded_num_reqs=pnr,
                dtype=numpy.int32,
                fill_value=0,
            )
            + scheduled_window
        )
        target_lens = ExecutionManager._padded_cpu_window(
            req_num_tokens_full_cpu,
            padded_num_reqs=pnr,
            dtype=numpy.int32,
            fill_value=numpy.iinfo(numpy.int32).max,
        )
        return bool(numpy.any(seq_lens_now[active_scheduled] >= target_lens[active_scheduled]))

    def has_compiled_variants(self) -> bool:
        """Check whether both model and sampler executors have compiled variants.

        Returns:
            True if both the model executor and the sampler executor have at
            least one cached compiled function, False otherwise.
        """
        return bool(self._model_executor.cache_keys()) and bool(self._sampler_executor.cache_keys())

    def _has_backbone_variant(self, num_tokens: int, *, use_pipeline_runtime: bool = True) -> bool:
        """Compatibility wrapper for checking a compiled backbone bucket."""
        return bool(
            self._model_executor.has_backbone(
                int(num_tokens),
                use_pipeline_runtime=bool(use_pipeline_runtime),
            )
        )

    def update_graphs(
        self,
        model: EasyDeLBaseModule | None = None,
        *,
        graphdef=None,
        graphstate=None,
        graphother=None,
    ) -> None:
        """Update the graph components (weights) used by the fused executor.

        Args:
            model: Optional EasyDeL module to source new graph parts from. When
                provided, graphdef/graphstate/graphother are pulled from this
                model unless explicitly overridden via the keyword arguments.
            graphdef: Optional graph definition replacement.
            graphstate: Optional graph state replacement (typically the weights).
            graphother: Optional auxiliary graph data replacement.

        Raises:
            ValueError: If neither a model nor explicit graph components are
                provided.
        """
        if model is not None:
            self.model = model
            self._model_executor.model = model
            self._sampler_executor.model = model
            if graphdef is None or graphstate is None or graphother is None:
                new_graphdef, new_graphstate, new_graphother = model.split_module()
                graphdef = new_graphdef if graphdef is None else graphdef
                graphstate = new_graphstate if graphstate is None else graphstate
                graphother = new_graphother if graphother is None else graphother

        if graphdef is None and graphstate is None and graphother is None:
            raise ValueError("No graph components supplied for update")

        prev_graphdef = self.graphdef
        prev_graphdef_id = getattr(self, "_last_graphdef_id", None)
        if graphdef is not None:
            self.graphdef = graphdef
            self._model_executor.graphdef = graphdef

        graphdef_changed = False
        if self.graphdef is not None:
            if prev_graphdef is not None:
                graphdef_changed = self.graphdef is not prev_graphdef
            elif prev_graphdef_id is not None:
                graphdef_changed = id(self.graphdef) != prev_graphdef_id
            self._last_graphdef_id = id(self.graphdef)

        def _same_structure(left, right) -> bool:
            return jax.tree_util.tree_structure(left, is_leaf=lambda x: x is None) == jax.tree_util.tree_structure(
                right, is_leaf=lambda x: x is None
            )

        if graphstate is not None:
            saved_shardings = getattr(self, "_compiled_graphstate_shardings", None)
            if self.graphstate is not None and _same_structure(self.graphstate, graphstate):
                shardings = spx.extract_sharding_structure(self.graphstate, mesh=self.mesh)
            elif saved_shardings is not None and _same_structure(saved_shardings, graphstate):
                shardings = saved_shardings
            else:
                shardings = spx.extract_sharding_structure(graphstate, mesh=self.mesh)
            self.graphstate = jax.tree_util.tree_map(
                lambda x, s: jax.device_put(x, s) if hasattr(x, "dtype") else x,
                graphstate,
                shardings,
            )
            self._compiled_graphstate_shardings = shardings

        if graphother is not None:
            saved_shardings = getattr(self, "_compiled_graphother_shardings", None)
            if self.graphother is not None and _same_structure(self.graphother, graphother):
                shardings = spx.extract_sharding_structure(self.graphother, mesh=self.mesh)
            elif saved_shardings is not None and _same_structure(saved_shardings, graphother):
                shardings = saved_shardings
            else:
                shardings = spx.extract_sharding_structure(graphother, mesh=self.mesh)
            self.graphother = jax.tree_util.tree_map(
                lambda x, s: jax.device_put(x, s) if hasattr(x, "dtype") else x,
                graphother,
                shardings,
            )
            self._compiled_graphother_shardings = shardings

        refresh_templates = getattr(self._model_executor, "refresh_graph_templates", None)
        if callable(refresh_templates) and (self.graphstate is not None or self.graphother is not None):
            refresh_templates(self.graphstate, self.graphother)

        on_graphs_updated = getattr(self._model_executor, "on_graphs_updated", None)
        if callable(on_graphs_updated):
            on_graphs_updated(graphdef_changed=graphdef_changed)

        if (
            self.mesh.is_mpmd
            and self.graphdef is not None
            and self.graphstate is not None
            and self.graphother is not None
        ):
            self._model_executor.refresh_lm_head_state(
                graphdef=self.graphdef,
                graphstate=self.graphstate,
                graphother=self.graphother,
            )
        if self.graphstate is not None and self.graphother is not None:
            self._model_executor.set_runtime_graph_args(self.graphstate, self.graphother)

        self.drop_recurrent_snapshots()
        self.last_batch_metadata = None
        self.last_spec_window_delta = None
        self._debug_baselines.clear()

    def _validate_cache_group_mapping(self) -> None:
        """Reject ambiguous static layouts before compiling any group-dependent PyTree."""
        configs = self.cache_group_configs
        mapping = self.layer_to_cache_group
        if bool(configs) != bool(mapping):
            raise ValueError("cache_group_configs and layer_to_cache_group must be supplied together")
        if any(not isinstance(index, int) or index < 0 or index >= len(configs) for index in mapping):
            raise ValueError("layer_to_cache_group contains an invalid cache group index")
        for config in configs:
            if int(getattr(config, "data_parallel_size", 1)) != int(getattr(self.metadata, "data_parallel_size", 1)):
                raise ValueError("Every cache group must use the model batch's data-parallel layout")
            if min(int(config.get_max_num_seqs()), self.max_num_reqs) != min(
                int(self.metadata.get_max_num_seqs()), self.max_num_reqs
            ):
                raise ValueError("Every cache group must use the same request-row capacity")

    def prepare_batch_metadata(
        self,
        *,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
        **kwargs,
    ):
        """Prepare the model batch and complete independent pool payloads.

        The legacy preparer still owns token/sampler packing. Each group uses its
        own preparer and configuration for tables, v2 slot writes, rank-major DP,
        local positions and lengths, including normal multi-host payload broadcasts.
        A changed window identity creates a fresh staging/cache instance even when
        allocator versions and row counts happen to match. Only one instance per
        group is retained, so packed-window churn cannot grow an unbounded cache.

        Args:
            cache_group_inputs: All pool inputs in static config order. Each table
                and optional cache-local computed vector is already in the same
                compact window-row order as the other host vectors in ``kwargs``.
            **kwargs: Existing BatchMetadataPreparer.prepare_batch_metadata arguments.

        Returns:
            The legacy five-element preparation result, with complete grouped
            RaggedPagesMetadata leaves and a static layer mapping on BatchMetadata.

        Raises:
            ValueError: If a configured group is absent or table/progress rows differ.
        """
        configs = getattr(self, "cache_group_configs", ())
        if len(cache_group_inputs) != len(configs):
            raise ValueError("cache_group_inputs must contain one payload per configured cache group")
        row_count = int(kwargs["token_ids_cpu"].shape[0])
        for group in cache_group_inputs:
            if group.page_table_cpu.ndim != 2 or group.page_table_cpu.shape[0] != row_count:
                raise ValueError("Every group page table must align with the compact token window rows")
            if group.window_identity is not None and len(group.window_identity) != row_count:
                raise ValueError("Cache group window identity must identify every compact token window row")
            if group.num_computed_tokens_cpu is not None and group.num_computed_tokens_cpu.shape != (row_count,):
                raise ValueError("Cache group computed progress must align with the compact token window rows")

        return self._batch_preparer.prepare_batch_metadata(
            **({"cache_group_inputs": cache_group_inputs} if configs else {}), **kwargs
        )

    def execute(
        self,
        num_tokens: int,
        scheduled_full_cpu: numpy.ndarray,  # CPU array
        req_num_tokens_full_cpu: numpy.ndarray,
        active_mask_full_cpu: numpy.ndarray,  # CPU array
        window_row_indices_cpu: numpy.ndarray,
        input_ids_buf: jax.Array,
        position_ids_buf: jax.Array,
        padded_num_reqs: int,
        token_ids_cpu: numpy.ndarray,
        num_computed_tokens_cpu: numpy.ndarray,
        temperature_cpu: numpy.ndarray,
        top_p_cpu: numpy.ndarray,
        top_k_cpu: numpy.ndarray,
        min_p_cpu: numpy.ndarray,
        frequency_penalties_cpu: numpy.ndarray,
        presence_penalties_cpu: numpy.ndarray,
        repetition_penalties_cpu: numpy.ndarray,
        page_table_cpu: numpy.ndarray,
        sampling_constraints: SamplingConstraints | None = None,
        recurrent_slot_indices_cpu: numpy.ndarray | None = None,
        page_table_version: int | None = None,
        spec_recurrent_commit_cpu: numpy.ndarray | None = None,
        # VLM prefill helpers (optional)
        mrope_position_ids_cpu: numpy.ndarray | None = None,
        prefill_embeds_cpu: numpy.ndarray | None = None,
        prefill_embeds_mask_cpu: numpy.ndarray | None = None,
        # DeepStack-style visual injection (optional)
        visual_pos_masks_cpu: numpy.ndarray | None = None,
        deepstack_visual_embeds_cpu: list[numpy.ndarray] | None = None,
        # Vision-language model data (optional)
        pixel_values: numpy.ndarray | None = None,
        image_grid_thw: numpy.ndarray | None = None,
        pixel_values_videos: numpy.ndarray | None = None,
        video_grid_thw: numpy.ndarray | None = None,
        device_token_handoff: DeviceInputTokenHandoff | None = None,
        wait_for_outputs: bool = True,
        return_valid_mask: bool = True,
        model_side_inputs_cpu: dict[str, numpy.ndarray] | None = None,
        cache_group_inputs: tuple[CacheGroupInputs, ...] = (),
        spec_window_handoff: DeviceSpecWindowHandoff | None = None,
        no_penalties_hint: bool | None = None,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        dict[str, float | int],
    ]:
        """Execute a single fused inference step.

        Runs a pre-compiled function that combines input preparation, model
        forward pass, and token sampling in a single device dispatch.

        Args:
            num_tokens: Total tokens to process across all requests in this step.
                Must match a value from num_tokens_paddings used during compile().
            scheduled_full: Number of tokens scheduled per request [max_num_reqs].
                Determines how many tokens from each request enter this step.
            req_num_tokens_full_cpu: Target token count per request [max_num_reqs].
                Packed into sampler metadata to determine when requests have
                generated enough tokens without an extra per-step device_put.
            active_mask_full: Boolean mask for active requests [max_num_reqs].
                Inactive requests are skipped during processing.
            window_row_indices_cpu: Per-row global request indices for the
                current window. Used to map compact sampler rows back to the
                full-table layout.
            recurrent_slot_indices_cpu: Optional physical recurrent-state slots
                aligned with compact window rows. Rank-major DP uses this to
                keep GDN/Mamba state independent of movable sampler rows.
            input_ids_buf: Contiguous token ID buffer [max_num_tokens]. Flattened
                across requests for efficient batch processing.
            position_ids_buf: Contiguous position ID buffer [max_num_tokens].
                Parallel to input_ids_buf with position indices.
            padded_num_reqs: Bucketed request count for compilation lookup. Must
                be a power of 2 (or min_input_pad) matching a compiled variant.
            token_ids_cpu: Host-side ``[max_num_reqs, max_model_len]`` token id
                buffer used to fill the packed input slice.
            num_computed_tokens_cpu: Tokens already prefilled per request.
            temperature_cpu: Per-request sampling temperatures.
            top_p_cpu: Per-request top-p sampling values.
            top_k_cpu: Per-request top-k sampling values.
            min_p_cpu: Per-request min-p sampling thresholds.
            frequency_penalties_cpu: Per-request frequency penalty values.
            presence_penalties_cpu: Per-request presence penalty values.
            repetition_penalties_cpu: Per-request repetition penalty values.
            page_table_cpu: Host-side KV-cache page-table block ids.
            sampling_constraints: The window rows' sparse logit bias, allow-lists and banned next tokens, or
                ``None``. They reach the sampler only, never the compiled model step.
            page_table_version: Optional monotonic version for page-table cache
                reuse; bump on allocator/swap/condense changes.
            spec_recurrent_commit_cpu: Optional speculative recurrent commit
                metadata (active mask + real prefix length per request).
            mrope_position_ids_cpu: Optional ``[3, num_tokens]`` mRoPE positions.
            prefill_embeds_cpu: Optional prefill embedding overrides for VLMs.
            prefill_embeds_mask_cpu: Optional mask selecting prefill rows.
            visual_pos_masks_cpu: Optional visual position masks for DeepStack.
            deepstack_visual_embeds_cpu: Optional DeepStack visual embeddings.
            pixel_values: Optional raw image pixel values for VLMs.
            image_grid_thw: Optional image grid shape ``(T, H, W)``.
            pixel_values_videos: Optional raw video pixel values for VLMs.
            video_grid_thw: Optional video grid shape ``(T, H, W)``.
            device_token_handoff: Optional device-resident sampled-token handoff
                from the previous PP step (avoids host token materialization).
            spec_window_handoff: Optional previous verify step's device results; the step's optimistic verify
                windows are rewritten from them on the device (see
                ``BatchMetadataPreparer.apply_spec_window_handoff``), and the per-row correction is left in
                ``last_spec_window_delta``.
            wait_for_outputs: If ``True``, block on the device-side output
                arrays before returning so the timing metrics reflect full
                completion; otherwise the returned arrays may still be running.
            model_side_inputs_cpu: Optional model-declared per-token side inputs ``{name: [num_tokens, ...]}``
                (models declaring ``esurge_side_input_specs``).
            cache_group_inputs: Complete per-pool tables, independent versions, window identities and optional
                cache-local progress, in the static ``cache_group_configs`` order. Empty preserves the legacy API.

        Returns:
            Tuple of 7 elements:
                - out_tokens_full: Generated tokens [max_num_reqs], -1 for invalid.
                - valid_mask_full: Boolean mask for valid generations [max_num_reqs].
                - input_ids_buf: Updated input buffer (may contain new tokens).
                - position_ids_buf: Updated position buffer.
                - hidden_states: Last layer hidden states [num_tokens, hidden_dim].
                - logits: Output logits [padded_num_reqs, vocab_size], or ``None``
                  for prefill-only steps that do not sample.
                - metrics: Execution timing + bucket info.

        Raises:
            KeyError: If no compiled function exists for (num_tokens, padded_num_reqs).
                This indicates the configuration wasn't included in compile() call.

        Note:
            The KV cache (self.kv_pages) and random key (self.rng_key) are updated
            in-place on self after dispatch. When ``wait_for_outputs`` is False,
            the returned arrays may still be executing on device and the timing
            metrics reflect host dispatch time rather than full completion time.

        Example:
            >>> results = executor.execute(
            ...     num_tokens=256,
            ...     device_state=state,
            ...     scheduled_full=jnp.array([4, 8, 2, ...]),
            ...     req_num_tokens_full=jnp.array([512, 256, 128, ...]),
            ...     active_mask_full=jnp.array([True, True, False, ...]),
            ...     input_ids_buf=input_buf,
            ...     position_ids_buf=pos_buf,
            ...     padded_num_reqs=16,
            ... )
            >>> new_state, tokens, valid, *rest = results
        """
        if cache_group_inputs or getattr(self, "cache_group_configs", ()):
            if len(cache_group_inputs) != len(self.cache_group_configs):
                raise ValueError("cache_group_inputs must contain one payload per configured cache group")
            if self._pp_microbatch is not None and not getattr(self._pp_microbatch, "supports_cache_groups", False):
                raise NotImplementedError(
                    "The PP microbatch executor must window every cache group before grouped execution"
                )
        if self._verbose and num_tokens > 0:
            logger.info(
                "[esurge-prof-exec] enter tok=%d reqs=%d wait=%s",
                int(num_tokens),
                int(padded_num_reqs),
                bool(wait_for_outputs),
            )
        microbatch_result = None
        recurrent_group_size = int(getattr(self, "recurrent_slot_group_size", 1) or 1)
        recurrent_fed_mask: numpy.ndarray | None = None
        if recurrent_group_size > 1 and recurrent_slot_indices_cpu is not None:
            skip_host_read_mask: numpy.ndarray | None = None
            if spec_window_handoff is not None and not isinstance(spec_window_handoff.sources, jax.Array):
                sources_host = numpy.asarray(spec_window_handoff.sources, dtype=numpy.int32)
                n_rows = min(
                    int(self._recurrent_base_cpu.shape[1]),
                    len(scheduled_full_cpu),
                    len(num_computed_tokens_cpu),
                    len(recurrent_slot_indices_cpu),
                )
                recurrent_fed_mask = numpy.zeros((n_rows,), dtype=bool)
                src_len = min(n_rows, int(sources_host.shape[1])) if sources_host.ndim == 2 else 0
                if src_len > 0:
                    recurrent_fed_mask[:src_len] = sources_host[0, :src_len] >= 0
                if spec_window_handoff.rewrite_recurrent_base:
                    skip_host_read_mask = recurrent_fed_mask
            spec_recurrent_commit_cpu = self._recurrent_slot_bases(
                scheduled_full_cpu,
                num_computed_tokens_cpu,
                recurrent_slot_indices_cpu,
                skip_host_read_mask=skip_host_read_mask,
            )
        # The wavefront path builds per-microbatch metadata without model side inputs, physical recurrent-state slots
        # or speculative recurrent commits; a step that needs any of them must take the full-window path instead.
        # The runner supplies recurrent_slot_indices_cpu for every model, including ordinary attention models.
        # BatchMetadataPreparer consumes those indices only for slot-indexed state or SPMD DP, so gate on those
        # capabilities rather than the presence of the always-allocated bookkeeping array.
        # Identity-layout hybrid/recurrent caches also cannot run PP decode microbatching because each chunk packs
        # into scratch rows [0..m-1] while carrying kv_pages, overwriting earlier chunks' recurrent slots.
        # Steps carrying spec_window_handoff, sampling constraints, or requiring full hidden states (drafter) also
        # stay on the full-window path.
        if self._pp_microbatch is not None:
            has_recurrent_views = isinstance(self.kv_pages, HybridCache) and bool(
                _recurrent_leaf_entries(self.kv_pages.views)
            )
            microbatch_unsupported = (
                bool(model_side_inputs_cpu)
                or self._slot_indexed_state
                or has_recurrent_views
                or self._batch_preparer._uses_spmd_dp()
                or spec_recurrent_commit_cpu is not None
                or spec_window_handoff is not None
                or int(getattr(self._model_executor, "full_hidden_state_max_tokens", 0) or 0) > 0
                or sampling_constraints is not None
            )
            if not microbatch_unsupported:
                microbatch_result = self._pp_microbatch.try_execute(
                    num_tokens=num_tokens,
                    scheduled_full_cpu=scheduled_full_cpu,
                    active_mask_full_cpu=active_mask_full_cpu,
                    window_row_indices_cpu=window_row_indices_cpu,
                    input_ids_buf=input_ids_buf,
                    position_ids_buf=position_ids_buf,
                    padded_num_reqs=padded_num_reqs,
                    req_num_tokens_full_cpu=req_num_tokens_full_cpu,
                    token_ids_cpu=token_ids_cpu,
                    num_computed_tokens_cpu=num_computed_tokens_cpu,
                    temperature_cpu=temperature_cpu,
                    top_p_cpu=top_p_cpu,
                    top_k_cpu=top_k_cpu,
                    min_p_cpu=min_p_cpu,
                    frequency_penalties_cpu=frequency_penalties_cpu,
                    presence_penalties_cpu=presence_penalties_cpu,
                    repetition_penalties_cpu=repetition_penalties_cpu,
                    page_table_cpu=page_table_cpu,
                    mrope_position_ids_cpu=mrope_position_ids_cpu,
                    prefill_embeds_cpu=prefill_embeds_cpu,
                    prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
                    visual_pos_masks_cpu=visual_pos_masks_cpu,
                    deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    device_token_handoff=device_token_handoff,
                    wait_for_outputs=wait_for_outputs,
                    **({"cache_group_inputs": cache_group_inputs} if cache_group_inputs else {}),
                )
        if microbatch_result is not None:
            self.last_spec_window_delta = None
            if self._verbose and num_tokens > 0:
                logger.info("[esurge-prof-exec] microbatch path returned tok=%d", int(num_tokens))
            return microbatch_result

        start_prep = time.time()
        prep_phase_start = start_prep
        (
            batch_metadata,
            input_ids_buf,
            position_ids_buf,
            scheduled_full,
            active_mask_full,
        ) = self.prepare_batch_metadata(
            cache_group_inputs=cache_group_inputs,
            num_tokens_static=num_tokens,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            input_ids_buf=input_ids_buf,
            position_ids_buf=position_ids_buf,
            token_ids_cpu=token_ids_cpu,
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            temperature_cpu=temperature_cpu,
            top_p_cpu=top_p_cpu,
            top_k_cpu=top_k_cpu,
            min_p_cpu=min_p_cpu,
            frequency_penalties_cpu=frequency_penalties_cpu,
            presence_penalties_cpu=presence_penalties_cpu,
            repetition_penalties_cpu=repetition_penalties_cpu,
            page_table_cpu=page_table_cpu,
            page_table_version=page_table_version,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            spec_recurrent_commit_cpu=spec_recurrent_commit_cpu,
            padded_num_reqs_in=padded_num_reqs,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            # Vision-language model data
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            model_side_inputs_cpu=model_side_inputs_cpu,
        )
        prep_batch_metadata_took = time.time() - prep_phase_start
        fast_meta_leaves = (
            getattr(self._batch_preparer, "_last_fast_slab_leaves", None)
            if batch_metadata is getattr(self._batch_preparer, "_last_fast_slab_meta", None)
            else None
        )
        if self._verbose and num_tokens > 0:
            logger.info("[esurge-prof-exec] prepared metadata tok=%d", int(num_tokens))
        prep_handoff_took = 0.0
        if device_token_handoff is not None:
            prep_phase_start = time.time()
            batch_metadata = self._apply_device_token_handoff(batch_metadata, device_token_handoff)
            if fast_meta_leaves is not None and len(fast_meta_leaves) >= 6:
                fast_meta_leaves = (
                    fast_meta_leaves[0],
                    fast_meta_leaves[1],
                    batch_metadata.input_token_handoff_positions,
                    batch_metadata.input_token_handoff_ids,
                    batch_metadata.input_token_handoff_count,
                    batch_metadata.input_token_handoff_offset,
                    *fast_meta_leaves[6:],
                )
            if batch_metadata.input_ids_buf is not None:
                input_ids_buf = batch_metadata.input_ids_buf
            prep_handoff_took = time.time() - prep_phase_start
        self.last_spec_window_delta = None
        if spec_window_handoff is not None:
            fast_meta_leaves = None
            prep_phase_start = time.time()
            batch_metadata, self.last_spec_window_delta = self._batch_preparer.apply_spec_window_handoff(
                batch_metadata, spec_window_handoff
            )
            if (
                recurrent_group_size > 1
                and recurrent_slot_indices_cpu is not None
                and self.last_spec_window_delta is not None
            ):
                self._record_pending_recurrent_base_deltas(
                    scheduled_cpu=scheduled_full_cpu,
                    slot_indices_cpu=recurrent_slot_indices_cpu,
                    delta_dev=self.last_spec_window_delta,
                    fed_mask=recurrent_fed_mask,
                )
            if batch_metadata.input_ids_buf is not None:
                input_ids_buf = batch_metadata.input_ids_buf
            if batch_metadata.position_ids_buf is not None:
                position_ids_buf = batch_metadata.position_ids_buf
            prep_handoff_took += time.time() - prep_phase_start

        # Per-request logit bias, allow-list and bad-word constraints go to the sampler only: the batch metadata is an
        # argument of the compiled model step, whose signature has none of them.
        self.last_batch_metadata = batch_metadata
        is_mpmd = bool(self.model.mesh.is_mpmd)
        window_emits_token = True
        use_pipeline_runtime_for_window = False
        if is_mpmd:
            window_emits_token = self._window_emits_token(
                scheduled_full_cpu=scheduled_full_cpu,
                active_mask_full_cpu=active_mask_full_cpu,
                req_num_tokens_full_cpu=req_num_tokens_full_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                padded_num_reqs=padded_num_reqs,
            )
            use_pipeline_runtime_for_window = bool(
                self._model_executor.pipeline_runtime is not None
                and self._is_decode_only_window(
                    scheduled_full_cpu=scheduled_full_cpu,
                    active_mask_full_cpu=active_mask_full_cpu,
                    padded_num_reqs=padded_num_reqs,
                )
            )
        if is_mpmd and not window_emits_token:
            prep_ensure_variants_took = 0.0
            if not self._has_backbone_variant(
                int(num_tokens),
                use_pipeline_runtime=bool(use_pipeline_runtime_for_window),
            ):
                raise RuntimeError(
                    "Missing precompiled MPMD prefill backbone bucket "
                    f"num_tokens={int(num_tokens)} use_pipeline_runtime={bool(use_pipeline_runtime_for_window)}. "
                    "Runtime compilation is disabled; include this bucket in compile()."
                )
            if self._verbose and num_tokens > 0:
                logger.info(
                    "[esurge-prof-exec] prefill-only backbone ready tok=%d pp_runtime=%s",
                    int(num_tokens),
                    bool(use_pipeline_runtime_for_window),
                )

            prep_phase_start = time.time()
            inputs = StepFunctionInputs(
                kv_pages=self.kv_pages,
                scheduled_full=scheduled_full,
                req_num_tokens_full=self._req_num_tokens_placeholder,
                active_mask_full=active_mask_full,
                rng_key=self.rng_key,
                batch_metadata=batch_metadata,
            )
            if self._verbose and SYNC_INPUTS_FOR_TIMING:
                inputs = jax.block_until_ready(inputs)
            prep_pack_inputs_took = time.time() - prep_phase_start
            prep_took = time.time() - start_prep

            start_exec = time.time()
            if self._verbose and num_tokens > 0:
                logger.info("[esurge-prof-exec] launching prefill-only backbone tok=%d", int(num_tokens))
            backbone_fn = self._model_executor.get_backbone(
                num_tokens=num_tokens,
                use_pipeline_runtime=use_pipeline_runtime_for_window,
            )
            with forward_autotune_only():
                backbone_outputs = backbone_fn(self.graphstate, self.graphother, inputs.kv_pages, inputs.batch_metadata)
            self.kv_pages = backbone_outputs.kv_pages
            if wait_for_outputs:
                if self._verbose and num_tokens > 0:
                    logger.info("[esurge-prof-exec] waiting prefill-only backbone tok=%d", int(num_tokens))
                jax.block_until_ready(backbone_outputs.hidden_states)
            exec_took = time.time() - start_exec
            sample_took = 0.0
            execute_total_took = time.time() - start_prep
            execute_overhead_took = max(0.0, float(execute_total_took - (prep_took + exec_took + sample_took)))
            out_tokens_full, valid_mask_full = put_host_payload(
                (
                    numpy.full((int(padded_num_reqs),), -1, dtype=numpy.int32),
                    numpy.zeros((int(padded_num_reqs),), dtype=numpy.bool_),
                ),
                self._empty_sharding,
                host_payloads_replicated=self.host_payloads_replicated,
            )
            metrics = {
                "exec_time": exec_took,
                "sample_time": sample_took,
                "prep_time": prep_took,
                "prep_batch_metadata_time": prep_batch_metadata_took,
                "prep_handoff_time": prep_handoff_took,
                "prep_sampler_window_time": 0.0,
                "prep_ensure_variants_time": prep_ensure_variants_took,
                "prep_pack_inputs_time": prep_pack_inputs_took,
                "execute_overhead_time": execute_overhead_took,
                "buckets_processed": int(
                    batch_metadata.num_token_slots
                    if hasattr(batch_metadata, "num_token_slots")
                    else batch_metadata.input_ids_buf.shape[-1]
                ),
                "token_bucket": int(num_tokens),
                "padded_num_reqs": int(padded_num_reqs),
                "sampler_padded_num_reqs": 0,
                "sampler_num_reqs": 0,
                "prefill_only": 1,
            }
            metrics.update(self._model_executor.last_pipeline_stats())
            metrics.update(self._batch_preparer.last_prep_stats)
            self.last_hidden_layout = "tokens"
            return (
                out_tokens_full,
                valid_mask_full,
                input_ids_buf,
                position_ids_buf,
                backbone_outputs.hidden_states,
                None,
                metrics,
            )

        prep_phase_start = time.time()
        model_logits_padded_num_reqs = int(padded_num_reqs)
        if not self.model.mesh.is_mpmd:
            spmd_bucket_map = getattr(self, "_spmd_model_req_bucket_by_tokens", None)
            if spmd_bucket_map and int(num_tokens) in spmd_bucket_map:
                candidate_reqs = int(spmd_bucket_map[int(num_tokens)])
                if candidate_reqs >= int(padded_num_reqs):
                    model_logits_padded_num_reqs = candidate_reqs

        if no_penalties_hint is True:
            need_penalties = False
        else:
            need_penalties = bool(
                frequency_penalties_cpu.any() or presence_penalties_cpu.any() or (repetition_penalties_cpu != 1.0).any()
            )
        # Fast host check for SPMD greedy windows: skip 14-array sampler compaction
        # when no penalties/constraints apply and every scheduled active row is greedy.
        fast_spmd_greedy_host = False
        valid_mask_padded_cpu: numpy.ndarray | None = None
        sampler_num_reqs = 0
        sampler_padded_num_reqs = 0
        sampler_total_tokens = 0
        if (
            not self.model.mesh.is_mpmd
            and not self._model_executor._uses_mpmd_mesh()
            and not self._debug_mode
            and not need_penalties
            and sampling_constraints is None
            and int(model_logits_padded_num_reqs) >= int(padded_num_reqs)
        ):
            n_pad = int(padded_num_reqs)
            n_avail = min(
                n_pad,
                len(scheduled_full_cpu),
                len(active_mask_full_cpu),
                len(window_row_indices_cpu),
                len(num_computed_tokens_cpu),
                len(temperature_cpu),
                len(req_num_tokens_full_cpu),
            )
            if (
                n_avail > 0
                and not wait_for_outputs
                and not return_valid_mask
                and float(temperature_cpu[:n_avail].max()) <= 0.0
                and bool(active_mask_full_cpu[:n_avail].all())
                and int(scheduled_full_cpu[:n_avail].max()) > 0
            ):
                fast_spmd_greedy_host = True
            else:
                active_sched = active_mask_full_cpu[:n_avail].astype(numpy.bool_, copy=False) & (
                    scheduled_full_cpu[:n_avail] > 0
                )
                if numpy.any(active_sched) and bool(numpy.all(temperature_cpu[:n_avail][active_sched] <= 0.0)):
                    fast_spmd_greedy_host = True
                    if wait_for_outputs or return_valid_mask:
                        seq_lens_avail = num_computed_tokens_cpu[:n_avail] + scheduled_full_cpu[:n_avail]
                        valid_mask_padded_cpu = numpy.zeros((n_pad,), dtype=numpy.bool_)
                        valid_mask_padded_cpu[:n_avail] = active_sched & (
                            seq_lens_avail >= req_num_tokens_full_cpu[:n_avail]
                        )
                    if wait_for_outputs:
                        sampler_total_tokens = int(numpy.sum(scheduled_full_cpu[:n_avail][active_sched]))
        if not fast_spmd_greedy_host:
            sampler_num_reqs, sampler_padded_num_reqs, sampler_total_tokens = self._prepare_compact_sampler_window(
                padded_num_reqs=padded_num_reqs,
                scheduled_full_cpu=scheduled_full_cpu,
                active_mask_full_cpu=active_mask_full_cpu,
                window_row_indices_cpu=window_row_indices_cpu,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                temperature_cpu=temperature_cpu,
                top_p_cpu=top_p_cpu,
                top_k_cpu=top_k_cpu,
                min_p_cpu=min_p_cpu,
                frequency_penalties_cpu=frequency_penalties_cpu,
                presence_penalties_cpu=presence_penalties_cpu,
                repetition_penalties_cpu=repetition_penalties_cpu,
            )
            sampler_prefix = self._sampler_prefix_cpu_by_reqs.get(int(sampler_padded_num_reqs))
            if sampler_prefix is None:
                sampler_prefix = numpy.arange(int(sampler_padded_num_reqs), dtype=numpy.int32)
                self._sampler_prefix_cpu_by_reqs[int(sampler_padded_num_reqs)] = sampler_prefix
            if self.model.mesh.is_mpmd and self._model_executor.supports_pipeline_model_step:
                live_sampler_count = int(sampler_num_reqs)
                if live_sampler_count == 0 or numpy.array_equal(
                    self._sampler_gather_positions_cpu[:live_sampler_count],
                    sampler_prefix[:live_sampler_count],
                ):
                    model_logits_padded_num_reqs = self._pipeline_model_logits_bucket(
                        padded_num_reqs=padded_num_reqs,
                        sampler_padded_num_reqs=sampler_padded_num_reqs,
                    )
        prep_sampler_window_took = time.time() - prep_phase_start
        prep_phase_start = time.time()
        self._require_precompiled_variants(
            num_tokens=num_tokens,
            padded_num_reqs=model_logits_padded_num_reqs,
            sampler_padded_num_reqs=sampler_padded_num_reqs,
            use_pipeline_runtime=use_pipeline_runtime_for_window,
            check_sampler=not fast_spmd_greedy_host,
        )
        prep_ensure_variants_took = time.time() - prep_phase_start
        if self._verbose and num_tokens > 0:
            logger.info(
                "[esurge-prof-exec] variants ready tok=%d model_reqs=%d sampler_reqs=%d pp_runtime=%s",
                int(num_tokens),
                int(model_logits_padded_num_reqs),
                int(sampler_padded_num_reqs),
                bool(use_pipeline_runtime_for_window),
            )

        can_run_flat_spmd = (
            not is_mpmd
            and not self._debug_mode
            and bool(getattr(self._model_executor, "_flat_kv_args", False))
            and self._uses_default_execute_model()
        )
        prep_phase_start = time.time()
        inputs: StepFunctionInputs | None = None
        if not can_run_flat_spmd:
            inputs = StepFunctionInputs(
                kv_pages=self.kv_pages,
                scheduled_full=scheduled_full,
                req_num_tokens_full=self._req_num_tokens_placeholder,
                active_mask_full=active_mask_full,
                rng_key=self.rng_key,
                batch_metadata=batch_metadata,
            )
            # Syncing inputs here improves `prep_time` accuracy but adds a device
            # round-trip; keep it behind an explicit env flag.
            if self._verbose and SYNC_INPUTS_FOR_TIMING:
                inputs = jax.block_until_ready(inputs)
        prep_pack_inputs_took = time.time() - prep_phase_start
        prep_took = time.time() - start_prep
        if self._debug_mode:
            model_hash_baseline = self._debug_baselines.get(f"{num_tokens}_hash_in_backbone")
            if model_hash_baseline is not None:
                _tree_hash_diff(model_hash_baseline, _tree_hash((self.graphstate, self.graphother, inputs)))

        if fast_spmd_greedy_host:
            use_greedy_argmax_fastpath = True
        else:
            sampler_active_cpu = self._sampler_active_mask_cpu[: int(sampler_padded_num_reqs)].astype(
                numpy.bool_,
                copy=False,
            )
            req_num_tokens_for_sampler = numpy.zeros((int(sampler_padded_num_reqs),), dtype=numpy.int32)
            live_gather_positions = self._sampler_gather_positions_cpu[: int(sampler_num_reqs)]
            if int(sampler_num_reqs) > 0:
                req_num_tokens_for_sampler[: int(sampler_num_reqs)] = req_num_tokens_full_cpu[live_gather_positions]
            valid_mask_cpu = (
                sampler_active_cpu
                & (self._sampler_scheduled_cpu[: int(sampler_padded_num_reqs)] > 0)
                & (self._sampler_seq_lens_cpu[: int(sampler_padded_num_reqs)] >= req_num_tokens_for_sampler)
            )
            # The fused greedy argmax applies no logit bias, allow-list or bad-word mask; a step carrying one samples
            # through the sampler, which does. On SPMD meshes ``model_outputs.greedy_tokens`` is already indexed by
            # model row (0..padded_num_reqs-1), so any dense non-power-of-two or sparse window can take the fastpath
            # directly by scattering valid_mask_cpu into model-row order without falling back to the sampler.
            use_greedy_argmax_fastpath = bool(
                not need_penalties
                and sampling_constraints is None
                # Under an MPMD/PP mesh the logits live on the final stage's
                # submesh, but the fastpath's helper tensors (valid mask, RNG
                # fold scalar) are replicated over the full mesh - a device-set
                # mismatch inside the jitted argmax. The standard sampler path
                # places its inputs on the stage submesh, so fall back to it for
                # pipeline meshes (greedy decode stays correct, just not fused).
                and not self._model_executor._uses_mpmd_mesh()
                and int(model_logits_padded_num_reqs) >= int(padded_num_reqs)
                and numpy.all(
                    numpy.where(
                        sampler_active_cpu,
                        self._sampler_temperature_cpu[: int(sampler_padded_num_reqs)] <= 0.0,
                        True,
                    )
                )
            )
        decode_only = False
        if not is_mpmd:
            has_sep_decode = getattr(self._model_executor, "has_separate_decode_model_step", None)
            if has_sep_decode is None or has_sep_decode(num_tokens, model_logits_padded_num_reqs):
                decode_only = self._is_decode_only_window(
                    scheduled_full_cpu=scheduled_full_cpu,
                    active_mask_full_cpu=active_mask_full_cpu,
                    padded_num_reqs=padded_num_reqs,
                )
        start_exec = time.time()
        if self._verbose and num_tokens > 0:
            logger.info("[esurge-prof-exec] launching model tok=%d", int(num_tokens))
        model_enqueue_start = time.time()
        flat_outputs = (
            self._execute_model_spmd_flat(
                num_tokens=num_tokens,
                padded_num_reqs=model_logits_padded_num_reqs,
                batch_metadata=batch_metadata,
                decode_only=decode_only,
                fast_meta_leaves=fast_meta_leaves,
            )
            if can_run_flat_spmd
            else None
        )
        if flat_outputs is not None:
            model_hidden_states, model_logits, in_step_greedy = flat_outputs
        else:
            if inputs is None:
                inputs = StepFunctionInputs(
                    kv_pages=self.kv_pages,
                    scheduled_full=scheduled_full,
                    req_num_tokens_full=self._req_num_tokens_placeholder,
                    active_mask_full=active_mask_full,
                    rng_key=self.rng_key,
                    batch_metadata=batch_metadata,
                )
            model_outputs = self.execute_model(
                num_tokens=num_tokens,
                padded_num_reqs=model_logits_padded_num_reqs,
                inputs=inputs,
                use_pipeline_runtime=use_pipeline_runtime_for_window,
                decode_only=decode_only,
            )
            model_hidden_states = model_outputs.hidden_states
            model_logits = model_outputs.logits
            in_step_greedy = getattr(model_outputs, "greedy_tokens", None)
        model_enqueue_took = time.time() - model_enqueue_start
        if self._verbose and num_tokens > 0:
            logger.info("[esurge-prof-exec] model launched tok=%d", int(num_tokens))

        if self._debug_mode:
            sampler_inputs = (
                sampler_padded_num_reqs,
                sampler_num_reqs,
                sampler_total_tokens,
                self._sampler_gather_positions_cpu[:sampler_padded_num_reqs],
                self._sampler_sampling_seeds_cpu[:sampler_padded_num_reqs],
                self._sampler_scatter_positions_cpu[:sampler_padded_num_reqs],
                self._sampler_window_row_indices_cpu[:sampler_padded_num_reqs],
                self._sampler_scheduled_cpu[:sampler_padded_num_reqs],
                self._sampler_seq_lens_cpu[:sampler_padded_num_reqs],
                self._sampler_active_mask_cpu[:sampler_padded_num_reqs],
                self._sampler_temperature_cpu[:sampler_padded_num_reqs],
                self._sampler_top_p_cpu[:sampler_padded_num_reqs],
                self._sampler_top_k_cpu[:sampler_padded_num_reqs],
                self._sampler_min_p_cpu[:sampler_padded_num_reqs],
                self._sampler_frequency_penalties_cpu[:sampler_padded_num_reqs],
                self._sampler_presence_penalties_cpu[:sampler_padded_num_reqs],
                self._sampler_repetition_penalties_cpu[:sampler_padded_num_reqs],
            )
            sampler_hash_baseline = self._debug_baselines.get(f"{num_tokens}_{sampler_padded_num_reqs}_hash_in_sampler")
            if sampler_hash_baseline is not None:
                _tree_hash_diff(sampler_hash_baseline, _tree_hash(sampler_inputs))

        # Enqueue sampling immediately (it will run after the forward pass),
        # then synchronize on logits to measure forward time without an extra
        # host-side dispatch gap between the two computations.
        token_indexed_logits = (
            not is_mpmd
            and int(num_tokens) < int(model_logits_padded_num_reqs)
            and int(model_logits.shape[0]) == int(num_tokens)
        )
        can_use_greedy_fastpath = bool(
            use_greedy_argmax_fastpath
            and (
                in_step_greedy is not None
                or (not token_indexed_logits and int(model_logits.shape[0]) >= int(padded_num_reqs))
            )
        )
        use_greedy_argmax_fastpath = can_use_greedy_fastpath
        greedy_argmax_took = 0.0
        if can_use_greedy_fastpath:
            sampler_enqueue_took = 0.0
            greedy_argmax_start = time.time()
            if valid_mask_padded_cpu is None and (wait_for_outputs or return_valid_mask or in_step_greedy is None):
                valid_mask_padded_cpu = numpy.zeros((int(padded_num_reqs),), dtype=numpy.bool_)
                if fast_spmd_greedy_host:
                    n_avail = min(
                        int(padded_num_reqs),
                        len(scheduled_full_cpu),
                        len(active_mask_full_cpu),
                        len(num_computed_tokens_cpu),
                        len(req_num_tokens_full_cpu),
                    )
                    if n_avail > 0:
                        active_sched = active_mask_full_cpu[:n_avail].astype(numpy.bool_, copy=False) & (
                            scheduled_full_cpu[:n_avail] > 0
                        )
                        seq_lens_avail = num_computed_tokens_cpu[:n_avail] + scheduled_full_cpu[:n_avail]
                        valid_mask_padded_cpu[:n_avail] = active_sched & (
                            seq_lens_avail >= req_num_tokens_full_cpu[:n_avail]
                        )
                elif int(sampler_num_reqs) > 0:
                    valid_mask_padded_cpu[live_gather_positions] = valid_mask_cpu[: int(sampler_num_reqs)]
            if in_step_greedy is not None and not wait_for_outputs:
                # Fused SPMD model_step already computed vocab-sharded greedy argmax
                # padded to max_num_reqs in model-row order; the async runner checks
                # valid_mask per row on host and uses the full max_num_reqs vector
                # for zero-copy handoff.
                out_tokens_full = in_step_greedy
                valid_mask_full = self._greedy_valid_mask_device(valid_mask_padded_cpu) if return_valid_mask else None
                rng_key_out = self.rng_key
            elif in_step_greedy is not None:
                valid_mask_dev = self._greedy_valid_mask_device(valid_mask_padded_cpu)
                rng_key_out, out_tokens_full, valid_mask_full = _mask_greedy_tokens(
                    in_step_greedy,
                    valid_mask_dev,
                    self.rng_key,
                    self._greedy_total_tokens_device(int(sampler_total_tokens)),
                    padded_num_reqs=int(padded_num_reqs),
                )
            else:
                valid_mask_dev = self._greedy_valid_mask_device(valid_mask_padded_cpu)
                rng_key_out, out_tokens_full, valid_mask_full = _greedy_argmax_tokens(
                    model_logits,
                    valid_mask_dev,
                    self.rng_key,
                    self._greedy_total_tokens_device(int(sampler_total_tokens)),
                    padded_num_reqs=int(padded_num_reqs),
                )
            token_counts_out = self._sampler_token_counts
            greedy_argmax_took = time.time() - greedy_argmax_start
            if self._verbose and num_tokens > 0:
                logger.info("[esurge-prof-exec] greedy argmax launched tok=%d", int(num_tokens))
        else:
            if fast_spmd_greedy_host:
                # Fallback when a custom/mock model step returned token-indexed logits without greedy_tokens.
                sampler_num_reqs, sampler_padded_num_reqs, sampler_total_tokens = self._prepare_compact_sampler_window(
                    padded_num_reqs=padded_num_reqs,
                    scheduled_full_cpu=scheduled_full_cpu,
                    active_mask_full_cpu=active_mask_full_cpu,
                    window_row_indices_cpu=window_row_indices_cpu,
                    num_computed_tokens_cpu=num_computed_tokens_cpu,
                    temperature_cpu=temperature_cpu,
                    top_p_cpu=top_p_cpu,
                    top_k_cpu=top_k_cpu,
                    min_p_cpu=min_p_cpu,
                    frequency_penalties_cpu=frequency_penalties_cpu,
                    presence_penalties_cpu=presence_penalties_cpu,
                    repetition_penalties_cpu=repetition_penalties_cpu,
                )
                live_gather_positions = self._sampler_gather_positions_cpu[: int(sampler_num_reqs)]
                self._require_precompiled_variants(
                    num_tokens=num_tokens,
                    padded_num_reqs=model_logits_padded_num_reqs,
                    sampler_padded_num_reqs=sampler_padded_num_reqs,
                    use_pipeline_runtime=use_pipeline_runtime_for_window,
                    check_sampler=True,
                )
            logits_gather_positions_cpu = None
            if token_indexed_logits:
                logits_gather_positions_cpu = numpy.zeros((int(sampler_padded_num_reqs),), dtype=numpy.int32)
                if int(sampler_num_reqs) > 0:
                    logits_indices_cpu = getattr(self._batch_preparer, "last_logits_indices_cpu", None)
                    if logits_indices_cpu is not None:
                        logits_gather_positions_cpu[: int(sampler_num_reqs)] = logits_indices_cpu[live_gather_positions]
                    else:
                        sched_win = self.sampler_runtime._padded_cpu_window(
                            scheduled_full_cpu,
                            padded_num_reqs=int(padded_num_reqs),
                            dtype=numpy.int32,
                            fill_value=0,
                        )
                        logits_gather_positions_cpu[: int(sampler_num_reqs)] = numpy.maximum(
                            numpy.cumsum(sched_win)[live_gather_positions] - 1,
                            0,
                        )
            sampler_enqueue_start = time.time()
            sampler_out = self.sample_tokens(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                sampler_padded_num_reqs=sampler_padded_num_reqs,
                sampler_num_reqs=sampler_num_reqs,
                sampler_total_tokens=sampler_total_tokens,
                req_num_tokens_full_cpu=req_num_tokens_full_cpu,
                logits=model_logits,
                rng_key=self.rng_key,
                gather_positions_cpu=self._sampler_gather_positions_cpu,
                sampling_seeds_cpu=self._sampler_sampling_seeds_cpu,
                scatter_positions_cpu=self._sampler_scatter_positions_cpu,
                compact_window_row_indices_cpu=self._sampler_window_row_indices_cpu,
                compact_scheduled_cpu=self._sampler_scheduled_cpu,
                compact_seq_lens_cpu=self._sampler_seq_lens_cpu,
                compact_active_mask_cpu=self._sampler_active_mask_cpu,
                compact_temperature_cpu=self._sampler_temperature_cpu,
                compact_top_p_cpu=self._sampler_top_p_cpu,
                compact_top_k_cpu=self._sampler_top_k_cpu,
                compact_min_p_cpu=self._sampler_min_p_cpu,
                compact_frequency_penalties_cpu=self._sampler_frequency_penalties_cpu,
                compact_presence_penalties_cpu=self._sampler_presence_penalties_cpu,
                compact_repetition_penalties_cpu=self._sampler_repetition_penalties_cpu,
                need_penalties=need_penalties,
                sampling_constraints=sampling_constraints,
                logits_gather_positions_cpu=logits_gather_positions_cpu,
            )
            sampler_enqueue_took = time.time() - sampler_enqueue_start
            if self._verbose and num_tokens > 0:
                logger.info("[esurge-prof-exec] sampler launched tok=%d", int(num_tokens))
            rng_key_out, out_tokens_full, valid_mask_full, token_counts_out = sampler_out
        self.rng_key = rng_key_out
        self._sampler_token_counts = token_counts_out
        logits_wait_took = 0.0
        if wait_for_outputs:
            if self._verbose:
                if num_tokens > 0:
                    logger.info("[esurge-prof-exec] waiting model logits tok=%d", int(num_tokens))
                logits_wait_start = time.time()
                jax.block_until_ready(model_logits)
                logits_wait_took = time.time() - logits_wait_start
                exec_took = time.time() - start_exec

                start_sample = time.time()
                if num_tokens > 0:
                    logger.info("[esurge-prof-exec] waiting sampler tok=%d", int(num_tokens))
                jax.block_until_ready(out_tokens_full)
                sample_took = time.time() - start_sample
            else:
                # Single device sync: out_tokens_full data-depends on logits (or is
                # fused greedy_tokens), so waiting once avoids a redundant host stall.
                logits_wait_start = time.time()
                jax.block_until_ready(out_tokens_full)
                logits_wait_took = time.time() - logits_wait_start
                exec_took = time.time() - start_exec
                sample_took = 0.0
        else:
            exec_took = time.time() - start_exec
            sample_took = 0.0

        execute_total_took = time.time() - start_prep
        execute_overhead_took = execute_total_took - (prep_took + exec_took + sample_took)
        execute_overhead_took = max(0.0, float(execute_overhead_took))
        buckets_processed = int(
            batch_metadata.num_token_slots
            if hasattr(batch_metadata, "num_token_slots")
            else batch_metadata.input_ids_buf.shape[-1]
        )
        metrics = {
            "exec_time": exec_took,
            "model_enqueue_time": model_enqueue_took,
            "sampler_enqueue_time": sampler_enqueue_took,
            "logits_wait_time": logits_wait_took,
            "exec_enqueue_time": model_enqueue_took + sampler_enqueue_took,
            "exec_wait_time": logits_wait_took,
            "sample_time": sample_took,
            "sampler_wait_time": sample_took,
            "prep_time": prep_took,
            "prep_batch_metadata_time": prep_batch_metadata_took,
            "prep_handoff_time": prep_handoff_took,
            "prep_sampler_window_time": prep_sampler_window_took,
            "prep_ensure_variants_time": prep_ensure_variants_took,
            "prep_pack_inputs_time": prep_pack_inputs_took,
            "execute_overhead_time": execute_overhead_took,
            "buckets_processed": buckets_processed,
            "token_bucket": int(num_tokens),
            "padded_num_reqs": int(padded_num_reqs),
            "sampler_padded_num_reqs": int(sampler_padded_num_reqs),
            "sampler_num_reqs": int(sampler_num_reqs),
            "greedy_argmax_time": greedy_argmax_took,
            "greedy_argmax_fastpath": int(use_greedy_argmax_fastpath),
        }
        metrics.update(self._model_executor.last_pipeline_stats())
        metrics.update(self._batch_preparer.last_prep_stats)
        if self._verbose and num_tokens > 0:
            logger.info(
                "[esurge-prof-exec] tok=%d reqs=%d sampler_reqs=%d prep=%.3fms "
                "prep_batch=%.3fms handoff=%.3fms samplerwin=%.3fms ensure=%.3fms "
                "pack=%.3fms fwd=%.3fms sample=%.3fms overhead=%.3fms total=%.3fms",
                int(num_tokens),
                int(padded_num_reqs),
                int(sampler_padded_num_reqs),
                prep_took * 1e3,
                prep_batch_metadata_took * 1e3,
                prep_handoff_took * 1e3,
                prep_sampler_window_took * 1e3,
                prep_ensure_variants_took * 1e3,
                prep_pack_inputs_took * 1e3,
                exec_took * 1e3,
                sample_took * 1e3,
                execute_overhead_took * 1e3,
                execute_total_took * 1e3,
            )

        hidden_states = model_hidden_states
        logits = model_logits
        self.last_logits_layout = "tokens" if token_indexed_logits else "requests"
        if is_mpmd:
            self.last_hidden_layout = (
                "requests"
                if (use_pipeline_runtime_for_window and self._model_executor.supports_pipeline_model_step)
                else "tokens"
            )
        else:
            full_hidden_limit = int(getattr(self._model_executor, "full_hidden_state_max_tokens", 0) or 0)
            self.last_hidden_layout = (
                "tokens" if (full_hidden_limit > 0 and int(num_tokens) <= full_hidden_limit) else "requests"
            )

        return (
            out_tokens_full,
            valid_mask_full,
            input_ids_buf,
            position_ids_buf,
            hidden_states,
            logits,
            metrics,
        )

    # Preserve the manager's existing static entry point. The shared preparer
    # helper structurally updates handoff leaves without dropping cache groups.
    _apply_device_token_handoff = staticmethod(BatchMetadataPreparer._apply_device_token_handoff)

    def _uses_default_execute_model(self) -> bool:
        """Return whether ``self.execute_model`` has not been overridden or monkeypatched.

        :class:`~easydel.inference.esurge.runners.pipeline_execution_manager.RunnerExecutionManager`
        overrides :meth:`execute_model` solely to delegate to ``super().execute_model``
        and record ``_last_model_request_bucket``. Treating that unmodified wrapper as
        equivalent to :meth:`ExecutionManager.execute_model` enables the flat-KV SPMD
        fastpath on real runners while still respecting any instance override, subclass
        override, or ``monkeypatch.setattr`` on either class.
        """
        if "execute_model" in self.__dict__:
            return False
        if ExecutionManager.execute_model is not _DEFAULT_EXECUTION_MANAGER_EXECUTE_MODEL:
            return False
        cls_exec = type(self).execute_model
        if cls_exec is _DEFAULT_EXECUTION_MANAGER_EXECUTE_MODEL:
            return True
        return (
            getattr(cls_exec, "__module__", None) == "easydel.inference.esurge.runners.pipeline_execution_manager"
            and getattr(cls_exec, "__qualname__", None) == "RunnerExecutionManager.execute_model"
        )

    def _greedy_valid_mask_device(self, valid_mask_cpu) -> jax.Array:
        """Device copy of the greedy valid mask, cached by content when broadcast is not needed.

        Steady-state decode presents the same mask every step (or alternates
        between a small set of window masks); keying a bounded cache on the raw
        bytes skips the per-step ``device_put`` dispatch while staying correct
        the moment membership changes. Bypassed whenever multi-host broadcast is
        required so every process participates symmetrically.
        """
        replicated = getattr(self, "host_payloads_replicated", False)
        if host_payload_broadcast_needed(replicated):
            from jax.experimental import multihost_utils

            broadcast_mask = multihost_utils.broadcast_one_to_all(numpy.asarray(valid_mask_cpu, dtype=numpy.bool_))
            return put_host_payload(broadcast_mask, self._empty_sharding, host_payloads_replicated=True)
        key = valid_mask_cpu.tobytes()
        cache = getattr(self, "_greedy_mask_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._greedy_mask_cache = cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        device_mask = put_host_payload(valid_mask_cpu, self._empty_sharding, host_payloads_replicated=replicated)
        if len(cache) >= 64:
            cache.pop(next(iter(cache)))
        cache[key] = device_mask
        return device_mask

    def _greedy_total_tokens_device(self, total_tokens: int) -> jax.Array:
        """Device scalar for the sampled-token RNG fold, cached per value when broadcast is not needed.

        Bounded by the token-bucket ladder, so the cache stays tiny. Bypassed
        whenever multi-host broadcast is required so every process participates
        symmetrically.
        """
        replicated = getattr(self, "host_payloads_replicated", False)
        if host_payload_broadcast_needed(replicated):
            from jax.experimental import multihost_utils

            broadcast_total = multihost_utils.broadcast_one_to_all(numpy.asarray(total_tokens, dtype=numpy.int32))
            return put_host_payload(broadcast_total, self._empty_sharding, host_payloads_replicated=True)
        cache = getattr(self, "_greedy_total_tokens_cache", None)
        if cache is None:
            cache = {}
            self._greedy_total_tokens_cache = cache
        cached = cache.get(total_tokens)
        if cached is None:
            cached = put_host_payload(
                numpy.asarray(total_tokens, dtype=numpy.int32),
                self._empty_sharding,
                host_payloads_replicated=replicated,
            )
            cache[total_tokens] = cached
        return cached

    def _execute_model_spmd_flat(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        batch_metadata: BatchMetadata,
        decode_only: bool = False,
        fast_meta_leaves: tuple[typing.Any, ...] | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array | None] | None:
        """Run the flat-KV SPMD model step without per-step HybridCache flatten/unflatten."""
        get_flat = getattr(self._model_executor, "get_compiled_flat", None)
        if get_flat is None:
            return None
        entry = get_flat(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            decode_only=decode_only,
        )
        if entry is None:
            return None
        flat_fn, step_key = entry
        kv_treedef = getattr(self._model_executor, "_kv_pages_treedef", None)
        if kv_treedef is None:
            return None
        active_indices = getattr(self._model_executor, "_kv_active_indices", ())
        ro_indices = getattr(self._model_executor, "_kv_readonly_indices", ())
        kv_leaves = self.__dict__.get("_kv_pages_flat")
        ro_leaves = self.__dict__.get("_kv_pages_readonly")
        cache_matches = (
            kv_leaves is not None
            and self.__dict__.get("_kv_pages_treedef") == kv_treedef
            and self.__dict__.get("_kv_pages_active_indices", ()) == active_indices
            and self.__dict__.get("_kv_pages_readonly_indices", ()) == ro_indices
            and (not ro_indices or ro_leaves is not None)
        )
        if not cache_matches:
            kv_obj = self.kv_pages
            if kv_obj is None:
                return None
            leaves, actual_treedef = jax.tree_util.tree_flatten(kv_obj)
            if actual_treedef != kv_treedef:
                return None
            if ro_indices:
                kv_leaves, ro_leaves = self._model_executor.split_flat_kv_leaves(leaves)
            else:
                kv_leaves = tuple(leaves)
                ro_leaves = None
            kv_verified = False
        else:
            kv_verified = self.__dict__.get("_kv_pages_flat_source") is flat_fn
        self.last_model_step_key = step_key
        graphstate_arg, graphother_arg = self._model_executor.runtime_graph_args()
        self._kv_pages_obj = None
        self._kv_pages_flat = None
        self._kv_pages_flat_source = None
        if self.use_aot_forward:
            call_fast = getattr(flat_fn, "call_fast", None)
            if call_fast is not None:
                kv_leaves_out, hidden_states, logits, greedy_tokens = call_fast(
                    graphstate_arg,
                    graphother_arg,
                    kv_leaves,
                    batch_metadata,
                    ro_kv_leaves=ro_leaves if ro_indices else None,
                    fast_meta_leaves=fast_meta_leaves,
                    graph_args_gen=getattr(self._model_executor, "_graph_args_gen", 0),
                    kv_verified=kv_verified,
                )
            elif ro_indices:
                kv_leaves_out, hidden_states, logits, greedy_tokens = flat_fn(
                    graphstate_arg, graphother_arg, kv_leaves, ro_leaves, batch_metadata
                )
            else:
                kv_leaves_out, hidden_states, logits, greedy_tokens = flat_fn(
                    graphstate_arg, graphother_arg, kv_leaves, batch_metadata
                )
        else:
            with forward_autotune_only():
                if ro_indices:
                    kv_leaves_out, hidden_states, logits, greedy_tokens = flat_fn(
                        graphstate_arg, graphother_arg, kv_leaves, ro_leaves, batch_metadata
                    )
                else:
                    kv_leaves_out, hidden_states, logits, greedy_tokens = flat_fn(
                        graphstate_arg, graphother_arg, kv_leaves, batch_metadata
                    )
        self._kv_pages_flat = kv_leaves_out
        self._kv_pages_readonly = ro_leaves if ro_indices else None
        self._kv_pages_active_indices = active_indices
        self._kv_pages_readonly_indices = ro_indices
        self._kv_pages_treedef = kv_treedef
        self._kv_pages_flat_source = flat_fn
        self._last_model_request_bucket = int(padded_num_reqs)
        return hidden_states, logits, greedy_tokens

    def execute_model(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        inputs: StepFunctionInputs,
        use_pipeline_runtime: bool = True,
        decode_only: bool = False,
    ) -> ModelStepOutputs:
        """Run the compiled model forward step and update self.kv_pages.

        Executes the pre-compiled model step function, computing hidden states
        and logits while updating the KV cache with new attention states.

        Args:
            num_tokens: Number of tokens for bucket selection.
            padded_num_reqs: Padded request count for bucket selection.
            inputs: Consolidated step function inputs containing kv_pages,
                batch_metadata, and other required tensors.
            use_pipeline_runtime: Select the resident PP-runtime backbone
                variant for true decode wavefronts, or the direct SpectraX
                variant for prompt prefill chunks.
            decode_only: Whether every active row of the window schedules exactly one token. On SPMD meshes such
                a window runs the decode-layout program of its bucket when one was compiled; the key that ran is
                recorded in ``last_model_step_key``.

        Returns:
            ModelStepOutputs containing updated kv_pages, hidden_states, and
            logits.

        Note:
            This method updates self.kv_pages in-place with the new cache state.
            The returned outputs.kv_pages is the same reference. The method does
            not block on completion, allowing the caller to pipeline work like
            enqueuing sampling before synchronizing.
        """
        effective_use_pipeline_runtime = bool(use_pipeline_runtime)
        if (
            getattr(self.model.mesh, "is_mpmd", False)
            and getattr(self._model_executor, "pipeline_runtime", None) is None
        ):
            effective_use_pipeline_runtime = False
        model_fn = self._model_executor.get_compiled(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            use_pipeline_runtime=effective_use_pipeline_runtime,
            decode_only=decode_only,
        )
        if not self.model.mesh.is_mpmd:
            self.last_model_step_key = self._model_executor.model_step_key(
                num_tokens, padded_num_reqs, decode_only=decode_only
            )
        # Do not block here: allow the caller to pipeline dependent work
        # (e.g. enqueue sampling) before synchronizing.
        graphstate_arg, graphother_arg = self._model_executor.runtime_graph_args()
        with forward_autotune_only():
            outputs = model_fn(graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata)
        self.kv_pages = outputs.kv_pages
        return outputs

    def shutdown(self) -> None:
        """Release resources owned by sub-executors.

        Forwards to :meth:`ModelStepExecutor.shutdown`, which joins the
        resident PP-stage worker threads when running in MPMD mode. The
        sampler executor has no background threads so is not touched here.
        Safe to call multiple times.
        """
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is not None and hasattr(model_executor, "shutdown"):
            model_executor.shutdown()

    def close(self) -> None:
        """Terminal teardown: release caches/sub-executors and break all back-reference cycles.

        Called from :meth:`eSurgeRunner.close` / :meth:`eSurge.close` (leaving
        :meth:`shutdown` restartable across :meth:`eSurge.terminate` / :meth:`eSurge.initiate`).
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.destroy_kv_cache()
        except Exception:
            logger.debug("ExecutionManager close: destroy_kv_cache failed", exc_info=True)
        try:
            if (
                getattr(self, "_model_executor", None) is not None
                and getattr(self, "_sampler_executor", None) is not None
            ):
                self.release_model_state(clear_compiled_cache=True)
        except Exception:
            logger.debug("ExecutionManager close: release_model_state failed", exc_info=True)
        try:
            self.shutdown()
        except Exception:
            logger.debug("ExecutionManager close: shutdown failed", exc_info=True)
        pp_microbatch = getattr(self, "_pp_microbatch", None)
        if pp_microbatch is not None:
            if callable(getattr(pp_microbatch, "close", None)):
                pp_microbatch.close()
            else:
                if callable(getattr(pp_microbatch, "clear_cache", None)):
                    pp_microbatch.clear_cache()
                if hasattr(pp_microbatch, "_manager"):
                    pp_microbatch._manager = None
            self._pp_microbatch = None
        orchestrator = self.__dict__.pop("_compile_orchestrator", None)
        if orchestrator is not None and hasattr(orchestrator, "_manager"):
            orchestrator._manager = None
        if hasattr(self, "sampler_runtime"):
            self.sampler_runtime = None
        if hasattr(self, "_batch_preparer"):
            self._batch_preparer = None
        if hasattr(self, "_model_executor"):
            self._model_executor = None
        if hasattr(self, "_sampler_executor"):
            self._sampler_executor = None
        maint_callers = self.__dict__.pop("_recurrent_maint_callers", None)
        if isinstance(maint_callers, dict):
            maint_callers.clear()
        self._recurrent_flat_slot_plan = None
        self._recurrent_flat_slot_plan_key = None
        self._recurrent_flat_bucket_callers = None

    def clear_recurrent_slots(self, slot_indices: list[int]) -> None:
        """Zero recurrent/SSM state in freed slots before slot reuse.

        Recurrent layers (Mamba/SSM, RWKV, parallel hybrids) keep
        ``conv_state`` and ``recurrent_state`` per request slot. When a
        request finishes and its row is later reassigned to a new request,
        the new request must start from clean state - otherwise the new
        request inherits stale activations from the previous occupant.
        This method writes zeros into those tensors at the indicated
        rows for every recurrent, hybrid, or KDA layer present, leaving
        attention layers untouched. KDA layers zero all four per-slot
        leaves (q/k/v conv windows + recurrent state); their ``positions``
        sidecar is reset through the shared sidecar transform below.

        Compressed-window caches (DeepSeek-V4) reset the freed rows across
        every layer's ring/compressor/indexer state via
        :meth:`~easydel.caching.CompressedWindowCache.reset_slots`.

        No-op when the cache is neither a :class:`HybridCache` nor a
        :class:`~easydel.caching.CompressedWindowCache` (purely attention
        models have no per-slot state to clear) or when no slots were freed.

        Args:
            slot_indices: Row indices in ``[0, max_num_reqs)`` whose
                recurrent state should be zeroed. Empty list short-circuits.
        """
        if not slot_indices:
            return
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        pending_deltas = getattr(self, "_pending_recurrent_base_deltas", None)
        if by_slot is not None or pending_deltas:
            for s in slot_indices:
                idx = int(s)
                if by_slot is not None and 0 <= idx < int(by_slot.shape[0]):
                    by_slot[idx] = 0
                if pending_deltas is not None:
                    pending_deltas.pop(idx, None)
        slot_indices_to_clear = list(slot_indices)
        candidate_count = max(0, int(getattr(self, "speculative_recurrent_state_tokens", 0) or 0))
        if candidate_count > 0:
            base_slots = int(self.max_num_reqs)
            for slot in slot_indices:
                if 0 <= int(slot) < base_slots:
                    # Prefix-major candidate layout: base + prefix * base_slots + slot.
                    slot_indices_to_clear.extend(base_slots + k * base_slots + int(slot) for k in range(candidate_count))

        replicated = getattr(self, "host_payloads_replicated", False)
        flat_plan = _ensure_flat_recurrent_plan(self)
        if flat_plan is not None:
            if not flat_plan.buckets:
                return
            d = self.__dict__
            active_leaves = d["_kv_pages_flat"]
            ro_leaves = d.get("_kv_pages_readonly")
            active_list: list[tp.Any] | None = None
            ro_list: list[tp.Any] | None = None
            all_formats_preserved = True
            for bucket_idx, bucket in enumerate(flat_plan.buckets):
                n_slots = bucket.n_slots
                filtered_slots = sorted({int(s) for s in slot_indices_to_clear if 0 <= int(s) < n_slots})
                if not filtered_slots:
                    continue
                if active_list is None:
                    active_list = list(active_leaves)
                    ro_list = list(ro_leaves) if ro_leaves is not None else None
                    # Release stale lazy HybridCache wrapper before donating buffers.
                    d["_kv_pages_obj"] = None
                arrays = tuple(_read_flat_leaf(active_leaves, ro_leaves, loc) for loc in bucket.read_locs)
                can_donate = len({id(a) for a in arrays}) == len(arrays)
                keep_np = numpy.ones((n_slots,), dtype=bool)
                keep_np[numpy.asarray(filtered_slots, dtype=numpy.int64)] = False
                caller, is_direct = _get_recurrent_maint_caller(
                    self,
                    op="zero",
                    arrays=arrays,
                    fill_values=bucket.fill_values,
                    n_slots=n_slots,
                    donate=can_donate,
                    flat_bucket_key=("zero", id(flat_plan), bucket_idx, can_donate),
                )
                keep_dev = _place_recurrent_host_payload(keep_np, arrays[0], host_payloads_replicated=replicated)
                cleared, formats_ok = _apply_recurrent_maint_caller(caller, is_direct, arrays, (keep_dev,))
                if not formats_ok:
                    all_formats_preserved = False
                for write_locs, out_val in zip(bucket.write_locs, cleared, strict=True):
                    _write_flat_leaf(active_list, ro_list, write_locs, out_val)
            if active_list is not None:
                d["_kv_pages_flat"] = tuple(active_list)
                if ro_list is not None:
                    d["_kv_pages_readonly"] = tuple(ro_list)
                if not all_formats_preserved:
                    d["_kv_pages_flat_source"] = None
            return

        cache = self.kv_pages
        from easydel.caching import CompressedWindowCache
        from easydel.caching.compressed_window import SharedCompressedWindowCache

        if isinstance(cache, CompressedWindowCache | SharedCompressedWindowCache):
            self.kv_pages = cache.reset_slots(numpy.asarray(sorted({int(s) for s in slot_indices}), dtype=numpy.int32))
            return
        if not isinstance(cache, HybridCache):
            return

        new_views = list(cache.views)
        updates: dict[int, dict[str, tp.Any]] = {}
        for (n_slots, _devices), entries in _collect_unified_per_slot_buckets(new_views).items():
            filtered_slots = sorted({int(s) for s in slot_indices_to_clear if 0 <= int(s) < n_slots})
            if not filtered_slots:
                continue
            arrays = tuple(entry[2] for entry in entries)
            fill_values = tuple(entry[3] for entry in entries)
            keep_np = numpy.ones((n_slots,), dtype=bool)
            keep_np[numpy.asarray(filtered_slots, dtype=numpy.int64)] = False
            caller, is_direct = _get_recurrent_maint_caller(
                self,
                op="zero",
                arrays=arrays,
                fill_values=fill_values,
                n_slots=n_slots,
                donate=False,
            )
            keep_dev = _place_recurrent_host_payload(keep_np, arrays[0], host_payloads_replicated=replicated)
            cleared, _ = _apply_recurrent_maint_caller(caller, is_direct, arrays, (keep_dev,))
            for (view_idx, name, _arr, _fill), value in zip(entries, cleared, strict=True):
                updates.setdefault(view_idx, {})[name] = value

        if updates:
            _replace_per_slot_leaves(new_views, updates)
            self.kv_pages = HybridCache(views=new_views)

    def reset_recurrent_bases(self) -> None:
        """Reset tracked verify-contract recurrent slot bases and any pending overlapped deltas."""
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        if by_slot is not None:
            by_slot.fill(0)
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending is not None:
            pending.clear()

    def _flush_pending_recurrent_bases(self, slots_needed: typing.Iterable[int]) -> None:
        """Apply deferred overlapped ``-delta`` corrections for ``slots_needed`` before a host read.

        Only materialized for non-fed rows whose previous overlapped step has already drained,
        so steady-state overlapped steps incur zero device-to-host synchronization.
        """
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if not pending:
            return
        needed_delta_ids: set[int] = set()
        for slot in slots_needed:
            entry = pending.get(int(slot))
            if entry is not None:
                needed_delta_ids.add(id(entry[0]))
        if not needed_delta_ids:
            return
        by_slot = self._recurrent_base_by_slot
        host_deltas: dict[int, numpy.ndarray] = {}
        to_pop: list[int] = []
        for slot, (delta_dev, row_idx) in pending.items():
            did = id(delta_dev)
            if did not in needed_delta_ids:
                continue
            arr = host_deltas.get(did)
            if arr is None:
                arr = numpy.asarray(delta_dev, dtype=numpy.int64).reshape(-1)
                host_deltas[did] = arr
            if 0 <= row_idx < arr.shape[0] and 0 <= slot < by_slot.shape[0]:
                by_slot[slot] -= int(arr[row_idx])
            to_pop.append(slot)
        for slot in to_pop:
            pending.pop(slot, None)

    def _record_pending_recurrent_base_deltas(
        self,
        *,
        scheduled_cpu: numpy.ndarray,
        slot_indices_cpu: numpy.ndarray,
        delta_dev: jax.Array,
        fed_mask: numpy.ndarray | None,
    ) -> None:
        """Record deferred ``delta`` corrections for slots written during an overlapped step."""
        by_slot = getattr(self, "_recurrent_base_by_slot", None)
        if by_slot is None:
            return
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending is None:
            pending = {}
            self._pending_recurrent_base_deltas = pending
        n = min(int(self._recurrent_base_cpu.shape[1]), len(scheduled_cpu), len(slot_indices_cpu))
        sched = numpy.asarray(scheduled_cpu[:n], dtype=numpy.int64)
        slots = numpy.asarray(slot_indices_cpu[:n], dtype=numpy.int64)
        for row in range(n):
            slot = int(slots[row])
            if sched[row] <= 0 or not (0 <= slot < by_slot.shape[0]):
                continue
            if fed_mask is not None and (row >= len(fed_mask) or not bool(fed_mask[row])):
                continue
            pending[slot] = (delta_dev, row)

    def _recurrent_slot_bases(
        self,
        scheduled_cpu: numpy.ndarray,
        num_computed_cpu: numpy.ndarray,
        slot_indices_cpu: numpy.ndarray,
        *,
        skip_host_read_mask: numpy.ndarray | None = None,
    ) -> numpy.ndarray:
        """Per window row, the tokens slot ``g`` covers before this step; then record what it covers after it.

        With slot groups of ``W`` slots a row of at most ``W`` tokens writes the state after its first token into
        slot ``g`` (and after token ``j`` into ``g + j``), a longer row its final state. So after a step slot ``g``
        covers ``computed + 1`` tokens for a short row and ``computed + scheduled`` for a chunk row. The device reads
        slot ``g + (context before the step - base)`` on the next step, which is the drafts the previous verify step
        accepted; no acceptance result is needed here.

        Args:
            scheduled_cpu: Scheduled tokens per window row.
            num_computed_cpu: Computed tokens per window row before this step.
            slot_indices_cpu: Base slot ``g`` per window row.
            skip_host_read_mask: Optional boolean mask of rows whose pre-step base will be overwritten on device
                by ``apply_spec_window_handoff`` and therefore do not need any pending host-side delta flush.

        Returns:
            The ``[2, max_num_reqs]`` step payload: row 0 holds the bases, row 1 zeros.
        """
        width = self.recurrent_slot_group_size
        out = self._recurrent_base_cpu
        out.fill(0)
        by_slot = self._recurrent_base_by_slot
        n = min(out.shape[1], len(scheduled_cpu), len(num_computed_cpu), len(slot_indices_cpu))
        sched = numpy.asarray(scheduled_cpu[:n], dtype=numpy.int64)
        computed = numpy.asarray(num_computed_cpu[:n], dtype=numpy.int64)
        slots = numpy.asarray(slot_indices_cpu[:n], dtype=numpy.int64)
        live = (sched > 0) & (slots >= 0) & (slots < by_slot.shape[0])
        if skip_host_read_mask is not None:
            skip = numpy.zeros((n,), dtype=bool)
            m = min(n, len(skip_host_read_mask))
            skip[:m] = numpy.asarray(skip_host_read_mask[:m], dtype=bool)
            need_host_read = live & ~skip
        else:
            need_host_read = live
        if numpy.any(need_host_read):
            self._flush_pending_recurrent_bases(int(s) for s in slots[need_host_read])
        out[0, :n] = numpy.where(live, by_slot[numpy.clip(slots, 0, by_slot.shape[0] - 1)], 0)
        live_slots = slots[live]
        by_slot[live_slots] = (computed + numpy.where(sched <= width, 1, sched))[live]
        pending = getattr(self, "_pending_recurrent_base_deltas", None)
        if pending:
            for s in live_slots:
                pending.pop(int(s), None)
        return out

    def _recurrent_snapshot_store(self, leaves: list[tuple[int, str, typing.Any]]) -> list[jax.Array]:
        """Return (allocating on first use) the snapshot arrays matching ``leaves``."""
        signature = tuple((idx, name, tuple(array.shape[1:]), str(array.dtype)) for idx, name, array in leaves)
        store = getattr(self, "_recurrent_snapshot_arrays", None)
        if store is not None and getattr(self, "_recurrent_snapshot_signature", None) == signature:
            return store
        unsupported = [f"view {idx}.{name}" for idx, name, array in leaves if not isinstance(array, jax.Array)]
        if unsupported:
            raise RuntimeError(
                "Recurrent prefix snapshots need plain device arrays for per-slot state; got "
                f"{', '.join(unsupported)}. Set cache.recurrent_prefix_snapshots=0 to disable prefix caching instead."
            )
        num_slots = int(getattr(self, "recurrent_snapshot_slots", 0) or 0)
        if num_slots <= 0:
            raise RuntimeError("Recurrent prefix snapshots were requested but no snapshot slots are configured.")
        store: list[typing.Any] = [None] * len(leaves)
        for positions in _group_by_devices(leaves).values():
            make = _jit_snapshot_zeros(*_snapshot_zeros_key(leaves, positions, num_slots))
            for i, value in zip(positions, make(), strict=True):
                store[i] = value
        self._recurrent_snapshot_arrays = store
        self._recurrent_snapshot_signature = signature
        return store

    def _recurrent_snapshot_index_arrays(
        self, rows: list[int], slots: list[int], *, pad_rows: bool
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Fixed-width row/slot index vectors; the padded side points out of range so its writes are dropped."""
        width = max(int(self.max_num_reqs), len(rows))
        rows_np = numpy.full((width,), _SNAPSHOT_DROP_INDEX if pad_rows else 0, dtype=numpy.int32)
        slots_np = numpy.full((width,), 0 if pad_rows else _SNAPSHOT_DROP_INDEX, dtype=numpy.int32)
        rows_np[: len(rows)] = numpy.asarray(rows, dtype=numpy.int32)
        slots_np[: len(slots)] = numpy.asarray(slots, dtype=numpy.int32)
        return rows_np, slots_np

    @staticmethod
    def _group_snapshot_positions(
        leaves: list[tuple[int, str, typing.Any]],
        positions: list[int],
        store: typing.Sequence[typing.Any],
    ) -> dict[typing.Any, list[int]]:
        """Subgroup device-colocated snapshot leaves by shared DP slot-sharding contract."""
        groups: dict[typing.Any, list[int]] = {}
        for i in positions:
            pool = leaves[i][2]
            snap = store[i]
            key = _dp_snapshot_leaf_key(pool.sharding, snap.sharding, int(pool.shape[0]), int(snap.shape[0]))
            groups.setdefault(key, []).append(i)
        return groups

    @staticmethod
    def _place_dp_snapshot_indices(
        local_rows_np: numpy.ndarray,
        local_slots_np: numpy.ndarray,
        mesh: jax.sharding.Mesh,
        slot_axis: typing.Any,
        *,
        replicated: bool,
    ) -> tuple[jax.Array, jax.Array]:
        """Place ``[dp_size, per_rank_width]`` local row/slot indices onto ``PartitionSpec(slot_axis, None)``."""
        idx_sharding = NamedSharding(mesh, PartitionSpec(slot_axis, None))
        values: tuple[typing.Any, typing.Any] = (local_rows_np, local_slots_np)
        placed_replicated = replicated
        if host_payload_broadcast_needed(placed_replicated):
            from jax.experimental import multihost_utils

            values = multihost_utils.broadcast_one_to_all(values)
            placed_replicated = True
        return put_host_payload(values, idx_sharding, host_payloads_replicated=placed_replicated)

    def save_recurrent_snapshots(self, rows: list[int], slots: list[int]) -> None:
        """Copy the recurrent state of physical rows ``rows`` into snapshot slots ``slots``.

        Args:
            rows: Recurrent-state rows (sequence-buffer rows on the plain recurrent path).
            slots: Snapshot slots to write, aligned with ``rows``.
        """
        if not rows:
            return
        flat_plan = _ensure_flat_recurrent_plan(self)
        if flat_plan is not None:
            if not flat_plan.snapshot_leaves:
                return
            d = self.__dict__
            active_leaves = d["_kv_pages_flat"]
            ro_leaves = d.get("_kv_pages_readonly")
            leaves = [
                (leaf.view_idx, leaf.field_name, _read_flat_leaf(active_leaves, ro_leaves, leaf.read_loc))
                for leaf in flat_plan.snapshot_leaves
            ]
        else:
            cache = self.kv_pages
            if not isinstance(cache, HybridCache):
                return
            leaves = _per_slot_state_leaves(list(cache.views))
        if not leaves:
            return
        store = list(self._recurrent_snapshot_store(leaves))
        global_indices: tuple[numpy.ndarray, numpy.ndarray] | None = None
        replicated = getattr(self, "host_payloads_replicated", False)
        for positions in _group_by_devices(leaves).values():
            for dp_key, sub_positions in self._group_snapshot_positions(leaves, positions, store).items():
                pools = [leaves[i][2] for i in sub_positions]
                snapshots = [store[i] for i in sub_positions]
                if dp_key is not None:
                    mesh, slot_axis, dp_size, rows_per_rank, slots_per_rank = dp_key
                    packed = _pack_dp_local_snapshot_indices(
                        rows,
                        slots,
                        dp_size=dp_size,
                        rows_per_rank=rows_per_rank,
                        slots_per_rank=slots_per_rank,
                        pad_rows=False,
                    )
                    if packed is not None:
                        transform = _jit_dp_snapshot_save(
                            tuple(array.sharding for array in pools),
                            tuple(array.sharding for array in snapshots),
                            slot_axis,
                        )
                        rows_dev, slots_dev = self._place_dp_snapshot_indices(
                            packed[0], packed[1], mesh, slot_axis, replicated=replicated
                        )
                        saved = transform(pools, snapshots, rows_dev, slots_dev)
                        for i, value in zip(sub_positions, saved, strict=True):
                            store[i] = value
                        continue
                if global_indices is None:
                    global_indices = self._recurrent_snapshot_index_arrays(rows, slots, pad_rows=False)
                transform = _jit_snapshot_save(tuple(array.sharding for array in snapshots))
                rows_dev, slots_dev = _place_recurrent_host_payload(
                    global_indices, snapshots[0], host_payloads_replicated=replicated
                )
                saved = transform(pools, snapshots, rows_dev, slots_dev)
                for i, value in zip(sub_positions, saved, strict=True):
                    store[i] = value
        self._recurrent_snapshot_arrays = store

    def restore_recurrent_snapshots(self, rows: list[int], slots: list[int]) -> None:
        """Overwrite the recurrent state of physical rows ``rows`` with snapshot slots ``slots``.

        Args:
            rows: Recurrent-state rows to overwrite.
            slots: Snapshot slots to read, aligned with ``rows``.
        """
        if not rows:
            return
        flat_plan = _ensure_flat_recurrent_plan(self)
        views: list[tp.Any] | None = None
        if flat_plan is not None:
            if not flat_plan.snapshot_leaves:
                return
            d = self.__dict__
            active_leaves = d["_kv_pages_flat"]
            ro_leaves = d.get("_kv_pages_readonly")
            leaves = [
                (leaf.view_idx, leaf.field_name, _read_flat_leaf(active_leaves, ro_leaves, leaf.read_loc))
                for leaf in flat_plan.snapshot_leaves
            ]
        else:
            cache = self.kv_pages
            if not isinstance(cache, HybridCache):
                return
            views = list(cache.views)
            leaves = _per_slot_state_leaves(views)
        if not leaves:
            return
        store = self._recurrent_snapshot_store(leaves)
        global_indices: tuple[numpy.ndarray, numpy.ndarray] | None = None
        replicated = getattr(self, "host_payloads_replicated", False)
        active_list: list[tp.Any] | None = None
        ro_list: list[tp.Any] | None = None
        updates: dict[int, dict[str, jax.Array]] = {}
        if flat_plan is not None:
            d = self.__dict__
            active_list = list(d["_kv_pages_flat"])
            ro_leaves_cur = d.get("_kv_pages_readonly")
            ro_list = list(ro_leaves_cur) if ro_leaves_cur is not None else None
            # Release stale lazy HybridCache wrapper before donating buffers.
            d["_kv_pages_obj"] = None
        for positions in _group_by_devices(leaves).values():
            for dp_key, sub_positions in self._group_snapshot_positions(leaves, positions, store).items():
                pools = [leaves[i][2] for i in sub_positions]
                snapshots = [store[i] for i in sub_positions]
                can_donate = flat_plan is not None and len({id(p) for p in pools}) == len(pools)
                if dp_key is not None:
                    mesh, slot_axis, dp_size, rows_per_rank, slots_per_rank = dp_key
                    packed = _pack_dp_local_snapshot_indices(
                        rows,
                        slots,
                        dp_size=dp_size,
                        rows_per_rank=rows_per_rank,
                        slots_per_rank=slots_per_rank,
                        pad_rows=True,
                    )
                    if packed is not None:
                        transform = _jit_dp_snapshot_restore(
                            tuple(array.sharding for array in pools),
                            tuple(array.sharding for array in snapshots),
                            slot_axis,
                            donate=can_donate,
                        )
                        rows_dev, slots_dev = self._place_dp_snapshot_indices(
                            packed[0], packed[1], mesh, slot_axis, replicated=replicated
                        )
                        restored = transform(pools, snapshots, rows_dev, slots_dev)
                        if flat_plan is not None and active_list is not None:
                            for i, value in zip(sub_positions, restored, strict=True):
                                _write_flat_leaf(active_list, ro_list, flat_plan.snapshot_leaves[i].write_locs, value)
                        else:
                            for i, value in zip(sub_positions, restored, strict=True):
                                idx, name, _array = leaves[i]
                                updates.setdefault(idx, {})[name] = value
                        continue
                if global_indices is None:
                    global_indices = self._recurrent_snapshot_index_arrays(rows, slots, pad_rows=True)
                transform = _jit_snapshot_restore(tuple(array.sharding for array in pools), donate=can_donate)
                rows_dev, slots_dev = _place_recurrent_host_payload(
                    global_indices, pools[0], host_payloads_replicated=replicated
                )
                restored = transform(pools, snapshots, rows_dev, slots_dev)
                if flat_plan is not None and active_list is not None:
                    for i, value in zip(sub_positions, restored, strict=True):
                        _write_flat_leaf(active_list, ro_list, flat_plan.snapshot_leaves[i].write_locs, value)
                else:
                    for i, value in zip(sub_positions, restored, strict=True):
                        idx, name, _array = leaves[i]
                        updates.setdefault(idx, {})[name] = value
        if flat_plan is not None and active_list is not None:
            d = self.__dict__
            d["_kv_pages_flat"] = tuple(active_list)
            if ro_list is not None:
                d["_kv_pages_readonly"] = tuple(ro_list)
            d["_kv_pages_flat_source"] = None
        elif views is not None:
            _replace_per_slot_leaves(views, updates)
            self.kv_pages = HybridCache(views=views)

    def drop_recurrent_snapshots(self) -> None:
        """Release the snapshot store, reset verify-contract bases, and clear stale PP prepare cache."""
        self._recurrent_snapshot_arrays = None
        self._recurrent_snapshot_signature = None
        self.reset_recurrent_bases()
        model_executor = getattr(self, "_model_executor", None)
        if model_executor is not None:
            pipeline_runtime = getattr(model_executor, "pipeline_runtime", None)
            if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
                pipeline_runtime.clear_prepare_cache()

    def permute_recurrent_slots(self, perm: numpy.ndarray) -> None:
        """Gather recurrent/SSM state rows into a new physical row layout.

        On the plain-recurrent path (no per-request slot pool) the conv/GDR/SSM
        cache is indexed by the physical ``SequenceBuffer`` row a request
        occupies in the packed batch - the ragged conv/GDN kernels read and
        write ``state_indices = arange(num_slots)``. When ``condense`` or
        ``reorder_decode_first`` relocates a surviving request to a different
        row (e.g. after a mid-stream request finishes), its device-side
        ``conv_state``/``recurrent_state`` must move in lockstep or the request
        reads a freed/zeroed neighbour's state and emits garbage. This method
        applies that row permutation to every recurrent, hybrid, or KDA layer
        (for KDA layers all four per-slot leaves move together, and their
        ``positions`` sidecar follows through the shared sidecar transform).

        No-op unless the cache is a :class:`HybridCache`. Rank-major SPMD DP and
        slot-indexed compressed-window families never use this path - they pin
        each request to a stable pooled slot and thread ``recurrent_state_indices``
        to the kernel instead (see :meth:`clear_recurrent_slots`).

        Args:
            perm: Integer array of length ``max_num_reqs``. ``perm[t]`` is the
                source row whose recurrent state should occupy destination row
                ``t``, or ``-1`` when destination ``t`` must be zeroed (a freed
                row, or a newly admitted request whose state is repopulated by
                its own prefill). Any speculative-candidate rows follow their
                owning base row automatically.
        """
        base_slots = int(self.max_num_reqs)
        perm = numpy.asarray(perm, dtype=numpy.int32).reshape(-1)
        if perm.shape[0] < base_slots:
            perm = numpy.concatenate([perm, numpy.full((base_slots - perm.shape[0],), -1, dtype=numpy.int32)])
        else:
            perm = perm[:base_slots]
        candidate_count = max(0, int(getattr(self, "speculative_recurrent_state_tokens", 0) or 0))

        def _gather_keep(n_slots: int) -> tuple[numpy.ndarray, numpy.ndarray] | None:
            """Full-pool gather index + keep mask for one pool size (or None if identity)."""
            arange_n = numpy.arange(n_slots, dtype=numpy.int32)
            gather = arange_n.copy()
            keep = numpy.ones((n_slots,), dtype=bool)
            upper = min(base_slots, n_slots)
            base = perm[:upper]
            gather[:upper] = numpy.where(base >= 0, base, 0)
            keep[:upper] = base >= 0
            if candidate_count > 0 and n_slots > base_slots:
                # Prefix-major candidate layout: base + prefix * base_slots + slot.
                # Candidate rows follow their owning base row.
                for k in range(candidate_count):
                    lo = base_slots + k * base_slots
                    hi = min(lo + base_slots, n_slots)
                    width = hi - lo
                    if width <= 0:
                        break
                    seg_base = perm[:width]
                    src = lo + numpy.where(seg_base >= 0, seg_base, 0)
                    valid = (seg_base >= 0) & (src < n_slots)
                    gather[lo:hi] = numpy.where(valid, src, 0)
                    keep[lo:hi] = valid
            if keep.all() and numpy.array_equal(gather, arange_n):
                return None
            return gather, keep

        replicated = getattr(self, "host_payloads_replicated", False)
        flat_plan = _ensure_flat_recurrent_plan(self)
        if flat_plan is not None:
            if not flat_plan.buckets:
                return
            d = self.__dict__
            active_leaves = d["_kv_pages_flat"]
            ro_leaves = d.get("_kv_pages_readonly")
            active_list: list[tp.Any] | None = None
            ro_list: list[tp.Any] | None = None
            all_formats_preserved = True
            for bucket_idx, bucket in enumerate(flat_plan.buckets):
                gk = _gather_keep(bucket.n_slots)
                if gk is None:
                    continue
                if active_list is None:
                    active_list = list(active_leaves)
                    ro_list = list(ro_leaves) if ro_leaves is not None else None
                    # Release stale lazy HybridCache wrapper before donating buffers.
                    d["_kv_pages_obj"] = None
                gather, keep = gk
                arrays = tuple(_read_flat_leaf(active_leaves, ro_leaves, loc) for loc in bucket.read_locs)
                can_donate = len({id(a) for a in arrays}) == len(arrays)
                caller, is_direct = _get_recurrent_maint_caller(
                    self,
                    op="permute",
                    arrays=arrays,
                    fill_values=bucket.fill_values,
                    n_slots=bucket.n_slots,
                    donate=can_donate,
                    flat_bucket_key=("permute", id(flat_plan), bucket_idx, can_donate),
                )
                gather_dev, keep_dev = _place_recurrent_host_payload(
                    (numpy.ascontiguousarray(gather, dtype=numpy.int32), numpy.ascontiguousarray(keep, dtype=bool)),
                    arrays[0],
                    host_payloads_replicated=replicated,
                )
                moved, formats_ok = _apply_recurrent_maint_caller(caller, is_direct, arrays, (gather_dev, keep_dev))
                if not formats_ok:
                    all_formats_preserved = False
                for write_locs, out_val in zip(bucket.write_locs, moved, strict=True):
                    _write_flat_leaf(active_list, ro_list, write_locs, out_val)
            if active_list is not None:
                d["_kv_pages_flat"] = tuple(active_list)
                if ro_list is not None:
                    d["_kv_pages_readonly"] = tuple(ro_list)
                if not all_formats_preserved:
                    d["_kv_pages_flat_source"] = None
            return

        cache = self.kv_pages
        if not isinstance(cache, HybridCache):
            return
        new_views = list(cache.views)
        updates: dict[int, dict[str, tp.Any]] = {}
        for (n_slots, _devices), entries in _collect_unified_per_slot_buckets(new_views).items():
            gk = _gather_keep(n_slots)
            if gk is None:
                continue
            gather, keep = gk
            arrays = tuple(entry[2] for entry in entries)
            fill_values = tuple(entry[3] for entry in entries)
            caller, is_direct = _get_recurrent_maint_caller(
                self,
                op="permute",
                arrays=arrays,
                fill_values=fill_values,
                n_slots=n_slots,
                donate=False,
            )
            gather_dev, keep_dev = _place_recurrent_host_payload(
                (numpy.ascontiguousarray(gather, dtype=numpy.int32), numpy.ascontiguousarray(keep, dtype=bool)),
                arrays[0],
                host_payloads_replicated=replicated,
            )
            moved, _ = _apply_recurrent_maint_caller(caller, is_direct, arrays, (gather_dev, keep_dev))
            for (view_idx, name, _arr, _fill), value in zip(entries, moved, strict=True):
                updates.setdefault(view_idx, {})[name] = value

        if updates:
            _replace_per_slot_leaves(new_views, updates)
            self.kv_pages = HybridCache(views=new_views)

    def sample_tokens(
        self,
        num_tokens: int,
        padded_num_reqs: int,
        **kwargs,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Delegate to :meth:`SamplerRuntime.sample_tokens`.

        The sampler step wrapper (compiled-variant lookup, packed metadata
        assembly, compact gather/scatter) moved to
        :class:`~easydel.inference.esurge.runners.executors.sampler_executor.SamplerRuntime`
        in phase 11.1; see it for the full argument documentation. This
        delegator preserves the ExecutionManager entrypoint used by
        ``execute()`` and the PP microbatch path.
        """
        return self.sampler_runtime.sample_tokens(num_tokens, padded_num_reqs, **kwargs)

    # Compile orchestration moved to CompileOrchestrator (phase 11.4). The
    # delegators below keep ExecutionManager's entrypoints stable: the runner
    # calls compile() with this exact signature, and the orchestrator routes
    # per-variant compiles back through these names so instance-level
    # overrides (tests) still intercept them.

    def _get_compile_orchestrator(self) -> CompileOrchestrator:
        """Return the compile orchestrator, creating it on first use.

        Lazy so ExecutionManager instances built without ``__init__`` (tests
        construct via ``__new__``) still route ``compile()`` correctly.
        """
        orchestrator = self.__dict__.get("_compile_orchestrator")
        if orchestrator is None:
            orchestrator = CompileOrchestrator(self)
            self._compile_orchestrator = orchestrator
        return orchestrator

    _get_feasible_compile_pairs = staticmethod(CompileOrchestrator._get_feasible_compile_pairs)

    def compile(
        self,
        num_tokens_paddings: list[int],
        num_reqs_max_model_len: int,
        max_pages_per_req: int,
        max_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        num_reqs_paddings: list[int] | None = None,
        prune_infeasible_pairs: bool = True,
    ) -> None:
        """Delegate to :meth:`CompileOrchestrator.compile` (phase 11.4).

        See the orchestrator for the full bucket-grid planning documentation.
        The signature is kept identical because the runner calls
        ``executor_manager.compile(...)`` directly.
        """
        self._get_compile_orchestrator().compile(
            num_tokens_paddings=num_tokens_paddings,
            num_reqs_max_model_len=num_reqs_max_model_len,
            max_pages_per_req=max_pages_per_req,
            max_num_reqs=max_num_reqs,
            metadata=metadata,
            num_reqs_paddings=num_reqs_paddings,
            prune_infeasible_pairs=prune_infeasible_pairs,
        )

    def _require_precompiled_variants(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        sampler_padded_num_reqs: int,
        use_pipeline_runtime: bool = True,
        check_sampler: bool = True,
    ) -> None:
        """Validate that ``compile()`` already prepared the exact runtime bucket."""
        verified_cache = getattr(self, "_verified_variants_cache", None)
        if verified_cache is not None:
            mc = getattr(self._model_executor, "_cache", None)
            sc = getattr(self._sampler_executor, "_cache", None)
            cache_key = (
                int(num_tokens),
                int(padded_num_reqs),
                int(sampler_padded_num_reqs),
                bool(use_pipeline_runtime),
                bool(check_sampler),
                len(mc) if mc is not None else -1,
                len(sc) if sc is not None else -1,
            )
            if cache_key in verified_cache:
                return
        else:
            cache_key = None
        missing: list[str] = []
        if not self.model.mesh.is_mpmd:
            if not self._model_executor.has_model_step(int(num_tokens), int(padded_num_reqs)):
                missing.append(f"SPMD model_step({int(num_tokens)}, {int(padded_num_reqs)})")
        else:
            has_fused = bool(
                self._should_use_fused_pipeline_model_step(
                    num_tokens=int(num_tokens),
                    padded_num_reqs=int(padded_num_reqs),
                )
                and self._model_executor.has_model_step(int(num_tokens), int(padded_num_reqs))
            )
            has_split = bool(
                self._has_backbone_variant(
                    int(num_tokens),
                    use_pipeline_runtime=bool(use_pipeline_runtime),
                )
                and self._model_executor.has_lm_head(int(padded_num_reqs))
            )
            if not (has_fused or has_split):
                missing.append(
                    "MPMD model bucket "
                    f"tokens={int(num_tokens)} reqs={int(padded_num_reqs)} "
                    f"use_pipeline_runtime={bool(use_pipeline_runtime)}"
                )

        if check_sampler:
            sampler_key = self._sampler_executor.cache_key(padded_num_reqs=int(sampler_padded_num_reqs))
            if not self._sampler_executor.has(sampler_key):
                missing.append(f"sampler({int(sampler_padded_num_reqs)})")
            greedy_sampler_key = self._sampler_executor.cache_key(
                padded_num_reqs=int(sampler_padded_num_reqs),
                greedy=True,
            )
            if not self._sampler_executor.has(greedy_sampler_key):
                missing.append(f"greedy_sampler({int(sampler_padded_num_reqs)})")
        if missing:
            raise RuntimeError(
                "Missing precompiled eSurge bucket(s): "
                + ", ".join(missing)
                + ". Runtime compilation is disabled; include these buckets in compile()."
            )
        if verified_cache is not None:
            verified_cache.add(cache_key)

    def _compile_model_step_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_model_step_variant`."""
        self._get_compile_orchestrator()._compile_model_step_variant(**kwargs)

    def _compile_pipeline_model_step_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_pipeline_model_step_variant`."""
        self._get_compile_orchestrator()._compile_pipeline_model_step_variant(**kwargs)

    def _compile_backbone_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_backbone_variant`."""
        self._get_compile_orchestrator()._compile_backbone_variant(**kwargs)

    def _reset_kv_pages_after_compile_warmup(self, *, force: bool = False) -> None:
        """Delegate to :meth:`CompileOrchestrator._reset_kv_pages_after_compile_warmup`."""
        self._get_compile_orchestrator()._reset_kv_pages_after_compile_warmup(force=force)

    def _compile_lm_head_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_lm_head_variant`."""
        self._get_compile_orchestrator()._compile_lm_head_variant(**kwargs)

    def _compile_sampler_variant(self, **kwargs) -> None:
        """Delegate to :meth:`CompileOrchestrator._compile_sampler_variant`."""
        self._get_compile_orchestrator()._compile_sampler_variant(**kwargs)

    def _warm_step_programs(self, *, logits_buckets: list[int], sampler_buckets: list[int]) -> None:
        """Compile, before serving, the small per-step programs around the model step for the whole bucket grid.

        The sampler's row compaction (slice or gather, scatter back), the fused greedy argmax and the async token
        handoff gather each compile once per window bucket (and sampler bucket) the first time a step reaches that
        layout. Requests finishing at different times reach new layouts mid-run, and on a multi-host mesh the one
        host compiling then holds every other host in the next collective. Scratch inputs only: the live RNG key,
        token counts and cache are neither read for their values nor written, and nothing called here donates.

        Args:
            logits_buckets: Request buckets of the model step's logits rows.
            sampler_buckets: Compiled sampler request buckets.
        """
        if self._model_executor._uses_mpmd_mesh():
            logits_sharding = self._model_executor._lm_head_replicated_sharding() or self._empty_sharding
        else:
            logits_sharding, _ = self._model_executor._resolve_spmd_logits_sharding()
        logits_dtype = resolve_model_logits_dtype(self.model)
        tokens = self.sampler_runtime.warm_compaction_programs(
            logits_buckets=logits_buckets,
            sampler_buckets=sampler_buckets,
            logits_dtype=logits_dtype,
            logits_sharding=logits_sharding,
            rng_key=self.rng_key,
        )
        replicated = self.host_payloads_replicated
        if not self._model_executor._uses_mpmd_mesh():
            key = _scratch_copy(self.rng_key)
            greedy_buf = jnp.zeros((int(self.max_num_reqs),), dtype=jnp.int32, device=self._empty_sharding)
            for m in sorted({int(b) for b in sampler_buckets if int(b) > 0}):
                mask = put_host_payload(
                    numpy.ones((m,), dtype=numpy.bool_), self._empty_sharding, host_payloads_replicated=replicated
                )
                total = put_host_payload(
                    numpy.asarray(m, dtype=numpy.int32), self._empty_sharding, host_payloads_replicated=replicated
                )
                tokens.append(_mask_greedy_tokens(greedy_buf, mask, key, total, padded_num_reqs=m)[1])
        # The handoff reads a window's sampled tokens as the runner keeps them (``tokens[:rows]``), from either sampler.
        rows = put_host_payload(
            numpy.zeros((int(self.max_num_reqs),), dtype=numpy.int32),
            self._empty_sharding,
            host_payloads_replicated=replicated,
        )
        seen: set[tuple[int, typing.Any]] = set()
        warmed = []
        for out in tokens:
            m = int(out.shape[0])
            if (m, out.sharding) in seen:
                continue
            seen.add((m, out.sharding))
            source = out[:m]
            warmed.append(gather_handoff_tokens([source, source], [rows, rows], self._empty_sharding))
        jax.block_until_ready(warmed)
        self._warm_recurrent_slot_programs()

    def _warm_recurrent_slot_programs(self) -> None:
        """Compile the recurrent slot-maintenance programs from the live cache's shapes, before serving.

        Zeroing a finished request's slots, moving rows and their sidecars when the batch layout changes, and the
        prefix-snapshot store's allocation, save and restore each run one fused program per pool, compiled the first
        time a request finishes, moves or hits the prefix cache. They are lowered here from abstract shapes and
        shardings (with host index vectors where serving passes host arrays): nothing is allocated, read or written.
        """
        flat_plan = _ensure_flat_recurrent_plan(self)
        if flat_plan is not None:
            d = self.__dict__
            active_leaves = d["_kv_pages_flat"]
            ro_leaves = d.get("_kv_pages_readonly")
            for bucket_idx, bucket in enumerate(flat_plan.buckets):
                arrays = tuple(_read_flat_leaf(active_leaves, ro_leaves, loc) for loc in bucket.read_locs)
                can_donate = len({id(a) for a in arrays}) == len(arrays)
                _get_recurrent_maint_caller(
                    self,
                    op="zero",
                    arrays=arrays,
                    fill_values=bucket.fill_values,
                    n_slots=bucket.n_slots,
                    donate=can_donate,
                    flat_bucket_key=("zero", id(flat_plan), bucket_idx, can_donate),
                )
                _get_recurrent_maint_caller(
                    self,
                    op="permute",
                    arrays=arrays,
                    fill_values=bucket.fill_values,
                    n_slots=bucket.n_slots,
                    donate=can_donate,
                    flat_bucket_key=("permute", id(flat_plan), bucket_idx, can_donate),
                )
            leaves = [
                (leaf.view_idx, leaf.field_name, _read_flat_leaf(active_leaves, ro_leaves, leaf.read_loc))
                for leaf in flat_plan.snapshot_leaves
            ]
        else:
            cache = self.kv_pages
            if not isinstance(cache, HybridCache):
                return
            views = list(cache.views)
            for (n_slots, _devices), entries in _collect_unified_per_slot_buckets(views).items():
                arrays = tuple(entry[2] for entry in entries)
                fill_values = tuple(entry[3] for entry in entries)
                _get_recurrent_maint_caller(
                    self,
                    op="zero",
                    arrays=arrays,
                    fill_values=fill_values,
                    n_slots=n_slots,
                    donate=False,
                )
                _get_recurrent_maint_caller(
                    self,
                    op="permute",
                    arrays=arrays,
                    fill_values=fill_values,
                    n_slots=n_slots,
                    donate=False,
                )
            leaves = _per_slot_state_leaves(views)

        def abstract(array: jax.Array) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(array.shape, array.dtype, sharding=array.sharding)

        num_slots = int(getattr(self, "recurrent_snapshot_slots", 0) or 0)
        if num_slots <= 0 or not leaves or not all(isinstance(leaf[2], jax.Array) for leaf in leaves):
            return
        for positions in _group_by_devices(leaves).values():
            shapes, snapshot_shardings = _snapshot_zeros_key(leaves, positions, num_slots)
            _jit_snapshot_zeros(shapes, snapshot_shardings).lower().compile()
            abstract_snaps: dict[int, jax.ShapeDtypeStruct] = {
                i: jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
                for i, (shape, dtype), sharding in zip(positions, shapes, snapshot_shardings, strict=True)
            }
            subgroups: dict[typing.Any, list[int]] = {}
            for i in positions:
                pool = leaves[i][2]
                snap = abstract_snaps[i]
                key = _dp_snapshot_leaf_key(pool.sharding, snap.sharding, int(pool.shape[0]), int(snap.shape[0]))
                subgroups.setdefault(key, []).append(i)
            for dp_key, sub_positions in subgroups.items():
                raw_pools = [leaves[i][2] for i in sub_positions]
                can_donate_restore = flat_plan is not None and len({id(p) for p in raw_pools}) == len(raw_pools)
                pools = [abstract(p) for p in raw_pools]
                snapshots = [abstract_snaps[i] for i in sub_positions]
                pool_shs = tuple(pool.sharding for pool in pools)
                snap_shs = tuple(snap.sharding for snap in snapshots)
                if dp_key is not None:
                    mesh, slot_axis, dp_size, rows_per_rank, _slots_per_rank = dp_key
                    idx_struct = jax.ShapeDtypeStruct(
                        (dp_size, rows_per_rank),
                        jnp.int32,
                        sharding=NamedSharding(mesh, PartitionSpec(slot_axis, None)),
                    )
                    _jit_dp_snapshot_save(pool_shs, snap_shs, slot_axis).lower(
                        pools, snapshots, idx_struct, idx_struct
                    ).compile()
                    _jit_dp_snapshot_restore(pool_shs, snap_shs, slot_axis, donate=can_donate_restore).lower(
                        pools, snapshots, idx_struct, idx_struct
                    ).compile()
                else:
                    save_rows = jax.ShapeDtypeStruct(
                        (int(self.max_num_reqs),), jnp.int32, sharding=_pool_replicated_sharding(snapshots[0])
                    )
                    restore_rows = jax.ShapeDtypeStruct(
                        (int(self.max_num_reqs),), jnp.int32, sharding=_pool_replicated_sharding(pools[0])
                    )
                    _jit_snapshot_save(snap_shs).lower(pools, snapshots, save_rows, save_rows).compile()
                    _jit_snapshot_restore(pool_shs, donate=can_donate_restore).lower(
                        pools, snapshots, restore_rows, restore_rows
                    ).compile()

    def get_compile_configurations(
        self,
        kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        rng_key: jax.random.PRNGKey,
        num_tokens: int,
        max_num_reqs: int,
        padded_num_reqs: int,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        *,
        timing_mode: bool = False,
    ):
        """Generate compilation arguments for step function.

        Creates dummy input structures with correct shapes, dtypes, and shardings
        for tracing the step function during AOT/JIT compilation. All arrays are
        device-resident with appropriate sharding annotations to prevent XLA from
        generating multiple compilation variants.

        Args:
            kv_pages: KV cache pages (used as-is in compilation args).
            rng_key: Random key for sampling (device-placed with empty sharding).
            num_tokens: Token count (unused, for API compatibility).
            num_reqs_max_model_len: Max requests at model length (unused).
            max_pages_per_req: Max pages per request (unused).
            max_num_reqs: Maximum concurrent requests for buffer sizing.
            padded_num_reqs: Target padded request count for this compilation variant.
            metadata: KV cache metadata for buffer initialization.

        Returns:
            List of compilation arguments: [graphdef, graphstate, graphother, inputs]
            where inputs is a StepFunctionInputs PyTree with dummy values.

        Note:
            Dummy values use simple patterns (ones, zeros) since compilation only
            traces shapes/dtypes. The returned structures must match runtime
            shardings exactly to avoid recompilation.
        """

        vocab_size = resolve_serving_vocab_size(self.model)
        temp_buffer = SequenceBuffer(
            max_num_reqs=max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=vocab_size,
            page_sizes=[metadata.page_size],
            sharding=self._empty_sharding,
        )

        scheduled_full_cpu = numpy.zeros((max_num_reqs,), dtype=numpy.int32)
        active_mask_full_cpu = numpy.zeros((max_num_reqs,), dtype=bool)
        window_row_indices_cpu = numpy.arange(max_num_reqs, dtype=numpy.int32)
        recurrent_slot_indices_cpu = numpy.arange(max_num_reqs, dtype=numpy.int32)
        # Ensure the dummy schedule never exceeds the token bucket used for this
        # compilation variant (otherwise CPU batch-prep will correctly reject it).
        active_reqs = max(1, min(padded_num_reqs, max_num_reqs, num_tokens))
        dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
        if timing_mode and dp_size == 1:
            # Schedule ``num_tokens`` across as few sequences as fit ``max_model_len``
            # for every token bucket so ``step_time_table`` reflects monotone
            # prefill/verify token-bucket latency for ``trim_prefill`` and
            # ``set_verify_budget`` (instead of comparing 256-seq decode latency
            # against 1-seq 512-token prefill latency).
            rem = int(num_tokens)
            per_seq_cap = max(1, int(self.max_model_len))
            max_pref_reqs = max(1, min(padded_num_reqs, max_num_reqs))
            r_idx = 0
            while rem > 0 and r_idx < max_pref_reqs:
                take = min(rem, per_seq_cap)
                scheduled_full_cpu[r_idx] = take
                active_mask_full_cpu[r_idx] = True
                # Populate varied deterministic token IDs so MoE routers see
                # realistic expert diversity rather than collapsing all tokens
                # onto the single token-0 expert set during step-cost timing.
                if vocab_size > 1:
                    temp_buffer.token_ids[r_idx, :take] = (
                        numpy.arange(take, dtype=numpy.int64) * 31 + r_idx * 97 + 17
                    ) % int(vocab_size)
                rem -= take
                r_idx += 1
            active_reqs = max(1, r_idx)
        else:
            scheduled_full_cpu[:active_reqs] = 1
            active_mask_full_cpu[:active_reqs] = True
        if dp_size > 1 and int(max_num_reqs) % dp_size == 0:
            # Rank-major DP gives every rank ``num_tokens / dp`` tokens and ``max_num_reqs / dp`` rows. Dealing the
            # dummy rows round-robin over the ranks keeps each rank within both budgets for every compiled pair
            # (``active_reqs <= num_tokens`` and ``num_tokens % dp == 0``); packing them into the first rows would
            # put up to ``padded_num_reqs`` tokens on rank 0 alone.
            rows_per_rank = int(max_num_reqs) // dp_size
            slot_group = max(1, int(getattr(self, "recurrent_slot_group_size", 1) or 1))
            dummy = numpy.arange(active_reqs, dtype=numpy.int32)
            global_rows = (dummy % dp_size) * rows_per_rank + dummy // dp_size
            window_row_indices_cpu[:active_reqs] = global_rows
            recurrent_slot_indices_cpu[:active_reqs] = global_rows * slot_group
        input_ids_buf = jax.device_put(jnp.zeros((self.max_num_tokens,), dtype=jnp.int32), self._empty_sharding)
        position_ids_buf = jax.device_put(jnp.zeros((self.max_num_tokens,), dtype=jnp.int32), self._empty_sharding)

        mrope_position_ids_cpu = None
        prefill_embeds_cpu = None
        prefill_embeds_mask_cpu = None
        visual_pos_masks_cpu = None
        deepstack_visual_embeds_cpu = None

        cfg = getattr(self.model, "config", None)
        task_type = getattr(self.model, "_task_type", None)
        is_vlm_model = task_type == "image-text-to-text" or (
            cfg is not None
            and (getattr(cfg, "image_token_id", None) is not None or getattr(cfg, "video_token_id", None) is not None)
            and callable(getattr(self.model, "get_image_features", None))
        )
        uses_mrope_model = is_vlm_model and model_uses_mrope(self.model)

        if is_vlm_model:
            hidden_size = int(getattr(self.model.config.get_text_config(), "hidden_size", 0) or 1)
            prefill_embeds_cpu = numpy.zeros((int(num_tokens), hidden_size), dtype=prefill_embeds_dtype(self.model))
            prefill_embeds_mask_cpu = numpy.zeros((int(num_tokens),), dtype=bool)
            if uses_mrope_model:
                mrope_position_ids_cpu = numpy.zeros((3, int(num_tokens)), dtype=numpy.int32)
                deepstack_indexes = getattr(
                    getattr(self.model.config, "vision_config", None), "deepstack_visual_indexes", None
                )
                deepstack_layers = len(deepstack_indexes) if deepstack_indexes else 0
                if deepstack_layers:
                    visual_pos_masks_cpu = numpy.zeros((int(num_tokens),), dtype=bool)
                    deepstack_visual_embeds_cpu = [
                        numpy.zeros((int(num_tokens), hidden_size), dtype=numpy.float16) for _ in range(deepstack_layers)
                    ]

        # Model-declared per-token side inputs: present in every runtime step of such models, so the compiled
        # signature must carry them too (inert for every other model).
        model_side_inputs_cpu = empty_side_inputs(self.model, int(num_tokens))

        page_table_cpu_dummy = temp_buffer.page_table[0].page_table_cpu
        # Every configured pool contributes the same dynamic leaves in warmup
        # and runtime, even if its page size/slot-update layout differs.
        cache_group_inputs = tuple(
            CacheGroupInputs(
                page_table_cpu=numpy.zeros((max_num_reqs, int(config.max_num_pages_per_req)), dtype=numpy.int32),
                window_identity=tuple(range(max_num_reqs)),
            )
            for config in getattr(self, "cache_group_configs", ())
        )

        (
            dummy_metadata,
            input_ids_buf,
            position_ids_buf,
            scheduled_full,
            active_mask_full,
        ) = self.prepare_batch_metadata(
            cache_group_inputs=cache_group_inputs,
            num_tokens_static=num_tokens,
            scheduled_full_cpu=scheduled_full_cpu,
            active_mask_full_cpu=active_mask_full_cpu,
            input_ids_buf=input_ids_buf,
            position_ids_buf=position_ids_buf,
            token_ids_cpu=temp_buffer.token_ids,  # NumPy arrays from SequenceBuffer
            num_computed_tokens_cpu=temp_buffer.num_computed_tokens,
            temperature_cpu=temp_buffer.temperature,
            top_p_cpu=temp_buffer.top_p,
            top_k_cpu=temp_buffer.top_k,
            min_p_cpu=temp_buffer.min_p,
            frequency_penalties_cpu=temp_buffer.frequency_penalties,
            presence_penalties_cpu=temp_buffer.presence_penalties,
            repetition_penalties_cpu=temp_buffer.repetition_penalties,
            page_table_cpu=page_table_cpu_dummy,
            padded_num_reqs_in=padded_num_reqs,
            window_row_indices_cpu=window_row_indices_cpu,
            recurrent_slot_indices_cpu=recurrent_slot_indices_cpu,
            mrope_position_ids_cpu=mrope_position_ids_cpu,
            prefill_embeds_cpu=prefill_embeds_cpu,
            prefill_embeds_mask_cpu=prefill_embeds_mask_cpu,
            visual_pos_masks_cpu=visual_pos_masks_cpu,
            deepstack_visual_embeds_cpu=deepstack_visual_embeds_cpu,
            model_side_inputs_cpu=model_side_inputs_cpu,
        )

        inputs = StepFunctionInputs(
            kv_pages=kv_pages,
            scheduled_full=scheduled_full,
            req_num_tokens_full=jax.device_put(jnp.full((max_num_reqs,), 10, dtype=jnp.int32), self._empty_sharding),
            active_mask_full=active_mask_full,
            rng_key=jax.device_put(rng_key, self._empty_sharding),
            batch_metadata=dummy_metadata,
        )

        return [self.graphdef, self.graphstate, self.graphother, inputs]


_DEFAULT_EXECUTION_MANAGER_EXECUTE_MODEL = ExecutionManager.execute_model
