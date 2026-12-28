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

"""Model-step compilation/execution for eSurge.

This module isolates the model forward pass (KV-cache update + logits/hidden-states)
from the rest of the execution manager. The ModelStepExecutor is responsible for
building and caching compiled variants of the model step for different token/batch
bucket combinations.

The model step performs:
    1. Reconstruct the full model from split graph components
    2. Prepare cache metadata for paged attention
    3. Execute the transformer forward pass with paged KV cache
    4. Extract hidden states and compute logits for sampling positions
    5. Return updated KV cache and outputs

This separation from the execution manager allows:
    - Independent optimization of the model forward pass
    - Cleaner caching strategy with well-defined keys
    - Easier testing and profiling of model execution
    - Support for different model architectures via the graphdef

Classes:
    ModelStepExecutor: Manages compilation, caching, and execution of the
        model forward pass function.

Example:
    >>> executor = ModelStepExecutor(
    ...     model=model,
    ...     mesh=mesh,
    ...     metadata=cache_config,
    ...     kv_pages_template=kv_cache,
    ...     graphstate_template=graphstate,
    ...     graphother_template=graphother,
    ...     max_num_reqs=32,
    ...     graphdef=graphdef,
    ...     empty_sharding=sharding,
    ...     use_aot_forward=True,
    ... )
    >>>
    >>> # Compile for expected configurations
    >>> executor.compile(
    ...     num_tokens=256,
    ...     padded_num_reqs=16,
    ...     graphdef=graphdef,
    ...     graphstate=graphstate,
    ...     graphother=graphother,
    ...     inputs=dummy_inputs,
    ... )
    >>>
    >>> # Execute model step
    >>> model_fn = executor.get_compiled(num_tokens=256, padded_num_reqs=16)
    >>> outputs = model_fn(graphstate, graphother, kv_pages, batch_metadata)
"""

from __future__ import annotations

import inspect
import typing as tp
from collections import OrderedDict

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from jax import numpy as jnp
from jax.experimental.layout import Format, Layout
from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding

from easydel.caching import (
    HybridCache,
    KDACacheView,
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RaggedPagesMetadata,
    RecurrentCacheView,
    UnifiedAttentionCache,
    UnifiedAttentionCacheConfig,
)
from easydel.caching._abstracts import BaseCache
from easydel.infra.sharding import (
    MeshLike,
    decode_mode_specs,
    record_single_token_rows_queries,
    replicate_on_array_mesh,
    resolve_stage_mesh,
    single_token_rows,
)
from easydel.utils import set_inference_mode

from ..execution_types import BackboneOutputs, BatchMetadata, ModelStepOutputs, StepFunctionInputs, StepI32SlabLayout
from ..pipeline_plan import PipelineInferencePlan
from ..pipeline_runtime import PipelineStageRuntime
from .batch_preparer import compute_v2_slab_tail_layout
from .state_packing import _DEFAULT_MAX_PACKED_BYTES, StatePacker

logger = get_logger("eSurge-ModelExecutor")

_GPU_MAX_PACKED_BYTES = 4 * 1024**3
_GPU_MAX_LEAF_PACK_BYTES = 64 * 1024**2
"""Cap per-leaf byte size packed on GPU (256B-aligned flat slabs) so <=64 MiB dense projections pack while giant MoE/vocab tables stay passthrough."""


class _ReadonlyKvMutatedError(RuntimeError):
    """Raised during trace if a model mutates a candidate readonly KV sidecar leaf."""


def _partition_kv_sidecar_leaves(kv_pages_template: tp.Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split flattened KV cache leaf indices into ``(active_indices, readonly_indices)``.

    ``RecurrentCacheView.{positions, seqlen_offset}`` and ``KDACacheView.positions``
    are never read or written by eSurge ragged/decode kernels. Passing them as
    separate non-donated, non-returned inputs lets JAX dead-input-eliminate them
    from ``kept_var_idx`` and output handlers while preserving 100% in-place
    donation on every mutated cache buffer and automatic trace-time fallback if
    any model ever mutates them.
    """
    views = getattr(kv_pages_template, "views", None)
    if not isinstance(views, (list, tuple)) or not views:
        return (), ()
    try:
        path_leaves, _ = jax.tree_util.tree_flatten_with_path(kv_pages_template)
    except Exception:
        return (), ()
    active: list[int] = []
    readonly: list[int] = []
    for idx, (path, _leaf) in enumerate(path_leaves):
        is_readonly = False
        if len(path) == 3 and getattr(path[0], "name", None) == "views":
            view_idx = getattr(path[1], "idx", None)
            attr_name = getattr(path[2], "name", None)
            if isinstance(view_idx, int) and 0 <= view_idx < len(views) and isinstance(attr_name, str):
                view = views[view_idx]
                if (isinstance(view, RecurrentCacheView) and attr_name in ("positions", "seqlen_offset")) or (
                    isinstance(view, KDACacheView) and attr_name == "positions"
                ):
                    is_readonly = True
        if is_readonly:
            readonly.append(idx)
        else:
            active.append(idx)
    if not readonly:
        return (), ()
    return tuple(active), tuple(readonly)


class _DirectAotFlatCaller:
    """Direct PJRT execution fastpath over an AOT-compiled flat-KV SPMD model step.

    A normal ``compiled(gs_arg, go_arg, kv_leaves, batch_metadata)`` call pays
    C++ ``pjit`` PyTree flattening, ``CallSignature`` hashing/equality, and
    ``shard_arg`` validation across all ~150-350 leaves on every decode step
    even though ``gs_arg`` and ``go_arg`` are static between weight updates and
    ``kv_leaves`` arrive directly from the previous step's own outputs.

    Pre-binds ``const_args`` once and static ``gs_arg``/``go_arg`` leaves once
    per ``graph_args_gen``, splices verified ``kv_leaves`` via a single slice
    assignment, caches pointer-identical non-donated metadata leaves, and calls
    ``xla_executable.execute_sharded(bufs).consume_with_handlers(handlers)``
    directly. Falls back transparently to ``compiled(...)`` on any precondition
    or argument mismatch.
    """

    __slots__ = (
        "_array_impl_type",
        "_bound_go_ref",
        "_bound_graph_gen",
        "_bound_gs_ref",
        "_bound_ro_ref",
        "_bufs",
        "_compiled",
        "_dispatch_flatten",
        "_exec_name",
        "_expected_layer_map",
        "_expected_layout",
        "_expected_meta_num_leaves",
        "_expected_num_cache_groups",
        "_expected_side_input_keys",
        "_fallback_calls",
        "_fallback_logged",
        "_fast_slab_meta",
        "_go_slots",
        "_gs_slots",
        "_handlers",
        "_in_dtypes",
        "_in_layouts",
        "_in_shapes",
        "_in_shardings",
        "_jax_config",
        "_jax_core",
        "_jax_dispatch",
        "_kv_buf_end",
        "_kv_buf_start",
        "_kv_contiguous",
        "_kv_out_matches_in",
        "_kv_reshard_calls",
        "_kv_reshard_logged",
        "_kv_slot_info",
        "_kv_slots",
        "_meta_buf_end",
        "_meta_buf_start",
        "_meta_contiguous",
        "_meta_slot_info",
        "_meta_slots",
        "_meta_treedef",
        "_n_go",
        "_n_gs",
        "_n_kv",
        "_n_ro",
        "_none_kv",
        "_none_meta",
        "_none_ro",
        "_ok_kv_shardings",
        "_ok_meta_shardings",
        "_ok_ro_shardings",
        "_prev_meta_bufs",
        "_prev_meta_leaves",
        "_prev_ro_bufs",
        "_prev_ro_leaves",
        "_reuse_semantics",
        "_ro_buf_end",
        "_ro_buf_start",
        "_ro_contiguous",
        "_ro_slot_info",
        "_ro_slots",
        "_shard_args",
        "_static_layouts",
        "_static_positions",
        "_static_reuse",
        "_static_shardings",
        "_xla_executable",
    )

    @classmethod
    def try_wrap(
        cls,
        compiled: tp.Any,
        *,
        n_gs: int,
        n_go: int,
        n_kv: int,
        n_ro: int = 0,
        sample_metadata: tp.Any = None,
    ) -> tp.Any:
        """Wrap an AOT ``jax.stages.Compiled`` executable when all fastpath preconditions hold."""

        def _reject(reason: str) -> tp.Any:
            logger.debug("eSurge _DirectAotFlatCaller skipped (%s); using compiled() fallback.", reason)
            return compiled

        try:
            from jax._src import config as jax_config
            from jax._src import core as jax_core
            from jax._src import dispatch as jax_dispatch
            from jax._src import tree_util as jax_tree_util
            from jax._src.interpreters import pxla
            from jax._src.lib import xla_client as xc
        except Exception as exc:
            return _reject(f"jax_imports:{exc}")

        params = getattr(compiled, "_params", None)
        mesh_exe = getattr(compiled, "_executable", None)
        if params is None or mesh_exe is None or getattr(params, "is_high", False):
            return _reject("missing_params_or_high")

        unsafe_call = getattr(mesh_exe, "unsafe_call", None)
        if not isinstance(unsafe_call, pxla.ExecuteReplicated):
            return _reject(f"unsafe_call_type:{type(unsafe_call).__name__}")
        if (
            unsafe_call.ordered_effects
            or unsafe_call.has_unordered_effects
            or unsafe_call.has_host_callbacks
            or unsafe_call.mut is not None
            or unsafe_call.pgle_profiler is not None
        ):
            return _reject(
                "effects_or_mut:"
                f"ord={bool(unsafe_call.ordered_effects)},"
                f"unord={bool(unsafe_call.has_unordered_effects)},"
                f"hcb={bool(unsafe_call.has_host_callbacks)},"
                f"mut={unsafe_call.mut is not None},"
                f"pgle={unsafe_call.pgle_profiler is not None}"
            )

        xla_executable = getattr(unsafe_call, "xla_executable", None)
        in_handler = getattr(unsafe_call, "in_handler", None)
        out_handler = getattr(unsafe_call, "out_handler", None)
        if xla_executable is None or in_handler is None or out_handler is None:
            return _reject("missing_xla_or_handlers")

        handlers = getattr(out_handler, "handlers", None)
        if handlers is None or len(handlers) != int(n_kv) + 3:
            return _reject(f"out_handlers_len:{None if handlers is None else len(handlers)}!={int(n_kv) + 3}")

        expected_out_tree = jax.tree_util.tree_structure((tuple([0] * int(n_kv)), 0, 0, 0))
        if getattr(params, "out_tree", None) != expected_out_tree:
            return _reject("out_tree_mismatch")

        in_tree = getattr(params, "in_tree", None)
        if in_tree is None:
            return _reject("missing_in_tree")
        top_children = in_tree.children()
        if len(top_children) != 2:
            return _reject(f"top_children_len:{len(top_children)}")
        n_ro_int = int(n_ro)
        expected_n_args = 5 if n_ro_int > 0 else 4
        args_children = top_children[0].children()
        if len(args_children) != expected_n_args:
            return _reject(f"args_children_len:{len(args_children)}!={expected_n_args}")
        if (
            args_children[0] != jax.tree_util.tree_structure(tuple([0] * int(n_gs)))
            or args_children[1] != jax.tree_util.tree_structure(tuple([0] * int(n_go)))
            or args_children[2] != jax.tree_util.tree_structure(tuple([0] * int(n_kv)))
        ):
            return _reject("arg_treedef_mismatch")
        if n_ro_int > 0:
            if args_children[3] != jax.tree_util.tree_structure(tuple([0] * n_ro_int)):
                return _reject("ro_treedef_mismatch")
            meta_treedef = args_children[4]
        else:
            meta_treedef = args_children[3]

        kept_var_idx = getattr(unsafe_call, "kept_var_idx", None)
        if kept_var_idx is None:
            return _reject("missing_kept_var_idx")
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
            return _reject("in_metadata_len_mismatch")

        const_args = list(getattr(params, "const_args", ()))
        n_const = len(const_args)
        gs_start = n_const
        go_start = gs_start + int(n_gs)
        kv_start = go_start + int(n_go)
        ro_start = kv_start + int(n_kv)
        meta_start = ro_start + n_ro_int
        meta_end = meta_start + int(meta_treedef.num_leaves)

        const_slots: list[tuple[int, int]] = []
        gs_slots: list[tuple[int, int]] = []
        go_slots: list[tuple[int, int]] = []
        kv_slots: list[tuple[int, int]] = []
        ro_slots: list[tuple[int, int]] = []
        meta_slots: list[tuple[int, int]] = []
        for pos, raw_idx in enumerate(kept_sorted):
            if raw_idx < n_const:
                const_slots.append((pos, raw_idx))
            elif raw_idx < go_start:
                gs_slots.append((pos, raw_idx - gs_start))
            elif raw_idx < kv_start:
                go_slots.append((pos, raw_idx - go_start))
            elif raw_idx < ro_start:
                kv_slots.append((pos, raw_idx - kv_start))
            elif raw_idx < meta_start:
                ro_slots.append((pos, raw_idx - ro_start))
            elif raw_idx < meta_end:
                meta_slots.append((pos, raw_idx - meta_start))
            else:
                return _reject(f"raw_idx_oob:{raw_idx}>={meta_end}")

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
            except Exception as exc:
                return _reject(f"const_shard_failed:{exc}")

        kv_contiguous = len(kv_slots) == int(n_kv) and (
            n_kv == 0 or all(kv_slots[i] == (kv_slots[0][0] + i, i) for i in range(int(n_kv)))
        )
        kv_buf_start = kv_slots[0][0] if (kv_contiguous and n_kv > 0) else 0
        kv_buf_end = kv_buf_start + int(n_kv)

        meta_contiguous = bool(meta_slots) and all(
            meta_slots[i][0] == meta_slots[0][0] + i for i in range(len(meta_slots))
        )
        meta_buf_start = meta_slots[0][0] if meta_contiguous else 0
        meta_buf_end = meta_buf_start + len(meta_slots)

        ro_contiguous = bool(ro_slots) and all(ro_slots[i][0] == ro_slots[0][0] + i for i in range(len(ro_slots)))
        ro_buf_start = ro_slots[0][0] if ro_contiguous else 0
        ro_buf_end = ro_buf_start + len(ro_slots)

        out_avals = getattr(mesh_exe, "out_avals", None)
        out_shardings = getattr(out_handler, "out_shardings", None)
        xla_in_layouts = getattr(mesh_exe, "_xla_in_layouts", None)
        xla_out_layouts = getattr(mesh_exe, "_xla_out_layouts", None)
        kv_out_matches_in = False
        if (
            out_avals is not None
            and out_shardings is not None
            and len(out_avals) >= int(n_kv)
            and len(out_shardings) >= int(n_kv)
        ):
            kv_out_matches_in = all(
                tuple(out_avals[k_idx].shape) == tuple(in_avals[pos].shape)
                and out_avals[k_idx].dtype == in_avals[pos].dtype
                and out_shardings[k_idx] == in_shardings[pos]
                and (
                    (
                        in_layouts[pos] is None
                        and (
                            xla_in_layouts is None
                            or xla_out_layouts is None
                            or (
                                pos < len(xla_in_layouts)
                                and k_idx < len(xla_out_layouts)
                                and xla_out_layouts[k_idx] == xla_in_layouts[pos]
                            )
                        )
                    )
                    or (
                        in_layouts[pos] is not None
                        and xla_out_layouts is not None
                        and k_idx < len(xla_out_layouts)
                        and xla_out_layouts[k_idx] == in_layouts[pos]
                    )
                )
                for pos, k_idx in kv_slots
            )

        fast_slab_meta = False
        expected_layout = None
        expected_layer_map: tuple[int, ...] = ()
        expected_meta_num_leaves = 0
        expected_num_cache_groups = 0
        expected_side_input_keys: tuple[str, ...] = ()
        dispatch_flatten = jax_tree_util.dispatch_registry.flatten
        if (
            type(sample_metadata) is BatchMetadata
            and sample_metadata.packed_step_i32 is not None
            and sample_metadata.step_i32_layout is not None
            and sample_metadata.step_i32_layout.includes_tokens
            and sample_metadata.pages_tables is not None
            and sample_metadata.input_token_handoff_positions is not None
            and sample_metadata.input_token_handoff_ids is not None
            and sample_metadata.input_token_handoff_count is not None
            and sample_metadata.input_token_handoff_offset is not None
            and (
                sample_metadata.model_side_inputs is None
                or (type(sample_metadata.model_side_inputs) is dict and len(sample_metadata.model_side_inputs) > 0)
            )
        ):
            side_keys: tuple[str, ...] = ()
            side_leaves: tuple[tp.Any, ...] = ()
            if sample_metadata.model_side_inputs is not None:
                side_keys = tuple(sorted(sample_metadata.model_side_inputs.keys()))
                side_leaves = tuple(sample_metadata.model_side_inputs[k] for k in side_keys)
            group_pages = tuple(
                g.pages_tables for g in sample_metadata.cache_groups if getattr(g, "pages_tables", None) is not None
            )
            if len(group_pages) == len(sample_metadata.cache_groups):
                direct_leaves = (
                    sample_metadata.pages_tables,
                    sample_metadata.packed_step_i32,
                    sample_metadata.input_token_handoff_positions,
                    sample_metadata.input_token_handoff_ids,
                    sample_metadata.input_token_handoff_count,
                    sample_metadata.input_token_handoff_offset,
                    *side_leaves,
                    *group_pages,
                )
                flat_leaves, flat_treedef = dispatch_flatten(sample_metadata)
                if (
                    flat_treedef == meta_treedef
                    and len(flat_leaves) == len(direct_leaves)
                    and all(a is b for a, b in zip(flat_leaves, direct_leaves, strict=True))
                ):
                    fast_slab_meta = True
                    expected_layout = sample_metadata.step_i32_layout
                    expected_layer_map = sample_metadata.layer_to_cache_group
                    expected_meta_num_leaves = len(direct_leaves)
                    expected_num_cache_groups = len(sample_metadata.cache_groups)
                    expected_side_input_keys = side_keys

        in_shapes_t = tuple(tuple(a.shape) for a in in_avals)
        in_dtypes_t = tuple(a.dtype for a in in_avals)
        in_shardings_t = tuple(in_shardings)
        in_layouts_t = tuple(in_layouts)

        self = cls.__new__(cls)
        self._compiled = compiled
        self._xla_executable = xla_executable
        self._handlers = handlers
        self._bufs = bufs
        self._n_gs = int(n_gs)
        self._n_go = int(n_go)
        self._n_kv = int(n_kv)
        self._n_ro = n_ro_int
        self._gs_slots = tuple(gs_slots)
        self._go_slots = tuple(go_slots)
        self._kv_slots = tuple(kv_slots)
        self._ro_slots = tuple(ro_slots)
        self._meta_slots = tuple(meta_slots)
        self._kv_slot_info = tuple(
            (k, pos, k_idx, in_shapes_t[pos], in_dtypes_t[pos], in_shardings_t[pos], in_layouts_t[pos])
            for k, (pos, k_idx) in enumerate(kv_slots)
        )
        self._ro_slot_info = tuple(
            (k, pos, r_idx, in_shapes_t[pos], in_dtypes_t[pos], in_shardings_t[pos], in_layouts_t[pos])
            for k, (pos, r_idx) in enumerate(ro_slots)
        )
        _CACHEABLE_META_LEAF_NAMES = frozenset(
            {
                "pages_tables",
                "input_token_handoff_positions",
                "input_token_handoff_count",
                "input_token_handoff_offset",
            }
        )
        meta_path_leaves, _ = jax.tree_util.tree_flatten_with_path(sample_metadata)
        meta_leaf_cacheable = tuple(
            bool(path and getattr(path[-1], "name", None) in _CACHEABLE_META_LEAF_NAMES)
            for path, _leaf in meta_path_leaves
        )
        self._meta_slot_info = tuple(
            (
                k,
                pos,
                m_idx,
                in_shapes_t[pos],
                in_dtypes_t[pos],
                in_shardings_t[pos],
                in_layouts_t[pos],
                meta_leaf_cacheable[m_idx] if m_idx < len(meta_leaf_cacheable) else False,
            )
            for k, (pos, m_idx) in enumerate(meta_slots)
        )
        self._ok_kv_shardings = [in_shardings_t[pos] for pos, _ in kv_slots]
        self._ok_ro_shardings = [in_shardings_t[pos] for pos, _ in ro_slots]
        self._ok_meta_shardings = [in_shardings_t[pos] for pos, _ in meta_slots]
        self._fallback_calls = 0
        self._fallback_logged = False
        self._kv_reshard_calls = 0
        self._kv_reshard_logged = False
        self._exec_name = str(getattr(unsafe_call, "name", "model_step"))
        self._kv_contiguous = kv_contiguous
        self._kv_buf_start = kv_buf_start
        self._kv_buf_end = kv_buf_end
        self._meta_contiguous = meta_contiguous
        self._meta_buf_start = meta_buf_start
        self._meta_buf_end = meta_buf_end
        self._ro_contiguous = ro_contiguous
        self._ro_buf_start = ro_buf_start
        self._ro_buf_end = ro_buf_end
        self._none_kv = [None] * int(n_kv)
        self._none_meta = [None] * len(meta_slots)
        self._none_ro = [None] * len(ro_slots)
        self._kv_out_matches_in = kv_out_matches_in
        self._meta_treedef = meta_treedef
        self._fast_slab_meta = fast_slab_meta
        self._expected_layout = expected_layout
        self._expected_layer_map = expected_layer_map
        self._expected_meta_num_leaves = expected_meta_num_leaves
        self._expected_num_cache_groups = expected_num_cache_groups
        self._expected_side_input_keys = expected_side_input_keys
        self._in_shapes = in_shapes_t
        self._in_dtypes = in_dtypes_t
        self._in_shardings = in_shardings_t
        self._in_layouts = in_layouts_t
        static_positions = [pos for pos, _ in gs_slots] + [pos for pos, _ in go_slots]
        self._static_positions = tuple(static_positions)
        self._static_shardings = [in_shardings[pos] for pos in static_positions]
        self._static_layouts = [in_layouts[pos] for pos in static_positions]
        self._static_reuse = [reuse_semantics] * len(static_positions)
        self._prev_meta_leaves = [None] * len(meta_slots)
        self._prev_meta_bufs = [None] * len(meta_slots)
        self._prev_ro_leaves = [None] * len(ro_slots)
        self._prev_ro_bufs = [None] * len(ro_slots)
        self._bound_graph_gen = -1
        self._bound_gs_ref = None
        self._bound_go_ref = None
        self._bound_ro_ref = None
        self._shard_args = pxla.shard_args
        self._reuse_semantics = reuse_semantics
        self._array_impl_type = xc.ArrayImpl
        self._dispatch_flatten = dispatch_flatten
        self._jax_core = jax_core
        self._jax_dispatch = jax_dispatch
        self._jax_config = jax_config
        return self

    def clear_bound_graph_args(self) -> None:
        """Release cached static weight, readonly KV, and metadata device references from ``_bufs``."""
        bufs = self._bufs
        for pos in self._static_positions:
            bufs[pos] = None
        for i in range(len(self._ok_kv_shardings)):
            self._ok_kv_shardings[i] = self._kv_slot_info[i][5]
        for i in range(len(self._prev_meta_leaves)):
            self._prev_meta_leaves[i] = None
            self._prev_meta_bufs[i] = None
            self._ok_meta_shardings[i] = self._meta_slot_info[i][5]
        for i in range(len(self._prev_ro_leaves)):
            self._prev_ro_leaves[i] = None
            self._prev_ro_bufs[i] = None
            self._ok_ro_shardings[i] = self._ro_slot_info[i][5]
        self._bound_graph_gen = -1
        self._bound_gs_ref = None
        self._bound_go_ref = None
        self._bound_ro_ref = None

    def _clear_dynamic_bufs(self) -> None:
        bufs = self._bufs
        if self._kv_contiguous:
            bufs[self._kv_buf_start : self._kv_buf_end] = self._none_kv
        else:
            for pos, _ in self._kv_slots:
                bufs[pos] = None
        if self._ro_slots:
            if self._ro_contiguous:
                bufs[self._ro_buf_start : self._ro_buf_end] = self._none_ro
            else:
                for pos, _ in self._ro_slots:
                    bufs[pos] = None
        if self._meta_contiguous:
            bufs[self._meta_buf_start : self._meta_buf_end] = self._none_meta
        else:
            for pos, _ in self._meta_slots:
                bufs[pos] = None

    def _call_fallback(
        self,
        gs_arg: tp.Any,
        go_arg: tp.Any,
        kv_leaves: tp.Any,
        ro_kv_leaves: tp.Any,
        batch_metadata: tp.Any,
        reason: str = "mismatch",
    ) -> tuple[tuple[tp.Any, ...], tp.Any, tp.Any, tp.Any]:
        self._fallback_calls += 1
        if not self._fallback_logged:
            self._fallback_logged = True
            logger.warning("eSurge _DirectAotFlatCaller[%s] fell back to compiled() (%s).", self._exec_name, reason)
        if self._n_ro > 0:
            return self._compiled(gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata)
        return self._compiled(gs_arg, go_arg, kv_leaves, batch_metadata)

    def _bind_static_graph_args(self, gs_arg: tp.Any, go_arg: tp.Any, graph_args_gen: int) -> bool:
        if (
            type(gs_arg) is not tuple
            or len(gs_arg) != self._n_gs
            or type(go_arg) is not tuple
            or len(go_arg) != self._n_go
        ):
            return False
        if not self._static_positions:
            self._bound_graph_gen = graph_args_gen
            self._bound_gs_ref = gs_arg
            self._bound_go_ref = go_arg
            return True
        arr_t = self._array_impl_type
        in_shapes = self._in_shapes
        in_dtypes = self._in_dtypes
        static_leaves: list[tp.Any] = []
        for pos, idx in self._gs_slots:
            leaf = gs_arg[idx]
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != in_shapes[pos]
                or leaf.dtype != in_dtypes[pos]
            ):
                return False
            static_leaves.append(leaf)
        for pos, idx in self._go_slots:
            leaf = go_arg[idx]
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != in_shapes[pos]
                or leaf.dtype != in_dtypes[pos]
            ):
                return False
            static_leaves.append(leaf)
        try:
            sharded = self._shard_args(
                self._static_shardings,
                self._static_layouts,
                self._static_reuse,
                static_leaves,
            )
        except Exception:
            return False
        bufs = self._bufs
        for pos, buf in zip(self._static_positions, sharded, strict=True):
            bufs[pos] = buf
        self._bound_graph_gen = graph_args_gen
        self._bound_gs_ref = gs_arg
        self._bound_go_ref = go_arg
        return True

    def call_fast(
        self,
        gs_arg: tp.Any,
        go_arg: tp.Any,
        kv_leaves: tp.Any,
        batch_metadata: tp.Any,
        *,
        ro_kv_leaves: tp.Any = None,
        fast_meta_leaves: tuple[tp.Any, ...] | None = None,
        graph_args_gen: int = -1,
        kv_verified: bool = False,
    ) -> tuple[tuple[tp.Any, ...], tp.Any, tp.Any, tp.Any]:
        """Dispatch directly to PJRT ``execute_sharded``, falling back to ``compiled`` on mismatch."""
        if (
            not self._jax_core.trace_state_clean()
            or self._jax_dispatch.needs_check_special()
            or self._jax_config.no_execution.value
        ):
            return self._call_fallback(
                gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="trace_or_check_special"
            )

        if (
            graph_args_gen < 0
            or graph_args_gen != self._bound_graph_gen
            or gs_arg is not self._bound_gs_ref
            or go_arg is not self._bound_go_ref
        ):
            if not self._bind_static_graph_args(gs_arg, go_arg, graph_args_gen):
                return self._call_fallback(
                    gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="bind_static_failed"
                )

        if type(kv_leaves) is not tuple or len(kv_leaves) != self._n_kv:
            return self._call_fallback(
                gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="kv_tuple_mismatch"
            )
        if self._n_ro > 0 and (type(ro_kv_leaves) is not tuple or len(ro_kv_leaves) != self._n_ro):
            return self._call_fallback(
                gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="ro_tuple_mismatch"
            )

        expected_side_keys = self._expected_side_input_keys
        meta_leaves: tp.Sequence[tp.Any]
        if (
            fast_meta_leaves is not None
            and self._fast_slab_meta
            and type(batch_metadata) is BatchMetadata
            and batch_metadata.step_i32_layout == self._expected_layout
            and batch_metadata.layer_to_cache_group == self._expected_layer_map
            and len(batch_metadata.cache_groups) == self._expected_num_cache_groups
            and len(fast_meta_leaves) == self._expected_meta_num_leaves
            and (
                batch_metadata.model_side_inputs is None
                if not expected_side_keys
                else (
                    type(batch_metadata.model_side_inputs) is dict
                    and len(batch_metadata.model_side_inputs) == len(expected_side_keys)
                    and all(k in batch_metadata.model_side_inputs for k in expected_side_keys)
                )
            )
        ):
            meta_leaves = fast_meta_leaves
        elif (
            self._fast_slab_meta
            and self._expected_num_cache_groups == 0
            and not expected_side_keys
            and type(batch_metadata) is BatchMetadata
            and batch_metadata.step_i32_layout == self._expected_layout
            and batch_metadata.layer_to_cache_group == self._expected_layer_map
            and not batch_metadata.cache_groups
            and batch_metadata.input_ids_buf is None
            and batch_metadata.position_ids_buf is None
            and batch_metadata.packed_qsl_seqlens is None
            and batch_metadata.packed_i32_padded is None
            and batch_metadata.packed_f32_padded is None
            and batch_metadata.packed_misc_i32 is None
            and batch_metadata.dp_query_start_loc is None
            and batch_metadata.dp_request_distribution is None
            and batch_metadata.dp_context_lens is None
            and batch_metadata.dp_recurrent_state_indices is None
            and batch_metadata.num_tokens is None
            and batch_metadata.slot_mapping is None
            and batch_metadata.num_kv_update_slices is None
            and batch_metadata.pixel_values is None
            and batch_metadata.image_grid_thw is None
            and batch_metadata.pixel_values_videos is None
            and batch_metadata.video_grid_thw is None
            and batch_metadata.mrope_position_ids is None
            and batch_metadata.prefill_embeds is None
            and batch_metadata.prefill_embeds_mask is None
            and batch_metadata.visual_pos_masks is None
            and batch_metadata.deepstack_visual_embeds is None
            and batch_metadata.model_side_inputs is None
            and batch_metadata.spec_recurrent_commit is None
            and batch_metadata.pages_tables is not None
            and batch_metadata.packed_step_i32 is not None
            and batch_metadata.input_token_handoff_positions is not None
            and batch_metadata.input_token_handoff_ids is not None
            and batch_metadata.input_token_handoff_count is not None
            and batch_metadata.input_token_handoff_offset is not None
        ):
            meta_leaves = (
                batch_metadata.pages_tables,
                batch_metadata.packed_step_i32,
                batch_metadata.input_token_handoff_positions,
                batch_metadata.input_token_handoff_ids,
                batch_metadata.input_token_handoff_count,
                batch_metadata.input_token_handoff_offset,
            )
        else:
            meta_leaves, meta_treedef = self._dispatch_flatten(batch_metadata)
            if meta_treedef != self._meta_treedef:
                return self._call_fallback(
                    gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="meta_treedef_mismatch"
                )

        bufs = self._bufs
        arr_t = self._array_impl_type

        if self._ro_slot_info:
            prev_ro_leaves = self._prev_ro_leaves
            prev_ro_bufs = self._prev_ro_bufs
            if ro_kv_leaves is self._bound_ro_ref and all(b is not None and not b.is_deleted() for b in prev_ro_bufs):
                if self._ro_contiguous:
                    bufs[self._ro_buf_start : self._ro_buf_end] = prev_ro_bufs
                else:
                    for k, (pos, _) in enumerate(self._ro_slots):
                        bufs[pos] = prev_ro_bufs[k]
            else:
                ok_ro_shardings = self._ok_ro_shardings
                for k, pos, r_idx, exp_shape, exp_dtype, exp_sharding, exp_layout in self._ro_slot_info:
                    leaf = ro_kv_leaves[r_idx]
                    if leaf is prev_ro_leaves[k] and not prev_ro_bufs[k].is_deleted():
                        bufs[pos] = prev_ro_bufs[k]
                        continue
                    if (
                        (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                        or leaf.is_deleted()
                        or leaf.shape != exp_shape
                        or leaf.dtype != exp_dtype
                    ):
                        self._bound_ro_ref = None
                        self._clear_dynamic_bufs()
                        return self._call_fallback(
                            gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="ro_shape_dtype"
                        )
                    leaf_sharding = leaf.sharding
                    if leaf_sharding is ok_ro_shardings[k] or leaf_sharding is exp_sharding:
                        sharding_ok = True
                    elif leaf_sharding == exp_sharding:
                        ok_ro_shardings[k] = leaf_sharding
                        sharding_ok = True
                    else:
                        sharding_ok = False
                    if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                        buf = leaf
                    else:
                        try:
                            buf = self._shard_args([exp_sharding], [exp_layout], [self._reuse_semantics], [leaf])[0]
                        except Exception:
                            self._bound_ro_ref = None
                            self._clear_dynamic_bufs()
                            return self._call_fallback(
                                gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="ro_shard_failed"
                            )
                    prev_ro_leaves[k] = leaf
                    prev_ro_bufs[k] = buf
                    bufs[pos] = buf
                self._bound_ro_ref = ro_kv_leaves

        prev_leaves = self._prev_meta_leaves
        prev_bufs = self._prev_meta_bufs
        ok_meta_shardings = self._ok_meta_shardings
        for k, pos, m_idx, exp_shape, exp_dtype, exp_sharding, exp_layout, cacheable in self._meta_slot_info:
            leaf = meta_leaves[m_idx]
            if cacheable and leaf is prev_leaves[k] and not prev_bufs[k].is_deleted():
                bufs[pos] = prev_bufs[k]
                continue
            if (
                (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                or leaf.is_deleted()
                or leaf.shape != exp_shape
                or leaf.dtype != exp_dtype
            ):
                self._clear_dynamic_bufs()
                return self._call_fallback(
                    gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="meta_shape_dtype"
                )
            leaf_sharding = leaf.sharding
            if leaf_sharding is ok_meta_shardings[k] or leaf_sharding is exp_sharding:
                sharding_ok = True
            elif leaf_sharding == exp_sharding:
                ok_meta_shardings[k] = leaf_sharding
                sharding_ok = True
            else:
                sharding_ok = False
            if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                buf = leaf
            else:
                try:
                    buf = self._shard_args([exp_sharding], [exp_layout], [self._reuse_semantics], [leaf])[0]
                except Exception:
                    self._clear_dynamic_bufs()
                    return self._call_fallback(
                        gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata, reason="meta_shard_failed"
                    )
            if cacheable:
                prev_leaves[k] = leaf
                prev_bufs[k] = buf
            bufs[pos] = buf

        if kv_verified and self._kv_out_matches_in:
            if self._kv_contiguous:
                bufs[self._kv_buf_start : self._kv_buf_end] = kv_leaves
            else:
                for pos, k_idx in self._kv_slots:
                    bufs[pos] = kv_leaves[k_idx]
        else:
            ok_kv_shardings = self._ok_kv_shardings
            miss_positions: list[int] | None = None
            miss_shardings: list[tp.Any] | None = None
            miss_layouts: list[tp.Any] | None = None
            miss_leaves: list[tp.Any] | None = None
            first_miss_detail: str | None = None
            for k, pos, k_idx, exp_shape, exp_dtype, exp_sharding, exp_layout in self._kv_slot_info:
                leaf = kv_leaves[k_idx]
                if (
                    (type(leaf) is not arr_t and not isinstance(leaf, arr_t))
                    or leaf.is_deleted()
                    or leaf.shape != exp_shape
                    or leaf.dtype != exp_dtype
                ):
                    self._clear_dynamic_bufs()
                    return self._call_fallback(
                        gs_arg,
                        go_arg,
                        kv_leaves,
                        ro_kv_leaves,
                        batch_metadata,
                        reason=(
                            f"kv_shape_dtype[k_idx={k_idx},got=({getattr(leaf, 'shape', None)},"
                            f"{getattr(leaf, 'dtype', None)}),exp=({exp_shape},{exp_dtype})]"
                        ),
                    )
                leaf_sharding = leaf.sharding
                if leaf_sharding is ok_kv_shardings[k] or leaf_sharding is exp_sharding:
                    sharding_ok = True
                elif leaf_sharding == exp_sharding:
                    ok_kv_shardings[k] = leaf_sharding
                    sharding_ok = True
                else:
                    sharding_ok = False
                if sharding_ok and (exp_layout is None or leaf.format.layout == exp_layout):
                    bufs[pos] = leaf
                    continue
                if miss_positions is None:
                    miss_positions = [pos]
                    miss_shardings = [exp_sharding]
                    miss_layouts = [exp_layout]
                    miss_leaves = [leaf]
                    if not self._kv_reshard_logged:
                        first_miss_detail = (
                            f"k_idx={k_idx},shape={exp_shape},sharding_ok={sharding_ok},"
                            f"got_sh={leaf_sharding},exp_sh={exp_sharding},"
                            f"got_layout={getattr(getattr(leaf, 'format', None), 'layout', None)},"
                            f"exp_layout={exp_layout},kv_out_matches_in={self._kv_out_matches_in}"
                        )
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
                except Exception as exc:
                    self._clear_dynamic_bufs()
                    return self._call_fallback(
                        gs_arg,
                        go_arg,
                        kv_leaves,
                        ro_kv_leaves,
                        batch_metadata,
                        reason=f"kv_shard_failed:{exc}",
                    )
                for pos, buf in zip(miss_positions, resharded, strict=True):
                    bufs[pos] = buf
                self._kv_reshard_calls += 1
                if not self._kv_reshard_logged:
                    self._kv_reshard_logged = True
                    logger.warning(
                        "eSurge _DirectAotFlatCaller[%s] rewrapped %d/%d KV leaves via shard_args (%s).",
                        self._exec_name,
                        len(miss_positions),
                        len(self._kv_slot_info),
                        first_miss_detail,
                    )

        try:
            results = self._xla_executable.execute_sharded(bufs)
            out = results.consume_with_handlers(self._handlers)
        finally:
            self._clear_dynamic_bufs()

        n_kv = self._n_kv
        return tuple(out[:n_kv]), out[n_kv], out[n_kv + 1], out[n_kv + 2]

    def __call__(self, *args: tp.Any) -> tuple[tuple[tp.Any, ...], tp.Any, tp.Any, tp.Any]:
        if self._n_ro > 0 and len(args) == 5:
            gs_arg, go_arg, kv_leaves, ro_kv_leaves, batch_metadata = args
            return self.call_fast(
                gs_arg,
                go_arg,
                kv_leaves,
                batch_metadata,
                ro_kv_leaves=ro_kv_leaves,
                graph_args_gen=-1,
                kv_verified=False,
            )
        if self._n_ro == 0 and len(args) == 4:
            gs_arg, go_arg, kv_leaves, batch_metadata = args
            return self.call_fast(gs_arg, go_arg, kv_leaves, batch_metadata, graph_args_gen=-1, kv_verified=False)
        return self._compiled(*args)

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._compiled, name)


class _FlatKVModelStepProxy:
    """Public ``ModelStepOutputs`` adapter over a flat-KV compiled executable.

    Forwards attribute lookups (e.g. ``as_text()``, ``cost_analysis()``,
    ``memory_analysis()``, ``input_formats``) directly to the wrapped
    ``jax.stages.Compiled`` executable so introspection callers remain
    transparently compatible with the non-flat path.
    """

    __slots__ = ("_active_indices", "_compiled", "_kv_treedef", "_readonly_indices", "_readonly_shardings")

    def __init__(
        self,
        compiled: tp.Any,
        kv_treedef: tp.Any,
        *,
        active_indices: tuple[int, ...] = (),
        readonly_indices: tuple[int, ...] = (),
        readonly_shardings: tuple[tp.Any, ...] = (),
    ) -> None:
        self._compiled = compiled
        self._kv_treedef = kv_treedef
        self._active_indices = active_indices
        self._readonly_indices = readonly_indices
        self._readonly_shardings = readonly_shardings

    def __call__(
        self,
        graphstate_: tp.Any,
        graphother_: tp.Any,
        kv_pages_: tp.Any,
        metadata_: tp.Any,
    ) -> ModelStepOutputs:
        all_leaves = jax.tree_util.tree_leaves(kv_pages_)
        if self._readonly_indices:
            active_leaves = tuple(all_leaves[i] for i in self._active_indices)
            readonly_leaves_raw = [all_leaves[i] for i in self._readonly_indices]
            readonly_leaves = tuple(
                (
                    jax.device_put(leaf, sh)
                    if getattr(sh, "is_fully_addressable", True)
                    else jax.make_array_from_process_local_data(sh, np.asarray(leaf))
                )
                if sh is not None
                and isinstance(getattr(leaf, "sharding", None), SingleDeviceSharding)
                and not isinstance(sh, SingleDeviceSharding)
                else leaf
                for leaf, sh in zip(readonly_leaves_raw, self._readonly_shardings, strict=True)
            )
            active_out, hidden_states_, logits_, greedy_tokens_ = self._compiled(
                graphstate_,
                graphother_,
                active_leaves,
                readonly_leaves,
                metadata_,
            )
            merged: list[tp.Any] = [None] * len(all_leaves)
            for idx, leaf in zip(self._active_indices, active_out, strict=True):
                merged[idx] = leaf
            for idx, leaf in zip(self._readonly_indices, readonly_leaves, strict=True):
                merged[idx] = leaf
            kv_out_leaves: tp.Sequence[tp.Any] = merged
        else:
            kv_out_leaves, hidden_states_, logits_, greedy_tokens_ = self._compiled(
                graphstate_,
                graphother_,
                tuple(all_leaves),
                metadata_,
            )
        return ModelStepOutputs(
            kv_pages=jax.tree_util.tree_unflatten(self._kv_treedef, kv_out_leaves),
            hidden_states=hidden_states_,
            logits=logits_,
            greedy_tokens=greedy_tokens_,
        )

    def __getattr__(self, name: str) -> tp.Any:
        return getattr(self._compiled, name)


def _resolve_state_packer_budget_bytes() -> int:
    """Resolve the per-device HBM budget for :class:`StatePacker` copies.

    On large-HBM GPUs (e.g. B300/H200/H100), scaling the per-device packing
    budget up to 15% of currently free allocator memory (capped at 4 GiB) packs
    nearly all per-layer projections across 48-92+ layers, cutting the flat
    ``graphstate`` argument count from hundreds of leaves down to a few dozen.
    Falls back cleanly to :data:`_DEFAULT_MAX_PACKED_BYTES` on TPU or when
    device memory stats are unavailable.
    """
    try:
        if jax.default_backend() != "gpu":
            return _DEFAULT_MAX_PACKED_BYTES
        if jax.process_count() > 1:
            # Multi-host GPU collectives require every host to construct an
            # identical StatePacker plan; avoid process-local memory_stats().
            return _DEFAULT_MAX_PACKED_BYTES
        devices = jax.local_devices()
        if not devices:
            return _DEFAULT_MAX_PACKED_BYTES
        stats = devices[0].memory_stats()
        if not isinstance(stats, dict):
            return _DEFAULT_MAX_PACKED_BYTES
        bytes_limit = int(stats.get("bytes_limit", 0) or 0)
        bytes_in_use = int(stats.get("bytes_in_use", 0) or 0)
        if bytes_limit <= 0:
            return _DEFAULT_MAX_PACKED_BYTES
        free_bytes = max(0, bytes_limit - bytes_in_use)
        return min(_GPU_MAX_PACKED_BYTES, int(free_bytes * 0.15))
    except Exception:
        return _DEFAULT_MAX_PACKED_BYTES


if tp.TYPE_CHECKING:
    from easydel.infra import EasyDeLBaseModule
    from easydel.infra.etils import MpMdSchedulers


_MAX_RELAYOUT_SHARED_BYTES = 256 * 1024**2
"""Per-device budget for graph-argument leaves copied into the layout the decode program prefers.

Leaves the executor owns (stacked :class:`StatePacker` groups) are relayouted in place of their old buffer; leaves
shared with the model state (passthrough leaves) coexist with the model's copy, so only those count against this budget.
"""

DECODE_LAYOUT_MAX_TOKENS_PER_REQ = 4
"""Largest token bucket, in slots per request-bucket slot, whose general SPMD model step traces under the decode layout.

The decode layout (:func:`~easydel.infra.sharding.decode_mode_specs`) keeps the residual stream replicated over the
tensor axis, which removes per-layer collectives and pays off while a step carries few tokens per request; it changes
sharding only, so every row shape (decode, prefill chunk, verify window) runs under it. Measured on 16 TPU v5p chips
(GLM-5.3-Flash W8A8 at ep4 x tp4, request bucket 32) on compile-shaped inputs, general program against its
decode-layout twin: 32.57 / 28.63 ms at 64 tokens, 38.55 / 35.37 at 128, 45.21 / 45.00 at 256 and 57.85 / 66.09 at
512. Pairs up to this ratio therefore trace their one program under the decode layout (mixed steps with a short prefill
chunk and speculative verify windows run it too); larger pairs keep the general layout and get a pure-decode twin only
where a pure-decode window lands on them (see ``CompileOrchestrator._decode_layout_pairs``). A pair within the ratio gets
that twin too when tracing its general program asked whether every row holds at most one token
(:func:`~easydel.infra.sharding.inference_mode_single_token_rows`): the twin is traced under that promise.
"""


def traces_decode_layout(num_tokens: int, padded_num_reqs: int) -> bool:
    """Whether the general SPMD model step of a bucket pair traces under the decode layout.

    Args:
        num_tokens: Token bucket.
        padded_num_reqs: Request bucket.

    Returns:
        ``True`` when ``num_tokens <= DECODE_LAYOUT_MAX_TOKENS_PER_REQ * padded_num_reqs``.
    """
    return int(num_tokens) <= DECODE_LAYOUT_MAX_TOKENS_PER_REQ * int(padded_num_reqs)


_RECURRENT_LAYER_TYPES = frozenset(
    {"linear_attention", "kda_linear_attention", "parallel_hybrid", "hybrid", "hybrid_sliding"}
)


def resolve_serving_vocab_size(config_or_model: tp.Any) -> int:
    """Resolve the effective output vocabulary width for eSurge serving.

    Matches :func:`easydel.infra.loss_utils._resolve_module_vocab_size` so
    sampler buffers, penalty tables, and AOT compilation agree with the
    model's LM head output width:

    1. ``total_vocab_size`` (joint multimodal/auxiliary output vocabulary)
    2. ``unpadded_vocab_size`` (unpadded LM head narrower than padded embeddings)
    3. ``vocab_size`` (standard vocabulary width)

    Args:
        config_or_model: Either an :class:`EasyDeLBaseModule` or a config object.

    Returns:
        Positive integer vocabulary width emitted by the LM head.

    Raises:
        AttributeError: If no positive vocabulary width can be resolved.
    """
    config = getattr(config_or_model, "config", config_or_model)
    module = config_or_model if hasattr(config_or_model, "config") else None

    nested_text_configs: list[tp.Any] = []
    if config is not None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                nested_text_configs.append(get_text_config())
            except TypeError:
                nested_text_configs.append(get_text_config(True))
            except Exception:
                pass
        text_cfg = getattr(config, "text_config", None)
        if text_cfg is not None and text_cfg not in nested_text_configs:
            nested_text_configs.append(text_cfg)

    candidates: list[tp.Any] = [
        getattr(config, "total_vocab_size", None),
        *(getattr(tc, "total_vocab_size", None) for tc in nested_text_configs),
        getattr(config, "unpadded_vocab_size", None),
        getattr(module, "unpadded_vocab_size", None) if module is not None else None,
        *(getattr(tc, "unpadded_vocab_size", None) for tc in nested_text_configs),
        getattr(config, "vocab_size", None),
        getattr(module, "vocab_size", None) if module is not None else None,
        *(getattr(tc, "vocab_size", None) for tc in nested_text_configs),
    ]

    for candidate in candidates:
        if candidate is None:
            continue
        try:
            value = int(candidate)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value

    raise AttributeError(
        f"Could not resolve serving vocabulary size from {type(config_or_model).__name__}; "
        "expected one of `total_vocab_size`, `unpadded_vocab_size`, or `vocab_size`."
    )


def resolve_lm_logit_postprocess(model: "EasyDeLBaseModule") -> tp.Callable[[jax.Array], jax.Array] | None:
    """Resolve the model's final logit post-processing for stage-local LM heads.

    The split pipeline-parallel LM-head executables only hold the exported
    projection module, so they cannot call ``model.compute_lm_logits``. Models
    whose ``compute_lm_logits`` applies extra logic on top of the projection
    expose it through an optional ``get_lm_logit_postprocess()`` method returning
    a *pure* ``logits -> logits`` callable (it must close over scalars or
    parameter-free modules only, never over large arrays). That hook is
    authoritative. Models without the hook have no extra post-processing;
    configuration attributes alone cannot specify the family's transform order.

    Args:
        model: Live bound model.

    Returns:
        A ``logits -> logits`` callable, or ``None`` when no post-processing applies.
    """
    hook = getattr(model, "get_lm_logit_postprocess", None)
    if callable(hook):
        return hook()
    return None


def resolve_model_logits_dtype(model: "EasyDeLBaseModule") -> jnp.dtype:
    """Resolve the output dtype of ``model``'s LM logits for AOT sampler compilation.

    Models whose ``get_lm_logit_postprocess()`` promotes logits (for example,
    float32 softcapping on Inkling 2) emit logits in a wider dtype than
    ``model.dtype``. Inferring the post-processed dtype via zero-compute
    :func:`jax.eval_shape` keeps AOT sampler and compaction programs aligned
    with the model step without executing any accelerator computation.

    Args:
        model: Live bound model.

    Returns:
        ``jnp.dtype`` of the logits returned by the model step.
    """
    explicit = getattr(model, "lm_logits_dtype", None)
    if explicit is not None:
        return jnp.dtype(explicit)

    base_dtype = jnp.dtype(getattr(model, "dtype", jnp.bfloat16))
    postprocess = resolve_lm_logit_postprocess(model)
    if postprocess is None:
        return base_dtype

    for shape in ((1, 1), (1,)):
        try:
            inferred = jax.eval_shape(postprocess, jax.ShapeDtypeStruct(shape, base_dtype))
            out_dtype = getattr(inferred, "dtype", None)
            if out_dtype is not None:
                return jnp.dtype(out_dtype)
        except Exception:
            continue
    return base_dtype


def _project_stage_lm_head(
    lm_head_graphdef: tp.Any,
    head_state: tp.Any,
    hidden: jax.Array,
    *,
    uses_tied_projection: bool,
    postprocess: tp.Callable[[jax.Array], jax.Array] | None,
    scope: str,
    tied_precision: tp.Any = None,
) -> jax.Array:
    """Project hidden rows through the exported stage-local LM head and post-process.

    Shared by the split ``compile_lm_head`` and ``get_pipeline_lm_head`` jits so the
    tied/untied projection and the logit post-processing live in one place.

    Args:
        lm_head_graphdef: Graph definition of the exported projection module.
        head_state: State of the exported projection module.
        hidden: ``[rows, hidden_dim]`` hidden rows.
        uses_tied_projection: Whether the projection is the tied embedding.
        postprocess: Optional ``logits -> logits`` callable.
        scope: ``jax.named_scope`` prefix for the emitted sub-scopes.
        tied_precision: Matmul precision of the model's own tied LM head, so the
            split tied projection matches the full forward path numerically.

    Returns:
        ``[rows, vocab]`` logits.
    """
    with jax.named_scope(f"{scope}/project"):
        projection = spx.bind(lm_head_graphdef, head_state)
        if uses_tied_projection:
            attend = getattr(projection, "attend", None)
            if attend is None:
                weight = projection.weight.value
                logits = jnp.dot(hidden, weight.T, precision=tied_precision)
            elif "precision" in inspect.signature(attend).parameters:
                logits = attend(hidden, precision=tied_precision)
            else:
                logits = attend(hidden)
        else:
            native_forward = getattr(projection, "native_forward", None)
            if native_forward is None:
                logits = projection(hidden)
            else:
                logits = native_forward(hidden)
    with jax.named_scope(f"{scope}/logit_postprocess"):
        if postprocess is not None:
            logits = postprocess(logits)
    return logits


class ModelStepExecutor:
    """Compile, cache, and execute the model forward step.

    The ModelStepExecutor manages compilation and execution of the model
    forward pass, which computes hidden states and logits while updating
    the paged KV cache. It retains compiled function variants for different
    input dimensions until the cache is explicitly cleared.

    The executor separates graph definition (static model structure) from
    graph state (weights) and graph other (auxiliary data), allowing weight
    updates without recompilation.

    Attributes:
        model (EasyDeLBaseModule): The EasyDeL model instance.
        mesh (Any): JAX sharding mesh for distributed execution.
        metadata (RaggedPagesCacheConfig | UnifiedAttentionCacheConfig):
            KV cache configuration.
        max_num_reqs (int): Maximum number of concurrent requests.
        graphdef (Any): Model graph definition (static structure).
        use_aot_forward (bool): Whether to use AOT compilation.

    Example:
        >>> executor = ModelStepExecutor(
        ...     model=model,
        ...     mesh=mesh,
        ...     metadata=cache_config,
        ...     kv_pages_template=kv_cache,
        ...     graphstate_template=graphstate,
        ...     graphother_template=graphother,
        ...     max_num_reqs=32,
        ...     graphdef=graphdef,
        ...     empty_sharding=sharding,
        ...     use_aot_forward=True,
        ... )
        >>> outputs = executor.get_compiled(num_tokens=256, padded_num_reqs=16)(
        ...     graphstate, graphother, kv_pages, batch_metadata
        ... )
    """

    supports_cache_groups = True

    def __init__(
        self,
        *,
        model: "EasyDeLBaseModule",
        mesh: MeshLike,
        metadata: RaggedPagesCacheConfig | UnifiedAttentionCacheConfig,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        max_num_reqs: int,
        graphdef: tp.Any,
        empty_sharding: jax.sharding.Sharding,
        use_aot_forward: bool,
        cache_capacity: int = 64,
        mpmd_scheduler: MpMdSchedulers | None = None,
        pipeline_plan: PipelineInferencePlan | None = None,
        full_hidden_state_max_tokens: int = 0,
        return_hidden_states: bool = True,
        enable_spec_recurrent_commit: bool = False,
        input_sharding: jax.sharding.Sharding | None = None,
        slot_indexed_state: bool = False,
        recurrent_slot_group_size: int = 1,
        cache_group_configs: tuple[RaggedPagesCacheConfig | UnifiedAttentionCacheConfig, ...] = (),
        layer_to_cache_group: tuple[int, ...] = (),
        pack_step_i32: bool = False,
        max_num_tokens: int | None = None,
        pack_v2_step_i32: bool = False,
    ) -> None:
        """Initialize the ModelStepExecutor.

        Args:
            model: The EasyDeL model instance.
            mesh: JAX sharding mesh for distributed execution.
            metadata: KV cache configuration (ragged pages or unified attention).
            kv_pages_template: Template KV cache for shape/sharding inference.
            graphstate_template: Template graph state for sharding inference.
            graphother_template: Template graph other for sharding inference.
            max_num_reqs: Maximum number of concurrent requests.
            graphdef: Model graph definition (static structure).
            empty_sharding: Default JAX sharding for replicated arrays.
            use_aot_forward: If True, use AOT compilation via lower().compile().
                If False, use JIT compilation on first call.
            cache_capacity: Deprecated compatibility argument. Compiled
                variants are retained until ``clear_cache()`` is called.
            mpmd_scheduler: Optional ``spectrax.runtime.schedules.Schedule``
                forwarded to ``spx.jit(schedule=...)`` when the mesh is MPMD.
                ``None`` ⇒ forward-only marker-cluster MPMD path. Ignored on SPMD.
            full_hidden_state_max_tokens: Fused SPMD model-step buckets at or
                below this token count return all token hidden rows rather than
                only sampled rows. Speculative verification uses this for tiny
                draft windows while larger prompt buckets keep compact outputs.
            slot_indexed_state: If True (requests own pooled state slots: compressed-window caches and recurrent
                layers that declare the eSurge slot contract), the compiled steps thread
                ``recurrent_state_indices`` from the batch metadata into the model's cache metadata even without
                SPMD DP.
            cache_group_configs: Independent pool configurations in runtime group
                order, fixed before compilation. Empty preserves single-pool inputs.
            layer_to_cache_group: Static model-layer to pool-index ownership mapping.
        """
        self.model = model
        self.mesh = mesh
        self.metadata = metadata
        self.max_num_reqs = int(max_num_reqs)
        self.max_num_tokens = None if max_num_tokens is None else int(max_num_tokens)
        self.graphdef = graphdef
        self.cache_group_configs = tuple(cache_group_configs)
        self.layer_to_cache_group = tuple(layer_to_cache_group)
        if self.cache_group_configs:
            if not self.layer_to_cache_group or any(
                index < 0 or index >= len(self.cache_group_configs) for index in self.layer_to_cache_group
            ):
                raise ValueError("Grouped cache configs require a valid layer_to_cache_group mapping")
        elif self.layer_to_cache_group:
            raise ValueError("layer_to_cache_group requires cache_group_configs")
        self._metadata_version = metadata.version
        self._use_slot_mapping = self._metadata_version == "v2"
        self._pack_step_i32 = (
            bool(pack_step_i32)
            and not self._uses_mpmd_mesh()
            and not self._use_slot_mapping
            and all(getattr(cfg, "version", "v3") != "v2" for cfg in self.cache_group_configs)
        )
        self._pack_v2_step_i32 = (
            bool(pack_v2_step_i32)
            and self.max_num_tokens is not None
            and not self._uses_mpmd_mesh()
            and not self._pack_step_i32
            and (
                self._use_slot_mapping or any(getattr(cfg, "version", "v3") == "v2" for cfg in self.cache_group_configs)
            )
        )
        self._use_step_i32_slab = self._pack_step_i32 or self._pack_v2_step_i32
        self._empty_sharding = empty_sharding
        self.use_aot_forward = bool(use_aot_forward)
        self.full_hidden_state_max_tokens = max(0, int(full_hidden_state_max_tokens))
        self.return_hidden_states = bool(return_hidden_states)
        self.mpmd_scheduler = mpmd_scheduler
        self.pipeline_plan = pipeline_plan
        self.enable_spec_recurrent_commit = bool(enable_spec_recurrent_commit)
        self._slot_indexed_state = bool(slot_indexed_state)
        # W > 1: every request owns W recurrent slots (speculative verify contract, see runners/slot_contract.py).
        self.recurrent_slot_group_size = max(1, int(recurrent_slot_group_size))
        # DSpark speculative decoding: the fused SPMD model step returns ``concat([last_hidden, main_hidden])`` rows.
        # Set by the runner before the first trace; read inside the traced step.
        self.main_hidden_enabled = False
        self._input_sharding = input_sharding if input_sharding is not None else empty_sharding
        self._flat_state_args = not self._uses_mpmd_mesh()
        self._flat_kv_args = False
        self._kv_pages_treedef: tp.Any = None
        self._kv_active_indices: tuple[int, ...] = ()
        self._kv_readonly_indices: tuple[int, ...] = ()
        self._kv_readonly_shardings: tuple[tp.Any, ...] = ()
        self._kv_all_leaf_count: int = 0
        self._init_flat_kv_plan(kv_pages_template)
        self._graphstate_treedef = jax.tree_util.tree_structure(graphstate_template)
        self._graphother_treedef = jax.tree_util.tree_structure(graphother_template)
        self._graphstate_packer: StatePacker | None = None
        self._graphother_packer: StatePacker | None = None
        self._packed_source_leaves: tuple[tuple[tp.Any, ...], tuple[tp.Any, ...]] | None = None
        if self._flat_state_args:
            packer_budget = _resolve_state_packer_budget_bytes()
            max_leaf_bytes = _GPU_MAX_LEAF_PACK_BYTES if jax.default_backend() == "gpu" else None
            gs_packer = StatePacker(
                tuple(jax.tree_util.tree_leaves(graphstate_template)),
                max_packed_bytes=packer_budget,
                max_leaf_bytes=max_leaf_bytes,
                pack_flat_slabs=True,
                replicated_sharding=self._empty_sharding,
            )
            go_packer = StatePacker(
                tuple(jax.tree_util.tree_leaves(graphother_template)),
                max_packed_bytes=max(0, packer_budget - gs_packer.packed_bytes),
                max_leaf_bytes=max_leaf_bytes,
                pack_flat_slabs=True,
                replicated_sharding=self._empty_sharding,
            )
            self._graphstate_packer = gs_packer if gs_packer.is_effective else None
            self._graphother_packer = go_packer if go_packer.is_effective else None
            if self._graphstate_packer is not None or self._graphother_packer is not None:
                logger.info(
                    "eSurge packed-args: graphstate %d->%d leaves (%d stacked, %d flat slabs, %d sharded slabs), "
                    "graphother %d->%d leaves (%d stacked, %d flat slabs, %d sharded slabs) (%.1f MB packed copies)",
                    gs_packer.num_leaves,
                    gs_packer.packed_arg_count if gs_packer.is_effective else gs_packer.num_leaves,
                    len(gs_packer.groups) if gs_packer.is_effective else 0,
                    len(gs_packer.flat_slabs) if gs_packer.is_effective else 0,
                    len(gs_packer.sharded_flat_slabs) if gs_packer.is_effective else 0,
                    go_packer.num_leaves,
                    go_packer.packed_arg_count if go_packer.is_effective else go_packer.num_leaves,
                    len(go_packer.groups) if go_packer.is_effective else 0,
                    len(go_packer.flat_slabs) if go_packer.is_effective else 0,
                    len(go_packer.sharded_flat_slabs) if go_packer.is_effective else 0,
                    (
                        (gs_packer.packed_bytes if gs_packer.is_effective else 0)
                        + (go_packer.packed_bytes if go_packer.is_effective else 0)
                    )
                    / 1024**2,
                )
        self._cached_gs_in_sharding = self._graph_arg_sharding(graphstate_template, packer=self._graphstate_packer)
        self._cached_go_in_sharding = self._graph_arg_sharding(graphother_template, packer=self._graphother_packer)
        self._graph_args_gen: int = 0
        self._runtime_graphstate_arg: tp.Any = graphstate_template
        self._runtime_graphother_arg: tp.Any = graphother_template
        # Per flat graph argument: the ``Format`` the compiled programs expect, or ``None`` (default layout). ``None``
        # for the whole attribute until the first SPMD model step is compiled (see ``_adopt_decode_graph_layouts``).
        self._graph_arg_formats: tuple[tuple[tp.Any, ...], tuple[tp.Any, ...]] | None = None
        self._graph_arg_formats_resolved = False
        self.set_runtime_graph_args(graphstate_template, graphother_template)
        self._pipeline_runtime = (
            PipelineStageRuntime(plan=pipeline_plan) if pipeline_plan is not None and pipeline_plan.is_enabled else None
        )
        self._lm_head_uses_tied_projection = self._uses_tied_lm_head() if self._uses_mpmd_mesh() else False
        self._lm_head_hidden_sharding_cache: dict[tuple[int, ...], NamedSharding | None] = {}
        del cache_capacity

        self._backbone_fn = self._build_backbone_fn(
            kv_pages_template=kv_pages_template,
            graphstate_template=graphstate_template,
            graphother_template=graphother_template,
        )
        # Separate spx.jit instance for decode-layout traces: the plan/jit
        # caches inside a jitted callable key on shape signatures only, so a
        # single shared fn would serve whichever layout compiled FIRST to
        # both variants (decode_mode_specs would silently no-op on the plan-
        # cache hit). Two instances give the two layouts disjoint caches.
        self._backbone_fn_decode = self._build_backbone_fn(
            kv_pages_template=kv_pages_template,
            graphstate_template=graphstate_template,
            graphother_template=graphother_template,
        )
        self._model_step_fn = (
            None
            if self._uses_mpmd_mesh()
            else self._build_model_step_fn(
                kv_pages_template=kv_pages_template,
                graphstate_template=graphstate_template,
                graphother_template=graphother_template,
            )
        )
        # Pure-decode twin of ``_model_step_fn`` (decode layout and the single-token promise, ``single_token_rows``):
        # for pairs whose general program keeps the general layout (``traces_decode_layout`` is False) but serve
        # pure-decode windows (a token-bucket floor far above the request bucket), and for pairs whose general trace
        # asked for the promise. A separate jit keeps its trace cache disjoint from the general program of the same
        # shapes, as for ``_backbone_fn_decode``.
        self._model_step_fn_decode = (
            None
            if self._uses_mpmd_mesh()
            else self._build_model_step_fn(
                kv_pages_template=kv_pages_template,
                graphstate_template=graphstate_template,
                graphother_template=graphother_template,
            )
        )
        self._can_fuse_pipeline_model_step = (
            self._uses_mpmd_mesh()
            and not self._lm_head_uses_tied_projection
            and not self._model_uses_hybrid_linear_attention()
        )
        self._pipeline_model_step_templates: tuple[tp.Any, tp.Any, tp.Any] = (
            self._resolve_sharding_structure(kv_pages_template),
            self._resolve_sharding_structure(graphstate_template),
            self._resolve_sharding_structure(graphother_template),
        )
        self._weight_generation: int = 0
        self._lm_head_fn = self._build_lm_head_fn(
            graphstate_template=graphstate_template,
            graphother_template=graphother_template,
        )
        # Backbone cache: keyed by (num_tokens, "backbone", mode, use_pipeline_runtime)
        self._backbone_cache: OrderedDict[tuple[int, str, str, bool], tp.Any] = OrderedDict()
        # LM-head cache: keyed by (padded_num_reqs, "lm_head", mode)
        self._lm_head_cache: OrderedDict[tuple[int, str, str], tp.Any] = OrderedDict()
        self._pipeline_model_step_fn_cache: OrderedDict[tuple[int, str], tp.Any] = OrderedDict()
        self._pipeline_lm_head_cache: OrderedDict[tuple[int, tuple[int, ...], tuple[int, ...], str, str], tp.Any] = (
            OrderedDict()
        )
        # Legacy combined cache (kept for backward compat with tests)
        self._cache: OrderedDict[tuple[int, int, str, str], tp.Any] = OrderedDict()
        # Flat-KV SPMD model-step cache: maps (num_tokens, padded_num_reqs, kind, mode) ->
        # callable(gs_arg, go_arg, kv_leaves_tuple, metadata) -> (kv_leaves_out, hidden, logits, greedy_tokens).
        self._flat_cache: OrderedDict[tuple[int, int, str, str], tp.Any] = OrderedDict()
        # (num_tokens, padded_num_reqs) pairs whose general SPMD trace asked for the single-token promise. A property
        # of the model's code, so it survives ``clear_cache`` (a later lowering may reuse the trace and not ask again).
        self._single_token_pairs: set[tuple[int, int]] = set()
        self._pipeline_kv_carry_map_cache: dict[tuple[int, tuple[tp.Hashable, ...]], dict[int, dict[int, int]]] = {}
        self._lm_head_graphdef: tp.Any | None = None
        self._lm_head_state: tp.Any | None = None
        self._lm_head_postprocess: tp.Callable[[jax.Array], jax.Array] | None = None
        if self._uses_mpmd_mesh():
            self.refresh_lm_head_state(
                graphdef=graphdef,
                graphstate=graphstate_template,
                graphother=graphother_template,
            )

    def set_runtime_graph_args(self, graphstate: tp.Any, graphother: tp.Any) -> None:
        """Cache the graph-state call arguments used on every decode step.

        Pre-flattens the graph state to a tuple of leaves when the executor
        runs on SPMD (so the hot-path call into the compiled jit does not pay
        the per-step pytree traversal cost), then packs same-(shape, dtype,
        sharding) leaf groups into stacked buffers via :class:`StatePacker`
        so the per-leaf dispatch cost shrinks with the argument count. On
        MPMD the original pytrees are kept because SpectraX's stage-aware
        dispatch wants the nested structure.

        Args:
            graphstate: Live mutable parameter pytree.
            graphother: Live auxiliary buffer pytree.
        """
        if self._flat_state_args:
            gs_leaves, gs_treedef = jax.tree_util.tree_flatten(graphstate)
            go_leaves, go_treedef = jax.tree_util.tree_flatten(graphother)
            # The StatePacker's leaf grouping was computed from the template
            # pytrees at construction; a structurally different pytree would
            # silently pack leaves into the wrong stacked buffers. Fail loud.
            if gs_treedef != self._graphstate_treedef or go_treedef != self._graphother_treedef:
                raise ValueError(
                    "set_runtime_graph_args received graph pytrees whose treedef does not match the "
                    "templates this executor's StatePacker was built from "
                    f"(graphstate match={gs_treedef == self._graphstate_treedef}, "
                    f"graphother match={go_treedef == self._graphother_treedef}). "
                    "Rebuild the executor when the model graph structure changes."
                )
            gs_leaves = tuple(gs_leaves)
            go_leaves = tuple(go_leaves)
            self._runtime_graphstate_arg = (
                self._graphstate_packer.pack(gs_leaves) if self._graphstate_packer is not None else gs_leaves
            )
            self._runtime_graphother_arg = (
                self._graphother_packer.pack(go_leaves) if self._graphother_packer is not None else go_leaves
            )
            self._runtime_graphstate_arg, self._runtime_graphother_arg = self._apply_graph_arg_formats(
                self._runtime_graphstate_arg, self._runtime_graphother_arg
            )
            self._packed_source_leaves = (gs_leaves, go_leaves)
        else:
            self._runtime_graphstate_arg = graphstate
            self._runtime_graphother_arg = graphother
        self._graph_args_gen = int(getattr(self, "_graph_args_gen", 0)) + 1

    def runtime_graph_args(self) -> tuple[tp.Any, tp.Any]:
        """Return cached graph-state arguments for hot-path dispatch."""
        return self._runtime_graphstate_arg, self._runtime_graphother_arg

    def _graph_call_args(self, graphstate: tp.Any, graphother: tp.Any) -> tuple[tp.Any, tp.Any]:
        """Convert graph pytrees into the compiled-call argument form.

        On SPMD this is the flat leaf tuple, packed by the executor's
        :class:`StatePacker` when one is active - so compile-time lowering
        sees the same avals the packed runtime arguments carry. When the
        pytrees are leaf-identical to the last :meth:`set_runtime_graph_args`
        state, the cached packed tuples are reused instead of re-stacking on
        device.

        Args:
            graphstate: Parameter pytree to convert.
            graphother: Auxiliary pytree to convert.

        Returns:
            ``(graphstate_arg, graphother_arg)`` in compiled-call form.
        """
        if not self._flat_state_args:
            return graphstate, graphother
        gs_leaves = tuple(jax.tree_util.tree_leaves(graphstate))
        go_leaves = tuple(jax.tree_util.tree_leaves(graphother))
        if self._packed_source_leaves is not None:
            cached_gs, cached_go = self._packed_source_leaves
            if (
                len(gs_leaves) == len(cached_gs)
                and len(go_leaves) == len(cached_go)
                and all(a is b for a, b in zip(gs_leaves, cached_gs, strict=True))
                and all(a is b for a, b in zip(go_leaves, cached_go, strict=True))
            ):
                return self._runtime_graphstate_arg, self._runtime_graphother_arg
        gs_arg = self._graphstate_packer.pack(gs_leaves) if self._graphstate_packer is not None else gs_leaves
        go_arg = self._graphother_packer.pack(go_leaves) if self._graphother_packer is not None else go_leaves
        return self._apply_graph_arg_formats(gs_arg, go_arg)

    def _apply_graph_arg_formats(self, gs_arg: tp.Any, go_arg: tp.Any) -> tuple[tp.Any, tp.Any]:
        """Place flat graph arguments in the layouts the compiled programs were built for.

        Layouts never change values: this is a device copy into another physical layout, done when the graph state
        is (re)bound, so the compiled programs do not re-copy those weights on every call.

        Args:
            gs_arg: Flat (possibly packed) graphstate argument tuple.
            go_arg: Flat (possibly packed) graphother argument tuple.

        Returns:
            ``(gs_arg, go_arg)`` with every leaf that has a recorded format placed in it.
        """
        if self._graph_arg_formats is None:
            return gs_arg, go_arg
        placed = []
        for arg, formats in zip((gs_arg, go_arg), self._graph_arg_formats, strict=True):
            leaves = list(arg)
            for idx, fmt in enumerate(formats):
                if fmt is None:
                    continue
                current = getattr(leaves[idx], "format", None)
                if current is None or current.layout != fmt.layout:
                    leaves[idx] = jax.device_put(leaves[idx], fmt)
            placed.append(tuple(leaves))
        return placed[0], placed[1]

    def _adopt_decode_graph_layouts(
        self,
        auto_fn: tp.Callable[..., tp.Any],
        lower_args: tuple[tp.Any, ...],
    ) -> tp.Any | None:
        """Compile the first (decode-layout) model step with free graph-argument layouts and adopt them.

        Weights stored in the default row-major layout are re-laid out by a program that consumes them transposed
        (e.g. a ``[rank, heads * dim]`` projection contracted on its leading axis) on EVERY call. Compiling the first
        model step with ``Layout.AUTO`` graph arguments lets XLA pick the layouts that program wants; the arguments
        are then stored in those layouts once, and every later program is compiled against the committed arrays, so
        it follows them. Values are untouched (a layout is a physical arrangement of the same elements).

        Args:
            auto_fn: The model-step jit whose graph-argument ``in_shardings`` carry ``Layout.AUTO``.
            lower_args: ``(graphdef, gs_arg, go_arg, kv_pages, metadata, padded_num_reqs)`` as for the plain jit.

        Returns:
            The compiled AUTO executable when every chosen layout was adopted (it can serve the bucket directly),
            else ``None`` (the caller compiles the plain program against the adopted arguments).
        """
        graphdef, gs_arg, go_arg, *rest = lower_args

        def _abstract(arg):
            return jax.ShapeDtypeStruct(arg.shape, arg.dtype, sharding=arg.sharding)

        compiled = auto_fn.lower(  # pyright: ignore[reportFunctionMemberAccess]
            graphdef, tuple(map(_abstract, gs_arg)), tuple(map(_abstract, go_arg)), *rest
        ).compile()
        arg_formats = compiled.input_formats[0]
        if len(arg_formats) < 2 or len(arg_formats[0]) != len(gs_arg) or len(arg_formats[1]) != len(go_arg):
            return None
        budget = _MAX_RELAYOUT_SHARED_BYTES
        all_adopted = True
        over_budget = 0
        adopted_bytes = 0
        num_adopted = 0
        formats_out = []
        for arg, formats, packer in (
            (gs_arg, arg_formats[0], self._graphstate_packer),
            (go_arg, arg_formats[1], self._graphother_packer),
        ):
            owned = packer.num_packed_buffers if packer is not None else 0
            targets: list[tp.Any] = []
            for idx, (leaf, fmt) in enumerate(zip(arg, formats, strict=True)):
                current = getattr(leaf, "format", None)
                layout = getattr(fmt, "layout", None)
                if (
                    not isinstance(layout, Layout)
                    or current is None
                    or current.layout == layout
                    or not jnp.issubdtype(leaf.dtype, jnp.integer)
                ):
                    # Only integer leaves (quantized codes) are relaid: their consumers are integer dots whose
                    # accumulation is exact in any order. A floating leaf in another layout can change the fusion
                    # and the f32 accumulation order of its consumer, so it keeps the default layout.
                    if isinstance(layout, Layout) and current is not None and current.layout != layout:
                        all_adopted = False
                    targets.append(None)
                    continue
                cost = 0 if idx < owned else int(leaf.addressable_shards[0].data.nbytes)
                if cost > budget:
                    all_adopted = False
                    over_budget += 1
                    targets.append(None)
                    continue
                budget -= cost
                adopted_bytes += cost
                num_adopted += 1
                targets.append(Format(layout, leaf.sharding))
            formats_out.append(tuple(targets))
        self._graph_arg_formats = (formats_out[0], formats_out[1])
        if num_adopted:
            self._runtime_graphstate_arg, self._runtime_graphother_arg = self._apply_graph_arg_formats(
                self._runtime_graphstate_arg, self._runtime_graphother_arg
            )
            self._graph_args_gen = int(getattr(self, "_graph_args_gen", 0)) + 1
        logger.info(
            "eSurge graph-argument layouts: %d integer leaves re-laid out for the decode program (%.1f MB/device of "
            "copies shared with the model state; %d over budget)",
            num_adopted,
            adopted_bytes / 1024**2,
            over_budget,
        )
        return compiled if all_adopted else None

    def _uses_spmd_dp(self) -> bool:
        """Return whether compiled model inputs use rank-major DP layout."""
        return int(getattr(self.metadata, "data_parallel_size", 1)) > 1

    def _as_model_batch(self, flat: jax.Array) -> jax.Array:
        """View a flat token buffer as the model batch expected by the active mode."""
        if not self._uses_spmd_dp():
            return jnp.expand_dims(flat, 0)
        dp_size = int(getattr(self.metadata, "data_parallel_size", 1))
        return flat.reshape((dp_size, int(flat.shape[0]) // dp_size, *flat.shape[1:]))

    def _model_side_inputs(self, metadata: BatchMetadata) -> dict[str, tp.Any]:
        """Batch model-declared per-token side inputs in the same layout as token IDs.

        Rank-major DP views each ``[T, ...]`` payload as ``[dp, T / dp, ...]``;
        the single-rank path retains the existing ``[1, T, ...]`` contract.
        """
        side = metadata.model_side_inputs
        if not side:
            return {}
        return {name: self._as_model_batch(value) for name, value in side.items()}

    def _flatten_model_hidden(self, hidden_states: jax.Array) -> jax.Array:
        """Flatten model hidden states back to token-major rows."""
        if not self._uses_spmd_dp():
            return hidden_states.squeeze(0)
        return hidden_states.reshape((-1, hidden_states.shape[-1]))

    @property
    def _plain_recurrent_slots(self) -> bool:
        """Whether non-DP steps thread the per-row recurrent slots into ``cache_metadata.recurrent_state_indices``.

        True when requests own pooled state slots (compressed-window caches, recurrent layers that declare the slot
        contract). Read through ``getattr`` so executors assembled without ``__init__`` (tests) keep working.
        """
        return bool(getattr(self, "_slot_indexed_state", False))

    def _build_cache_metadata(self, metadata: BatchMetadata, num_reqs_max_model_len: int) -> RaggedPagesMetadata:
        """Build the per-step :class:`RaggedPagesMetadata` from packed batch metadata.

        Shared by the backbone, fused PP and fused SPMD step builders so the
        cache-metadata construction cannot drift between them.

        Args:
            metadata: Device-resident packed batch metadata for the step.
            num_reqs_max_model_len: Request-row cap for the context/query arrays.

        Returns:
            The cache metadata consumed by the paged attention layers.
        """
        use_spmd_dp = self._uses_spmd_dp()
        spec_recurrent_commit = getattr(
            metadata, "effective_spec_recurrent_commit", getattr(metadata, "spec_recurrent_commit", None)
        )
        group = int(getattr(self, "recurrent_slot_group_size", 1) or 1)
        read_offset = commit_lens = None
        if group > 1 and spec_recurrent_commit is not None and not use_spmd_dp:
            # Slot groups of W slots: the host ships, per row, the tokens covered by slot g after the request's last
            # step (row 0 of the payload). A row reads slot g + o with o = (context before this step) - base, which is
            # the drafts its previous verify step accepted; fresh rows read nothing (o = 0). Every short row captures
            # its state after each token (commit length 1).
            rows = num_reqs_max_model_len
            qsl = metadata.query_start_loc[: rows + 1]
            before = metadata.seq_lens[:rows] - (qsl[1:] - qsl[:-1])
            base = spec_recurrent_commit[0, :rows]
            read_offset = jnp.where(before > 0, jnp.clip(before - base, 0, group - 1), 0).astype(jnp.int32)
            commit_lens = jnp.ones((rows,), jnp.int32)
            spec_recurrent_commit = None
        slot_mapping = metadata.slot_mapping
        num_kv_update_slices = metadata.num_kv_update_slices
        cache_groups = getattr(metadata, "effective_cache_groups", getattr(metadata, "cache_groups", ()))
        if (
            getattr(self, "_pack_v2_step_i32", False)
            and metadata.packed_step_i32 is not None
            and metadata.step_i32_layout is not None
            and getattr(self, "max_num_tokens", None) is not None
        ):
            v2_tail = compute_v2_slab_tail_layout(
                metadata.step_i32_layout,
                metadata=self.metadata,
                cache_group_configs=getattr(self, "cache_group_configs", ()),
                max_num_tokens=int(self.max_num_tokens),
                max_num_reqs=self.max_num_reqs,
            )
            slab = metadata.packed_step_i32
            if self._use_slot_mapping and slot_mapping is None and v2_tail.slot_off >= 0:
                slot_mapping = slab[v2_tail.slot_off : v2_tail.slot_off + 3 * v2_tail.slot_slices].reshape(
                    (3, v2_tail.slot_slices)
                )
                num_kv_update_slices = slab[v2_tail.nkv_off : v2_tail.nkv_off + 1]
            if cache_groups and v2_tail.group_tails:
                unpacked_groups: list[RaggedPagesMetadata] = []
                for g_meta, (g_slot_off, g_slices, g_nkv_off) in zip(cache_groups, v2_tail.group_tails, strict=True):
                    if g_slot_off >= 0 and g_meta.slot_mapping is None:
                        g_meta = g_meta.replace(
                            slot_mapping=slab[g_slot_off : g_slot_off + 3 * g_slices].reshape((3, g_slices)),
                            num_kv_update_slices=slab[g_nkv_off : g_nkv_off + 1],
                        )
                    unpacked_groups.append(g_meta)
                cache_groups = tuple(unpacked_groups)
        return RaggedPagesMetadata(
            pages_tables=metadata.pages_tables,
            context_lens=(
                metadata.rank_context_lens[:num_reqs_max_model_len]
                if use_spmd_dp
                else metadata.seq_lens[:num_reqs_max_model_len]
            ),
            query_start_loc=(
                metadata.rank_query_start_loc if use_spmd_dp else metadata.query_start_loc[: num_reqs_max_model_len + 1]
            ),
            num_seqs=(
                metadata.num_requests_1d
                if hasattr(metadata, "num_requests_1d")
                else jnp.array([metadata.num_requests], dtype=jnp.int32)
            ),
            num_slices_per_kv_cache_update_page=self.metadata.num_slices_per_kv_cache_update_page,
            page_size=self.metadata.page_size,
            request_distribution=metadata.rank_request_distribution,
            slot_mapping=slot_mapping,
            num_kv_update_slices=num_kv_update_slices,
            spec_recurrent_commit=spec_recurrent_commit,
            recurrent_state_indices=(
                metadata.rank_recurrent_state_indices if (use_spmd_dp or self._plain_recurrent_slots) else None
            ),
            recurrent_read_offset=read_offset,
            recurrent_commit_lens=commit_lens,
            recurrent_slot_group_size=group if read_offset is not None else 1,
            version=self._metadata_version,
            cache_groups=cache_groups,
            layer_to_cache_group=metadata.layer_to_cache_group,
        )

    def _prepare_model_call(
        self,
        model: "EasyDeLBaseModule",
        metadata: BatchMetadata,
        *,
        scope: str,
    ) -> tuple[dict[str, tp.Any], jax.Array, dict[str, tp.Any]]:
        """Assemble the model-forward inputs shared by every compiled step builder.

        Builds the external side inputs (model side inputs, vision pixel values,
        DeepStack embeds), resolves the position ids (mrope vs. flat) and the
        token/embedding inputs (optionally overriding embeddings with the
        prefill-embed rows).

        Args:
            model: Bound model (used to compute embeddings for prefill overrides).
            metadata: Device-resident packed batch metadata for the step.
            scope: ``jax.named_scope`` prefix; the embedding preparation runs in
                ``<scope>/prepare_inputs``.

        Returns:
            ``(model_inputs, position_ids, external_inputs)``.

        Raises:
            ValueError: If ``deepstack_visual_embeds`` is set without ``visual_pos_masks``.
        """
        external_inputs: dict[str, tp.Any] = self._model_side_inputs(metadata)
        if metadata.pixel_values is not None or metadata.pixel_values_videos is not None:
            external_inputs.update(
                dict(
                    pixel_values=metadata.pixel_values,
                    image_grid_thw=metadata.image_grid_thw,
                    pixel_values_videos=metadata.pixel_values_videos,
                    video_grid_thw=metadata.video_grid_thw,
                )
            )
        if metadata.deepstack_visual_embeds is not None:
            if metadata.visual_pos_masks is None:
                raise ValueError("`visual_pos_masks` must be provided when `deepstack_visual_embeds` is set.")
            external_inputs.update(
                dict(
                    visual_pos_masks=self._as_model_batch(metadata.visual_pos_masks),
                    deepstack_visual_embeds=list(metadata.deepstack_visual_embeds),
                )
            )

        input_ids_view = metadata.model_input_ids
        use_prefill_embeds = metadata.prefill_embeds is not None and metadata.prefill_embeds_mask is not None
        if metadata.mrope_position_ids is not None:
            # mRoPE keeps its coordinate axis first: [3, T] -> [3, dp, T / dp].
            positions = metadata.mrope_position_ids
            dp_size = int(getattr(self.metadata, "data_parallel_size", 1))
            position_ids = positions.reshape((positions.shape[0], dp_size, positions.shape[1] // dp_size))
        else:
            position_ids = self._as_model_batch(getattr(metadata, "effective_position_ids", metadata.position_ids_buf))

        with jax.named_scope(f"{scope}/prepare_inputs"):
            model_inputs: dict[str, tp.Any]
            if use_prefill_embeds:
                batched_input_ids = self._as_model_batch(input_ids_view)
                base_embeds = model.compute_embedding(batched_input_ids)
                override = self._as_model_batch(metadata.prefill_embeds).astype(base_embeds.dtype)
                mask = self._as_model_batch(metadata.prefill_embeds_mask)[..., None]
                inputs_embeds = jnp.where(mask, override, base_embeds)
                model_inputs = {"input_ids": None, "inputs_embeds": inputs_embeds}
                token_id_kwarg = getattr(model, "_esurge_prefill_embeds_token_id_kwarg", None)
                if token_id_kwarg and token_id_kwarg not in external_inputs:
                    external_inputs[token_id_kwarg] = batched_input_ids
            else:
                model_inputs = {"input_ids": self._as_model_batch(input_ids_view)}
        return model_inputs, position_ids, external_inputs

    def clear_runtime_graph_args(self) -> None:
        """Drop cached graph-state call arguments, exported LM-head state, and PP prepare cache."""
        self._runtime_graphstate_arg = None
        self._runtime_graphother_arg = None
        self._packed_source_leaves = None
        self._graph_args_gen = int(getattr(self, "_graph_args_gen", 0)) + 1
        flat_cache = getattr(self, "_flat_cache", None)
        if flat_cache is not None:
            for entry in flat_cache.values():
                clear_bound = getattr(entry, "clear_bound_graph_args", None)
                if callable(clear_bound):
                    clear_bound()
        self._lm_head_state = None
        self._lm_head_graphdef = None
        self._lm_head_postprocess = None
        pipeline_runtime = getattr(self, "_pipeline_runtime", None)
        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
            pipeline_runtime.clear_prepare_cache()

    def _graph_arg_sharding(self, state: tp.Any, packer: StatePacker | None = None) -> tp.Any:
        """Resolve the in-shardings tuple for a graph-state argument.

        Honors :attr:`_flat_state_args`: on SPMD the model state is passed as
        a flat tuple of leaves so the compiled jit's ``in_shardings`` must be
        a matching flat tuple - mapped through ``packer`` onto the packed
        argument order when leaf packing is active. On MPMD the original
        nested pytree shape is kept so SpectraX's stage-aware placement can
        match the leaves.

        Args:
            state: Graph state or other pytree whose sharding structure is
                being extracted.
            packer: Active :class:`StatePacker` for this state, or ``None``
                when its leaves are passed unpacked.

        Returns:
            A flat tuple of leaf shardings (SPMD path, packed order when
            ``packer`` is given), the nested sharding tree (MPMD path), or
            ``None`` when leaf counts cannot be aligned.
        """
        sharding = spx.extract_sharding_structure(state, mesh=self.mesh)
        if self._flat_state_args:
            state_leaves = tuple(jax.tree_util.tree_leaves(state))
            sharding_leaves = tuple(jax.tree_util.tree_leaves(sharding))
            if len(sharding_leaves) != len(state_leaves):
                return None
            if packer is not None:
                return packer.packed_shardings(sharding_leaves)
            return sharding_leaves
        return sharding

    @property
    def pipeline_runtime(self) -> PipelineStageRuntime | None:
        """Resident SpectraX PP runtime used by the MPMD backbone path.

        ``None`` means this executor is running either SPMD or the direct
        ``sxjit`` MPMD dispatcher. eSurge uses the property instead of reaching
        into ``_pipeline_runtime`` so the ownership boundary is clear: this
        class owns compiled model functions and the optional resident runtime.
        """
        return self._pipeline_runtime

    @property
    def supports_pipeline_model_step(self) -> bool:
        """Whether this MPMD executor can fuse backbone gather + LM head.

        The fused PP model step is intentionally disabled for tied LM-head
        models because the projection weights live with the embedding stage,
        not the final transformer stage. It is also disabled for hybrid
        linear-attention checkpoints because those models currently need the
        split PP backbone + stage-local LM-head path to keep TPU continuations
        valid across linear-attention cache updates. Callers use this property
        to avoid repeatedly asking for a fused bucket that cannot exist for
        the model.
        """
        return self._can_fuse_pipeline_model_step

    def clear_cache(self) -> None:
        """Drop every compiled backbone / LM-head / legacy variant.

        Called when the user explicitly asks for a recompile or during engine
        teardown. Does *not* shut down PP workers - see
        :meth:`shutdown` for that.
        """
        self._backbone_cache.clear()
        self._lm_head_cache.clear()
        self._pipeline_model_step_fn_cache.clear()
        self._pipeline_lm_head_cache.clear()
        self._cache.clear()
        flat_cache = getattr(self, "_flat_cache", None)
        if flat_cache is not None:
            for entry in flat_cache.values():
                clear_bound = getattr(entry, "clear_bound_graph_args", None)
                if callable(clear_bound):
                    clear_bound()
            flat_cache.clear()
        self._pipeline_kv_carry_map_cache.clear()
        self._lm_head_hidden_sharding_cache.clear()
        if self._pipeline_runtime is not None:
            self._pipeline_runtime.clear_prepare_cache()

    @staticmethod
    def _is_sharding_structure(tree: tp.Any) -> bool:
        """Whether every non-``None`` leaf of ``tree`` is already a ``jax.sharding.Sharding``."""
        leaves = jax.tree_util.tree_leaves(tree)
        return all(isinstance(leaf, jax.sharding.Sharding) for leaf in leaves)

    def _resolve_sharding_structure(self, tree_or_sharding: tp.Any) -> tp.Any:
        """Return a sharding-only pytree with zero live array references."""
        if tree_or_sharding is None:
            return None
        if self._is_sharding_structure(tree_or_sharding):
            return tree_or_sharding
        return spx.extract_sharding_structure(tree_or_sharding, mesh=self.mesh)

    def on_graphs_updated(self, graphdef_changed: bool = False) -> None:
        """Invalidate MPMD prepare/compiled caches after weights or ``graphdef`` change.

        Increments the weight generation embedded in SpectraX ``prepare_cache_key``
        tuples and clears ``pipeline_runtime``'s prepare cache so runtime-static
        weight leaves are never replayed stale (or pinned in HBM) across weight
        hot-swaps. When ``graphdef_changed`` is ``True``, also drops fused PP
        model-step closures that closed over the previous ``graphdef``.
        """
        self._weight_generation = int(getattr(self, "_weight_generation", 0)) + 1
        pipeline_runtime = getattr(self, "_pipeline_runtime", None)
        if pipeline_runtime is not None and hasattr(pipeline_runtime, "clear_prepare_cache"):
            pipeline_runtime.clear_prepare_cache()
        if graphdef_changed:
            fn_cache = getattr(self, "_pipeline_model_step_fn_cache", None)
            if fn_cache is not None:
                fn_cache.clear()
            carry_cache = getattr(self, "_pipeline_kv_carry_map_cache", None)
            if carry_cache is not None:
                carry_cache.clear()
            cache = getattr(self, "_cache", None)
            if cache is not None:
                for key in [k for k in cache if len(k) >= 4 and k[3] == "mpmd"]:
                    cache.pop(key, None)

    def refresh_kv_pages_template(
        self,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache | None,
    ) -> None:
        """Refresh the KV sharding template held for late-built PP model-step functions.

        Stores only the extracted sharding structure (never live KV arrays) so
        cache destruction or reallocation cannot be pinned in HBM.
        """
        templates = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        _, graphstate_template, graphother_template = templates
        kv_sharding = self._resolve_sharding_structure(kv_pages_template)
        self._pipeline_model_step_templates = (kv_sharding, graphstate_template, graphother_template)
        if (
            getattr(self, "_flat_state_args", False)
            and not bool(getattr(getattr(self, "mesh", None), "is_mpmd", False))
            and kv_pages_template is not None
            and isinstance(kv_pages_template, BaseCache)
            and not self._is_sharding_structure(kv_pages_template)
        ):
            old_sig = (
                getattr(self, "_flat_kv_args", False),
                getattr(self, "_kv_pages_treedef", None),
                getattr(self, "_kv_active_indices", ()),
                getattr(self, "_kv_readonly_indices", ()),
            )
            self._init_flat_kv_plan(kv_pages_template)
            new_sig = (
                getattr(self, "_flat_kv_args", False),
                getattr(self, "_kv_pages_treedef", None),
                getattr(self, "_kv_active_indices", ()),
                getattr(self, "_kv_readonly_indices", ()),
            )
            if new_sig != old_sig:
                self._cache.clear()
                flat_cache = getattr(self, "_flat_cache", None)
                if flat_cache is not None:
                    for entry in flat_cache.values():
                        clear_bound = getattr(entry, "clear_bound_graph_args", None)
                        if callable(clear_bound):
                            clear_bound()
                    flat_cache.clear()
                if getattr(self, "_model_step_fn", None) is not None:
                    self._model_step_fn = self._build_model_step_fn(
                        kv_pages_template=kv_pages_template,
                        graphstate_template=None,
                        graphother_template=None,
                    )
                    self._model_step_fn_decode = self._build_model_step_fn(
                        kv_pages_template=kv_pages_template,
                        graphstate_template=None,
                        graphother_template=None,
                    )

    def refresh_graph_templates(
        self,
        graphstate_template: tp.Any = None,
        graphother_template: tp.Any = None,
    ) -> None:
        """Refresh graphstate/graphother sharding templates without retaining live arrays."""
        templates = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        kv_template, old_gs, old_go = templates
        new_gs = self._resolve_sharding_structure(graphstate_template) if graphstate_template is not None else old_gs
        new_go = self._resolve_sharding_structure(graphother_template) if graphother_template is not None else old_go
        self._pipeline_model_step_templates = (kv_template, new_gs, new_go)

    def clear_pipeline_templates(self) -> None:
        """Clear stored PP sharding templates."""
        self._pipeline_model_step_templates = (None, None, None)

    def shutdown(self) -> None:
        """Join the resident PP-stage worker threads, if any.

        No-op when running SPMD (``_pipeline_runtime is None``). Called
        from the engine's ``terminate`` / ``release_model_state`` paths so
        the daemon threads do not survive the engine that owns them.
        """
        if self._pipeline_runtime is not None:
            self._pipeline_runtime.shutdown()

    @staticmethod
    def _cache_store(cache: OrderedDict, key, value) -> None:
        """Store ``value`` under ``key`` and mark it most-recently-used.

        Args:
            cache (OrderedDict): LRU cache to mutate in place.
            key: Hashable cache key.
            value: Cached payload.
        """
        cache[key] = value
        cache.move_to_end(key)

    @staticmethod
    def _cache_lookup(cache: OrderedDict, key):
        """Look up ``key`` and mark it most-recently-used.

        Args:
            cache (OrderedDict): LRU cache to read.
            key: Hashable cache key.

        Returns:
            The cached value associated with ``key``.

        Raises:
            KeyError: If ``key`` is not in the cache.
        """
        value = cache[key]
        cache.move_to_end(key)
        return value

    @staticmethod
    def _kv_prepare_signature(kv_pages: tp.Any, metadata: tp.Any) -> tuple[tp.Hashable, ...]:
        """Compact static signature for SpectraX PP prepare-cache keys.

        SpectraX prepare plans bake in operand tensor shapes. The resident PP
        path can reallocate or shrink KV pages after warm-up, so token bucket
        alone is not enough to safely reuse a prepared stage plan.
        """
        leaf_sigs = {
            (
                tuple(int(dim) for dim in getattr(leaf, "shape", ())),
                str(getattr(leaf, "dtype", type(leaf).__name__)),
            )
            for leaf in jax.tree_util.tree_leaves(kv_pages)
            if hasattr(leaf, "shape")
        }
        return (
            type(kv_pages).__name__,
            type(metadata).__name__,
            str(getattr(metadata, "version", "")),
            int(getattr(metadata, "num_pages", -1) or -1),
            int(getattr(metadata, "page_size", -1) or -1),
            int(getattr(metadata, "max_num_pages_per_req", -1) or -1),
            len(jax.tree_util.tree_leaves(kv_pages)),
            tuple(sorted(leaf_sigs)),
        )

    def _metadata_sharding_template(self) -> BatchMetadata | jax.sharding.Sharding:
        """Build the BatchMetadata sharding tree for compiled model steps.

        Materializes a :class:`BatchMetadata` whose array leaves are filled
        with replicated shardings (``self._empty_sharding``) and whose optional
        v2/spec/VLM fields are populated only when the executor needs them.
        Used as the ``in_shardings`` template for the backbone / model-step
        jits so every metadata leaf has a fixed placement. VLM leaves are left
        ``None`` since they are not part of the compiled signature for
        text-only buckets.

        When consolidated int32 slab packing (``_pack_step_i32``) is active on
        non-DP SPMD meshes, every metadata leaf is replicated, so returning the
        single prefix sharding ``self._empty_sharding`` broadcasts cleanly
        across every per-bucket :class:`StepI32SlabLayout` and optional VLM
        field. Under SPMD DP, the DP :class:`StepI32SlabLayout` is invariant
        across token buckets (``num_tokens=0, includes_tokens=False``) while
        ``input_ids_buf`` and ``position_ids_buf`` keep ``self._input_sharding``.

        Returns:
            BatchMetadata pytree populated with sharding placeholders, or a
            single replicated sharding prefix for non-DP slab metadata.
        """
        use_spmd_dp = self._uses_spmd_dp()
        if getattr(self, "_use_step_i32_slab", getattr(self, "_pack_step_i32", False)):
            if not use_spmd_dp:
                return self._empty_sharding
            dp_size = max(1, int(getattr(self.metadata, "data_parallel_size", 1) or 1))
            num_reqs_max = max(
                1,
                min(int(self.metadata.get_max_num_seqs()), self.max_num_reqs)
                if self.metadata is not None
                else self.max_num_reqs,
            )
            dp_query_rows = (num_reqs_max // dp_size) + 1 if dp_size > 0 and num_reqs_max % dp_size == 0 else 1
            dp_rows_per_rank = max(1, dp_query_rows - 1)
            group_cfgs = getattr(self, "cache_group_configs", ())
            group_caps = tuple(min(int(cfg.get_max_num_seqs()), self.max_num_reqs) for cfg in group_cfgs)
            dp_layout = StepI32SlabLayout.build(
                num_tokens=0,
                max_num_reqs=self.max_num_reqs,
                includes_tokens=False,
                dp_size=dp_size,
                dp_query_rows=dp_query_rows,
                dp_rows_per_rank=dp_rows_per_rank,
                has_recurrent_slots=self._plain_recurrent_slots,
                enable_spec_recurrent_commit=self.enable_spec_recurrent_commit,
                group_caps=group_caps,
            )
            return BatchMetadata(
                pages_tables=self._empty_sharding,
                input_ids_buf=self._input_sharding,
                position_ids_buf=self._input_sharding,
                packed_step_i32=self._empty_sharding,
                step_i32_layout=dp_layout,
                input_token_handoff_positions=self._empty_sharding,
                input_token_handoff_ids=self._empty_sharding,
                input_token_handoff_count=self._empty_sharding,
                input_token_handoff_offset=self._empty_sharding,
                cache_groups=tuple(
                    RaggedPagesMetadata(
                        pages_tables=self._empty_sharding,
                        context_lens=None,
                        query_start_loc=None,
                        num_seqs=None,
                        slot_mapping=None,
                        position_ids=self._input_sharding,
                        request_distribution=None,
                        num_kv_update_slices=None,
                        spec_recurrent_commit=None,
                        recurrent_state_indices=None,
                        version=config.version,
                        num_slices_per_kv_cache_update_page=config.num_slices_per_kv_cache_update_page,
                        page_size=config.page_size,
                    )
                    for config in group_cfgs
                ),
                layer_to_cache_group=getattr(self, "layer_to_cache_group", ()),
            )
        return BatchMetadata(
            packed_qsl_seqlens=self._empty_sharding,
            packed_i32_padded=self._empty_sharding,
            packed_f32_padded=self._empty_sharding,
            packed_misc_i32=self._empty_sharding,
            pages_tables=self._empty_sharding,
            input_ids_buf=self._input_sharding if use_spmd_dp else self._empty_sharding,
            position_ids_buf=self._input_sharding if use_spmd_dp else self._empty_sharding,
            dp_query_start_loc=self._empty_sharding if use_spmd_dp else None,
            dp_request_distribution=self._empty_sharding if use_spmd_dp else None,
            dp_context_lens=self._empty_sharding if use_spmd_dp else None,
            dp_recurrent_state_indices=self._empty_sharding if (use_spmd_dp or self._plain_recurrent_slots) else None,
            input_token_handoff_positions=self._empty_sharding,
            input_token_handoff_ids=self._empty_sharding,
            input_token_handoff_count=self._empty_sharding,
            input_token_handoff_offset=self._empty_sharding,
            slot_mapping=self._empty_sharding if self._use_slot_mapping else None,
            num_kv_update_slices=self._empty_sharding if self._use_slot_mapping else None,
            spec_recurrent_commit=self._empty_sharding if self.enable_spec_recurrent_commit else None,
            pixel_values=None,
            image_grid_thw=None,
            pixel_values_videos=None,
            video_grid_thw=None,
            cache_groups=tuple(
                RaggedPagesMetadata(
                    pages_tables=self._empty_sharding,
                    context_lens=self._empty_sharding,
                    query_start_loc=self._empty_sharding,
                    num_seqs=self._empty_sharding,
                    slot_mapping=self._empty_sharding if config.version == "v2" else None,
                    position_ids=self._input_sharding if use_spmd_dp else self._empty_sharding,
                    request_distribution=self._empty_sharding,
                    num_kv_update_slices=self._empty_sharding if config.version == "v2" else None,
                    spec_recurrent_commit=self._empty_sharding if self.enable_spec_recurrent_commit else None,
                    recurrent_state_indices=(
                        self._empty_sharding if (use_spmd_dp or self._plain_recurrent_slots) else None
                    ),
                    version=config.version,
                    num_slices_per_kv_cache_update_page=config.num_slices_per_kv_cache_update_page,
                    page_size=config.page_size,
                )
                for config in getattr(self, "cache_group_configs", ())
            ),
            layer_to_cache_group=getattr(self, "layer_to_cache_group", ()),
        )

    def _uses_mpmd_mesh(self) -> bool:
        """Whether this executor's mesh requires the MPMD compile path.

        Drives every PP/SPMD branch in this class: when ``True``, backbone
        and LM head are compiled with ``mesh=`` and (optionally) a
        SpectraX schedule, hidden states are explicitly placed on the
        final-stage submesh, and the resident pipeline runtime is used in
        place of ``spx.jit``'s default dispatcher.
        """
        return self.mesh.is_mpmd

    def _final_stage_mesh(self):
        """Resolve the submesh that owns the final transformer layer.

        Three resolution strategies, in priority order:

        1. The pipeline plan's recorded ``stage_meshes[final_stage]``,
           when an enabled :class:`PipelineInferencePlan` is attached.
        2. ``model._layer_physical_stage_assignment(N-1, N)`` when the
           model exposes the per-layer assignment helper.
        3. Heuristic fallback assuming the last layer lives on the last
           pipeline stage (``stage = (mpmd_dim - 1, mpmd_dim)``).

        Returns ``None`` on SPMD meshes (no PP topology to resolve).
        """
        if not self._uses_mpmd_mesh():
            return None
        if self.pipeline_plan is not None and self.pipeline_plan.is_enabled and self.pipeline_plan.stage_meshes:
            return self.pipeline_plan.stage_meshes[int(self.pipeline_plan.final_stage)]
        text_config = self.model.config.get_text_config()
        total_layers = int(getattr(text_config, "num_hidden_layers", 1))
        if hasattr(self.model, "_layer_physical_stage_assignment"):
            stage = self.model._layer_physical_stage_assignment(total_layers - 1, total_layers)
        else:
            mpmd_dim = int(getattr(self.mesh, "mpmd_dim", 1))
            stage = (mpmd_dim - 1, mpmd_dim)
        return resolve_stage_mesh(self.mesh, stage=stage)

    def _embedding_stage_mesh(self):
        """Resolve the submesh that owns the input embedding layer.

        Mirror of :meth:`_final_stage_mesh` but always points at stage 0
        (the embedding always lives on the first pipeline stage). Used
        for tied-embedding LM-head placement, where the projection
        weights are physically the same as the input embedding's. Returns
        ``None`` on SPMD meshes.
        """
        if not self._uses_mpmd_mesh():
            return None
        if self.pipeline_plan is not None and self.pipeline_plan.is_enabled and self.pipeline_plan.stage_meshes:
            return self.pipeline_plan.stage_meshes[0]
        mpmd_dim = int(getattr(self.mesh, "mpmd_dim", 1))
        return resolve_stage_mesh(self.mesh, stage=(0, mpmd_dim))

    def _lm_head_stage_mesh(self):
        """Pick the embedding-stage or final-stage mesh based on tied-embedding policy.

        For tied-embedding models the LM head reuses the embedding
        weights and must therefore run on the same stage as the embedding
        (stage 0). For untied heads it lives on the same stage as the
        final transformer layer. Centralizing the choice here keeps every
        LM-head sharding helper consistent.
        """
        if self._lm_head_uses_tied_projection:
            return self._embedding_stage_mesh()
        return self._final_stage_mesh()

    def _lm_head_replicated_sharding(self) -> NamedSharding | None:
        """``NamedSharding`` that fully replicates over the LM-head stage.

        Used as the ``out_shardings`` of the LM-head jit so the resulting
        ``[padded_num_reqs, vocab]`` logits are replicated across every
        device in the head stage - convenient because the sampler then
        sees a tensor that doesn't need any cross-stage gather. Returns
        ``None`` on SPMD or when no LM-head stage exists.
        """
        stage_mesh = self._lm_head_stage_mesh()
        if stage_mesh is None:
            return None
        return NamedSharding(stage_mesh, PartitionSpec())

    def _uses_tied_lm_head(self, model: "EasyDeLBaseModule | None" = None) -> bool:
        """Resolve the same projection policy as the model's full LM-head path.

        The model-owned resolver accounts for constructor-level tying and config
        key precedence. Its answer is authoritative, including ``False``. Only
        older models without that capability use the historical config fallback.

        Args:
            model: Optional freshly bound model during a weight/graph refresh.
                Defaults to the executor's model.

        Returns:
            Whether split heads must export the input embedding projection.
        """
        model = self.model if model is None else model
        resolver = getattr(model, "_tie_embeddings_enabled", None)
        if callable(resolver):
            return bool(resolver())

        configs = [model.config]
        get_text_config = getattr(model.config, "get_text_config", None)
        if callable(get_text_config):
            text_config = get_text_config()
            if text_config is not model.config:
                configs.append(text_config)

        for config in configs:
            for key in ("tie_word_embeddings", "share_input_output_layers"):
                if hasattr(config, key) and bool(getattr(config, key)):
                    return True
        return False

    def _lm_head_input_dim(self) -> int:
        """Resolve the projected backbone width from the selected vocabulary head.

        The transformer width need not equal the final backbone output width
        (for example, OPT projects to ``word_embed_proj_dim``). Prefer the
        selected head's logical input metadata, which also works for quantized
        weights, then its canonical weight shape. Older/custom head modules
        without either retain the text-config fallback.
        """
        tied = self._uses_tied_lm_head()
        getter = getattr(self.model, "get_embedding" if tied else "get_lm_head", None)
        projection = getter() if callable(getter) else None
        width = getattr(projection, "features" if tied else "in_features", None)
        if width is None:
            weight = getattr(getattr(projection, "weight", None), "value", None)
            shape = getattr(weight, "shape", ())
            if len(shape) == 2:
                width = shape[-1] if tied else shape[0]
        if width is None:
            width = self.model.config.get_text_config().hidden_size
        return int(width)

    def _model_uses_hybrid_linear_attention(self) -> bool:
        """Detect checkpoints that mix full attention and linear attention layers.

        Hybrid models such as Qwen3.5 carry a ``layer_types`` list on the text
        config with entries like ``"full_attention"`` and
        ``"linear_attention"``. Those models are still valid for true PP
        inference, but the fused PP model-step executable is too aggressive:
        it combines the SpectraX stage dispatch, linear-attention state update,
        row gather, LM head, and sampling boundary into one TPU continuation.
        Keeping them on the split path preserves the same PP schedule while
        avoiding the continuator crash seen on real decode traffic.

        Returns:
            ``True`` if any known config object advertises at least one
            ``linear_attention`` layer; otherwise ``False``.
        """
        configs = [getattr(self.model, "config", None)]
        config = configs[0]
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            text_config = get_text_config()
            if text_config is not config:
                configs.append(text_config)
        elif hasattr(config, "text_config"):
            configs.append(config.text_config)

        for cfg in configs:
            layer_types = getattr(cfg, "effective_layer_types", None)
            if layer_types is None:
                layer_types = getattr(cfg, "layer_types", None)
            if layer_types is None:
                continue
            if any(str(layer_type).lower() in _RECURRENT_LAYER_TYPES for layer_type in layer_types):
                return True
        return False

    def _lm_head_hidden_sharding(self, shape: tuple[int, ...]) -> NamedSharding | None:
        """Sharding for the LM head's input ``[padded_num_reqs, hidden_dim]`` tensor.

        Asks the model's runtime sharding resolver (rebound to the
        LM-head stage mesh) for the ``[EMPTY, EMBED]`` decode-mode
        layout for the given shape, then wraps it in a
        :class:`NamedSharding`. Used both as the ``in_shardings`` for
        the head jit and as the placement target for the gathered hidden
        states fed to it. Returns ``None`` on SPMD or when no LM-head
        stage exists.

        Args:
            shape: Concrete shape of the hidden-state tensor at the call
                site; passed through to ``runtime_sharding_resolver``
                because some resolvers specialize on shape.
        """
        shape = tuple(int(dim) for dim in shape)
        cached = self._lm_head_hidden_sharding_cache.get(shape)
        if shape in self._lm_head_hidden_sharding_cache:
            return cached
        stage_mesh = self._lm_head_stage_mesh()
        if stage_mesh is None:
            self._lm_head_hidden_sharding_cache[shape] = None
            return None
        resolver = self.model.config.runtime_sharding_resolver.with_mesh(stage_mesh)
        spec = resolver.resolve(
            axes=[spx.common_types.EMPTY, spx.common_types.EMBED],
            mode=spx.common_types.MODE_DECODE,
            shape=shape,
        )
        sharding = NamedSharding(stage_mesh, spec)
        self._lm_head_hidden_sharding_cache[shape] = sharding
        return sharding

    def _place_lm_head_hidden(self, hidden_states: jax.Array) -> jax.Array:
        """Move ``hidden_states`` to the LM-head sharding when needed; pass through otherwise.

        Skips the move when (a) the executor is on an SPMD mesh, (b) no
        LM-head sharding can be resolved, or (c) ``hidden_states`` is
        already on the matching mesh+spec. Otherwise issues
        ``jax.device_put`` to satisfy the LM-head jit's
        ``in_shardings`` invariant. The cheap fast path matters because
        every step gathers from the backbone's ``hidden_states`` and
        feeds the result here.
        """
        if not self._uses_mpmd_mesh():
            return hidden_states
        sharding = self._lm_head_hidden_sharding(tuple(hidden_states.shape))
        if sharding is None:
            return hidden_states
        current = getattr(hidden_states, "sharding", None)
        if (
            isinstance(current, NamedSharding)
            and getattr(current, "mesh", None) == sharding.mesh
            and getattr(current, "spec", None) == sharding.spec
        ):
            return hidden_states
        return jax.device_put(hidden_states, sharding)

    def _place_lm_head_index(self, index: jax.Array) -> jax.Array:
        """Move a PP gather-index tensor to the LM-head stage; pass through otherwise.

        Companion to :meth:`_place_lm_head_hidden` for the 1-D
        ``logits_index`` tensors consumed by the pipeline from-parts LM
        head. The head jit runs on the LM-head-stage submesh (stage 0 for
        tied embeddings, the final stage otherwise), but under PP the
        indices are produced replicated on the *final* stage. This rebinds
        them to the LM-head-stage replicated sharding so the head jit's
        ``in_shardings`` are satisfied on a single device set. For untied
        heads the LM-head stage *is* the final stage, so the move is a
        no-op. SPMD / no-stage-mesh cases pass through unchanged.
        """
        if not self._uses_mpmd_mesh():
            return index
        sharding = self._lm_head_replicated_sharding()
        if sharding is None:
            return index
        current = getattr(index, "sharding", None)
        if (
            isinstance(current, NamedSharding)
            and getattr(current, "mesh", None) == sharding.mesh
            and getattr(current, "spec", None) == sharding.spec
        ):
            return index
        return jax.device_put(index, sharding)

    def _stage_local_lm_head_state(self, state: tp.Any) -> tp.Any:
        """Pin every leaf of an exported LM-head state onto the head-stage mesh.

        After :func:`spx.export` produces the LM-head sub-graph state,
        leaves still carry shardings from the full model mesh. This
        helper rebinds them onto just the LM-head stage submesh via
        :func:`spx.extract_sharding_structure` followed by
        :func:`jax.device_put` per leaf. Result is a state pytree whose
        compile-time placement matches the dedicated head jit and which
        does not retain references to devices on other stages. SPMD and
        no-stage-mesh cases pass through unchanged.

        Args:
            state: LM-head state pytree as returned by
                :func:`spx.export`.

        Returns:
            New pytree with the same structure but stage-local leaves.
        """
        if not self._uses_mpmd_mesh():
            return state
        stage_mesh = self._lm_head_stage_mesh()
        if stage_mesh is None:
            return state
        shardings = spx.extract_sharding_structure(state, mesh=self.mesh, stage_mesh=stage_mesh)
        return jax.tree_util.tree_map(
            lambda x, s: jax.device_put(x, s) if s is not None and hasattr(x, "dtype") else x,
            state,
            shardings,
        )

    def _refresh_lm_head_postprocess(self, model: "EasyDeLBaseModule") -> None:
        """Capture the model's final logit post-processing into instance state.

        Compile-time input to the dedicated split LM-head jits, which only hold
        the exported projection and so cannot call ``model.compute_lm_logits``.
        The post-processing is resolved by :func:`resolve_lm_logit_postprocess`:
        the model's optional ``get_lm_logit_postprocess()`` hook is authoritative
        (so families overriding ``compute_lm_logits`` get the same logits as on
        the SPMD and fused PP paths). Only the model-owned contract establishes
        the transformations and their order. Re-derived after every weight refresh.

        The resulting callable is stored as ``_lm_head_postprocess`` and passed
        as a static JIT argument by both split wrappers on every dispatch. A
        successful refresh therefore selects a new compiled transform even when
        tying and projection shape stay unchanged, including for retained wrappers.
        Postprocessing stays fused into the stage-local projection executable.

        Args:
            model: Live :class:`EasyDeLBaseModule` bound from the
                current ``(graphdef, graphstate, graphother)``.
        """
        postprocess = resolve_lm_logit_postprocess(model)
        # Hooks may return unhashable callable objects. The identity-hashable
        # adapter is a static JIT policy token, renewed on every refresh.
        self._lm_head_postprocess = None if postprocess is None else lambda logits: postprocess(logits)

    def refresh_lm_head_state(self, *, graphdef: tp.Any, graphstate: tp.Any, graphother: tp.Any) -> None:
        """Re-export the LM-head sub-graph and place it on the final-stage mesh.

        Pipeline inference compiles the transformer backbone via
        ``spx.jit`` and only projects the sampled-row hidden states
        through the LM head on the final stage. To keep that head
        executable small and reusable across hot weight updates, the
        head graph is re-exported separately each time backbone weights
        change. This method:

        1. Resolves whether the model uses tied embeddings (and if so,
           targets the embedding-stage mesh; otherwise the final-stage
           mesh).
        2. Builds a transient bound model from ``(graphdef, graphstate,
           graphother)``, invokes :meth:`_refresh_lm_head_postprocess`
           to capture clip / scale / soft-cap policy from the live
           model, and selects either ``get_embedding()`` (tied) or
           ``get_lm_head()`` as the projection module.
        3. Exports that projection through :func:`spx.export` and pins
           the resulting state onto the LM-head stage mesh via
           :meth:`_stage_local_lm_head_state` so the per-stage compile
           in :meth:`compile_lm_head` can close over a small, correctly-
           sharded state.

        Models may expose ``get_lm_head_projection()`` returning an exportable
        small ``spx.Module`` implementing the complete hidden-to-logits map,
        including every parameterized vocabulary and ordered transformation.
        In that mode both split entry points call the exported module directly;
        the embedding-attend shortcut and scalar postprocessing are bypassed.
        This capability preserves composite heads without retaining the backbone.

        No-op on SPMD meshes - there's no "final stage" to materialize
        the head on.
        """
        if not self._uses_mpmd_mesh():
            return
        with self.model.mesh:
            model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))
        uses_tied_projection = self._uses_tied_lm_head(model)
        projection_factory = getattr(model, "get_lm_head_projection", None)
        projection_is_complete = callable(projection_factory)
        if uses_tied_projection != self._lm_head_uses_tied_projection or projection_is_complete != getattr(
            self, "_lm_head_projection_is_complete", False
        ):
            # Cached split closures capture both the projection kind and owning
            # stage. A graph refresh changing that policy needs new executables
            # and placement templates, not just new projection weights.
            self.clear_cache()
            self._can_fuse_pipeline_model_step = (
                not uses_tied_projection and not self._model_uses_hybrid_linear_attention()
            )
        self._lm_head_uses_tied_projection = uses_tied_projection
        self._lm_head_projection_is_complete = projection_is_complete
        # The tied precision only feeds the embedding-attend shortcut; a complete
        # model-owned projection carries its own precision.
        tied_precision = (
            self._resolve_tied_lm_head_precision(model) if uses_tied_projection and not projection_is_complete else None
        )
        if tied_precision != getattr(self, "_lm_head_tied_precision", None):
            # Only the split LM-head closures bake the tied matmul precision in
            # (the fused pipeline step is never used for tied heads), so drop
            # just those compiled variants instead of every backbone executable.
            for cache_name in ("_lm_head_cache", "_pipeline_lm_head_cache"):
                cache = getattr(self, cache_name, None)
                if cache is not None:
                    cache.clear()
        self._lm_head_tied_precision = tied_precision
        stage_mesh = self._lm_head_stage_mesh()
        mesh_context = stage_mesh if stage_mesh is not None else self.model.mesh
        with mesh_context:
            if projection_is_complete:
                # The model owns every parameterized projection as well as its
                # ordered transforms. Export the whole small head subgraph,
                # not just get_lm_head() (which can omit auxiliary vocabularies).
                projection = projection_factory()
                self._lm_head_postprocess = None
            else:
                self._refresh_lm_head_postprocess(model)
                projection = model.get_embedding() if self._lm_head_uses_tied_projection else model.get_lm_head()
                # A joint-vocabulary contract cannot be satisfied by exporting
                # just its text head. Validate the selected module rather than
                # assuming get_lm_head/get_embedding is the complete projection.
                # In particular, never serve text-only logits after a refresh
                # to a model whose complete projection has not been exposed.
                text_config = getattr(model.config, "get_text_config", lambda: model.config)()
                total_vocab = getattr(text_config, "total_vocab_size", None)
                unpadded_vocab = None if uses_tied_projection else getattr(text_config, "unpadded_vocab_size", None)
                expected_vocab = total_vocab if total_vocab is not None else unpadded_vocab
                vocab_kind = "joint-vocabulary" if total_vocab is not None else "unpadded-vocabulary"
                if expected_vocab is not None:
                    width_attr = "num_embeddings" if uses_tied_projection else "out_features"
                    projection_vocab = getattr(projection, width_attr, None)
                    if projection_vocab is None:
                        weight = getattr(getattr(projection, "weight", None), "value", None)
                        shape = getattr(weight, "shape", ())
                        if len(shape) == 2:
                            projection_vocab = shape[0] if uses_tied_projection else shape[-1]
                    if projection_vocab != expected_vocab:
                        self.clear_cache()
                        self._lm_head_graphdef = None
                        self._lm_head_state = None
                        self._lm_head_postprocess = None
                        raise ValueError(
                            f"{type(model).__name__} declares {expected_vocab} {vocab_kind} logits, "
                            f"but its selected split projection exposes {projection_vocab}. "
                            "Implement get_lm_head_projection() with the complete hidden-to-logits map; "
                            "exporting only the text projection would silently discard vocabulary logits."
                        )
            lm_head_graphdef, lm_head_state = spx.export(projection)
        self._lm_head_graphdef = lm_head_graphdef
        self._lm_head_state = self._stage_local_lm_head_state(lm_head_state)

    @staticmethod
    def _resolve_tied_lm_head_precision(model: "EasyDeLBaseModule") -> tp.Any:
        """Return the matmul precision the model's full tied LM-head path uses.

        The full path projects through the LM-head linear with the tied
        embedding as its kernel, so that linear's ``precision`` is the
        authoritative one; fall back to the model-level precision.
        """
        head = None
        get_head = getattr(model, "get_lm_head", None)
        if callable(get_head):
            try:
                head = get_head()
            except (AttributeError, NotImplementedError):
                head = None
        precision = getattr(head, "precision", None)
        if precision is None:
            precision = getattr(model, "precision", None)
        return precision

    def _compile_mode(self) -> str:
        """Return the cache-key suffix that identifies the active compile path.

        Three values, mutually exclusive:

        * ``"mpmd"`` - pipeline-parallel MPMD compile (forced when the
          executor's mesh is MPMD, regardless of ``use_aot_forward``).
        * ``"aot"`` - non-PP ahead-of-time compile via
          ``spx.jit(...).lower(...).compile()``.
        * ``"jit"`` - non-PP warmed ``spx.jit`` callables.

        Embedded into every backbone / LM-head / sampler cache key so
        a single :class:`ModelStepExecutor` instance can hold compiled
        variants for several modes simultaneously (useful when toggling
        AOT off for debugging without invalidating MPMD entries).
        """
        if self._uses_mpmd_mesh():
            return "mpmd"
        return "aot" if self.use_aot_forward else "jit"

    def _cache_put(self, key: tuple[int, int, str, str], value: tp.Any) -> None:
        """Store a compiled fused-step variant under ``key`` in ``self._cache``."""
        self._cache_store(self._cache, key, value)

    def cache_keys(self) -> list:
        """Concatenated key list across the backbone and LM-head caches.

        Useful for diagnostics and tests that want to assert which buckets
        have been compiled. The two caches are keyed differently
        (``(num_tokens, "backbone", mode)`` vs
        ``(padded_num_reqs, "lm_head", mode)``) so the returned list is
        heterogeneous.
        """
        return list(self._cache.keys()) + list(self._backbone_cache.keys()) + list(self._lm_head_cache.keys())

    def has(self, key: tuple[int, int, str, str]) -> bool:
        """Whether *both* halves of a ``(num_tokens, padded_num_reqs)`` are cached.

        Convenience for legacy callers that still treat the two-stage
        compile as a single (num_tokens, padded_num_reqs, "model_step",
        mode) key. Splits the input into the backbone and LM-head sub-keys
        and tests cache membership for each.

        Args:
            key: Four-tuple ``(num_tokens, padded_num_reqs, _, mode)``;
                the third element is ignored (kept for backward compat),
                and ``mode`` is auto-resolved from
                :meth:`_compile_mode` when only three elements are
                provided.

        Returns:
            ``True`` iff a backbone has been compiled for ``num_tokens``
            *and* an LM head has been compiled for ``padded_num_reqs``
            under the same compile mode.
        """
        mode = key[3] if len(key) == 4 else self._compile_mode()
        if not self._uses_mpmd_mesh():
            return (int(key[0]), int(key[1]), "model_step", mode) in self._cache
        backbone_key_runtime = (key[0], "backbone", mode, True)
        backbone_key_direct = (key[0], "backbone", mode, False)
        lm_head_key = (key[1], "lm_head", mode)
        return (backbone_key_runtime in self._backbone_cache or backbone_key_direct in self._backbone_cache) and (
            lm_head_key in self._lm_head_cache
        )

    def has_model_step(self, num_tokens: int, padded_num_reqs: int) -> bool:
        """Whether the fused SPMD model-step variant is compiled."""
        mode = self._compile_mode()
        return (int(num_tokens), int(padded_num_reqs), "model_step", mode) in self._cache

    @property
    def single_token_pairs(self) -> frozenset[tuple[int, int]]:
        """``(num_tokens, padded_num_reqs)`` pairs whose general SPMD trace asked for the single-token promise.

        Read through ``getattr`` so executors assembled without ``__init__`` (tests) keep working.
        """
        return frozenset(getattr(self, "_single_token_pairs", ()))

    def has_separate_decode_model_step(self, num_tokens: int, padded_num_reqs: int) -> bool:
        """Return whether a separate ``"model_step_decode"`` variant is cached for this bucket pair."""
        return (int(num_tokens), int(padded_num_reqs), "model_step_decode", self._compile_mode()) in self._cache

    def has_decode_model_step(self, num_tokens: int, padded_num_reqs: int) -> bool:
        """Whether pure-decode windows of this bucket pair have the program they need.

        The pure-decode program (``"model_step_decode"``) is traced under the decode layout and the single-token
        promise (:func:`~easydel.infra.sharding.single_token_rows`). A pair within
        :data:`DECODE_LAYOUT_MAX_TOKENS_PER_REQ` whose general trace never asked for the promise needs none: its
        general program already traces the decode layout (:meth:`compile_model_step`) and is the same program.

        Args:
            num_tokens: Token bucket.
            padded_num_reqs: Request bucket.

        Returns:
            Whether pure-decode windows of the pair have their compiled program.
        """
        pair = (int(num_tokens), int(padded_num_reqs))
        if (*pair, "model_step_decode", self._compile_mode()) in self._cache:
            return True
        traced_decode = traces_decode_layout(*pair) or self._prefer_replicated_residual()
        return traced_decode and pair not in self.single_token_pairs and self.has_model_step(*pair)

    def model_step_key(self, num_tokens: int, padded_num_reqs: int, *, decode_only: bool = False) -> tuple:
        """Return the SPMD model-step cache key that runs a window of this bucket pair.

        Args:
            num_tokens: Token bucket of the window.
            padded_num_reqs: Request bucket of the window.
            decode_only: Whether every row the window packs schedules at most one token
                (``ExecutionManager._is_decode_only_window``).

        Returns:
            ``(num_tokens, padded_num_reqs, kind, mode)`` where ``kind`` is ``"model_step_decode"`` when a
            pure-decode window has a compiled pure-decode program, and ``"model_step"`` otherwise (the general
            program is correct for every window).
        """
        mode = self._compile_mode()
        decode_key = (int(num_tokens), int(padded_num_reqs), "model_step_decode", mode)
        if decode_only and decode_key in self._cache:
            return decode_key
        return (int(num_tokens), int(padded_num_reqs), "model_step", mode)

    def _backbone_cache_key(self, num_tokens: int, *, use_pipeline_runtime: bool) -> tuple[int, str, str, bool]:
        """Build the cache key for a PP backbone variant.

        The token bucket alone is not enough for PP inference: a ``4`` token
        bucket can mean either one request prefill chunked to four prompt
        tokens or four one-token decode requests. The resident stage runtime is
        valid for the decode wavefront, while prefill chunks need the direct
        SpectraX dispatch. Keeping the mode in the cache key lets both variants
        coexist. When no resident ``pipeline_runtime`` is attached, runtime
        dispatch collapses to ``False`` so lookups match the direct variant.
        """
        effective_use_runtime = bool(use_pipeline_runtime) and getattr(self, "_pipeline_runtime", None) is not None
        return (int(num_tokens), "backbone", self._compile_mode(), effective_use_runtime)

    def _backbone_decode_only(self, num_tokens: int, *, use_pipeline_runtime: bool) -> bool:
        """Whether a backbone bucket traces under the decode-layout scope.

        Deliberately a function of the cache key alone. ``padded_num_reqs`` is
        not part of :meth:`_backbone_cache_key` - keeping it out is what makes
        the compile cache linear in the bucket count instead of the cartesian
        product - so anything selecting the traced layout must be recoverable
        from the key. The two compile paths pass different request buckets for
        the same key: :meth:`CompileOrchestrator._compile_backbone_variant`
        sends ``num_tokens`` under the PP runtime and ``max_num_reqs``
        otherwise, while :meth:`compile` forwards the live bucket. Reading the
        caller's value would let whichever compiled first pin a layout the
        other silently reuses, which is the invariant
        :meth:`compile_backbone` documents.

        The PP-runtime variant is therefore unconditionally decode: its real
        request bucket IS the token bucket. That is an invariant, not an
        assumption about this bucket -
        :meth:`ExecutionManager._is_decode_only_window` gates every runtime
        dispatch on ``use_pipeline_runtime`` behind a check that each active
        scheduled row contributes exactly one token, so a prefill window can
        never reach a variant traced here. The direct-dispatch variant serves
        mixed windows and keeps the conservative ``max_num_reqs`` bucket.

        Args:
            num_tokens: Token-axis bucket.
            use_pipeline_runtime: Whether the resident PP stage runtime serves
                this variant.

        Returns:
            ``True`` for a pure-decode window.
        """
        if use_pipeline_runtime:
            return True
        return int(num_tokens) == int(self.max_num_reqs)

    def has_backbone(self, num_tokens: int, *, use_pipeline_runtime: bool = True) -> bool:
        """Whether a backbone variant has been compiled for the given token bucket.

        Args:
            num_tokens: Token-axis bucket size to look up.
            use_pipeline_runtime: Whether to look for the resident PP-runtime
                variant or the direct SpectraX-dispatch variant.

        Returns:
            ``True`` if the backbone cache already contains an entry for
            ``num_tokens`` under the executor's current compile mode.
        """
        if not self._uses_mpmd_mesh():
            return any(key[0] == int(num_tokens) and key[2] == "model_step" for key in self._cache)
        return self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime) in self._backbone_cache

    def has_lm_head(self, padded_num_reqs: int) -> bool:
        """Whether an LM-head variant has been compiled for the given request bucket.

        Args:
            padded_num_reqs: Request-axis bucket size to look up.

        Returns:
            ``True`` if the LM-head cache already contains an entry for
            ``padded_num_reqs`` under the executor's current compile mode.
        """
        if not self._uses_mpmd_mesh():
            return any(key[1] == int(padded_num_reqs) and key[2] == "model_step" for key in self._cache)
        mode = self._compile_mode()
        return (int(padded_num_reqs), "lm_head", mode) in self._lm_head_cache

    def get_compiled_flat(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        decode_only: bool = False,
    ) -> tuple[tp.Any, tuple] | None:
        """Look up the flat-KV SPMD model-step executable and its cache key.

        Returns ``(flat_fn, key)`` when flat KV-leaf execution is active and
        cached for ``(num_tokens, padded_num_reqs)``, else ``None``. The flat
        callable accepts ``(gs_arg, go_arg, kv_leaves_tuple, metadata)`` and
        returns ``(kv_leaves_out, hidden_states, logits, greedy_tokens)``
        without per-step PyTree flatten/unflatten of ``HybridCache``.
        """
        flat_cache = getattr(self, "_flat_cache", None)
        if not getattr(self, "_flat_kv_args", False) or flat_cache is None or self._uses_mpmd_mesh():
            return None
        key = self.model_step_key(num_tokens, padded_num_reqs, decode_only=decode_only)
        fn = flat_cache.get(key)
        if fn is None:
            return None
        if len(flat_cache) > 1 and next(reversed(flat_cache)) != key:
            flat_cache.move_to_end(key)
        return fn, key

    def get_compiled(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        use_pipeline_runtime: bool = True,
        decode_only: bool = False,
    ) -> tp.Any:
        """Stitch backbone + LM head into a single combined callable.

        Looks both compiled halves up under the executor's current compile
        mode and returns a closure that mimics the pre-split unified
        ``model_step`` signature: ``(graphstate, graphother, kv_pages,
        metadata) -> ModelStepOutputs``. The closure performs the
        ``hidden_states[logits_indices]`` gather *outside* the LM-head
        executable so that compiled variant sees a ``[padded_num_reqs,
        hidden_dim]`` input regardless of ``num_tokens``.

        Args:
            num_tokens: Token-axis bucket size; selects the backbone
                variant.
            padded_num_reqs: Request-axis bucket size; selects the LM-head
                variant.
            use_pipeline_runtime: Selects the PP backbone runtime mode. Decode
                wavefronts use the resident stage runtime; prefill chunks use
                direct SpectraX dispatch.
            decode_only: SPMD only: the window is pure decode, so its
                decode-layout program is preferred (see :meth:`model_step_key`).

        Returns:
            Callable producing :class:`ModelStepOutputs` from
            ``(graphstate, graphother, kv_pages, metadata)``. The returned
            ``ModelStepOutputs`` carries the updated KV pages, the full
            backbone hidden states (so callers may reuse them for spec
            decoding etc.), and the gathered logits.
        """
        mode = self._compile_mode()
        if not self._uses_mpmd_mesh():
            return self._cache_lookup(
                self._cache, self.model_step_key(num_tokens, padded_num_reqs, decode_only=decode_only)
            )
        fused_key = (int(num_tokens), int(padded_num_reqs), "model_step", mode)
        if fused_key in self._cache:
            return self._cache_lookup(self._cache, fused_key)
        backbone_fn = self._cache_lookup(
            self._backbone_cache,
            self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime),
        )
        lm_head_fn = self._cache_lookup(self._lm_head_cache, (int(padded_num_reqs), "lm_head", mode))
        _pnr = int(padded_num_reqs)

        def _combined(graphstate_, graphother_, kv_pages_, metadata_):
            """Stitched ``backbone -> gather -> lm_head`` callable for a window.

            Mirrors the pre-split fused ``model_step`` signature so callers do
            not have to know whether the backbone and LM head were compiled
            independently. Performs the ``hidden_states[logits_indices]`` gather
            on the host trace (outside the compiled LM head) so the LM-head
            executable always sees ``[padded_num_reqs, hidden_dim]`` regardless
            of the active token bucket.
            """
            backbone_out = backbone_fn(graphstate_, graphother_, kv_pages_, metadata_)
            # Gather outside the compiled lm_head so it always sees
            # [padded_num_reqs, hidden_dim] regardless of num_tokens.
            logits_indices = metadata_.logits_indices[:_pnr]
            if self._uses_mpmd_mesh():
                logits_indices = replicate_on_array_mesh(logits_indices, backbone_out.hidden_states)
            gathered_hs = backbone_out.hidden_states[logits_indices]
            gathered_hs = self._place_lm_head_hidden(gathered_hs)
            logits = lm_head_fn(graphstate_, graphother_, gathered_hs)
            return ModelStepOutputs(
                kv_pages=backbone_out.kv_pages,
                hidden_states=backbone_out.hidden_states,
                logits=logits,
            )

        return _combined

    def get_backbone(self, *, num_tokens: int, use_pipeline_runtime: bool = True) -> tp.Any:
        """Look up the compiled backbone for ``num_tokens``.

        Args:
            num_tokens: Token-axis bucket size identifying the variant.

        Returns:
            The compiled backbone callable. Has signature
            ``(graphstate, graphother, kv_pages, metadata) -> BackboneOutputs``
            (or, in the AOT-bound path, ``(kv_pages, metadata)`` with
            graphstate / graphother captured as constants).

        Raises:
            KeyError: If no backbone has been compiled for that bucket
                under the current compile mode.
        """
        return self._cache_lookup(
            self._backbone_cache,
            self._backbone_cache_key(num_tokens, use_pipeline_runtime=use_pipeline_runtime),
        )

    def get_lm_head(self, *, padded_num_reqs: int) -> tp.Any:
        """Look up the compiled LM head for ``padded_num_reqs``.

        Args:
            padded_num_reqs: Request-axis bucket size identifying the
                variant.

        Returns:
            The compiled LM-head callable producing ``logits`` of shape
            ``[padded_num_reqs, vocab_size]`` from
            ``(graphstate, graphother, gathered_hidden_states)``.

        Raises:
            KeyError: If no LM head has been compiled for that bucket
                under the current compile mode.
        """
        mode = self._compile_mode()
        return self._cache_lookup(self._lm_head_cache, (int(padded_num_reqs), "lm_head", mode))

    def get_pipeline_lm_head(
        self,
        *,
        padded_num_reqs: int,
        part_rows: tuple[int, ...],
        part_token_shapes: tuple[int, ...] | None = None,
    ) -> tp.Any:
        """Return a PP decode LM-head that gathers/concats microbatch hidden rows.

        The normal PP microbatch path used to launch a separate combine kernel
        to gather hidden rows from each microbatch into a full
        ``[padded_num_reqs, hidden]`` tensor, then launch the LM head.  This
        variant folds that gather/concat directly into the final-stage LM-head
        executable, which removes one device dispatch from every decode step.

        Args:
            padded_num_reqs: Padded request-count bucket for output logits.
            part_rows: Number of gathered rows (index vector length) per microbatch.
            part_token_shapes: Optional leading token dimension of each microbatch's
                backbone ``hidden_states`` tensor (``microbatch_num_tokens``). When
                supplied, warm-up traces the exact runtime tensor shapes instead of
                ``part_rows``, avoiding a redundant first-call recompile.
        """
        mode = self._compile_mode()
        part_rows = tuple(int(x) for x in part_rows)
        if part_token_shapes is None:
            resolved_token_shapes = tuple(max(1, int(rows)) for rows in part_rows)
        else:
            resolved_token_shapes = tuple(max(1, int(tokens)) for tokens in part_token_shapes)
            if len(resolved_token_shapes) != len(part_rows):
                raise ValueError(
                    f"part_token_shapes length ({len(resolved_token_shapes)}) must match part_rows ({len(part_rows)})."
                )
        key = (int(padded_num_reqs), part_rows, resolved_token_shapes, "pipeline_lm_head", mode)
        cached = self._pipeline_lm_head_cache.get(key)
        if cached is not None:
            return cached
        if not self._uses_mpmd_mesh():
            return self.get_lm_head(padded_num_reqs=padded_num_reqs)
        if self._lm_head_graphdef is None or self._lm_head_state is None:
            raise ValueError("eSurge PP lm_head state was not initialized.")

        hidden_dim = self._lm_head_input_dim()
        dtype = self.model.dtype
        dummy_parts = []
        dummy_indices = []
        for rows, token_rows in zip(part_rows, resolved_token_shapes, strict=True):
            rows = max(1, int(rows))
            token_rows = max(rows, int(token_rows))
            dummy_hs = jnp.zeros((token_rows, hidden_dim), dtype=dtype)
            part_sharding = self._lm_head_hidden_sharding(tuple(dummy_hs.shape))
            if part_sharding is not None:
                dummy_hs = jax.device_put(dummy_hs, part_sharding)
            dummy_parts.append(dummy_hs)
            dummy_indices.append(self._place_lm_head_index(jnp.arange(rows, dtype=jnp.int32)))

        stage_mesh = self._lm_head_stage_mesh()
        logits_sharding = self._lm_head_replicated_sharding()
        lm_head_state = self._lm_head_state
        lm_head_graphdef = self._lm_head_graphdef
        uses_tied_projection = self._lm_head_uses_tied_projection and not getattr(
            self, "_lm_head_projection_is_complete", False
        )
        mesh_context = stage_mesh if stage_mesh is not None else self.model.mesh

        jit_kwargs = {}
        if logits_sharding is not None:
            jit_kwargs["out_shardings"] = logits_sharding

        tied_precision = getattr(self, "_lm_head_tied_precision", None)

        @jax.jit(static_argnums=(3, 4), **jit_kwargs)
        def _stage_lm_head_from_parts(head_state_, hidden_parts_, index_parts_, head_graphdef, postprocess):
            """Per-PP-stage compiled LM head consuming microbatch hidden parts.

            The PP backbone produces one ``hidden_parts_[i]`` tensor per
            microbatch on the final stage; this compiled function gathers the
            relevant rows via ``index_parts_[i]``, concatenates and pads them
            to ``padded_num_reqs``, applies the LM head projection (handling
            tied weights and ``native_forward`` overrides), and applies the
            model's final logit post-processing (see
            :func:`resolve_lm_logit_postprocess`) before returning the
            logits. Runs inside the
            stage submesh so logits sharding matches the LM-head placement.
            """
            with mesh_context:
                with jax.named_scope("easydel/esurge/pp_lm_head_from_parts"):
                    with jax.named_scope("easydel/esurge/pp_lm_head_from_parts/gather_hidden_rows"):
                        gathered = tuple(
                            part_hidden[part_indices]
                            for part_hidden, part_indices in zip(hidden_parts_, index_parts_, strict=True)
                        )
                        hs_ = jnp.concatenate(gathered, axis=0)
                        pad_rows = int(padded_num_reqs) - int(hs_.shape[0])
                        if pad_rows > 0:
                            hs_ = jnp.pad(hs_, ((0, pad_rows), (0, 0)))
                        hs_ = hs_[: int(padded_num_reqs)]

                    return _project_stage_lm_head(
                        head_graphdef,
                        head_state_,
                        hs_,
                        uses_tied_projection=uses_tied_projection,
                        postprocess=postprocess,
                        tied_precision=tied_precision,
                        scope="easydel/esurge/pp_lm_head_from_parts",
                    )

        _ = _stage_lm_head_from_parts(
            lm_head_state,
            tuple(dummy_parts),
            tuple(dummy_indices),
            lm_head_graphdef,
            self._lm_head_postprocess,
        )

        def wrapped_lm_head_from_parts(graphstate_, graphother_, hidden_parts_, index_parts_):
            """Trace-friendly wrapper that re-binds the live LM-head state.

            ``graphstate_`` / ``graphother_`` are captured here only for API
            compatibility - the compiled inner closure (``_stage_lm_head_from_parts``)
            instead reads ``self._lm_head_state`` directly so weight hot-swaps
            via :meth:`update_graphs` take effect without recompilation.
            """
            _ = (graphstate_, graphother_)
            if self._lm_head_state is None:
                raise ValueError("eSurge PP lm_head state was not initialized.")
            # The PP backbone emits the final-stage hidden rows and their gather
            # indices on the *final* stage's submesh, but this LM-head jit runs on
            # the LM-head stage (stage 0 for tied embeddings). Rebind the small
            # per-part tensors onto the LM-head-stage sharding so the jit sees all
            # of its inputs (tied weight + hidden + indices) on one device set,
            # instead of replicating the large tied projection onto the final
            # stage. For untied heads the LM-head stage is the final stage, so
            # these are no-ops.
            hidden_parts_ = tuple(self._place_lm_head_hidden(part) for part in hidden_parts_)
            index_parts_ = tuple(self._place_lm_head_index(idx) for idx in index_parts_)
            return _stage_lm_head_from_parts(
                self._lm_head_state,
                hidden_parts_,
                index_parts_,
                self._lm_head_graphdef,
                self._lm_head_postprocess,
            )

        self._cache_store(self._pipeline_lm_head_cache, key, wrapped_lm_head_from_parts)
        return wrapped_lm_head_from_parts

    def compile(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
    ) -> ModelStepOutputs | BackboneOutputs | None:
        """Compile (or no-op-if-cached) the backbone and the LM head.

        Backbone is keyed solely by ``num_tokens`` because its compute
        cost dominates and depends only on the token-axis padding;
        request-axis padding is absorbed by the LM-head executable, which
        is keyed solely by ``padded_num_reqs``. This split keeps the
        compile-cache product small (``|num_tokens|`` + ``|padded_num_reqs|``
        instead of their cartesian product).

        Args:
            num_tokens: Token-axis bucket size to compile for.
            padded_num_reqs: Request-axis bucket size to compile for.
            graphdef: Static model graph definition. Stashed on ``self`` so
                wrapper closures can see fresh weights after a hot-swap.
            graphstate: Live mutable parameters used as the trace template.
            graphother: Live auxiliary buffers used as the trace template.
            inputs: Dummy ``StepFunctionInputs`` shaped for ``num_tokens``
                used by the AOT path's ``lower(...).compile()`` call.

        Returns:
            :class:`BackboneOutputs` produced by the eager pre-touch when
            the backbone path uses warmed ``spx.jit`` callables.
            ``None`` if either half was already compiled or when the AOT
            path is taken (no eager call is made).
        """
        if not self._uses_mpmd_mesh():
            return self.compile_model_step(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                graphdef=graphdef,
                graphstate=graphstate,
                graphother=graphother,
                inputs=inputs,
            )
        self.graphdef = graphdef
        backbone_out = self.compile_backbone(
            num_tokens=num_tokens,
            padded_num_reqs=padded_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
        )
        self.compile_lm_head(
            padded_num_reqs=padded_num_reqs,
            graphdef=graphdef,
            graphstate=graphstate,
            graphother=graphother,
            inputs=inputs,
        )
        return backbone_out

    def compile_model_step(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        decode_layout: bool = False,
    ) -> ModelStepOutputs | None:
        """Compile the fused SPMD model step for one token/request bucket pair.

        ``decode_layout=True`` compiles the separate pure-decode program (``"model_step_decode"`` key, traced under the
        decode layout and the single-token promise :func:`~easydel.infra.sharding.single_token_rows`) that pure-decode
        windows of the pair run: for a pair beyond :data:`DECODE_LAYOUT_MAX_TOKENS_PER_REQ`, and for a pair within it
        whose general trace asked for the promise (:attr:`single_token_pairs`, recorded while the general program is
        traced, so the general program must be compiled first). Other pairs within the ratio trace their general
        program under the decode layout and need nothing more.

        The MPMD path intentionally keeps the backbone and LM head separate so
        stage-local placement can be controlled. On SPMD there is no stage
        boundary, so splitting the decode step into backbone -> host-side gather
        -> LM-head creates extra device dispatches on every generated token.
        This fused executable restores the old single-step shape while keeping
        the same ``ModelStepOutputs`` contract.
        """
        if self._uses_mpmd_mesh():
            raise RuntimeError("compile_model_step is only used on SPMD meshes.")
        if self._model_step_fn is None:
            raise RuntimeError("SPMD model-step function was not initialized.")

        self.graphdef = graphdef
        mode = self._compile_mode()
        pair = (int(num_tokens), int(padded_num_reqs))
        traced_decode = traces_decode_layout(num_tokens, padded_num_reqs) or self._prefer_replicated_residual()
        separate_decode = bool(decode_layout) and (not traced_decode or pair in self.single_token_pairs)
        decode_only = separate_decode or traced_decode
        key = (*pair, "model_step_decode" if separate_decode else "model_step", mode)
        if key in self._cache:
            return None
        step_fn = self._model_step_fn_decode if separate_decode else self._model_step_fn

        graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)
        for _attempt in range(2):
            step_fn = self._model_step_fn_decode if separate_decode else self._model_step_fn
            flat_kv = bool(
                getattr(self, "_flat_kv_args", False) and getattr(self, "_kv_pages_treedef", None) is not None
            )
            kv_treedef = self._kv_pages_treedef if flat_kv else None
            active_indices = getattr(self, "_kv_active_indices", ()) if flat_kv else ()
            readonly_indices = getattr(self, "_kv_readonly_indices", ()) if flat_kv else ()
            readonly_shardings = getattr(self, "_kv_readonly_shardings", ()) if flat_kv else ()
            if flat_kv:
                all_kv_leaves = tuple(jax.tree_util.tree_leaves(inputs.kv_pages))
                if readonly_indices:
                    kv_arg, ro_kv_arg = self.split_flat_kv_leaves(all_kv_leaves)
                else:
                    kv_arg = all_kv_leaves
                    ro_kv_arg = ()
            else:
                kv_arg = inputs.kv_pages
                ro_kv_arg = ()
            # Buckets with few tokens per request (``traces_decode_layout``) and
            # decode twins are traced under the decode-layout scope: the residual
            # stream stays replicated over TP, removing the per-layer
            # norm/qkv/router collectives self-inflicted by tp-sharded activations.
            # The condition is derivable from the bucket key itself, so the
            # compiled cache stays consistent (a given (num_tokens,
            # padded_num_reqs) shape always traces in the same mode). The
            # pure-decode twin also traces under the single-token promise; the
            # general trace records whether the model asked for it.
            prev_formats_resolved = self._graph_arg_formats_resolved
            try:
                with (
                    decode_mode_specs(decode_only),
                    single_token_rows(separate_decode),
                    record_single_token_rows_queries() as queries,
                ):
                    if self.use_aot_forward:
                        compiled = None
                        lower_args = (
                            (
                                graphdef,
                                graphstate_arg,
                                graphother_arg,
                                kv_arg,
                                ro_kv_arg,
                                inputs.batch_metadata,
                                int(padded_num_reqs),
                            )
                            if readonly_indices
                            else (
                                graphdef,
                                graphstate_arg,
                                graphother_arg,
                                kv_arg,
                                inputs.batch_metadata,
                                int(padded_num_reqs),
                            )
                        )
                        if not self._graph_arg_formats_resolved:
                            # Once per executor, before any program exists: only the decode layout's preferences are
                            # adopted (the first pair compiled is the smallest token bucket).
                            self._graph_arg_formats_resolved = True
                            auto_fn = (
                                self._build_model_step_fn(
                                    kv_pages_template=inputs.kv_pages,
                                    graphstate_template=graphstate,
                                    graphother_template=graphother,
                                    auto_graph_layouts=True,
                                )
                                if decode_only and self._flat_state_args and not self._cache
                                else None
                            )
                            if auto_fn is not None:
                                compiled = self._adopt_decode_graph_layouts(auto_fn, lower_args)
                                graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)
                                lower_args = (
                                    (
                                        graphdef,
                                        graphstate_arg,
                                        graphother_arg,
                                        kv_arg,
                                        ro_kv_arg,
                                        inputs.batch_metadata,
                                        int(padded_num_reqs),
                                    )
                                    if readonly_indices
                                    else (
                                        graphdef,
                                        graphstate_arg,
                                        graphother_arg,
                                        kv_arg,
                                        inputs.batch_metadata,
                                        int(padded_num_reqs),
                                    )
                                )
                        if compiled is None:
                            compiled = step_fn.lower(*lower_args).compile()  # pyright: ignore[reportFunctionMemberAccess]
                        if queries.asked and not separate_decode:
                            self._single_token_pairs.add(pair)
                        if flat_kv:
                            fast_compiled = _DirectAotFlatCaller.try_wrap(
                                compiled,
                                n_gs=len(graphstate_arg),
                                n_go=len(graphother_arg),
                                n_kv=len(kv_arg),
                                n_ro=len(ro_kv_arg),
                                sample_metadata=inputs.batch_metadata,
                            )
                            self._cache_store(self._flat_cache, key, fast_compiled)
                            self._cache_store(
                                self._cache,
                                key,
                                _FlatKVModelStepProxy(
                                    fast_compiled,
                                    kv_treedef,
                                    active_indices=active_indices,
                                    readonly_indices=readonly_indices,
                                    readonly_shardings=readonly_shardings,
                                ),
                            )
                        else:
                            self._cache_store(self._cache, key, compiled)
                        return None

                    if flat_kv:
                        if readonly_indices:

                            def wrapped_flat_model_step(
                                graphstate_,
                                graphother_,
                                kv_leaves_,
                                ro_leaves_,
                                metadata_,
                                _step_fn=step_fn,
                            ):
                                return _step_fn(
                                    self.graphdef,
                                    graphstate_,
                                    graphother_,
                                    kv_leaves_,
                                    ro_leaves_,
                                    metadata_,
                                    padded_num_reqs,
                                )

                        else:

                            def wrapped_flat_model_step(
                                graphstate_,
                                graphother_,
                                kv_leaves_,
                                metadata_,
                                _step_fn=step_fn,
                            ):
                                return _step_fn(
                                    self.graphdef,
                                    graphstate_,
                                    graphother_,
                                    kv_leaves_,
                                    metadata_,
                                    padded_num_reqs,
                                )

                        wrapped_model_step = _FlatKVModelStepProxy(
                            wrapped_flat_model_step,
                            kv_treedef,
                            active_indices=active_indices,
                            readonly_indices=readonly_indices,
                            readonly_shardings=readonly_shardings,
                        )

                        out = wrapped_model_step(graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata)
                        if queries.asked and not separate_decode:
                            self._single_token_pairs.add(pair)
                        self._cache_store(self._flat_cache, key, wrapped_flat_model_step)
                        self._cache_store(self._cache, key, wrapped_model_step)
                        return out

                    def wrapped_model_step(graphstate_, graphother_, kv_pages_, metadata_, _step_fn=step_fn):
                        """JIT-mode SPMD model-step wrapper that re-injects the live ``graphdef``.

                        Captures ``self`` so the AOT-bypass path always traces against the
                        most recent graphdef set by :meth:`update_graphs`, while keeping
                        the wrapper's ``(graphstate, graphother, kv_pages, metadata)``
                        signature symmetric with the AOT-compiled variant.
                        """
                        return _step_fn(
                            self.graphdef,
                            graphstate_,
                            graphother_,
                            kv_pages_,
                            metadata_,
                            padded_num_reqs,
                        )

                    out = wrapped_model_step(graphstate_arg, graphother_arg, inputs.kv_pages, inputs.batch_metadata)
                if queries.asked and not separate_decode:
                    self._single_token_pairs.add(pair)
                self._cache_store(self._cache, key, wrapped_model_step)
                return out
            except _ReadonlyKvMutatedError:
                if not readonly_indices or _attempt > 0:
                    raise
                logger.info(
                    "Model mutated a readonly KV sidecar leaf during trace; falling back to full donated flat-KV leaves."
                )
                self._graph_arg_formats_resolved = prev_formats_resolved
                self._kv_active_indices = ()
                self._kv_readonly_indices = ()
                self._kv_readonly_shardings = ()
                self._cache.clear()
                self._flat_cache.clear()
                if self._extract_kv_leaf_shardings(inputs.kv_pages, readonly_indices=()) is None:
                    self._flat_kv_args = False
                self._model_step_fn = self._build_model_step_fn(
                    kv_pages_template=inputs.kv_pages,
                    graphstate_template=graphstate,
                    graphother_template=graphother,
                )
                self._model_step_fn_decode = self._build_model_step_fn(
                    kv_pages_template=inputs.kv_pages,
                    graphstate_template=graphstate,
                    graphother_template=graphother,
                )
        return None

    def compile_pipeline_model_step(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
    ) -> ModelStepOutputs | None:
        """Compile the fused PP model step for one token/request bucket pair.

        The regular MPMD decode path historically launched the pipeline
        backbone, then gathered sampled hidden rows and ran a separate final-
        stage LM-head executable. That split is useful for PP microbatch
        wavefronts, but it is expensive for the latency path where each decode
        step contains a single logical batch: the extra LM-head launch lands on
        every generated token.

        This variant keeps the backbone split across SpectraX pipeline stages
        while placing the sampled-row gather and LM-head projection in the same
        final-stage ``sxjit`` plan. It is only enabled for untied LM heads; tied
        projection models still use the split path so their embedding-stage
        weights are not pulled across the PP boundary.
        """
        if not self._uses_mpmd_mesh():
            raise RuntimeError("compile_pipeline_model_step is only used on MPMD meshes.")
        if not self.supports_pipeline_model_step:
            return None

        self.graphdef = graphdef
        mode = self._compile_mode()
        key = (int(num_tokens), int(padded_num_reqs), "model_step", mode)
        if key in self._cache:
            return None

        pnr = int(padded_num_reqs)
        kv_t, gs_t, go_t = getattr(self, "_pipeline_model_step_templates", (None, None, None))
        if kv_t is None and inputs is not None:
            self.refresh_kv_pages_template(inputs.kv_pages)
        if gs_t is None or go_t is None:
            self.refresh_graph_templates(graphstate, graphother)
        pipeline_model_step_fn = self._get_pipeline_model_step_fn(pnr, graphdef=self.graphdef)

        def wrapped_pipeline_model_step(graphstate_, graphother_, kv_pages_, metadata_):
            """Dispatch the fused PP backbone+LM-head plan for one decode step.

            Forwards to :meth:`_dispatch_pipeline_model_step`, which routes the
            call through the resident :class:`PipelineStageRuntime` when one is
            configured. The closure binds ``padded_num_reqs`` and the prepared
            ``pipeline_model_step_fn`` so the SpectraX prepare cache stays
            stable across decode steps with the same window shape.
            """
            return self._dispatch_pipeline_model_step(
                pipeline_model_step_fn,
                graphstate_,
                graphother_,
                kv_pages_,
                metadata_,
                padded_num_reqs=pnr,
            )

        # See compile_model_step: pure-decode buckets trace under the
        # decode-layout scope (condition derivable from the bucket key).
        with decode_mode_specs(int(num_tokens) == pnr):
            out = wrapped_pipeline_model_step(graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
        self._cache_store(self._cache, key, wrapped_pipeline_model_step)
        return out

    def compile_backbone(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        use_pipeline_runtime: bool = True,
    ) -> BackboneOutputs | None:
        """Compile the transformer forward for one token bucket.

        Selects between three implementations depending on the active
        compile mode (set by :meth:`_compile_mode`):

        * **MPMD** - wraps the call in a closure that defers to
          :meth:`_dispatch_pipeline_backbone`, which routes through the
          resident :class:`PipelineStageRuntime` when available; eagerly
          warms once with the dummy inputs.
        * **AOT** - lowers and compiles the backbone jit through
          ``spx.jit(...).lower(...).compile()`` with graphstate / graphother
          as normal dynamic inputs.
        * **JIT** - stores a closure around the warmed ``spx.jit`` callable.

        Caches the resulting callable in ``self._backbone_cache`` keyed
        by ``(num_tokens, "backbone", mode)``.

        Args:
            num_tokens: Token-axis bucket to compile for.
            padded_num_reqs: Request-axis bucket the caller is compiling for.
                Accepted for signature symmetry with
                :meth:`compile_model_step`; it does NOT select the trace mode,
                because it is not part of the backbone cache key. See the
                comment on the ``decode_only`` derivation below.
            graphdef: Updated graphdef pinned on ``self`` for closure use.
            graphstate, graphother: Trace templates / capture constants.
            inputs: Dummy ``StepFunctionInputs`` providing concrete shapes
                for the lower step.
            use_pipeline_runtime: If true, route the MPMD wrapper through the
                resident PP stage runtime. Prefill-shaped split buckets pass
                false because the resident continuator is only valid for the
                decode/carry wavefront path.

        Returns:
            :class:`BackboneOutputs` from the eager warm-up call when the
            MPMD or non-bound JIT paths are taken; ``None`` for the AOT
            paths (no eager call) and when the bucket was already cached.
        """
        self.graphdef = graphdef
        effective_use_runtime = bool(use_pipeline_runtime) and getattr(self, "_pipeline_runtime", None) is not None
        key = self._backbone_cache_key(num_tokens, use_pipeline_runtime=effective_use_runtime)
        if key in self._backbone_cache:
            return None

        # See compile_model_step: pure-decode buckets trace under the decode-
        # layout scope. The condition is derived from the cache key rather
        # than from `padded_num_reqs`, so every caller compiling this bucket
        # agrees on the layout - see _backbone_decode_only.
        decode_only = self._backbone_decode_only(num_tokens, use_pipeline_runtime=effective_use_runtime)
        backbone_fn = self._backbone_fn_decode if decode_only else self._backbone_fn

        if self._uses_mpmd_mesh():

            def wrapped_backbone(graphstate_, graphother_, kv_pages_, metadata_):
                """MPMD backbone wrapper using resident PP or direct sxjit dispatch."""
                if effective_use_runtime:
                    return self._dispatch_pipeline_backbone(
                        graphstate_, graphother_, kv_pages_, metadata_, backbone_fn=backbone_fn
                    )
                return backbone_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)

            with decode_mode_specs(decode_only):
                out = wrapped_backbone(graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
            jax.block_until_ready(out.hidden_states)
            self._cache_store(self._backbone_cache, key, wrapped_backbone)
            return out

        if self.use_aot_forward:
            with decode_mode_specs(decode_only):
                compiled = backbone_fn.lower(  # pyright: ignore[reportFunctionMemberAccess]
                    *(graphdef, graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
                ).compile()
            self._cache_store(self._backbone_cache, key, compiled)
            return None

        def wrapped_backbone(graphstate_, graphother_, kv_pages_, metadata_):
            """JIT-mode backbone wrapper that re-injects the live ``graphdef``.

            Lets weight hot-swaps (via :meth:`update_graphs`) take effect on
            the next call without recompiling, by reading ``self.graphdef``
            inside the closure each call.
            """
            return backbone_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)

        with decode_mode_specs(decode_only):
            out = wrapped_backbone(graphstate, graphother, inputs.kv_pages, inputs.batch_metadata)
        self._cache_store(self._backbone_cache, key, wrapped_backbone)
        return out

    def _dispatch_pipeline_backbone(
        self, graphstate_, graphother_, kv_pages_, metadata_, *, backbone_fn=None
    ) -> BackboneOutputs:
        """Run the backbone through the resident PP runtime, falling back to direct call.

        Called from the MPMD-mode wrapper installed by
        :meth:`compile_backbone`. When :class:`PipelineStageRuntime` is
        available (it is, whenever the executor was built with an
        enabled :class:`PipelineInferencePlan`), the call is routed
        through :meth:`PipelineStageRuntime.dispatch` so the
        per-stage worker threads service the SpectraX compile plan and
        last-call dispatch stats are surfaced via
        :meth:`last_pipeline_stats`. With no runtime configured (single-
        stage MPMD topology), the fallback path invokes ``self._backbone_fn``
        directly, leaving SpectraX's default in-line dispatcher in
        charge.

        Args:
            graphstate_, graphother_, kv_pages_, metadata_: Same step
                inputs the compiled wrapper received from the runner.
            backbone_fn: The layout-specific backbone jit to dispatch
                (decode twin vs standard); defaults to the standard fn for
                legacy callers.

        Returns:
            :class:`BackboneOutputs` for this step.
        """
        if backbone_fn is None:
            backbone_fn = self._backbone_fn
        pipeline_runtime = self.pipeline_runtime
        if pipeline_runtime is None:
            return backbone_fn(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)
        return pipeline_runtime.dispatch(
            backbone_fn,
            self.graphdef,
            graphstate_,
            graphother_,
            kv_pages_,
            metadata_,
            prepare_cache_key=(
                "backbone",
                int(
                    metadata_.num_token_slots
                    if hasattr(metadata_, "num_token_slots")
                    else metadata_.input_ids_buf.shape[0]
                ),
                self._kv_prepare_signature(kv_pages_, metadata_),
                id(self.graphdef),
                int(getattr(self, "_weight_generation", 0)),
            ),
            runtime_static_argnums=(0, 1, 2),
        )

    def _dispatch_pipeline_model_step(
        self,
        pipeline_model_step_fn: tp.Any,
        graphstate_,
        graphother_,
        kv_pages_,
        metadata_,
        *,
        padded_num_reqs: int,
    ) -> ModelStepOutputs:
        """Run the fused PP model step through the resident pipeline runtime.

        This mirrors :meth:`_dispatch_pipeline_backbone`, but the prepared
        ``sxjit`` function includes the sampled-row hidden gather and LM-head
        projection. The prepare-cache key includes both token and request
        buckets because the LM-head gather has a static ``padded_num_reqs``.
        """
        pipeline_runtime = self.pipeline_runtime
        if pipeline_runtime is None:
            return pipeline_model_step_fn(
                graphstate_,
                graphother_,
                kv_pages_,
                metadata_,
            )
        return pipeline_runtime.dispatch(
            pipeline_model_step_fn,
            graphstate_,
            graphother_,
            kv_pages_,
            metadata_,
            prepare_cache_key=(
                "model_step",
                int(
                    metadata_.num_token_slots
                    if hasattr(metadata_, "num_token_slots")
                    else metadata_.input_ids_buf.shape[0]
                ),
                int(padded_num_reqs),
                self._kv_prepare_signature(kv_pages_, metadata_),
                id(self.graphdef),
                int(getattr(self, "_weight_generation", 0)),
            ),
            runtime_static_argnums=(0, 1),
        )

    def _build_pipeline_kv_carry_map(
        self,
        graphstate_,
        graphother_,
        kv_pages_,
        metadata_,
        *,
        num_tokens: int,
    ) -> dict[int, dict[int, int]]:
        """Map KV input leaves to same-stage KV outputs for PP microbatches.

        ``BackboneOutputs`` flattens as ``(kv_pages leaves..., hidden_states)``.
        The sxjit plan tells us which physical stage produced each output leaf;
        pairing those first ``len(kv_pages)`` output leaves with the
        corresponding ``kv_pages`` input leaves gives SpectraX enough
        information to carry each stage's local cache from microbatch N to
        microbatch N+1 while the other stages continue their own wavefront.
        """
        cache_key = (int(num_tokens), self._kv_prepare_signature(kv_pages_, metadata_))
        cached = self._pipeline_kv_carry_map_cache.get(cache_key)
        if cached is not None:
            return cached

        # The microbatched PP wavefront always runs the decode-layout twin.
        prepare = getattr(self._backbone_fn_decode, "_mpmd_prepare", None)
        if prepare is None:
            return {}
        state = prepare(self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)
        fn_outvar_map = state.get("fn_outvar_map")
        if not fn_outvar_map:
            return {}

        kv_flat_count = len(jax.tree.leaves(kv_pages_))
        if kv_flat_count <= 0:
            return {}
        if len(fn_outvar_map) < kv_flat_count:
            raise RuntimeError("MPMD backbone output map is missing KV-cache leaves.")

        kv_flat_start = len(jax.tree.leaves((self.graphdef, graphstate_, graphother_)))
        carry_map: dict[int, dict[int, int]] = {}
        for leaf_offset in range(kv_flat_count):
            mapping = fn_outvar_map[leaf_offset]
            if len(mapping) < 2:
                continue
            stage_idx, stage_out_pos = mapping[:2]
            if not isinstance(stage_idx, int):
                continue
            carry_map.setdefault(int(stage_idx), {})[kv_flat_start + leaf_offset] = int(stage_out_pos)
        self._pipeline_kv_carry_map_cache[cache_key] = carry_map
        return carry_map

    def execute_many(
        self,
        *,
        num_tokens: int,
        padded_num_reqs: int,
        input_batches: tp.Sequence[tuple[tp.Any, tp.Any, tp.Any, BatchMetadata]],
    ) -> list[ModelStepOutputs]:
        """Execute same-shaped model-step microbatches through the PP wavefront.

        This is used by decode-time pipeline parallelism. The transformer
        backbone runs via SpectraX's stage-local carry executor; the LM head
        remains the small final-stage projection already used by
        :meth:`get_compiled`.

        Args:
            num_tokens: Token-axis bucket size shared by every microbatch.
            padded_num_reqs: Request-axis bucket size shared by every microbatch.
            input_batches: Iterable of ``(graphstate, graphother, kv_pages,
                metadata)`` tuples, one per microbatch.

        Returns:
            List of :class:`ModelStepOutputs`, one per microbatch, in the
            order ``input_batches`` was provided.
        """
        if len(input_batches) == 0:
            return []
        if not self._uses_mpmd_mesh() or self._pipeline_runtime is None or len(input_batches) == 1:
            model_fn = self.get_compiled(
                num_tokens=num_tokens,
                padded_num_reqs=padded_num_reqs,
                use_pipeline_runtime=False,
            )
            return [model_fn(*batch) for batch in input_batches]

        backbone_outputs = self.execute_backbones_many(num_tokens=num_tokens, input_batches=input_batches)
        lm_head_fn = self.get_lm_head(padded_num_reqs=padded_num_reqs)

        outputs: list[ModelStepOutputs] = []
        _pnr = int(padded_num_reqs)
        for (graphstate_, graphother_, _, metadata_), backbone_out in zip(
            input_batches,
            backbone_outputs,
            strict=True,
        ):
            logits_indices = metadata_.logits_indices[:_pnr]
            logits_indices = replicate_on_array_mesh(logits_indices, backbone_out.hidden_states)
            gathered_hs = backbone_out.hidden_states[logits_indices]
            gathered_hs = self._place_lm_head_hidden(gathered_hs)
            logits = lm_head_fn(graphstate_, graphother_, gathered_hs)
            outputs.append(
                ModelStepOutputs(
                    kv_pages=backbone_out.kv_pages,
                    hidden_states=backbone_out.hidden_states,
                    logits=logits,
                )
            )
        return outputs

    def execute_backbones_many(
        self,
        *,
        num_tokens: int,
        input_batches: tp.Sequence[tuple[tp.Any, tp.Any, tp.Any, BatchMetadata]],
    ) -> list[BackboneOutputs]:
        """Run same-shaped backbone microbatches through SpectraX PP wavefront.

        Args:
            num_tokens: Token-axis bucket size shared by every microbatch.
            input_batches: Iterable of ``(graphstate, graphother, kv_pages,
                metadata)`` tuples, one per microbatch.

        Returns:
            List of :class:`BackboneOutputs` matching the order of
            ``input_batches``.
        """
        if len(input_batches) == 0:
            return []
        if not self._uses_mpmd_mesh() or self._pipeline_runtime is None or len(input_batches) == 1:
            backbone_fn = self.get_backbone(num_tokens=num_tokens)
            return [backbone_fn(*batch) for batch in input_batches]

        self.get_backbone(num_tokens=num_tokens)
        graphstate0, graphother0, kv_pages0, metadata0 = input_batches[0]
        carry_map = self._build_pipeline_kv_carry_map(
            graphstate0,
            graphother0,
            kv_pages0,
            metadata0,
            num_tokens=num_tokens,
        )
        backbone_arg_batches = [
            (self.graphdef, graphstate_, graphother_, kv_pages_, metadata_)
            for graphstate_, graphother_, kv_pages_, metadata_ in input_batches
        ]
        return self._pipeline_runtime.dispatch_many(
            self._backbone_fn_decode,
            backbone_arg_batches,
            carry_input_output_map=carry_map,
            prepare_cache_key=(
                "backbone",
                int(num_tokens),
                self._kv_prepare_signature(kv_pages0, metadata0),
                id(self.graphdef),
                int(getattr(self, "_weight_generation", 0)),
            ),
            runtime_static_argnums=(0, 1, 2),
        )

    def last_pipeline_stats(self) -> dict[str, float | int]:
        """Per-step pipeline-dispatch counters for the runner perf log.

        Surfaced through ``ExecutionManager.execute`` and merged into the
        per-step metrics dict that :class:`eSurgeRunner` formats into the
        ``[perf]`` log line. Two reporting paths:

        * **Resident runtime present** - pulls
          :attr:`PipelineStageRuntime.last_stats` and reports
          ``pp_stage_launches``, ``pp_stage_dispatch_time``, and
          ``pp_queue_wait_time`` (the only counters worth tracking from
          the dispatcher side).
        * **Fallback to SpectraX dispatcher** - peeks at the sxjit
          function's private ``_mpmd_state`` and, if it has recorded a
          forward-only stage-launch count, returns just
          ``pp_stage_launches``; returns an empty dict when no PP work
          ran this step (e.g. SPMD path).

        Returns:
            Mapping from metric name to value, suitable for direct
            inclusion in the runner's per-step metrics dict.
        """
        if self._pipeline_runtime is None:
            if not self._uses_mpmd_mesh():
                return {}
            state = getattr(self._backbone_fn, "_mpmd_state", {})
            state_decode = getattr(self._backbone_fn_decode, "_mpmd_state", {})
            launches = int(state.get("forward_stage_launches", 0) or 0) + int(
                state_decode.get("forward_stage_launches", 0) or 0
            )
            if launches <= 0:
                return {}
            return {"pp_stage_launches": launches}
        stats = self._pipeline_runtime.last_stats
        result = {
            "pp_stage_launches": int(stats.stage_launches),
            "pp_stage_dispatch_time": float(stats.stage_dispatch_time),
            "pp_queue_wait_time": float(stats.queue_wait_time),
            "pp_prepare_time": float(stats.prepare_time),
            "pp_assemble_time": float(stats.assemble_time),
            "pp_submit_time": float(stats.submit_time),
        }
        for stage_idx, submit_ms in enumerate(stats.stage_submit_times_ms):
            result[f"pp_stage_{stage_idx}_submit_time"] = float(submit_ms) / 1000.0
        for stage_idx, assemble_ms in enumerate(stats.stage_assemble_times_ms):
            result[f"pp_stage_{stage_idx}_assemble_time"] = float(assemble_ms) / 1000.0
        for stage_idx, execute_ms in enumerate(stats.stage_execute_times_ms):
            result[f"pp_stage_{stage_idx}_execute_time"] = float(execute_ms) / 1000.0
        return result

    def compile_lm_head(
        self,
        *,
        padded_num_reqs: int,
        graphdef: tp.Any,
        graphstate: tp.Any,
        graphother: tp.Any,
        inputs: StepFunctionInputs,
        hidden_dim: int | None = None,
        dtype: tp.Any = None,
    ) -> None:
        """Compile the LM-head projection for one request-axis bucket.

        Mirrors :meth:`compile_backbone` but operates on a much smaller
        slice of work: a gather-then-matmul over the ``padded_num_reqs``
        sampled rows. Three branches are taken based on the compile mode:

        * **MPMD** - exports only the LM-head module, projects its state to
          the head stage, and caches a tiny stage-local ``jax.jit`` wrapper.
          That keeps the split PP projection true-stage-local while avoiding
          a second SpectraX schedule for a one-stage matmul.
        * **AOT** - lowers and compiles ``self._lm_head_fn`` with graphstate /
          graphother as normal dynamic inputs.
        * **JIT** - caches a closure around the warmed ``spx.jit`` callable.

        Stores the resulting callable in ``self._lm_head_cache`` keyed by
        ``(padded_num_reqs, "lm_head", mode)``. Idempotent.

        Args:
            padded_num_reqs: Request-axis bucket to compile for.
            graphdef: Updated graphdef pinned on ``self`` so wrappers see
                fresh weights after a hot-swap.
            graphstate, graphother: Trace templates / capture constants.
            inputs: Reserved for symmetry with :meth:`compile_backbone`;
                the LM head only consumes pre-gathered hidden states, so
                ``inputs`` is unused here.
            hidden_dim: Override for the input width of the dummy hidden
                states. ``None`` infers the selected vocabulary projection's
                input width, falling back to the model's text config.
            dtype: dtype of the dummy hidden states. ``None`` reads
                ``self.model.dtype``.
        """
        self.graphdef = graphdef
        mode = self._compile_mode()
        key = (int(padded_num_reqs), "lm_head", mode)
        if key in self._lm_head_cache:
            return

        graphstate_arg, graphother_arg = self._graph_call_args(graphstate, graphother)
        if hidden_dim is None:
            hidden_dim = self._lm_head_input_dim()
        if dtype is None:
            dtype = self.model.dtype
        # Input is pre-gathered: [padded_num_reqs, hidden_dim]
        dummy_hs = jnp.zeros((int(padded_num_reqs), int(hidden_dim)), dtype=dtype)

        if self._uses_mpmd_mesh():
            self.refresh_lm_head_state(graphdef=graphdef, graphstate=graphstate, graphother=graphother)
            if self._lm_head_graphdef is None or self._lm_head_state is None:
                raise ValueError("eSurge PP lm_head state was not initialized.")
            stage_mesh = self._lm_head_stage_mesh()
            hidden_sharding = self._lm_head_hidden_sharding(tuple(dummy_hs.shape))
            logits_sharding = self._lm_head_replicated_sharding()
            lm_head_state = self._lm_head_state
            lm_head_state_sharding = spx.extract_sharding_structure(
                lm_head_state,
                mesh=self.mesh,
                stage_mesh=stage_mesh,
            )

            jit_kwargs = {}
            if hidden_sharding is not None:
                jit_kwargs["in_shardings"] = (lm_head_state_sharding, hidden_sharding)
            if logits_sharding is not None:
                jit_kwargs["out_shardings"] = logits_sharding

            mesh_context = stage_mesh if stage_mesh is not None else self.model.mesh
            lm_head_graphdef = self._lm_head_graphdef
            uses_tied_projection = self._lm_head_uses_tied_projection and not getattr(
                self, "_lm_head_projection_is_complete", False
            )

            tied_precision = getattr(self, "_lm_head_tied_precision", None)

            @jax.jit(static_argnums=(2, 3), **jit_kwargs)
            def _stage_lm_head(head_state_, hs_, head_graphdef, postprocess):
                """Run the exported LM-head projection on its owning PP stage."""
                with mesh_context:
                    with jax.named_scope("easydel/esurge/pp_lm_head"):
                        return _project_stage_lm_head(
                            head_graphdef,
                            head_state_,
                            hs_,
                            uses_tied_projection=uses_tied_projection,
                            postprocess=postprocess,
                            tied_precision=tied_precision,
                            scope="easydel/esurge/pp_lm_head",
                        )

            if hidden_sharding is not None:
                dummy_hs = jax.device_put(dummy_hs, hidden_sharding)
            jax.block_until_ready(_stage_lm_head(lm_head_state, dummy_hs, lm_head_graphdef, self._lm_head_postprocess))

            def wrapped_lm_head(graphstate_, graphother_, hs_):
                """Stage-local MPMD LM-head wrapper using the live projected state."""
                del graphstate_, graphother_
                if self._lm_head_state is None:
                    raise ValueError("eSurge PP lm_head state was not initialized.")
                return _stage_lm_head(
                    self._lm_head_state,
                    self._place_lm_head_hidden(hs_),
                    self._lm_head_graphdef,
                    self._lm_head_postprocess,
                )

            self._cache_store(self._lm_head_cache, key, wrapped_lm_head)
            return

        if self.use_aot_forward:
            compiled = self._lm_head_fn.lower(  # pyright: ignore[reportFunctionMemberAccess]
                *(graphdef, graphstate_arg, graphother_arg, dummy_hs)
            ).compile()
            self._cache_store(self._lm_head_cache, key, compiled)
            return

        def wrapped_lm_head(graphstate_, graphother_, hs_):
            """SPMD JIT-mode LM-head wrapper that injects the live ``graphdef``."""
            return self._lm_head_fn(self.graphdef, graphstate_, graphother_, hs_)

        _ = wrapped_lm_head(graphstate_arg, graphother_arg, dummy_hs)
        self._cache_store(self._lm_head_cache, key, wrapped_lm_head)

    def _build_backbone_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
    ) -> tp.Callable[..., BackboneOutputs]:
        """Build the JIT-compiled backbone function (forward pass without lm_head).

        The backbone is compiled once per ``num_tokens`` bucket because its
        input shapes depend only on the token-budget and fixed ``max_num_reqs``
        arrays - *not* on ``padded_num_reqs``.

        Returns:
            JIT-decorated backbone function with signature:
            ``(graphdef, graphstate, graphother, kv_pages, metadata)``
            → ``BackboneOutputs``
        """
        max_num_reqs = int(self.max_num_reqs)
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), max_num_reqs)

        metadata_sharding = self._metadata_sharding_template()

        kv_pages_sharding = spx.extract_sharding_structure(kv_pages_template, mesh=self.mesh)

        hidden_out_sharding = self._empty_sharding
        if self._uses_mpmd_mesh():
            hidden_size = self._lm_head_input_dim()
            hidden_out_sharding = self._lm_head_hidden_sharding((1, hidden_size)) or hidden_out_sharding

        backbone_out_shardings = BackboneOutputs(
            kv_pages=spx.extract_sharding_structure(kv_pages_template, mesh=self.mesh),
            hidden_states=hidden_out_sharding,
        )

        # @erfanzar NOTE:
        #   The MPMD and SPMD JIT paths used to diverge here: SPMD declared
        #   ``in_shardings``/``out_shardings`` while MPMD passed neither.
        #   spectrax's ``sxjit`` *does* honor ``in_shardings`` (see the
        #   placement priority in ``runtime/mpmd/runtime.py``: explicit >
        #   already-on-correct-rank > auto-inferred > replicated), so
        #   omitting them on MPMD just left layout/sharding decisions to
        #   the auto-inference path, which is fine when leaves are already
        #   correctly placed but doesn't pin layouts the way SPMD does. We
        #   now share the same input/output sharding declarations across
        #   both paths; the only real difference is the ``mesh=`` arg
        #   (required by sxjit) and the ``donate_*`` flavor (sxjit rejects
        #   ``donate_argnames``, so we use ``donate_argnums`` everywhere).
        in_shardings = (
            spx.extract_sharding_structure(graphstate_template, mesh=self.mesh),
            spx.extract_sharding_structure(graphother_template, mesh=self.mesh),
            kv_pages_sharding,
            metadata_sharding,
        )
        common_jit_kwargs = {
            "static_argnums": (0,),
            "donate_argnums": (3,),
            "in_shardings": in_shardings,
            "out_shardings": backbone_out_shardings,
        }
        if self._uses_mpmd_mesh():
            jit_kwargs = {**common_jit_kwargs, "mesh": self.mesh}
            if self.mpmd_scheduler is not None:
                jit_kwargs["schedule"] = self.mpmd_scheduler
        else:
            jit_kwargs = dict(common_jit_kwargs)

        @spx.jit(**jit_kwargs)  # pyright: ignore[reportUntypedFunctionDecorator]
        def _backbone_step(
            graphdef,
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
        ) -> BackboneOutputs:
            """JIT/AOT backbone step (transformer forward without LM head).

            Binds ``graphdef`` to the captured ``graphstate``/``graphother``,
            constructs the per-step :class:`RaggedPagesMetadata` from the
            packed batch metadata, dispatches optional VLM and DeepStack
            external inputs, and runs the transformer forward with
            ``apply_lm_head=False``. Returns the squeezed last-layer hidden
            states paired with the updated KV pages - the LM head is compiled
            and run separately so it can be keyed by ``padded_num_reqs``.
            """
            with self.model.mesh:
                with jax.named_scope("easydel/esurge/backbone_step"):
                    model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))

                    with jax.named_scope("easydel/esurge/backbone_step/cache_metadata"):
                        cache_metadata = self._build_cache_metadata(metadata, num_reqs_max_model_len)

                    model_inputs, position_ids, external_inputs = self._prepare_model_call(
                        model, metadata, scope="easydel/esurge/backbone_step"
                    )

                    with jax.named_scope("easydel/esurge/backbone_step/model_forward"):
                        with set_inference_mode():
                            output = model(
                                **model_inputs,
                                position_ids=position_ids,
                                past_key_values=kv_pages,
                                cache_metadata=cache_metadata,
                                apply_lm_head=False,
                                **external_inputs,
                            )
                    with jax.named_scope("easydel/esurge/backbone_step/output"):
                        hs = self._flatten_model_hidden(output.last_hidden_state)
                        return BackboneOutputs(kv_pages=output.past_key_values, hidden_states=hs)

        return _backbone_step

    def _get_pipeline_model_step_fn(self, padded_num_reqs: int, *, graphdef: tp.Any) -> tp.Any:
        """Return or build the fused PP model-step function for one request bucket.

        Lazily constructs the SpectraX-compiled fused PP model-step function
        (backbone + sampled-row gather + LM head) and caches it keyed by the
        request bucket and the active compile mode / graphdef identity.

        Args:
            padded_num_reqs: Request-axis bucket size for which to build the
                fused step.
            graphdef: Current graph definition. Used as part of the cache key
                so weight hot-swaps that produce a fresh graphdef cause a
                rebuild rather than a stale executable hit.

        Returns:
            The fused PP model-step callable from :meth:`_build_pipeline_model_step_fn`.
        """
        key = (int(padded_num_reqs), f"{self._compile_mode()}:{id(graphdef)}")
        cached = self._pipeline_model_step_fn_cache.get(key)
        if cached is not None:
            return cached
        kv_pages_template, graphstate_template, graphother_template = self._pipeline_model_step_templates
        fn = self._build_pipeline_model_step_fn(
            kv_pages_template=kv_pages_template,
            graphstate_template=graphstate_template,
            graphother_template=graphother_template,
            padded_num_reqs=int(padded_num_reqs),
            graphdef=graphdef,
        )
        self._cache_store(self._pipeline_model_step_fn_cache, key, fn)
        return fn

    def _build_pipeline_model_step_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        padded_num_reqs: int,
        graphdef: tp.Any,
    ) -> tp.Callable[..., ModelStepOutputs]:
        """Build the fused MPMD PP model step.

        The function has the same model semantics as the SPMD fused step, but
        it is compiled with ``spx.jit(mesh=self.mesh)`` so SpectraX still splits
        transformer layers across physical PP stages. The sampled-row gather
        and LM-head projection are intentionally after the transformer forward,
        which places them in the final logical stage for untied LM-head models.
        """
        padded_num_reqs = int(padded_num_reqs)
        max_num_reqs = int(self.max_num_reqs)
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), max_num_reqs)

        metadata_sharding = self._metadata_sharding_template()

        kv_pages_sharding = self._resolve_sharding_structure(kv_pages_template)
        hidden_size = self._lm_head_input_dim()
        hidden_out_sharding = self._lm_head_hidden_sharding((max(1, max_num_reqs), hidden_size)) or self._empty_sharding
        logits_out_sharding = self._lm_head_replicated_sharding() or self._empty_sharding
        model_step_out_shardings = ModelStepOutputs(
            kv_pages=kv_pages_sharding,
            hidden_states=hidden_out_sharding,
            logits=logits_out_sharding,
        )

        jit_kwargs = {
            "donate_argnums": (2,),
            "mesh": self.mesh,
            "in_shardings": (
                self._resolve_sharding_structure(graphstate_template),
                self._resolve_sharding_structure(graphother_template),
                kv_pages_sharding,
                metadata_sharding,
            ),
            "out_shardings": model_step_out_shardings,
        }
        if self.mpmd_scheduler is not None:
            jit_kwargs["schedule"] = self.mpmd_scheduler

        @spx.jit(**jit_kwargs)  # pyright: ignore[reportUntypedFunctionDecorator]
        def _pipeline_model_step(
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
        ) -> ModelStepOutputs:
            """Fused PP backbone + final-stage LM-head step for one request bucket.

            Compiled with ``spx.jit(mesh=self.mesh)`` so SpectraX still partitions
            transformer layers across physical PP stages, but the sampled-row
            gather and LM-head projection follow the transformer forward in the
            final logical stage. Used only for untied LM-head models; tied
            projection models keep the split path because the embedding-stage
            weights would otherwise need to cross the PP boundary on every step.
            """
            with self.model.mesh:
                with jax.named_scope("easydel/esurge/pp_model_step"):
                    model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))

                    with jax.named_scope("easydel/esurge/pp_model_step/cache_metadata"):
                        cache_metadata = self._build_cache_metadata(metadata, num_reqs_max_model_len)

                    model_inputs, position_ids, external_inputs = self._prepare_model_call(
                        model, metadata, scope="easydel/esurge/pp_model_step"
                    )

                    with jax.named_scope("easydel/esurge/pp_model_step/model_forward"):
                        with set_inference_mode():
                            output = model(
                                **model_inputs,
                                position_ids=position_ids,
                                past_key_values=kv_pages,
                                cache_metadata=cache_metadata,
                                apply_lm_head=False,
                                **external_inputs,
                            )
                    with jax.named_scope("easydel/esurge/pp_model_step/gather_hidden"):
                        hidden_states = self._flatten_model_hidden(output.last_hidden_state)
                        gathered_hidden_states = hidden_states[metadata.logits_indices[:padded_num_reqs]]
                    with jax.named_scope("easydel/esurge/pp_model_step/lm_head"):
                        # Use compute_lm_logits (not raw apply_lm_head) so model-level
                        # final logit post-processing runs (e.g. gemma2 softcap,
                        # cohere logit_scale). No-op for families whose
                        # compute_lm_logits is identity over apply_lm_head.
                        logits = model.compute_lm_logits(gathered_hidden_states)
                    return ModelStepOutputs(
                        kv_pages=output.past_key_values,
                        hidden_states=gathered_hidden_states,
                        logits=logits,
                    )

        return _pipeline_model_step

    @staticmethod
    def _mesh_axis_product(jax_mesh: tp.Any, axis_spec: tp.Any) -> int:
        """Return the product of mesh axis sizes for a PartitionAxis entry."""
        if axis_spec is None:
            return 1
        names = axis_spec if isinstance(axis_spec, (tuple, list)) else (axis_spec,)
        prod = 1
        for name in names:
            if isinstance(name, str) and name in jax_mesh.shape:
                prod *= int(jax_mesh.shape[name])
        return prod

    def _prefer_replicated_residual(self) -> bool:
        """Whether dense TP or single-replica ET-MoE SPMD models should keep the residual stream replicated.

        For dense models under tensor parallelism (with sequence parallelism off), keeping
        ``decode_mode_specs(True)`` across prefill buckets avoids per-layer AllGather/ReduceScatter
        on the feature-sharded residual stream and lets ``fused_mlp_bf16`` engage on ``T >= 512``.
        Expert-tensor MoE models (``use_expert_tensor_mode=True``) also benefit when neither
        sequence nor data/FSDP parallelism shards activations across the batch/sequence axes.
        """
        if self._uses_mpmd_mesh():
            return False
        mesh = getattr(self, "mesh", None)
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        if jax_mesh is None or not hasattr(jax_mesh, "shape"):
            return False
        model = getattr(self, "model", None)
        cfg = getattr(model, "config", None)
        partition_axis = getattr(cfg, "partition_axis", None)
        if partition_axis is None:
            return False
        tp_size = self._mesh_axis_product(jax_mesh, getattr(partition_axis, "tensor_parallel_axis", None))
        if tp_size <= 1:
            return False
        sp_size = self._mesh_axis_product(jax_mesh, getattr(partition_axis, "sequence_axis", None))
        if sp_size > 1:
            return False
        text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
        if text_cfg is None:
            return False
        if bool(getattr(text_cfg, "use_expert_tensor_mode", False)):
            dp_size = self._mesh_axis_product(jax_mesh, getattr(partition_axis, "data_parallel_axis", None))
            fsdp_size = self._mesh_axis_product(jax_mesh, getattr(partition_axis, "fsdp_axis", None))
            return dp_size == 1 and fsdp_size == 1
        for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            val = getattr(text_cfg, attr, None)
            if isinstance(val, int) and val > 1:
                return False
        return True

    def _resolve_spmd_logits_sharding(self) -> tuple[NamedSharding, str | None]:
        """Return ``(logits_sharding, tp_vocab_axis)`` for SPMD model-step outputs.

        Keeping LM-head logits vocab-sharded over the resolved vocabulary axis
        eliminates the per-step ``[padded_num_reqs, vocab_size]`` AllGather
        across TP ranks when ``PartitionAxis`` shards ``VOCAB`` over a single
        mesh axis that divides the vocabulary cleanly.
        """
        if self._uses_mpmd_mesh():
            return self._empty_sharding, None
        mesh = getattr(self, "mesh", None)
        jax_mesh = getattr(mesh, "jax_mesh", mesh)
        if jax_mesh is None or not hasattr(jax_mesh, "shape"):
            return self._empty_sharding, None
        model = getattr(self, "model", None)
        if model is None:
            return self._empty_sharding, None
        try:
            vocab_size = int(resolve_serving_vocab_size(model))
        except Exception:
            return self._empty_sharding, None
        if vocab_size <= 0:
            return self._empty_sharding, None
        cfg = getattr(model, "config", None)
        resolver = getattr(cfg, "runtime_sharding_resolver", None)
        vocab_axis: tp.Any = None
        if resolver is not None:
            try:
                spec = resolver.resolve(
                    axes=[spx.common_types.VOCAB],
                    mode=spx.common_types.MODE_TRAIN,
                    shape=(vocab_size,),
                )
                vocab_axis = spec[0] if len(spec) > 0 else None
            except Exception:
                vocab_axis = None
        else:
            partition_axis = getattr(cfg, "partition_axis", None)
            if partition_axis is not None:
                vocab_axis = getattr(partition_axis, "vocab_axis", None)
        if isinstance(vocab_axis, (tuple, list)):
            vocab_axis = vocab_axis[0] if len(vocab_axis) == 1 else None
        if not isinstance(vocab_axis, str) or vocab_axis not in jax_mesh.shape:
            return self._empty_sharding, None
        tp_size = int(jax_mesh.shape[vocab_axis])
        if tp_size <= 1 or vocab_size % tp_size != 0:
            return self._empty_sharding, None
        return NamedSharding(jax_mesh, PartitionSpec(None, vocab_axis)), vocab_axis

    def _init_flat_kv_plan(self, kv_pages_template: tp.Any) -> None:
        """Analyze ``kv_pages_template`` for flat-KV dispatch and readonly sidecar elision."""
        self._flat_kv_args = False
        self._kv_pages_treedef = None
        self._kv_active_indices = ()
        self._kv_readonly_indices = ()
        self._kv_readonly_shardings = ()
        self._kv_all_leaf_count = 0
        if not getattr(self, "_flat_state_args", False) or kv_pages_template is None:
            return
        if not isinstance(kv_pages_template, BaseCache):
            return
        try:
            kv_leaves, kv_treedef = jax.tree_util.tree_flatten(kv_pages_template)
            if not kv_leaves or not all(hasattr(leaf, "shape") and hasattr(leaf, "dtype") for leaf in kv_leaves):
                return
            active_indices, readonly_indices = _partition_kv_sidecar_leaves(kv_pages_template)
            kv_sharding_leaves = self._extract_kv_leaf_shardings(
                kv_pages_template,
                readonly_indices=readonly_indices,
            )
            if kv_sharding_leaves is None or len(kv_sharding_leaves) != len(kv_leaves):
                return
            self._flat_kv_args = True
            self._kv_pages_treedef = kv_treedef
            self._kv_all_leaf_count = len(kv_leaves)
            if readonly_indices:
                self._kv_active_indices = active_indices
                self._kv_readonly_indices = readonly_indices
                self._kv_readonly_shardings = tuple(kv_sharding_leaves[i] for i in readonly_indices)
                logger.info(
                    "eSurge flat-KV: %d->%d active donated leaves (%d readonly sidecars elided)",
                    len(kv_leaves),
                    len(active_indices),
                    len(readonly_indices),
                )
        except Exception:
            self._flat_kv_args = False
            self._kv_pages_treedef = None
            self._kv_active_indices = ()
            self._kv_readonly_indices = ()
            self._kv_readonly_shardings = ()
            self._kv_all_leaf_count = 0

    def split_flat_kv_leaves(self, all_leaves: tp.Sequence[tp.Any]) -> tuple[tuple[tp.Any, ...], tuple[tp.Any, ...]]:
        """Split flattened KV cache leaves into ``(active_leaves, readonly_leaves)``.

        Promotes any multi-device-incompatible ``SingleDeviceSharding`` readonly
        sidecar (such as ``RecurrentCacheView.seqlen_offset``) onto its target
        mesh sharding once so the compiled step never sees a device-set mismatch.
        """
        readonly_indices = getattr(self, "_kv_readonly_indices", ())
        if not readonly_indices:
            return tuple(all_leaves), ()
        active_indices = self._kv_active_indices
        readonly_shardings = getattr(self, "_kv_readonly_shardings", ())
        active = tuple(all_leaves[i] for i in active_indices)
        readonly: list[tp.Any] = []
        for idx, sh in zip(readonly_indices, readonly_shardings, strict=True):
            leaf = all_leaves[idx]
            if (
                sh is not None
                and isinstance(getattr(leaf, "sharding", None), SingleDeviceSharding)
                and not isinstance(sh, SingleDeviceSharding)
            ):
                if getattr(sh, "is_fully_addressable", True):
                    leaf = jax.device_put(leaf, sh)
                else:
                    leaf = jax.make_array_from_process_local_data(sh, np.asarray(leaf))
            readonly.append(leaf)
        return active, tuple(readonly)

    def merge_flat_kv_leaves(
        self,
        active_leaves: tp.Sequence[tp.Any],
        readonly_leaves: tp.Sequence[tp.Any],
    ) -> tuple[tp.Any, ...]:
        """Reassemble the full flattened KV leaf tuple from ``(active_leaves, readonly_leaves)``."""
        readonly_indices = getattr(self, "_kv_readonly_indices", ())
        if not readonly_indices:
            return tuple(active_leaves)
        active_indices = self._kv_active_indices
        merged: list[tp.Any] = [None] * (len(active_indices) + len(readonly_indices))
        for idx, leaf in zip(active_indices, active_leaves, strict=True):
            merged[idx] = leaf
        for idx, leaf in zip(readonly_indices, readonly_leaves, strict=True):
            merged[idx] = leaf
        return tuple(merged)

    def _extract_kv_leaf_shardings(
        self,
        kv_pages_template: tp.Any,
        *,
        readonly_indices: tuple[int, ...] = (),
    ) -> tuple[tp.Any, ...] | None:
        """Extract one concrete sharding entry per flattened leaf of ``kv_pages_template``.

        Preserves every sanitized ``NamedSharding`` produced by
        ``spx.extract_sharding_structure`` via ``treedef.flatten_up_to``,
        falling back per-leaf (not wholesale) when a leaf mapped to ``None``
        (e.g. ``SingleDeviceSharding`` on ``RecurrentCacheView.seqlen_offset``).
        On multi-device meshes, readonly sidecar leaves carrying
        ``SingleDeviceSharding`` are promoted to ``self._empty_sharding``.
        """
        leaves, treedef = jax.tree_util.tree_flatten(kv_pages_template)
        if not leaves:
            return None
        sharding_tree = spx.extract_sharding_structure(kv_pages_template, mesh=self.mesh)
        per_leaf: list[tp.Any] | None = None
        try:
            per_leaf = list(treedef.flatten_up_to(sharding_tree))
        except Exception:
            extracted = jax.tree_util.tree_leaves(sharding_tree)
            if len(extracted) == len(leaves):
                return tuple(extracted)
            per_leaf = [None] * len(leaves)

        empty_sh = getattr(self, "_empty_sharding", None)
        is_multi_device = (
            isinstance(empty_sh, NamedSharding) and int(getattr(getattr(empty_sh, "mesh", None), "size", 1) or 1) > 1
        )
        ro_set = frozenset(readonly_indices)
        resolved: list[tp.Any] = []
        for idx, (leaf, extracted_sh) in enumerate(zip(leaves, per_leaf, strict=True)):
            if extracted_sh is not None:
                resolved.append(extracted_sh)
                continue
            leaf_sh = getattr(leaf, "sharding", None)
            if leaf_sh is None:
                return None
            if isinstance(leaf_sh, SingleDeviceSharding) and is_multi_device:
                if idx in ro_set:
                    resolved.append(empty_sh)
                else:
                    return None
            else:
                resolved.append(leaf_sh)
        return tuple(resolved)

    def _build_model_step_fn(
        self,
        *,
        kv_pages_template: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
        auto_graph_layouts: bool = False,
    ) -> tp.Callable[..., ModelStepOutputs] | None:
        """Build the fused SPMD model step.

        ``auto_graph_layouts=True`` builds the variant whose graph arguments carry ``Layout.AUTO`` (used once, by
        :meth:`_adopt_decode_graph_layouts`); it returns ``None`` when the graph shardings cannot be resolved.

        This is the same transformer forward as :meth:`_build_backbone_fn`,
        but it also gathers the sampled rows and applies the LM head inside the
        compiled executable. Keeping those operations in one SPMD executable
        avoids the per-token dispatch/materialization overhead that the split
        PP path must pay for stage-local LM-head placement.
        """
        max_num_reqs = int(self.max_num_reqs)
        num_reqs_max_model_len = min(int(self.metadata.get_max_num_seqs()), max_num_reqs)

        metadata_sharding = self._metadata_sharding_template()

        kv_pages_sharding = spx.extract_sharding_structure(kv_pages_template, mesh=self.mesh)
        kv_readonly_indices = (
            getattr(self, "_kv_readonly_indices", ())
            if getattr(self, "_flat_kv_args", False) and getattr(self, "_kv_pages_treedef", None) is not None
            else ()
        )
        kv_active_indices = getattr(self, "_kv_active_indices", ()) if kv_readonly_indices else ()
        kv_leaf_shardings = (
            self._extract_kv_leaf_shardings(kv_pages_template, readonly_indices=kv_readonly_indices)
            if getattr(self, "_flat_kv_args", False) and getattr(self, "_kv_pages_treedef", None) is not None
            else None
        )
        logits_out_sharding, tp_vocab_axis = self._resolve_spmd_logits_sharding()
        flat_kv_args = bool(kv_leaf_shardings is not None)
        kv_pages_treedef = getattr(self, "_kv_pages_treedef", None) if flat_kv_args else None
        if not flat_kv_args:
            kv_readonly_indices = ()
            kv_active_indices = ()

        gs_sharding_in = (
            self._graph_arg_sharding(graphstate_template, packer=self._graphstate_packer)
            if graphstate_template is not None
            else getattr(self, "_cached_gs_in_sharding", None)
        )
        go_sharding_in = (
            self._graph_arg_sharding(graphother_template, packer=self._graphother_packer)
            if graphother_template is not None
            else getattr(self, "_cached_go_in_sharding", None)
        )

        if flat_kv_args and kv_readonly_indices:
            active_kv_shardings = tuple(kv_leaf_shardings[i] for i in kv_active_indices)
            readonly_kv_shardings = tuple(kv_leaf_shardings[i] for i in kv_readonly_indices)
            model_step_out_shardings: tp.Any = (
                active_kv_shardings,
                self._empty_sharding,
                logits_out_sharding,
                self._empty_sharding,
            )
            jit_kwargs = {
                "static_argnums": (0, 6),
                "donate_argnums": (3,),
                "in_shardings": (
                    gs_sharding_in,
                    go_sharding_in,
                    active_kv_shardings,
                    readonly_kv_shardings,
                    metadata_sharding,
                ),
                "out_shardings": model_step_out_shardings,
            }
        else:
            if flat_kv_args:
                kv_pages_in_sharding = kv_leaf_shardings
                model_step_out_shardings = (
                    kv_pages_in_sharding,
                    self._empty_sharding,
                    logits_out_sharding,
                    self._empty_sharding,
                )
            else:
                kv_pages_in_sharding = kv_pages_sharding
                model_step_out_shardings = ModelStepOutputs(
                    kv_pages=kv_pages_sharding,
                    hidden_states=self._empty_sharding,
                    logits=logits_out_sharding,
                    greedy_tokens=self._empty_sharding,
                )
            jit_kwargs = {
                "static_argnums": (0, 5),
                "donate_argnums": (3,),
                "in_shardings": (
                    gs_sharding_in,
                    go_sharding_in,
                    kv_pages_in_sharding,
                    metadata_sharding,
                ),
                "out_shardings": model_step_out_shardings,
            }
        if auto_graph_layouts:
            gs_sharding, go_sharding, *other_shardings = jit_kwargs["in_shardings"]
            if not isinstance(gs_sharding, tuple) or not isinstance(go_sharding, tuple):
                return None
            jit_kwargs["in_shardings"] = (
                tuple(Format(Layout.AUTO, s) for s in gs_sharding),
                tuple(Format(Layout.AUTO, s) for s in go_sharding),
                *other_shardings,
            )
        flat_state_args = bool(self._flat_state_args)
        graphstate_treedef = self._graphstate_treedef
        graphother_treedef = self._graphother_treedef
        graphstate_packer = self._graphstate_packer
        graphother_packer = self._graphother_packer

        def _run_model_step_body(
            graphdef,
            graphstate,
            graphother,
            kv_pages_obj,
            metadata: BatchMetadata,
            padded_num_reqs: int,
        ):
            with self.model.mesh:
                with jax.named_scope("easydel/esurge/spmd_model_step"):
                    if flat_state_args:
                        if graphstate_packer is not None:
                            graphstate = graphstate_packer.unpack(graphstate)
                        if graphother_packer is not None:
                            graphother = graphother_packer.unpack(graphother)
                        graphstate = jax.tree_util.tree_unflatten(graphstate_treedef, graphstate)
                        graphother = jax.tree_util.tree_unflatten(graphother_treedef, graphother)
                    model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))

                    with jax.named_scope("easydel/esurge/spmd_model_step/cache_metadata"):
                        cache_metadata = self._build_cache_metadata(metadata, num_reqs_max_model_len)

                    model_inputs, position_ids, external_inputs = self._prepare_model_call(
                        model, metadata, scope="easydel/esurge/spmd_model_step"
                    )

                    main_hidden_enabled = bool(self.main_hidden_enabled)
                    if main_hidden_enabled:
                        external_inputs["output_dspark_hidden"] = True
                    with jax.named_scope("easydel/esurge/spmd_model_step/model_forward"):
                        with set_inference_mode():
                            output = model(
                                **model_inputs,
                                position_ids=position_ids,
                                past_key_values=kv_pages_obj,
                                cache_metadata=cache_metadata,
                                apply_lm_head=False,
                                **external_inputs,
                            )
                    with jax.named_scope("easydel/esurge/spmd_model_step/gather_hidden"):
                        hidden_states = self._flatten_model_hidden(output.last_hidden_state)
                        last_hidden_size = int(hidden_states.shape[-1])
                        if main_hidden_enabled:
                            hidden_states = jnp.concatenate(
                                [
                                    hidden_states,
                                    self._flatten_model_hidden(output.main_hidden).astype(hidden_states.dtype),
                                ],
                                axis=-1,
                            )
                        return_full_hidden = (
                            self.full_hidden_state_max_tokens > 0
                            and int(hidden_states.shape[0]) <= self.full_hidden_state_max_tokens
                        )
                        need_hidden_out = bool(getattr(self, "return_hidden_states", True) or return_full_hidden)
                        project_tokens_directly = int(hidden_states.shape[0]) < int(padded_num_reqs)
                        need_gathered_hidden = (not project_tokens_directly) or (
                            need_hidden_out and not return_full_hidden
                        )
                        gathered_hidden_states = (
                            hidden_states[metadata.logits_indices[:padded_num_reqs]] if need_gathered_hidden else None
                        )
                    with jax.named_scope("easydel/esurge/spmd_model_step/lm_head"):
                        # When the token bucket is smaller than the padded request
                        # window (e.g. T=16..128 decode buckets with max_num_seqs=256),
                        # projecting the unique token rows directly avoids duplicating
                        # hidden states 2x-16x through the vocab GEMM, final softcap,
                        # and argmax. ``greedy_tokens`` is gathered back to model-row
                        # order immediately (256 int32s), while ``logits`` stays
                        # token-indexed [num_tokens, V] for downstream consumers.
                        lm_head_inputs = (
                            hidden_states[..., :last_hidden_size]
                            if project_tokens_directly
                            else gathered_hidden_states[..., :last_hidden_size]
                        )
                        # Use compute_lm_logits (not raw apply_lm_head) so model-level
                        # final logit post-processing runs (e.g. gemma2/4 softcap,
                        # cohere logit_scale). No-op for families whose
                        # compute_lm_logits is identity over apply_lm_head.
                        logits = model.compute_lm_logits(lm_head_inputs)
                    with jax.named_scope("easydel/esurge/spmd_model_step/greedy_argmax"):
                        jax_mesh = getattr(self.mesh, "jax_mesh", self.mesh)
                        can_local_argmax = (
                            tp_vocab_axis is not None
                            and jax_mesh is not None
                            and tp_vocab_axis in jax_mesh.shape
                            and int(logits.shape[-1]) % int(jax_mesh.shape[tp_vocab_axis]) == 0
                        )
                        if can_local_argmax:

                            def _local_vocab_argmax(local_logits: jax.Array) -> jax.Array:
                                local_v = int(local_logits.shape[-1])
                                local_idx = jnp.argmax(local_logits, axis=-1).astype(jnp.int32)
                                local_max = jnp.take_along_axis(local_logits, local_idx[:, None], axis=-1)[:, 0].astype(
                                    jnp.float32
                                )
                                global_idx = local_idx + jax.lax.axis_index(tp_vocab_axis).astype(jnp.int32) * local_v
                                packed = jnp.stack(
                                    [
                                        jax.lax.bitcast_convert_type(local_max, jnp.uint32),
                                        global_idx.astype(jnp.uint32),
                                    ],
                                    axis=1,
                                )
                                all_packed = jax.lax.all_gather(packed, tp_vocab_axis, axis=1, tiled=True)
                                all_max = jax.lax.bitcast_convert_type(all_packed[:, 0::2], jnp.float32)
                                all_idx = all_packed[:, 1::2].astype(jnp.int32)
                                best_shard = jnp.argmax(all_max, axis=1)
                                return jnp.take_along_axis(all_idx, best_shard[:, None], axis=1)[:, 0]

                            greedy_rows = jax.shard_map(
                                _local_vocab_argmax,
                                mesh=jax_mesh,
                                in_specs=PartitionSpec(None, tp_vocab_axis),
                                out_specs=PartitionSpec(),
                                check_vma=False,
                            )(logits)
                        else:
                            greedy_rows = jnp.argmax(logits, axis=-1).astype(jnp.int32)
                        if project_tokens_directly:
                            greedy_rows = greedy_rows[metadata.logits_indices[:padded_num_reqs]]
                        if int(padded_num_reqs) < max_num_reqs:
                            greedy_tokens = jnp.pad(
                                greedy_rows,
                                ((0, max_num_reqs - int(padded_num_reqs)),),
                                constant_values=jnp.int32(-1),
                            )
                        else:
                            greedy_tokens = greedy_rows[:max_num_reqs]
                    if return_full_hidden:
                        returned_hidden_states = hidden_states
                    elif need_hidden_out:
                        returned_hidden_states = gathered_hidden_states
                    else:
                        returned_hidden_states = jnp.zeros((1, 1), dtype=hidden_states.dtype)
                    return output.past_key_values, returned_hidden_states, logits, greedy_tokens

        if flat_kv_args and kv_readonly_indices:
            total_kv_leaves = len(kv_active_indices) + len(kv_readonly_indices)

            @jax.jit(**jit_kwargs)
            def _model_step_ro(
                graphdef,
                graphstate,
                graphother,
                active_kv_leaves,
                readonly_kv_leaves,
                metadata: BatchMetadata,
                padded_num_reqs: int,
            ):
                """Fused SPMD model step with readonly KV sidecar leaves split from donated args."""
                merged_in: list[tp.Any] = [None] * total_kv_leaves
                for idx, leaf in zip(kv_active_indices, active_kv_leaves, strict=True):
                    merged_in[idx] = leaf
                for idx, leaf in zip(kv_readonly_indices, readonly_kv_leaves, strict=True):
                    merged_in[idx] = leaf
                kv_pages_obj = jax.tree_util.tree_unflatten(kv_pages_treedef, merged_in)
                out_kv, returned_hidden_states, logits, greedy_tokens = _run_model_step_body(
                    graphdef, graphstate, graphother, kv_pages_obj, metadata, padded_num_reqs
                )
                out_kv_leaves, out_kv_treedef = jax.tree_util.tree_flatten(out_kv)
                if out_kv_treedef != kv_pages_treedef:
                    raise ValueError(
                        "Model step returned a past_key_values PyTree structure different from its "
                        "input kv_pages template."
                    )
                for ro_idx, ro_in_leaf in zip(kv_readonly_indices, readonly_kv_leaves, strict=True):
                    if out_kv_leaves[ro_idx] is not ro_in_leaf:
                        raise _ReadonlyKvMutatedError(
                            f"KV sidecar leaf at index {ro_idx} was mutated during model forward."
                        )
                return (
                    tuple(out_kv_leaves[i] for i in kv_active_indices),
                    returned_hidden_states,
                    logits,
                    greedy_tokens,
                )

            return _model_step_ro

        @jax.jit(**jit_kwargs)
        def _model_step(
            graphdef,
            graphstate,
            graphother,
            kv_pages: HybridCache | RaggedPagesCache | UnifiedAttentionCache,
            metadata: BatchMetadata,
            padded_num_reqs: int,
        ) -> ModelStepOutputs:
            """Fused SPMD backbone + LM-head step compiled per token/request bucket.

            The same transformer forward as :func:`_backbone_step`, but instead
            of returning the raw hidden states it gathers the per-request last-
            token rows via ``metadata.logits_indices[:padded_num_reqs]`` and
            applies the LM head inline. Keeping the gather and projection in
            one SPMD executable removes the per-token dispatch / host
            materialization that a split path would incur.
            """
            kv_pages_obj = jax.tree_util.tree_unflatten(kv_pages_treedef, kv_pages) if flat_kv_args else kv_pages
            out_kv, returned_hidden_states, logits, greedy_tokens = _run_model_step_body(
                graphdef, graphstate, graphother, kv_pages_obj, metadata, padded_num_reqs
            )
            if flat_kv_args:
                out_kv_leaves, out_kv_treedef = jax.tree_util.tree_flatten(out_kv)
                if out_kv_treedef != kv_pages_treedef:
                    raise ValueError(
                        "Model step returned a past_key_values PyTree structure different from its "
                        "input kv_pages template."
                    )
                return (
                    tuple(out_kv_leaves),
                    returned_hidden_states,
                    logits,
                    greedy_tokens,
                )
            return ModelStepOutputs(
                kv_pages=out_kv,
                hidden_states=returned_hidden_states,
                logits=logits,
                greedy_tokens=greedy_tokens,
            )

        return _model_step

    def _build_lm_head_fn(
        self,
        *,
        graphstate_template: tp.Any,
        graphother_template: tp.Any,
    ) -> tp.Callable[..., jax.Array]:
        """Build the JIT-compiled lm_head function.

        The lm_head gathers hidden states by ``logits_indices`` and projects
        to vocab logits.  It is compiled per ``padded_num_reqs`` (cheap -
        just a gather + matmul) while the backbone is compiled per
        ``num_tokens`` (expensive - full transformer).

        Returns:
            JIT-decorated lm_head function with signature:
            ``(graphdef, graphstate, graphother, gathered_hidden_states)``
            → ``logits [padded_num_reqs, vocab_size]``

        Note:
            The gather ``hidden_states[logits_indices]`` is done *outside*
            this function (in the ``_combined`` wrapper) so that the compiled
            lm_head only sees ``[padded_num_reqs, hidden_dim]`` input -
            independent of ``num_tokens``.
        """

        hidden_in_sharding = None if self._uses_mpmd_mesh() else self._empty_sharding
        out_sharding = None if self._uses_mpmd_mesh() else self._empty_sharding

        flat_state_args = bool(self._flat_state_args)
        graphstate_treedef = self._graphstate_treedef
        graphother_treedef = self._graphother_treedef
        graphstate_packer = self._graphstate_packer
        graphother_packer = self._graphother_packer

        @spx.jit(  # pyright: ignore[reportUntypedFunctionDecorator]
            static_argnums=(0,),
            in_shardings=(
                self._graph_arg_sharding(graphstate_template, packer=self._graphstate_packer),
                self._graph_arg_sharding(graphother_template, packer=self._graphother_packer),
                hidden_in_sharding,
            ),
            out_shardings=out_sharding,
        )
        def _lm_head_step(
            graphdef,
            graphstate,
            graphother,
            gathered_hidden_states: jax.Array,
        ) -> jax.Array:
            """JIT/AOT LM-head step over already-gathered ``[padded_num_reqs, hidden]`` rows.

            Operates on the per-request last-token hidden states the runner
            (or the upstream backbone wrapper) has already gathered, so the
            compiled executable is keyed only by the request-axis bucket.
            Binds ``graphdef`` / ``graphstate`` / ``graphother`` to materialize
            the model module and delegates to :meth:`compute_lm_logits` so any
            model-level final logit post-processing (e.g. Gemma-2 soft-capping,
            Cohere ``logit_scale``) is applied on top of the raw projection.
            """
            with self.model.mesh:
                # spx.bind only runs at trace/compile time (inside @spx.jit),
                # not at inference runtime; XLA sees through it.
                with jax.named_scope("easydel/esurge/lm_head_step"):
                    if flat_state_args:
                        if graphstate_packer is not None:
                            graphstate = graphstate_packer.unpack(graphstate)
                        if graphother_packer is not None:
                            graphother = graphother_packer.unpack(graphother)
                        graphstate = jax.tree_util.tree_unflatten(graphstate_treedef, graphstate)
                        graphother = jax.tree_util.tree_unflatten(graphother_treedef, graphother)
                    model: "EasyDeLBaseModule" = spx.bind(graphdef, graphstate.merge(graphother, copy=False))
                    with jax.named_scope("easydel/esurge/lm_head_step/project"):
                        # Use compute_lm_logits (not raw apply_lm_head) so model-level
                        # final logit post-processing runs (e.g. gemma2 softcap,
                        # cohere logit_scale). No-op for families whose
                        # compute_lm_logits is identity over apply_lm_head.
                        return model.compute_lm_logits(gathered_hidden_states)

        return _lm_head_step
