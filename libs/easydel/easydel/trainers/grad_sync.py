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

"""No-sync gradient accumulation (ZeRO-1, ZeRO-2, and EP-once) helpers.

Under standard FSDP gradient accumulation (``gradient_sync_mode="per_microbatch"``),
GSPMD AllGathers full weights and ReduceScatters gradients on **every** microbatch
(``2 * K`` AllGathers + ``K`` ReduceScatters for ``K`` accumulation steps). On
high-HBM accelerators such as 8x B300 (251.6 GB/GPU) this leaves substantial HBM
unused while paying hundreds of milliseconds per microbatch in NCCL volume.

This module implements three mathematically exact synchronization schedules that
share one unified planning and reduction path across ``minibatch_call``,
``ExecutionAccumulation``, and benchmark harnesses:

* ``"zero1"``: AllGather FSDP-sharded weights **once** per optimizer step, run all
  ``K`` microbatches inside ``jax.shard_map`` over the DP/FSDP axes with **zero**
  collectives in the microbatch body, accumulate per-rank gradients locally in
  rank-indexed ``(sync_size, *leaf.shape)`` buffers (1 copy/GPU, no spurious
  AllReduce on Auto meshes), and ReduceScatter / AllReduce **once** at step end.
* ``"zero2"``: AllGather FSDP-sharded weights **once** per optimizer step while
  keeping gradient accumulators FSDP-sharded (``1/N`` size) and streaming each
  parameter's ``psum_scatter`` / ``psum`` immediately during backward via a
  zero-overhead ``custom_vjp`` hook, eliminating all per-microbatch weight
  AllGathers and ``O(total_params)`` unreduced-gradient peak HBM blowup while
  overlapping ReduceScatter with backward compute.
* ``"ep_once"``: Under ``EP > 1`` with ``moe_ep_carries_batch=True``, keep expert
  weights ``P("ep", ...)`` and MoE ``all_to_all`` inside each microbatch while
  deferring the replicated dense-parameter AllReduce to **once** per optimizer
  step (expert gradients already receive the global sum via reverse ``all_to_all``).
"""

from __future__ import annotations

import contextlib
import functools
import math
import typing as tp
from contextvars import ContextVar
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from easydel.infra.sharding import active_dp_spmd_axis
from easydel.infra.utils import active_remat_module_rebinder

__all__ = (
    "VALID_GRADIENT_SYNC_MODES",
    "GradSyncPlan",
    "active_gradient_sync_mode",
    "all_gather_param_leaf_in_shard_map",
    "build_ep_zero1_opt_pspecs",
    "gather_param_leaf_in_shard_map",
    "gather_param_tree_in_shard_map",
    "get_active_gradient_sync_mode",
    "get_active_gradient_sync_param_shardings",
    "make_local_grad_zeros",
    "reduce_grad_leaf_in_shard_map",
    "reduce_grad_tree_in_shard_map",
    "resolve_grad_sync_plan",
    "slice_param_leaf_in_shard_map",
    "slice_param_tree_in_shard_map",
    "unwrap_value_and_grad_loss_fn",
    "value_and_grad_zero2_streaming",
    "wrap_zero2_streaming_params",
)

VALID_GRADIENT_SYNC_MODES: tp.Final[tuple[str, ...]] = (
    "per_microbatch",
    "zero1",
    "zero2",
    "ep_once",
)

_ACTIVE_GRADIENT_SYNC_MODE: ContextVar[str] = ContextVar(
    "easydel_active_gradient_sync_mode",
    default="per_microbatch",
)
_ACTIVE_GRADIENT_SYNC_PARAM_SHARDINGS: ContextVar[tp.Any] = ContextVar(
    "easydel_active_gradient_sync_param_shardings",
    default=None,
)


def get_active_gradient_sync_mode() -> str:
    """Return the gradient synchronization mode bound in the current ContextVar scope."""
    return _ACTIVE_GRADIENT_SYNC_MODE.get()


def get_active_gradient_sync_param_shardings() -> tp.Any:
    """Return optional at-rest parameter shardings bound by ``compile_trainer_step``."""
    return _ACTIVE_GRADIENT_SYNC_PARAM_SHARDINGS.get()


@contextlib.contextmanager
def active_gradient_sync_mode(mode: str, *, param_shardings: tp.Any = None):
    """Bind ``mode`` (and optional at-rest ``param_shardings``) during step tracing."""
    if mode not in VALID_GRADIENT_SYNC_MODES:
        raise ValueError(f"`gradient_sync_mode` must be one of {VALID_GRADIENT_SYNC_MODES}, got {mode!r}.")
    tok_mode = _ACTIVE_GRADIENT_SYNC_MODE.set(mode)
    tok_sh = _ACTIVE_GRADIENT_SYNC_PARAM_SHARDINGS.set(param_shardings)
    try:
        yield mode
    finally:
        _ACTIVE_GRADIENT_SYNC_PARAM_SHARDINGS.reset(tok_sh)
        _ACTIVE_GRADIENT_SYNC_MODE.reset(tok_mode)


def _axis_entry_names(entry: tp.Any) -> tuple[str, ...]:
    """Flatten a PartitionSpec axis entry into physical axis names."""
    if entry is None:
        return ()
    if isinstance(entry, str):
        return (entry,)
    if isinstance(entry, (tuple, list)):
        out: list[str] = []
        for item in entry:
            out.extend(_axis_entry_names(item))
        return tuple(out)
    return ()


def _extract_pspec(sharding: tp.Any, ndim: int | None = None) -> PartitionSpec:
    """Extract a normalized :class:`PartitionSpec` from a ``NamedSharding`` or ``PartitionSpec``."""
    if isinstance(sharding, NamedSharding):
        spec = sharding.spec
    elif isinstance(sharding, PartitionSpec):
        spec = sharding
    elif hasattr(sharding, "sharding") and isinstance(sharding.sharding, NamedSharding):
        spec = sharding.sharding.spec
    else:
        spec = PartitionSpec()
    if ndim is not None:
        tup = tuple(spec)
        if len(tup) < ndim:
            tup = tup + (None,) * (ndim - len(tup))
        else:
            tup = tup[:ndim]
        return PartitionSpec(*tup)
    return spec


def _pspec_has_any_axis(spec: PartitionSpec, axes: set[str]) -> bool:
    """Return ``True`` if any entry in ``spec`` mentions an axis in ``axes``."""
    return any(ax in axes for entry in spec for ax in _axis_entry_names(entry))


@dataclass(frozen=True)
class GradSyncPlan:
    """Resolved mesh axes and sharding specs for no-sync gradient accumulation.

    Attributes:
        mode: Active sync mode (``"zero1"``, ``"zero2"``, or ``"ep_once"``).
        jax_mesh: Underlying :class:`jax.sharding.Mesh` for ``shard_map``.
        sync_axes: Tuple of active (>1) mesh axis names reduced at step end
            (e.g. ``("fsdp",)``, ``("dp", "fsdp")``, or ``("ep",)``).
        sync_size: Product of ``jax_mesh.shape[ax]`` over ``sync_axes``.
        batch_sync_axis: Single axis name or tuple of axis names matching
            ``sync_axes`` for batch-dimension ``PartitionSpec`` placement.
        param_pspecs: PyTree of original at-rest parameter ``PartitionSpec``s.
        full_param_pspecs: PyTree of parameter ``PartitionSpec``s active during
            microbatch forward/backward (replicated for ``zero1``/``zero2``,
            expert-sharded + dense-replicated for ``ep_once``).
        grad_acc_pspecs: PyTree of gradient accumulator ``PartitionSpec``s.
            Leaves requiring deferred local accumulation prepend
            ``batch_sync_axis`` on leading axis 0 so each device owns a
            distinct local buffer on Auto meshes without implicit AllReduce.
        grad_acc_needs_leading_axis: PyTree of booleans matching ``param_pspecs``
            indicating whether the corresponding accumulator leaf carries the
            leading ``sync_size`` rank-indexed axis.
    """

    mode: str
    jax_mesh: Mesh
    sync_axes: tuple[str, ...]
    sync_size: int
    batch_sync_axis: str | tuple[str, ...]
    param_pspecs: tp.Any
    full_param_pspecs: tp.Any
    grad_acc_pspecs: tp.Any
    grad_acc_needs_leading_axis: tp.Any

    def named_sharding_tree(self, pspec_tree: tp.Any) -> tp.Any:
        """Bind a ``PartitionSpec`` pytree onto ``self.jax_mesh`` as ``NamedSharding``s."""
        return jax.tree_util.tree_map(lambda p: NamedSharding(self.jax_mesh, p), pspec_tree)


def resolve_grad_sync_plan(
    mode: str,
    mesh: tp.Any,
    param_shardings: tp.Any,
    *,
    param_shapes: tp.Any = None,
) -> GradSyncPlan | None:
    """Build a :class:`GradSyncPlan` for ``mode`` on ``mesh``, or ``None`` if ineligible.

    Returns ``None`` (caller falls back to standard ``per_microbatch`` sync) when:
    - ``mode == "per_microbatch"``,
    - an outer ``dp_spmd_vmap_scope`` is active (``active_dp_spmd_axis() is not None``),
    - ``mesh`` is single-device or an MPMD pipeline mesh (``pp > 1``),
    - ``mode == "zero1"`` and any non-DP/FSDP axis (``ep``, ``tp``, ``sp``) > 1,
    - ``mode == "zero2"`` and no active DP/FSDP axis > 1 exists, or
    - ``mode == "ep_once"`` and ``ep <= 1`` or any non-EP axis (``dp``, ``fsdp``,
      ``tp``, ``sp``) > 1.

    Args:
        mode: One of :data:`VALID_GRADIENT_SYNC_MODES`.
        mesh: Active JAX :class:`Mesh` or SpectraX ``SpxMesh``.
        param_shardings: PyTree of ``NamedSharding``, ``PartitionSpec``, or
            sharded ``jax.Array``s matching the model parameters.
        param_shapes: Optional PyTree of array/ShapeDtypeStruct leaves used to
            determine leaf ranks when ``param_shardings`` contains compact specs.

    Returns:
        :class:`GradSyncPlan` if eligible, otherwise ``None``.

    Raises:
        ValueError: If ``mode`` is not in :data:`VALID_GRADIENT_SYNC_MODES`.
    """
    if mode not in VALID_GRADIENT_SYNC_MODES:
        raise ValueError(f"`gradient_sync_mode` must be one of {VALID_GRADIENT_SYNC_MODES}, got {mode!r}.")
    if mode == "per_microbatch" or mesh is None or active_dp_spmd_axis() is not None:
        return None

    jax_mesh = getattr(mesh, "jax_mesh", mesh)
    if not isinstance(jax_mesh, Mesh) or int(jax_mesh.size) <= 1:
        return None
    mesh_shape = {str(k): int(v) for k, v in jax_mesh.shape.items()}
    if mesh_shape.get("pp", 1) > 1:
        return None

    if mode in ("zero1", "zero2"):
        disallowed = [nm for nm, sz in mesh_shape.items() if sz > 1 and nm not in ("dp", "fsdp")]
        if disallowed:
            return None
        sync_axes = tuple(nm for nm in ("dp", "fsdp") if mesh_shape.get(nm, 1) > 1)
    elif mode == "ep_once":
        disallowed = [nm for nm, sz in mesh_shape.items() if sz > 1 and nm != "ep"]
        if disallowed:
            return None
        sync_axes = ("ep",) if mesh_shape.get("ep", 1) > 1 else ()
    else:
        return None

    if not sync_axes:
        return None

    sync_size = math.prod(mesh_shape[ax] for ax in sync_axes)
    if sync_size <= 1:
        return None
    batch_sync_axis: str | tuple[str, ...] = sync_axes[0] if len(sync_axes) == 1 else sync_axes
    sync_set = set(sync_axes)

    if param_shapes is not None:
        param_pspecs = jax.tree_util.tree_map(
            lambda s, x: _extract_pspec(s, ndim=getattr(x, "ndim", None)),
            param_shardings,
            param_shapes,
        )
        ndims_tree = jax.tree_util.tree_map(lambda x: int(getattr(x, "ndim", 0)), param_shapes)
    else:
        param_pspecs = jax.tree_util.tree_map(
            lambda s: _extract_pspec(s, ndim=getattr(s, "ndim", None) if hasattr(s, "ndim") else None),
            param_shardings,
        )
        ndims_tree = jax.tree_util.tree_map(
            lambda s, p: int(getattr(s, "ndim", len(tuple(p)))),
            param_shardings,
            param_pspecs,
        )

    def _full_pspec(pspec: PartitionSpec) -> PartitionSpec:
        if mode in ("zero1", "zero2"):
            # Strip sync_axes (dp/fsdp) so full weights are gathered once before
            # the microbatch loop; preserve any non-sync axes (e.g. tp in zero2).
            cleaned = []
            for entry in pspec:
                names = tuple(ax for ax in _axis_entry_names(entry) if ax not in sync_set)
                if not names:
                    cleaned.append(None)
                elif len(names) == 1:
                    cleaned.append(names[0])
                else:
                    cleaned.append(names)
            return PartitionSpec(*cleaned) if any(c is not None for c in cleaned) else PartitionSpec()
        # ep_once: keep expert P("ep", ...) weights sharded and dense weights replicated.
        return pspec

    full_param_pspecs = jax.tree_util.tree_map(_full_pspec, param_pspecs)

    def _needs_leading(pspec: PartitionSpec) -> bool:
        if mode == "zero1":
            return True
        if mode == "ep_once":
            # Expert weights already sharded on "ep" receive global gradients
            # directly via reverse all_to_all; only replicated dense weights
            # need deferred per-rank local accumulation.
            return not _pspec_has_any_axis(pspec, sync_set)
        return False

    grad_acc_needs_leading_axis = jax.tree_util.tree_map(_needs_leading, param_pspecs)

    def _grad_acc_pspec(pspec: PartitionSpec, needs_lead: bool, ndim: int) -> PartitionSpec:
        if needs_lead:
            return PartitionSpec(batch_sync_axis, *((None,) * ndim))
        return pspec

    grad_acc_pspecs = jax.tree_util.tree_map(
        _grad_acc_pspec,
        param_pspecs,
        grad_acc_needs_leading_axis,
        ndims_tree,
    )

    return GradSyncPlan(
        mode=mode,
        jax_mesh=jax_mesh,
        sync_axes=sync_axes,
        sync_size=sync_size,
        batch_sync_axis=batch_sync_axis,
        param_pspecs=param_pspecs,
        full_param_pspecs=full_param_pspecs,
        grad_acc_pspecs=grad_acc_pspecs,
        grad_acc_needs_leading_axis=grad_acc_needs_leading_axis,
    )


def make_local_grad_zeros(
    params_shape_tree: tp.Any,
    plan: GradSyncPlan,
    *,
    dtype: jnp.dtype | None = None,
) -> tp.Any:
    """Allocate zero gradient accumulators matching ``plan.grad_acc_pspecs``."""

    def _zero(leaf, needs_lead: bool):
        shape = (plan.sync_size, *leaf.shape) if needs_lead else tuple(leaf.shape)
        if getattr(leaf, "dtype", None) == jax.dtypes.float0:
            return jax.lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), shape)
        dt = dtype if (dtype is not None and jnp.issubdtype(leaf.dtype, jnp.inexact)) else leaf.dtype
        return jnp.zeros(shape, dtype=dt)

    return jax.tree_util.tree_map(_zero, params_shape_tree, plan.grad_acc_needs_leading_axis)


def all_gather_param_leaf_in_shard_map(
    p_local: jax.Array,
    src_pspec: PartitionSpec,
    *,
    sync_axes: tuple[str, ...],
) -> jax.Array:
    """AllGather a parameter leaf sharded over ``sync_axes`` inside ``jax.shard_map``.

    Used by scan-mode ``minibatch_call`` so FSDP-sharded weights are gathered
    once at ``shard_map`` entry rather than on every microbatch iteration.
    """
    sync_set = set(sync_axes)
    out = p_local
    for dim, entry in enumerate(src_pspec):
        # Gather innermost axis first when a compound tuple shards one dim.
        matched = [ax for ax in _axis_entry_names(entry) if ax in sync_set]
        for ax in reversed(matched):
            out = jax.lax.all_gather(out, ax, axis=dim, tiled=True)
    return out


def reduce_grad_leaf_in_shard_map(
    g_acc_leaf: jax.Array,
    target_pspec: PartitionSpec,
    needs_reduce: bool,
    *,
    sync_axes: tuple[str, ...],
    divisor: jax.Array | float,
    target_dtype: jnp.dtype | None = None,
    squeeze_leading: bool = True,
) -> jax.Array:
    """Reduce one accumulated gradient leaf inside ``jax.shard_map`` and divide by ``divisor``.

    * For leaves with ``needs_reduce=True`` (all leaves in ``zero1``,
      replicated dense leaves in ``ep_once``): optionally squeezes leading
      rank-indexed axis 0 (when ``squeeze_leading=True``), applies
      ``psum_scatter`` along any axis in ``sync_axes`` that shards ``target_pspec``,
      and ``psum`` along all remaining ``sync_axes``.
    * For leaves with ``needs_reduce=False`` (expert leaves in ``ep_once``):
      no collective is emitted because reverse ``all_to_all`` already summed
      contributions across all ranks.
    """
    if getattr(g_acc_leaf, "dtype", None) == jax.dtypes.float0 or target_dtype == jax.dtypes.float0:
        shape = list(
            g_acc_leaf.shape[1:] if (needs_reduce and squeeze_leading and g_acc_leaf.ndim >= 1) else g_acc_leaf.shape
        )
        if needs_reduce:
            abstract_mesh = jax.sharding.get_abstract_mesh()
            for dim, entry in enumerate(target_pspec):
                if dim >= len(shape):
                    break
                for ax in _axis_entry_names(entry):
                    if ax in sync_axes:
                        ax_sz = int(abstract_mesh.shape.get(ax, 1)) if not abstract_mesh.empty else 1
                        if ax_sz > 1 and shape[dim] % ax_sz == 0:
                            shape[dim] //= ax_sz
        return jax.lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), tuple(shape))

    g = jnp.squeeze(g_acc_leaf, axis=0) if (needs_reduce and squeeze_leading) else g_acc_leaf
    if needs_reduce:
        axis_to_dim: dict[str, int] = {}
        for dim, entry in enumerate(target_pspec):
            for ax in _axis_entry_names(entry):
                if ax in sync_axes and ax not in axis_to_dim:
                    axis_to_dim[ax] = dim
        psum_axes = tuple(ax for ax in sync_axes if ax not in axis_to_dim)
        if psum_axes:
            g = jax.lax.psum(g, psum_axes if len(psum_axes) > 1 else psum_axes[0])
        for ax in sync_axes:
            if ax in axis_to_dim:
                g = jax.lax.psum_scatter(g, ax, scatter_dimension=axis_to_dim[ax], tiled=True)

    if isinstance(divisor, (int, float)) and float(divisor) == 1.0:
        out = g
    else:
        inv_div = jnp.asarray(1.0, dtype=jnp.float32) / jnp.asarray(divisor, dtype=jnp.float32)
        out = (g.astype(jnp.float32) * inv_div) if g.dtype != jnp.float32 else (g * inv_div)
    if target_dtype is not None and out.dtype != target_dtype:
        out = out.astype(target_dtype)
    elif target_dtype is None and out.dtype != g.dtype:
        out = out.astype(g.dtype)
    return out


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _stream_zero2_param_leaf(
    p_anchor: jax.Array,
    p_full: jax.Array,
    pre_scale: jax.Array,
    target_pspec: PartitionSpec,
    sync_axes: tuple[str, ...],
    divisor: float,
    has_pre_scale: bool,
    target_dtype: jnp.dtype,
) -> jax.Array:
    """Identity on ``p_full`` in fwd; immediately streams ``psum_scatter``/``psum`` in bwd.

    Differentiating with respect to ``p_anchor`` (which carries the FSDP-sharded
    shape and accumulator dtype, e.g. ``g_acc`` or ``p_local``) allows each
    layer's unreduced parameter gradient ``ct_full`` to be reduce-scattered to
    its ``1/N`` sharded form and freed as soon as that layer's backward finishes,
    eliminating the ``O(total_params)`` unreduced-gradient peak HBM blowup while
    keeping ``all_gather == 0`` inside the microbatch body.
    """
    del p_anchor, pre_scale, target_pspec, sync_axes, divisor, has_pre_scale, target_dtype
    return p_full


def _stream_zero2_param_leaf_fwd(
    p_anchor: jax.Array,
    p_full: jax.Array,
    pre_scale: jax.Array,
    target_pspec: PartitionSpec,
    sync_axes: tuple[str, ...],
    divisor: float,
    has_pre_scale: bool,
    target_dtype: jnp.dtype,
):
    del p_anchor, target_pspec, sync_axes, divisor, target_dtype
    return p_full, ((pre_scale,) if has_pre_scale else ())


def _stream_zero2_param_leaf_bwd(
    target_pspec: PartitionSpec,
    sync_axes: tuple[str, ...],
    divisor: float,
    has_pre_scale: bool,
    target_dtype: jnp.dtype,
    res: tuple[jax.Array, ...],
    ct_full: jax.Array,
):
    if getattr(ct_full, "dtype", None) == jax.dtypes.float0:
        ct_sharded = reduce_grad_leaf_in_shard_map(
            ct_full,
            target_pspec,
            True,
            sync_axes=sync_axes,
            divisor=divisor,
            target_dtype=jax.dtypes.float0,
            squeeze_leading=False,
        )
        return (ct_sharded, None, None)
    if has_pre_scale:
        (pre_scale,) = res
        ct_in = jnp.where(
            pre_scale > 0,
            ct_full.astype(jnp.float32) * pre_scale,
            jnp.zeros_like(ct_full, jnp.float32),
        )
    else:
        ct_in = ct_full
    ct_sharded = reduce_grad_leaf_in_shard_map(
        ct_in,
        target_pspec,
        True,
        sync_axes=sync_axes,
        divisor=divisor,
        target_dtype=target_dtype,
        squeeze_leading=False,
    )
    return (ct_sharded, None, None)


_stream_zero2_param_leaf.defvjp(_stream_zero2_param_leaf_fwd, _stream_zero2_param_leaf_bwd)


@dataclass(frozen=True)
class _Zero2LeafBinding:
    """Metadata mapping an upfront fallback ZeRO-2 leaf back to its anchor and full shard."""

    anchor: jax.Array
    full: jax.Array
    pspec: PartitionSpec
    is_sharded: bool
    target_dtype: jnp.dtype


def _barrier_pair(tree_a: tp.Any, tree_b: tp.Any) -> tuple[tp.Any, tp.Any]:
    """Tie ``tree_a`` and ``tree_b`` through one ``jax.lax.optimization_barrier``.

    Creates an explicit HLO dataflow dependency between ``tree_b`` (completed
    layer ``L`` ``reduce_scatter`` shards) and ``tree_a`` (the activation
    cotangent entering layer ``L - 1``'s backward) so XLA GPU's
    ``LatencyHidingScheduler`` and ``ReduceScatterCombiner`` cannot sink layer
    ``L``'s weight reductions past layer ``L - 1``'s backward or pile up
    multiple layers of unreduced gradients simultaneously.
    """
    leaves_a, td_a = jax.tree_util.tree_flatten(tree_a)
    leaves_b, td_b = jax.tree_util.tree_flatten(tree_b)
    arr_idx_a = [i for i, x in enumerate(leaves_a) if isinstance(x, jax.Array) and x.dtype != jax.dtypes.float0]
    arr_idx_b = [i for i, x in enumerate(leaves_b) if isinstance(x, jax.Array) and x.dtype != jax.dtypes.float0]
    if not arr_idx_a or not arr_idx_b:
        return tree_a, tree_b
    packed = tuple(leaves_a[i] for i in arr_idx_a) + tuple(leaves_b[i] for i in arr_idx_b)
    barred = jax.lax.optimization_barrier(packed)
    out_a = list(leaves_a)
    for pos, idx in enumerate(arr_idx_a):
        out_a[idx] = barred[pos]
    offset = len(arr_idx_a)
    out_b = list(leaves_b)
    for pos, idx in enumerate(arr_idx_b):
        out_b[idx] = barred[offset + pos]
    return jax.tree_util.tree_unflatten(td_a, out_a), jax.tree_util.tree_unflatten(td_b, out_b)


def wrap_zero2_streaming_params(
    p_anchor: tp.Any,
    p_full: tp.Any,
    plan: GradSyncPlan,
    *,
    divisor: float = 1.0,
    pre_scale: jax.Array | None = None,
    _rebind_map: dict[int, _Zero2LeafBinding] | None = None,
) -> tp.Any:
    """Wrap gathered ``p_full`` leaves with streaming ZeRO-2 ``custom_vjp`` hooks.

    Forward returns ``p_full`` unchanged (zero extra compute, zero ``all_gather``);
    backward immediately executes ``psum_scatter`` (or ``psum`` for replicated
    leaves) on each parameter leaf as soon as its layer backward finishes and
    returns cotangents matching ``p_anchor``'s sharded shapes and dtypes.
    """
    has_pre = pre_scale is not None
    scale_arr = jnp.asarray(pre_scale, dtype=jnp.float32) if has_pre else jnp.float32(1.0)
    div_f = float(divisor)
    sync_set = set(plan.sync_axes)

    def _wrap(anchor, full, pspec):
        if not (
            hasattr(anchor, "dtype")
            and hasattr(full, "dtype")
            and jnp.issubdtype(anchor.dtype, jnp.inexact)
            and jnp.issubdtype(full.dtype, jnp.inexact)
        ):
            return full
        target_dt = jnp.dtype(anchor.dtype)
        leaf = _stream_zero2_param_leaf(anchor, full, scale_arr, pspec, plan.sync_axes, div_f, has_pre, target_dt)
        if _rebind_map is not None:
            _rebind_map[id(leaf)] = _Zero2LeafBinding(
                anchor=anchor,
                full=full,
                pspec=pspec,
                is_sharded=_pspec_has_any_axis(pspec, sync_set),
                target_dtype=target_dt,
            )
        return leaf

    return jax.tree_util.tree_map(_wrap, p_anchor, p_full, plan.param_pspecs)


# Default threshold for fencing FSDP ``reduce_scatter`` outputs in the ZeRO-2
# streaming pipeline barrier. Heavy leaves (>= 256 MiB, e.g. MoE expert wi/wo
# = 1.24 GB, Qwen/Kimi gate_up/down = 0.5-2.8 GB) always enter the D-layer
# pipeline FIFO so at most D heavy layers of unreduced gradients are live at
# once; small leaves (< 256 MiB, e.g. Mamba/Attn/shared/GatedResidual) stay
# unfenced until cumulative small-RS bytes cross 256 MiB so XLA's native
# ``ReduceScatterCombiner`` combines them without manual ``moveaxis+concat``
# copies (which caused 110 ms ``loop_concatenate_fusion`` on Qwen3.5).
_DEFAULT_ZERO2_BARRIER_MIN_BYTES: tp.Final[int] = 256 * 1024 * 1024


def _make_zero2_remat_rebinder(
    rebind_map: dict[int, _Zero2LeafBinding],
    plan: GradSyncPlan,
    *,
    divisor: float,
    pre_scale: jax.Array | None,
    tok_box: list[tuple[jax.Array, ...]] | None = None,
    barrier_min_bytes: int = _DEFAULT_ZERO2_BARRIER_MIN_BYTES,
) -> tp.Callable[..., tp.Any]:
    """Build an ``auto_remat`` layer wrapper with zero-copy pipelined ZeRO-2 RS.

    Each outermost ``auto_remat`` layer is wrapped in a layer-level ``custom_vjp``
    that:

    1. Dispatches each parameter leaf directly through
       :func:`reduce_grad_leaf_in_shard_map` (zero manual ``moveaxis``/``concat``
       copy, letting MoE ``wo``'s ``reduce_scatter`` launch early during ``wi``
       backward and letting XLA's native ``ReduceScatterCombiner`` pack small
       leaves into 256 MB high-bandwidth collectives).
    2. Threads a ``D``-slot FIFO of 4-byte scalar tokens (``D = len(tok_box[0])``,
       default ``1``) through the unrolled layer chain so backward applies a
       **``D``-layer-delayed pipeline barrier**: layer ``L``'s outgoing activation
       cotangent ``ct_diffs_L`` (entering layer ``L - 1``'s backward) waits only
       on layer ``L + D``'s completed heavy RS token, while layer ``L``'s heavy
       RS outputs (``>= barrier_min_bytes``, plus cumulative small-RS checkpoints
       every ``barrier_min_bytes``) enter the tail of the FIFO independently
       (no false dependency on ``ct_diffs_L`` or ``RS(L + D)``) so they finish
       and free before layer ``L - D - 1`` starts.
    3. Automatically falls back to a 0-delay immediate barrier inside nested
       closed traces such as ``scan_layers=True`` (``jax.lax.scan``) so no tracer
       ever leaks across trace frames.
    """
    has_pre_scale = pre_scale is not None
    scale_arr = jnp.asarray(pre_scale, dtype=jnp.float32) if has_pre_scale else jnp.float32(1.0)
    div_f = float(divisor)
    pending_unbarred_bytes: list[int] = [0]

    def _rebind_and_call(rematted_fn, module, *args, **kwargs):
        gdef, state = spx.export(module)
        state_leaves, state_td = jax.tree_util.tree_flatten(state)
        matched = [(idx, rebind_map[id(v)]) for idx, v in enumerate(state_leaves) if id(v) in rebind_map]
        if not matched:
            return rematted_fn(module, *args, **kwargs)

        matched_idx_set = {idx for idx, _ in matched}
        other_arr_pos = [
            idx for idx, v in enumerate(state_leaves) if idx not in matched_idx_set and isinstance(v, jax.Array)
        ]
        other_arr_set = set(other_arr_pos)
        state_template = [
            None if (idx in matched_idx_set or idx in other_arr_set) else v for idx, v in enumerate(state_leaves)
        ]

        call_leaves, call_td = jax.tree_util.tree_flatten((args, kwargs))
        diff_pos = [
            i for i, v in enumerate(call_leaves) if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact)
        ]
        const_pos = [
            i for i, v in enumerate(call_leaves) if isinstance(v, jax.Array) and not jnp.issubdtype(v.dtype, jnp.inexact)
        ]
        diff_set = set(diff_pos)
        const_set = set(const_pos)
        static_call_vals = {i: v for i, v in enumerate(call_leaves) if i not in diff_set and i not in const_set}

        anchors = tuple(b.anchor for _, b in matched)
        fulls = tuple(b.full for _, b in matched)
        diff_vals = tuple(call_leaves[i] for i in diff_pos)
        const_vals = tuple(call_leaves[i] for i in const_pos)
        other_arr_vals = tuple(state_leaves[i] for i in other_arr_pos)

        # Thread the D-layer-delayed pipeline FIFO only when this layer sits in
        # the same JAX trace frame as ``tok_box[0]`` (all unrolled stacks; nested
        # closed jaxprs such as ``scan_layers=True`` safely fall back to 0-delay).
        use_pipe = False
        if tok_box is not None and tok_box[0] and diff_vals:
            tok_trace = getattr(tok_box[0][0], "_trace", None)
            if tok_trace is not None and any(getattr(v, "_trace", None) is tok_trace for v in diff_vals):
                use_pipe = True

        captured_rng_td: list[tp.Any] = []
        captured_o_diff_pos: list[tuple[int, ...]] = []

        def _run_layer_inner(full_tup, diff_tup, const_tup, other_arr_tup):
            st_leaves = list(state_template)
            for (s_idx, _), f_val in zip(matched, full_tup, strict=True):
                st_leaves[s_idx] = f_val
            for s_idx, o_val in zip(other_arr_pos, other_arr_tup, strict=True):
                st_leaves[s_idx] = o_val
            target = spx.bind(gdef, jax.tree_util.tree_unflatten(state_td, st_leaves))

            c_leaves: list[tp.Any] = [None] * len(call_leaves)
            for i, v in static_call_vals.items():
                c_leaves[i] = v
            for i, v in zip(diff_pos, diff_tup, strict=True):
                c_leaves[i] = v
            for i, v in zip(const_pos, const_tup, strict=True):
                c_leaves[i] = v
            c_args, c_kwargs = jax.tree_util.tree_unflatten(call_td, c_leaves)

            out = rematted_fn(target, *c_args, **c_kwargs)
            _, post_state = spx.export(target)
            post_rng = post_state.filter("rng")
            rng_leaves, rng_td = jax.tree_util.tree_flatten(post_rng)
            if not captured_rng_td:
                captured_rng_td.append(rng_td)
            return out, tuple(rng_leaves)

        def _run_fwd_common(full_tup, diff_tup, const_tup, other_arr_tup, sc_arr):
            def _diff_fn(f_t, d_t):
                out, post_rng_leaves = _run_layer_inner(f_t, d_t, const_tup, other_arr_tup)
                out_leaves, out_td = jax.tree_util.tree_flatten(out)
                o_diff_pos = tuple(
                    i
                    for i, v in enumerate(out_leaves)
                    if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact)
                )
                o_diff_set = set(o_diff_pos)
                o_diff = tuple(out_leaves[i] for i in o_diff_pos)
                o_other = tuple(v for i, v in enumerate(out_leaves) if i not in o_diff_set)
                return o_diff, (out_td, o_diff_pos, o_other, post_rng_leaves)

            o_diff, vjp_fn, aux = jax.vjp(_diff_fn, full_tup, diff_tup, has_aux=True)
            out_td, o_diff_pos, o_other, post_rng_leaves = aux
            if not captured_o_diff_pos:
                captured_o_diff_pos.append(o_diff_pos)
            o_diff_set = set(o_diff_pos)
            it_d = iter(o_diff)
            it_o = iter(o_other)
            rebuilt_leaves = [next(it_d) if i in o_diff_set else next(it_o) for i in range(len(o_diff) + len(o_other))]
            out = jax.tree_util.tree_unflatten(out_td, rebuilt_leaves)
            res = (vjp_fn, sc_arr) if has_pre_scale else (vjp_fn,)
            return out, post_rng_leaves, res

        def _run_bwd_common(res, ct_out, ct_tok_prev: tuple[jax.Array, ...] | None):
            if has_pre_scale:
                vjp_fn, sc_arr = res
            else:
                (vjp_fn,) = res
                sc_arr = None
            o_diff_pos = captured_o_diff_pos[0]
            ct_out_leaves = jax.tree_util.tree_leaves(ct_out)
            ct_o_diff = tuple(ct_out_leaves[i] for i in o_diff_pos)
            ct_fulls, ct_diffs = vjp_fn(ct_o_diff)

            ct_sharded_all: list[jax.Array] = []
            fenced_positions: list[int] = []
            for pos, ((_, bind), ct_f) in enumerate(zip(matched, ct_fulls, strict=True)):
                if getattr(ct_f, "dtype", None) == jax.dtypes.float0:
                    ct_sharded_all.append(
                        reduce_grad_leaf_in_shard_map(
                            ct_f,
                            bind.pspec,
                            True,
                            sync_axes=plan.sync_axes,
                            divisor=div_f,
                            target_dtype=jax.dtypes.float0,
                            squeeze_leading=False,
                        )
                    )
                    continue
                if has_pre_scale and sc_arr is not None:
                    ct_in = jnp.where(
                        sc_arr > 0,
                        ct_f.astype(jnp.float32) * sc_arr,
                        jnp.zeros_like(ct_f, jnp.float32),
                    )
                else:
                    ct_in = ct_f
                ct_red = reduce_grad_leaf_in_shard_map(
                    ct_in,
                    bind.pspec,
                    True,
                    sync_axes=plan.sync_axes,
                    divisor=div_f,
                    target_dtype=bind.target_dtype,
                    squeeze_leading=False,
                )
                ct_sharded_all.append(ct_red)
                if bind.is_sharded:
                    full_bytes = math.prod(int(d) for d in ct_in.shape) * jnp.dtype(ct_in.dtype).itemsize
                    if barrier_min_bytes <= 0 or full_bytes >= barrier_min_bytes:
                        fenced_positions.append(pos)
                    else:
                        pending_unbarred_bytes[0] += full_bytes
                        if pending_unbarred_bytes[0] >= barrier_min_bytes:
                            fenced_positions.append(pos)
                            pending_unbarred_bytes[0] = 0

            fenced_vals = tuple(ct_sharded_all[pos] for pos in fenced_positions)

            ct_tok_next: tuple[jax.Array, ...] | None = None
            if ct_tok_prev is not None:
                # D-layer-delayed pipeline FIFO:
                # Step 1: ct_diffs (feeding layer L - 1) waits ONLY on ct_tok_prev[0]
                # (layer L + D's completed RS token), NOT on layer L's RS.
                # Keep ``t_oldest_fenced`` live via ``t_newest`` (and ultimately
                # ``loss + tok_final``) so XLA's HloDCE never strips ``t_oldest``
                # from Barrier 1's tuple!
                t_oldest = ct_tok_prev[0]
                if ct_diffs:
                    ct_diffs, t_oldest_fenced = _barrier_pair(ct_diffs, t_oldest)
                else:
                    t_oldest_fenced = t_oldest
                # Step 2: tie layer L's heavy RS outputs to a fresh 0.0 token (no false
                # dependency on ct_diffs_L or RS(L + D)) so each RS can retire early,
                # then add ``t_oldest_fenced + t_rs_done`` (0.0 + 0.0 = 0.0, opaque
                # across opt-barrier) so BOTH barriers stay 100% live through HloDCE
                # and gate layer L - D - 1's backward.
                if fenced_vals:
                    t_rs_done, fenced_vals = _barrier_pair(jnp.zeros((), dtype=jnp.float32), fenced_vals)
                    t_newest = t_oldest_fenced + t_rs_done
                else:
                    t_newest = t_oldest_fenced
                ct_tok_next = (*ct_tok_prev[1:], t_newest)
            elif fenced_vals and ct_diffs:
                ct_diffs, fenced_vals = _barrier_pair(ct_diffs, fenced_vals)

            for pos, val in zip(fenced_positions, fenced_vals, strict=True):
                ct_sharded_all[pos] = val

            return tuple(ct_sharded_all), ct_diffs, ct_tok_next

        if use_pipe:
            assert tok_box is not None

            @jax.custom_vjp
            def _barrier_layer_pipe(anch_tup, diff_tup, pipe_toks, full_tup, const_tup, other_arr_tup, sc_arr):
                del anch_tup, sc_arr
                out, post_rng_leaves = _run_layer_inner(full_tup, diff_tup, const_tup, other_arr_tup)
                return out, post_rng_leaves, pipe_toks

            def _fwd_pipe(anch_tup, diff_tup, pipe_toks, full_tup, const_tup, other_arr_tup, sc_arr):
                del anch_tup
                out, post_rng_leaves, res = _run_fwd_common(full_tup, diff_tup, const_tup, other_arr_tup, sc_arr)
                return (out, post_rng_leaves, pipe_toks), res

            def _bwd_pipe(res, ct_triple):
                ct_out, _ct_rng, ct_tok_prev = ct_triple
                ct_sharded, ct_diffs, ct_tok_next = _run_bwd_common(res, ct_out, ct_tok_prev)
                return (ct_sharded, ct_diffs, ct_tok_next, None, None, None, None)

            _barrier_layer_pipe.defvjp(_fwd_pipe, _bwd_pipe)
            out, post_rng_leaves, next_toks = _barrier_layer_pipe(
                anchors, diff_vals, tok_box[0], fulls, const_vals, other_arr_vals, scale_arr
            )
            tok_box[0] = next_toks
        else:

            @jax.custom_vjp
            def _barrier_layer(anch_tup, diff_tup, full_tup, const_tup, other_arr_tup, sc_arr):
                del anch_tup, sc_arr
                return _run_layer_inner(full_tup, diff_tup, const_tup, other_arr_tup)

            def _fwd(anch_tup, diff_tup, full_tup, const_tup, other_arr_tup, sc_arr):
                del anch_tup
                out, post_rng_leaves, res = _run_fwd_common(full_tup, diff_tup, const_tup, other_arr_tup, sc_arr)
                return (out, post_rng_leaves), res

            def _bwd(res, ct_pair):
                ct_out, _ct_rng = ct_pair
                ct_sharded, ct_diffs, _ = _run_bwd_common(res, ct_out, None)
                return (ct_sharded, ct_diffs, None, None, None, None)

            _barrier_layer.defvjp(_fwd, _bwd)
            out, post_rng_leaves = _barrier_layer(anchors, diff_vals, fulls, const_vals, other_arr_vals, scale_arr)

        if post_rng_leaves and captured_rng_td:
            spx.update(module, jax.tree_util.tree_unflatten(captured_rng_td[0], list(post_rng_leaves)))
        return out

    return _rebind_and_call


def value_and_grad_zero2_streaming(
    loss_fn: tp.Callable[..., tp.Any],
    p_anchor: tp.Any,
    p_full: tp.Any,
    plan: GradSyncPlan,
    *args: tp.Any,
    has_aux: bool = False,
    divisor: float = 1.0,
    pre_scale: jax.Array | None = None,
    allow_int: bool = False,
    pipeline_depth: int = 1,
    barrier_min_bytes: int = _DEFAULT_ZERO2_BARRIER_MIN_BYTES,
    **kwargs: tp.Any,
):
    """Run ``jax.value_and_grad`` with zero-copy, ``D``-layer-pipelined ZeRO-2 RS.

    Differentiates ``loss_fn(p_stream, *args, **kwargs)`` with respect to the
    FSDP-sharded ``p_anchor`` so every parameter leaf dispatches zero-copy
    ``psum_scatter`` directly (letting XLA's native ``ReduceScatterCombiner``
    pack small leaves without manual concat copies), while heavy RSs overlap up
    to ``pipeline_depth`` preceding layers before being fenced and freed.
    """
    depth = max(0, int(pipeline_depth))

    # Partition out ``float0`` leaves from ``p_anchor`` before calling
    # ``jax.value_and_grad``: JAX rejects ``float0`` as a differentiated input
    # even when ``allow_int=True``, whereas ``minibatch_call`` passes ``acc["grads"]``
    # (which carries ``float0`` tangents for integer/unused parameters) as ``p_anchor``.
    anc_leaves, anc_td = jax.tree_util.tree_flatten(p_anchor)
    f0_positions = {i for i, v in enumerate(anc_leaves) if getattr(v, "dtype", None) == jax.dtypes.float0}
    diff_anc_leaves = tuple(v for i, v in enumerate(anc_leaves) if i not in f0_positions)

    def _rebuild_anchor(d_leaves):
        if not f0_positions:
            return jax.tree_util.tree_unflatten(anc_td, list(d_leaves))
        it = iter(d_leaves)
        full_leaves = [anc_leaves[i] if i in f0_positions else next(it) for i in range(len(anc_leaves))]
        return jax.tree_util.tree_unflatten(anc_td, full_leaves)

    def _wrapped(diff_anc, pipe_toks):
        anchor = _rebuild_anchor(diff_anc)
        rebind_map: dict[int, _Zero2LeafBinding] = {}
        tok_box: list[tuple[jax.Array, ...]] | None = [pipe_toks] if depth > 0 else None
        p_stream = wrap_zero2_streaming_params(
            anchor,
            p_full,
            plan,
            divisor=divisor,
            pre_scale=pre_scale,
            _rebind_map=rebind_map,
        )
        rebinder = _make_zero2_remat_rebinder(
            rebind_map,
            plan,
            divisor=float(divisor),
            pre_scale=pre_scale,
            tok_box=tok_box,
            barrier_min_bytes=barrier_min_bytes,
        )
        with active_remat_module_rebinder(rebinder):
            out = loss_fn(p_stream, *args, **kwargs)
        if tok_box is None:
            return out
        tok_end = tok_box[0][0]
        for extra_tok in tok_box[0][1:]:
            tok_end = tok_end + extra_tok
        if has_aux:
            loss, aux = out
            loss = loss + jnp.asarray(0.0, dtype=loss.dtype) * tok_end.astype(loss.dtype)
            return loss, aux
        return out + jnp.asarray(0.0, dtype=out.dtype) * tok_end.astype(out.dtype)

    if depth == 0:
        val_out, g_diff_leaves = jax.value_and_grad(
            lambda d_anc: _wrapped(d_anc, ()),
            argnums=0,
            has_aux=has_aux,
            allow_int=allow_int,
        )(diff_anc_leaves)
        return val_out, _rebuild_anchor(g_diff_leaves)

    init_toks = tuple(jnp.zeros((), dtype=jnp.float32) for _ in range(depth))
    val_out, (g_diff_leaves, g_toks) = jax.value_and_grad(
        _wrapped,
        argnums=(0, 1),
        has_aux=has_aux,
        allow_int=allow_int,
    )(diff_anc_leaves, init_toks)
    g_anchor = _rebuild_anchor(g_diff_leaves)
    # Anchor the final 0.0 pipeline tokens into BOTH the smallest gradient leaf
    # (for callers like ``minibatch_call`` that discard ``loss_val`` and only keep
    # ``aux`` + ``grads``) and ``loss_val``. Because ``g_toks`` flows through
    # ``opt-barrier``s, XLA's HloDCE/algsimp cannot constant-fold or strip any
    # layer's ``f32[]`` barrier token, while its runtime value is exact +0.0
    # (bitwise identity ``x + 0.0 == x`` on a tiny 1D leaf).
    tok_final = g_toks[0]
    for extra_g_tok in g_toks[1:]:
        tok_final = tok_final + extra_g_tok
    g_leaves, g_td = jax.tree_util.tree_flatten(g_anchor)
    inexact_indices = [
        i
        for i, v in enumerate(g_leaves)
        if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact) and v.dtype != jax.dtypes.float0
    ]
    if inexact_indices:
        anchor_idx = min(inexact_indices, key=lambda i: int(g_leaves[i].size))
        leaf = g_leaves[anchor_idx]
        g_leaves[anchor_idx] = leaf + tok_final.astype(leaf.dtype)
        g_anchor = jax.tree_util.tree_unflatten(g_td, g_leaves)
    if has_aux:
        loss_val, aux_val = val_out
        val_out = (loss_val + tok_final.astype(loss_val.dtype), aux_val)
    else:
        val_out = val_out + tok_final.astype(val_out.dtype)
    return val_out, g_anchor


def unwrap_value_and_grad_loss_fn(grad_fn: tp.Callable[..., tp.Any]) -> tuple[tp.Callable[..., tp.Any], bool] | None:
    """Extract ``(loss_fn, allow_int)`` from a standard ``jax.value_and_grad(..., has_aux=True)`` callable.

    Returns ``None`` if ``grad_fn`` is not a plain ``argnums=0, has_aux=True,
    holomorphic=False`` ``jax.value_and_grad`` wrapper so callers can fall back
    safely without changing custom ``grad_fn`` behavior.
    """
    fn = grad_fn
    for _ in range(4):
        code = getattr(fn, "__code__", None)
        closure = getattr(fn, "__closure__", None)
        if code is None or closure is None:
            return None
        freevars = dict(zip(code.co_freevars, (cell.cell_contents for cell in closure), strict=False))
        if getattr(fn, "__qualname__", "") == "value_and_grad.<locals>.value_and_grad_f":
            raw_fun = freevars.get("fun")
            if (
                callable(raw_fun)
                and freevars.get("argnums") == 0
                and freevars.get("has_aux") is True
                and freevars.get("holomorphic") is False
            ):
                return raw_fun, bool(freevars.get("allow_int", False))
            return None
        inner = freevars.get("fun")
        if callable(inner) and inner is not fn:
            fn = inner
            continue
        return None
    return None


def build_ep_zero1_opt_pspecs(
    plan: GradSyncPlan,
    param_shapes: tp.Any,
    *,
    min_shard_elements: int = 16384,
) -> tp.Any:
    """Build ZeRO-1 optimizer ``PartitionSpec``s sharding non-expert leaves over ``ep``.

    Under ``mode="ep_once"``, expert weights are already sharded across ``ep``
    while non-expert dense weights (embeddings, LM head, attention/SSM, shared
    experts, routers) are replicated at rest so microbatch forward/backward pays
    zero dense AllGather/ReduceScatter. Sharding those non-expert leaves'
    optimizer states (``mu``, ``nu``) and once-per-step gradient reduction over
    ``ep`` frees ``(N - 1) / N`` of non-expert optimizer memory (e.g. ``+9.54 GiB``
    on Qwen4-MoE, ``+16.01 GiB`` on Qwen4-Exp, ``+6.56 GiB`` on Kimi-K3 on 8x
    B300) at identical step-end NCCL volume (``ReduceScatter + AllGather`` of
    dense leaves == the previous ``AllReduce``) and zero per-microbatch overhead.

    Expert leaves already sharded on ``plan.sync_axes`` and tiny leaves below
    ``min_shard_elements`` (or without a divisible axis) retain their original
    ``plan.param_pspecs``.
    """
    if plan.mode != "ep_once" or plan.sync_size <= 1:
        return plan.param_pspecs

    sync_set = set(plan.sync_axes)
    ep_axis = plan.batch_sync_axis
    mesh_shape = {str(k): int(v) for k, v in plan.jax_mesh.shape.items()}
    threshold = max(1, int(min_shard_elements))

    def _entry_is_physically_unsharded(entry: tp.Any) -> bool:
        return all(mesh_shape.get(ax, 1) <= 1 for ax in _axis_entry_names(entry))

    def _opt_pspec(pspec: PartitionSpec, shape_leaf: tp.Any) -> PartitionSpec:
        if _pspec_has_any_axis(pspec, sync_set):
            return pspec
        raw_shape = getattr(shape_leaf, "shape", ())
        shape = tuple(int(d) for d in raw_shape)
        ndim = len(shape)
        if ndim == 0 or math.prod(shape) < threshold:
            return pspec
        entries = list(pspec)
        if len(entries) < ndim:
            entries.extend([None] * (ndim - len(entries)))
        candidates = [
            d for d in range(ndim) if _entry_is_physically_unsharded(entries[d]) and shape[d] % plan.sync_size == 0
        ]
        if not candidates:
            return pspec
        best_dim = max(candidates, key=lambda d: (shape[d], -d))
        entries[best_dim] = ep_axis
        return PartitionSpec(*entries)

    return jax.tree_util.tree_map(_opt_pspec, plan.param_pspecs, param_shapes)


def slice_param_leaf_in_shard_map(
    p_full: jax.Array,
    src_pspec: PartitionSpec,
    dst_pspec: PartitionSpec,
    *,
    sync_axes: tuple[str, ...],
) -> jax.Array:
    """Locally slice a parameter leaf from ``src_pspec`` to more-sharded ``dst_pspec`` (0 NCCL)."""
    if src_pspec == dst_pspec:
        return p_full
    sync_set = set(sync_axes)
    out = p_full
    src_tup = tuple(src_pspec)
    dst_tup = tuple(dst_pspec)
    for dim, dst_entry in enumerate(dst_tup):
        if dim >= out.ndim:
            break
        src_names = set(_axis_entry_names(src_tup[dim])) if dim < len(src_tup) else set()
        added = [ax for ax in _axis_entry_names(dst_entry) if ax in sync_set and ax not in src_names]
        for ax in added:
            ax_sz = int(jax.lax.axis_size(ax))
            if ax_sz <= 1:
                continue
            chunk = int(out.shape[dim]) // ax_sz
            if getattr(out, "dtype", None) == jax.dtypes.float0:
                new_shape = list(out.shape)
                new_shape[dim] = chunk
                out = jax.lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), tuple(new_shape))
            else:
                rank = jax.lax.axis_index(ax)
                out = jax.lax.dynamic_slice_in_dim(out, rank * chunk, chunk, axis=dim)
    return out


def slice_param_tree_in_shard_map(
    params: tp.Any,
    src_pspecs: tp.Any,
    dst_pspecs: tp.Any,
    *,
    sync_axes: tuple[str, ...],
) -> tp.Any:
    """Locally slice a parameter PyTree from ``src_pspecs`` to ``dst_pspecs`` inside ``shard_map``."""
    return jax.tree_util.tree_map(
        lambda p, s, d: slice_param_leaf_in_shard_map(p, s, d, sync_axes=sync_axes),
        params,
        src_pspecs,
        dst_pspecs,
    )


def gather_param_leaf_in_shard_map(
    p_sharded: jax.Array,
    src_pspec: PartitionSpec,
    dst_pspec: PartitionSpec,
    *,
    sync_axes: tuple[str, ...],
) -> jax.Array:
    """AllGather a parameter leaf from ``src_pspec`` back to less-sharded ``dst_pspec`` inside ``shard_map``."""
    if src_pspec == dst_pspec:
        return p_sharded
    sync_set = set(sync_axes)
    out = p_sharded
    src_tup = tuple(src_pspec)
    dst_tup = tuple(dst_pspec)
    for dim, src_entry in enumerate(src_tup):
        if dim >= out.ndim:
            break
        dst_names = set(_axis_entry_names(dst_tup[dim])) if dim < len(dst_tup) else set()
        removed = [ax for ax in _axis_entry_names(src_entry) if ax in sync_set and ax not in dst_names]
        for ax in reversed(removed):
            if getattr(out, "dtype", None) == jax.dtypes.float0:
                ax_sz = int(jax.lax.axis_size(ax))
                new_shape = list(out.shape)
                new_shape[dim] *= ax_sz
                out = jax.lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), tuple(new_shape))
            else:
                out = jax.lax.all_gather(out, ax, axis=dim, tiled=True)
    return out


def gather_param_tree_in_shard_map(
    params: tp.Any,
    src_pspecs: tp.Any,
    dst_pspecs: tp.Any,
    *,
    sync_axes: tuple[str, ...],
) -> tp.Any:
    """AllGather a parameter PyTree from ``src_pspecs`` back to ``dst_pspecs`` inside ``shard_map``."""
    return jax.tree_util.tree_map(
        lambda p, s, d: gather_param_leaf_in_shard_map(p, s, d, sync_axes=sync_axes),
        params,
        src_pspecs,
        dst_pspecs,
    )


def reduce_grad_tree_in_shard_map(
    g_acc: tp.Any,
    plan: GradSyncPlan,
    *,
    divisor: jax.Array | float,
    target_dtypes: tp.Any = None,
    squeeze_leading: bool = True,
    reduce_all: bool = False,
    target_pspecs: tp.Any = None,
) -> tp.Any:
    """Reduce an entire gradient accumulator PyTree inside ``jax.shard_map``.

    When ``reduce_all=True`` (used by ``zero2`` per-microbatch reduction where
    ``g_acc`` leaves are unsharded full-sized gradients without a leading rank
    axis), every leaf is reduced across ``plan.sync_axes`` into
    ``target_pspecs`` (defaulting to ``plan.param_pspecs``).

    When ``target_pspecs`` shards replicated ``ep_once`` dense leaves across
    ``ep`` (from :func:`build_ep_zero1_opt_pspecs`), dense leaves reduce via
    ``psum_scatter`` directly into their ``1/N`` optimizer shards instead of
    full ``psum``.
    """
    eff_target_pspecs = plan.param_pspecs if target_pspecs is None else target_pspecs
    needs_reduce_tree = (
        jax.tree_util.tree_map(lambda _: True, plan.grad_acc_needs_leading_axis)
        if reduce_all
        else plan.grad_acc_needs_leading_axis
    )
    if target_dtypes is None:
        return jax.tree_util.tree_map(
            lambda g, p, need: reduce_grad_leaf_in_shard_map(
                g,
                p,
                need,
                sync_axes=plan.sync_axes,
                divisor=divisor,
                squeeze_leading=squeeze_leading,
            ),
            g_acc,
            eff_target_pspecs,
            needs_reduce_tree,
        )
    return jax.tree_util.tree_map(
        lambda g, p, need, dt: reduce_grad_leaf_in_shard_map(
            g,
            p,
            need,
            sync_axes=plan.sync_axes,
            divisor=divisor,
            target_dtype=dt,
            squeeze_leading=squeeze_leading,
        ),
        g_acc,
        eff_target_pspecs,
        needs_reduce_tree,
        target_dtypes,
    )
