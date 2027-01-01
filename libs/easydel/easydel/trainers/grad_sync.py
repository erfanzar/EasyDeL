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

"""No-sync gradient accumulation (``zero1``, ``zero2``, ``ep_once``) helpers."""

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
    "get_active_gradient_sync_mode",
    "get_active_gradient_sync_param_shardings",
    "reduce_grad_leaf_in_shard_map",
    "reduce_grad_tree_in_shard_map",
    "resolve_grad_sync_plan",
    "unwrap_value_and_grad_loss_fn",
    "value_and_grad_zero2_streaming",
    "wrap_zero2_streaming_params",
)

VALID_GRADIENT_SYNC_MODES: tp.Final[tuple[str, ...]] = ("per_microbatch", "zero1", "zero2", "ep_once")
_DEFAULT_BARRIER_MIN_BYTES: tp.Final[int] = 256 * 1024 * 1024
_ACTIVE_MODE: ContextVar[str] = ContextVar("easydel_active_gradient_sync_mode", default="per_microbatch")
_ACTIVE_SHARDINGS: ContextVar[tp.Any] = ContextVar("easydel_active_gradient_sync_param_shardings", default=None)


def get_active_gradient_sync_mode() -> str:
    return _ACTIVE_MODE.get()


def get_active_gradient_sync_param_shardings() -> tp.Any:
    return _ACTIVE_SHARDINGS.get()


@contextlib.contextmanager
def active_gradient_sync_mode(mode: str, *, param_shardings: tp.Any = None):
    if mode not in VALID_GRADIENT_SYNC_MODES:
        raise ValueError(f"`gradient_sync_mode` must be one of {VALID_GRADIENT_SYNC_MODES}, got {mode!r}.")
    tm, ts = _ACTIVE_MODE.set(mode), _ACTIVE_SHARDINGS.set(param_shardings)
    try:
        yield mode
    finally:
        _ACTIVE_SHARDINGS.reset(ts)
        _ACTIVE_MODE.reset(tm)


def _ax_names(e: tp.Any) -> tuple[str, ...]:
    return (
        (e,)
        if isinstance(e, str)
        else (tuple(a for it in e for a in _ax_names(it)) if isinstance(e, (tuple, list)) else ())
    )


def _extract_pspec(sh: tp.Any, ndim: int | None = None) -> PartitionSpec:
    spec = (
        sh.spec
        if isinstance(sh, NamedSharding)
        else (
            sh
            if isinstance(sh, PartitionSpec)
            else (sh.sharding.spec if isinstance(getattr(sh, "sharding", None), NamedSharding) else PartitionSpec())
        )
    )
    return spec if ndim is None else PartitionSpec(*(tuple(spec) + (None,) * max(0, ndim - len(spec)))[:ndim])


def _has_any(spec: PartitionSpec, axes: set[str]) -> bool:
    return any(ax in axes for e in spec for ax in _ax_names(e))


def _float0(shape: tuple[int, ...]) -> jax.Array:
    return jax.lax.broadcast(np.zeros((), dtype=jax.dtypes.float0), shape)


@dataclass(frozen=True)
class GradSyncPlan:
    mode: str
    jax_mesh: Mesh
    sync_axes: tuple[str, ...]
    sync_size: int
    batch_sync_axis: str | tuple[str, ...]
    param_pspecs: tp.Any
    full_param_pspecs: tp.Any
    grad_acc_pspecs: tp.Any
    grad_acc_needs_leading_axis: tp.Any
    exchange_bf16_grads: bool = False


def resolve_grad_sync_plan(
    mode: str, mesh: tp.Any, param_shardings: tp.Any, *, param_shapes: tp.Any = None, exchange_bf16_grads: bool = False
) -> GradSyncPlan | None:
    """Build a :class:`GradSyncPlan` for ``mode`` on ``mesh``, or ``None`` if ineligible."""
    if mode not in VALID_GRADIENT_SYNC_MODES:
        raise ValueError(f"`gradient_sync_mode` must be one of {VALID_GRADIENT_SYNC_MODES}, got {mode!r}.")
    if mode == "per_microbatch" or mesh is None or active_dp_spmd_axis() is not None:
        return None
    jm = getattr(mesh, "jax_mesh", mesh)
    if not isinstance(jm, Mesh) or int(jm.size) <= 1:
        return None
    ms = {str(k): int(v) for k, v in jm.shape.items()}
    allowed = ("dp", "fsdp") if mode in ("zero1", "zero2") else ("ep",)
    if ms.get("pp", 1) > 1 or any(sz > 1 and nm not in allowed for nm, sz in ms.items()):
        return None
    sync_axes = tuple(nm for nm in allowed if ms.get(nm, 1) > 1)
    sync_size = math.prod(ms[a] for a in sync_axes) if sync_axes else 1
    if sync_size <= 1:
        return None
    b_ax: str | tuple[str, ...] = sync_axes[0] if len(sync_axes) == 1 else sync_axes
    sync_set = set(sync_axes)
    if param_shapes is not None:
        pspecs = jax.tree_util.tree_map(
            lambda s, x: _extract_pspec(s, getattr(x, "ndim", None)), param_shardings, param_shapes
        )
        ndims = jax.tree_util.tree_map(lambda x: int(getattr(x, "ndim", 0)), param_shapes)
    else:
        pspecs = jax.tree_util.tree_map(
            lambda s: _extract_pspec(s, getattr(s, "ndim", None) if hasattr(s, "ndim") else None), param_shardings
        )
        ndims = jax.tree_util.tree_map(lambda s, p: int(getattr(s, "ndim", len(tuple(p)))), param_shardings, pspecs)

    def _full(p: PartitionSpec) -> PartitionSpec:
        if mode == "ep_once":
            return p
        cleaned = [
            None if not (ns := tuple(a for a in _ax_names(e) if a not in sync_set)) else (ns[0] if len(ns) == 1 else ns)
            for e in p
        ]
        return PartitionSpec(*cleaned) if any(c is not None for c in cleaned) else PartitionSpec()

    needs_lead = jax.tree_util.tree_map(
        lambda p: True if mode == "zero1" else (not _has_any(p, sync_set) if mode == "ep_once" else False), pspecs
    )
    grad_acc = jax.tree_util.tree_map(
        lambda p, lead, n: PartitionSpec(b_ax, *((None,) * n)) if lead else p, pspecs, needs_lead, ndims
    )
    return GradSyncPlan(
        mode,
        jm,
        sync_axes,
        sync_size,
        b_ax,
        pspecs,
        jax.tree_util.tree_map(_full, pspecs),
        grad_acc,
        needs_lead,
        exchange_bf16_grads=exchange_bf16_grads,
    )


def all_gather_param_leaf_in_shard_map(
    p_local: jax.Array, src_pspec: PartitionSpec, *, sync_axes: tuple[str, ...]
) -> jax.Array:
    """AllGather a parameter leaf sharded over ``sync_axes`` inside ``jax.shard_map``."""
    sync_set, out = set(sync_axes), p_local
    for dim, entry in enumerate(src_pspec):
        for ax in reversed([a for a in _ax_names(entry) if a in sync_set]):
            out = jax.lax.all_gather(out, ax, axis=dim, tiled=True)
    return out


def reduce_grad_leaf_in_shard_map(
    g_acc: jax.Array,
    target_pspec: PartitionSpec,
    needs_reduce: bool,
    *,
    sync_axes: tuple[str, ...],
    divisor: jax.Array | float,
    target_dtype: jnp.dtype | None = None,
    squeeze_leading: bool = True,
    exchange_bf16_grads: bool = False,
) -> jax.Array:
    """Reduce one gradient leaf inside ``jax.shard_map`` and divide by ``divisor``.

    Optionally exchange existing BF16 expert cotangents by owner. This only
    permutes the inputs: every addition, including the local rank sum, is FP32.
    """
    if getattr(g_acc, "dtype", None) == jax.dtypes.float0 or target_dtype == jax.dtypes.float0:
        shape = list(g_acc.shape[1:] if (needs_reduce and squeeze_leading and g_acc.ndim >= 1) else g_acc.shape)
        if needs_reduce and not (mesh := jax.sharding.get_abstract_mesh()).empty:
            for dim, entry in enumerate(target_pspec[: len(shape)]):
                for ax in _ax_names(entry):
                    if ax in sync_axes and (sz := int(mesh.shape.get(ax, 1))) > 1 and shape[dim] % sz == 0:
                        shape[dim] //= sz
        return _float0(tuple(shape))
    g = jnp.squeeze(g_acc, axis=0) if (needs_reduce and squeeze_leading) else g_acc
    if (
        needs_reduce
        and exchange_bf16_grads
        and sync_axes == ("fsdp",)
        and target_dtype == jnp.float32
        and g.dtype == jnp.bfloat16
        and g.ndim == 3
        and target_pspec
        and "fsdp" in _ax_names(target_pspec[0])
    ):
        # Each rank receives its contiguous expert slice once per sender.
        # Keep that sender dimension until *after* widening the contributions.
        ranks = jax.lax.axis_size("fsdp")
        received = jax.lax.all_to_all(g, "fsdp", split_axis=0, concat_axis=0, tiled=True)
        g = received.reshape(ranks, g.shape[0] // ranks, *g.shape[1:]).astype(jnp.float32).sum(axis=0)
    elif needs_reduce:
        # The streaming VJP receives a low-precision cotangent even when its
        # accumulator is FP32. Promote before the sum, not after rounding it.
        if target_dtype == jnp.float32 and g.dtype in (jnp.bfloat16, jnp.float16):
            g = g.astype(jnp.float32)
        ax_dim = {ax: dim for dim, entry in enumerate(target_pspec) for ax in _ax_names(entry) if ax in sync_axes}
        if psum_ax := tuple(ax for ax in sync_axes if ax not in ax_dim):
            g = jax.lax.psum(g, psum_ax if len(psum_ax) > 1 else psum_ax[0])
        for ax in sync_axes:
            if ax in ax_dim:
                g = jax.lax.psum_scatter(g, ax, scatter_dimension=ax_dim[ax], tiled=True)
    if isinstance(divisor, (int, float)) and float(divisor) == 1.0:
        out = g
    else:
        inv = jnp.asarray(1.0, jnp.float32) / jnp.asarray(divisor, jnp.float32)
        out = (g.astype(jnp.float32) * inv) if g.dtype != jnp.float32 else (g * inv)
    dst_dt = g.dtype if target_dtype is None else target_dtype
    return out.astype(dst_dt) if out.dtype != dst_dt else out


def _scale_reduce(ct_full, pspec, sync_axes, divisor, target_dtype, pre_scale, exchange_bf16_grads):
    if getattr(ct_full, "dtype", None) == jax.dtypes.float0:
        return ct_full, reduce_grad_leaf_in_shard_map(
            ct_full,
            pspec,
            True,
            sync_axes=sync_axes,
            divisor=divisor,
            target_dtype=jax.dtypes.float0,
            squeeze_leading=False,
        )
    ct_in = (
        jnp.where(pre_scale > 0, ct_full.astype(jnp.float32) * pre_scale, jnp.zeros_like(ct_full, jnp.float32))
        if pre_scale is not None
        else ct_full
    )
    return ct_in, reduce_grad_leaf_in_shard_map(
        ct_in,
        pspec,
        True,
        sync_axes=sync_axes,
        divisor=divisor,
        target_dtype=target_dtype,
        squeeze_leading=False,
        exchange_bf16_grads=exchange_bf16_grads,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _stream_zero2_leaf(p_anchor, p_full, pre_scale, meta) -> jax.Array:
    del p_anchor, pre_scale, meta
    return p_full


def _stream_zero2_leaf_fwd(p_anchor, p_full, pre_scale, meta):
    del p_anchor
    return p_full, ((pre_scale,) if meta[3] else ())


def _stream_zero2_leaf_bwd(meta, res, ct_full):
    pspec, sync_axes, div_f, has_pre, dt, exchange = meta
    _, reduced = _scale_reduce(ct_full, pspec, sync_axes, div_f, dt, res[0] if has_pre else None, exchange)
    return reduced, None, None


_stream_zero2_leaf.defvjp(_stream_zero2_leaf_fwd, _stream_zero2_leaf_bwd)


@dataclass(frozen=True)
class _Zero2Binding:
    anchor: jax.Array
    weight: jax.Array
    pspec: PartitionSpec
    is_sharded: bool
    target_dtype: jnp.dtype


def _barrier_pair(tree_a: tp.Any, tree_b: tp.Any) -> tuple[tp.Any, tp.Any]:
    la, tda = jax.tree_util.tree_flatten(tree_a)
    lb, tdb = jax.tree_util.tree_flatten(tree_b)
    ia = [i for i, x in enumerate(la) if isinstance(x, jax.Array) and x.dtype != jax.dtypes.float0]
    ib = [i for i, x in enumerate(lb) if isinstance(x, jax.Array) and x.dtype != jax.dtypes.float0]
    if not ia or not ib:
        return tree_a, tree_b
    barred = jax.lax.optimization_barrier(tuple(la[i] for i in ia) + tuple(lb[i] for i in ib))
    oa, ob = list(la), list(lb)
    for pos, idx in enumerate(ia):
        oa[idx] = barred[pos]
    for pos, idx in enumerate(ib):
        ob[idx] = barred[len(ia) + pos]
    return jax.tree_util.tree_unflatten(tda, oa), jax.tree_util.tree_unflatten(tdb, ob)


def wrap_zero2_streaming_params(
    p_anchor: tp.Any,
    p_full: tp.Any,
    plan: GradSyncPlan,
    *,
    divisor: float = 1.0,
    pre_scale: jax.Array | None = None,
    gather_in_remat: bool = False,
    _rebind_map: dict[int, _Zero2Binding] | None = None,
) -> tp.Any:
    """Attach streaming VJPs to full weights, or local shards for per-microbatch FSDP."""
    has_pre, scale_arr, div_f, sync_set = (
        pre_scale is not None,
        (jnp.asarray(pre_scale, jnp.float32) if pre_scale is not None else jnp.float32(1.0)),
        float(divisor),
        set(plan.sync_axes),
    )

    def _wrap(anchor, weight, pspec):
        # Unmatched consumers (embedding, head) need the full parameter. For
        # rematted layers this first gather is dead: the rebinder uses weight.
        full = all_gather_param_leaf_in_shard_map(weight, pspec, sync_axes=plan.sync_axes) if gather_in_remat else weight
        if not (
            hasattr(anchor, "dtype")
            and hasattr(full, "dtype")
            and jnp.issubdtype(anchor.dtype, jnp.inexact)
            and jnp.issubdtype(full.dtype, jnp.inexact)
        ):
            return full
        dt = jnp.dtype(anchor.dtype)
        meta = (pspec, plan.sync_axes, div_f, has_pre, dt, plan.exchange_bf16_grads)
        leaf = _stream_zero2_leaf(anchor, full, scale_arr, meta)
        if _rebind_map is not None:
            _rebind_map[id(leaf)] = _Zero2Binding(anchor, weight, pspec, _has_any(pspec, sync_set), dt)
        return leaf

    return jax.tree_util.tree_map(_wrap, p_anchor, p_full, plan.param_pspecs)


def _make_zero2_remat_rebinder(
    rebind_map,
    plan,
    *,
    divisor: float,
    pre_scale,
    tok_box=None,
    barrier_min_bytes: int = _DEFAULT_BARRIER_MIN_BYTES,
    gather_in_remat: bool = False,
):
    """Build an ``auto_remat`` layer wrapper with zero-copy D-layer-pipelined ZeRO-2 RS."""
    has_pre, scale_arr, div_f, pending = (
        pre_scale is not None,
        (jnp.asarray(pre_scale, jnp.float32) if pre_scale is not None else jnp.float32(1.0)),
        float(divisor),
        [0],
    )

    def _rebind_and_call(rematted_fn, raw_fn, policy, prevent_cse, module, /, *args, **kwargs):
        gdef, state = spx.export(module)
        st_leaves, st_td = jax.tree_util.tree_flatten(state)
        matched = [(i, rebind_map[id(v)]) for i, v in enumerate(st_leaves) if id(v) in rebind_map]
        if not matched:
            return rematted_fn(module, *args, **kwargs)
        m_set = {i for i, _ in matched}
        o_pos = [i for i, v in enumerate(st_leaves) if i not in m_set and isinstance(v, jax.Array)]
        st_tmpl = [None if (i in m_set or i in set(o_pos)) else v for i, v in enumerate(st_leaves)]
        c_leaves, c_td = jax.tree_util.tree_flatten((args, kwargs))
        d_pos = [i for i, v in enumerate(c_leaves) if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact)]
        c_pos = [
            i for i, v in enumerate(c_leaves) if isinstance(v, jax.Array) and not jnp.issubdtype(v.dtype, jnp.inexact)
        ]
        static_c = {i: v for i, v in enumerate(c_leaves) if i not in set(d_pos) and i not in set(c_pos)}
        anchors, weights = tuple(b.anchor for _, b in matched), tuple(b.weight for _, b in matched)
        d_vals, c_vals, o_vals = (
            tuple(c_leaves[i] for i in d_pos),
            tuple(c_leaves[i] for i in c_pos),
            tuple(st_leaves[i] for i in o_pos),
        )
        use_pipe = bool(
            tok_box is not None
            and tok_box[0]
            and d_vals
            and (t := getattr(tok_box[0][0], "_trace", None)) is not None
            and any(getattr(v, "_trace", None) is t for v in d_vals)
        )
        rng_td_box, o_diff_box = [], []

        def _run(ft, dt, ct, ot, shards, scale):
            if gather_in_remat:
                # Only local weights cross the checkpoint. Tie each gather to
                # this layer's inputs so XLA cannot eagerly gather the stack.
                shards, dt = _barrier_pair(shards, dt)
                ft = tuple(
                    _stream_zero2_leaf(
                        anchor,
                        all_gather_param_leaf_in_shard_map(shard, bind.pspec, sync_axes=plan.sync_axes),
                        scale,
                        (bind.pspec, plan.sync_axes, div_f, has_pre, bind.target_dtype, plan.exchange_bf16_grads),
                    )
                    for anchor, shard, (_, bind) in zip(ft, shards, matched, strict=True)
                )
            sl = list(st_tmpl)
            for (si, _), fv in zip(matched, ft, strict=True):
                sl[si] = fv
            for si, ov in zip(o_pos, ot, strict=True):
                sl[si] = ov
            target = spx.bind(gdef, jax.tree_util.tree_unflatten(st_td, sl))
            cl: list[tp.Any] = [None] * len(c_leaves)
            for i, v in static_c.items():
                cl[i] = v
            for pos, vals in ((d_pos, dt), (c_pos, ct)):
                for i, v in zip(pos, vals, strict=True):
                    cl[i] = v
            ca, ck = jax.tree_util.tree_unflatten(c_td, cl)
            out = (raw_fn if gather_in_remat else rematted_fn)(target, *ca, **ck)
            _, post_st = spx.export(target)
            rl, rtd = jax.tree_util.tree_flatten(post_st.filter("rng"))
            if not rng_td_box:
                rng_td_box.append(rtd)
            return out, tuple(rl)

        run = jax.checkpoint(_run, policy=policy, prevent_cse=prevent_cse) if gather_in_remat else _run

        @jax.custom_vjp
        def _layer_op(anch_t, diff_t, pipe_toks, full_t, const_t, other_t, sc_a):
            out, rl = run(
                anch_t if gather_in_remat else full_t, diff_t, const_t, other_t, full_t if gather_in_remat else (), sc_a
            )
            return out, rl, pipe_toks

        def _fwd(anch_t, diff_t, pipe_toks, full_t, const_t, other_t, sc_a):
            # Identity matching only finds unmodified parameters. A transformed
            # weight in other_t still needs a cotangent for its outer VJP,
            # which also handles its reduction through the streaming leaf.
            def _diff(ft, dt, ot):
                out, rl = run(ft, dt, const_t, ot, full_t if gather_in_remat else (), sc_a)
                ol, otd = jax.tree_util.tree_flatten(out)
                odp = tuple(
                    i for i, v in enumerate(ol) if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact)
                )
                return tuple(ol[i] for i in odp), (otd, odp, tuple(v for i, v in enumerate(ol) if i not in set(odp)), rl)

            od, vjp_fn, (otd, odp, oo, rl) = jax.vjp(
                _diff, anch_t if gather_in_remat else full_t, diff_t, other_t, has_aux=True
            )
            if not o_diff_box:
                o_diff_box.append(odp)
            it_d, it_o, ods = iter(od), iter(oo), set(odp)
            out = jax.tree_util.tree_unflatten(
                otd, [next(it_d) if i in ods else next(it_o) for i in range(len(od) + len(oo))]
            )
            return (out, rl, pipe_toks), ((vjp_fn, sc_a) if has_pre else (vjp_fn,))

        def _bwd(res, ct_triple):
            vjp_fn, sc_a = res if has_pre else (res[0], None)
            ct_out, _, ct_tok_prev = ct_triple
            ct_ol = jax.tree_util.tree_leaves(ct_out)
            ct_fulls, ct_diffs, ct_other = vjp_fn(tuple(ct_ol[i] for i in o_diff_box[0]))
            ct_red_all, fenced_pos = [], []
            for pos, ((_, bind), ct_f) in enumerate(zip(matched, ct_fulls, strict=True)):
                if gather_in_remat:
                    # The inner streaming leaf has already reduced to its anchor.
                    ct_red = ct_f
                else:
                    _, ct_red = _scale_reduce(
                        ct_f, bind.pspec, plan.sync_axes, div_f, bind.target_dtype, sc_a, plan.exchange_bf16_grads
                    )
                ct_red_all.append(ct_red)
                if bind.is_sharded and getattr(ct_f, "dtype", None) != jax.dtypes.float0:
                    # Fence on the full FP32 size even if the transport is BF16:
                    # the owner still needs to widen and sum the contributions.
                    parts = math.prod(
                        plan.jax_mesh.shape[ax]
                        for entry in bind.pspec
                        for ax in _ax_names(entry)
                        if ax in plan.sync_axes
                    )
                    nb = ct_red.size * parts * max(ct_red.dtype.itemsize, ct_f.dtype.itemsize, 4 if has_pre else 0)
                    pending[0] += nb
                    if barrier_min_bytes <= 0 or nb >= barrier_min_bytes or pending[0] >= barrier_min_bytes:
                        fenced_pos.append(pos)
                        if nb < barrier_min_bytes:
                            pending[0] = 0
            fenced = tuple(ct_red_all[p] for p in fenced_pos)
            ct_tok_next: tuple[jax.Array, ...] = ()
            if use_pipe and ct_tok_prev:
                ct_diffs, t_old = _barrier_pair(ct_diffs, ct_tok_prev[0]) if ct_diffs else (ct_diffs, ct_tok_prev[0])
                if fenced:
                    t_done, fenced = _barrier_pair(jnp.zeros((), jnp.float32), fenced)
                    t_old = t_old + t_done
                ct_tok_next = (*ct_tok_prev[1:], t_old)
            elif fenced and ct_diffs:
                ct_diffs, fenced = _barrier_pair(ct_diffs, fenced)
            for p, v in zip(fenced_pos, fenced, strict=True):
                ct_red_all[p] = v
            return (tuple(ct_red_all), ct_diffs, ct_tok_next if use_pipe else (), None, None, ct_other, None)

        _layer_op.defvjp(_fwd, _bwd)
        out, post_rl, next_toks = _layer_op(
            anchors, d_vals, tok_box[0] if (use_pipe and tok_box is not None) else (), weights, c_vals, o_vals, scale_arr
        )
        if use_pipe and tok_box is not None:
            tok_box[0] = next_toks
        if post_rl and rng_td_box:
            spx.update(module, jax.tree_util.tree_unflatten(rng_td_box[0], list(post_rl)))
        return out

    return _rebind_and_call


def value_and_grad_zero2_streaming(
    loss_fn,
    p_anchor,
    p_full,
    plan: GradSyncPlan,
    *args,
    has_aux: bool = False,
    divisor: float = 1.0,
    pre_scale: jax.Array | None = None,
    allow_int: bool = False,
    pipeline_depth: int = 1,
    barrier_min_bytes: int = _DEFAULT_BARRIER_MIN_BYTES,
    gather_in_remat: bool = False,
    **kwargs,
):
    """Stream reduce-scatter through the VJP. With ``gather_in_remat``, pass local
    parameter shards instead of full weights to gather per layer and microbatch.
    """
    depth = max(0, int(pipeline_depth))
    anc_l, anc_td = jax.tree_util.tree_flatten(p_anchor)
    f0_pos = {i for i, v in enumerate(anc_l) if getattr(v, "dtype", None) == jax.dtypes.float0}
    diff_anc = tuple(v for i, v in enumerate(anc_l) if i not in f0_pos)

    def _rebuild(dl):
        if not f0_pos:
            return jax.tree_util.tree_unflatten(anc_td, list(dl))
        it = iter(dl)
        return jax.tree_util.tree_unflatten(anc_td, [anc_l[i] if i in f0_pos else next(it) for i in range(len(anc_l))])

    def _wrapped(d_anc, pipe_toks):
        rebind_map: dict[int, _Zero2Binding] = {}
        tok_box = [pipe_toks] if depth > 0 else None
        p_stream = wrap_zero2_streaming_params(
            _rebuild(d_anc),
            p_full,
            plan,
            divisor=divisor,
            pre_scale=pre_scale,
            gather_in_remat=gather_in_remat,
            _rebind_map=rebind_map,
        )
        rebinder = _make_zero2_remat_rebinder(
            rebind_map,
            plan,
            divisor=float(divisor),
            pre_scale=pre_scale,
            tok_box=tok_box,
            barrier_min_bytes=barrier_min_bytes,
            gather_in_remat=gather_in_remat,
        )
        with active_remat_module_rebinder(rebinder):
            out = loss_fn(p_stream, *args, **kwargs)
        if tok_box is None:
            return out
        tok_end = functools.reduce(jnp.add, tok_box[0])
        lv = out[0] if has_aux else out
        lv = lv + jnp.asarray(0.0, dtype=lv.dtype) * tok_end.astype(lv.dtype)
        return (lv, out[1]) if has_aux else lv

    if depth == 0:
        val_out, g_diff = jax.value_and_grad(lambda d: _wrapped(d, ()), argnums=0, has_aux=has_aux, allow_int=allow_int)(
            diff_anc
        )
        return val_out, _rebuild(g_diff)
    val_out, (g_diff, g_toks) = jax.value_and_grad(_wrapped, argnums=(0, 1), has_aux=has_aux, allow_int=allow_int)(
        diff_anc, tuple(jnp.zeros((), jnp.float32) for _ in range(depth))
    )
    g_anchor, tok_final = _rebuild(g_diff), functools.reduce(jnp.add, g_toks)
    gl, gtd = jax.tree_util.tree_flatten(g_anchor)
    if inexact := [
        i
        for i, v in enumerate(gl)
        if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact) and v.dtype != jax.dtypes.float0
    ]:
        idx = min(inexact, key=lambda i: int(gl[i].size))
        gl[idx] = gl[idx] + tok_final.astype(gl[idx].dtype)
        g_anchor = jax.tree_util.tree_unflatten(gtd, gl)
    val_out = (
        (val_out[0] + tok_final.astype(val_out[0].dtype), val_out[1])
        if has_aux
        else (val_out + tok_final.astype(val_out.dtype))
    )
    return val_out, g_anchor


def unwrap_value_and_grad_loss_fn(grad_fn: tp.Callable[..., tp.Any]) -> tuple[tp.Callable[..., tp.Any], bool] | None:
    """Extract ``(loss_fn, allow_int)`` from a plain ``jax.value_and_grad(..., has_aux=True)``."""
    fn = grad_fn
    for _ in range(4):
        code, closure = getattr(fn, "__code__", None), getattr(fn, "__closure__", None)
        if code is None or closure is None:
            return None
        fv = dict(zip(code.co_freevars, (c.cell_contents for c in closure), strict=False))
        if getattr(fn, "__qualname__", "") == "value_and_grad.<locals>.value_and_grad_f":
            raw = fv.get("fun")
            return (
                (raw, bool(fv.get("allow_int", False)))
                if (
                    callable(raw)
                    and fv.get("argnums") == 0
                    and fv.get("has_aux") is True
                    and fv.get("holomorphic") is False
                )
                else None
            )
        inner = fv.get("fun")
        if callable(inner) and inner is not fn:
            fn = inner
            continue
        return None
    return None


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
    """Reduce a gradient accumulator PyTree inside ``jax.shard_map``."""
    pspecs = plan.param_pspecs if target_pspecs is None else target_pspecs
    needs = (
        jax.tree_util.tree_map(lambda _: True, plan.grad_acc_needs_leading_axis)
        if reduce_all
        else plan.grad_acc_needs_leading_axis
    )
    dts = jax.tree_util.tree_map(lambda _: None, g_acc) if target_dtypes is None else target_dtypes
    return jax.tree_util.tree_map(
        lambda g, p, need, dt: reduce_grad_leaf_in_shard_map(
            g, p, need, sync_axes=plan.sync_axes, divisor=divisor, target_dtype=dt, squeeze_leading=squeeze_leading
        ),
        g_acc,
        pspecs,
        needs,
        dts,
    )
