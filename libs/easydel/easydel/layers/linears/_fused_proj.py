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

"""Runtime multi-projection fusion with concat-free backward VJP."""

from __future__ import annotations

import functools
import itertools
import math

import jax
import jax.lax as lax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array

from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.layers._gpu_dispatch import _flat_axes, ambient_manual_mesh_state
from easydel.layers.norms import promote_dtype
from easydel.utils import is_inference_mode

from ._linear import ColumnParallelLinear, RowParallelLinear

__all__ = (
    "can_fuse_column_linears",
    "can_fuse_parallel_linears",
    "fused_column_projections_and_split",
    "fused_parallel_projections_and_split",
)

_BLOCK_ATTRS = "bias distributed_matmul output_dtype _spx_pre_hooks _spx_fwd_hooks _spx_contexts _spx_policy".split()


def _active_tp_size(config, x: Array) -> int:
    if config is None:
        try:
            from easydel.operations.runtime import _ACTIVE_OP_CONFIG

            config = _ACTIVE_OP_CONFIG.get()
        except Exception:
            pass
    pa, rm = getattr(config, "partition_axis", None), getattr(config, "mesh", None)
    if rm is not None and (tp_ax := getattr(pa, "tensor_parallel_axis", None)):
        return int(mesh_axis_size(resolve_stage_mesh(rm, arr=x), tp_ax))
    st = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    return int(getattr(getattr(st, "jax_mesh", st), "shape", {}).get("tp", 1)) if st is not None else 1


def can_fuse_parallel_linears(linears, x: Array, *, config=None, tp_size=None, min_tokens=512, allow_fused_layout=False):
    """Return whether ``linears`` can safely run through :func:`fused_parallel_projections_and_split`."""
    if len(linears) < 2 or is_inference_mode() or getattr(x, "ndim", 0) < 2:
        return False
    cls0 = type(linears[0])
    if cls0 not in (ColumnParallelLinear, RowParallelLinear) or math.prod(int(d) for d in x.shape[:-1]) < int(
        min_tokens
    ):
        return False
    if (tp_size and int(tp_size) > 1) or _active_tp_size(config, x) > 1:
        return False
    hidden, ref_sig, ref_row = int(x.shape[-1]), None, None
    for lin in linears:
        k = getattr(getattr(lin, "weight", None), "value", None)
        if type(lin) is not cls0 or lin.use_bias or lin.output_scale != 1.0 or lin.input_cast_mode != "promote":
            return False
        bad_attr = getattr(lin.forward, "_easydel_auto_remat_wrapped", False) or any(
            getattr(lin, a, None) for a in _BLOCK_ATTRS
        )
        bad_lay = lin.layout is not None and not (allow_fused_layout and cls0 is ColumnParallelLinear)
        if bad_attr or bad_lay or spx.quantization.rule_for(lin, "dot_general") is not None:
            return False
        if not isinstance(k, jax.Array) or k.ndim != 2 or int(k.shape[0]) != hidden:
            return False
        if isinstance(k_sh := getattr(k, "sharding", None), NamedSharding):
            ms, sp = getattr(k_sh.mesh, "shape", {}), k_sh.spec
            if cls0 is ColumnParallelLinear and len(sp) >= 2 and any(int(ms.get(a, 1)) > 1 for a in _flat_axes(sp[1])):
                return False
            row = () if not sp else tuple(a for a in _flat_axes(sp[0]) if int(ms.get(a, 1)) > 1)
            if ref_row is not None and row != ref_row:
                return False
            ref_row = row
        prec = tuple(lin.precision) if isinstance(lin.precision, list) else lin.precision
        sig = (jnp.dtype(lin.dtype), prec, jnp.dtype(k.dtype), lin.sharding_layout)
        if ref_sig is not None and sig != ref_sig:
            return False
        ref_sig = sig
    return True


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _fused_multi_dot(x, weights, meta) -> tuple[Array, ...]:
    prec, align, rep_w = meta
    if rep_w:
        weights = tuple(spx.sharding.with_sharding_constraint(w, PartitionSpec(None, None)) for w in weights)
    out_w = tuple(int(w.shape[1]) for w in weights)
    pad = (-sum(out_w)) % align if align > 1 else 0
    parts = (*weights, jnp.zeros((int(weights[0].shape[0]), pad), weights[0].dtype)) if pad else weights
    y = lax.dot_general(x, jnp.concatenate(parts, axis=1), (((x.ndim - 1,), (0,)), ((), ())), precision=prec)
    return tuple(jnp.split(y, list(itertools.accumulate(out_w if pad else out_w[:-1])), axis=-1)[: len(out_w)])


def _fused_multi_dot_bwd(meta, res, cts):
    prec, align, rep_w = meta
    x, weights = res
    b_ax, hidden, rep = tuple(range(x.ndim - 1)), int(x.shape[-1]), PartitionSpec(None, None)
    lw, d_x, d_w, idx, n_g = tuple(int(w.shape[1]) for w in weights), None, [], 0, len(weights)
    while idx < n_g:
        gw, end = lw[idx], idx + 1
        while gw % align == 0 and end < n_g and lw[end] % align == 0 and gw + lw[end] <= hidden:
            gw, end = gw + lw[end], end + 1
        gp = [ct.astype(x.dtype) for ct in cts[idx:end]]
        wp = [spx.sharding.with_sharding_constraint(w, rep) if rep_w else w for w in weights[idx:end]]
        d_dot, w_grp = (gp[0], wp[0]) if len(gp) == 1 else (jnp.concatenate(gp, -1), jnp.concatenate(wp, 1))
        dx_t = lax.dot_general(d_dot, w_grp, (((d_dot.ndim - 1,), (1,)), ((), ())), precision=prec)
        d_x = dx_t if d_x is None else (d_x + dx_t)
        dw_g = lax.dot_general(x, d_dot, ((b_ax, b_ax), ((), ())), precision=prec)
        if end > idx + 1 and rep_w:
            dw_g = spx.sharding.with_sharding_constraint(dw_g, rep)
        dw_s = (dw_g,) if end == idx + 1 else jnp.split(dw_g, list(itertools.accumulate(lw[idx : end - 1])), axis=1)
        d_w.extend(p.astype(w.dtype) for p, w in zip(dw_s, weights[idx:end], strict=True))
        idx = end
    return d_x.astype(x.dtype), tuple(d_w)


_fused_multi_dot.defvjp(lambda x, w, m: (_fused_multi_dot(x, w, m), (x, w)), _fused_multi_dot_bwd)


def fused_parallel_projections_and_split(linears, hidden_states: Array, *, checkpoint_tag=None, pad_align_to=8):
    """Run multiple parallel linear modules as one fused GEMM with concat-free VJP."""
    first = linears[0]
    prom = promote_dtype((hidden_states, *(lin.weight.value for lin in linears)), dtype=first.dtype)
    dot_dt = jnp.result_type(*(a.dtype for a in prom))
    inp, wp = prom[0].astype(dot_dt), tuple(w.astype(dot_dt) for w in prom[1:])
    prec = tuple(first.precision) if isinstance(first.precision, list) else first.precision
    meta = (prec, max(1, int(pad_align_to)), isinstance(first, RowParallelLinear) and not ambient_manual_mesh_state()[0])
    with jax.named_scope(f"easydel/linear/FusedMultiProj/in{first.in_features}/out{sum(int(w.shape[1]) for w in wp)}"):
        parts = _fused_multi_dot(inp, wp, meta)
    return tuple(checkpoint_name(p, name=checkpoint_tag) for p in parts) if checkpoint_tag is not None else parts


can_fuse_column_linears = can_fuse_parallel_linears
fused_column_projections_and_split = fused_parallel_projections_and_split
