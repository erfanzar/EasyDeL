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

"""Shared GPU FFI eligibility, sharding-safety, and dispatch helpers for EasyDeL layers."""

from __future__ import annotations

import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import AxisType, NamedSharding
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array
from spectrax import common_types

from easydel.infra.sharding import is_mpmd_mesh, mesh_axis_size, resolve_stage_mesh
from easydel.utils.helpers import check_bool_flag

GPU_FLOAT_DTYPES: tp.Final = frozenset((jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)))
_FFI_PROBES = (
    ("ejkernel.callib._cute_ffi", "has_cute_ffi_support"),
    ("ejkernel.callib._tilelang_ffi", "has_tilelang_ffi_support"),
)


def is_gpu_float(*arrs: object) -> bool:
    return all(a is None or jnp.dtype(getattr(a, "dtype", a)) in GPU_FLOAT_DTYPES for a in arrs)


def is_batch_or_jvp_tracer(*arrays: object) -> bool:
    try:
        from jax._src.interpreters import ad, batching

        return any(isinstance(a, (batching.BatchTracer, ad.JVPTracer)) for a in arrays if a is not None)
    except Exception:
        return False


def has_gpu_ffi_support(*, cute: bool = True, tilelang: bool = True) -> bool:
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    for ok, (mod, fn) in zip((cute, tilelang), _FFI_PROBES, strict=True):
        try:
            if ok and getattr(__import__(mod, fromlist=(fn,)), fn)():
                return True
        except Exception:
            pass
    return False


def ambient_manual_mesh_state() -> tuple[bool, bool]:
    amb = jax.sharding.get_abstract_mesh()
    if amb.empty or not amb.manual_axes:
        return False, True
    return True, not any(int(amb.shape[n]) > 1 for n in amb.axis_names if n not in amb.manual_axes)


def array_sharding(arr: object) -> tp.Any:
    if arr is None or (sh := getattr(arr, "sharding", None)) is not None:
        return None if arr is None else sh
    try:
        return jax.typeof(arr).sharding
    except Exception:
        return getattr(getattr(arr, "aval", None), "sharding", None)


def _sh_devs(sh: tp.Any) -> int:
    nd = None if sh is None else (getattr(getattr(sh, "mesh", None), "size", None) or getattr(sh, "num_devices", None))
    return 1 if sh is None else (int(nd) if nd is not None else len(getattr(sh, "device_set", (1,))))


def _flat_axes(e: tp.Any) -> tuple[str, ...]:
    if isinstance(e, str):
        return (e,)
    return tuple(a for x in e for a in _flat_axes(x)) if isinstance(e, (tuple, list)) else ()


def pspec_entry_prod(mesh: tp.Any, entry: tp.Any) -> int:
    ms, names = getattr(mesh, "shape", {}), _flat_axes(entry)
    return math.prod(int(ms[n]) for n in names if n in ms) if names else 1


def _mesh_axis_mode(mesh: tp.Any, allowed: tuple[AxisType, ...]) -> bool:
    ats, names, ms = getattr(mesh, "axis_types", None), getattr(mesh, "axis_names", ()), getattr(mesh, "shape", {})
    return ats is not None and all(at in allowed for n, at in zip(names, ats, strict=True) if int(ms.get(n, 1)) > 1)


def _explicit_spec(mesh: tp.Any, arr: object, ndim: int | None = None) -> tuple[bool, Ps | None]:
    sh = array_sharding(arr)
    if not isinstance(sh, NamedSharding) or sh.mesh.empty:
        return False, None
    conc = isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer)
    if not (conc or _mesh_axis_mode(mesh, (AxisType.Explicit, AxisType.Manual))):
        return False, None
    if conc and _sh_devs(sh) != int(getattr(mesh, "size", 1)):
        return True, None
    ms, k = getattr(mesh, "shape", {}), (arr.ndim if ndim is None else ndim)
    spec = Ps(*(tuple(sh.spec)[:k] + (None,) * max(0, k - len(sh.spec))))
    shape = getattr(arr, "shape", ())
    ok = all(n in ms for x in spec for n in _flat_axes(x)) and all(
        (d := pspec_entry_prod(mesh, x)) <= 1 or int(s) % d == 0 for s, x in zip(shape, spec, strict=True)
    )
    return True, (spec if ok else None)


def ep_carries_batch_in_active_context() -> bool:
    """Return whether ``"ep"`` is explicitly bound to the batch axis (``False`` by default)."""
    try:
        from easydel.operations.runtime import _ACTIVE_OP_CONFIG

        if (pa := getattr(_ACTIVE_OP_CONFIG.get(), "partition_axis", None)) is not None:
            return "ep" in _flat_axes(getattr(pa, "batch_axis", None))
    except Exception:
        pass
    try:
        rules = spx.sharding.current_axis_rules()
        return "ep" in _flat_axes(rules["batch"]) if (rules and "batch" in rules) else False
    except Exception:
        return False


def resolve_gpu_mesh(*arrays: Array | None, config: tp.Any = None) -> tuple[bool, tp.Any]:
    is_man, all_man = ambient_manual_mesh_state()
    if is_man:
        return all_man, None
    rm, ref = getattr(config, "mesh", None), next((a for a in arrays if a is not None), None)
    cur = spx.get_incontext_mesh(raise_error=False)
    st = resolve_stage_mesh(rm, arr=ref) if rm is not None else spx.get_current_stage_mesh(cur, raise_error=False)
    cands = [getattr(st, "jax_mesh", st) if st is not None else None]
    cands.extend(sh.mesh for a in arrays if isinstance(sh := array_sharding(a), NamedSharding))
    cands.append(None if (amb := jax.sharding.get_abstract_mesh()).empty else amb)
    for c in cands:
        if c is not None and int(getattr(c, "size", 1)) > 1:
            return True, c
    return (False, None) if max((_sh_devs(array_sharding(a)) for a in arrays), default=1) > 1 else (True, None)


def resolve_gpu_row_sharding(*arrays: Array, weight: Array | None = None, min_rows: int = 0):
    fail = (False, None, None, None)
    can_run, mesh = (False, None) if is_batch_or_jvp_tracer(*arrays, weight) else resolve_gpu_mesh(*arrays, weight)
    if not can_run:
        return fail
    p, n_rows = arrays[0], math.prod(int(d) for d in arrays[0].shape[:-1])
    if mesh is None:
        return (True, None, None, None) if n_rows >= min_rows else fail
    used_exp, rspec = _explicit_spec(mesh, p)
    wspec = Ps(None) if weight is not None else None
    if used_exp:
        specs = [rspec, *(_explicit_spec(mesh, a)[1] for a in arrays[1:])]
        if any(s is None or s[-1] is not None or s[:-1] != rspec[:-1] for s in specs):
            return fail
        if weight is not None and (ew := _explicit_spec(mesh, weight))[0]:
            if ew[1] is None or ew[1][-1] is not None:
                return fail
            wspec = ew[1]
    else:
        ms = getattr(mesh, "shape", {})
        auto = getattr(mesh, "axis_types", None) is None or _mesh_axis_mode(mesh, (AxisType.Auto,))
        has_ep = int(ms.get("ep", 1)) > 1
        if not auto or p.ndim < 3 or any(int(sz) > 1 and n not in ("dp", "fsdp", "ep", "sp") for n, sz in ms.items()):
            return fail
        if has_ep and not ep_carries_batch_in_active_context():
            return fail
        b_ax = tuple(n for n in (("dp", "fsdp", "ep") if has_ep else ("dp", "fsdp")) if int(ms.get(n, 1)) > 1)
        s_ax = "sp" if int(ms.get("sp", 1)) > 1 else None
        bp, sp = (math.prod(int(ms[n]) for n in b_ax) if b_ax else 1), (int(ms["sp"]) if s_ax else 1)
        if (bp == 1 and sp == 1) or int(p.shape[0]) % bp or int(p.shape[1]) % sp:
            return fail
        rspec = Ps((b_ax[0] if len(b_ax) == 1 else (b_ax or None)), s_ax, *(None,) * (p.ndim - 2))
    div = max(1, math.prod(pspec_entry_prod(mesh, e) for e in rspec[:-1]))
    return (True, mesh, rspec, wspec) if (n_rows // div) >= min_rows else fail


def dispatch_gpu_row_op(op_name: str, operands: tuple[Array, ...], **kw):
    w, min_r, n_out = kw.pop("weight", None), kw.pop("min_rows", 256), kw.pop("out_count", 1)
    p_none, args_ov = kw.pop("pass_none_weight", False), kw.pop("args_override", None)
    ok, mesh, rspec, wspec = resolve_gpu_row_sharding(*operands, weight=w, min_rows=min_r)
    if not ok:
        return None
    from easydel.operations import resolve_operation

    in_sp = (*([rspec] * len(operands)), *((wspec,) if w is not None else ())) if mesh is not None else None
    out_sp = (rspec if n_out == 1 else (rspec,) * n_out) if mesh is not None else None
    args = args_ov if args_ov is not None else ((*operands, w) if (w is not None or p_none) else operands)
    return resolve_operation(op_name)(*args, mesh=mesh, in_specs=in_sp, out_specs=out_sp, **kw)


def gpu_qsa_sharding(q_arr: Array, k_arr: Array, *, allow_heads: bool = False, idx_heads: int = 1):
    """Return ``(shard_kwargs_or_None, q_axis_or_None)`` for QSA sparse-attention or block-topk kernels."""
    can_run, mesh = resolve_gpu_mesh(q_arr, k_arr)
    if not can_run or mesh is None:
        return (None, None) if not can_run else ({}, None)
    batch, q_len, nh = (int(d) for d in q_arr.shape[:3])
    nkv = int(k_arr.shape[2]) if allow_heads else 1
    used_exp, qs = _explicit_spec(mesh, q_arr, 4)
    if used_exp:
        ks = _explicit_spec(mesh, k_arr)[1] or (None,) * k_arr.ndim
        if qs is None or qs[3] or ks[1] or ks[-1] or ks[0] not in (None, qs[0]):
            return None, None
        b_ax, q_ax, h_ax = qs[0], qs[1], qs[2]
        if (h_ax is not None and (not allow_heads or ks[2] != h_ax)) or (allow_heads and h_ax is None and ks[2]):
            return None, None
    else:
        ms = dict(mesh.shape)
        df = tuple(n for n in ("dp", "fsdp") if int(ms.get(n, 1)) > 1)
        dp_p = math.prod(int(ms[n]) for n in df) if df else 1
        b_ax = (df[0] if len(df) == 1 else df) if (df and batch % dp_p == 0) else None
        b_ax = b_ax or next((n for n in df if batch % int(ms[n]) == 0), None)
        h_ax = "tp" if (allow_heads and int(ms.get("tp", 1)) > 1) else None
        q_ax = "sp" if (sp := int(ms.get("sp", 1))) > 1 and q_len % sp == 0 else None
    if h_ax is not None:
        hs = pspec_entry_prod(mesh, h_ax)
        if nh % hs or nkv % hs or (nh // hs) % (nkv // hs) or (idx_heads != 1 and idx_heads % hs):
            return None, None
    bq, bk = Ps(b_ax, q_ax), Ps(b_ax, None)
    if allow_heads:
        ih = None if (h_ax is None or idx_heads == 1) else h_ax
        qp, kp, ip = Ps(b_ax, q_ax, h_ax, None), Ps(b_ax, None, h_ax, None), Ps(b_ax, ih, q_ax, None)
        return dict(mesh=mesh, in_specs=(qp, kp, kp, ip, ip, ip, bq, bk, bq, bk, bq, bk), out_specs=qp), q_ax
    op, q4, k3 = Ps(b_ax, q_ax, None), Ps(b_ax, q_ax, None, None), Ps(b_ax, None, None)
    return dict(mesh=mesh, in_specs=(q4, k3, bk, bk, bq, bq, bk, bq), out_specs=(op, op)), q_ax


def resolve_gpu_ce_sharding(paxis: tp.Any, ce_mesh: tp.Any, ndim: int, leading: tuple[int, ...]):
    if paxis is None or ce_mesh is None or getattr(ce_mesh, "size", 1) <= 1 or ndim not in (2, 3):
        return None, None, None
    # The outer shard_map already partitioned the tokens, even when the local
    # batch happens to be divisible by the number of ranks a second time.
    if ambient_manual_mesh_state()[0]:
        return None, None, None
    rm, pm = getattr(ce_mesh, "jax_mesh", ce_mesh), spx.PartitionManager(paxis=paxis)
    axes = [common_types.BATCH, common_types.LENGTH] if ndim == 3 else [common_types.BATCH]
    tok = pm.resolve(axes, common_types.MODE_TRAIN)
    voc = pm.resolve([*axes, common_types.VOCAB], common_types.MODE_TRAIN)
    divs = [max(pspec_entry_prod(rm, e), 1) for e in tok]
    if pspec_entry_prod(rm, voc[-1]) > 1 or len(tok) != len(leading) or not any(d > 1 for d in divs):
        return None, None, None
    if any(int(leading[i]) % divs[i] for i in range(len(divs))):
        return None, None, None
    return rm, (Ps(*tok, None), tok, tok), tok


def resolve_gpu_conv_sharding(x: Array, config: tp.Any = None, **kw):
    """Resolve ``(can_use_ffi, mesh, in_specs, out_specs, platform)`` for GPU ``causal_conv1d``."""
    fail = (False, None, None, None, "xla")
    bsz, weight, seg = int(kw.get("batch_size") or x.shape[0]), kw.get("weight"), kw.get("segment_ids")
    ch_sh, rm = bool(kw.get("allow_channel_shard")), getattr(config, "mesh", None)
    if is_batch_or_jvp_tracer(x, weight, seg) or (rm is not None and is_mpmd_mesh(rm)):
        return fail
    can_run, mesh = resolve_gpu_mesh(x, weight, seg, config=config)
    if not can_run or mesh is None:
        return fail if not can_run else (True, None, None, None, None)
    b_ax = c_ax = None
    used_exp, xs = _explicit_spec(mesh, x, 3)
    if used_exp:
        if xs is not None and xs[1] is None and (ch_sh or xs[2] is None):
            b_ax, c_ax = xs[0], (xs[2] if ch_sh else None)
            ws = _explicit_spec(mesh, weight)[1] if weight is not None else None
            ss = _explicit_spec(mesh, seg, 2)[1] if seg is not None else None
            if (ws and (ws[0] or ws[1] or ws[2] not in (None, c_ax))) or (ss and (ss[1] or ss[0] not in (None, b_ax))):
                return fail
    elif (res := getattr(config, "runtime_sharding_resolver", None)) is not None:
        if (st := resolve_stage_mesh(rm, arr=x) if rm is not None else mesh) is not None:
            hs = res.with_mesh(st).resolve(dynamic_axes=common_types.HiddenStateSharding, shape=x.shape)
            if len(hs) == 3 and int(mesh_axis_size(st, hs[1])) <= 1:
                bs, cs = int(mesh_axis_size(st, hs[0])), int(mesh_axis_size(st, hs[2]))
                if ch_sh and (bs <= 1 or bsz % bs == 0) and (cs <= 1 or int(x.shape[-1]) % cs == 0):
                    b_ax, c_ax = (hs[0] if bs > 1 else None), (hs[2] if cs > 1 else None)
                elif not ch_sh and bs > 1 and cs <= 1 and bsz % bs == 0 and bs == int(getattr(mesh, "size", 1)):
                    b_ax = hs[0]
    if b_ax is None and c_ax is None:
        return fail
    x_ps = Ps(b_ax, None, c_ax)
    in_sp = (x_ps, Ps(c_ax, None), Ps(c_ax), Ps(b_ax, c_ax, None), Ps(b_ax, None))
    return True, mesh, in_sp, ((x_ps, Ps(b_ax, c_ax, None)) if kw.get("want_state") else x_ps), None


def dispatch_gpu_conv1d(x: Array, w_cw: Array, bias=None, conv_state=None, segment_ids=None, **kw):
    """Run registered GPU ``causal_conv1d`` (or ``causal_conv1d_split3``) when SP-free and sharding-safe."""
    from easydel.infra.sequence_packing import resolve_sp_halo_context

    if not has_gpu_ffi_support(cute=False, tilelang=True) or not is_gpu_float(x):
        return None
    config, sp_axis, split3 = kw.pop("config", None), kw.pop("sp_axis", "sp"), kw.pop("split3", None)
    raw_w, ch_sh, req_ok = kw.pop("raw_weight", None), kw.pop("allow_channel_shard", False), kw.pop("require_ok", False)
    halo = max(0, (int(w_cw.shape[-1]) - 1) * int(kw.get("dilation", 1)))
    extra = ((segment_ids, 1),) if segment_ids is not None else ()
    _, active_sp, _, _ = resolve_sp_halo_context(
        x, int(x.shape[1]), halo, seq_dim=1, sp_axis=sp_axis, extra_seq_arrays=extra
    )
    if active_sp is not None:
        return None
    from easydel.operations import resolve_operation

    w_in = w_cw if is_gpu_float(w_cw) else w_cw.astype(jnp.float32)
    if split3 is not None:
        a, b, c = jnp.split(x, split3, axis=-1)
        _, cm, ins, outs, cp = resolve_gpu_conv_sharding(a, config)
        op = resolve_operation("causal_conv1d_split3")
        return op(a, b, c, w_in, bias, segment_ids, platform=cp, mesh=cm, in_specs=ins, out_specs=outs, **kw)
    ws = bool(kw.get("return_conv_state"))
    ok, cm, ins, outs, cp = resolve_gpu_conv_sharding(
        x, config, want_state=ws, weight=raw_w, segment_ids=segment_ids, allow_channel_shard=ch_sh
    )
    if req_ok and not ok:
        return None
    op = resolve_operation("causal_conv1d")
    return op(x, w_in, bias, conv_state, segment_ids, platform=cp, mesh=cm, in_specs=ins, out_specs=outs, **kw)
