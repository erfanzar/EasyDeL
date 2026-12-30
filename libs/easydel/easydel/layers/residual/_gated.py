# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Qwen4-style gated hyper-connections.

The residual state is ``hc_count`` parallel streams kept flat as
``[batch, seq, hc_count * hidden]``. Each sub-layer site owns one
:class:`GatedResidual` module, which performs both sides of the exchange:

**Read.** The flattened streams are normalized (a grouped, zero-centred
RMSNorm: each ``hidden``-sized group separately, scale ``(1 + w)``), mapped
through a silu/sigmoid low-rank bottleneck (``hc_hidden -> hc_lowrank ->
hc_hidden``), and used as an *element-wise* gate on the normed streams. The
gated streams are then averaged, producing the sub-layer input
``[batch, seq, hidden]``.

**Write.** When ``use_combine=True`` the module additionally returns the raw
(normed) streams and ``hc_count`` per-branch scalar gates
(``2 * sigmoid(W inject / hc_count)``). The caller writes the sub-layer output
``y`` back with :func:`inject_streams`: ``streams + (w_i * y)`` per branch.

At the model boundary the same module with ``use_combine=False`` collapses the
streams back to a single hidden sequence -- it *is* the final norm of the
Qwen4-Exp architecture (the checkpoint carries no separate final norm).

Attribute names (``hc_norm``, ``input_mix_weight_down``,
``input_mix_weight_up``, ``block_inject_weight``) match the released
checkpoint exactly so state-dict conversion needs no renaming.
"""

from __future__ import annotations

import functools
import math
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from jaxtyping import Array, DTypeLike, Float

from easydel.utils.helpers import check_bool_flag

from ..linears import (
    ColumnParallelLinear,
    RowParallelLinear,
    can_fuse_parallel_linears,
    fused_parallel_projections_and_split,
)
from ..norms import RMSNorm

__all__ = ("GatedResidual", "can_defer_gated_inject", "expand_streams", "inject_streams")

_TILELANG_GATED_RESIDUAL_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)
_TILELANG_GATED_RESIDUAL_MIN_ROWS: int = 256
_LOWFLOATS = (jnp.bfloat16, jnp.float16)


@functools.lru_cache(maxsize=1)
def _ejkernel_gated_residual_ops():
    """Lazily load public ejkernel gated-residual operation helpers without triggering backend init."""
    try:
        from ejkernel.modules.operations.gated_residual import (
            TILELANG_MAX_HC,
            gated_residual_inject,
            gated_residual_inject_rms_norm,
            gated_residual_mix_mean,
            gated_residual_tilelang_available,
        )

        return (
            gated_residual_mix_mean,
            gated_residual_inject,
            gated_residual_inject_rms_norm,
            gated_residual_tilelang_available,
            int(TILELANG_MAX_HC),
        )
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _batch_and_jvp_tracer_types() -> tuple[type, ...]:
    """Return ``(BatchTracer, JVPTracer)`` classes available in the installed JAX build."""
    tracer_types: list[type] = []
    batch_cls = getattr(getattr(jax, "interpreters", None), "batching", None)
    batch_cls = getattr(batch_cls, "BatchTracer", None)
    if batch_cls is None:
        try:
            from jax._src.interpreters import batching as _jax_batching

            batch_cls = getattr(_jax_batching, "BatchTracer", None)
        except Exception:
            batch_cls = None
    if batch_cls is not None:
        tracer_types.append(batch_cls)

    jvp_cls = getattr(getattr(jax, "interpreters", None), "ad", None)
    jvp_cls = getattr(jvp_cls, "JVPTracer", None)
    if jvp_cls is None:
        try:
            from jax._src.interpreters import ad as _jax_ad

            jvp_cls = getattr(_jax_ad, "JVPTracer", None)
        except Exception:
            jvp_cls = None
    if jvp_cls is not None:
        tracer_types.append(jvp_cls)
    return tuple(tracer_types)


def _is_batch_or_jvp_tracer(*arrays: Array | None) -> bool:
    """Return whether any array is a ``jax.vmap`` ``BatchTracer`` or forward-mode ``JVPTracer``."""
    tracer_types = _batch_and_jvp_tracer_types()
    if not tracer_types:
        return False
    return any(isinstance(arr, tracer_types) for arr in arrays if arr is not None)


def _get_array_sharding(arr: Array | None) -> tp.Any:
    """Return concrete or traced sharding metadata for ``arr``, or ``None``."""
    if arr is None:
        return None
    sharding = getattr(arr, "sharding", None)
    if sharding is not None:
        return sharding
    try:
        return jax.typeof(arr).sharding
    except Exception:
        return getattr(getattr(arr, "aval", None), "sharding", None)


def _sharding_num_devices(sharding: tp.Any) -> int:
    """Return the device count spanned by ``sharding`` (1 when unknown/single)."""
    if sharding is None:
        return 1
    mesh = getattr(sharding, "mesh", None)
    mesh_size = getattr(mesh, "size", None)
    if mesh_size is not None:
        return int(mesh_size)
    num_devices = getattr(sharding, "num_devices", None)
    if num_devices is not None:
        return int(num_devices)
    try:
        device_set = getattr(sharding, "device_set", None)
        if device_set is not None:
            return len(device_set)
    except Exception:
        pass
    return 1


def _normalize_pspec(spec: PartitionSpec, ndim: int) -> PartitionSpec:
    """Pad a ``PartitionSpec`` with trailing ``None`` entries to length ``ndim``."""
    entries = tuple(spec)
    if len(entries) < ndim:
        entries = entries + (None,) * (ndim - len(entries))
    return PartitionSpec(*entries[:ndim])


def _pspec_entry_prod(mesh: tp.Any, entry: tp.Any) -> int:
    """Return the product of mesh axis sizes referenced by a ``PartitionSpec`` entry."""
    if entry is None:
        return 1
    names = entry if isinstance(entry, tuple) else (entry,)
    prod = 1
    mesh_shape = getattr(mesh, "shape", {})
    for nm in names:
        if nm in mesh_shape:
            prod *= int(mesh_shape[nm])
    return prod


def _pspec_axes_in_mesh(mesh: tp.Any, spec: PartitionSpec) -> bool:
    """Return whether every non-``None`` axis name in ``spec`` exists on ``mesh``."""
    mesh_shape = getattr(mesh, "shape", {})
    for entry in spec:
        if entry is None:
            continue
        names = entry if isinstance(entry, tuple) else (entry,)
        for nm in names:
            if nm not in mesh_shape:
                return False
    return True


def _pspec_divides_shape(mesh: tp.Any, spec: PartitionSpec, shape: tuple[int, ...]) -> bool:
    """Return whether every dimension in ``shape`` is divisible by its ``spec`` axis product."""
    for dim, entry in zip(shape, spec, strict=True):
        div = _pspec_entry_prod(mesh, entry)
        if div > 1 and int(dim) % div != 0:
            return False
    return True


def _flatten_axis_names(entry: tp.Any) -> tuple[str, ...]:
    """Flatten a PartitionAxis or logical-axis entry into physical axis names."""
    if entry is None:
        return ()
    if isinstance(entry, str):
        return (entry,)
    if isinstance(entry, (tuple, list)):
        out: list[str] = []
        for item in entry:
            out.extend(_flatten_axis_names(item))
        return tuple(out)
    return ()


def _ep_carries_batch_in_active_context() -> bool:
    """Return whether ``"ep"`` is bound to the activation batch axis in the active scope."""
    try:
        from easydel.operations.runtime import _ACTIVE_OP_CONFIG

        active_cfg = _ACTIVE_OP_CONFIG.get()
    except Exception:
        active_cfg = None
    if active_cfg is not None:
        paxis = getattr(active_cfg, "partition_axis", None)
        if paxis is not None:
            return "ep" in _flatten_axis_names(getattr(paxis, "batch_axis", None))

    try:
        rules = spx.sharding.current_axis_rules()
    except Exception:
        rules = None
    if rules and "batch" in rules:
        return "ep" in _flatten_axis_names(rules["batch"])
    return False


def _resolve_tilelang_gated_sharding(
    *arrays: Array,
    norm_weight: Array | None = None,
) -> tuple[bool, tp.Any, PartitionSpec | None, PartitionSpec | None]:
    """Resolve safe single-device or ``shard_map`` placement for TileLang gated-residual kernels.

    Enforces multi-GPU FSDP/DP/SP/EP/TP safety:

    1. Rejects ``vmap`` ``BatchTracer`` and forward-mode ``JVPTracer`` inputs.
    2. Inside a fully manual ``jax.shard_map``, runs TileLang directly (local).
    3. On a single device, runs TileLang directly.
    4. On a multi-device Explicit mesh (or concrete ``NamedSharding`` arrays),
       verifies every operand's trailing feature axis is unsharded
       (``spec[-1] is None`` — rejecting TP-sharded streams cleanly to XLA),
       optional ``norm_weight`` is replicated on ``D``, and all stream operands
       share the same leading token-axis ``PartitionSpec``.
    5. On a multi-device Auto (GSPMD) mesh, wraps rank >= 3 tensors in
       ``shard_map`` only when active (>1) mesh axes are restricted to
       ``("dp", "fsdp", "ep", "sp")`` (with ``"ep"`` allowed when bound to the
       batch axis) and divide ``(B, S)`` cleanly.
    """
    if _is_batch_or_jvp_tracer(*arrays, norm_weight):
        return False, None, None, None

    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        has_live_auto = any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
        if has_live_auto:
            return False, None, None, None
        return True, None, None, None

    shardings = tuple(_get_array_sharding(arr) for arr in arrays)
    nw_sharding = _get_array_sharding(norm_weight)
    incontext_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    jax_mesh = getattr(incontext_mesh, "jax_mesh", incontext_mesh) if incontext_mesh is not None else None

    max_arr_devs = max(
        max(_sharding_num_devices(sh) for sh in shardings),
        _sharding_num_devices(nw_sharding),
    )
    incontext_size = int(getattr(jax_mesh, "size", 1)) if jax_mesh is not None else 1
    ambient_size = int(getattr(ambient, "size", 1)) if not ambient.empty else 1

    if max_arr_devs <= 1 and incontext_size <= 1 and ambient_size <= 1:
        return True, None, None, None

    active_mesh = jax_mesh if incontext_size > 1 else None
    if active_mesh is None:
        for sh in shardings:
            arr_mesh = getattr(sh, "mesh", None) if isinstance(sh, NamedSharding) else None
            if arr_mesh is not None and int(getattr(arr_mesh, "size", 1)) > 1:
                active_mesh = arr_mesh
                break
    if active_mesh is None and ambient_size > 1:
        active_mesh = ambient
    if active_mesh is None or int(getattr(active_mesh, "size", 1)) <= 1:
        if max_arr_devs > 1:
            return False, None, None, None
        return True, None, None, None

    axis_types = getattr(active_mesh, "axis_types", None)
    axis_names = getattr(active_mesh, "axis_names", ())
    mesh_shape = getattr(active_mesh, "shape", {})
    all_explicit = bool(
        axis_types is not None
        and all(
            at in (AxisType.Explicit, AxisType.Manual)
            for nm, at in zip(axis_names, axis_types, strict=True)
            if int(mesh_shape.get(nm, 1)) > 1
        )
    )
    primary = arrays[0]
    primary_sharding = shardings[0]
    is_concrete_named = (
        isinstance(primary, jax.Array)
        and not isinstance(primary, jax.core.Tracer)
        and isinstance(primary_sharding, NamedSharding)
    )

    if isinstance(primary_sharding, NamedSharding) and (all_explicit or is_concrete_named):
        active_mesh_size = int(getattr(active_mesh, "size", 1))
        row_spec = _normalize_pspec(primary_sharding.spec, primary.ndim)
        if row_spec[-1] is not None or not _pspec_axes_in_mesh(active_mesh, row_spec):
            return False, None, None, None
        if not _pspec_divides_shape(active_mesh, row_spec, primary.shape):
            return False, None, None, None

        for arr, sh in zip(arrays[1:], shardings[1:], strict=True):
            if is_concrete_named and isinstance(arr, jax.Array) and _sharding_num_devices(sh) != active_mesh_size:
                return False, None, None, None
            if not isinstance(sh, NamedSharding):
                return False, None, None, None
            arr_spec = _normalize_pspec(sh.spec, arr.ndim)
            if (
                arr_spec[-1] is not None
                or arr_spec[:-1] != row_spec[:-1]
                or not _pspec_axes_in_mesh(active_mesh, arr_spec)
                or not _pspec_divides_shape(active_mesh, arr_spec, arr.shape)
            ):
                return False, None, None, None

        w_spec = PartitionSpec(None) if norm_weight is not None else None
        if norm_weight is not None:
            if (
                is_concrete_named
                and isinstance(norm_weight, jax.Array)
                and _sharding_num_devices(nw_sharding) != active_mesh_size
            ):
                return False, None, None, None
            if isinstance(nw_sharding, NamedSharding):
                w_norm = _normalize_pspec(nw_sharding.spec, norm_weight.ndim)
                if w_norm[-1] is not None or not _pspec_axes_in_mesh(active_mesh, w_norm):
                    return False, None, None, None
                w_spec = w_norm

        return True, active_mesh, row_spec, w_spec

    all_auto = bool(
        axis_types is None
        or all(
            at == AxisType.Auto for nm, at in zip(axis_names, axis_types, strict=True) if int(mesh_shape.get(nm, 1)) > 1
        )
    )
    if not all_auto or primary.ndim < 3:
        return False, None, None, None

    other_axes = [nm for nm, sz in mesh_shape.items() if int(sz) > 1 and nm not in ("dp", "fsdp", "ep", "sp")]
    if other_axes:
        return False, None, None, None

    has_ep = int(mesh_shape.get("ep", 1)) > 1
    if has_ep and not _ep_carries_batch_in_active_context():
        return False, None, None, None

    batch_candidates = ("dp", "fsdp", "ep") if has_ep else ("dp", "fsdp")
    batch_axes = tuple(nm for nm in batch_candidates if int(mesh_shape.get(nm, 1)) > 1)
    sp_axes = tuple(nm for nm in ("sp",) if int(mesh_shape.get(nm, 1)) > 1)
    b_prod = math.prod(int(mesh_shape[nm]) for nm in batch_axes) if batch_axes else 1
    s_prod = math.prod(int(mesh_shape[nm]) for nm in sp_axes) if sp_axes else 1

    if (b_prod == 1 and s_prod == 1) or int(primary.shape[0]) % b_prod != 0 or int(primary.shape[1]) % s_prod != 0:
        return False, None, None, None

    b_entry: str | tuple[str, ...] | None = (
        batch_axes[0] if len(batch_axes) == 1 else (batch_axes if batch_axes else None)
    )
    s_entry: str | None = sp_axes[0] if len(sp_axes) == 1 else None
    row_spec = PartitionSpec(b_entry, s_entry, *(None,) * (primary.ndim - 2))
    w_spec = PartitionSpec(None) if norm_weight is not None else None
    return True, active_mesh, row_spec, w_spec


def _local_row_count(shape: tuple[int, ...], mesh: tp.Any, row_spec: PartitionSpec | None) -> int:
    """Return local token row count per device after applying ``row_spec[:-1]``."""
    n_rows = math.prod(shape[:-1])
    if mesh is not None and row_spec is not None:
        row_shards = math.prod(_pspec_entry_prod(mesh, entry) for entry in row_spec[:-1])
        return n_rows // max(1, row_shards)
    return n_rows


def _try_gpu_tilelang_mix_mean(up_logits: Array, normed: Array, *, hc_count: int) -> Array | None:
    """Dispatch ``mean_c(sigmoid(up_logits) * normed)`` to TileLang GPU when eligible, else ``None``."""
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    ops = _ejkernel_gated_residual_ops()
    if ops is None:
        return None
    ejkernel_mix_mean, _, _, tl_available, max_hc = ops
    if not tl_available():
        return None
    hc = int(hc_count)
    if (
        up_logits.ndim < 1
        or int(up_logits.size) == 0
        or tuple(int(s) for s in up_logits.shape) != tuple(int(s) for s in normed.shape)
        or not (1 <= hc <= max_hc)
        or int(up_logits.shape[-1]) % hc != 0
        or jnp.dtype(up_logits.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
        or jnp.dtype(normed.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
    ):
        return None

    eligible, mesh, row_spec, _ = _resolve_tilelang_gated_sharding(up_logits, normed)
    if not eligible:
        return None
    if _local_row_count(up_logits.shape, mesh, row_spec) < _TILELANG_GATED_RESIDUAL_MIN_ROWS:
        return None

    return ejkernel_mix_mean(
        up_logits,
        normed,
        hc_count=hc,
        platform="tilelang",
        mesh=mesh,
        in_specs=(row_spec, row_spec) if mesh is not None else None,
        out_specs=row_spec if mesh is not None else None,
    )


def _try_gpu_tilelang_inject(hyper_input: Array, sublayer_output: Array, injection_weights: Array) -> Array | None:
    """Dispatch 3D ``inject_streams`` to TileLang GPU when eligible, else ``None``."""
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    ops = _ejkernel_gated_residual_ops()
    if ops is None:
        return None
    _, ejkernel_inject, _, tl_available, max_hc = ops
    if not tl_available():
        return None
    if (
        hyper_input.ndim < 1
        or sublayer_output.ndim != hyper_input.ndim
        or injection_weights.ndim != hyper_input.ndim
        or int(hyper_input.size) == 0
    ):
        return None
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    if (
        not (1 <= hc <= max_hc)
        or hidden <= 0
        or int(hyper_input.shape[-1]) != hc * hidden
        or tuple(int(s) for s in hyper_input.shape[:-1]) != tuple(int(s) for s in sublayer_output.shape[:-1])
        or tuple(int(s) for s in hyper_input.shape[:-1]) != tuple(int(s) for s in injection_weights.shape[:-1])
        or jnp.dtype(hyper_input.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
        or jnp.dtype(sublayer_output.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
        or jnp.dtype(injection_weights.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
    ):
        return None

    eligible, mesh, row_spec, _ = _resolve_tilelang_gated_sharding(hyper_input, sublayer_output, injection_weights)
    if not eligible:
        return None
    if _local_row_count(hyper_input.shape, mesh, row_spec) < _TILELANG_GATED_RESIDUAL_MIN_ROWS:
        return None

    return ejkernel_inject(
        hyper_input,
        sublayer_output,
        injection_weights,
        platform="tilelang",
        mesh=mesh,
        in_specs=(row_spec, row_spec, row_spec) if mesh is not None else None,
        out_specs=row_spec if mesh is not None else None,
    )


def _try_gpu_tilelang_inject_rms_norm(
    hyper_input: Array,
    sublayer_output: Array,
    injection_weights: Array,
    norm_weight: Array | None,
    *,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    compute_dtype: DTypeLike,
    output_dtype: DTypeLike,
) -> tuple[Array, Array] | None:
    """Dispatch fused ``inject_streams + grouped RMSNorm`` to TileLang GPU when eligible, else ``None``."""
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if isinstance(eps, jax.Array) or isinstance(scale_offset, jax.Array):
        return None
    ops = _ejkernel_gated_residual_ops()
    if ops is None:
        return None
    _, _, ejkernel_inject_rms_norm, tl_available, max_hc = ops
    if not tl_available():
        return None
    if (
        hyper_input.ndim < 1
        or sublayer_output.ndim != hyper_input.ndim
        or injection_weights.ndim != hyper_input.ndim
        or int(hyper_input.size) == 0
    ):
        return None
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    hc_hidden = int(hyper_input.shape[-1])
    if (
        not (1 <= hc <= max_hc)
        or hidden <= 0
        or hc_hidden != hc * hidden
        or tuple(int(s) for s in hyper_input.shape[:-1]) != tuple(int(s) for s in sublayer_output.shape[:-1])
        or tuple(int(s) for s in hyper_input.shape[:-1]) != tuple(int(s) for s in injection_weights.shape[:-1])
        or jnp.dtype(hyper_input.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
        or jnp.dtype(sublayer_output.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
        or jnp.dtype(injection_weights.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
    ):
        return None
    if norm_weight is not None and (
        norm_weight.ndim != 1
        or int(norm_weight.shape[0]) != hc_hidden
        or jnp.dtype(norm_weight.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
    ):
        return None
    comp_dt = jnp.dtype(compute_dtype)
    out_dt = jnp.dtype(output_dtype)
    if comp_dt not in _TILELANG_GATED_RESIDUAL_DTYPES or out_dt not in _TILELANG_GATED_RESIDUAL_DTYPES:
        return None

    eligible, mesh, row_spec, w_spec = _resolve_tilelang_gated_sharding(
        hyper_input,
        sublayer_output,
        injection_weights,
        norm_weight=norm_weight,
    )
    if not eligible:
        return None
    if _local_row_count(hyper_input.shape, mesh, row_spec) < _TILELANG_GATED_RESIDUAL_MIN_ROWS:
        return None

    in_specs = (
        ((row_spec, row_spec, row_spec, w_spec) if norm_weight is not None else (row_spec, row_spec, row_spec))
        if mesh is not None
        else None
    )
    return ejkernel_inject_rms_norm(
        hyper_input,
        sublayer_output,
        injection_weights,
        norm_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        compute_dtype=comp_dt,
        output_dtype=out_dt,
        platform="tilelang",
        mesh=mesh,
        in_specs=in_specs,
        out_specs=(row_spec, row_spec) if mesh is not None else None,
    )


def can_defer_gated_inject(
    sample_streams: Array,
    *,
    hc_count: int | None = None,
    next_has_ple: bool = False,
    output_hidden_states: bool = False,
    is_stage_boundary: bool = False,
) -> bool:
    """Return whether deferring ``inject_streams`` into the next ``GatedResidual`` can fuse on GPU.

    When ``True``, a decoder layer can pass ``(hyper_input, mlp_output, injection)``
    to the next layer's ``attn_hyper_connection.inject_and_forward`` (or the final
    ``hyper_connection_mixer.inject_and_forward(..., return_updated=True)``) so
    the inter-layer writeback and subsequent grouped ``RMSNorm`` execute in a
    single fused TileLang kernel instead of separate ``inject`` + ``rms_norm``
    launches. Disabled automatically for CPU/TPU, ``FORCE_NATIVE_RUNTIME``, PLE
    boundaries, ``output_hidden_states=True``, MPMD stage crossings, TP-sharded
    meshes, small decode/prefill batches (``local_rows < 256``), and ``vmap``/JVP.
    """
    if next_has_ple or output_hidden_states or is_stage_boundary:
        return False
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    ops = _ejkernel_gated_residual_ops()
    if ops is None:
        return False
    _, _, _, tl_available, max_hc = ops
    if not tl_available():
        return False
    if hc_count is not None and not (1 <= int(hc_count) <= max_hc):
        return False
    if (
        sample_streams.ndim < 1
        or int(sample_streams.size) == 0
        or jnp.dtype(sample_streams.dtype) not in _TILELANG_GATED_RESIDUAL_DTYPES
    ):
        return False
    eligible, mesh, row_spec, _ = _resolve_tilelang_gated_sharding(sample_streams)
    if not eligible:
        return False
    return _local_row_count(sample_streams.shape, mesh, row_spec) >= _TILELANG_GATED_RESIDUAL_MIN_ROWS


def expand_streams(
    hidden_states: Float[Array, "batch seq hidden"], hc_count: int
) -> Float[Array, "batch seq hc*hidden"]:
    """Widen a single hidden sequence into ``hc_count`` concatenated streams.

    Args:
        hidden_states: Hidden states ``[batch, seq, hidden]``.
        hc_count: Number of residual streams.

    Returns:
        ``hidden_states`` tiled ``hc_count`` times along the last axis (block
        order ``[x | x | ...]``, matching ``torch.Tensor.repeat(1, 1, hc)``),
        giving ``[batch, seq, hc_count * hidden]``.
    """
    reps = (1,) * (hidden_states.ndim - 1) + (hc_count,)
    return jnp.tile(hidden_states, reps)


def inject_streams(
    hyper_input: Float[Array, "batch seq hc*hidden"],
    sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
    injection_weights: Float[Array, "batch seq hc"],
) -> Float[Array, "batch seq hc*hidden"]:
    """Write a sub-layer output back onto the residual streams.

    Args:
        hyper_input: The streams as returned by :class:`GatedResidual` (the
            *unnormalized* input), ``[batch, seq, hc * hidden]``.
        sublayer_output: Sub-layer output ``[batch, seq, hidden]``, or an
            already-expanded ``sublayer_output * injection_weights`` tensor
            ``[batch, seq, hc, hidden]`` from a sublayer that fused the write
            gate into its backward pass.
        injection_weights: Per-branch scalar gates ``[batch, seq, hc]``.

    Returns:
        Updated streams: ``hyper_input + flatten(w_i * sublayer_output)``.
    """
    if sublayer_output.ndim == hyper_input.ndim + 1:
        return hyper_input + sublayer_output.astype(hyper_input.dtype).reshape(hyper_input.shape)
    tl_out = _try_gpu_tilelang_inject(hyper_input, sublayer_output, injection_weights)
    if tl_out is not None:
        return tl_out
    injection = sublayer_output[..., None, :] * injection_weights[..., None]
    return hyper_input + injection.reshape(hyper_input.shape)


class GatedResidual(spx.Module):
    """Low-rank gated read + scalar-gated write over ``hc_count`` residual streams.

    Attributes:
        hc_norm: Grouped RMSNorm over the flattened streams (each ``hidden``
            group normalized separately, ``(1 + w)`` scale convention).
        input_mix_weight_down: Bottleneck projection ``hc*hidden -> hc_lowrank``.
        input_mix_weight_up: Bottleneck projection ``hc_lowrank -> hc*hidden``.
        block_inject_weight: Per-branch gate projection ``hc*hidden -> hc_count``,
            present only when ``use_combine=True``.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        *,
        use_combine: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
    ) -> None:
        """Build the gated residual module.

        Args:
            hidden_size: Width of each residual stream.
            hc_count: Number of parallel residual streams.
            hc_lowrank: Bottleneck rank of the input mixer.
            eps: RMSNorm epsilon.
            use_combine: When ``False`` the module only computes the read side
                (no ``block_inject_weight``); this is the model-entry/exit
                mixer form.
            dtype: Activation dtype.
            param_dtype: Parameter storage dtype.
            precision: Matmul precision.
            rngs: Random number generators.
        """
        if hc_count <= 1:
            raise ValueError(f"GatedResidual requires hc_count > 1, got {hc_count}.")
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.use_combine = use_combine
        hc_hidden_size = hc_count * hidden_size
        self.hc_hidden_size = hc_hidden_size

        # The reference computes the norm in float32 and casts back; passing
        # dtype=float32 reproduces that exactly while keeping storage at
        # ``param_dtype``.
        self.hc_norm = RMSNorm(
            hc_hidden_size,
            eps=eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=hidden_size,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )
        kernel_init = jax.nn.initializers.normal(0.02)
        self.input_mix_weight_down = RowParallelLinear(
            hc_hidden_size,
            hc_lowrank,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.input_mix_weight_up = ColumnParallelLinear(
            hc_lowrank,
            hc_hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.block_inject_weight = (
            RowParallelLinear(
                hc_hidden_size,
                hc_count,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=kernel_init,
                rngs=rngs,
            )
            if use_combine
            else None
        )

    def _forward_from_normed(
        self,
        hyper_input: Float[Array, "batch seq hc*hidden"],
        normed: Float[Array, "batch seq hc*hidden"],
    ) -> (
        Float[Array, "batch seq hidden"]
        | tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq hc*hidden"], Float[Array, "batch seq hc"]]
    ):
        """Run the low-rank gate projections, mix-mean collapse, and write-gate head from ``normed``."""
        hc, hidden = self.hc_count, self.hidden_size
        inject_logits: Array | None = None
        if self.block_inject_weight is not None and can_fuse_parallel_linears(
            (self.input_mix_weight_down, self.block_inject_weight),
            normed,
        ):
            mix_down_out, inject_logits = fused_parallel_projections_and_split(
                (self.input_mix_weight_down, self.block_inject_weight),
                normed,
            )
        else:
            mix_down_out = self.input_mix_weight_down(normed)
        mix = jax.nn.silu(mix_down_out / hc)
        up_logits = self.input_mix_weight_up(mix)
        mixed_input = _try_gpu_tilelang_mix_mean(up_logits, normed, hc_count=hc)
        if mixed_input is None:
            gated = jax.nn.sigmoid(up_logits).reshape(*up_logits.shape[:-1], hc, hidden) * normed.reshape(
                *normed.shape[:-1], hc, hidden
            )
            mixed_input = jnp.mean(gated, axis=-2)
        if self.block_inject_weight is None:
            return mixed_input
        if inject_logits is None:
            inject_logits = self.block_inject_weight(normed)
        injection_weights = 2.0 * jax.nn.sigmoid(inject_logits / hc)
        return mixed_input, hyper_input, injection_weights

    def forward(
        self, hyper_input: Float[Array, "batch seq hc*hidden"]
    ) -> (
        Float[Array, "batch seq hidden"]
        | tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq hc*hidden"], Float[Array, "batch seq hc"]]
    ):
        """Run the read (and optionally write-gate) side of the exchange.

        Args:
            hyper_input: Flattened residual streams
                ``[batch, seq, hc_count * hidden]``.

        Returns:
            With ``use_combine=False``: just ``mixed_input``
            ``[batch, seq, hidden]``. Otherwise the triple ``(mixed_input,
            hyper_input, injection_weights)`` where ``hyper_input`` is the
            unmodified input (the residual base) and ``injection_weights`` is
            ``[batch, seq, hc_count]`` for :func:`inject_streams`.

        Raises:
            ValueError: If the trailing axis is not ``hc_count * hidden``.
        """
        if hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(f"Expected {self.hc_hidden_size} hyper-connection features, got {hyper_input.shape[-1]}.")
        normed = self.hc_norm(hyper_input)
        return self._forward_from_normed(hyper_input, normed)

    def inject_and_forward(
        self,
        prev_hyper_input: Float[Array, "batch seq hc*hidden"],
        prev_sublayer_output: Float[Array, "batch seq hidden"] | Float[Array, "batch seq hc hidden"],
        prev_injection_weights: Float[Array, "batch seq hc"],
        *,
        return_updated: bool = False,
    ) -> (
        Float[Array, "batch seq hidden"]
        | tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq hc*hidden"]]
        | tuple[Float[Array, "batch seq hidden"], Float[Array, "batch seq hc*hidden"], Float[Array, "batch seq hc"]]
    ):
        """Fuse ``inject_streams`` from the preceding sub-layer with ``self.hc_norm`` and run :meth:`forward`.

        On NVIDIA GPUs with TileLang available (and non-expanded 3D
        ``prev_sublayer_output``), executes ``updated = inject_streams(...)``
        and ``normed = self.hc_norm(updated)`` in a single memory pass in both
        forward and backward (also fusing the ``d_hyper_skip + d_hyper_norm``
        gradient add). Falls back transparently to ``self(inject_streams(...))``
        on TPU/CPU, TP-sharded meshes, or unsupported dtypes/shapes.

        Args:
            prev_hyper_input: Pre-injection streams ``[B, S, hc * hidden]``.
            prev_sublayer_output: Preceding sub-layer output ``[B, S, hidden]``
                (or already-expanded ``[B, S, hc, hidden]``).
            prev_injection_weights: Per-branch scalar gates ``[B, S, hc]``.
            return_updated: When ``True`` and ``self.use_combine`` is ``False``
                (e.g., final ``hyper_connection_mixer``), returns
                ``(mixed_input, updated_hyper_input)`` so the caller preserves
                ``last_stream_state`` without a separate ``inject_streams`` call.
        """
        if prev_hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(
                f"Expected {self.hc_hidden_size} hyper-connection features, got {prev_hyper_input.shape[-1]}."
            )
        if (
            prev_sublayer_output.ndim == prev_hyper_input.ndim
            and isinstance(self.hc_norm, RMSNorm)
            and self.hc_norm.group_size == self.hidden_size
        ):
            updated_dt = jnp.result_type(
                prev_hyper_input.dtype,
                prev_sublayer_output.dtype,
                prev_injection_weights.dtype,
            )
            weight_arr = (
                self.hc_norm.weight.value if (self.hc_norm.with_scale and self.hc_norm.weight is not None) else None
            )
            if self.hc_norm.fp32_scale:
                target = updated_dt if self.hc_norm.output_dtype is None else self.hc_norm.output_dtype
                tl_out_dt = jnp.bfloat16 if target in _LOWFLOATS else target
                tl_comp_dt = jnp.float32
            else:
                tl_comp_dt = self.hc_norm.dtype
                tl_out_dt = updated_dt
            tl_pair = _try_gpu_tilelang_inject_rms_norm(
                prev_hyper_input,
                prev_sublayer_output,
                prev_injection_weights,
                weight_arr,
                eps=self.hc_norm.eps,
                scale_offset=self.hc_norm.scale_offset,
                fp32_scale=self.hc_norm.fp32_scale,
                compute_dtype=tl_comp_dt,
                output_dtype=tl_out_dt,
            )
            if tl_pair is not None:
                hyper_input, normed = tl_pair
                out = self._forward_from_normed(hyper_input, normed)
                if return_updated and not self.use_combine:
                    return out, hyper_input
                return out
        hidden_states = inject_streams(prev_hyper_input, prev_sublayer_output, prev_injection_weights)
        out = self(hidden_states)
        if return_updated and not self.use_combine:
            return out, hidden_states
        return out

    def fused_post_write_gate(
        self,
        hyper_input: Float[Array, "batch seq hc*hidden"],
        injection_weights: Float[Array, "batch seq hc"],
        *,
        mesh: object | None = None,
    ) -> Float[Array, "batch seq hc"] | None:
        """Return ``injection_weights`` when a sublayer may fuse ``output * injection_weights``, else ``None``.

        Sublayers such as :meth:`~easydel.layers.BaseMoeModule.moe_call` can fold the scalar-gated stream
        expansion into their chunked custom-VJP backward so outer layer remat does not replay the sublayer
        forward solely for ``d_injection``. Returns ``None`` on an MPMD pipeline mesh (``pp > 1``).
        """
        if mesh is not None:
            from easydel.infra.sharding import is_mpmd_mesh

            raw_mesh = getattr(mesh, "mesh", mesh)
            if is_mpmd_mesh(raw_mesh):
                return None
        return injection_weights.astype(hyper_input.dtype)
