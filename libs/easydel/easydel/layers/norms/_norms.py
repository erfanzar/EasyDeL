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

"""Normalization layers (RMSNorm, RMSNormGated, LayerNorm, BatchNorm, ExpertRMSNorm) and helpers."""

from __future__ import annotations

import collections.abc
import functools
import math
import types
import typing as tp

import jax
import spectrax as spx
from jax import lax
from jax import numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from jaxtyping import Array, DTypeLike, Float
from spectrax import common_types
from spectrax.common_types import Replicated

from easydel.infra.sharding import TensorLayout, moe_fsdp_shard_expert_weights_enabled, sharding_for_layout
from easydel.utils.helpers import check_bool_flag

Axes = int | tp.Sequence[int]
Initializer = jax.nn.initializers.Initializer
PromoteDtypeFn = tp.Callable[..., tuple]

lowfloats = [
    jnp.float4_e2m1fn,
    jnp.float8_e4m3b11fnuz,
    jnp.float8_e4m3fn,
    jnp.float8_e4m3fnuz,
    jnp.float8_e5m2fnuz,
    jnp.float8_e5m2,
    jnp.float8_e3m4,
    jnp.float8_e4m3,
    jnp.float8_e8m0fnu,
]

_TILELANG_NORM_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@functools.lru_cache(maxsize=1)
def _ejkernel_rms_norm_ops():
    """Lazily load ejkernel RMSNorm operation helpers without triggering backend init."""
    try:
        from ejkernel.modules.operations.rms_norm import (
            TILELANG_MAX_DIM,
            rms_norm_tilelang_available,
        )
        from ejkernel.modules.operations.rms_norm import (
            rms_norm as ejkernel_rms_norm,
        )
        from ejkernel.modules.operations.rms_norm import (
            rms_norm_gated as ejkernel_rms_norm_gated,
        )

        return ejkernel_rms_norm, ejkernel_rms_norm_gated, rms_norm_tilelang_available, int(TILELANG_MAX_DIM)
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
    """Return whether ``"ep"`` is bound to the activation batch axis in the active scope.

    Checks EasyDeL's active operation config (set by ``EasyDeLBaseModule.__call__``)
    first, then SpectraX's active ``logical_axis_rules``. When neither context is
    active (a standalone multi-device Auto mesh call with ``ep > 1``), returns
    ``True`` so callers with batch-divisible ``ep`` meshes still use TileLang.
    """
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
    return True


def _resolve_tilelang_norm_sharding(
    x: Array,
    weight: Array | None = None,
    gate: Array | None = None,
) -> tuple[bool, tp.Any, PartitionSpec | None, PartitionSpec | None, PartitionSpec | None]:
    """Resolve safe single-device / ``shard_map`` placement for TileLang GPU norms.

    Custom TVM-FFI calls cannot be automatically GSPMD-partitioned without
    ``jax.shard_map``. This helper enforces multi-GPU FSDP/DP/EP/SP/TP safety:

    1. Rejects ``jax.vmap`` ``BatchTracer`` and forward-mode ``JVPTracer``
       inputs (TVM-FFI ``custom_vjp`` kernels have no vmap or jvp rules).
    2. Inside a fully manual ``jax.shard_map``, runs TileLang directly (local).
       Inside a partial ``shard_map`` with remaining live auto axes, falls back
       to XLA.
    3. On a single device (or 1-device mesh), runs TileLang directly.
    4. On a multi-device Explicit mesh (or concrete ``NamedSharding`` arrays),
       verifies the trailing ``D`` axis is unsharded (``spec[-1] is None``),
       ``weight`` is replicated on ``D``, and ``gate`` matches ``x``'s spec,
       then returns explicit ``shard_map`` specs.
    5. On a multi-device Auto (GSPMD) mesh, wraps rank >= 3 activations in
       ``shard_map`` ONLY when active (>1) mesh axes are restricted to
       ``("dp", "fsdp", "ep", "sp")`` (with ``"ep"`` allowed when it carries
       batch in the active config/rules or standalone mesh) and divide ``(B, S)``
       cleanly; whenever ``tp`` is active, ``ep`` is non-batch, or shapes are
       not divisible, falls back safely to XLA.

    Returns:
        Tuple ``(eligible, mesh, x_spec, gate_spec, weight_spec)``. When
        ``eligible`` is ``True`` and ``mesh`` is ``None``, invoke TileLang
        directly without ``shard_map``.
    """
    if _is_batch_or_jvp_tracer(x, weight, gate):
        return False, None, None, None, None

    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        has_live_auto = any(int(ambient.shape[nm]) > 1 for nm in ambient.axis_names if nm not in ambient.manual_axes)
        if has_live_auto:
            return False, None, None, None, None
        return True, None, None, None, None

    x_sharding = _get_array_sharding(x)
    w_sharding = _get_array_sharding(weight)
    g_sharding = _get_array_sharding(gate)

    incontext_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    jax_mesh = getattr(incontext_mesh, "jax_mesh", incontext_mesh) if incontext_mesh is not None else None
    x_mesh = getattr(x_sharding, "mesh", None) if isinstance(x_sharding, NamedSharding) else None

    max_arr_devs = max(
        _sharding_num_devices(x_sharding),
        _sharding_num_devices(w_sharding),
        _sharding_num_devices(g_sharding),
    )
    incontext_size = int(getattr(jax_mesh, "size", 1)) if jax_mesh is not None else 1
    ambient_size = int(getattr(ambient, "size", 1)) if not ambient.empty else 1

    if max_arr_devs <= 1 and incontext_size <= 1 and ambient_size <= 1:
        return True, None, None, None, None

    # Resolve the active multi-device mesh, preferring concrete jax.sharding.Mesh.
    active_mesh = jax_mesh if incontext_size > 1 else None
    if active_mesh is None and x_mesh is not None and int(getattr(x_mesh, "size", 1)) > 1:
        active_mesh = x_mesh
    if active_mesh is None and ambient_size > 1:
        active_mesh = ambient
    if active_mesh is None or int(getattr(active_mesh, "size", 1)) <= 1:
        if max_arr_devs > 1:
            return False, None, None, None, None
        return True, None, None, None, None

    # Check whether x carries an authoritative Explicit or concrete NamedSharding.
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
    is_concrete_named = (
        isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) and isinstance(x_sharding, NamedSharding)
    )

    if isinstance(x_sharding, NamedSharding) and (all_explicit or is_concrete_named):
        active_mesh_size = int(getattr(active_mesh, "size", 1))
        x_spec = _normalize_pspec(x_sharding.spec, x.ndim)
        if x_spec[-1] is not None or not _pspec_axes_in_mesh(active_mesh, x_spec):
            return False, None, None, None, None
        if not _pspec_divides_shape(active_mesh, x_spec, x.shape):
            return False, None, None, None, None

        w_spec = PartitionSpec(None) if weight is not None else None
        if weight is not None:
            if (
                is_concrete_named
                and isinstance(weight, jax.Array)
                and _sharding_num_devices(w_sharding) != active_mesh_size
            ):
                return False, None, None, None, None
            if isinstance(w_sharding, NamedSharding):
                w_norm = _normalize_pspec(w_sharding.spec, weight.ndim)
                if w_norm[-1] is not None or not _pspec_axes_in_mesh(active_mesh, w_norm):
                    return False, None, None, None, None
                w_spec = w_norm

        g_spec = x_spec if gate is not None else None
        if gate is not None:
            if (
                is_concrete_named
                and isinstance(gate, jax.Array)
                and _sharding_num_devices(g_sharding) != active_mesh_size
            ):
                return False, None, None, None, None
            if isinstance(g_sharding, NamedSharding):
                g_norm = _normalize_pspec(g_sharding.spec, gate.ndim)
                if g_norm != x_spec or not _pspec_axes_in_mesh(active_mesh, g_norm):
                    return False, None, None, None, None
                g_spec = g_norm

        return True, active_mesh, x_spec, g_spec, w_spec

    # Auto (GSPMD) multi-device mesh: only shard_map when active axes are pure
    # row-sharding ("dp", "fsdp", "ep", "sp") and divide (B, S) cleanly on rank >= 3.
    # Every active mesh axis (size > 1) must appear in ``x_spec`` so ``shard_map``
    # VJP reduces ``d_weight`` across disjoint row partitions without duplicating
    # gradients. Include ``"ep"`` in ``batch_axes`` only when the active EasyDeL
    # config / logical axis rules bind ``"ep"`` to the batch axis
    # (``moe_ep_carries_batch=True``), or on a standalone mesh with no active
    # config/rules context.
    all_auto = bool(
        axis_types is None
        or all(
            at == AxisType.Auto for nm, at in zip(axis_names, axis_types, strict=True) if int(mesh_shape.get(nm, 1)) > 1
        )
    )
    if not all_auto or x.ndim < 3:
        return False, None, None, None, None

    other_axes = [nm for nm, sz in mesh_shape.items() if int(sz) > 1 and nm not in ("dp", "fsdp", "ep", "sp")]
    if other_axes:
        return False, None, None, None, None

    has_ep = int(mesh_shape.get("ep", 1)) > 1
    if has_ep and not _ep_carries_batch_in_active_context():
        return False, None, None, None, None

    batch_candidates = ("dp", "fsdp", "ep") if has_ep else ("dp", "fsdp")
    batch_axes = tuple(nm for nm in batch_candidates if int(mesh_shape.get(nm, 1)) > 1)
    sp_axes = tuple(nm for nm in ("sp",) if int(mesh_shape.get(nm, 1)) > 1)
    b_prod = math.prod(int(mesh_shape[nm]) for nm in batch_axes) if batch_axes else 1
    s_prod = math.prod(int(mesh_shape[nm]) for nm in sp_axes) if sp_axes else 1

    if (b_prod == 1 and s_prod == 1) or int(x.shape[0]) % b_prod != 0 or int(x.shape[1]) % s_prod != 0:
        return False, None, None, None, None

    b_entry: str | tuple[str, ...] | None = (
        batch_axes[0] if len(batch_axes) == 1 else (batch_axes if batch_axes else None)
    )
    s_entry: str | None = sp_axes[0] if len(sp_axes) == 1 else None
    x_spec = PartitionSpec(b_entry, s_entry, *(None,) * (x.ndim - 2))
    g_spec = x_spec if gate is not None else None
    w_spec = PartitionSpec(None) if weight is not None else None
    return True, active_mesh, x_spec, g_spec, w_spec


_TILELANG_RMS_NORM_GATED_MIN_ROWS: int = 4096


def _try_gpu_tilelang_rms_norm_gated(
    x: Array,
    gate: Array | None,
    weight: Array,
    *,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> Array | None:
    """Dispatch ``_rmsnorm_gated_fn`` to TileLang GPU when ``local_n_rows >= 4096``, else ``None``."""
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if isinstance(eps, jax.Array):
        return None
    ops = _ejkernel_rms_norm_ops()
    if ops is None:
        return None
    _ejkernel_rms_norm, ejkernel_rms_norm_gated, tl_available, max_dim = ops
    if not tl_available():
        return None
    if x.ndim < 1 or int(x.size) == 0:
        return None
    dim = int(x.shape[-1])
    if not (1 <= dim <= max_dim) or activation not in ("silu", "sigmoid"):
        return None
    if n_groups <= 0 or dim % n_groups != 0:
        return None
    if weight.ndim != 1 or int(weight.shape[0]) != dim:
        return None
    if jnp.dtype(x.dtype) not in _TILELANG_NORM_DTYPES or jnp.dtype(weight.dtype) not in _TILELANG_NORM_DTYPES:
        return None
    if gate is not None and (gate.shape != x.shape or jnp.dtype(gate.dtype) not in _TILELANG_NORM_DTYPES):
        return None

    eligible, mesh, x_spec, g_spec, w_spec = _resolve_tilelang_norm_sharding(x, weight=weight, gate=gate)
    if not eligible:
        return None

    n_rows = int(x.size) // dim
    if mesh is not None and x_spec is not None:
        row_shards = math.prod(_pspec_entry_prod(mesh, entry) for entry in x_spec[:-1])
        local_n_rows = n_rows // max(1, row_shards)
    else:
        local_n_rows = n_rows
    if local_n_rows < _TILELANG_RMS_NORM_GATED_MIN_ROWS:
        return None

    in_specs = ((x_spec, w_spec) if gate is None else (x_spec, g_spec, w_spec)) if mesh is not None else None
    return ejkernel_rms_norm_gated(
        x,
        gate,
        weight,
        eps=float(eps),
        activation=tp.cast(tp.Literal["silu", "sigmoid"], activation),
        n_groups=int(n_groups),
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        platform="tilelang",
        mesh=mesh,
        in_specs=in_specs,
        out_specs=x_spec if mesh is not None else None,
    )


def _try_gpu_tilelang_rms_norm(
    x: Array,
    weight: Array | None,
    *,
    eps: float,
    scale_offset: float,
    group_size: int | None,
    fp32_scale: bool,
    compute_dtype: DTypeLike,
    output_dtype: DTypeLike,
) -> Array | None:
    """Dispatch ``RMSNorm.forward`` to TileLang GPU when ``local_n_rows >= 4096``, else ``None``."""
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if isinstance(eps, jax.Array) or isinstance(scale_offset, jax.Array):
        return None
    ops = _ejkernel_rms_norm_ops()
    if ops is None:
        return None
    ejkernel_rms_norm, _, tl_available, max_dim = ops
    if not tl_available():
        return None
    if x.ndim < 1 or int(x.size) == 0:
        return None
    dim = int(x.shape[-1])
    if not (1 <= dim <= max_dim):
        return None
    if group_size is not None and (int(group_size) <= 0 or dim % int(group_size) != 0):
        return None
    if jnp.dtype(x.dtype) not in _TILELANG_NORM_DTYPES:
        return None
    if weight is not None and (
        weight.ndim != 1 or int(weight.shape[0]) != dim or jnp.dtype(weight.dtype) not in _TILELANG_NORM_DTYPES
    ):
        return None
    comp_dt = jnp.dtype(compute_dtype)
    out_dt = jnp.dtype(output_dtype)
    if comp_dt not in _TILELANG_NORM_DTYPES or out_dt not in _TILELANG_NORM_DTYPES:
        return None

    eligible, mesh, x_spec, _, w_spec = _resolve_tilelang_norm_sharding(x, weight=weight)
    if not eligible:
        return None

    n_rows = int(x.size) // dim
    if mesh is not None and x_spec is not None:
        row_shards = math.prod(_pspec_entry_prod(mesh, entry) for entry in x_spec[:-1])
        local_n_rows = n_rows // max(1, row_shards)
    else:
        local_n_rows = n_rows
    if local_n_rows < _TILELANG_RMS_NORM_GATED_MIN_ROWS:
        return None

    in_specs = ((x_spec, w_spec) if weight is not None else (x_spec,)) if mesh is not None else None
    return ejkernel_rms_norm(
        x,
        weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        group_size=None if group_size is None else int(group_size),
        fp32_scale=bool(fp32_scale),
        compute_dtype=comp_dt,
        output_dtype=out_dt,
        platform="tilelang",
        mesh=mesh,
        in_specs=in_specs,
        out_specs=x_spec if mesh is not None else None,
    )


def promote_dtype(values, *, dtype=None, inexact=None):
    """Cast a tuple of arrays to ``dtype``, preserving ``None`` entries."""
    del inexact
    if dtype is None:
        return values
    return tuple(jnp.asarray(v, dtype=dtype) if v is not None else None for v in values)


def first_from(*args, default=None):
    """Return the first non-``None`` argument, or ``default``."""
    for arg in args:
        if arg is not None:
            return arg
    return default


def _with_default_sharding(
    parameter_kwargs: collections.abc.Mapping[str, tp.Any],
    default_sharding: spx.Sharding | None,
) -> dict[str, tp.Any]:
    kwargs = dict(parameter_kwargs)
    metadata = dict(kwargs.get("metadata", {}))
    has_explicit = (
        kwargs.get("sharding") is not None
        or kwargs.get("axis_names") is not None
        or "sharding" in metadata
        or "axis_names" in metadata
    )
    if default_sharding is not None and not has_explicit:
        kwargs["sharding"] = default_sharding
    if metadata or "metadata" in kwargs:
        kwargs["metadata"] = metadata
    return kwargs


def _init_affine_params(
    num_features: int,
    param_dtype: DTypeLike,
    rngs: spx.Rngs,
    *,
    use_scale: bool,
    use_bias: bool,
    scale_init: Initializer,
    bias_init: Initializer,
    scale_metadata: collections.abc.Mapping[str, tp.Any],
    bias_metadata: collections.abc.Mapping[str, tp.Any],
    replicated_sharding: spx.Sharding | None,
) -> tuple[spx.Parameter | None, spx.Parameter | None]:
    shape = (num_features,)
    weight = (
        spx.Parameter(
            scale_init(rngs.parameters, shape, param_dtype),
            **_with_default_sharding(scale_metadata, replicated_sharding),
        )
        if use_scale
        else None
    )
    bias = (
        spx.Parameter(
            bias_init(rngs.parameters, shape, param_dtype),
            **_with_default_sharding(bias_metadata, replicated_sharding),
        )
        if use_bias
        else None
    )
    return weight, bias


def _canonicalize_axes(ndim: int, axes: Axes) -> tuple[int, ...]:
    if isinstance(axes, int):
        axes = (axes,)
    return tuple(a if a >= 0 else ndim + a for a in axes)


def _compute_stats(x, axes, dtype, axis_name, axis_index_groups, use_fast_variance=True, mask=None):
    """Compute count-weighted (optionally masked and cross-replica) mean and variance."""
    axes = _canonicalize_axes(x.ndim, axes)
    stats_dtype = dtype if dtype is not None else jnp.promote_types(x.dtype, jnp.float32)
    values = x.astype(stats_dtype)
    valid = jnp.ones(x.shape, dtype=jnp.bool_) if mask is None else jnp.broadcast_to(mask, x.shape)

    def aggregate(value):
        total = jnp.sum(value, axis=axes, keepdims=True, dtype=stats_dtype)
        return jax.lax.psum(total, axis_name, axis_index_groups=axis_index_groups) if axis_name is not None else total

    denom = jnp.maximum(aggregate(valid.astype(stats_dtype)), 1.0)
    mean = aggregate(jnp.where(valid, values, 0)) / denom
    if use_fast_variance:
        var = aggregate(jnp.where(valid, jnp.square(values), 0)) / denom - jnp.square(mean)
    else:
        var = aggregate(jnp.where(valid, jnp.square(values - mean), 0)) / denom
    return mean, jnp.maximum(var, 0)


def _apply_affine(y, scale, bias, feature_axes, cast_dtype=None):
    axes = _canonicalize_axes(y.ndim, feature_axes)
    param_shape = tuple(y.shape[i] if i in axes else 1 for i in range(y.ndim))
    if scale is not None:
        s = jnp.asarray(scale, dtype=cast_dtype) if cast_dtype is not None else scale
        y = y * s.reshape(param_shape)
    if bias is not None:
        b = jnp.asarray(bias, dtype=cast_dtype) if cast_dtype is not None else bias
        y = y + b.reshape(param_shape)
    return y


def _normalize(x, mean, var, scale, bias, reduction_axes, feature_axes, dtype, epsilon):
    del reduction_axes
    x = jnp.asarray(x, dtype=dtype) if dtype is not None else x
    y = (x - mean) * lax.rsqrt(var + epsilon)
    return _apply_affine(y, scale, bias, feature_axes)


class RMSNorm(spx.Module):
    """Root Mean Square normalization (with optional scale offset, grouping, and fp32 scaling)."""

    if tp.TYPE_CHECKING:

        def __call__(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]: ...

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        scale_offset: float = 0.0,
        with_scale: bool = True,
        group_size: int | None = None,
        fp32_scale: bool = False,
        output_dtype: jnp.dtype | None = None,
        kernel_init: tp.Callable | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        if rngs is None:
            rngs = spx.Rngs(0)
        if group_size is not None and dim % group_size != 0:
            raise ValueError(f"RMSNorm dim ({dim}) must be divisible by group_size ({group_size}).")
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.scale_offset = scale_offset
        self.with_scale = with_scale
        self.group_size = group_size
        self.fp32_scale = fp32_scale
        self.output_dtype = output_dtype
        if kernel_init is not None:
            self.kernel_init = kernel_init
        init = kernel_init if kernel_init is not None else type(self).kernel_init
        self.weight = (
            spx.Parameter(init(rngs.parameters, (self.dim,), self.param_dtype), sharding=sharding_for_layout(Replicated))
            if with_scale
            else None
        )

    def _norm(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
        if self.group_size is not None:
            grouped = x.reshape(*x.shape[:-1], -1, self.group_size)
            return (grouped * lax.rsqrt(jnp.square(grouped).mean(-1, keepdims=True) + self.eps)).reshape(x.shape)
        return x * lax.rsqrt(jnp.square(x).mean(-1, keepdims=True) + self.eps)

    @jax.named_scope("easydel-rmsnorm")
    def forward(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
        """Apply RMS normalization and optional learned scale to ``x``."""
        org_dtype = x.dtype
        weight_arr = self.weight.value if (self.with_scale and self.weight is not None) else None
        if self.fp32_scale:
            target = org_dtype if self.output_dtype is None else self.output_dtype
            tl_out_dt = jnp.bfloat16 if target in lowfloats else target
            tl_comp_dt = jnp.float32
        else:
            tl_comp_dt = self.dtype
            tl_out_dt = org_dtype
        tl_out = _try_gpu_tilelang_rms_norm(
            x,
            weight_arr,
            eps=self.eps,
            scale_offset=self.scale_offset,
            group_size=self.group_size,
            fp32_scale=self.fp32_scale,
            compute_dtype=tl_comp_dt,
            output_dtype=tl_out_dt,
        )
        if tl_out is not None:
            return tl_out
        if self.fp32_scale:
            output = self._norm(x.astype(jnp.float32))
            if self.with_scale:
                weight = self.weight.astype(jnp.float32)
                if self.scale_offset:
                    weight = weight + jnp.asarray(self.scale_offset, jnp.float32)
                output = weight * output
            target = org_dtype if self.output_dtype is None else self.output_dtype
            return output.astype(jnp.bfloat16 if target in lowfloats else target)
        x = (
            x.astype(jnp.float32)
            if (self.param_dtype in lowfloats or self.dtype in lowfloats)
            else x.astype(jnp.promote_types(self.dtype, x.dtype))
        )
        output = self._norm(x).astype(self.dtype)
        if not self.with_scale:
            return output.astype(org_dtype)
        weight = self.weight.astype(self.dtype)
        if self.scale_offset:
            weight = weight + jnp.asarray(self.scale_offset, weight.dtype)
        return (weight * output).astype(org_dtype)


def _gate_activation(gate: Array, activation: str) -> Array:
    """Apply the gated-norm activation (``silu`` or ``sigmoid``) in float32."""
    if activation == "silu":
        return jax.nn.silu(gate)
    if activation == "sigmoid":
        return jax.nn.sigmoid(gate)
    raise ValueError(f"Unsupported RMSNormGated activation: {activation!r}")


def _gate_activation_and_grad(gate: Array, activation: str) -> tuple[Array, Array]:
    """Compute ``(act(gate), act'(gate))`` in float32 using a single sigmoid."""
    sig = jax.nn.sigmoid(gate)
    if activation == "silu":
        return gate * sig, sig * (1.0 + gate * (1.0 - sig))
    if activation == "sigmoid":
        return sig, sig * (1.0 - sig)
    raise ValueError(f"Unsupported RMSNormGated activation: {activation!r}")


def _norm_bwd_group(d_xhat_g: Array, x_hat_g: Array, rstd: Array, rms_norm: bool) -> Array:
    """Compute per-group input cotangent through RMSNorm or mean-centered LayerNorm."""
    c1 = jnp.mean(d_xhat_g * x_hat_g, axis=-1, keepdims=True)
    if rms_norm:
        return rstd * (d_xhat_g - x_hat_g * c1)
    c0 = jnp.mean(d_xhat_g, axis=-1, keepdims=True)
    return rstd * (d_xhat_g - c0 - x_hat_g * c1)


def _unbroadcast_to(grad: Array, target_shape: tuple[int, ...]) -> Array:
    """Reduce any broadcast axes so ``grad`` matches ``target_shape``."""
    if grad.shape == target_shape:
        return grad
    lead = grad.ndim - len(target_shape)
    axes = tuple(range(lead)) + tuple(
        lead + i
        for i, (g_dim, t_dim) in enumerate(zip(grad.shape[lead:], target_shape, strict=True))
        if t_dim == 1 and g_dim != 1
    )
    if axes:
        grad = jnp.sum(grad, axis=axes, keepdims=True)
    return grad.reshape(target_shape)


def _rmsnorm_gated_impl(
    hidden_states: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> tuple[Array, Array, Array | None]:
    input_dtype = hidden_states.dtype
    hs = hidden_states.astype(jnp.float32)
    activated_gate = None if gate is None else _gate_activation(gate.astype(jnp.float32), activation)
    if activated_gate is not None and not norm_before_gate:
        hs = hs * activated_gate

    orig_shape = hs.shape
    hidden_size = orig_shape[-1]
    if n_groups <= 0 or hidden_size % n_groups != 0:
        raise ValueError(f"RMSNormGated hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups}).")
    group_size = hidden_size // n_groups
    hs = hs.reshape(*orig_shape[:-1], n_groups, group_size)
    if rms_norm:
        mean = None
    else:
        mean = jnp.mean(hs, axis=-1, keepdims=True)
        hs = hs - mean
    rstd = lax.rsqrt(jnp.mean(jnp.square(hs), axis=-1, keepdims=True) + eps)
    hs = (hs * rstd).reshape(orig_shape)

    hs = weight.astype(jnp.float32) * hs
    if activated_gate is not None and norm_before_gate:
        hs = hs * activated_gate
    return hs.astype(input_dtype), rstd, mean


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _rmsnorm_gated_xla_fn(
    hidden_states: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> Array:
    """Apply gated RMSNorm / LayerNorm in float32 with a memory-efficient custom VJP.

    Avoids saving full-size float32 activations (such as ``hs * act(gate)``) across
    forward and backward passes: only the original-dtype ``hidden_states`` and
    ``gate``, 1-D ``weight``, and per-group float32 statistics ``rstd`` (plus
    ``mean`` when ``rms_norm=False``) are saved in the VJP residual tuple.
    """
    out, _, _ = _rmsnorm_gated_impl(
        hidden_states,
        gate,
        weight,
        eps,
        activation,
        n_groups,
        norm_before_gate,
        rms_norm,
    )
    return out


def _rmsnorm_gated_fwd(
    hidden_states: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> tuple[Array, tuple[Array, Array | None, Array, Array, Array | None]]:
    out, rstd, mean = _rmsnorm_gated_impl(
        hidden_states,
        gate,
        weight,
        eps,
        activation,
        n_groups,
        norm_before_gate,
        rms_norm,
    )
    return out, (hidden_states, gate, weight, rstd, mean)


def _rmsnorm_gated_bwd(
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
    residuals: tuple[Array, Array | None, Array, Array, Array | None],
    dy: Array,
) -> tuple[Array, Array | None, Array]:
    del eps
    hidden_states, gate, weight, rstd, mean = residuals
    # Block XLA HloCSE / scheduler from deduplicating backward float32 upcasts and
    # gate recomputations with forward tensors and pinning them across layers.
    if gate is not None:
        hidden_states, gate, dy = lax.optimization_barrier((hidden_states, gate, dy))
    else:
        hidden_states, dy = lax.optimization_barrier((hidden_states, dy))

    dy_f32 = dy.astype(jnp.float32)
    x_f32 = hidden_states.astype(jnp.float32)
    w_f32 = weight.astype(jnp.float32)
    group_size = dy_f32.shape[-1] // n_groups
    reduce_axes = tuple(range(dy_f32.ndim - 1))

    if gate is not None and not norm_before_gate:
        g_f32 = gate.astype(jnp.float32)
        g_act, g_prime = _gate_activation_and_grad(g_f32, activation)
        u = x_f32 * g_act
        u_shape = u.shape
        u_g = u.reshape(*u_shape[:-1], n_groups, group_size)
        u_c = u_g if rms_norm or mean is None else (u_g - mean)
        x_hat_g = u_c * rstd
        x_hat = x_hat_g.reshape(u_shape)

        dw_prod = dy_f32 * x_hat
        d_weight = jnp.sum(dw_prod, axis=reduce_axes) if reduce_axes else dw_prod

        d_xhat_g = (dy_f32 * w_f32).reshape(*u_shape[:-1], n_groups, group_size)
        du = _norm_bwd_group(d_xhat_g, x_hat_g, rstd, rms_norm).reshape(u_shape)

        d_x = _unbroadcast_to(du * g_act, hidden_states.shape)
        d_gate = _unbroadcast_to(du * x_f32 * g_prime, gate.shape).astype(gate.dtype)
        return d_x.astype(hidden_states.dtype), d_gate, d_weight.astype(weight.dtype)

    x_shape = x_f32.shape
    x_g = x_f32.reshape(*x_shape[:-1], n_groups, group_size)
    x_c = x_g if rms_norm or mean is None else (x_g - mean)
    x_hat_g = x_c * rstd
    x_hat = x_hat_g.reshape(x_shape)

    if gate is not None:
        g_f32 = gate.astype(jnp.float32)
        g_act, g_prime = _gate_activation_and_grad(g_f32, activation)
        z = w_f32 * x_hat
        d_gate = _unbroadcast_to(dy_f32 * z * g_prime, gate.shape).astype(gate.dtype)
        dz = dy_f32 * g_act
    else:
        d_gate = None
        dz = dy_f32

    dw_prod = dz * x_hat
    d_weight = jnp.sum(dw_prod, axis=reduce_axes) if reduce_axes else dw_prod

    dz_for_x = _unbroadcast_to(dz, x_shape)
    d_xhat_g = (dz_for_x * w_f32).reshape(*x_shape[:-1], n_groups, group_size)
    d_x = _norm_bwd_group(d_xhat_g, x_hat_g, rstd, rms_norm).reshape(x_shape)
    return d_x.astype(hidden_states.dtype), d_gate, d_weight.astype(weight.dtype)


_rmsnorm_gated_xla_fn.defvjp(_rmsnorm_gated_fwd, _rmsnorm_gated_bwd)


def _rmsnorm_gated_fn(
    hidden_states: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> Array:
    """Apply gated RMSNorm / LayerNorm via TileLang GPU when ``local_n_rows >= 4096``, else XLA."""
    tl_out = _try_gpu_tilelang_rms_norm_gated(
        hidden_states,
        gate,
        weight,
        eps=eps,
        activation=activation,
        n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        rms_norm=rms_norm,
    )
    if tl_out is not None:
        return tl_out
    from jax._src.interpreters import ad

    if any(isinstance(arr, ad.JVPTracer) for arr in (hidden_states, gate, weight) if arr is not None):
        out, _, _ = _rmsnorm_gated_impl(
            hidden_states,
            gate,
            weight,
            eps,
            activation,
            n_groups,
            norm_before_gate,
            rms_norm,
        )
        return out
    return _rmsnorm_gated_xla_fn(
        hidden_states,
        gate,
        weight,
        eps,
        activation,
        n_groups,
        norm_before_gate,
        rms_norm,
    )


class RMSNormGated(spx.Module):
    """Gated RMSNorm / LayerNorm in float32 for linear-attention and SSM output heads."""

    if tp.TYPE_CHECKING:

        def __call__(
            self,
            x: Float[Array, "... dim"],
            gate: Float[Array, "... dim"] | None = None,
        ) -> Float[Array, "... dim"]: ...

    kernel_init = staticmethod(jax.nn.initializers.ones)

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        activation: str = "silu",
        n_groups: int = 1,
        norm_before_gate: bool = True,
        rms_norm: bool = True,
        rngs: spx.Rngs | None = None,
    ):
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"RMSNormGated activation must be 'silu' or 'sigmoid', got {activation!r}")
        hidden_size, n_groups = int(hidden_size), int(n_groups)
        if n_groups <= 0 or hidden_size % n_groups != 0:
            raise ValueError(f"RMSNormGated hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups}).")
        if rngs is None:
            rngs = spx.Rngs(0)
        self.activation = activation
        self.hidden_size = hidden_size
        self.eps = float(eps)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.n_groups = n_groups
        self.group_size = hidden_size // n_groups
        self.norm_before_gate = bool(norm_before_gate)
        self.rms_norm = bool(rms_norm)
        self.weight = spx.Parameter(
            type(self).kernel_init(rngs.parameters, (hidden_size,), param_dtype),
            sharding=sharding_for_layout(Replicated),
        )

    @jax.named_scope("easydel-rmsnorm-gated")
    def forward(
        self,
        hidden_states: Float[Array, "... hidden_size"],
        gate: Float[Array, "... hidden_size"] | None = None,
    ) -> Float[Array, "... hidden_size"]:
        """Apply (optionally grouped and gated) RMSNorm / LayerNorm in float32."""
        return _rmsnorm_gated_fn(
            hidden_states,
            gate,
            self.weight.value,
            self.eps,
            self.activation,
            self.n_groups,
            self.norm_before_gate,
            self.rms_norm,
        )


class BatchNorm(spx.Module):
    """Batch Normalization with running mean/variance statistics."""

    def __init__(
        self,
        num_features: int,
        *,
        use_running_average: bool = False,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-5,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: Initializer = jax.nn.initializers.zeros,  # pyright: ignore[reportCallInDefaultInitializer]
        scale_init: Initializer = jax.nn.initializers.ones,  # pyright: ignore[reportCallInDefaultInitializer]
        axis_name: str | None = None,
        axis_index_groups: tp.Any = None,
        use_fast_variance: bool = True,
        promote_dtype: PromoteDtypeFn = promote_dtype,
        rngs: spx.Rngs,
        bias_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
        scale_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
    ):
        replicated = sharding_for_layout(Replicated)
        self.mean = spx.Buffer(jnp.zeros((num_features,), jnp.float32), sharding=replicated)
        self.var = spx.Buffer(jnp.ones((num_features,), jnp.float32), sharding=replicated)
        self.weight, self.bias = _init_affine_params(
            num_features,
            param_dtype,
            rngs,
            use_scale=use_scale,
            use_bias=use_bias,
            scale_init=scale_init,
            bias_init=bias_init,
            scale_metadata=scale_metadata,
            bias_metadata=bias_metadata,
            replicated_sharding=replicated,
        )
        self.num_features = num_features
        self.use_running_average = use_running_average
        self.axis = axis
        self.momentum = momentum
        self.epsilon = epsilon
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = use_bias
        self.use_scale = use_scale
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = use_fast_variance
        self.promote_dtype = promote_dtype

    def forward(self, x, use_running_average: bool | None = None, *, mask: jax.Array | None = None):
        """Apply batch normalization, updating running stats when ``use_running_average=False``."""
        use_running_average = first_from(use_running_average, self.use_running_average)
        if use_running_average is None:
            raise ValueError(
                "No `use_running_average` argument was provided to BatchNorm as either a forward argument "
                "or a class attribute."
            )
        feature_axes = _canonicalize_axes(x.ndim, self.axis)
        reduction_axes = tuple(i for i in range(x.ndim) if i not in feature_axes)
        scale = self.weight[...] if self.weight is not None else None
        bias = self.bias[...] if self.bias is not None else None
        x, mean, var, scale, bias = self.promote_dtype((x, self.mean[...], self.var[...], scale, bias), dtype=self.dtype)
        if len(feature_axes) == 1:
            param_shape = tuple(x.shape[i] if i in feature_axes else 1 for i in range(x.ndim))
            mean, var, scale, bias = (None if a is None else a.reshape(param_shape) for a in (mean, var, scale, bias))
        if not use_running_average:
            mean, var = _compute_stats(
                x,
                reduction_axes,
                dtype=self.dtype,
                axis_name=self.axis_name,
                axis_index_groups=self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
                mask=mask,
            )
            new_mean = self.momentum * self.mean[...] + (1 - self.momentum) * mean.reshape(-1)
            new_var = self.momentum * self.var[...] + (1 - self.momentum) * var.reshape(-1)
            self.mean.value = lax.stop_gradient(new_mean).astype(self.mean[...].dtype)
            self.var.value = lax.stop_gradient(new_var).astype(self.var[...].dtype)
        return _normalize(x, mean, var, scale, bias, reduction_axes, feature_axes, self.dtype, self.epsilon)

    def set_mode(self, use_running_average: bool | None = None, **kwargs) -> dict:
        """Update ``use_running_average`` via ``spx.set_mode`` and return unconsumed kwargs."""
        if use_running_average is not None:
            self.use_running_average = use_running_average
        return kwargs


class LayerNorm(spx.Module):
    """Per-sample Layer Normalization with optional ``fp32_stats`` promotion."""

    if tp.TYPE_CHECKING:

        def __call__(self, x: Array, *, mask: jax.Array | None = None) -> Array: ...

    def __init__(
        self,
        num_features: int,
        *,
        epsilon: float = 1e-6,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike = jnp.float32,
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: Initializer = jax.nn.initializers.zeros,  # pyright: ignore[reportCallInDefaultInitializer]
        scale_init: Initializer = jax.nn.initializers.ones,  # pyright: ignore[reportCallInDefaultInitializer]
        reduction_axes: Axes = -1,
        feature_axes: Axes = -1,
        axis_name: str | None = None,
        axis_index_groups: tp.Any = None,
        use_fast_variance: bool = True,
        fp32_stats: bool = False,
        promote_dtype: PromoteDtypeFn = promote_dtype,
        rngs: spx.Rngs | None = None,
        bias_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
        scale_metadata: collections.abc.Mapping[str, tp.Any] = types.MappingProxyType({}),  # pyright: ignore[reportCallInDefaultInitializer]
    ):
        if rngs is None:
            rngs = spx.Rngs(0)
        self.weight, self.bias = _init_affine_params(
            num_features,
            param_dtype,
            rngs,
            use_scale=use_scale,
            use_bias=use_bias,
            scale_init=scale_init,
            bias_init=bias_init,
            scale_metadata=scale_metadata,
            bias_metadata=bias_metadata,
            replicated_sharding=sharding_for_layout(Replicated),
        )
        self.num_features = num_features
        self.epsilon = epsilon
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = use_bias
        self.use_scale = use_scale
        self.reduction_axes = reduction_axes
        self.feature_axes = feature_axes
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = use_fast_variance
        self.fp32_stats = bool(fp32_stats)
        self.promote_dtype = promote_dtype

    def forward(self, x, *, mask: jax.Array | None = None):
        """Apply layer normalization across ``reduction_axes``."""
        scale = self.weight[...] if self.weight is not None else None
        bias = self.bias[...] if self.bias is not None else None
        if self.fp32_stats:
            stats_dtype = (
                jnp.float32
                if (self.dtype is None or self.dtype in lowfloats)
                else jnp.promote_types(self.dtype, jnp.float32)
            )
            target_dtype = self.dtype if self.dtype is not None else x.dtype
            x_stats = x.astype(stats_dtype)
            mean, var = _compute_stats(
                x_stats,
                self.reduction_axes,
                stats_dtype,
                self.axis_name,
                self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
                mask=mask,
            )
            y = ((x_stats - mean) * lax.rsqrt(var + self.epsilon)).astype(target_dtype)
            return _apply_affine(y, scale, bias, self.feature_axes, cast_dtype=target_dtype)

        x, scale, bias = self.promote_dtype((x, scale, bias), dtype=self.dtype)
        mean, var = _compute_stats(
            x,
            self.reduction_axes,
            self.dtype,
            self.axis_name,
            self.axis_index_groups,
            use_fast_variance=self.use_fast_variance,
            mask=mask,
        )
        return _normalize(x, mean, var, scale, bias, self.reduction_axes, self.feature_axes, self.dtype, self.epsilon)


def rms_norm(x: Float[Array, "... dim"], eps: float = 1e-6, *, upcast: bool = False) -> Float[Array, "... dim"]:
    """Scale-free RMS normalization over the trailing axis."""
    if upcast:
        return rms_norm(x.astype(jnp.float32), eps=eps).astype(x.dtype)
    scale = lax.rsqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
    return x * scale.astype(x.dtype)


def l2_norm(x: Float[Array, "... dim"], eps: float = 1e-6) -> Float[Array, "... dim"]:
    """L2 normalization over the trailing axis."""
    scale = lax.rsqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
    return x * scale.astype(x.dtype)


def apply_expert_rms_norm(
    hidden_states: Float[Array, "... dim"],
    weight: Float[Array, "num_experts dim"],
    expert_ids: Array,
    eps: float = 1e-6,
) -> Float[Array, "... dim"]:
    """Apply per-expert RMSNorm in float32, preserving ``hidden_states.dtype``."""
    hs_f32 = hidden_states.astype(jnp.float32)
    normed = hs_f32 * lax.rsqrt(jnp.mean(jnp.square(hs_f32), axis=-1, keepdims=True) + eps)
    scale = weight[jnp.clip(expert_ids, 0, weight.shape[0] - 1)].astype(jnp.float32)
    return (normed * scale).astype(hidden_states.dtype)


class ExpertRMSNorm(spx.Module):
    """Per-expert RMSNorm scale bank partitioned along the expert axis."""

    def __init__(
        self,
        num_experts: int,
        dim: int,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        use_expert_tensor_mode: bool = False,
        sharding_layout: TensorLayout | tp.Any | None = None,
        rngs: spx.Rngs | None = None,
    ) -> None:
        from easydel.infra.utils import ArrayParam

        if rngs is None:
            rngs = spx.Rngs(0)
        self.num_experts = int(num_experts)
        self.dim = int(dim)
        self.eps = float(eps)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_expert_tensor_mode = bool(use_expert_tensor_mode)

        if sharding_layout is not None:
            weight_layout = TensorLayout.from_any(sharding_layout)
        elif self.use_expert_tensor_mode:
            weight_layout = TensorLayout((common_types.TP, None))
        else:
            expert_entry = (
                (common_types.EP, common_types.FSDP) if moe_fsdp_shard_expert_weights_enabled() else common_types.EP
            )
            weight_layout = TensorLayout((expert_entry, None))

        self.weight = ArrayParam.bound(
            shape=(self.num_experts, self.dim),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.parameters,
            sharding=sharding_for_layout(weight_layout),
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Preserve 2-D ``(num_experts, dim)`` layout on HF import/export."""
        identity = lambda t: t  # noqa: E731
        return {"weight$": {"splits": [{"name": "weight", "spliter": identity}], "inverse_spliter": identity}}

    @jax.named_scope("easydel-expert-rmsnorm")
    def forward(self, hidden_states: Float[Array, "... dim"], expert_ids: Array) -> Float[Array, "... dim"]:
        """Apply per-expert RMSNorm indexed by ``expert_ids``."""
        return apply_expert_rms_norm(hidden_states, self.weight.value, expert_ids, eps=self.eps)
