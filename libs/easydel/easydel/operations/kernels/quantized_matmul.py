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

"""Quantized matrix-multiplication operation adapters and shared QMM policy / shard_map helpers."""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    channelwise_quantized_matmul as ejkernel_channelwise_quantized_matmul,  # noqa: F401
)
from ejkernel.modules.operations import quantized_matmul as ejkernel_quantized_matmul  # noqa: F401
from jax import shard_map
from jax.sharding import PartitionSpec

from easydel.infra.sharding import (
    MeshLike,
    partition_spec_for_mesh,
    pick_array_mesh,
    sanitize_partition_spec_for_shape,
)

from ._common import make_ejkernel_op

__all__ = (
    "ChannelwiseQuantizedMatmulOp",
    "QuantizedMatmulOp",
    "axis_names",
    "extract_tp_axis_name",
    "pick_tensor_axis_name",
    "reconcile_input_k_dim",
    "resolve_qmm_runtime_kwargs",
    "resolve_qmm_shard_specs",
    "run_distributed_quantized_matmul",
    "spec_is_sharded",
    "spec_matches_kernel_parallel_layout",
)

QuantizedMatmulOp = make_ejkernel_op(
    "QuantizedMatmulOp", "quantized_matmul", "ejkernel_quantized_matmul", module=__name__
)
ChannelwiseQuantizedMatmulOp = make_ejkernel_op(
    "ChannelwiseQuantizedMatmulOp",
    "channelwise_quantized_matmul",
    "ejkernel_channelwise_quantized_matmul",
    module=__name__,
    pass_cfg=False,
    default_platform="xla",
    coerce_auto_to_default=True,
)

_QMM_NON_AFFINE_MODES = frozenset({"nf4", "mxfp4", "mxfp8", "nvfp4", "nvfp8"})
_TPU_NON_AFFINE_FUSED: dict[str, tp.Any] = {
    "fuse": True,
    "platform": "auto",
    "allow_dense_fallback": True,
    "strict_fuse": False,
    "tpu_path": "predecode",
}
_QMM_DEFAULT_POLICY_TABLE: dict[str, tp.Any] = {
    "tpu": {
        "affine": {
            "small": {"fuse": False, "platform": "xla"},
            "large": {
                "fuse": True,
                "platform": "auto",
                "allow_dense_fallback": False,
                "strict_fuse": True,
                "tpu_path": "predecode",
            },
            "default": {"fuse": False, "platform": "xla"},
        },
        "non_affine": {
            "small": _TPU_NON_AFFINE_FUSED,
            "large": _TPU_NON_AFFINE_FUSED,
            "default": _TPU_NON_AFFINE_FUSED,
        },
        "default": {"default": {"fuse": False, "platform": "xla"}},
    },
    "default": {"default": {"default": {"fuse": True, "platform": "auto"}}},
}


def _is_mosaic_version_error(exc: BaseException) -> bool:
    msg = str(exc)
    return "stable_mosaic.version" in msg and "Unsupported version" in msg


def _qmm_fallback_kwargs(kwargs: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"fuse": False, "platform": "xla", "use_best_config": bool(kwargs.get("use_best_config", True))}


def _lookup_qmm_policy_entry(
    *,
    backend: str,
    mode: str | None,
    m_tokens: int | None,
    tpu_small_threshold: int | None,
    policy_table: dict[str, tp.Any] | None,
) -> dict[str, tp.Any]:
    mode_n = str(mode).strip().lower() if mode is not None else ""
    mode_key = "affine" if mode_n == "affine" else ("non_affine" if mode_n in _QMM_NON_AFFINE_MODES else "default")
    size_key = (
        "default"
        if m_tokens is None or tpu_small_threshold is None
        else ("small" if int(m_tokens) <= int(tpu_small_threshold) else "large")
    )
    table = policy_table if policy_table is not None else _QMM_DEFAULT_POLICY_TABLE
    backend_table = table.get(backend, table.get("default", {}))
    mode_table = backend_table.get(mode_key, backend_table.get("default", {}))
    size_table = mode_table.get(size_key, mode_table.get("default", {}))
    return dict(size_table) if isinstance(size_table, dict) else {}


def resolve_qmm_runtime_kwargs(
    controls: tp.Any,
    backend: str,
    *,
    m_tokens: int | None = None,
    quant_mode: str | None = None,
    tpu_small_threshold: int | None = None,
) -> dict[str, tp.Any]:
    """Resolve per-call eJKernel ``quantized_matmul`` runtime kwargs from policy + explicit overrides."""
    policy = _lookup_qmm_policy_entry(
        backend=backend,
        mode=quant_mode,
        m_tokens=m_tokens,
        tpu_small_threshold=tpu_small_threshold,
        policy_table=controls.qmm_policy_table,
    )
    tpu_path = controls.qmm_tpu_path if controls.qmm_tpu_path is not None else policy.get("tpu_path")
    if tpu_path is not None:
        tpu_path = str(tpu_path).strip().lower()
        if tpu_path not in {"hybrid", "packed", "predecode"}:
            raise ValueError(f"qmm_tpu_path must be one of {{'hybrid','packed','predecode'}}, got {tpu_path!r}.")

    platform_req = controls.qmm_platform
    explicit_fused = backend == "tpu" and (
        controls.qmm_tpu_path is not None
        or controls.qmm_strict_fuse is not None
        or controls.qmm_allow_dense_fallback is not None
        or platform_req == "pallas"
    )
    if controls.qmm_fuse is not None:
        fuse = bool(controls.qmm_fuse)
    elif explicit_fused:
        fuse = True
    else:
        fuse_policy = policy.get("fuse")
        fuse = bool(backend != "tpu" if fuse_policy is None else fuse_policy)

    platform_policy = policy.get("platform")
    if platform_req in {None, "auto"}:
        platform = platform_policy if platform_policy is not None else ("auto" if backend != "tpu" else "xla")
    else:
        platform = platform_req
    if backend == "tpu" and fuse and platform_req is None and platform == "auto":
        platform = "pallas"
    if backend == "tpu" and fuse and controls.qmm_tpu_path is not None and platform_req in {None, "auto"}:
        platform = "pallas"
    if backend == "tpu" and platform == "auto" and not fuse:
        platform = "xla"

    use_best = True if controls.qmm_use_best_config is None else bool(controls.qmm_use_best_config)
    kwargs: dict[str, tp.Any] = {"fuse": fuse, "platform": platform, "use_best_config": use_best}

    allow_fallback = (
        controls.qmm_allow_dense_fallback
        if controls.qmm_allow_dense_fallback is not None
        else policy.get("allow_dense_fallback")
    )
    strict_fuse = controls.qmm_strict_fuse if controls.qmm_strict_fuse is not None else policy.get("strict_fuse")

    if not fuse:
        if controls.qmm_strict_fuse is not None:
            raise ValueError("qmm_strict_fuse requires qmm_fuse=True.")
        if controls.qmm_allow_dense_fallback is not None:
            raise ValueError("qmm_allow_dense_fallback requires qmm_fuse=True.")
        if backend == "tpu" and controls.qmm_tpu_path is not None:
            raise ValueError("qmm_tpu_path requires qmm_fuse=True.")
        if platform_req in {None, "auto"}:
            kwargs["platform"] = "xla"
        return kwargs

    if allow_fallback is not None:
        allow_fallback = bool(allow_fallback)
        kwargs["allow_dense_fallback"] = allow_fallback
    if strict_fuse is not None:
        strict_fuse = bool(strict_fuse)
        if allow_fallback and strict_fuse:
            raise ValueError("qmm_allow_dense_fallback=True is incompatible with qmm_strict_fuse=True.")
        kwargs["strict_fuse"] = strict_fuse
    elif allow_fallback is not None:
        kwargs["strict_fuse"] = not allow_fallback
    if backend == "tpu":
        kwargs["tpu_path"] = tpu_path if tpu_path is not None else "predecode"
    return kwargs


def spec_is_sharded(spec: PartitionSpec) -> bool:
    """Return ``True`` if any entry in ``spec`` is non-``None``."""
    return any(axis is not None for axis in tuple(spec))


def spec_matches_kernel_parallel_layout(
    kernel_spec: PartitionSpec,
    aux_spec: PartitionSpec,
    direction: tp.Literal["row", "column"] | None,
) -> bool:
    """Check whether an aux tensor's sharding aligns with the quantized kernel's parallel layout."""
    if direction not in {"row", "column"}:
        return False
    if not spec_is_sharded(kernel_spec):
        return True
    if not spec_is_sharded(aux_spec):
        return False
    return tuple(kernel_spec) == tuple(aux_spec)


def axis_names(axis_spec: tp.Any) -> tuple[str, ...]:
    """Normalize a single :class:`PartitionSpec` axis entry into a tuple of mesh-axis names."""
    if axis_spec is None:
        return ()
    if isinstance(axis_spec, str):
        return (axis_spec,)
    if isinstance(axis_spec, (list, tuple)):
        return tuple(a for a in axis_spec if isinstance(a, str))
    return ()


def extract_tp_axis_name(
    kernel_spec: PartitionSpec,
    direction: tp.Literal["row", "column"] | None,
    mesh: MeshLike,
) -> str | None:
    """Extract the active mesh-axis name partitioning a row/column parallel kernel."""
    if direction not in {"row", "column"}:
        return None
    dim = 0 if direction == "row" else 1
    if len(kernel_spec) <= dim or kernel_spec[dim] is None:
        return None
    candidates = axis_names(kernel_spec[dim])
    for candidate in candidates:
        if candidate == "tp" and candidate in mesh.axis_names and mesh.shape[candidate] > 1:
            return candidate
    for candidate in candidates:
        if candidate in mesh.axis_names and mesh.shape[candidate] > 1:
            return candidate
    return None


def pick_tensor_axis_name(mesh: MeshLike) -> str | None:
    """Pick a multi-device tensor-parallel mesh axis name (preferring ``'tp'`` / ``'tensor'``)."""
    for name in ("tp", "tensor"):
        if name in mesh.axis_names and mesh.shape.get(name, 1) > 1:
            return name
    for name in mesh.axis_names:
        if mesh.shape.get(name, 1) > 1:
            return name
    return None


def reconcile_input_k_dim(
    local_inputs: jax.Array,
    local_kernel: jax.Array,
    direction: tp.Literal["row", "column"] | None,
    tp_axis_name: str | None,
    *,
    allow_column_all_gather: bool = False,
) -> jax.Array:
    """Reconcile shard-local activation K width with the local quantized kernel shard."""
    if local_inputs.shape[-1] == local_kernel.shape[0]:
        return local_inputs
    if tp_axis_name is None:
        raise ValueError(f"{direction}-parallel quantized matmul requires a TP axis to reconcile local K sizes.")
    if direction == "column":
        if not allow_column_all_gather:
            raise ValueError(
                "Column-parallel quantized matmul local K mismatch detected. "
                "Implicit input all_gather is disabled by default to avoid TPU OOM. "
                "Set `qmm_allow_input_all_gather=True` on the layer to enable it explicitly."
            )
        return jax.lax.all_gather(local_inputs, tp_axis_name, axis=-1, tiled=True)
    if local_inputs.shape[-1] % local_kernel.shape[0] != 0:
        raise ValueError(
            "Row-parallel quantized matmul got incompatible local K sizes: "
            f"input={local_inputs.shape[-1]} kernel={local_kernel.shape[0]}."
        )
    start = jax.lax.axis_index(tp_axis_name) * local_kernel.shape[0]
    return jax.lax.dynamic_slice_in_dim(local_inputs, start, local_kernel.shape[0], axis=-1)


def resolve_qmm_shard_specs(
    mesh: MeshLike,
    direction: tp.Literal["row", "column"] | None,
    inputs_2d: jax.Array,
    kernel_value: jax.Array,
    scale_value: jax.Array,
    bias_value: jax.Array | None,
    is_tpu: bool,
    *,
    partition_spec_fn: tp.Callable[..., PartitionSpec] = partition_spec_for_mesh,
    extract_tp_fn: tp.Callable[..., str | None] = extract_tp_axis_name,
) -> tuple[PartitionSpec, PartitionSpec, PartitionSpec, PartitionSpec, PartitionSpec, str | None] | None:
    """Resolve ``shard_map`` partition specs for a distributed quantized matmul, or ``None``."""
    input_spec = partition_spec_fn(inputs_2d, mesh)
    kernel_spec = partition_spec_fn(kernel_value, mesh)
    scale_spec = partition_spec_fn(scale_value, mesh)
    bias_spec = partition_spec_fn(bias_value, mesh)

    tp_axis_name = None
    use_forced_layout = False
    if is_tpu and direction in {"row", "column"}:
        tp_axis_name = pick_tensor_axis_name(mesh)
        if tp_axis_name is not None:
            use_forced_layout = True
            input_spec = PartitionSpec(None, None)
            kernel_spec = PartitionSpec(tp_axis_name, None) if direction == "row" else PartitionSpec(None, tp_axis_name)
            scale_spec = kernel_spec
            if bias_value is not None:
                bias_rank = int(getattr(bias_value, "ndim", 0))
                kernel_axes = tuple(kernel_spec)
                if 0 < bias_rank <= len(kernel_axes):
                    bias_spec = PartitionSpec(*kernel_axes[-bias_rank:])
                elif bias_rank > 0:
                    bias_spec = PartitionSpec(*((None,) * bias_rank))
                else:
                    bias_spec = PartitionSpec()
            else:
                bias_spec = PartitionSpec()

            kernel_spec = sanitize_partition_spec_for_shape(kernel_spec, tuple(kernel_value.shape), mesh)
            scale_spec = sanitize_partition_spec_for_shape(scale_spec, tuple(scale_value.shape), mesh)
            if bias_value is not None:
                bias_spec = sanitize_partition_spec_for_shape(bias_spec, tuple(bias_value.shape), mesh)
            if (
                not spec_is_sharded(kernel_spec)
                or not spec_matches_kernel_parallel_layout(kernel_spec, scale_spec, direction)
                or (
                    bias_value is not None and not spec_matches_kernel_parallel_layout(kernel_spec, bias_spec, direction)
                )
            ):
                kernel_spec = PartitionSpec(*((None,) * len(kernel_value.shape)))
                scale_spec = PartitionSpec(*((None,) * len(scale_value.shape)))
                if bias_value is not None:
                    bias_spec = PartitionSpec(*((None,) * len(bias_value.shape)))
                tp_axis_name = None

    if not use_forced_layout:
        if (
            not any(spec_is_sharded(s) for s in (input_spec, kernel_spec, scale_spec, bias_spec))
            or direction not in {"row", "column"}
            or not spec_matches_kernel_parallel_layout(kernel_spec, scale_spec, direction)
            or (bias_value is not None and not spec_matches_kernel_parallel_layout(kernel_spec, bias_spec, direction))
        ):
            return None
        tp_axis_name = extract_tp_fn(kernel_spec, direction, mesh)
        kernel_k_axes = axis_names(kernel_spec[0] if len(kernel_spec) > 0 else None)
        input_k_axes = axis_names(input_spec[-1] if len(input_spec) > 0 else None)
        if any(a != tp_axis_name for a in (*kernel_k_axes, *input_k_axes)):
            return None
        if direction == "row" and tp_axis_name is not None:
            if tp_axis_name in axis_names(input_spec[0] if len(input_spec) > 0 else None):
                return None

    output_spec = PartitionSpec(
        input_spec[0] if len(input_spec) > 0 else None,
        kernel_spec[1] if len(kernel_spec) > 1 else None,
    )
    return input_spec, kernel_spec, scale_spec, bias_spec, output_spec, tp_axis_name


def run_distributed_quantized_matmul(
    inputs_2d: jax.Array,
    kernel_value: jax.Array,
    scale_value: jax.Array,
    bias_value: jax.Array | None,
    *,
    group_size: int,
    bits: int,
    mode: str,
    direction: tp.Literal["row", "column"] | None,
    qmm_kwargs: dict[str, tp.Any],
    backend: str,
    allow_input_all_gather: bool = False,
    qmm_fn: tp.Callable[..., jax.Array] | None = None,
    shard_map_fn: tp.Callable[..., tp.Any] = shard_map,
    pick_mesh_fn: tp.Callable[..., MeshLike | None] = pick_array_mesh,
    resolve_specs_fn: tp.Callable[..., tuple | None] | None = None,
) -> jax.Array:
    """Execute a quantized matmul with ``shard_map`` TP collectives and Mosaic-version XLA fallback."""
    if qmm_fn is None:
        from easydel.operations import resolve_operation

        qmm_fn = resolve_operation("quantized_matmul", runtime_dtype=inputs_2d.dtype)

    def _call_with_fallback(invoke: tp.Callable[[dict[str, tp.Any]], jax.Array]) -> jax.Array:
        try:
            return invoke(qmm_kwargs)
        except Exception as exc:
            if qmm_kwargs.get("allow_dense_fallback", False) and _is_mosaic_version_error(exc):
                return invoke(_qmm_fallback_kwargs(qmm_kwargs))
            raise

    def _direct(rt_kw: dict[str, tp.Any]) -> jax.Array:
        return qmm_fn(
            inputs_2d,
            kernel_value,
            scale_value,
            bias_value,
            transpose=False,
            group_size=group_size,
            bits=bits,
            mode=mode,
            **rt_kw,
        )

    mesh = pick_mesh_fn(inputs_2d, kernel_value, scale_value, bias_value)
    if mesh is None:
        return _call_with_fallback(_direct)

    resolved = (
        resolve_specs_fn(mesh, inputs_2d, kernel_value, scale_value, bias_value, backend == "tpu")
        if resolve_specs_fn is not None
        else resolve_qmm_shard_specs(mesh, direction, inputs_2d, kernel_value, scale_value, bias_value, backend == "tpu")
    )
    if resolved is None:
        return _call_with_fallback(_direct)

    input_spec, kernel_spec, scale_spec, bias_spec, output_spec, tp_axis_name = resolved
    shard_kw = dict(mesh=mesh, out_specs=output_spec, check_vma=False)

    def _local_matmul(local_x, local_w, local_s, local_b, rt_kw: dict[str, tp.Any]) -> jax.Array:
        local_x = reconcile_input_k_dim(
            local_x, local_w, direction, tp_axis_name, allow_column_all_gather=allow_input_all_gather
        )
        out = qmm_fn(
            local_x, local_w, local_s, local_b, transpose=False, group_size=group_size, bits=bits, mode=mode, **rt_kw
        )
        return jax.lax.psum(out, tp_axis_name) if (tp_axis_name is not None and direction == "row") else out

    def _mapped(rt_kw: dict[str, tp.Any]) -> jax.Array:
        if bias_value is None:
            fn = partial(shard_map_fn, in_specs=(input_spec, kernel_spec, scale_spec), **shard_kw)(
                lambda lx, lw, ls: _local_matmul(lx, lw, ls, None, rt_kw)
            )
            return fn(inputs_2d, kernel_value, scale_value)
        fn = partial(shard_map_fn, in_specs=(input_spec, kernel_spec, scale_spec, bias_spec), **shard_kw)(
            lambda lx, lw, ls, lb: _local_matmul(lx, lw, ls, lb, rt_kw)
        )
        return fn(inputs_2d, kernel_value, scale_value, bias_value)

    return _call_with_fallback(_mapped)
