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

"""Public ragged GDN v2 operation for packed inference.

This module exposes the eJKernel operation surface used by EasyDeL's
continuous-batching GDN path. The backend implementations live under
``ejkernel.kernels``; this file owns the public ``Kernel`` wrapper, executor,
configuration dispatch, and optional tensor-parallel ``shard_map`` routing.

The operation consumes a packed mixed-QKV token buffer plus per-token GDN gates
and a recurrent state pool. It returns the updated recurrent state pool and the
packed token output. On TPU, the selected Pallas implementation may use the
fused recurrent scan and decode kernels. On XLA, the wrapper routes to the
portable reference implementation.
"""

from __future__ import annotations

import dataclasses
import functools
from importlib import import_module
from typing import Literal

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array

from ejkernel.kernels import triton
from ejkernel.kernels._pallas.tpu.ragged_gated_delta_rule_v2 import (
    KERNEL_TILE_POLICIES,
    KernelTilePolicy,
    normalize_kernel_tile_policy,
    ragged_gated_delta_rule_decode_only,
    ragged_gated_delta_rule_mixed_prefill,
    set_gdn_kernel_tile_policy,
)
from ejkernel.kernels._registry import Backend, Platform, kernel_registry
from ejkernel.kernels._xla.ragged_gated_delta_rule_v2._xla_impl_fwd import (
    ragged_gated_delta_rule,
)
from ejkernel.modules.base import mesh_to_jax_mesh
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
from .configs import RaggedGatedDeltaRuleV2Config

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


def _normalize_runtime_dtype(runtime_dtype: object | None) -> jnp.dtype | None:
    """Coerce a runtime dtype specifier into a canonical ``jnp.dtype``.

    Args:
        runtime_dtype: Optional dtype specifier (e.g. a ``jnp.dtype``, NumPy
            dtype, type, or dtype-like string). ``None`` selects the backend
            default and is passed through unchanged.

    Returns:
        The normalized ``jnp.dtype`` for a non-``None`` input, or ``None`` when
        ``runtime_dtype`` is ``None``.
    """
    if runtime_dtype is None:
        return None
    return jnp.dtype(runtime_dtype)


def mesh_axis_size(mesh: object | None, axis_name: object | None) -> int:
    """Return the size of ``axis_name`` in a JAX/SpectraX-like mesh.

    The mesh size is read from its ``shape`` mapping, supporting both
    ``dict``-like ``shape`` objects (via ``shape.get``) and indexable shapes.
    Tuple/list axis names are treated as a composite axis whose size is the
    product of the named axes.

    Args:
        mesh: Mesh-like object exposing a ``shape`` attribute, or ``None``.
        axis_name: Axis name, a tuple/list of axis names for a composite axis,
            or ``None``.

    Returns:
        The size of the requested axis. Returns ``1`` when ``mesh`` or
        ``axis_name`` is ``None``, when the mesh has no ``shape``, or when the
        axis cannot be resolved (missing key or indexing failure).
    """
    if mesh is None or axis_name is None:
        return 1
    if isinstance(axis_name, (tuple, list)):
        product = 1
        for name in axis_name:
            product *= mesh_axis_size(mesh, name)
        return int(product)
    shape = getattr(mesh, "shape", None)
    if shape is None:
        return 1
    if hasattr(shape, "get"):
        return int(shape.get(axis_name, 1))
    try:
        return int(shape[axis_name])
    except Exception:
        return 1


def _mesh_axis_items(mesh: object | None) -> tuple[tuple[object, int], ...]:
    """Return mesh axis names and sizes for JAX/SpectraX-like meshes."""
    if mesh is None:
        return ()
    try:
        jax_mesh = mesh_to_jax_mesh(mesh)
        shape = getattr(jax_mesh, "shape", None)
    except Exception:
        shape = getattr(mesh, "shape", None)
    if shape is None:
        return ()
    if hasattr(shape, "items"):
        return tuple((name, int(size)) for name, size in shape.items())
    return ()


def _has_nontrivial_mesh_axis(mesh: object | None) -> bool:
    """Whether ``mesh`` has at least one axis with more than one device."""
    return any(size > 1 for _, size in _mesh_axis_items(mesh))


def _supports_head_shard(
    mesh: object | None,
    *,
    axis_name: object | None,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
) -> bool:
    """Whether ``axis_name`` can shard the GDN value-head work."""
    axis_size = mesh_axis_size(mesh, axis_name)
    if axis_size <= 1:
        return False
    key_dim = int(n_kq * d_k)
    value_dim = int(n_v * d_v)
    return n_kq % axis_size == 0 and n_v % axis_size == 0 and key_dim % axis_size == 0 and value_dim % axis_size == 0


def _select_head_shard_axis(
    mesh: object | None,
    head_axis: object | None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
) -> object | None:
    """Pick a real mesh axis for GDN head sharding.

    Prefer the model's configured head axis. If it is size 1, use another
    non-pipeline mesh axis that cleanly divides the GDN head geometry.
    """
    if _supports_head_shard(mesh, axis_name=head_axis, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v):
        return head_axis
    axis_items = _mesh_axis_items(mesh)
    axis_by_name = {str(name): name for name, size in axis_items if int(size) > 1}
    preferred = (str(head_axis), "tp", "fsdp", "dp", "sp", "ep")
    for name in preferred:
        axis_name = axis_by_name.get(name)
        if axis_name is not None and _supports_head_shard(
            mesh,
            axis_name=axis_name,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
        ):
            return axis_name
    for axis_name, size in axis_items:
        if str(axis_name) == "pp" or int(size) <= 1:
            continue
        if _supports_head_shard(mesh, axis_name=axis_name, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v):
            return axis_name
    return head_axis


def _is_tpu_pallas_request(
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None,
    cfg: RaggedGatedDeltaRuleV2Config | None,
) -> bool:
    try:
        if jax.default_backend() != "tpu":
            return False
    except Exception:
        return False
    requested = platform
    if requested is None and cfg is not None:
        requested = cfg.platform
    requested_key = str(getattr(requested, "value", requested or "auto")).lower()
    return requested_key in {"auto", "pallas"}


def _is_gpu_tilelang_request(
    *,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None,
    cfg: RaggedGatedDeltaRuleV2Config | None,
) -> bool:
    try:
        if jax.default_backend() != "gpu":
            return False
    except Exception:
        return False
    requested = platform
    if requested is None and cfg is not None:
        requested = cfg.platform
    requested_key = str(getattr(requested, "value", requested or "auto")).lower()
    return requested_key in {"auto", "tilelang"} and _tilelang_runtime_available()


def _reorder_concatenated_tensor_for_sharding(
    concatenated_tensor: jax.Array,
    split_sizes: tuple[int, ...],
    n_shards: int,
    dim: int,
) -> jax.Array:
    """Reorder a fused ``[A|B|C]`` feature axis into per-shard interleaved layout.

    Given a tensor whose ``dim`` axis concatenates several feature blocks (e.g.
    ``[A|B|C]``), each block is split into ``n_shards`` contiguous chunks and the
    chunks are interleaved so the axis becomes ``[A0|B0|C0|A1|B1|C1|...]``. This
    matches the layout expected when the fused axis is later sharded into
    ``n_shards`` tensor-parallel partitions, so each shard holds a contiguous
    ``A``/``B``/``C`` slice.

    Args:
        concatenated_tensor: Tensor whose ``dim`` axis holds the fused feature
            blocks.
        split_sizes: Sizes of the consecutive feature blocks along ``dim`` (e.g.
            ``(key_dim, key_dim, value_dim)``). Their sum must equal the length
            of ``dim``, and each must be divisible by ``n_shards``.
        n_shards: Number of tensor-parallel shards to interleave for.
        dim: Axis carrying the fused features; negative values are normalized
            against ``concatenated_tensor.ndim``.

    Returns:
        A tensor with the same shape as ``concatenated_tensor`` whose ``dim``
        axis is reordered into per-shard interleaved layout.
    """
    if dim < 0:
        dim += concatenated_tensor.ndim
    old_shape = concatenated_tensor.shape
    new_shape = (*old_shape[:dim], int(n_shards), -1, *old_shape[dim + 1 :])
    split_tensors = []
    start_offset = 0
    for split_size in split_sizes:
        split_tensor = jax.lax.slice_in_dim(
            concatenated_tensor,
            start_offset,
            start_offset + int(split_size),
            axis=dim,
        )
        split_tensors.append(split_tensor.reshape(new_shape))
        start_offset += int(split_size)
    reordered_tensor = jnp.concatenate(split_tensors, axis=dim + 1)
    return reordered_tensor.reshape(old_shape)


def _deinterleave_concatenated_tensor_from_sharding(
    interleaved_tensor: jax.Array,
    split_sizes: tuple[int, ...],
    n_shards: int,
    dim: int,
) -> jax.Array:
    """Inverse of :func:`_reorder_concatenated_tensor_for_sharding`.

    Converts a per-shard interleaved axis ``[A0|B0|C0|A1|B1|C1|...]`` back to
    the canonical concatenated layout ``[A|B|C]``.
    """
    if dim < 0:
        dim += interleaved_tensor.ndim
    old_shape = interleaved_tensor.shape
    n_shards_int = int(n_shards)
    reshaped = interleaved_tensor.reshape(*old_shape[:dim], n_shards_int, -1, *old_shape[dim + 1 :])
    blocks = []
    start_offset = 0
    for split_size in split_sizes:
        shard_size = int(split_size) // n_shards_int
        block = jax.lax.slice_in_dim(
            reshaped,
            start_offset,
            start_offset + shard_size,
            axis=dim + 1,
        )
        blocks.append(block.reshape(*old_shape[:dim], int(split_size), *old_shape[dim + 1 :]))
        start_offset += shard_size
    return jnp.concatenate(blocks, axis=dim)


class RaggedGatedDeltaRuleV2(Kernel[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
    """Executor-driven wrapper for packed mixed-QKV ragged GDN.

    The class separates public operation concerns from backend algorithm code:
    ``get_impl`` resolves the registered backend implementation, ``run`` calls
    it with normalized static arguments, and ``create_shard_map_wrapper`` builds
    executor-compatible sharding wrappers for tensor-parallel head layouts.
    """

    version = "1"

    def __init__(self):
        """Initialize the operation with its registry id ``ragged_gated_delta_rule_v2``."""
        super().__init__(op_id="ragged_gated_delta_rule_v2")

    @classmethod
    def _tilelang_compatible(cls, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]) -> bool:
        """Return whether the TileLang GPU backend supports this invocation."""
        if not _tilelang_runtime_available():
            return False
        runtime_dtype = inv.kwargs.get("runtime_dtype")
        if runtime_dtype is not None and jnp.dtype(runtime_dtype) not in _TILELANG_SUPPORTED_DTYPES:
            return False
        for idx, name in ((0, "mixed_qkv"), (1, "b"), (2, "a"), (3, "recurrent_state")):
            arr = inv.kwargs.get(name)
            if arr is None and len(inv.args) > idx:
                arr = inv.args[idx]
            raw_dtype = getattr(arr, "dtype", None)
            if raw_dtype is not None and jnp.dtype(raw_dtype) not in _TILELANG_SUPPORTED_DTYPES:
                return False
        return True

    def get_impl(self, cfg: RaggedGatedDeltaRuleV2Config):
        """Resolve the registered backend implementation for a configuration.

        The effective platform is resolved by ``detect_platform`` from
        ``cfg.platform`` (which may be ``"auto"``), and the resulting
        ``(platform, backend)`` pair is looked up in the kernel registry.

        Args:
            cfg: Operation configuration carrying ``platform`` and ``backend``
                used for registry dispatch.

        Returns:
            The callable backend implementation registered for
            ``ragged_gated_delta_rule_v2`` under the resolved platform/backend.
        """
        requested = cfg.platform
        tilelang_ok = (
            cfg.backend in (Backend.ANY, Backend.GPU)
            and _tilelang_runtime_available()
            and jax.default_backend() == "gpu"
        )
        if requested in ("auto", None, "tilelang", Platform.TILELANG) and tilelang_ok:
            import_module("ejkernel.kernels._tilelang.ragged_gated_delta_rule_v2")
        platform = detect_platform("ragged_gated_delta_rule_v2", requested, prefer_tilelang=tilelang_ok)
        if platform == Platform.TILELANG and requested in ("auto", None) and not tilelang_ok:
            platform = Platform.XLA
        backend = cfg.backend
        if platform == Platform.XLA:
            backend = Backend.ANY
        elif backend == Backend.ANY:
            if platform in (Platform.TRITON, Platform.TILELANG, Platform.CUDA, Platform.CUTE):
                backend = Backend.GPU
            elif platform == Platform.PALLAS:
                backend = Backend.TPU
        return kernel_registry.get("ragged_gated_delta_rule_v2", platform=platform, backend=backend)

    def create_shard_map_wrapper(
        self,
        mixed_qkv: jnp.ndarray,
        b: jnp.ndarray,
        a: jnp.ndarray,
        recurrent_state: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        has_initial_state: jnp.ndarray | None = None,
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        chunk_size: int | None = None,
        use_qk_norm_in_gdn: bool = True,
        apply_silu_in_gdr: bool = False,
        use_recurrent_scan_prefill: bool = False,
        mask_initial_state: bool = False,
        runtime_dtype: object | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        split_qkv_for_head_shard: bool = False,
        cfg: RaggedGatedDeltaRuleV2Config | None = None,
        mesh: object | None = None,
        in_specs: tuple[PartitionSpec, ...] | None = None,
        out_specs: tuple[PartitionSpec, ...] | None = None,
        check_vma: bool = False,
    ):
        """Create a ``shard_map`` wrapper for tensor-parallel ragged GDN v2.

        Args:
            mixed_qkv: Packed token buffer with concatenated query, key, and
                value projections.
            b: Per-token beta gate input, shape ``[tokens, n_v]``.
            a: Per-token decay gate input, shape ``[tokens, n_v]``.
            recurrent_state: State pool, shape
                ``[num_slots, n_v, d_k, d_v]``.
            A_log: Per-value-head log-``A`` (log-decay) parameter.
            dt_bias: Per-value-head ``dt`` bias.
            query_start_loc: CSR-style request offsets.
            state_indices: Request-to-state-slot mapping.
            distribution: Packed runtime distribution: int32 ``[decode_end,
                prefill_end, total]`` triple, where ``total`` is the number of
                valid sequences.
            has_initial_state: Optional per-request state validity mask. When
                omitted, every request is treated as having an initial state.
            n_kq: Number of query/key heads.
            n_v: Number of value heads.
            d_k: Query/key head dimension.
            d_v: Value head dimension.
            chunk_size: Prefill chunk size.
            use_qk_norm_in_gdn: Whether to normalize Q/K in the GDN recurrence.
            apply_silu_in_gdr: Whether to apply SiLU to the mixed QKV input.
            use_recurrent_scan_prefill: Whether to route prefill through the
                TPU recurrent-scan implementation when selected by backend.
            mask_initial_state: Whether to use ``has_initial_state`` to zero
                stale recurrent slots for fresh prefill requests.
            runtime_dtype: Optional runtime dtype override.
            platform: Optional implementation family override.
            split_qkv_for_head_shard: If true, split the mixed projection into
                Q/K/V before sharding the head axis.
            cfg: Optional operation config.
            mesh: Mesh used by ``jax.shard_map``.
            in_specs: Input partition specs matching the call arguments.
            out_specs: Output partition specs for ``(state, output)``.
            check_vma: Forwarded to ``jax.shard_map``.

        Returns:
            A tuple accepted by the executor's ``method="shard_map"`` path:
            either ``(shard_map_fn, call_args)`` or
            ``(shard_map_fn, call_args, output_callback)`` for split-QKV output
            flattening.
        """
        assert mesh is not None, "mesh must be provided for shard_map execution"
        assert in_specs is not None, "in_specs must be provided for shard_map execution"
        assert out_specs is not None, "out_specs must be provided for shard_map execution"

        if has_initial_state is None:
            has_initial_state = jnp.ones(state_indices.shape[0], dtype=jnp.bool_)
            if len(in_specs) in (9, 11):
                in_specs = (*in_specs, PartitionSpec())

        run_cfg = cfg or RaggedGatedDeltaRuleV2Config(
            chunk_size=int(chunk_size if chunk_size is not None else 64),
            platform=platform or "auto",
        )
        run_chunk_size = int(chunk_size if chunk_size is not None else run_cfg.chunk_size)

        if split_qkv_for_head_shard:
            num_tokens = mixed_qkv.shape[0]
            key_dim = int(n_kq * d_k)
            query = mixed_qkv[..., :key_dim].reshape(num_tokens, n_kq, d_k)
            key = mixed_qkv[..., key_dim : key_dim * 2].reshape(num_tokens, n_kq, d_k)
            value = mixed_qkv[..., key_dim * 2 :].reshape(num_tokens, n_v, d_v)

            repeat_factor = n_v // n_kq
            if repeat_factor > 1:
                query = jnp.repeat(query, repeat_factor, axis=1)
                key = jnp.repeat(key, repeat_factor, axis=1)

            call_args = (
                query,
                key,
                value,
                b,
                a,
                recurrent_state,
                A_log,
                dt_bias,
                query_start_loc,
                state_indices,
                distribution,
                has_initial_state,
            )
            assert len(in_specs) == len(call_args), (
                f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"
            )

            def _wrapped_split(
                local_query,
                local_key,
                local_value,
                local_b,
                local_a,
                local_state,
                local_A_log,
                local_dt_bias,
                local_qsl,
                local_si,
                local_dist,
                local_has_initial_state,
            ):
                """Run the GDN v2 backend on one head-parallel shard of split Q/K/V projections.

                Used as the ``jax.shard_map`` body for the ``split_qkv_for_head_shard`` path. Each shard holds a
                slice of the head axis for the separately-passed query/key/value tensors (with the key/query group
                already repeated to match the value heads). The closure re-concatenates them into the packed
                ``mixed_qkv`` layout that :meth:`run` expects, infers the per-shard head counts and head dimensions
                from the local tensor shapes, and dispatches to :meth:`run` with the captured runtime options
                (``run_chunk_size``, ``use_qk_norm_in_gdn``, ``apply_silu_in_gdr``, ``use_recurrent_scan_prefill``,
                ``runtime_dtype``, ``platform``, ``run_cfg``).

                Args:
                    local_query: This shard's query heads, shape ``[tokens, local_n_kq, d_k]``.
                    local_key: This shard's key heads, shape ``[tokens, local_n_kq, d_k]``.
                    local_value: This shard's value heads, shape ``[tokens, local_n_v, d_v]``.
                    local_b: This shard's per-token beta gate input.
                    local_a: This shard's per-token decay gate input.
                    local_state: This shard's slice of the recurrent state pool.
                    local_A_log: This shard's per-value-head log-decay parameter.
                    local_dt_bias: This shard's per-value-head ``dt`` bias.
                    local_qsl: CSR-style request start offsets (replicated).
                    local_si: Request-to-state-slot mapping (replicated).
                    local_dist: Packed runtime distribution triple (replicated).
                    local_has_initial_state: Per-request state validity mask (replicated).

                Returns:
                    A tuple ``(new_state, output)`` where ``new_state`` is the updated state slice and ``output`` is
                    reshaped to ``[tokens, local_n_v, d_v]`` so the value head axis can be sharded by ``out_specs``.
                """
                local_n_kq = local_query.shape[1]
                local_n_v = local_value.shape[1]
                local_d_k = local_query.shape[2]
                local_d_v = local_value.shape[2]
                local_mixed_qkv = jnp.concatenate(
                    [
                        local_query.reshape(local_query.shape[0], -1),
                        local_key.reshape(local_key.shape[0], -1),
                        local_value.reshape(local_value.shape[0], -1),
                    ],
                    axis=-1,
                )
                new_state, output = self.run(
                    mixed_qkv=local_mixed_qkv,
                    b=local_b,
                    a=local_a,
                    recurrent_state=local_state,
                    A_log=local_A_log,
                    dt_bias=local_dt_bias,
                    query_start_loc=local_qsl,
                    state_indices=local_si,
                    distribution=local_dist,
                    has_initial_state=local_has_initial_state,
                    n_kq=local_n_kq,
                    n_v=local_n_v,
                    d_k=local_d_k,
                    d_v=local_d_v,
                    chunk_size=run_chunk_size,
                    use_qk_norm_in_gdn=use_qk_norm_in_gdn,
                    apply_silu_in_gdr=apply_silu_in_gdr,
                    use_recurrent_scan_prefill=use_recurrent_scan_prefill,
                    mask_initial_state=mask_initial_state,
                    runtime_dtype=runtime_dtype,
                    platform=platform,
                    cfg=run_cfg,
                )
                return new_state, output.reshape(output.shape[0], local_n_v, local_d_v)

            shard_map_fn = jax.shard_map(
                _wrapped_split,
                mesh=mesh_to_jax_mesh(mesh),
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=check_vma,
            )

            def _flatten_output(outs, cfg):
                """Flatten the per-head-sharded shard_map output back to the packed value layout.

                Output callback returned alongside the split-QKV ``shard_map_fn``. After ``shard_map`` gathers the
                value head axis, this collapses the ``[tokens, n_v, d_v]`` output produced by :func:`_wrapped_split`
                into the flat ``[tokens, n_v * d_v]`` layout expected by callers, leaving the recurrent state
                unchanged.

                Args:
                    outs: The ``(new_state, output)`` tuple produced by the shard_map call.
                    cfg: Operation config supplied by the executor; unused and ignored.

                Returns:
                    A tuple ``(new_state, flattened_output)`` with ``output`` reshaped to ``[tokens, -1]``.
                """
                _ = cfg
                new_state, output = outs
                return new_state, output.reshape(output.shape[0], -1)

            return shard_map_fn, call_args, _flatten_output

        call_args = (
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            has_initial_state,
        )
        assert len(in_specs) == len(call_args), f"in_specs length {len(in_specs)} != call_args length {len(call_args)}"

        def _wrapped(
            local_mixed_qkv,
            local_b,
            local_a,
            local_state,
            local_A_log,
            local_dt_bias,
            local_qsl,
            local_si,
            local_dist,
            local_has_initial_state,
        ):
            """Run the GDN v2 backend on one tensor-parallel shard of the packed ``mixed_qkv`` buffer.

            Used as the ``jax.shard_map`` body for the default (non-split) path. Each shard receives its slice of
            the packed query/key/value buffer and recurrent state and dispatches directly to :meth:`run`, forwarding
            the captured head geometry (``n_kq``, ``n_v``, ``d_k``, ``d_v``) and runtime options (``run_chunk_size``,
                ``use_qk_norm_in_gdn``, ``apply_silu_in_gdr``, ``use_recurrent_scan_prefill``, ``runtime_dtype``,
                ``platform``, ``run_cfg``).

            Args:
                local_mixed_qkv: This shard's packed query/key/value token buffer.
                local_b: This shard's per-token beta gate input.
                local_a: This shard's per-token decay gate input.
                local_state: This shard's slice of the recurrent state pool.
                local_A_log: This shard's per-value-head log-decay parameter.
                local_dt_bias: This shard's per-value-head ``dt`` bias.
                local_qsl: CSR-style request start offsets (replicated).
                local_si: Request-to-state-slot mapping (replicated).
                local_dist: Packed runtime distribution triple (replicated).
                local_has_initial_state: Per-request state validity mask (replicated).

            Returns:
                The ``(new_state, output)`` tuple returned by :meth:`run` for this shard.
            """
            return self.run(
                mixed_qkv=local_mixed_qkv,
                b=local_b,
                a=local_a,
                recurrent_state=local_state,
                A_log=local_A_log,
                dt_bias=local_dt_bias,
                query_start_loc=local_qsl,
                state_indices=local_si,
                distribution=local_dist,
                has_initial_state=local_has_initial_state,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                chunk_size=run_chunk_size,
                use_qk_norm_in_gdn=use_qk_norm_in_gdn,
                apply_silu_in_gdr=apply_silu_in_gdr,
                use_recurrent_scan_prefill=use_recurrent_scan_prefill,
                mask_initial_state=mask_initial_state,
                runtime_dtype=runtime_dtype,
                platform=platform,
                cfg=run_cfg,
            )

        shard_map_fn = jax.shard_map(
            _wrapped,
            mesh=mesh_to_jax_mesh(mesh),
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )
        return shard_map_fn, call_args

    def run(
        self,
        mixed_qkv: jnp.ndarray,
        b: jnp.ndarray,
        a: jnp.ndarray,
        recurrent_state: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        has_initial_state: jnp.ndarray | None = None,
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        chunk_size: int | None = None,
        use_qk_norm_in_gdn: bool = True,
        apply_silu_in_gdr: bool = False,
        use_recurrent_scan_prefill: bool = False,
        mask_initial_state: bool = False,
        runtime_dtype: object | None = None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
        cfg: RaggedGatedDeltaRuleV2Config,
        **_,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run the selected ragged GDN v2 backend implementation.

        Args:
            mixed_qkv: Packed token buffer with shape
                ``[tokens, 2 * n_kq * d_k + n_v * d_v]``.
            b: Per-token beta gate input.
            a: Per-token decay gate input.
            recurrent_state: Recurrent state pool.
            A_log: Per-value-head log-``A`` parameter.
            dt_bias: Per-value-head ``dt`` bias.
            query_start_loc: CSR-style request offsets.
            state_indices: Request-to-state-slot mapping.
            distribution: Runtime distribution vector for decode and prefill.
            has_initial_state: Optional per-request state validity mask.
            n_kq: Number of query/key heads.
            n_v: Number of value heads.
            d_k: Query/key head dimension.
            d_v: Value head dimension.
            chunk_size: Prefill chunk size.
            use_qk_norm_in_gdn: Whether to normalize Q/K in the recurrence.
            apply_silu_in_gdr: Whether to apply SiLU to mixed QKV.
            use_recurrent_scan_prefill: Whether to enable recurrent-scan
                prefill in backends that support it.
            mask_initial_state: Whether to use ``has_initial_state`` to zero
                stale recurrent slots for fresh prefill requests.
            runtime_dtype: Optional dtype override applied by the backend.
            platform: Optional implementation family override.
            cfg: Required operation config selected by the executor.

        Returns:
            ``(updated_recurrent_state, output)``.
        """
        runtime_dtype = _normalize_runtime_dtype(runtime_dtype)
        if platform is not None:
            resolved_backend = (
                Backend.ANY if platform == "xla" else (Backend.GPU if platform == "tilelang" else cfg.backend)
            )
            cfg = RaggedGatedDeltaRuleV2Config(
                chunk_size=cfg.chunk_size,
                kernel_tile_policy=cfg.kernel_tile_policy,
                use_fused_gdn_decode=cfg.use_fused_gdn_decode,
                platform=platform,
                backend=resolved_backend,
            )
        if platform in (None, "auto") and cfg.platform in (None, "auto"):
            rt_dt = jnp.dtype(mixed_qkv.dtype if runtime_dtype is None else runtime_dtype)
            if (
                rt_dt not in _TILELANG_SUPPORTED_DTYPES
                or jnp.dtype(recurrent_state.dtype) not in _TILELANG_SUPPORTED_DTYPES
            ) and jax.default_backend() == "gpu":
                cfg = dataclasses.replace(cfg, platform="xla", backend=Backend.ANY)
        impl = self.get_impl(cfg)
        return impl(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            recurrent_state=recurrent_state,
            A_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            distribution=distribution,
            has_initial_state=has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=int(chunk_size if chunk_size is not None else cfg.chunk_size),
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            kernel_tile_policy=cfg.kernel_tile_policy,
            use_fused_gdn_decode=cfg.use_fused_gdn_decode,
            runtime_dtype=runtime_dtype,
        )

    def _run_unsharded(
        self,
        mixed_qkv: jnp.ndarray,
        b: jnp.ndarray,
        a: jnp.ndarray,
        recurrent_state: jnp.ndarray,
        A_log: jnp.ndarray,
        dt_bias: jnp.ndarray,
        query_start_loc: jnp.ndarray,
        state_indices: jnp.ndarray,
        distribution: jnp.ndarray,
        has_initial_state: jnp.ndarray | None,
        *,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        chunk_size: int,
        use_qk_norm_in_gdn: bool,
        apply_silu_in_gdr: bool,
        use_recurrent_scan_prefill: bool,
        mask_initial_state: bool,
        runtime_dtype: object | None,
        platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None,
        cfg: RaggedGatedDeltaRuleV2Config | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run ragged GDN v2 through the normal executor path.

        This method is used when no tensor-parallel head sharding is requested
        or possible. It exists on the operation class so there is no separate
        module-level bypass around the executor/config machinery. All arguments
        are forwarded verbatim to the executor; when ``cfg`` is ``None`` a default
        config is built from ``chunk_size`` and ``platform``.

        Args:
            mixed_qkv: Packed token buffer with shape
                ``[tokens, 2 * n_kq * d_k + n_v * d_v]``.
            b: Per-token beta gate input.
            a: Per-token decay gate input.
            recurrent_state: Recurrent state pool, shape ``[num_slots, n_v, d_k, d_v]``.
            A_log: Per-value-head log-``A`` parameter.
            dt_bias: Per-value-head ``dt`` bias.
            query_start_loc: CSR-style request offsets.
            state_indices: Request-to-state-slot mapping.
            distribution: Runtime distribution vector for decode and prefill.
            has_initial_state: Optional per-request state validity mask.
            n_kq: Number of query/key heads.
            n_v: Number of value heads.
            d_k: Query/key head dimension.
            d_v: Value head dimension.
            chunk_size: Prefill chunk size.
            use_qk_norm_in_gdn: Whether to normalize Q/K in the recurrence.
            apply_silu_in_gdr: Whether to apply SiLU to the mixed QKV input.
            use_recurrent_scan_prefill: Whether to enable recurrent-scan prefill
                in backends that support it.
            mask_initial_state: Whether to use ``has_initial_state`` to zero
                stale recurrent slots for fresh prefill requests.
            runtime_dtype: Optional dtype override applied by the backend.
            platform: Optional implementation family override.
            cfg: Optional operation config; a default is built when ``None``.

        Returns:
            ``(updated_recurrent_state, output)``.
        """
        return _executor(
            self,
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            recurrent_state=recurrent_state,
            A_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            distribution=distribution,
            has_initial_state=has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=runtime_dtype,
            platform=platform,
            _cfg=cfg,
        )

    def heuristic_cfg(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Return the default configuration for an invocation.

        The ``chunk_size`` is taken from the invocation keyword arguments
        (defaulting to ``64``) and the portable XLA backend (``platform="xla"``,
        ``backend="any"``) is selected so the heuristic is valid on any device.

        Args:
            inv: Invocation carrying the call arguments and keyword arguments;
                only ``inv.kwargs["chunk_size"]`` is consulted.

        Returns:
            A ``RaggedGatedDeltaRuleV2Config`` targeting the XLA backend with the
            requested chunk size.
        """
        chunk_size = int(inv.kwargs.get("chunk_size", 64))
        return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="xla", backend="any")

    def heuristic_cfg_gpu(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Return the GPU heuristic config (TileLang on NVIDIA GPUs, XLA fallback otherwise)."""
        chunk_size = int(inv.kwargs.get("chunk_size", 64))
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="xla", backend="any")
        if requested == "tilelang" or (requested in (None, "auto") and self._tilelang_compatible(inv)):
            return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="tilelang", backend="gpu")
        return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="xla", backend="any")

    def heuristic_cfg_tpu(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Return the TPU heuristic config (auto-selects TPU Pallas with XLA fallback)."""
        chunk_size = int(inv.kwargs.get("chunk_size", 64))
        requested = inv.kwargs.get("platform", None)
        if requested == "xla":
            return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="xla", backend="any")
        return RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform=requested or "auto", backend="any")

    def candidate_cfgs(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Enumerate autotuning candidates for the generic/XLA path.

        Args:
            inv: Invocation context (unused; the candidate set is fixed).

        Returns:
            A list of XLA-backend configs spanning chunk sizes ``16``, ``32``,
            and ``64``.
        """
        return [RaggedGatedDeltaRuleV2Config(chunk_size=c, platform="xla", backend="any") for c in (16, 32, 64)]

    def candidate_cfgs_gpu(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Enumerate autotuning candidates for GPU execution (TileLang GPU + XLA fallback).

        The candidate chunk sizes are ``16``, ``32``, ``64`` plus the invocation's
        requested ``chunk_size`` (default ``64``), de-duplicated while preserving
        order. TileLang GPU candidates are offered first when supported, followed
        by portable XLA fallback candidates.

        Args:
            inv: Invocation whose ``inv.kwargs["chunk_size"]`` augments the
                default chunk-size set.

        Returns:
            A list of TileLang GPU and XLA configs across the de-duplicated chunk sizes.
        """
        chunk_size = int(inv.kwargs.get("chunk_size", 64))
        chunk_sizes = tuple(dict.fromkeys((16, 32, 64, chunk_size)))
        requested = inv.kwargs.get("platform", None)
        if requested in (None, "auto"):
            platforms = ("tilelang", "xla") if self._tilelang_compatible(inv) else ("xla",)
        else:
            platforms = (str(requested),)
        candidates: list[RaggedGatedDeltaRuleV2Config] = []
        if "tilelang" in platforms:
            candidates.extend(
                RaggedGatedDeltaRuleV2Config(chunk_size=c, platform="tilelang", backend="gpu") for c in chunk_sizes
            )
        if "xla" in platforms:
            candidates.extend(
                RaggedGatedDeltaRuleV2Config(chunk_size=c, platform="xla", backend="any") for c in chunk_sizes
            )
        return candidates or [self.heuristic_cfg_gpu(inv)]

    def candidate_cfgs_tpu(self, inv: Invocation[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]]):
        """Enumerate autotuning candidates for TPU execution.

        The candidate chunk sizes are ``16``, ``32``, ``64`` plus the invocation's
        requested ``chunk_size`` (default ``64``), de-duplicated while preserving
        order. Both the TPU Pallas backend and the portable XLA fallback are
        offered for each chunk size, Pallas first.

        Args:
            inv: Invocation whose ``inv.kwargs["chunk_size"]`` augments the
                default chunk-size set.

        Returns:
            A list of configs: Pallas/TPU candidates for every chunk size,
            followed by XLA fallback candidates for every chunk size.
        """
        chunk_size = int(inv.kwargs.get("chunk_size", 64))
        chunk_sizes = tuple(dict.fromkeys((16, 32, 64, chunk_size)))
        return [RaggedGatedDeltaRuleV2Config(chunk_size=c, platform="pallas", backend="tpu") for c in chunk_sizes] + [
            RaggedGatedDeltaRuleV2Config(chunk_size=c, platform="xla", backend="any") for c in chunk_sizes
        ]

    heuristic_cfg_shard_map_gpu = heuristic_cfg_gpu
    heuristic_cfg_shard_map_tpu = heuristic_cfg_tpu
    candidate_cfgs_xla = candidate_cfgs
    candidate_cfgs_any = candidate_cfgs
    candidate_cfgs_shard_map = candidate_cfgs
    candidate_cfgs_shard_map_xla = candidate_cfgs
    candidate_cfgs_shard_map_gpu = candidate_cfgs_gpu
    candidate_cfgs_shard_map_tpu = candidate_cfgs_tpu


_executor: Executor[RaggedGatedDeltaRuleV2Config, tuple[Array, Array]] = Executor(
    ConfigSelectorChain(
        cache=ConfigCache(),
        policy=AutotunePolicy(
            allow_autotune=False,
            cache_miss_fallback="heuristics",
            validate_backward=False,
        ),
        tuner=Tuner(warmup=1, iters=1),
        persistent=PersistentCache("ragged_gated_delta_rule_v2"),
    )
)


def ragged_gated_delta_rule_v2(
    mixed_qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    A_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    has_initial_state: jnp.ndarray | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    chunk_size: int = 64,
    use_qk_norm_in_gdn: bool = True,
    pre_sharded_mixed_qkv: bool = False,
    flat_tp_shard: bool = False,
    apply_silu_in_gdr: bool = False,
    use_recurrent_scan_prefill: bool = False,
    mask_initial_state: bool = False,
    runtime_dtype: object | None = None,
    mesh: object | None = None,
    head_axis: object | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RaggedGatedDeltaRuleV2Config | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Execute packed-inference ragged GDN v2 through eJKernel.

    Args:
        mixed_qkv: Packed Q/K/V token buffer with shape
            ``[tokens, 2 * n_kq * d_k + n_v * d_v]``.
        b: Per-token beta gate input, shape ``[tokens, n_v]``.
        a: Per-token decay gate input, shape ``[tokens, n_v]``.
        recurrent_state: Recurrent state pool, shape
            ``[num_slots, n_v, d_k, d_v]``.
        A_log: Per-value-head log-``A`` parameter.
        dt_bias: Per-value-head ``dt`` bias.
        query_start_loc: CSR-style cumulative token offsets per request.
        state_indices: Mapping from request id to recurrent-state slot.
        distribution: Runtime distribution as an int32 ``[decode_end, prefill_end,
            total]`` triple, where ``total`` (``distribution[2]``) is the number
            of valid sequences.
        has_initial_state: Optional per-request mask indicating whether the
            existing recurrent state should be loaded.
        n_kq: Number of query/key heads.
        n_v: Number of value heads.
        d_k: Query/key head dimension.
        d_v: Value head dimension.
        chunk_size: Prefill chunk size.
        use_qk_norm_in_gdn: Whether to normalize Q/K inside the recurrence.
        pre_sharded_mixed_qkv: Whether ``mixed_qkv`` is already in flat
            tensor-parallel shard layout.
        flat_tp_shard: Prefer flat mixed-QKV head sharding when possible.
        apply_silu_in_gdr: Whether to apply SiLU to the mixed QKV input.
        use_recurrent_scan_prefill: Enable recurrent-scan prefill in supported
            backends.
        mask_initial_state: Whether to use ``has_initial_state`` to zero stale
            recurrent slots for fresh prefill requests.
        runtime_dtype: Runtime dtype override.
        mesh: Optional mesh for tensor-parallel ``shard_map`` execution.
        head_axis: Logical mesh axis used for head sharding.
        platform: Optional implementation family override.
        cfg: Optional operation config.

    Returns:
        ``(updated_recurrent_state, output)`` where ``output`` is packed as
        ``[tokens, n_v * d_v]``.
    """
    if has_initial_state is None:
        has_initial_state = jnp.ones(state_indices.shape[0], dtype=jnp.bool_)

    op = RaggedGatedDeltaRuleV2()
    head_axis = _select_head_shard_axis(
        mesh,
        head_axis,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
    tp_size = mesh_axis_size(mesh, head_axis)
    key_dim = int(n_kq * d_k)
    value_dim = int(n_v * d_v)
    can_flat_shard = (
        mesh is not None
        and head_axis is not None
        and int(tp_size) > 1
        and n_kq % int(tp_size) == 0
        and n_v % int(tp_size) == 0
        and key_dim % int(tp_size) == 0
        and value_dim % int(tp_size) == 0
    )
    can_split_shard = (
        mesh is not None and head_axis is not None and int(tp_size) > 1 and n_v % int(tp_size) == 0 and n_v % n_kq == 0
    )

    if not (flat_tp_shard and can_flat_shard) and not can_split_shard:
        if _has_nontrivial_mesh_axis(mesh) and (
            _is_tpu_pallas_request(platform=platform, cfg=cfg) or _is_gpu_tilelang_request(platform=platform, cfg=cfg)
        ):
            # Backend kernels (TPU Pallas / GPU TileLang) need a shard_map head axis on multi-device meshes;
            # when no mesh axis divides the GDN heads, fall back to XLA which GSPMD partitions itself.
            platform = "xla"
            cfg = (
                dataclasses.replace(cfg, platform="xla", backend="any")
                if cfg is not None
                else RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform="xla", backend="any")
            )
        return op._run_unsharded(
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=runtime_dtype,
            platform=platform,
            cfg=cfg,
        )

    if pre_sharded_mixed_qkv and not (flat_tp_shard and can_flat_shard):
        raise ValueError(
            "pre_sharded_mixed_qkv requires the flat TP shard path; "
            "the split Q/K/V shard path expects unsharded mixed_qkv layout."
        )

    beta_spec = PartitionSpec(None, head_axis)
    state_spec = PartitionSpec(None, head_axis, None, None)
    head_param_spec = PartitionSpec(head_axis)
    replicated = PartitionSpec()

    if flat_tp_shard and can_flat_shard:
        mixed_spec = PartitionSpec(None, head_axis)
        local_n_kq_static = n_kq // int(tp_size)
        local_n_v_static = n_v // int(tp_size)

        if not pre_sharded_mixed_qkv:
            mixed_qkv = _reorder_concatenated_tensor_for_sharding(
                mixed_qkv,
                (key_dim, key_dim, value_dim),
                int(tp_size),
                -1,
            )

        return _executor(
            op,
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            has_initial_state,
            n_kq=local_n_kq_static,
            n_v=local_n_v_static,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=runtime_dtype,
            platform=platform,
            method="shard_map",
            mesh=mesh,
            in_specs=(
                mixed_spec,
                beta_spec,
                beta_spec,
                state_spec,
                head_param_spec,
                head_param_spec,
                replicated,
                replicated,
                replicated,
                replicated,
            ),
            out_specs=(state_spec, mixed_spec),
            check_vma=False,
            _cfg=cfg,
        )

    token_head_spec = PartitionSpec(None, head_axis, None)
    return _executor(
        op,
        mixed_qkv,
        b,
        a,
        recurrent_state,
        A_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        has_initial_state,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        chunk_size=chunk_size,
        use_qk_norm_in_gdn=use_qk_norm_in_gdn,
        apply_silu_in_gdr=apply_silu_in_gdr,
        use_recurrent_scan_prefill=use_recurrent_scan_prefill,
        mask_initial_state=mask_initial_state,
        runtime_dtype=runtime_dtype,
        platform=platform,
        split_qkv_for_head_shard=True,
        method="shard_map",
        mesh=mesh,
        in_specs=(
            token_head_spec,
            token_head_spec,
            token_head_spec,
            beta_spec,
            beta_spec,
            state_spec,
            head_param_spec,
            head_param_spec,
            replicated,
            replicated,
            replicated,
            replicated,
        ),
        out_specs=(state_spec, token_head_spec),
        check_vma=False,
        _cfg=cfg,
    )


ragged_gated_delta_rule_v2_op = ragged_gated_delta_rule_v2


def ragged_gated_delta_rule_v2_with_window_states(
    mixed_qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    A_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    window_positions: jnp.ndarray,
    window_valid: jnp.ndarray,
    has_initial_state: jnp.ndarray | None = None,
    *,
    num_base_slots: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    chunk_size: int = 64,
    use_qk_norm_in_gdn: bool = True,
    pre_sharded_mixed_qkv: bool = False,
    flat_tp_shard: bool = False,
    apply_silu_in_gdr: bool = False,
    use_recurrent_scan_prefill: bool = False,
    mask_initial_state: bool = False,
    runtime_dtype: object | None = None,
    mesh: object | None = None,
    head_axis: object | None = None,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
    cfg: RaggedGatedDeltaRuleV2Config | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Ragged GDN v2 plus the speculative-window state scan in ONE region.

    Speculative decoding needs both the ragged GDN main pass and the per-prefix
    window states (``gdn_spec_window_states``) every verify step. Running them
    as two ``shard_map`` regions materializes the window op's inputs/outputs at
    an extra region boundary each layer (measured as per-layer copy/transpose
    traffic on the 27B verify forward). This entry point runs BOTH inside one
    ``shard_map`` region on the tensor-parallel flat path: the window's per-step
    rows are gathered from the SAME local ``mixed_qkv``/``b``/``a`` shards the
    main pass consumes, and its entry states are a local slice of the same
    state pool, so the only extra boundary traffic is the tiny
    ``window_positions``/``window_valid`` masks in and the stacked states out.

    Falls back to the plain two-call composition on the unsharded and
    split-QKV paths (identical numerics; the fusion is a boundary optimization,
    not a math change).

    Args:
        mixed_qkv: Packed Q/K/V token buffer (see
            :func:`ragged_gated_delta_rule_v2`).
        b: Per-token beta gate input ``[tokens, n_v]``.
        a: Per-token decay gate input ``[tokens, n_v]``.
        recurrent_state: Recurrent state pool ``[num_slots, n_v, d_k, d_v]``.
        A_log: Per-value-head log-``A`` parameter.
        dt_bias: Per-value-head ``dt`` bias.
        query_start_loc: CSR-style cumulative token offsets per request.
        state_indices: Request-to-state-slot mapping.
        distribution: Runtime ``[decode_end, prefill_end, total]`` triple.
        window_positions: ``[num_base_slots, num_steps]`` int32 packed-token
            positions of each slot's window steps (clipped in-range).
        window_valid: ``[num_base_slots, num_steps]`` per-step validity mask.
        has_initial_state: Optional per-request state validity mask.
        num_base_slots: Number of live state rows (the window scan's batch).
        n_kq: GLOBAL number of query/key heads.
        n_v: GLOBAL number of value heads.
        d_k: Query/key head dimension.
        d_v: Value head dimension.
        chunk_size: Prefill chunk size for the main pass.
        use_qk_norm_in_gdn: Whether to normalize Q/K inside the recurrence.
        pre_sharded_mixed_qkv: Whether ``mixed_qkv`` is already flat-sharded.
        flat_tp_shard: Prefer flat mixed-QKV head sharding when possible.
        apply_silu_in_gdr: Whether SiLU still needs applying to ``mixed_qkv``
            (also forwarded to the window scan's row prep).
        use_recurrent_scan_prefill: Enable recurrent-scan prefill in supported
            backends.
        mask_initial_state: Whether ``has_initial_state`` zeroes stale slots.
        runtime_dtype: Runtime dtype override for the main pass.
        mesh: Optional mesh for tensor-parallel ``shard_map`` execution.
        head_axis: Logical mesh axis used for head sharding.
        platform: Optional implementation family override (both sub-ops).
        cfg: Optional main-pass operation config.

    Returns:
        ``(updated_recurrent_state, output, window_states)`` where
        ``window_states`` is ``[num_steps, num_base_slots, n_v, d_k, d_v]`` in
        ``recurrent_state.dtype`` (the per-prefix candidate states).
    """
    from .gdn_spec_window import GdnSpecWindowStates, GdnSpecWindowStatesConfig

    if has_initial_state is None:
        has_initial_state = jnp.ones(state_indices.shape[0], dtype=jnp.bool_)

    op = RaggedGatedDeltaRuleV2()
    window_op = GdnSpecWindowStates()
    head_axis = _select_head_shard_axis(mesh, head_axis, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v)
    tp_size = mesh_axis_size(mesh, head_axis)
    key_dim = int(n_kq * d_k)
    value_dim = int(n_v * d_v)
    can_flat_shard = (
        mesh is not None
        and head_axis is not None
        and int(tp_size) > 1
        and n_kq % int(tp_size) == 0
        and n_v % int(tp_size) == 0
        and key_dim % int(tp_size) == 0
        and value_dim % int(tp_size) == 0
    )
    window_cfg = GdnSpecWindowStatesConfig(platform=platform or "auto")
    run_cfg = cfg or RaggedGatedDeltaRuleV2Config(chunk_size=chunk_size, platform=platform or "auto")

    if not (flat_tp_shard and can_flat_shard):
        # Unsharded / split-QKV configurations: keep the existing two-call
        # composition (the fusion only pays off on the flat TP path). The
        # window scan runs FIRST: it reads the window-entry state, and the
        # main-pass executor may donate the pool buffer in eager use.
        #
        # Same precondition as the main pass: neither op can run as a TPU Pallas
        # kernel outside a shard_map region on a multi-device mesh. Mosaic would
        # otherwise reject the window scan with "Mosaic kernels cannot be
        # automatically partitioned", which points at the kernel rather than at
        # the mesh/head-count mismatch that actually caused it.
        if _is_tpu_pallas_request(platform=platform, cfg=run_cfg) and _has_nontrivial_mesh_axis(mesh):
            raise ValueError(
                "TPU Pallas ragged GDN with speculative window states requires a non-replicated "
                f"shard_map axis on multi-device meshes. No mesh axis divides n_kq={n_kq}, n_v={n_v}, "
                f"d_k={d_k}, d_v={d_v}; mesh axes={_mesh_axis_items(mesh)}. Shard a head axis (so the "
                'fused path engages) or request platform="xla".'
            )
        flat_positions = window_positions.reshape(-1)
        num_steps = int(window_positions.shape[1])
        qkv_rows = mixed_qkv[flat_positions].reshape(num_base_slots, num_steps, -1)
        b_rows = b[flat_positions].reshape(num_base_slots, num_steps, -1)
        a_rows = a[flat_positions].reshape(num_base_slots, num_steps, -1)
        window_states = window_op.run(
            qkv_rows,
            b_rows,
            a_rows,
            A_log,
            dt_bias,
            window_valid,
            recurrent_state[:num_base_slots],
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            apply_silu=apply_silu_in_gdr,
            platform=platform,
            cfg=window_cfg,
        )
        new_state, output = ragged_gated_delta_rule_v2(
            mixed_qkv,
            b,
            a,
            recurrent_state,
            A_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            has_initial_state,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            pre_sharded_mixed_qkv=pre_sharded_mixed_qkv,
            flat_tp_shard=flat_tp_shard,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=runtime_dtype,
            mesh=mesh,
            head_axis=head_axis,
            platform=platform,
            cfg=cfg,
        )
        return new_state, output, window_states

    local_n_kq = n_kq // int(tp_size)
    local_n_v = n_v // int(tp_size)
    if not pre_sharded_mixed_qkv:
        mixed_qkv = _reorder_concatenated_tensor_for_sharding(
            mixed_qkv,
            (key_dim, key_dim, value_dim),
            int(tp_size),
            -1,
        )

    run_chunk_size = int(chunk_size if chunk_size is not None else run_cfg.chunk_size)
    num_steps = int(window_positions.shape[1])

    def _wrapped(
        local_mixed_qkv,
        local_b,
        local_a,
        local_state,
        local_A_log,
        local_dt_bias,
        local_qsl,
        local_si,
        local_dist,
        local_has_initial_state,
        local_window_positions,
        local_window_valid,
    ):
        """One-region body: ragged GDN main pass + spec-window state scan.

        Both consume the SAME per-shard tensors; the window rows are gathered
        locally so no extra pool/row traffic crosses the region boundary.
        """
        new_state, output = op.run(
            mixed_qkv=local_mixed_qkv,
            b=local_b,
            a=local_a,
            recurrent_state=local_state,
            A_log=local_A_log,
            dt_bias=local_dt_bias,
            query_start_loc=local_qsl,
            state_indices=local_si,
            distribution=local_dist,
            has_initial_state=local_has_initial_state,
            n_kq=local_n_kq,
            n_v=local_n_v,
            d_k=d_k,
            d_v=d_v,
            chunk_size=run_chunk_size,
            use_qk_norm_in_gdn=use_qk_norm_in_gdn,
            apply_silu_in_gdr=apply_silu_in_gdr,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=mask_initial_state,
            runtime_dtype=runtime_dtype,
            platform=platform,
            cfg=run_cfg,
        )
        flat_positions = local_window_positions.reshape(-1)
        qkv_rows = local_mixed_qkv[flat_positions].reshape(num_base_slots, num_steps, -1)
        b_rows = local_b[flat_positions].reshape(num_base_slots, num_steps, -1)
        a_rows = local_a[flat_positions].reshape(num_base_slots, num_steps, -1)
        window_states = window_op.run(
            qkv_rows,
            b_rows,
            a_rows,
            local_A_log,
            local_dt_bias,
            local_window_valid,
            local_state[:num_base_slots],
            n_kq=local_n_kq,
            n_v=local_n_v,
            d_k=d_k,
            d_v=d_v,
            apply_silu=apply_silu_in_gdr,
            platform=platform,
            cfg=window_cfg,
        )
        return new_state, output, window_states

    beta_spec = PartitionSpec(None, head_axis)
    state_spec = PartitionSpec(None, head_axis, None, None)
    head_param_spec = PartitionSpec(head_axis)
    replicated = PartitionSpec()
    mixed_spec = PartitionSpec(None, head_axis)
    window_out_spec = PartitionSpec(None, None, head_axis, None, None)

    shard_map_fn = jax.shard_map(
        _wrapped,
        mesh=mesh_to_jax_mesh(mesh),
        in_specs=(
            mixed_spec,
            beta_spec,
            beta_spec,
            state_spec,
            head_param_spec,
            head_param_spec,
            replicated,
            replicated,
            replicated,
            replicated,
            replicated,
            replicated,
        ),
        out_specs=(state_spec, mixed_spec, window_out_spec),
        check_vma=False,
    )
    return shard_map_fn(
        mixed_qkv,
        b,
        a,
        recurrent_state,
        A_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        has_initial_state,
        window_positions,
        window_valid,
    )


def ragged_gdn_conv_decode_head_sharded(
    conv_input: jnp.ndarray,
    b_raw: jnp.ndarray,
    a_raw: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_pool: jnp.ndarray,
    recurrent_pool: jnp.ndarray,
    A_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    token_slots: jnp.ndarray,
    token_init: jnp.ndarray,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    use_qk_l2norm: bool = True,
    apply_silu: bool = True,
    conv_output_dtype: object | None = None,
    out_dtype: object = jnp.float32,
    pre_sharded: bool = False,
    mesh: object | None = None,
    head_axis: object | None = None,
    allow_axis_fallback: bool = True,
    platform: Literal["triton", "pallas", "cuda", "tilelang", "xla", "auto", "cute"] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused causal Conv1D + SiLU + L2Norm + GDN single-token decode with head sharding.

    Dispatches through :data:`ejkernel.kernels._registry.kernel_registry`
    (``"ragged_gdn_conv_decode"``). Auto uses TileLang on NVIDIA GPUs, TPU
    Pallas on TPUs where supported, or the portable XLA reference. An explicit
    Triton request on a single GPU uses the race-free fused conv + grouped GDN
    decode backend. Live tokens must have distinct slots.

    Follows the same ``head_axis`` sharding contract as
    :func:`ragged_causal_conv1d_head_sharded`: when ``mesh`` and ``head_axis``
    enable head sharding, ``conv_pool`` is expected in per-``head_axis``-shard
    interleaved feature order. When ``pre_sharded`` is ``True``, ``conv_input``
    and ``conv_weight`` are assumed to already carry that interleaved layout,
    eliminating all ICI feature permutations.

    When ``head_axis`` has size 1 (or is ``None``) on a multi-device mesh and
    ``allow_axis_fallback=True`` (with ``pre_sharded=False``), this wrapper
    selects an alternate divisible non-pipeline mesh axis via
    :func:`_select_head_shard_axis`, interleaves canonical ``conv_input``,
    ``conv_weight``, and ``conv_pool`` across that axis for ``jax.shard_map``,
    and deinterleaves ``updated_conv_pool`` back to canonical ``[Q|K|V]`` order
    on return.

    Returns:
        ``(out [T, n_v, d_v], updated_conv_pool, updated_recurrent_pool)``.
    """
    n_kq = int(n_kq)
    n_v = int(n_v)
    d_k = int(d_k)
    d_v = int(d_v)
    if n_kq <= 0 or n_v <= 0 or d_k <= 0 or d_v <= 0:
        raise ValueError(
            f"n_kq, n_v, d_k, and d_v must be positive integers, got n_kq={n_kq}, n_v={n_v}, d_k={d_k}, d_v={d_v}."
        )
    if n_v % n_kq != 0:
        raise ValueError(f"n_v ({n_v}) must be divisible by n_kq ({n_kq}).")

    tp_size = int(mesh_axis_size(mesh, head_axis))
    key_dim = n_kq * d_k
    value_dim = n_v * d_v
    split_sizes = (key_dim, key_dim, value_dim)
    can_head_shard = (
        mesh is not None
        and head_axis is not None
        and tp_size > 1
        and n_kq % tp_size == 0
        and n_v % tp_size == 0
        and all(size % tp_size == 0 for size in split_sizes)
    )

    def _resolve_impl(*, allow_pallas: bool, allow_tilelang: bool):
        requested = platform or "auto"
        requested_key = str(getattr(requested, "value", requested)).lower()
        if requested_key == "triton":
            if triton is not None and jax.default_backend() == "gpu" and jax.device_count() == 1:
                import_module("ejkernel.kernels._triton.gated_delta_rule_grouped_decode")
                return kernel_registry.get("ragged_gdn_conv_decode", platform=Platform.TRITON, backend=Backend.GPU)
            requested_key = "xla"
        if requested_key in ("auto", "tilelang") and allow_tilelang:
            import_module("ejkernel.kernels._tilelang.gated_delta_rule_grouped_decode")
            return kernel_registry.get("ragged_gdn_conv_decode", platform=Platform.TILELANG, backend=Backend.GPU)
        if requested_key == "tilelang" and not allow_tilelang:
            requested_key = "xla"
        if not allow_pallas and requested_key in ("auto", "pallas"):
            requested_key = "xla"
        resolved_platform = detect_platform(
            "ragged_gdn_conv_decode",
            requested_key,
            prefer_tilelang=allow_tilelang,
        )
        if resolved_platform == Platform.TRITON:
            resolved_platform = Platform.XLA
        if resolved_platform == Platform.TILELANG and not allow_tilelang:
            resolved_platform = Platform.XLA
        if resolved_platform == Platform.PALLAS:
            resolved_backend = Backend.TPU
        elif resolved_platform == Platform.TILELANG:
            resolved_backend = Backend.GPU
        else:
            resolved_backend = Backend.ANY
        return kernel_registry.get(
            "ragged_gdn_conv_decode",
            platform=resolved_platform,
            backend=resolved_backend,
        )

    active_axis = head_axis
    active_shards = tp_size
    deinterleave_conv_pool = False

    if not can_head_shard:
        if pre_sharded:
            raise ValueError(
                "pre_sharded=True requires valid head-axis sharding over mesh/head_axis "
                f"(got tp_size={tp_size}, n_kq={n_kq}, n_v={n_v})."
            )
        if allow_axis_fallback and mesh is not None and _has_nontrivial_mesh_axis(mesh):
            alt_axis = _select_head_shard_axis(mesh, head_axis, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v)
            if _supports_head_shard(mesh, axis_name=alt_axis, n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v):
                active_axis = alt_axis
                active_shards = int(mesh_axis_size(mesh, alt_axis))
                deinterleave_conv_pool = True
                can_head_shard = True

    if not can_head_shard:
        allow_pallas = _is_tpu_pallas_request(platform=platform, cfg=None) and not _has_nontrivial_mesh_axis(mesh)
        allow_tilelang = _is_gpu_tilelang_request(platform=platform, cfg=None) and not _has_nontrivial_mesh_axis(mesh)
        impl = _resolve_impl(allow_pallas=allow_pallas, allow_tilelang=allow_tilelang)
        return impl(
            conv_input,
            b_raw,
            a_raw,
            conv_weight,
            conv_pool,
            recurrent_pool,
            A_log,
            dt_bias,
            token_slots,
            token_init,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            conv_output_dtype=conv_output_dtype,
            out_dtype=out_dtype,
        )

    if not pre_sharded:
        conv_input = _reorder_concatenated_tensor_for_sharding(conv_input, split_sizes, active_shards, -1)
        conv_weight = _reorder_concatenated_tensor_for_sharding(conv_weight, split_sizes, active_shards, 0)
        if deinterleave_conv_pool:
            conv_pool = _reorder_concatenated_tensor_for_sharding(conv_pool, split_sizes, active_shards, 1)

    local_n_kq = n_kq // active_shards
    local_n_v = n_v // active_shards
    impl = _resolve_impl(
        allow_pallas=_is_tpu_pallas_request(platform=platform, cfg=None),
        allow_tilelang=_is_gpu_tilelang_request(platform=platform, cfg=None),
    )

    def _wrapped(l_x, l_b, l_a, l_w, l_cp, l_rp, l_A, l_dt, l_slots, l_init):
        return impl(
            l_x,
            l_b,
            l_a,
            l_w,
            l_cp,
            l_rp,
            l_A,
            l_dt,
            l_slots,
            l_init,
            n_kq=local_n_kq,
            n_v=local_n_v,
            d_k=d_k,
            d_v=d_v,
            use_qk_l2norm=use_qk_l2norm,
            apply_silu=apply_silu,
            conv_output_dtype=conv_output_dtype,
            out_dtype=out_dtype,
        )

    feat_spec = PartitionSpec(None, active_axis)
    head_spec = PartitionSpec(active_axis)
    w_spec = PartitionSpec(active_axis, None)
    conv_pool_spec = PartitionSpec(None, active_axis, None)
    rec_pool_spec = PartitionSpec(None, active_axis, None, None)
    out_spec = PartitionSpec(None, active_axis, None)
    replicated = PartitionSpec()

    shard_map_fn = jax.shard_map(
        _wrapped,
        mesh=mesh_to_jax_mesh(mesh),
        in_specs=(
            feat_spec,
            feat_spec,
            feat_spec,
            w_spec,
            conv_pool_spec,
            rec_pool_spec,
            head_spec,
            head_spec,
            replicated,
            replicated,
        ),
        out_specs=(out_spec, conv_pool_spec, rec_pool_spec),
        check_vma=False,
    )
    out, updated_conv_pool, updated_rec_pool = shard_map_fn(
        conv_input,
        b_raw,
        a_raw,
        conv_weight,
        conv_pool,
        recurrent_pool,
        A_log,
        dt_bias,
        token_slots,
        token_init,
    )
    if deinterleave_conv_pool:
        updated_conv_pool = _deinterleave_concatenated_tensor_from_sharding(
            updated_conv_pool, split_sizes, active_shards, 1
        )
    return out, updated_conv_pool, updated_rec_pool


__all__ = (
    "KERNEL_TILE_POLICIES",
    "KernelTilePolicy",
    "RaggedGatedDeltaRuleV2",
    "normalize_kernel_tile_policy",
    "ragged_gated_delta_rule",
    "ragged_gated_delta_rule_decode_only",
    "ragged_gated_delta_rule_mixed_prefill",
    "ragged_gated_delta_rule_v2",
    "ragged_gated_delta_rule_v2_op",
    "ragged_gdn_conv_decode_head_sharded",
    "set_gdn_kernel_tile_policy",
)
