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

"""Mixture of Experts (MoE) layer implementations for EasyDeL.

This module provides a comprehensive implementation of Mixture of Experts (MoE) layers
for large-scale neural networks. It includes support for various routing strategies,
load balancing techniques, and distributed training optimizations.

Key Components:
    - **BaseMoeModule**: Abstract base class for MoE implementations with common
      utilities for routing, permutation, and metric computation.
    - **ParallelMoELinear**: Batched linear transformation layer for expert networks
      with support for ragged and grouped matrix multiplication.
    - **Routing Strategies**: Multiple routing algorithms including top-k, switch,
      expert choice, and hash-based routing.
    - **Load Balancing**: Various strategies to ensure balanced expert utilization
      including standard, switch transformer, and expert choice methods.
    - **Distributed Support**: Full support for expert parallelism (EP), tensor
      parallelism (TP), and data parallelism (DP) with optimized all-to-all
      communication patterns.

The module is designed for efficient execution on TPUs and GPUs with optimizations
for:
    - Custom VJP for gradient-efficient sorting operations
    - Pallas-based grouped matrix multiplication kernels for TPUs
    - Ragged tensor operations for variable-length expert assignments
    - Automatic sharding and partitioning for distributed training

Example:
    >>> from easydel.layers import BaseMoeModule, ParallelMoELinear
    >>> # Create a custom MoE layer by extending BaseMoeModule
    >>> class CustomMoE(BaseMoeModule):
    ...     def __init__(self, config):
    ...         super().__init__(config)
    ...         # Initialize gate and expert layers
    ...     def forward(self, hidden_states):
    ...         # Implement forward pass using _moe_call_standard helper
    ...         return self._moe_call_standard(...)
"""

from __future__ import annotations

import inspect
import math
import typing
import typing as tp
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    GroupedMatmulConfig,
    direct_moe_decode,
    direct_moe_decode_tilelang_available,
    grouped_matmul,
    grouped_matmul_channelwise_pallas_tiles,
)
from jax import numpy as jnp
from jax import shard_map
from jax._src.mesh import AxisType, MeshAxisName
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Float
from spectrax import common_types

from easydel.infra.sharding import inference_mode_forces_decode, resolve_stage_mesh
from easydel.layers.norms import apply_expert_rms_norm
from easydel.utils.helpers import check_bool_flag
from easydel.utils.inference_mode import is_inference_mode

from ._communication_utils import (
    MoeFusedHooks,
    MoeLoadBalancingStrategy,
    MoEMethods,
    MoeMetrics,
    MoeRoutingStrategy,
    _inverse_permutation,
    _moe_row_gather_kernels,
    _moe_row_gather_quantized_kernel,
    _moe_row_gather_sum_entry,
    _moe_row_gather_sum_packed_kernel,
    _moe_row_scatter_kernel,
    _try_gpu_moe_route_sort,
    build_ep_all_to_all_recv_expert_indices,
    build_ep_traffic_matrix,
    chunk_group_sizes,
    clip_ep_group_sizes,
    ep_batch_all_to_all_peer_capacity,
    ep_batch_receive_buffer_rows,
    ep_local_sort_masked,
    ep_local_unsort_masked,
    ep_permute_and_pack,
    ep_unpack_and_unpermute,
    get_all_to_all_params,
    get_experts_location,
    get_moe_partition_spec,
    local_permute,
    permute,
    replicated_expert_combine,
    replicated_expert_psum_unpermute,
    resolve_eformer_axis,
    row_gather_valid_prefix_unsupported_reason,
    sort_activations,
    sort_activations_valid_prefix,
    unpermute,
)
from ._expert_stats import active_expert_load_recorder, maybe_record_group_sizes
from ._layout_planner import auto_moe_chunk_size, ep_carries_batch_inactive_reason, validate_moe_layout

if typing.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

logger = get_logger(__name__)


def _hierarchical_tpu_all_gather_groups(axis_size: int) -> tuple[list[list[int]], ...] | None:
    """Factor a large TPU FSDP axis into stages of size ``<= 8`` preserving shard order.

    XLA TPU lowers ``psum_scatter`` (the VJP of ``all_gather``) on 1-D axes of
    size ``>= 16`` into a full unsharded ``all-reduce`` followed by a slice,
    wasting both ICI bandwidth and unsharded gradient HBM. Chaining staged
    ``all_gather(..., axis_index_groups=groups, tiled=True)`` calls with each
    stage factor ``<= 8`` (preferring an intra-host group of 4 first) produces
    the exact same shard concatenation order in forward without transposes or
    permutations, while every backward stage emits a native TPU
    ``reduce-scatter``.

    Returns:
        Tuple of per-stage ``axis_index_groups`` lists when ``axis_size >= 16``
        factors cleanly into factors ``<= 8``, otherwise ``None``.
    """
    if axis_size <= 8:
        return None
    factors: list[int] = []
    rem = int(axis_size)
    # Prefer an intra-host 4-chip first stage (exact host size on TPU v4/v5p,
    # half-host on v5e/v6e), then keep every subsequent stage <= 8 so XLA TPU
    # lowers every VJP stage to a native reduce-scatter.
    if rem % 4 == 0:
        factors.append(4)
        rem //= 4
    while rem > 8:
        picked = None
        for cand in (4, 8, 6, 5, 3, 2):
            if rem % cand == 0:
                picked = cand
                break
        if picked is None:
            return None
        factors.append(picked)
        rem //= picked
    if rem > 1:
        factors.append(rem)
    if len(factors) < 2:
        return None

    stages: list[list[list[int]]] = []
    stride = 1
    for factor in factors:
        block = stride * factor
        groups: list[list[int]] = []
        for outer_base in range(0, axis_size, block):
            for offset in range(stride):
                groups.append([outer_base + offset + m * stride for m in range(factor)])
        stages.append(groups)
        stride = block
    return tuple(stages)


def _anchored_zeros_like(
    anchor: jax.Array,
    specs: tp.Sequence[tuple[tuple[int, ...], tp.Any]],
) -> tuple[jax.Array, list[jax.Array]]:
    """Materialize zero buffers anchored to a layer-unique runtime tensor.

    XLA's ``HloCSE`` merges identical zero-input ``broadcast(0.0)`` constants
    across every MoE layer's chunk loop into a single ``ENTRY`` constant.
    ``CopyInsertion`` then sees every layer's ``while`` loop mutating that
    shared zero buffer in place and hoists full-size ``copy(%broadcast)``
    allocations to ``ENTRY`` ``t=0``, keeping all layers' forward and backward
    chunk accumulators live simultaneously across the entire step.

    Threading only 0-D scalar zeros (2-4 bytes each) alongside a layer-unique
    ``anchor`` through :func:`jax.lax.optimization_barrier` and broadcasting to
    each target shape *after* the barrier gives every buffer a distinct HLO
    data dependency on its layer's runtime input/cotangent, preventing CSE
    across layers and intra-layer same-shape buffers alike while adding
    negligible barrier payload.

    Args:
        anchor: Layer-unique runtime array (e.g. ``x_chunks`` in forward or
            ``g_out`` in backward) that sequences buffer allocation to the
            layer's actual execution window.
        specs: Sequence of ``(shape, dtype)`` pairs for the zero buffers to
            materialize.

    Returns:
        ``(anchored, buffers)`` where ``anchored`` is the barrier-threaded
        replacement for ``anchor`` and ``buffers`` are the materialized zero
        arrays matching ``specs``.
    """
    if not specs:
        return anchor, []
    scalar_zeros = tuple(jnp.zeros((), dtype=dtype) for _, dtype in specs)
    barrier_out = jax.lax.optimization_barrier((anchor, *scalar_zeros))
    anchored = barrier_out[0]
    bufs = [jnp.broadcast_to(z, shape) for z, (shape, _) in zip(barrier_out[1:], specs, strict=True)]
    return anchored, bufs


def _closure_convert_all_tracers(
    fn: Callable[[tp.Any], tp.Any],
    example_arg: tp.Any,
) -> tuple[Callable[..., tp.Any], list[tp.Any], tp.Any]:
    """Closure-convert ``fn``, hoisting every captured JAX tracer (including non-differentiable ones).

    Unlike :func:`jax.closure_convert` - which filters captured constants through
    ``_maybe_perturbed`` and leaves integer/boolean ``DynamicJaxprTracer`` values
    (such as ``jax.lax.axis_index`` or ``group_starts``/``group_ends``) inside the
    returned function's Python closure - this helper hoists *all* captured
    :class:`jax.core.Tracer` instances into explicit positional arguments.

    When :func:`_anchored_chunk_map` runs inside ``jax.checkpoint`` +
    ``jax.shard_map``, leaving a forward-trace integer ``DynamicJaxprTracer``
    captured inside ``converted_fn`` leaks that out-of-scope tracer into the
    rematerialized backward trace and top-level ``jax.jit`` jaxpr, causing
    ``traced._consts`` to become non-empty and AOT ``lower().compile()`` to fail
    with a ``+1`` input-count mismatch per MoE layer.

    Args:
        fn: Pure (or debug-callback-instrumented) callable accepting one pytree
            argument matching ``example_arg``.
        example_arg: Abstract example input pytree (``ShapeDtypeStruct`` leaves)
            used to trace ``fn``.

    Returns:
        Tuple ``(converted_fn, tracer_consts, out_struct)`` where
        ``converted_fn(arg, *tracer_consts)`` evaluates the detached jaxpr with
        zero captured tracers, ``tracer_consts`` is the flat list of hoisted
        tracer values, and ``out_struct`` is the output ``ShapeDtypeStruct``
        pytree.
    """
    closed_jaxpr, out_struct = jax.make_jaxpr(fn, return_shape=True)(example_arg)
    consts = list(closed_jaxpr.consts)
    jaxpr = closed_jaxpr.with_consts(()) if hasattr(closed_jaxpr, "with_consts") else closed_jaxpr.jaxpr
    _, out_treedef = jax.tree_util.tree_flatten(out_struct)

    is_tracer = [isinstance(c, jax.core.Tracer) for c in consts]
    static_consts = [c for c, t in zip(consts, is_tracer, strict=True) if not t]
    tracer_consts = [c for c, t in zip(consts, is_tracer, strict=True) if t]

    def converted_fn(arg: tp.Any, *aux_in: tp.Any) -> tp.Any:
        in_leaves = jax.tree_util.tree_leaves(arg)
        static_iter = iter(static_consts)
        tracer_iter = iter(aux_in)
        merged_consts = [next(tracer_iter) if t else next(static_iter) for t in is_tracer]
        out_flat = jax.core.eval_jaxpr(jaxpr, merged_consts, *in_leaves)
        return jax.tree_util.tree_unflatten(out_treedef, out_flat)

    return converted_fn, tracer_consts, out_struct


def _anchored_chunk_map(
    chunk_fn: Callable[[tp.Any], tp.Any],
    xs_chunks: tp.Any,
) -> tp.Any:
    """Map ``chunk_fn`` over leading chunk axis 0 with per-chunk remat and anchored buffers.

    Replaces ``jax.lax.scan(jax.checkpoint(...), None, xs_chunks)`` in the
    chunked MoE dispatch paths to avoid two JAX/XLA traps when nested inside
    outer layer rematerialization (``auto_remat(..., policy="nothing_saveable")``):

    1. **Hoisted zero-init copies**: ``jax.lax.scan`` and its transpose
       allocate extensive output buffers and loop-carried weight-gradient
       accumulators from zero-input ``broadcast(0.0)`` constants that sit
       outside the outer remat barrier. XLA ``HloCSE`` merges them across all
       MoE layers and ``CopyInsertion`` hoists full-size copies to ``ENTRY``
       ``t=0``, causing O(num_layers) HBM blowup.
    2. **Spurious forward barrier**: under JAX's default ``remat2`` lowering,
       ``_scan_partial_eval_custom`` partially evaluates the inner
       ``jax.checkpoint`` body to hoist loop-invariant residuals, emitting an
       unnecessary ``optimization_barrier`` inside the *forward* ``while`` loop
       on every MoE layer.

    Using :func:`_closure_convert_all_tracers` + :func:`jax.custom_vjp` +
    :func:`jax.lax.fori_loop` with :func:`_anchored_zeros_like` recomputes only
    one chunk at a time in reverse order during backward, anchors every
    forward/backward loop buffer to its layer's runtime input/cotangent, keeps
    FSDP-gathered expert weights outside the barrier so XLA's latency hiding
    scheduler can still prefetch them across layers, and hoists all captured
    tracers (including non-differentiable integer tracers) so AOT
    ``lower().compile()`` sees zero leaked closure constants.

    Args:
        chunk_fn: Pure (or debug-callback-instrumented) callable taking one
            chunk slice with leading axis 0 removed from every leaf of
            ``xs_chunks``.
        xs_chunks: Pytree of chunked input arrays sharing leading dimension
            ``num_chunks``.

    Returns:
        Pytree of stacked chunk outputs with leading dimension ``num_chunks``.
    """
    xs_leaves, xs_treedef = jax.tree_util.tree_flatten(xs_chunks)
    if not xs_leaves:
        raise ValueError("_anchored_chunk_map requires at least one array leaf.")
    num_chunks = int(xs_leaves[0].shape[0])
    ex_leaves = [jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype) for leaf in xs_leaves]
    ex_chunk = jax.tree_util.tree_unflatten(xs_treedef, ex_leaves)
    converted_fn, aux_args, out_struct = _closure_convert_all_tracers(chunk_fn, ex_chunk)

    out_leaves_struct, out_treedef = jax.tree_util.tree_flatten(out_struct)
    if not out_leaves_struct:
        return jax.tree_util.tree_unflatten(out_treedef, [])
    out_specs = [((num_chunks, *s.shape), s.dtype) for s in out_leaves_struct]

    @jax.custom_vjp
    def _run(xs_in: tp.Any, aux_in: tuple[jax.Array, ...]) -> tp.Any:
        in_leaves = jax.tree_util.tree_leaves(xs_in)
        anchor0, out_bufs = _anchored_zeros_like(in_leaves[0], out_specs)
        in_leaves_anchored = [anchor0, *in_leaves[1:]]

        def _fwd_body(i: jax.Array, acc: list[jax.Array]) -> list[jax.Array]:
            chunk_leaves = [jax.lax.dynamic_index_in_dim(leaf, i, axis=0, keepdims=False) for leaf in in_leaves_anchored]
            chunk_in = jax.tree_util.tree_unflatten(xs_treedef, chunk_leaves)
            y_c = converted_fn(chunk_in, *aux_in)
            y_leaves = jax.tree_util.tree_leaves(y_c)
            return [jax.lax.dynamic_update_index_in_dim(buf, y, i, axis=0) for buf, y in zip(acc, y_leaves, strict=True)]

        final_bufs = jax.lax.fori_loop(0, num_chunks, _fwd_body, out_bufs)
        return jax.tree_util.tree_unflatten(out_treedef, final_bufs)

    def _run_fwd(xs_in: tp.Any, aux_in: tuple[jax.Array, ...]) -> tuple[tp.Any, tuple[tp.Any, tuple[jax.Array, ...]]]:
        return _run(xs_in, aux_in), (xs_in, aux_in)

    def _run_bwd(
        res: tuple[tp.Any, tuple[jax.Array, ...]],
        g_out: tp.Any,
    ) -> tuple[tp.Any, tuple[tp.Any, ...]]:
        xs_in, aux_in = res
        in_leaves = jax.tree_util.tree_leaves(xs_in)
        g_leaves = jax.tree_util.tree_leaves(g_out)

        xs_diff_idx = [idx for idx, leaf in enumerate(in_leaves) if jnp.issubdtype(leaf.dtype, jnp.inexact)]
        aux_diff_idx = [idx for idx, leaf in enumerate(aux_in) if jnp.issubdtype(leaf.dtype, jnp.inexact)]

        dxs_specs = [(in_leaves[idx].shape, in_leaves[idx].dtype) for idx in xs_diff_idx]
        daux_specs = [(aux_in[idx].shape, aux_in[idx].dtype) for idx in aux_diff_idx]
        anchor_g, all_bufs = _anchored_zeros_like(g_leaves[0], dxs_specs + daux_specs)
        g_leaves_anchored = [anchor_g, *g_leaves[1:]]
        dxs_init = all_bufs[: len(dxs_specs)]
        daux_init = all_bufs[len(dxs_specs) :]

        def _bwd_body(
            i: jax.Array, carry: tuple[list[jax.Array], list[jax.Array]]
        ) -> tuple[list[jax.Array], list[jax.Array]]:
            dxs_bufs, daux_accs = carry
            idx = (num_chunks - 1) - i
            chunk_leaves = [jax.lax.dynamic_index_in_dim(leaf, idx, axis=0, keepdims=False) for leaf in in_leaves]
            g_chunk_leaves = [
                jax.lax.dynamic_index_in_dim(leaf, idx, axis=0, keepdims=False) for leaf in g_leaves_anchored
            ]
            g_chunk = jax.tree_util.tree_unflatten(out_treedef, g_chunk_leaves)

            diff_x_c = tuple(chunk_leaves[k] for k in xs_diff_idx)
            diff_aux = tuple(aux_in[k] for k in aux_diff_idx)

            def _diff_chunk(dx_vals: tuple[jax.Array, ...], daux_vals: tuple[jax.Array, ...]) -> tp.Any:
                merged_x = list(chunk_leaves)
                for k, val in zip(xs_diff_idx, dx_vals, strict=True):
                    merged_x[k] = val
                merged_aux = list(aux_in)
                for k, val in zip(aux_diff_idx, daux_vals, strict=True):
                    merged_aux[k] = val
                return converted_fn(jax.tree_util.tree_unflatten(xs_treedef, merged_x), *merged_aux)

            _, vjp_fn = jax.vjp(_diff_chunk, diff_x_c, diff_aux)
            gx_c, gaux_c = vjp_fn(g_chunk)
            dxs_bufs = [
                jax.lax.dynamic_update_index_in_dim(buf, g, idx, axis=0) for buf, g in zip(dxs_bufs, gx_c, strict=True)
            ]
            daux_accs = [jnp.add(acc, g) for acc, g in zip(daux_accs, gaux_c, strict=True)]
            return dxs_bufs, daux_accs

        dxs_final, daux_final = jax.lax.fori_loop(0, num_chunks, _bwd_body, (dxs_init, daux_init))

        dxs_full: list[tp.Any] = [None for _ in in_leaves]
        for k, buf in zip(xs_diff_idx, dxs_final, strict=True):
            dxs_full[k] = buf
        daux_full: list[tp.Any] = [None for _ in aux_in]
        for k, acc in zip(aux_diff_idx, daux_final, strict=True):
            daux_full[k] = acc
        return jax.tree_util.tree_unflatten(xs_treedef, dxs_full), tuple(daux_full)

    _run.defvjp(_run_fwd, _run_bwd)
    return _run(xs_chunks, tuple(aux_args))


def _default_ffn_activation(
    act_fn: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array, jax.Array | None], jax.Array]:
    """Return the default expert activation for ``act_fn``.

    Gated experts compute ``act_fn(w0) * w1`` (SwiGLU-style); ungated experts (no up
    projection, ``w1 is None``) compute ``act_fn(w0)``.

    Args:
        act_fn: Pointwise activation applied to the gate (or sole up) projection.

    Returns:
        A callable ``(w0, w1) -> intermediate``.
    """

    def ffn_activation(x0: jax.Array, x1: jax.Array | None) -> jax.Array:
        """Default expert activation: ``act_fn(x0) * x1``, or ``act_fn(x0)`` when ``x1`` is ``None``.

        Args:
            x0: Gate-projection output (the sole up projection for ungated experts).
            x1: Up-projection output, or ``None`` for ungated experts.

        Returns:
            Element-wise activation output with the shape of ``x0``.
        """
        if x1 is None:
            return act_fn(x0)
        return act_fn(x0) * x1

    return ffn_activation


class _QuantizedRows(tp.NamedTuple):
    """Dispatch rows in the A8 form of ``grouped_matmul_channelwise``: int8 codes ``[rows, H]``, f32 scale ``[rows, 1]``."""

    codes: jax.Array
    scale: jax.Array


class _PackedRows(tp.NamedTuple):
    """Down-projection rows as int32 in the ``moe_row_gather`` paired layout (the bf16 bits, DMA-ready)."""

    packed: jax.Array
    hidden: int
    pair_width: int


def _prefill_prequantize_dispatch_rows(consumers: tp.Sequence[tuple[tp.Any, int | None]]) -> bool:
    """Whether the prefill deferred dispatch quantizes its token rows once, before the dispatch gather.

    With 8-bit activations ``grouped_matmul_channelwise`` quantizes every input row on its own (a row absmax, then
    elementwise divide, round and clip), so quantizing the ``tokens`` source rows and gathering their int8 codes and
    f32 scales gives the dispatch rows' codes and scales bit for bit, on ``tokens`` rows instead of ``tokens * k``.
    The entry's tail mask gives masked rows codes ``0`` and scale ``1``, which is what the quantization gives the
    all-zero rows it masks. Only eSurge's prefill layout under inference mode takes this, and only when every
    projection reading the dispatch rows is an int8 ``(codes, scales)`` pair with 8-bit activations.

    Args:
        consumers: ``(kernel, activation_bits)`` of every projection that reads the dispatch rows.

    Returns:
        Whether the expert FFN may receive :class:`_QuantizedRows`.
    """
    if not consumers or not is_inference_mode() or inference_mode_forces_decode():
        return False
    return all(
        isinstance(kernel, tuple) and bits == 8 and jnp.dtype(kernel[0].dtype) == jnp.dtype(jnp.int8)
        for kernel, bits in consumers
    )


def _channelwise_grouped_platform(rows, codes, activation_bits, *, force_xla=False):
    """Pick ``"pallas"`` or ``"xla"`` for an integer-mode (``activation_bits`` 4 / 8 / 16) expert grouped matmul.

    Under inference mode on TPU v5p, a call with bfloat16 rows and int4 / int8 codes runs ejkernel's Pallas entry
    exactly when ``grouped_matmul_channelwise_pallas_tiles`` gives it tiles, so this selection and the kernel's tiles
    follow one rule. That rule reads only the weight shape, the codes' bit width, 128-alignment, the 2 MiB RHS buffer
    and row bounds, for any expert count: A8 (W8A8 and W4A8) streams one whole ``(K, N)`` expert slab that fits the
    buffer at the codes' width, at up to 81,920 rows, both scales applied in the kernel; A16 (W4A16 / W8A16) reads the
    full contraction with the widest fitting ``N`` tile at up to 12,288 rows; A4 (W4A4) streams at up to 128 and at
    1,280 ... 81,920 rows. ``moe_force_xla_gmm`` and other chips keep XLA.

    Outside inference mode (training) the selection is the earlier one, unchanged: A8 keeps XLA, and A4 / A16 run
    the Pallas entry only on the two expert families measured on v5p, at decode rows (and A4 also at 1,280 ... 81,920
    rows), whose kernel tiles the general rule reproduces exactly.

    Measured W8A8 on TPU v5p at the per-chip expert shapes of GLM-5.3-Flash served at ep4 x tp4 (int8 [72, 4096, 512]
    gate/up, [72, 512, 4096] down), bit-identical outputs: one routed-MoE layer with 32 / 64 / 128 decode tokens (256 /
    512 / 1024 dispatch rows) 0.331 / 0.435 / 0.513 -> 0.236 / 0.321 / 0.397 ms; the gate + up + down FFN at the ep4
    prefill windows of 512 / 2,048 / 32,768 tokens (2,048 / 5,120 / 81,920 rows) 0.477 / 0.754 / 6.355 -> 0.317 /
    0.532 / 4.564 ms per layer.

    Args:
        rows: Expert-sorted rows ``[M, K]`` (array or ``ShapeDtypeStruct``).
        codes: Expert codes ``[E, K, N]`` (array or ``ShapeDtypeStruct``).
        activation_bits: Activation precision of the call (4, 8 or 16).
        force_xla: ``moe_force_xla_gmm``: always XLA.

    Returns:
        ``"pallas"`` or ``"xla"``.
    """
    if is_inference_mode():
        if (
            force_xla
            or rows.dtype != jnp.bfloat16
            or len(codes.shape) != 3
            or codes.dtype not in (jnp.int4, jnp.int8)
            or grouped_matmul_channelwise_pallas_tiles(
                rows.shape[0], codes.shape, codes.dtype, activation_bits=int(activation_bits)
            )
            is None
            or jax.default_backend() != "tpu"
        ):
            return "xla"
        from jax.experimental.pallas import tpu as pltpu

        return "pallas" if pltpu.get_tpu_info().chip_version.value == "v5p" else "xla"
    # Training: the earlier selection, verbatim (no inference-mode change reaches it).
    measured_rows = 0 < rows.shape[0] <= 128 or (activation_bits == 4 and 1280 <= rows.shape[0] <= 81920)
    if (
        force_xla
        or activation_bits not in (4, 16)
        or rows.dtype != jnp.bfloat16
        or codes.dtype not in (jnp.int4, jnp.int8)
        or (activation_bits == 4 and codes.dtype != jnp.int4)
        or not measured_rows
        or codes.shape not in ((128, 2560, 1280), (128, 640, 2560))
        or jax.default_backend() != "tpu"
    ):
        return "xla"
    from jax.experimental.pallas import tpu as pltpu

    return "pallas" if pltpu.get_tpu_info().chip_version.value == "v5p" else "xla"


# Dense bf16 expert families whose training grouped matmul was measured on TPU v5p (forward + backward, single device,
# 96 local experts = DeepSeek-V4.1 per-device shapes at ep=4). Wide-K Pallas tiles beat XLA ``ragged_dot`` at every
# measured row count (1536..49152): gate/up [96,5120,2304] 7.04 -> 4.83 ms at 1536 rows, 10.15 -> 8.16 at 12288,
# 20.38 -> 17.10 at 49152; down [96,2304,5120] 6.22 -> 4.14, 9.61 -> 7.11, 19.44 -> 14.42. Output and both gradients
# match XLA within 2.5e-5 relative. block_m 128 wins up to 12288 rows, 256 above (tied at 24576); 512 runs out of
# VMEM in the backward. Forward-only XLA wins or ties, so the forward stays on XLA and only the backward uses these
# tiles (``_xla_forward_pallas_backward_gmm``): eval and other forward-only traces compute exactly the XLA result.
_TRAINING_GMM_TILES = {(96, 5120, 2304): (1024, 1152), (96, 2304, 5120): (1152, 1280)}
_TRAINING_GMM_ROWS = (1536, 49152)

# Inkling 2 Mini dense bf16 expert families measured on TPU v5p (128 experts across ep in {1, 2, 4, 8, 16},
# giving local E in {8, 16, 32, 64, 128}):
# - gate_up [E, 2304, 2304]: wide-K/N Pallas (block_k=1152, block_n=1152) beats XLA ragged_dot in BOTH forward and
#   backward across every measured (E, M) from 16384..65536 (1.42x-1.70x total, 1.80x-2.05x backward: e.g.
#   E=64, M=32768 5.19 -> 3.08 ms; E=32, M=65536 8.66 -> 5.40 ms; E=16, M=65536 8.43 -> 5.35 ms).
# - down [E, 1152, 2304]: XLA ragged_dot hits compile-time E1001 ScopedVmemOom (18M > 16M) at M >= 49152 (e.g.
#   M=65536 for E=32/16/8), where full Pallas (512, 1152, 1152) compiles cleanly and runs in 3.68-3.73 ms. Below
#   49152 rows for E >= 16, XLA forward + Pallas backward wins by 12-15% (E=64, M=16384 bwd 1.11 -> 0.88 ms).
_INKLING2_TRAINING_EXPERT_COUNTS = frozenset({8, 16, 32, 64, 128})
_INKLING2_TRAINING_GMM_ROWS = (1536, 262144)
_INKLING2_DOWN_XLA_VMEM_ROW_LIMIT = 49152


def _training_gmm_tiles(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> tuple[int, int, int] | None:
    """Measured Pallas ``(block_m, block_k, block_n)`` for a dense bf16 training grouped matmul, or ``None``.

    Pure shape policy (no device query): ``None`` outside the measured families, dtype and row range.
    """
    if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
        return None
    shape = tuple(int(d) for d in kernel_shape)
    rows_i = int(rows)
    tiles = _TRAINING_GMM_TILES.get(shape)
    if tiles is not None:
        if not _TRAINING_GMM_ROWS[0] <= rows_i <= _TRAINING_GMM_ROWS[1]:
            return None
        return (128 if rows_i <= 12288 else 256, *tiles)
    if len(shape) == 3 and shape[0] in _INKLING2_TRAINING_EXPERT_COUNTS:
        experts, k_dim, n_dim = shape
        if not _INKLING2_TRAINING_GMM_ROWS[0] <= rows_i <= _INKLING2_TRAINING_GMM_ROWS[1]:
            return None
        rows_per_expert = rows_i // experts
        if (k_dim, n_dim) == (2304, 2304):
            block_m = 128 if rows_per_expert <= 128 else (256 if rows_per_expert < 1024 else 512)
            return (block_m, 1152, 1152)
        if (k_dim, n_dim) == (1152, 2304):
            if rows_i >= _INKLING2_DOWN_XLA_VMEM_ROW_LIMIT:
                block_m = 128 if rows_per_expert <= 512 else (256 if rows_per_expert < 2048 else 512)
                return (block_m, 1152, 1152)
            if experts >= 16:
                block_m = 128 if rows_per_expert <= 512 else 256
                return (block_m, 1152, 1152)
    return None


def _training_gmm_uses_pallas_forward(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> bool:
    """Whether a measured training GMM family runs Pallas in both forward and backward.

    True for Inkling 2 Mini ``gate_up`` ``[E, 2304, 2304]`` (where Pallas beats XLA in both forward and backward)
    and ``down`` ``[E, 1152, 2304]`` at ``rows >= 49152`` (where XLA ``ragged_dot`` hits ``E1001`` VMEM OOM on v5p).
    """
    if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16) or len(kernel_shape) != 3:
        return False
    experts, k_dim, n_dim = (int(d) for d in kernel_shape)
    if experts not in _INKLING2_TRAINING_EXPERT_COUNTS:
        return False
    rows_i = int(rows)
    if not _INKLING2_TRAINING_GMM_ROWS[0] <= rows_i <= _INKLING2_TRAINING_GMM_ROWS[1]:
        return False
    if (k_dim, n_dim) == (2304, 2304):
        return True
    return (k_dim, n_dim) == (1152, 2304) and rows_i >= _INKLING2_DOWN_XLA_VMEM_ROW_LIMIT


def _xla_forward_pallas_backward_gmm(
    rows: jax.Array,
    kernel: jax.Array,
    group_sizes: jax.Array,
    *,
    xla_kws: dict[str, tp.Any],
    pallas_kws: dict[str, tp.Any],
) -> jax.Array:
    """Dense grouped matmul whose forward is XLA ``ragged_dot`` and whose backward runs the Pallas kernel.

    Forward-only traces (eval steps, generation inside training) therefore compute exactly the XLA result, while the
    two backward matmuls use the measured Pallas tiles. Measured on TPU v5p at the DeepSeek-V4.1 per-device families:
    the XLA forward is equal or faster up to 12288 rows, and a full gate+up+down layer fwd+bwd stays within -3.4% /
    +1.3% of the all-Pallas version from 1536 to 49152 rows.
    """

    @jax.custom_vjp
    def gmm(x, w, g):
        return grouped_matmul(x, w, g, **xla_kws)

    def gmm_fwd(x, w, g):
        return gmm(x, w, g), (x, w, g)

    def gmm_bwd(residual, cotangent):
        x, w, g = residual
        _, vjp = jax.vjp(lambda a, b: grouped_matmul(a, b, g, **pallas_kws), x, w)
        dx, dw = vjp(cotangent)
        return dx, dw, np.zeros(g.shape, jax.dtypes.float0)

    gmm.defvjp(gmm_fwd, gmm_bwd)
    return gmm(rows, kernel, group_sizes)


def _training_gmm_config(rows: jax.Array, kernel: jax.Array) -> GroupedMatmulConfig | None:
    """Pallas config for a measured training grouped matmul on TPU v5p, else ``None`` (keep the caller's choice)."""
    if is_inference_mode() or jax.default_backend() != "tpu" or rows.dtype != jnp.bfloat16:
        return None
    tiles = _training_gmm_tiles(rows.shape[0], kernel.shape, kernel.dtype)
    if tiles is None:
        return None
    from jax.experimental.pallas import tpu as pltpu

    if pltpu.get_tpu_info().chip_version.value != "v5p":
        return None
    block_m, block_k, block_n = tiles
    return GroupedMatmulConfig(
        platform="pallas", bypass_xla_tiling=True, block_m=block_m, block_k=block_k, block_n=block_n
    )


# Dense bf16 expert families whose XLA ``ragged_dot`` weight gradient is faster computed cotangent-first. JAX's
# transpose rule computes ``dW = ragged_dot_general(x, ct)`` with output ``[E, k, n]``; for ``k >> n`` (a gate/up
# projection) TPU v5p runs that more slowly than the same contraction emitted as ``ragged_dot_general(ct, x)``
# (``[E, n, k]``, the wide dim last) followed by a transpose. Output and ``dx`` are unchanged and ``dW`` is the same
# contraction (bit-identical on the listed shapes). The swap is slower for narrow ``k``, few rows per expert and down
# projections (``k < n``), so only the listed ``(E, k, n)`` kernel shapes and row ranges use it.
_CT_FIRST_DW_FAMILIES = {(288, 4096, 512): (32768, 262144)}
_CT_FIRST_DW_DIMS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((0,), (0,)), ((), ())), lhs_ragged_dimensions=(0,), rhs_group_dimensions=()
)


def _ct_first_dw_shape(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> bool:
    """Whether a dense bf16 training grouped matmul is a listed cotangent-first weight-gradient family.

    Pure shape policy (no device query): ``False`` outside ``_CT_FIRST_DW_FAMILIES``, for non-bf16 kernels and for
    row counts outside the family's range or not a multiple of 32.

    Args:
        rows: Expert-sorted rows of the grouped matmul.
        kernel_shape: Stacked expert kernel shape ``[E, k, n]``.
        dtype: Kernel dtype.

    Returns:
        ``True`` when the weight gradient should be computed cotangent-first.
    """
    bounds = _CT_FIRST_DW_FAMILIES.get(tuple(int(d) for d in kernel_shape))
    if bounds is None or jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
        return False
    return bounds[0] <= int(rows) <= bounds[1] and int(rows) % 32 == 0


def _use_ct_first_dw(rows: jax.Array, kernel: jax.Array) -> bool:
    """Training on TPU v5p with a listed family (see ``_CT_FIRST_DW_FAMILIES``).

    Args:
        rows: Expert-sorted token rows ``[rows, k]``.
        kernel: Stacked expert kernel ``[E, k, n]``.

    Returns:
        Whether to route the grouped matmul through :func:`_xla_ct_first_dw_gmm`.
    """
    if is_inference_mode() or jax.default_backend() != "tpu" or rows.dtype != jnp.bfloat16 or kernel.ndim != 3:
        return False
    if not _ct_first_dw_shape(rows.shape[0], kernel.shape, kernel.dtype):
        return False
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.get_tpu_info().chip_version.value == "v5p"


def _xla_ct_first_dw_gmm(
    rows: jax.Array,
    kernel: jax.Array,
    group_sizes: jax.Array,
    *,
    xla_kws: dict[str, tp.Any],
) -> jax.Array:
    """XLA grouped matmul whose weight gradient is computed cotangent-first.

    Forward and input gradient are the plain XLA grouped matmul and its own vjp. The weight gradient is
    ``swapaxes(ragged_dot_general(ct, x), 1, 2)``: the same contraction as JAX's transpose rule
    (``ragged_dot_general(x, ct)``), emitted with the wide feature dim last, which TPU v5p runs faster when
    ``k >> n`` (see ``_CT_FIRST_DW_FAMILIES``). Reverse mode only, like :func:`_xla_forward_pallas_backward_gmm`;
    both are reached only from training traces.

    Args:
        rows: Expert-sorted token rows ``[rows, k]``.
        kernel: Stacked expert kernel ``[E, k, n]`` (not ``out_first``).
        group_sizes: Rows per expert.
        xla_kws: Keyword arguments of the XLA ``grouped_matmul`` call.

    Returns:
        ``[rows, n]`` projected rows, equal to ``grouped_matmul(rows, kernel, group_sizes, **xla_kws)``.
    """

    @jax.custom_vjp
    def gmm(x, w, g):
        return grouped_matmul(x, w, g, **xla_kws)

    def gmm_fwd(x, w, g):
        return gmm(x, w, g), (x, w, g)

    def gmm_bwd(residual, cotangent):
        x, w, g = residual
        _, vjp_x = jax.vjp(lambda a: grouped_matmul(a, w, g, **xla_kws), x)
        (dx,) = vjp_x(cotangent)
        dw_t = jax.lax.ragged_dot_general(
            cotangent,
            x,
            g,
            _CT_FIRST_DW_DIMS,
            precision=xla_kws.get("precision", jax.lax.Precision.DEFAULT),
            preferred_element_type=xla_kws.get("preferred_element_type", w.dtype),
        )
        dw = jnp.swapaxes(dw_t, 1, 2).astype(w.dtype)
        return dx, dw, np.zeros(g.shape, jax.dtypes.float0)

    gmm.defvjp(gmm_fwd, gmm_bwd)
    return gmm(rows, kernel, group_sizes)


@lru_cache(maxsize=1)
def _is_tpu_v6_or_newer() -> bool:
    """Return True when executing on TPU v6e (256x256 MXU) or newer."""
    try:
        if jax.default_backend() != "tpu":
            return False
        from jax.experimental.pallas import tpu as pltpu

        chip = str(pltpu.get_tpu_info().chip_version).lower()
        return any(tok in chip for tok in ("v6", "v7", "tpu_6", "tpu_7", "6e", "7x"))
    except Exception:
        return False


def _expert_tile_m(buffer_rows: int, num_experts: int) -> int:
    """Grouped-matmul ``block_m`` for stacked experts, from rows-per-expert.

    Every NON-EMPTY expert costs one full m-tile whichever way it is sliced, so
    what sets the tile is how many rows an expert actually holds - not how tall
    the permuted buffer is. Those differ by orders of magnitude in MoE: with 256
    experts and top_k=6, a 2048-token prefill fills a 12288-row buffer but gives
    each expert only ~48 rows.

    The previous rule (``64 if buffer_rows <= 1024 else 128``) read the buffer
    height, so it picked 128 for that case and paid for 128-row tiles holding 48
    rows. Measured on v5p (DeepSeek-V4 shapes, int4 experts), against the tile
    this returns:

    ==================  =========  ========  ========
    case                rows/exp   old tile  speedup
    ==================  =========  ========  ========
    2048-token prefill  48.0       128       1.77x
    32-token decode      0.75       64       1.64x
    8-token decode       0.19       64       1.53x
    ==================  =========  ========  ========

    Both ends matter: at 48 rows/expert a tile of 8 is 45% SLOWER than 64
    (the MXU goes idle), so this rounds up to a power of two and clamps rather
    than simply minimizing. On TPU v6e (256x256 MXU), ``tile_m=16`` outperforms
    ``tile_m=8`` on dense BF16 MoE decode (measured -0.90 ms on Qwen3-30B-A3B
    and -0.32 ms on Gemma-4-26B-A4B at ``rows/exp = 8``).

    Args:
        buffer_rows: Rows in the permuted dispatch buffer (``tokens * top_k``).
        num_experts: Routed experts the histogram spans.

    Returns:
        Tile height in ``[8, 128]`` (``[16, 128]`` on TPU v6+), a power of two.
    """
    rows_per_expert = -(-int(buffer_rows) // max(1, int(num_experts)))  # ceil
    min_tile = 16 if _is_tpu_v6_or_newer() else 8
    return min(128, max(min_tile, 1 << max(0, int(rows_per_expert) - 1).bit_length()))


BATCH = common_types.BATCH
EMPTY = common_types.EMPTY
EMBED = common_types.EMBED
EXPERT = common_types.EXPERT
MODE_TRAIN = common_types.MODE_TRAIN
EP = common_types.EP
DP = common_types.DP
FSDP = common_types.FSDP
TP = common_types.TP
SP = common_types.SP


_DEFERRED_WINDOW_ALIGN = 1024
"""Row granularity of the deferred-dispatch windows: few distinct window shapes, each a multiple of every row tile."""
_DEFERRED_WINDOW_ALIGN_SMALL = 512
"""Granularity of windows whose expected size is below :data:`_DEFERRED_WINDOW_ALIGN` (decode steps).

Rounding a decode window up to 1024 rows made it cover every ``tokens * top_k`` row: at 128 decode tokens, top-8 and
ep8 each expert shard expects 128 local rows (window 160) but gathered, quantized and ran both grouped matmuls on all
1,024. A shard holding more than its window runs a further window (the dispatch stays dropless), and every other shard
then waits for it in the combine reduction. Measured on GLM-5.3-Flash at ep8 x tp8, cc=128 decode: 256-row windows
spilled into a second window in about 2 of the 42 MoE layers per step and doubled the combine psum's p90 (57 -> 111
us), while the expert matmuls, bound by weight reads, shortened only ~12% for 4x fewer rows. 512 rows tolerate a
shard receiving up to half of all routed rows, stay a multiple of the grouped-matmul row tiles and keep the number of
window shapes small."""


def _deferred_window_rows(total_rows: int, ep_size: int, override: int | None) -> int:
    """Static rows per window of the inference-mode ``moe_defer_tp_reduce`` dispatch (``_local_row_windows``).

    ``override`` (``moe_local_ffn_window_rows``) wins, capped at ``total_rows``. Otherwise ``5/4`` of one expert
    shard's expected local rows ``total_rows / ep_size``, rounded up to 1024 rows (512 rows when that estimate is below
    1024, see :data:`_DEFERRED_WINDOW_ALIGN_SMALL`) and capped at ``total_rows``: balanced routing then runs a single
    window, and so does a shard holding up to a quarter more than its share.

    Args:
        total_rows: ``tokens * top_k`` (static).
        ep_size: Expert-axis size.
        override: Explicit window rows, or ``None``.

    Returns:
        Rows per window, in ``[1, total_rows]``.
    """
    if override is not None:
        return max(1, min(int(override), total_rows))
    if ep_size <= 1:
        return total_rows
    rows = -(-5 * total_rows // (4 * ep_size))
    align = _DEFERRED_WINDOW_ALIGN if rows >= _DEFERRED_WINDOW_ALIGN else _DEFERRED_WINDOW_ALIGN_SMALL
    rows = -(-rows // align) * align
    return min(rows, total_rows)


_RANKED_ORDER_MAX_PAIRS = 2048
"""Largest pair count whose deferred-dispatch order is ranked in one pass (:func:`_stable_order`).

The pass makes ``pairs**2`` compares where the two stable argsorts it replaces sort twice. On one TPU v5p chip (16, 72
and 128 local experts) it was faster up to 2048 pairs (4.25 against 12.75 us per layer at 256 pairs and 72 local
experts, a decode step of 32 tokens with k = 8) and slower at 4096.
"""


def _stable_order(sort_keys: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``(order, positions)``: the stable argsort of ``sort_keys`` and its inverse permutation, both int32.

    Up to :data:`_RANKED_ORDER_MAX_PAIRS` pairs every pair's position is counted in one pass (the pairs with a smaller
    key, plus the earlier pairs with the same key) and ``order`` is read off the positions; both equal the two stable
    argsorts' results exactly. Longer inputs run the two argsorts.

    Args:
        sort_keys: Integer key of every pair ``[pairs]``.

    Returns:
        ``(order, positions)``, each ``[pairs]`` int32, with ``order[positions[p]] == p``.
    """
    pairs = int(sort_keys.shape[0])
    if pairs > _RANKED_ORDER_MAX_PAIRS:
        order = jnp.argsort(sort_keys).astype(jnp.int32)
        return order, jnp.argsort(order).astype(jnp.int32)
    ids = jnp.arange(pairs, dtype=jnp.int32)
    keys = sort_keys.astype(jnp.int32)
    other, mine = keys[None, :], keys[:, None]
    ahead = (other < mine) | ((other == mine) & (ids[None, :] < ids[:, None]))
    positions = jnp.sum(ahead, axis=1, dtype=jnp.int32)
    order = jnp.sum(jnp.where(positions[None, :] == ids[:, None], ids[None, :], 0), axis=1, dtype=jnp.int32)
    return order, positions


def _try_gpu_dual_gated_gmm(
    rows: jax.Array,
    rhs_gate: jax.Array,
    rhs_up: jax.Array,
    group_sizes: jax.Array,
    *,
    fuse_act: str,
    act_limit: float | None,
    out_dtype: jnp.dtype,
) -> jax.Array | None:
    """Run a single fused dual-RHS gated grouped GEMM on GPU over separate ``(rhs_gate, rhs_up)``.

    Avoids concatenating ``[E, H, I]`` expert weights in HBM while reading
    ``rows`` once and fusing ``swiglu`` / ``geglu`` / ``clamped_swiglu`` in
    registers or Blackwell SM100 TMEM.
    """
    try:
        from ejkernel.modules import grouped_matmul_dual_gated

        return grouped_matmul_dual_gated(
            rows,
            rhs_gate,
            rhs_up,
            group_sizes,
            fuse_act=fuse_act,
            act_limit=act_limit,
            preferred_element_type=out_dtype,
        )
    except Exception:
        return None


def _resolve_grouped_matmul_down_bwd_fused():
    """Return ``ejkernel``'s public ``grouped_matmul_down_bwd_fused`` helper when available."""
    import importlib

    import ejkernel.modules as _ejk_modules

    fn = getattr(_ejk_modules, "grouped_matmul_down_bwd_fused", None)
    if fn is not None:
        return fn
    gmm_mod = importlib.import_module("ejkernel.modules.operations.grouped_matmul")
    return getattr(gmm_mod, "grouped_matmul_down_bwd_fused", None)


def _callable_accepts_kwarg(fn: Callable[..., tp.Any] | None, name: str) -> bool:
    """Return True when ``fn`` explicitly exposes keyword parameter ``name``."""
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params


def _grouped_matmul_down_bwd_supports_dh_act_bwd() -> bool:
    """Return True when ``grouped_matmul_down_bwd_fused`` supports ``dh_act_bwd``."""
    return _callable_accepts_kwarg(_resolve_grouped_matmul_down_bwd_fused(), "dh_act_bwd")


def _down_proj_bwd_fused_or_fallback(
    g_sorted: jax.Array,
    wd_kernel: jax.Array,
    group_sizes: jax.Array,
    h: jax.Array,
    w_sorted: jax.Array,
    *,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    valid_mask: jax.Array | None = None,
    dh_act_bwd: str | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(dh, h_scaled, dw_sorted)`` via fused CuTe epilogue when available, else fallback.

    Eliminates HBM materialization of ``u = g_sorted @ W_d^T`` and the separate
    ``input_convert_reduce_fusion`` pass (``45.8 ms`` on Nemotron 3.5, ``17.3 ms``
    on Kimi-K3) by delegating to ``ejkernel``'s ``grouped_matmul_down_bwd_fused``
    on Blackwell GPUs when present. When ``dh_act_bwd="relu2"``, also fuses the
    preceding ``relu2`` backward ``2 * sqrt(max(h, 0))`` directly into ``dh`` in
    registers, eliminating the standalone XLA ``relu2_bwd`` pass (``201.5 GB``
    across 23 layers on Nemotron 3.5). Unassigned padding tail rows are
    guaranteed exact zero in all three outputs on both paths.
    """
    fused_fn = _resolve_grouped_matmul_down_bwd_fused()
    if fused_fn is not None and not check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        if dh_act_bwd is None or _callable_accepts_kwarg(fused_fn, "dh_act_bwd"):
            call_kws: dict[str, tp.Any] = {
                "transpose_rhs": True,
                "preferred_element_type": h.dtype,
                "precision": jax.lax.Precision.DEFAULT if gmm_precision is None else gmm_precision,
                "platform": gmm_platform,
            }
            if dh_act_bwd is not None:
                call_kws["dh_act_bwd"] = dh_act_bwd
            return fused_fn(
                g_sorted,
                wd_kernel,
                group_sizes,
                h,
                w_sorted,
                **call_kws,
            )

    gmm_kws: dict[str, tp.Any] = {
        "preferred_element_type": preferred_element_type,
        "transpose_rhs": True,
    }
    if gmm_precision is not None:
        gmm_kws["precision"] = gmm_precision
    if gmm_platform is not None:
        gmm_kws["platform"] = gmm_platform

    u = grouped_matmul(g_sorted, wd_kernel, group_sizes, **gmm_kws)
    u_f32 = u.astype(jnp.float32)
    h_f32 = h.astype(jnp.float32)
    w_f32 = w_sorted.astype(jnp.float32)
    dh_f32 = w_f32[:, None] * u_f32
    if dh_act_bwd == "relu2":
        dh_f32 = dh_f32 * (2.0 * jnp.sqrt(jnp.maximum(h_f32, jnp.float32(0.0))))
    elif dh_act_bwd is not None:
        raise ValueError(f"Unsupported dh_act_bwd={dh_act_bwd!r}; expected None or 'relu2'.")
    if valid_mask is None:
        dw_sorted = jnp.sum(u_f32 * h_f32, axis=-1)
        dh = dh_f32.astype(h.dtype)
        h_scaled = (w_f32[:, None] * h_f32).astype(h.dtype)
    else:
        dw_sorted = jnp.where(valid_mask, jnp.sum(u_f32 * h_f32, axis=-1), jnp.float32(0.0))
        dh = jnp.where(valid_mask[:, None], dh_f32, jnp.float32(0.0)).astype(h.dtype)
        h_scaled = jnp.where(valid_mask[:, None], w_f32[:, None] * h_f32, jnp.float32(0.0)).astype(h.dtype)
    return dh, h_scaled, dw_sorted


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _grouped_matmul_relu2_prefused_bwd(
    x_rows: jax.Array,
    wi_kernel: jax.Array,
    group_sizes: jax.Array,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
) -> jax.Array:
    """Ungated ``relu2`` up-projection whose backward consumes pre-activation ``dz``.

    Must ONLY be paired with :func:`_fused_down_gmm_unpermute` or
    :func:`_fused_ep_down_gmm_combine_unpermute` using ``dh_act_bwd="relu2"`` so
    the down-projection backward kernel computes
    ``dz = (g_sorted @ W_d^T) * (2 * w_sorted * sqrt(max(h, 0)))`` in registers.
    Keeping this as a separate primal from down-projection lets ``jax.remat``
    save ``h = checkpoint_name(h, "moe_up_fwd")`` cleanly without replaying
    either ``up_proj`` or ``down_proj`` forward.
    """
    gmm_kws: dict[str, tp.Any] = {
        "preferred_element_type": preferred_element_type,
        "fuse_act": "relu2",
    }
    if gmm_precision is not None:
        gmm_kws["precision"] = gmm_precision
    if gmm_platform is not None:
        gmm_kws["platform"] = gmm_platform
    return grouped_matmul(x_rows, wi_kernel, group_sizes, **gmm_kws)


def _grouped_matmul_relu2_prefused_bwd_fwd(
    x_rows: jax.Array,
    wi_kernel: jax.Array,
    group_sizes: jax.Array,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
):
    h = _grouped_matmul_relu2_prefused_bwd(
        x_rows,
        wi_kernel,
        group_sizes,
        preferred_element_type,
        gmm_precision,
        gmm_platform,
    )
    return h, (x_rows, wi_kernel, group_sizes)


def _grouped_matmul_relu2_prefused_bwd_bwd(
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    res: tuple[jax.Array, jax.Array, jax.Array],
    dz: jax.Array,
):
    from ejkernel.modules import grouped_matmul_drhs

    del preferred_element_type
    x_rows, wi_kernel, group_sizes = res
    dz_cast = dz.astype(wi_kernel.dtype)
    dlhs_kws: dict[str, tp.Any] = {
        "preferred_element_type": x_rows.dtype,
        "transpose_rhs": True,
    }
    if gmm_precision is not None:
        dlhs_kws["precision"] = gmm_precision
    if gmm_platform is not None:
        dlhs_kws["platform"] = gmm_platform
    dx_rows = grouped_matmul(dz_cast, wi_kernel, group_sizes, **dlhs_kws)
    dwi = grouped_matmul_drhs(
        x_rows,
        dz_cast,
        group_sizes,
        num_groups=int(wi_kernel.shape[0]),
        transpose_rhs=False,
        preferred_element_type=wi_kernel.dtype,
        precision=jax.lax.Precision.DEFAULT if gmm_precision is None else gmm_precision,
        platform=gmm_platform,
    )
    return dx_rows, dwi, None


_grouped_matmul_relu2_prefused_bwd.defvjp(
    _grouped_matmul_relu2_prefused_bwd_fwd,
    _grouped_matmul_relu2_prefused_bwd_bwd,
)


@partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
def _fused_down_gmm_unpermute(
    h: jax.Array,
    wd_kernel: jax.Array,
    weights: jax.Array,
    group_sizes: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None = None,
) -> jax.Array:
    """Fuse MoE ``down_proj`` grouped matmul with weighted ``unpermute`` to eliminate remat recomputation.

    Uses the exact inner-product adjoint identity ``<g, h @ W_d> == <g @ W_d^T, h>``
    in backward so the router-weight gradient ``d(weights)`` is computed directly from
    the already-needed ``dlhs`` contraction ``u = g @ W_d^T`` and ``h`` (already saved as
    ``moe_up_fwd``), never reading ``y = h @ W_d`` in backward and eliminating 100% of
    ``down_proj`` forward recomputation under gradient checkpointing at 0.00 GiB extra HBM.
    """
    del dh_act_bwd
    gmm_kws: dict[str, tp.Any] = {"preferred_element_type": preferred_element_type}
    if gmm_precision is not None:
        gmm_kws["precision"] = gmm_precision
    if gmm_platform is not None:
        gmm_kws["platform"] = gmm_platform
    down_out = grouped_matmul(h, wd_kernel, group_sizes, **gmm_kws)
    return unpermute(
        down_out,
        sorted_selected_experts,
        weights,
        batch_size=batch_size,
        sequence_length=sequence_length,
        use_custom_sort_vjp=True,
        row_gather_kernel=row_gather_kernel,
        weight_modif_fn=output_weights_hook,
        num_experts_per_tok=num_experts_per_tok,
        dtype=dtype,
        inverse_selected_experts=inv_indices,
    )


def _fused_down_gmm_unpermute_fwd(
    h: jax.Array,
    wd_kernel: jax.Array,
    weights: jax.Array,
    group_sizes: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None = None,
):
    out = _fused_down_gmm_unpermute(
        h,
        wd_kernel,
        weights,
        group_sizes,
        sorted_selected_experts,
        inv_indices,
        batch_size,
        sequence_length,
        num_experts_per_tok,
        dtype,
        preferred_element_type,
        gmm_precision,
        gmm_platform,
        row_gather_kernel,
        output_weights_hook,
        dh_act_bwd,
    )
    return out, (h, wd_kernel, weights, group_sizes, sorted_selected_experts, inv_indices)


def _fused_down_gmm_unpermute_bwd(
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    dout: jax.Array,
):
    from ejkernel.modules import grouped_matmul_drhs, row_scatter_unsupported_reason

    from ._communication_utils import row_gather_dispatch_unsupported_reason

    h, wd_kernel, weights, group_sizes, sorted_selected_experts, inv_indices = res
    tokens = batch_size * sequence_length
    dout_2d = jnp.reshape(dout, (tokens, -1))
    w_in = jnp.reshape(weights, (tokens, num_experts_per_tok))
    if output_weights_hook is not None:
        w_eff, w_hook_vjp = jax.vjp(output_weights_hook, w_in)
    else:
        w_eff, w_hook_vjp = w_in, None

    w_sorted = jnp.take(jnp.ravel(w_eff), sorted_selected_experts, axis=0)
    use_gather_kernel = (row_gather_kernel is None or row_gather_kernel) and row_gather_dispatch_unsupported_reason(
        dout_2d, num_experts_per_tok
    ) is None
    if use_gather_kernel:
        num_out_rows = tokens * num_experts_per_tok
        if (
            row_scatter_unsupported_reason(
                dout_2d,
                jax.ShapeDtypeStruct((tokens, num_experts_per_tok), jnp.int32),
                num_out_rows,
                out_dtype=dtype,
            )
            is None
        ):
            g_sorted, _ = _moe_row_scatter_kernel()(
                dout_2d,
                inv_indices.reshape(tokens, num_experts_per_tok),
                num_out_rows,
                out_dtype=dtype,
            )
        else:
            tok_idx = (sorted_selected_experts // num_experts_per_tok).astype(jnp.int32)
            gather, _ = _moe_row_gather_kernels()
            g_sorted, _ = gather(dout_2d.astype(dtype), tok_idx, out_dtype=dtype)
    else:
        tok_idx = (sorted_selected_experts // num_experts_per_tok).astype(jnp.int32)
        g_sorted = jnp.take(dout_2d, tok_idx, axis=0).astype(dtype)

    # Unscaled dlhs u = g_sorted @ W_d^T yields both exact router-weight gradient
    # <u, h> == <g_sorted, h @ W_d> and exact dh = w_sorted * u without recomputing y;
    # fused CuTe epilogue avoids materializing u in HBM altogether and optionally
    # folds preceding relu2 backward (dh_act_bwd="relu2") directly in registers.
    dh, h_scaled, dw_sorted = _down_proj_bwd_fused_or_fallback(
        g_sorted,
        wd_kernel,
        group_sizes,
        h,
        w_sorted,
        preferred_element_type=preferred_element_type,
        gmm_precision=gmm_precision,
        gmm_platform=gmm_platform,
        dh_act_bwd=dh_act_bwd,
    )

    dwd = grouped_matmul_drhs(
        h_scaled,
        g_sorted,
        group_sizes,
        num_groups=int(wd_kernel.shape[0]),
        transpose_rhs=False,
        preferred_element_type=wd_kernel.dtype,
        precision=jax.lax.Precision.DEFAULT if gmm_precision is None else gmm_precision,
        platform=gmm_platform,
    )

    dw_eff = jnp.take(dw_sorted, inv_indices, axis=0).reshape(tokens, num_experts_per_tok).astype(w_eff.dtype)
    if w_hook_vjp is not None:
        (dw_in,) = w_hook_vjp(dw_eff)
    else:
        dw_in = dw_eff
    dw = dw_in.reshape(weights.shape).astype(weights.dtype)
    return dh, dwd, dw, None, None, None


_fused_down_gmm_unpermute.defvjp(_fused_down_gmm_unpermute_fwd, _fused_down_gmm_unpermute_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24))
def _fused_ep_down_gmm_combine_unpermute(
    h: jax.Array,
    wd_kernel: jax.Array,
    weights: jax.Array,
    local_group_sizes: jax.Array,
    valid_rows: jax.Array,
    local_sorted_indices: jax.Array,
    local_inv_indices: jax.Array,
    recv_valid: jax.Array,
    sorted_selected_experts: jax.Array,
    inverse_selected_experts: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    expert_axis_name: str,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None = None,
) -> jax.Array:
    """Fuse EP ``down_proj`` GMM + local unsort + combine ``all_to_all`` + unpack/unpermute.

    Extends :func:`_fused_down_gmm_unpermute` to fixed-shape GPU ``ep_carries_batch``
    execution. Because ``jax.lax.all_to_all(..., split_axis=0, concat_axis=0, tiled=True)``
    is self-adjoint, the exact adjoint identity
    ``<g_home, A(U(h @ W_d))> == <S(A(g_home)) @ W_d^T, h>``
    computes ``dh``, ``dwd``, and ``d(weights)`` directly from ``h`` (saved as
    ``moe_up_fwd``) while exchanging only 1-D ``[ep * cap]`` fp32 scalar weights/dots
    alongside the mandatory backward ``all_to_all`` of ``g_home``. Eliminates 100% of
    ``down_proj`` GMM, ``local_unsort``, and forward ``combine all_to_all`` recomputation
    under gradient checkpointing at 0.00 GiB extra HBM.
    """
    del dh_act_bwd
    gmm_kws: dict[str, tp.Any] = {"preferred_element_type": preferred_element_type}
    if gmm_precision is not None:
        gmm_kws["precision"] = gmm_precision
    if gmm_platform is not None:
        gmm_kws["platform"] = gmm_platform
    down_out = grouped_matmul(h, wd_kernel, local_group_sizes, **gmm_kws)
    local_output = ep_local_unsort_masked(
        down_out,
        local_inv_indices,
        recv_valid,
        local_sorted_indices,
        valid_rows,
        row_gather_kernel=row_gather_kernel,
    )
    combined = jax.lax.all_to_all(
        local_output,
        axis_name=expert_axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    combined = checkpoint_name(combined, "moe_combine")
    return ep_unpack_and_unpermute(
        combined,
        sorted_selected_experts,
        inverse_selected_experts,
        weights,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        batch_size=batch_size,
        sequence_length=sequence_length,
        num_experts_per_tok=num_experts_per_tok,
        dtype=dtype,
        weight_modif_fn=output_weights_hook,
        row_gather_kernel=row_gather_kernel,
    )


def _fused_ep_down_gmm_combine_unpermute_fwd(
    h: jax.Array,
    wd_kernel: jax.Array,
    weights: jax.Array,
    local_group_sizes: jax.Array,
    valid_rows: jax.Array,
    local_sorted_indices: jax.Array,
    local_inv_indices: jax.Array,
    recv_valid: jax.Array,
    sorted_selected_experts: jax.Array,
    inverse_selected_experts: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    expert_axis_name: str,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None = None,
):
    out = _fused_ep_down_gmm_combine_unpermute(
        h,
        wd_kernel,
        weights,
        local_group_sizes,
        valid_rows,
        local_sorted_indices,
        local_inv_indices,
        recv_valid,
        sorted_selected_experts,
        inverse_selected_experts,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        expert_axis_name,
        batch_size,
        sequence_length,
        num_experts_per_tok,
        dtype,
        preferred_element_type,
        gmm_precision,
        gmm_platform,
        row_gather_kernel,
        output_weights_hook,
        dh_act_bwd,
    )
    return out, (
        h,
        wd_kernel,
        weights,
        local_group_sizes,
        valid_rows,
        local_sorted_indices,
        local_inv_indices,
        recv_valid,
        sorted_selected_experts,
        inverse_selected_experts,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
    )


def _fused_ep_down_gmm_combine_unpermute_bwd(
    expert_axis_name: str,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    preferred_element_type: jnp.dtype,
    gmm_precision: jax.lax.PrecisionLike,
    gmm_platform: str | None,
    row_gather_kernel: bool | None,
    output_weights_hook: Callable[[jax.Array], jax.Array] | None,
    dh_act_bwd: str | None,
    res: tuple[jax.Array, ...],
    dout: jax.Array,
):
    from ejkernel.modules import grouped_matmul_drhs, row_gather_unsupported_reason

    (
        h,
        wd_kernel,
        weights,
        local_group_sizes,
        valid_rows,
        local_sorted_indices,
        local_inv_indices,
        recv_valid,
        sorted_selected_experts,
        inverse_selected_experts,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
    ) = res
    tokens = batch_size * sequence_length
    dout_2d = jnp.reshape(dout, (tokens, -1))
    w_in = jnp.reshape(weights, (tokens, num_experts_per_tok))
    if output_weights_hook is not None:
        w_eff, w_hook_vjp = jax.vjp(output_weights_hook, w_in)
    else:
        w_eff, w_hook_vjp = w_in, None

    routes = sorted_selected_experts[pack_src_idx]
    w_flat = jnp.ravel(w_eff).astype(jnp.float32)
    w_pack = jnp.where(pack_valid, w_flat[routes], jnp.float32(0.0))

    n_slots = int(pack_src_idx.shape[0])
    from ejkernel.modules import row_scatter_unsupported_reason

    use_scatter_kernel = (
        jax.default_backend() in ("gpu", "cuda")
        and (row_gather_kernel is None or row_gather_kernel)
        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        and row_scatter_unsupported_reason(
            dout_2d,
            jax.ShapeDtypeStruct((tokens, num_experts_per_tok), jnp.int32),
            n_slots,
            out_dtype=dtype,
            skip_negative=True,
            valid_out_mask=pack_valid,
        )
        is None
    )
    if use_scatter_kernel:
        inv_2d = inverse_selected_experts.reshape(tokens, num_experts_per_tok)
        slot_2d = jnp.where(unpack_valid[inv_2d], unpack_slot_idx[inv_2d], jnp.asarray(-1, dtype=jnp.int32))
        g_pack, _ = _moe_row_scatter_kernel()(
            dout_2d,
            slot_2d,
            n_slots,
            out_dtype=dtype,
            skip_negative=True,
            valid_out_mask=pack_valid,
        )
    else:
        tok_of_slot = jax.lax.div(routes, jnp.asarray(num_experts_per_tok, dtype=jnp.int32))
        signed_tok = jnp.where(pack_valid, tok_of_slot, jnp.asarray(-1, dtype=jnp.int32))
        dout_cast = dout_2d.astype(dtype)
        use_gather_kernel = (
            jax.default_backend() in ("gpu", "cuda")
            and (row_gather_kernel is None or row_gather_kernel)
            and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            and row_gather_unsupported_reason(
                dout_cast,
                signed_tok,
                out_dtype=dtype,
                skip_negative=True,
            )
            is None
        )
        if use_gather_kernel:
            gather, _ = _moe_row_gather_kernels()
            g_pack = gather(dout_cast, signed_tok, out_dtype=dtype, skip_negative=True)[0]
        else:
            g_pack = jnp.where(
                pack_valid[:, None],
                jnp.take(dout_cast, tok_of_slot, axis=0),
                jnp.asarray(0, dtype=dtype),
            )

    g_recv = jax.lax.all_to_all(
        g_pack,
        axis_name=expert_axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    w_recv = jax.lax.all_to_all(
        w_pack,
        axis_name=expert_axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    g_sorted = ep_local_sort_masked(
        g_recv,
        local_sorted_indices,
        valid_rows,
        local_inv_indices,
        recv_valid,
        row_gather_kernel=row_gather_kernel,
    )
    valid_mask = jnp.arange(h.shape[0], dtype=jnp.int32) < jnp.asarray(valid_rows, dtype=jnp.int32)
    w_sorted = jnp.where(valid_mask, jnp.take(w_recv, local_sorted_indices, axis=0), jnp.float32(0.0))

    # Unscaled dlhs u = g_sorted @ W_d^T yields both exact router-weight gradient
    # <u, h> == <g_sorted, h @ W_d> and exact dh = w_sorted * u without replaying
    # down_proj GMM, local unsort, or forward combine all_to_all under remat;
    # fused CuTe epilogue avoids materializing u in HBM and guarantees zero tails.
    dh, h_scaled, dw_sorted = _down_proj_bwd_fused_or_fallback(
        g_sorted,
        wd_kernel,
        local_group_sizes,
        h,
        w_sorted,
        preferred_element_type=preferred_element_type,
        gmm_precision=gmm_precision,
        gmm_platform=gmm_platform,
        valid_mask=valid_mask,
        dh_act_bwd=dh_act_bwd,
    )

    dwd = grouped_matmul_drhs(
        h_scaled,
        g_sorted,
        local_group_sizes,
        num_groups=int(wd_kernel.shape[0]),
        transpose_rhs=False,
        preferred_element_type=wd_kernel.dtype,
        precision=jax.lax.Precision.DEFAULT if gmm_precision is None else gmm_precision,
        platform=gmm_platform,
    )

    dw_recv = jnp.where(recv_valid, jnp.take(dw_sorted, local_inv_indices, axis=0), jnp.float32(0.0))
    dw_pack = jax.lax.all_to_all(
        dw_recv,
        axis_name=expert_axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    dw_eff = (
        jnp.where(
            unpack_valid[inverse_selected_experts],
            dw_pack[unpack_slot_idx[inverse_selected_experts]],
            jnp.float32(0.0),
        )
        .reshape(tokens, num_experts_per_tok)
        .astype(w_eff.dtype)
    )
    if w_hook_vjp is not None:
        (dw_in,) = w_hook_vjp(dw_eff)
    else:
        dw_in = dw_eff
    dw = dw_in.reshape(weights.shape).astype(weights.dtype)
    return (dh, dwd, dw) + (None,) * 11


_fused_ep_down_gmm_combine_unpermute.defvjp(
    _fused_ep_down_gmm_combine_unpermute_fwd,
    _fused_ep_down_gmm_combine_unpermute_bwd,
)


def _wrap_select_hook_with_scale(
    base_select: Callable[..., tuple[jax.Array, jax.Array]] | None,
    scale: jax.Array | None,
) -> Callable[..., tuple[jax.Array, jax.Array]] | None:
    """Wrap a routing ``select_hook`` to multiply top-k weights by ``scale[indices]``.

    Passing ``scale`` as an explicit ``shard_map`` input keeps ``scale[indices]``
    inside the Manual mesh context instead of indexing a closed-over Auto-sharded
    parameter array.
    """
    if scale is None:
        return base_select

    def _scaled_select(
        router_logits: jax.Array,
        pre_bias_logits: jax.Array | None,
        num_experts_per_tok: int,
    ) -> tuple[jax.Array, jax.Array]:
        if base_select is not None:
            weights, indices = base_select(router_logits, pre_bias_logits, num_experts_per_tok)
        else:
            weights, indices = jax.lax.top_k(router_logits, num_experts_per_tok)
        return weights * scale[indices].astype(weights.dtype), indices

    return _scaled_select


def _reduce_scatter(
    x: jax.Array,
    axis_name: str | tuple[str, ...],
    axis_size: int,
    scatter_dimension: int,
    out_dtype=None,
    *,
    wire_dtype=None,
    row_add: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Sum ``x`` over ``axis_name`` inside ``shard_map`` and keep this shard's block along ``scatter_dimension``.

    The value of ``jax.lax.psum_scatter(x.astype(wire_dtype), axis_name, scatter_dimension=..., tiled=True)`` up to
    the summation order and roundings, in ``out_dtype`` (default ``x.dtype``). For a 2-D ``x`` over one mesh axis whose
    size divides the scattered dimension, with an even other dimension, the sum runs as two rings of
    ``jax.lax.ppermute`` steps in opposite directions, each carrying half of the other dimension, so both directions
    of every link move data at once. Each step reads its block of ``x`` in place and adds in float32; only the running
    sums that travel are rounded to ``wire_dtype`` (default ``x.dtype``), so a float32 ``x`` is never converted whole,
    and the last addition is not rounded. Otherwise ``psum_scatter`` of ``x`` in ``wire_dtype``.

    Measured on one TPU v5p host (4 chips, 42 calls in one program), ms per call with ``psum_scatter`` / the rings:
    bfloat16 ``[T, 4096]`` scattered on the hidden dimension at T = 256 / 2,048 / 8,192 / 32,768 tokens: 0.0322 /
    0.0304, 0.1388 / 0.0983, 0.5626 / 0.3234, 2.2215 / 1.2854; float32 ``[T, 1024]`` scattered on rows: 0.0268 /
    0.0256, 0.0749 / 0.0605, 0.4185 / 0.1746, 1.5829 / 0.6554. A ring in one direction took 2.620 ms at the largest
    bfloat16 shape. Across hosts the rings lose: in the 16-chip (4-host) serving step of 32,768 tokens the expert-axis
    sum spent 32.67 ms waiting on and 29.86 ms starting its ring permutes per step against 51.93 ms for the fused
    ``psum_scatter``, so the deferred dispatch uses the rings for its tensor-parallel reduction only.

    Args:
        x: This shard's partial sums.
        axis_name: Mesh axis (or a one-element tuple of it) to sum over.
        axis_size: Size of that axis.
        scatter_dimension: Dimension of ``x`` split into ``axis_size`` blocks; shard ``i`` keeps block ``i``.
        out_dtype: Result dtype (default ``x.dtype``).
        wire_dtype: Dtype of the data sent between shards (default ``x.dtype``).
        row_add: ``(rows [r, H], start)``: reduce ``x`` with ``rows`` added to its rows ``[start, start + r)`` (in
            ``x.dtype``, as ``dynamic_update_slice(x, x[start:start + r] + rows, start)`` would) without
            materializing that update: each ring step adds them to the block it reads. Only where
            :func:`_ring_reduce_scatter_applies` holds with ``scatter_dimension == 1``, ``r`` divides half of
            ``x``'s rows and ``start`` is a multiple of ``r``.

    Returns:
        Block ``i`` of the sum over the axis, in ``out_dtype``.
    """
    out_dtype = jnp.dtype(out_dtype or x.dtype)
    wire_dtype = jnp.dtype(wire_dtype or x.dtype)
    name = axis_name[0] if isinstance(axis_name, tuple) and len(axis_name) == 1 else axis_name
    n = int(axis_size)
    other = 1 - scatter_dimension
    if not _ring_reduce_scatter_applies(x.shape, axis_name, axis_size, scatter_dimension):
        if row_add is not None:
            raise ValueError("row_add needs the ring reduce-scatter")
        return jax.lax.psum_scatter(
            x.astype(wire_dtype), axis_name, scatter_dimension=scatter_dimension, tiled=True
        ).astype(out_dtype)
    if row_add is not None and (scatter_dimension != 1 or (x.shape[0] // 2) % row_add[0].shape[0]):
        raise ValueError("row_add needs scatter_dimension 1 and rows dividing half of x's rows")
    size = x.shape[scatter_dimension] // n
    half = x.shape[other] // 2
    index = jax.lax.axis_index(name)

    def block(lead: int, j) -> jax.Array:
        """Half ``lead`` of the other dimension and block ``j`` of the scattered one, read from ``x`` in place."""
        starts, sizes = [0, 0], [0, 0]
        starts[other], sizes[other] = lead * half, half
        starts[scatter_dimension], sizes[scatter_dimension] = j * size, size
        part = jax.lax.dynamic_slice(x, starts, sizes)
        if row_add is not None:
            # Rows [start, start + r) of x get ``rows`` added (same add, same dtype as the update it replaces). With r
            # dividing half and start a multiple of r, that range lies wholly inside this half at ``seg`` or misses it.
            rows, row_start = row_add
            r = rows.shape[0]
            seg = jnp.clip(row_start - lead * half, 0, half - r)
            cur = jax.lax.dynamic_slice_in_dim(part, seg, r, axis=0)
            add = jax.lax.dynamic_slice_in_dim(rows, j * size, size, axis=1)
            new = jnp.where(lead * half + seg == row_start, (cur + add).astype(part.dtype), cur)
            part = jax.lax.dynamic_update_slice_in_dim(part, new, seg, axis=0)
        return part.astype(jnp.float32)

    def ring(lead: int, step: int) -> jax.Array:
        # Shard i starts from its block i - step; each step it receives the running sum of shard i - step and adds
        # its own block i - step * (s + 2), so after n - 1 steps it holds the sum of block i over every shard.
        perm = [(j, (j + step) % n) for j in range(n)]
        acc = block(lead, (index - step) % n)
        for s in range(n - 1):
            acc = jax.lax.ppermute(acc.astype(wire_dtype), name, perm).astype(jnp.float32)
            acc = acc + block(lead, (index - step * (s + 2)) % n)
        return acc.astype(out_dtype)

    return jnp.concatenate([ring(0, 1), ring(1, -1)], axis=other)


def _ring_reduce_scatter_applies(shape, axis_name, axis_size: int, scatter_dimension: int) -> bool:
    """Whether :func:`_reduce_scatter` runs its two ppermute rings (else one ``psum_scatter``) for this shape."""
    name = axis_name[0] if isinstance(axis_name, tuple) and len(axis_name) == 1 else axis_name
    n, other = int(axis_size), 1 - scatter_dimension
    return (
        isinstance(name, str)
        and len(shape) == 2
        and n >= 2
        and not shape[scatter_dimension] % n
        and not (shape[other] % 2)
    )


def _expert_axis_sum(
    partial: jax.Array, ep_axes: tuple[str, ...], ep_size: int, dtype, *, gather_rounded: bool, rounded_wire=False
) -> jax.Array:
    """Sum an fp32 ``[rows, H]`` partial over the expert axis inside ``shard_map``, returned in ``dtype``.

    With ``gather_rounded`` (prefill layout), an activation dtype narrower than fp32 and ``rows % ep_size == 0`` the
    sum is an fp32 reduce-scatter into row slices, each slice is rounded to ``dtype`` and the rounded slices are
    all-gathered: every element is the ``dtype`` rounding of the fp32 expert-axis sum, as with an all-reduce followed
    by the cast (up to the collective's summation order), while the gather moves ``dtype`` bytes instead of fp32.
    Otherwise one fp32 all-reduce, then the cast.

    Args:
        partial: fp32 partial rows of this expert shard.
        ep_axes: Expert mesh axis names.
        ep_size: Expert-axis size.
        dtype: Activation dtype of the result.
        gather_rounded: Allow the reduce-scatter + rounded all-gather form.
        rounded_wire: With that form, reduce-scatter ``partial`` already rounded to ``dtype`` (half the bytes of an
            fp32 reduce-scatter over the expert axis; APPROXIMATE: a ``dtype`` sum, not the rounding of the fp32 sum).

    Returns:
        ``[rows, H]`` summed over the expert axis, in ``dtype``.
    """
    if gather_rounded and partial.shape[0] % ep_size == 0 and jnp.dtype(dtype).itemsize < 4:
        partial = partial.astype(dtype) if rounded_wire else partial
        partial = jax.lax.psum_scatter(partial, ep_axes, scatter_dimension=0, tiled=True)
        return jax.lax.all_gather(partial.astype(dtype), ep_axes, axis=0, tiled=True)
    return jax.lax.psum(partial, ep_axes).astype(dtype)


_LIVE_COMBINE_MIN_LOCAL_ROWS = 8192
"""Expected local (token, expert) rows per expert shard, ``tokens * top_k / ep``, from which the inference-mode deferred
dispatch combines through the Pallas TPU ``moe_row_gather_sum`` entry (its live-slot kernel) instead of the XLA entry.

Measured on TPU v5p per W8A8 GLM-5.3-Flash routed-MoE layer (hidden 4096, 288 experts top-8, bf16 rows), ms per layer
with the live-slot kernel vs the XLA entry: ep4 x tp1 (72 local experts) at 1,024 / 2,048 / 8,192 / 32,768 tokens,
i.e. 2,048 / 4,096 / 16,384 / 65,536 local rows: 1.033 vs 0.985, 1.494 vs 1.440, 4.895 vs 6.901, 17.93 vs 26.02;
ep2 x tp2 (144 local experts) at 2,048 / 8,192 tokens (8,192 / 32,768 local rows): 2.406 vs 2.774, 7.981 vs 9.392.
Below it the kernel's fixed cost (packing the window rows, sorting the per-block live-slot lists) exceeds the
``[tokens * k, H]`` XLA gather it replaces.
"""

_DMA_ROW_GATHER_MIN_ROWS = 20480
"""Window rows from which the inference-mode deferred dispatch gathers its token rows through the Pallas TPU
``moe_row_gather`` entry (one DMA per row) instead of an XLA gather; both give the same bits.

Measured on one TPU v5p chip, bfloat16 rows of hidden 4096 gathered for expert shard 0 of 4 (288 experts top-8,
random routing), ms per window gather with the DMA kernel vs XLA: 10,240 / 20,480 / 40,960 / 81,920 rows from
4,096 / 8,192 / 16,384 / 32,768 tokens: 0.294 vs 0.191, 0.436 vs 0.651, 0.707 vs 1.145, 1.256 vs 2.118. Below it
the XLA gather is faster.
"""


def resolve_moe_defer_tp_reduce(
    setting: bool | None,
    *,
    path: tp.Literal["replicated", "chunked"],
    blockers: tp.Sequence[str],
    ep_size: int,
) -> bool:
    """Whether the fused MoE reduces over TP after the top-k combine (``moe_defer_tp_reduce``) on ``path``.

    ``True`` turns the deferral on wherever ``path``'s preconditions hold and warns once, naming ``blockers``, where
    they do not. ``False`` keeps it off (the escape hatch). ``None`` is automatic and silent: on TPU and GPU the chunked
    dispatch defers wherever its preconditions hold, and the inference-mode single-pass dispatch with tokens
    replicated over an expert axis defers when that axis has more than one device (``path="replicated"`` with
    ``ep_size > 1``; its ``blockers`` include "not in inference mode", so training never takes it).

    Measured on TPU v5p. Chunked dispatch, GLM-5.3-Flash training on 16 sequences of 131072 tokens with 4-way tensor
    parallelism: the 45-layer grad step took 48.66 s deferred against 50.95 s, and at 12 layers the cross-entropy
    gradient norm moved by 0.01%, inside the 0.013% between two identical runs. Replicated dispatch, per W8A8
    GLM-5.3-Flash layer (hidden 4096, 288 experts top-8): 1.2-1.6x at ep4 x tp1 and ep2 x tp2, neutral (0.98-1.00x)
    at ep1 x tp4.

    Args:
        setting: The config value: ``True``, ``False`` or ``None`` (automatic).
        path: ``"replicated"`` (single-pass dispatch, tokens replicated over the expert axis) or ``"chunked"``.
        blockers: Unmet preconditions of ``path``; empty when it can run.
        ep_size: Expert-axis size.

    Returns:
        Whether ``path`` defers its TP reduction.
    """
    if setting is None:
        if path == "chunked":
            return not blockers and jax.default_backend() in ("tpu", "gpu")
        return not blockers and ep_size > 1
    if not bool(setting):
        return False
    if blockers:
        logger.warn_once(f"moe_defer_tp_reduce is set but inactive here: {', '.join(blockers)}.")
        return False
    return True


SharedExpertKernels = tuple[jax.Array, jax.Array, jax.Array, jax.Array]
"""``(gate_up_codes [H, 2I], gate_up_scales [1, 2I], down_codes [I, H], down_scales [1, H])``: int8 codes, f32 scales."""


def _default_topk_normalize_weights(weights: jax.Array) -> jax.Array:
    """Normalize top-k expert weights by their sum (no-op for ``k <= 1``)."""
    if weights.shape[-1] <= 1:
        return weights
    return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)


def _default_passthrough_weights(weights: jax.Array) -> jax.Array:
    """Pass selected top-k weights through unchanged (``TOP_K_NDIV``)."""
    return weights


def _resolve_gpu_fused_softmax_topk(
    raw_logits: jax.Array,
    *,
    n_routed_experts: int,
    num_experts_per_tok: int,
    hooks: MoeFusedHooks | None,
    select_hook: Callable[..., tuple[jax.Array, jax.Array]] | None,
    refine_weights_hook: Callable[[jax.Array], jax.Array] | None,
) -> Callable[[jax.Array, jax.Array | None, int], tuple[jax.Array, jax.Array]] | None:
    """Return a fused GPU TileLang softmax+top-k ``select_hook`` when default softmax routing qualifies.

    Replaces separate XLA ``jax.nn.softmax([T, E] f32)`` + ``jax.lax.top_k([T, E], k)``
    + ``normalize_selected_weights`` (and their remat + backward passes) with a single
    TileLang ``moe_group_topk_select(..., score_fn="softmax", n_group=1)`` kernel on
    NVIDIA GPUs for standard ``TOP_K`` / ``TOP_K_NDIV`` softmax routers (e.g. Qwen3.5,
    Qwen4-MoE, Qwen4-Exp) while preserving exact TPU, CPU, decode, and custom-hook paths.
    """
    if (
        select_hook is not None
        or jax.default_backend() != "gpu"
        or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        or inference_mode_forces_decode()
    ):
        return None
    if hooks is not None and (
        hooks.after_gate is not None or hooks.normalize_gate_logits is not None or hooks.before_topk is not None
    ):
        return None

    from ._routing import _is_batch_or_jvp_tracer, moe_group_topk_select, normalize_selected_weights

    if refine_weights_hook is None or refine_weights_hook is _default_passthrough_weights:
        norm_topk_prob = False
    elif refine_weights_hook is _default_topk_normalize_weights:
        norm_topk_prob = int(num_experts_per_tok) > 1
    elif refine_weights_hook is normalize_selected_weights:
        norm_topk_prob = True
    else:
        return None

    if jnp.dtype(raw_logits.dtype) not in (
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.float32),
    ):
        return None
    if _is_batch_or_jvp_tracer(raw_logits):
        return None

    from ejkernel.modules.operations.moe_group_topk_select import (  # pyright: ignore[reportMissingTypeStubs]
        TILELANG_MAX_EXPERTS,
        TILELANG_MAX_K,
        moe_group_topk_select_tilelang_available,
    )

    experts = int(n_routed_experts)
    k = int(num_experts_per_tok)
    if not (
        1 <= experts <= TILELANG_MAX_EXPERTS
        and 1 <= k <= TILELANG_MAX_K
        and k <= experts
        and moe_group_topk_select_tilelang_available()
    ):
        return None

    return partial(
        moe_group_topk_select,
        n_routed_experts=experts,
        score_fn="softmax",
        e_score_correction_bias=None,
        n_group=1,
        topk_group=1,
        group_topk_k=1,
        group_score="topk_sum",
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=1.0,
        norm_eps=1e-8,
    )


def _try_eval_fused_gated_shared_expert(
    shared_expert: spx.Module,
    shared_expert_gate: spx.Module,
    x: jax.Array,
    *,
    config: EasyDeLBaseConfig,
    fp32_combine: bool,
) -> jax.Array | None:
    """Fuse shared-expert up projection(s) with ``shared_expert_gate`` into one GPU GEMM.

    Eliminates starved ``N=1`` ``shared_expert_gate`` GEMMs (and duplicate ``x`` reads
    plus separate ``gate_proj`` / ``up_proj`` GEMMs on unfused shared experts like
    ``Qwen4ExpMLP``) during GPU training when ``tp_size <= 1`` and all projections are
    plain, bias-free :class:`ColumnParallelLinear` modules without custom hooks,
    quantization, dropout, or declared custom activations.
    """
    if jax.default_backend() != "gpu" or is_inference_mode() or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if getattr(shared_expert.forward, "_easydel_auto_remat_wrapped", False):
        return None
    if (
        getattr(shared_expert, "_spx_pre_hooks", None)
        or getattr(shared_expert, "_spx_fwd_hooks", None)
        or getattr(shared_expert, "_spx_contexts", None)
        or getattr(shared_expert, "_spx_policy", None) is not None
    ):
        return None
    if (
        getattr(shared_expert, "dropout", None) is not None
        or getattr(shared_expert, "output_scale", None) is not None
        or getattr(shared_expert, "down_multiplier", None) is not None
        or getattr(shared_expert, "fused_act_name", None) is not None
        or getattr(shared_expert, "fused_act_params", None) is not None
        or getattr(shared_expert, "activations_in_float32", False)
    ):
        return None
    act_fn = getattr(shared_expert, "act_fn", None)
    down_proj = getattr(shared_expert, "down_proj", None)
    if act_fn is None or down_proj is None:
        return None

    from easydel.layers.layouts import split_fused_gate_up_projection
    from easydel.layers.linears import can_fuse_parallel_linears, fused_parallel_projections_and_split
    from easydel.layers.mlp import GatedMLP

    gate_up_proj = getattr(shared_expert, "gate_up_proj", None)
    gate_proj = getattr(shared_expert, "gate_proj", None)
    up_proj = getattr(shared_expert, "up_proj", None)

    is_standard_gated_mlp = isinstance(shared_expert, GatedMLP) and type(shared_expert).forward is GatedMLP.forward
    cls_name = type(shared_expert).__name__
    is_qwen3_next_mlp = cls_name == "Qwen3NextMLP" and not getattr(config, "separate_mlp_gate_up_proj", False)
    is_qwen4_exp_mlp = cls_name == "Qwen4ExpMLP"

    if gate_up_proj is not None and (is_standard_gated_mlp or is_qwen3_next_mlp):
        projs = (gate_up_proj, shared_expert_gate)
        if not can_fuse_parallel_linears(projs, x, config=config, allow_fused_layout=True):
            return None
        x_sharded = spx.apply_logical_sharding(
            x,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=config.runtime_sharding_resolver,
        )
        gate_up, gate_input = fused_parallel_projections_and_split(projs, x_sharded, checkpoint_tag=None)
        gate_up = checkpoint_name(gate_up, "mlp_gate_up")
        gate_raw, up = split_fused_gate_up_projection(gate_up, config=config)
        gate = checkpoint_name(act_fn(gate_raw), "mlp_gate")
        shared_out = checkpoint_name(down_proj(gate * up), "mlp_down")
        shared_out = checkpoint_name(
            spx.apply_logical_sharding(
                shared_out,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=config.runtime_sharding_resolver,
            ),
            "mlp_output",
        )
    elif gate_proj is not None and up_proj is not None and (is_standard_gated_mlp or is_qwen4_exp_mlp):
        projs = (gate_proj, up_proj, shared_expert_gate)
        if not can_fuse_parallel_linears(projs, x, config=config):
            return None
        if is_standard_gated_mlp:
            x_in = spx.apply_logical_sharding(
                x,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=config.runtime_sharding_resolver,
            )
            gate_raw, up, gate_input = fused_parallel_projections_and_split(projs, x_in, checkpoint_tag=None)
            gate_raw = checkpoint_name(gate_raw, "mlp_gate_raw")
            up = checkpoint_name(up, "mlp_up")
            gate = checkpoint_name(act_fn(gate_raw), "mlp_gate")
            shared_out = checkpoint_name(down_proj(gate * up), "mlp_down")
            shared_out = checkpoint_name(
                spx.apply_logical_sharding(
                    shared_out,
                    dynamic_axes=common_types.HiddenStateSharding,
                    partition_manager=config.runtime_sharding_resolver,
                ),
                "mlp_output",
            )
        else:
            gate_raw, up, gate_input = fused_parallel_projections_and_split(projs, x, checkpoint_tag=None)
            gate_raw = checkpoint_name(gate_raw, "moe_shared_up")
            up = checkpoint_name(up, "moe_shared_up")
            shared_out = down_proj(act_fn(gate_raw) * up)
    else:
        return None

    if fp32_combine:
        return shared_out.astype(jnp.float32) * jax.nn.sigmoid(gate_input.astype(jnp.float32))
    return shared_out * jax.nn.sigmoid(gate_input)


def _eval_shared_expert(shared_expert: tp.Any, hidden_state: jax.Array) -> jax.Array:
    """Invoke a shared-expert module or callable and unwrap optional ``(output, aux)`` tuples."""
    out = shared_expert(hidden_state)
    return out[0] if isinstance(out, tuple) else out


def _shared_expert_fold_spec(
    shared_expert: tp.Any,
    *,
    hidden_size: int,
    tp_size: int,
) -> tuple[SharedExpertKernels, Callable[[jax.Array, jax.Array], jax.Array]] | None:
    """Weights and combine for running ``shared_expert`` inside the deferred dispatch, or ``None`` to add it outside.

    The shared expert folds when it is a gated MLP that ``gated_mlp_forward`` (``easydel/layers/mlp.py``) runs on its
    fused integer route in W8A8: its forward is that helper (a ``GatedMLP``, or a module declaring its combine through
    ``fused_act_name``), ``use_fused_mlp`` is on and ``FORCE_NATIVE_RUNTIME`` off, the fused ``gate_up_proj`` and
    ``down_proj`` are bias-free per-channel int8 quantized linears with an explicit 8-bit activation contract (no output
    scale, no runtime re-pack), and the fused gate/up layout has one interleave segment per TP rank, so each rank's
    column shard is its own ``[gate | up]`` pair. Anything else returns ``None`` and runs exactly as before.

    Args:
        shared_expert: The module ``moe_call`` received as ``shared_expert``.
        hidden_size: Width of the expert input.
        tp_size: TP size of the expert mesh.

    Returns:
        ``(kernels, combine)``: the weights (scales as float32) and the ``(gate, up) -> hidden`` combine, or ``None``.
    """
    from ejkernel.modules import resolve_mlp_combine  # pyright: ignore[reportMissingTypeStubs]

    from easydel.layers.layouts import tensor_parallel_size
    from easydel.layers.linears import ParallelLinearQuantized
    from easydel.layers.mlp import GatedMLP, _act_name, _declared_combine, _mesh_supported

    config = getattr(shared_expert, "config", None)
    gate_up = getattr(shared_expert, "gate_up_proj", None)
    down = getattr(shared_expert, "down_proj", None)
    if config is None or not all(isinstance(proj, ParallelLinearQuantized) for proj in (gate_up, down)):
        return None
    if not getattr(config, "use_fused_mlp", True) or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if _mesh_supported(config) is None:
        return None
    for proj in (gate_up, down):
        runtime_cfg = getattr(proj, "_runtime_config", None)
        proj_cfg = getattr(proj, "config", None)
        if (
            getattr(proj, "use_bias", False)
            or getattr(proj, "output_scale", 1.0) != 1.0
            or (runtime_cfg is not None and runtime_cfg() is not None)
            or getattr(proj_cfg, "activation_policy", "auto") != "explicit"
            or getattr(proj_cfg, "activation_bits", None) != 8
        ):
            return None
        try:
            mode, _group_size, bits, needs_biases = proj._resolve_ejkernel_params()
        except Exception:
            return None
        if mode != "channelwise" or bits != 8 or needs_biases:
            return None
    declared = _declared_combine(shared_expert)
    if declared is None and not isinstance(shared_expert, GatedMLP):
        # A module without a declared combine may compute something other than ``act(gate) * up`` in its own forward.
        return None
    act, act_params = declared if declared is not None else (_act_name(config, shared_expert), ())
    if act is None:
        return None
    gu_codes, gu_scales, dn_codes, dn_scales = (
        getattr(leaf, "value", leaf)
        for leaf in (gate_up.quant_kernel, gate_up.quant_scales, down.quant_kernel, down.quant_scales)
    )
    if any(leaf is None for leaf in (gu_codes, gu_scales, dn_codes, dn_scales)):
        return None
    if gu_codes.dtype != jnp.int8 or dn_codes.dtype != jnp.int8 or gu_codes.ndim != 2 or dn_codes.ndim != 2:
        return None
    inter = int(dn_codes.shape[0])
    if tuple(gu_codes.shape) != (hidden_size, 2 * inter) or int(dn_codes.shape[1]) != hidden_size:
        return None
    if int(gu_scales.size) != 2 * inter or int(dn_scales.size) != hidden_size:
        return None
    if max(1, int(tensor_parallel_size(config, arr=gu_codes))) != tp_size or inter % tp_size:
        return None
    kernels = (
        gu_codes,
        gu_scales.reshape(1, -1).astype(jnp.float32),
        dn_codes,
        dn_scales.reshape(1, -1).astype(jnp.float32),
    )
    return kernels, resolve_mlp_combine(act, tuple(act_params))


def _shared_expert_rows(
    rows: jax.Array,
    kernels: SharedExpertKernels,
    combine: Callable[[jax.Array, jax.Array], jax.Array],
) -> jax.Array:
    """W8A8 shared expert on ``rows`` with one TP rank's weight shards, inside the fused MoE ``shard_map``.

    Both projections run as one-group int8 ``grouped_matmul_channelwise`` calls, the int8 ragged dot of the routed
    experts, which reads the stored ``[K, N]`` codes in place (a plain int8 dot re-tiles the weight shard on every call
    on TPU v5p): per-row int8 activations, exact int32 accumulation, per-channel scales. This rank's gate/up shard
    splits in halves (one interleave segment per rank), the combine runs in float32 as ``fused_mlp``'s XLA composition
    does, and the down projection quantizes this rank's slice of each hidden row, as the routed experts' down
    projection does.

    Args:
        rows: Token rows ``[r, H]`` (floating).
        kernels: This rank's ``(gate_up_codes [H, 2I/tp], gate_up_scales [1, 2I/tp], down_codes [I/tp, H],
            down_scales [1, H])``.
        combine: The ``(gate, up) -> hidden`` combine.

    Returns:
        float32 ``[r, H]``: this rank's down-projection partial sums (to be summed over TP).
    """
    from ejkernel.modules import grouped_matmul_channelwise  # pyright: ignore[reportMissingTypeStubs]

    gu_codes, gu_scales, dn_codes, dn_scales = kernels
    sizes = jnp.full((1,), rows.shape[0], dtype=jnp.int32)
    gate_up = grouped_matmul_channelwise(
        rows,
        gu_codes[None],
        gu_scales[None],
        sizes,
        activation_bits=8,
        preferred_element_type=rows.dtype,
        platform="xla",
    )
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = combine(gate.astype(jnp.float32), up.astype(jnp.float32)).astype(rows.dtype)
    return grouped_matmul_channelwise(
        hidden,
        dn_codes[None],
        dn_scales[None],
        sizes,
        activation_bits=8,
        preferred_element_type=jnp.float32,
        platform="xla",
    )


def _shared_expert_fused_act(config: tp.Any, shared_expert: tp.Any) -> tuple[str, tuple[float, ...]] | None:
    """``(activation, act_params)`` of the folded shared expert when ``moe_shared_expert_fused_kernel`` applies.

    The switch is opt-in, serving only (inference mode) and TPU only; ``None`` keeps ``_shared_expert_rows``.
    """
    if not bool(getattr(config, "moe_shared_expert_fused_kernel", False)) or not is_inference_mode():
        return None
    if jax.default_backend() != "tpu":
        return None
    from easydel.layers.mlp import _act_name, _declared_combine

    declared = _declared_combine(shared_expert)
    act, act_params = declared if declared is not None else (_act_name(config, shared_expert), ())
    if act is None:
        return None
    return str(act), tuple(float(v) for v in act_params)


def _shared_expert_rows_fused(
    rows: jax.Array,
    kernels: SharedExpertKernels,
    act: tuple[str, tuple[float, ...]],
) -> jax.Array | None:
    """``_shared_expert_rows`` through eJKernel's ``shared_expert_w8a8`` Pallas kernel (``None``: not supported here).

    The bfloat16 rows are materialized first (``optimization_barrier``) so an upstream cast cannot fuse into the
    kernel's quantization. Approximate against ``_shared_expert_rows`` in a served graph (see
    ``EasyDeLBaseConfig.moe_shared_expert_fused_kernel``).
    """
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        shared_expert_w8a8,
        shared_expert_w8a8_unsupported_reason,
    )

    gu_codes, gu_scales, dn_codes, dn_scales = kernels
    if shared_expert_w8a8_unsupported_reason(rows, gu_codes, gu_scales, dn_codes, dn_scales) is not None:
        return None
    rows = jax.lax.optimization_barrier(rows)
    return shared_expert_w8a8(
        rows, gu_codes, gu_scales, dn_codes, dn_scales, activation=act[0], act_params=act[1], platform="pallas"
    )


def _fused_segment_acts(
    expert_layer: tp.Any, shared_expert: tp.Any
) -> tuple[tuple[str, tuple[float, ...]], tuple[str, tuple[float, ...]] | None] | None:
    """Routed and shared ``(activation, act_params)`` for ``moe_decode_fused_segment_kernel``, or ``None``.

    The routed combine must be declared on the expert module (``fused_act_name``); the shared expert's comes from its
    declaration or its config's activation, as for ``moe_shared_expert_fused_kernel``.
    """
    from easydel.layers.mlp import _act_name, _declared_combine

    routed = _declared_combine(expert_layer) if expert_layer is not None else None
    if routed is None:
        return None
    if shared_expert is None:
        return routed, None
    shared = _declared_combine(shared_expert)
    if shared is None:
        name = _act_name(getattr(shared_expert, "config", None), shared_expert)
        if name is None:
            return None
        shared = (name, ())
    return routed, (str(shared[0]), tuple(float(v) for v in shared[1]))


def _fused_decode_segment(
    x2d: jax.Array,
    experts: jax.Array,
    combine_weights: jax.Array,
    kernels: tuple[tp.Any, tp.Any, tp.Any],
    shared_kernels: SharedExpertKernels | None,
    acts: tuple[tuple[str, tuple[float, ...]], tuple[str, tuple[float, ...]] | None],
    control: jax.Array,
) -> jax.Array | None:
    """One expert shard's decode MoE segment through eJKernel's ``moe_decode_fused_w8a8`` (``None``: unsupported).

    Args:
        x2d: Token rows ``[tokens, H]`` in the module dtype.
        experts: Global top-k expert ids ``[tokens, k]``.
        combine_weights: float32 combine weights ``[tokens, k]``.
        kernels: This shard's ``(gate, up, down)`` ``(codes, scales)`` pairs.
        shared_kernels: This TP rank's folded shared-expert shards, or ``None``.
        acts: Routed and shared ``(activation, act_params)`` (``_fused_segment_acts``).
        control: int32 ``[3]``: global id of local expert 0, shared-expert row start and end.

    Returns:
        float32 ``[tokens, H]`` partial sums (routed plus shared rows) of this shard, not reduced over TP or ep.
    """
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        moe_decode_fused_w8a8,
        moe_decode_fused_w8a8_unsupported_reason,
    )

    (gate_codes, gate_scales), (up_codes, up_scales), (down_codes, down_scales) = kernels
    shared = tuple(shared_kernels) if shared_kernels is not None else (None, None, None, None)
    operands = (x2d, experts, combine_weights, gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales)
    if moe_decode_fused_w8a8_unsupported_reason(*operands, control, *shared) is not None:
        return None
    routed_act, shared_act = acts
    if shared_kernels is not None and shared_act is None:
        return None
    # Materialize the rows so an upstream cast cannot fuse into the kernel's quantization.
    x2d = jax.lax.optimization_barrier(x2d)
    return moe_decode_fused_w8a8(
        x2d,
        *operands[1:],
        control,
        *shared,
        activation=routed_act[0],
        act_params=routed_act[1],
        shared_activation=shared_act[0] if shared_act is not None else "silu",
        shared_act_params=shared_act[1] if shared_act is not None else (),
        platform="pallas",
    )


class BaseMoeModule(spx.Module, ABC):
    """Abstract base class shared by every Mixture-of-Experts module in EasyDeL.

    This is THE base class consumed by ~15 MoE model implementations (DeepSeek,
    Qwen, Mixtral, Llama4, Arctic, Falcon-H1, GLM, GPT-OSS, etc.). It owns the
    bulk of the MoE machinery so that concrete models only need to define their
    own gate/router and expert kernels and then dispatch to :meth:`moe_call`.
    Responsibilities provided here:

    * Token routing helpers (``_replicate_and_sort_tokens``, capacity masking,
      expert-group masks for hierarchical routing).
    * Three execution paths: fused grouped-matmul (:meth:`_sparse_moe_call`),
      dense per-token einsum (:meth:`_moe_call_dense`), and the standard
      permute / call-expert-layer / unpermute path (:meth:`_moe_call_standard`).
    * Distributed sharding plumbing: expert-mesh construction
      (3D ``(dp, expert, tp)`` or stage-local 5D fall-through), partition-spec
      generation via :meth:`get_moe_spec`, and shard-map orchestration for
      ring-of-experts and ragged-all-to-all expert parallelism.
    * Loss & metrics computation (load-balancing loss, router z-loss,
      utilization, entropy) aggregated into :class:`MoeMetrics`.
    * Per-routing-strategy default hook auto-configuration via
      :meth:`_configure_hooks_for_routing_strategy`.

    Subclasses must implement :meth:`forward` (decorated ``@abstractmethod``)
    and are responsible for owning their own gate layer and expert kernels.

    Attributes:
        config (EasyDeLBaseConfig): Model configuration; carries MoE-related
            knobs (`moe_method`, `use_ring_of_experts`, `use_expert_tensor_mode`,
            `fsdp_is_ep_bound`, `sp_is_ep_bound`, etc.).
        runtime_sharding_resolver: Resolver used to translate logical axis
            names (DP/FSDP/EP/TP/SP) into physical mesh axis names.
        n_routed_experts (int): Total number of routable experts.
        num_experts_per_tok (int): Top-k width used by routing.
        hidden_size (int): Hidden dimension of inputs and outputs.
        lbl_coef (float | None): Coefficient for the load-balancing loss
            (``None`` disables it).
        rzl_coef (float | None): Coefficient for the router z-loss
            (``None`` disables it).
        routing_strategy (MoeRoutingStrategy): Top-k / Switch / Expert-Choice /
            Hash strategy applied at the gate.
        load_balancing_strategy (MoeLoadBalancingStrategy): Which aux-loss
            formulation to apply when ``lbl_coef`` is set.
        moe_hooks (MoeFusedHooks): Hook bundle invoked at fixed pipeline
            points; defaults to an empty bundle.
        module_moe_method (MoEMethods): Cached value of ``config.moe_method``;
            picks the execution path inside :meth:`moe_call`.
        expert_mesh / auto_expert_mesh / expert_abstract_mesh: Pre-computed
            expert meshes pulled from the config and used as fallbacks when
            the stage-local mesh cannot be resolved.
        dtype (jnp.dtype): Compute dtype, defaulting to ``bfloat16``.
        _mesh: The raw JAX mesh stored from ``config.mesh`` (used via the
            :attr:`mesh` property after stage resolution).
    """

    def __init__(
        self,
        config: EasyDeLBaseConfig,
        n_routed_experts: int | None = None,
        num_experts_per_tok: int | None = None,
        hidden_size: int | None = None,
        lbl_coef: float | None = None,
        rzl_coef: float | None = None,
        routing_strategy: MoeRoutingStrategy = MoeRoutingStrategy.TOP_K,
        load_balancing_strategy: MoeLoadBalancingStrategy = MoeLoadBalancingStrategy.STANDARD,
        moe_hooks: MoeFusedHooks | None = None,
    ):
        """Initialize the shared MoE state from the model config.

        Mostly a cache of config-derived values plus a default empty
        :class:`MoeFusedHooks` bundle. No parameters are created here; expert
        kernels and gate weights belong to the concrete subclass.

        Args:
            config: Configuration object exposing mesh, partition resolver,
                and ``moe_*`` knobs (method, ring-of-experts flag, expert mesh).
            n_routed_experts: Total expert count. Falls back to
                ``config.n_routed_experts`` when ``None``.
            num_experts_per_tok: Top-k width per token. Falls back to
                ``config.num_experts_per_tok`` when ``None``.
            hidden_size: Hidden dimension of MoE inputs/outputs. Falls back to
                ``config.hidden_size`` when ``None``.
            lbl_coef: Coefficient on the load-balancing aux loss; ``None``
                disables it.
            rzl_coef: Coefficient on the router z-loss; ``None`` disables it.
            routing_strategy: Strategy used to map tokens to experts.
            load_balancing_strategy: Formulation used by
                :meth:`_compute_load_balancing_loss`.
            moe_hooks: Optional bundle of pipeline hooks. ``None`` instantiates
                an empty :class:`MoeFusedHooks`.
        """
        super().__init__()
        self.config = config
        self._mesh = config.mesh
        self.runtime_sharding_resolver = config.runtime_sharding_resolver
        self.n_routed_experts = n_routed_experts or config.n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok or config.num_experts_per_tok
        self.hidden_size = hidden_size or config.hidden_size
        self.lbl_coef = lbl_coef
        self.rzl_coef = rzl_coef
        self.routing_strategy = routing_strategy
        self.load_balancing_strategy = load_balancing_strategy
        self.moe_hooks: MoeFusedHooks | None = MoeFusedHooks() if moe_hooks is None else moe_hooks
        self.module_moe_method = self.config.moe_method

        self.expert_mesh = self.config.expert_mesh
        self.auto_expert_mesh = self.config.auto_expert_mesh
        self.expert_abstract_mesh = self.config.expert_abstract_mesh

        self.dtype = getattr(self, "dtype", jnp.bfloat16)

    @property
    def mesh(self):
        """Resolve the active stage-local mesh for this MoE module.

        Returns:
            The :class:`StageMesh` (or compatible mesh) currently active for
            the surrounding pipeline stage. When no MPMD pipeline is in scope
            this is equivalent to the module's stored ``self._mesh``.
        """
        return resolve_stage_mesh(self._mesh)

    def _build_active_expert_mesh(
        self,
        *,
        axis_types: tuple[jax.sharding.AxisType, ...],
        arr: jax.Array | None = None,
    ) -> spx.SpxMesh:
        """Return the active stage-local mesh used by fused MoE kernels.

        In an MPMD stage, the safest layout is the stage submesh itself:
        ``(dp, fsdp, ep, tp, sp)`` with the pipeline axis already removed. On a
        non-MPMD mesh whose ``pp`` axis has size 1 the resolved mesh is used
        unchanged (``pp`` kept), so MoE outputs share the model mesh's abstract
        mesh. The shard-map then marks only ``dp``/``ep``/``tp`` as manual axes.
        This avoids lowering a separate 3D concrete mesh inside the stage HLO,
        which can confuse TPU enhanced-barrier validation when other stage
        work is compiled in the same executable.

        If a production config binds a non-size-one ``fsdp`` or ``sp`` axis
        into expert parallelism, we still fall back to the historical folded
        3D ``(dp, ep, tp)`` mesh so that the expert axis keeps the requested
        size. When the active stage has no resolvable mesh, the pre-computed
        ``self.auto_expert_mesh`` is returned as a fallback.

        Args:
            axis_types: Three :class:`jax.sharding.AxisType` values, one per
                axis of the resulting expert mesh ``(dp, expert, tp)``. Use
                ``Auto`` for the auto-resharding path and ``Manual`` for the
                shard-map path.
            arr: Optional sample array used by :func:`resolve_stage_mesh` to
                determine the active MPMD stage when none has been entered
                explicitly.

        Returns:
            A stage-local :class:`spx.SpxMesh`, either the stage mesh (5-D MPMD
            submesh, or the 6-D model mesh with a size-1 ``pp``) or the folded
            3D expert mesh when bound axes require folding.
        """
        mesh = resolve_stage_mesh(self._mesh, arr=arr)
        if mesh is None:
            return self.auto_expert_mesh

        runtime_sharding_resolver = self.runtime_sharding_resolver
        dpname = typing.cast(str, resolve_eformer_axis(DP, runtime_sharding_resolver))
        fsdpname = typing.cast(str, resolve_eformer_axis(FSDP, runtime_sharding_resolver))
        epname = typing.cast(str, resolve_eformer_axis(EP, runtime_sharding_resolver))
        tpname = typing.cast(str, resolve_eformer_axis(TP, runtime_sharding_resolver))
        spname = typing.cast(str, resolve_eformer_axis(SP, runtime_sharding_resolver))

        axis_sizes = dict[MeshAxisName, Any](mesh.shape)
        axis_names = tuple(mesh.axis_names)
        mesh_devices = mesh.devices
        pp_size = int(axis_sizes.get("pp", 1)) if "pp" in axis_names else 1
        fsdp_size = int(axis_sizes.get(fsdpname, 1)) if fsdpname is not None else 1
        sp_size = int(axis_sizes.get(spname, 1)) if spname is not None else 1
        bound_folds = (self.config.fsdp_is_ep_bound and fsdp_size > 1) or (self.config.sp_is_ep_bound and sp_size > 1)
        can_use_stage_mesh = (
            pp_size == 1
            and dpname in axis_names
            and epname in axis_names
            and tpname in axis_names
            # Bound fsdp/sp axes stay on the stage mesh and join the expert axis as a compound name (see
            # ``_expert_axis_group``). Expert-tensor mode still folds: it puts experts on tp and needs size 1 anyway.
            and (not bound_folds or not self.config.use_expert_tensor_mode)
        )
        if can_use_stage_mesh:
            # Keep the (size-1) ``pp`` axis when the resolved mesh has one: the stage mesh then shares the model mesh's
            # abstract mesh, so MoE outputs stay on the same mesh as every other array. Dropping it typed MoE outputs
            # on a pp-less mesh, which JAX rejects ("mesh should be the same across the entire program") as soon as the
            # program contains a device-requiring primitive such as a host callback. MPMD stage submeshes already lack
            # ``pp`` and are unchanged.
            stage_axis_names = axis_names
            stage_devices = mesh_devices.reshape(tuple(axis_sizes[axis_name] for axis_name in stage_axis_names))
            manual_axis_types = {
                dpname: axis_types[0],
                epname: axis_types[1],
                tpname: axis_types[2],
            }
            for bound_name in self._expert_axis_group_names(axis_sizes)[1:]:
                manual_axis_types[bound_name] = axis_types[1]
            stage_mesh = jax.sharding.Mesh(
                stage_devices,
                axis_names=stage_axis_names,
                axis_types=tuple[AxisType, ...](
                    manual_axis_types.get(axis_name, jax.sharding.AxisType.Auto) for axis_name in stage_axis_names
                ),
            )
            return spx.SpxMesh(jax_mesh=stage_mesh, mpmd_axis=None)

        assigned_axes: dict[str, str] = {}
        size_by_group = {"dp": 1, "ep": 1, "tp": 1}

        def assign_axis(axis_name: str | None, group: str) -> None:
            """Bucket a physical mesh axis into one of the three MoE groups.

            Updates the enclosing ``assigned_axes`` and ``size_by_group``
            tables in place: a previously unseen axis is recorded under
            ``group`` and its size is multiplied into the running product
            for that group. ``None`` and already-assigned axes are skipped.

            Args:
                axis_name: Physical mesh axis name as resolved from the
                    runtime sharding resolver (or ``None`` when the logical
                    axis does not exist).
                group: Target bucket - one of ``"dp"``, ``"ep"`` or ``"tp"``.
            """
            if axis_name is None or axis_name in assigned_axes:
                return
            assigned_axes[axis_name] = group
            size_by_group[group] *= axis_sizes.get(axis_name, 1)

        assign_axis(tpname, "tp")
        assign_axis(epname, "ep")
        assign_axis(dpname, "dp")
        assign_axis(fsdpname, "ep" if self.config.fsdp_is_ep_bound else "dp")
        assign_axis(spname, "ep" if self.config.sp_is_ep_bound else "dp")

        return spx.SpxMesh(
            jax_mesh=jax.sharding.Mesh(
                mesh_devices.flatten().reshape(size_by_group["dp"], size_by_group["ep"], size_by_group["tp"]),
                axis_names=(dpname, epname, tpname),
                axis_types=axis_types,
            ),
            mpmd_axis=None,
        )

    def _expert_axis_group_names(self, axis_sizes: dict) -> tuple[str, ...]:
        """Physical axes forming the expert dimension on a stage mesh: ``ep`` then any bound ``sp`` / ``fsdp``.

        Order follows :func:`get_moe_partition_spec`'s ``module_view`` (``ep`` major), so each device's expert block
        is a sub-block of its at-rest ``P("ep", ...)`` shard and the shard_map boundary only slices locally.
        Bound axes of size 1 are omitted.
        """
        resolver = self.runtime_sharding_resolver
        names = [typing.cast(str, resolve_eformer_axis(EP, resolver))]
        for logical, bound in ((SP, self.config.sp_is_ep_bound), (FSDP, self.config.fsdp_is_ep_bound)):
            name = resolve_eformer_axis(logical, resolver)
            if bound and isinstance(name, str) and name not in names and int(axis_sizes.get(name, 1)) > 1:
                names.append(name)
        return tuple(names)

    def _expert_axis_group(self, expert_mesh: spx.SpxMesh) -> str | tuple[str, ...]:
        """Collective/partition name of the expert dimension on ``expert_mesh``.

        A plain axis name on the folded 3-D mesh and on stage meshes without bound axes; a compound tuple such as
        ``("ep", "fsdp")`` when bound fsdp/sp axes stay on the stage mesh. Keeping the stage mesh (instead of a
        separate folded mesh) keeps one abstract mesh per program, which JAX requires once the program holds a host
        callback ("mesh should be the same across the entire program").
        """
        epname = typing.cast(str, resolve_eformer_axis(EP, self.runtime_sharding_resolver))
        axis_names = tuple(expert_mesh.jax_mesh.axis_names)
        if len(axis_names) == 3 or self.config.use_expert_tensor_mode or epname not in axis_names:
            return epname
        group = self._expert_axis_group_names(dict(expert_mesh.jax_mesh.shape))
        return group if len(group) > 1 else epname

    def _active_auto_expert_mesh(self, arr: jax.Array | None = None) -> spx.SpxMesh:
        """Build the stage-local 3-D MoE mesh in auto-resharding mode.

        Thin wrapper over :meth:`_build_active_expert_mesh` that pins all
        three axes to ``jax.sharding.AxisType.Auto`` so that Spectrax/JAX may
        re-distribute tensors transparently when the user takes the
        auto-resharding code path (as opposed to the manual ``shard_map``
        path used by the fused kernels).

        Args:
            arr: Optional sample array used by :func:`resolve_stage_mesh` to
                infer the active MPMD stage. ``None`` falls back to the
                module's stored mesh.

        Returns:
            A new :class:`spx.SpxMesh` of shape ``(dp_size, ep_size,
            tp_size)`` with all axes typed ``Auto``, suitable for sharding
            constraints in the auto-resharding MoE call paths.
        """
        return self._build_active_expert_mesh(
            axis_types=(
                jax.sharding.AxisType.Auto,
                jax.sharding.AxisType.Auto,
                jax.sharding.AxisType.Auto,
            ),
            arr=arr,
        )

    def _ep_carries_batch_active(self, expert_mesh: spx.SpxMesh) -> bool:
        """Whether the MaxText-style "ep carries batch" dispatch is active.

        The ``moe_ep_carries_batch`` knob shards the token batch over the
        expert axis and dispatches tokens to their expert-owning shard with a
        ragged all-to-all (instead of replicating the batch over ep and
        computing at home). It only composes with the SPMD stage-mesh layout
        where dp/fsdp/ep are distinct mesh axes:

        * non-ring only - ring-of-experts all-gathers the batch over ep, the
          exact opposite placement;
        * ``fsdp_is_ep_bound`` must be ``False`` and ``sp_is_ep_bound`` must be
          ``False`` or the sp axis of size 1 (the fold is then a no-op) - the
          folded 3-D expert mesh absorbs those axes into ep and has no
          distinct fsdp axis to co-shard the batch with;
        * ``use_expert_tensor_mode`` swaps ep onto tp and has no expert axis
          to dispatch over;
        * ``n_routed_experts`` must divide by ep so every shard owns the same
          contiguous expert block (the traffic matrix assumes it).

        Shape-dependent conditions (batch divisibility by ``dp*fsdp*ep``) are
        checked separately in :meth:`_sparse_moe_call`, which may still
        deactivate the path per layer invocation.

        Args:
            expert_mesh: Active expert mesh from
                :meth:`_build_active_expert_mesh`.

        Returns:
            ``True`` when every static condition for the ep-carries-batch
            dispatch holds on this mesh.
        """
        if not bool(getattr(self.config, "moe_ep_carries_batch", False)):
            return False
        axis_names = expert_mesh.jax_mesh.axis_names
        axis_sizes = dict(expert_mesh.jax_mesh.shape)
        ep_axis_name = resolve_eformer_axis(EP, self.runtime_sharding_resolver)
        fsdp_axis_name = resolve_eformer_axis(FSDP, self.runtime_sharding_resolver)
        sp_axis_name = resolve_eformer_axis(SP, self.runtime_sharding_resolver)
        # Stage-mesh path only: the folded 3-D expert mesh has no distinct
        # fsdp axis, and MPMD stages (pp > 1) always fold.
        if not (isinstance(ep_axis_name, str) and ep_axis_name in axis_names):
            return False
        if not (isinstance(fsdp_axis_name, str) and fsdp_axis_name in axis_names):
            return False
        ep_size = int(axis_sizes[ep_axis_name])
        sp_size = int(axis_sizes.get(sp_axis_name, 1)) if isinstance(sp_axis_name, str) else 1
        # Static layout conditions are shared with the layout planner so the two cannot disagree.
        if (
            ep_carries_batch_inactive_reason(
                ep=ep_size,
                sp=sp_size,
                fsdp_is_ep_bound=bool(self.config.fsdp_is_ep_bound),
                sp_is_ep_bound=bool(self.config.sp_is_ep_bound),
                use_ring_of_experts=bool(self.config.use_ring_of_experts),
                use_expert_tensor_mode=bool(self.config.use_expert_tensor_mode),
            )
            is not None
        ):
            return False
        if self.n_routed_experts % ep_size != 0:
            logger.warn_once(
                f"moe_ep_carries_batch=True but n_routed_experts={self.n_routed_experts} is not divisible "
                f"by ep={ep_size}; falling back to the batch-replicated ep dispatch."
            )
            return False
        return True

    def _moe_batch_axis_names(
        self,
        expert_mesh: spx.SpxMesh,
        dp_axis_name: str,
        *,
        ep_carries_batch: bool | None = None,
    ) -> tuple[str, ...]:
        """Mesh axes carrying the token batch inside the fused-MoE ``shard_map``.

        On the folded 3-D expert mesh, :meth:`_build_active_expert_mesh` has
        already multiplied every non-expert-bound batch axis (fsdp, and sp when
        not ``sp_is_ep_bound``) into its dp axis, so naming dp alone shards the
        full batch group. On the 5-D SPMD stage mesh, dp and fsdp stay separate
        axes: a dp-only spec replicates the whole global batch into every fsdp
        shard, and the permuted dispatch buffer inside the shard_map then
        scales as ``B*S*k`` rows per device instead of ``B/(dp*fsdp)*S*k``
        (137 GB per core at B=512, S=8192, k=8, H=2048 - over the TPU int32
        allocation bound). Mirroring the folded path, fsdp joins the batch
        axes whenever it is a distinct axis of the active mesh that is not
        bound to expert parallelism. Sequence sharding over sp is handled
        separately on the sequence dimension by :meth:`_moe_seq_axis_name`
        (the batch is not generally divisible by sp).

        With ``moe_ep_carries_batch`` active the expert axis joins the batch
        axes as well (MaxText's "batch is sharded by ep" training layout), so
        each ep shard holds ``B/(dp*fsdp*ep)`` tokens and the dispatch
        all-to-all moves tokens to their expert-owning shard.

        Args:
            expert_mesh: Active expert mesh as returned by
                :meth:`_build_active_expert_mesh` (5-D stage mesh or folded
                3-D expert mesh).
            dp_axis_name: Resolved physical name of the data-parallel axis.
            ep_carries_batch: Explicit ep-carries-batch decision from the
                caller (which may include shape-dependent conditions such as
                batch divisibility). ``None`` recomputes the static gate via
                :meth:`_ep_carries_batch_active`.

        Returns:
            Tuple of physical mesh axis names to place on the batch dimension
            of the fused-MoE input/gate-logits/output partition specs.
        """
        from easydel.infra.sharding import active_dp_spmd_axis

        batch_axis_names: tuple[str, ...] = () if dp_axis_name == active_dp_spmd_axis() else (dp_axis_name,)
        if not self.config.fsdp_is_ep_bound:
            fsdp_axis_name = resolve_eformer_axis(FSDP, self.runtime_sharding_resolver)
            if (
                isinstance(fsdp_axis_name, str)
                and fsdp_axis_name != dp_axis_name
                and fsdp_axis_name in expert_mesh.jax_mesh.axis_names
            ):
                batch_axis_names += (fsdp_axis_name,)
        if ep_carries_batch is None:
            ep_carries_batch = self._ep_carries_batch_active(expert_mesh)
        if ep_carries_batch:
            ep_axis_name = resolve_eformer_axis(EP, self.runtime_sharding_resolver)
            if (
                isinstance(ep_axis_name, str)
                and ep_axis_name not in batch_axis_names
                and ep_axis_name in expert_mesh.jax_mesh.axis_names
            ):
                batch_axis_names += (ep_axis_name,)
        return batch_axis_names

    def _moe_seq_axis_name(
        self,
        expert_mesh: spx.SpxMesh,
        *,
        batch_axis_names: tuple[str, ...],
        expert_axis_name: str | tuple[str, ...],
        tensor_axis_name: str | None,
        seq_len: int,
    ) -> str | None:
        """Mesh axis carrying sequence sharding inside the fused-MoE ``shard_map``.

        When sequence parallelism is active on the stage mesh (``sp > 1``),
        ``sp_is_ep_bound`` is ``False``, and ``seq_len`` is divisible by ``sp``,
        placing ``sp`` on the sequence dimension of the ``shard_map`` input,
        gate-logits, and output specs avoids all-gathering the full sequence at
        MoE entry, shrinks per-shard dispatch/combine buffers by ``sp``, and
        avoids the matching backward all-reduce over ``sp``.

        Args:
            expert_mesh: Active expert mesh returned by
                :meth:`_build_active_expert_mesh`.
            batch_axis_names: Physical axes already placed on the batch dim.
            expert_axis_name: Physical expert axis name or compound tuple.
            tensor_axis_name: Physical tensor-parallel axis name (or ``None``).
            seq_len: Global sequence length of the MoE input.

        Returns:
            The physical sequence-parallel axis name to place on dim 1 of the
            ``shard_map`` specs, or ``None`` when the sequence stays replicated
            inside the ``shard_map``.
        """
        if self.config.sp_is_ep_bound or inference_mode_forces_decode():
            return None
        from easydel.infra.sharding import active_dp_spmd_axis

        sp_axis_name = resolve_eformer_axis(SP, self.runtime_sharding_resolver)
        if not isinstance(sp_axis_name, str) or sp_axis_name == active_dp_spmd_axis():
            return None
        if sp_axis_name not in expert_mesh.jax_mesh.axis_names:
            return None
        expert_names = expert_axis_name if isinstance(expert_axis_name, tuple) else (expert_axis_name,)
        if sp_axis_name in batch_axis_names or sp_axis_name in expert_names or sp_axis_name == tensor_axis_name:
            return None
        sp_size = int(expert_mesh.jax_mesh.shape.get(sp_axis_name, 1))
        if sp_size <= 1 or int(seq_len) % sp_size != 0:
            return None
        return sp_axis_name

    def _resolver_batch_axis_order(
        self,
        batch_axis_names: tuple[str, ...],
        shape: tuple[int, ...],
    ) -> tuple[str, ...]:
        """Reorder ``batch_axis_names`` to the runtime resolver's hidden-state batch order.

        The residual stream is pinned to ``HiddenStateSharding`` (batch over e.g. ``(fsdp, dp)``) while the fused
        MoE names its batch ``(dp, fsdp)``. Both give each device the same per-shard shape but a different global
        row (flattened index ``d * fsdp + f`` against ``f * dp + d``), so GSPMD inserts a whole-shard
        collective-permute at the block entry and exit. Naming the axes in the resolver's order makes the specs
        coincide; only which rows a device holds changes, never the per-row values.

        Args:
            batch_axis_names: Batch axes of the fused-MoE ``shard_map`` (after any divisibility trim).
            shape: Global shape ``[B, S, H]`` of the block input, passed to the resolver.

        Returns:
            The same names: those the resolver places first in its order, the rest appended in their old order.
        """
        try:
            spec = self.runtime_sharding_resolver.resolve(dynamic_axes=common_types.HiddenStateSharding, shape=shape)
        except Exception as err:
            logger.warn_once(f"moe_batch_axes_follow_resolver: resolver failed for {shape} ({err}); order unchanged.")
            return batch_axis_names
        entry = next(iter(spec), None)
        order = () if entry is None else ((entry,) if isinstance(entry, str) else tuple(entry))
        if self.config.fsdp_is_ep_bound:
            # Bound fsdp devices are named by the expert axis inside the dispatch.
            fsdp_name = resolve_eformer_axis(FSDP, self.runtime_sharding_resolver)
            ep_name = resolve_eformer_axis(EP, self.runtime_sharding_resolver)
            if ep_name in batch_axis_names and fsdp_name not in batch_axis_names:
                order = tuple(ep_name if name == fsdp_name else name for name in order)
        reordered = tuple(name for name in order if name in batch_axis_names)
        reordered += tuple(name for name in batch_axis_names if name not in reordered)
        if reordered != tuple(batch_axis_names):
            logger.info_once(f"fused MoE batch axes {tuple(batch_axis_names)} -> {reordered} (resolver order)")
        return reordered

    @staticmethod
    def _divisible_batch_axes(
        batch_axis_names: tuple[str, ...],
        expert_mesh: spx.SpxMesh,
        batch_size: int,
    ) -> tuple[str, ...]:
        """Longest prefix of ``batch_axis_names`` whose mesh-size product divides ``batch_size``.

        The fused-MoE ``shard_map`` requires the batch to divide the product of its batch axes. A one-request
        decode step or a small batch on an fsdp-dominant mesh does not, so the trailing axes that break
        divisibility are dropped and replicate the (small) batch instead: redundant compute, identical result.

        Args:
            batch_axis_names: Candidate batch axes in priority order (dp first).
            expert_mesh: Active expert mesh supplying the axis sizes.
            batch_size: Static global batch size of the block input.

        Returns:
            The kept axis names; empty means a fully replicated batch.
        """
        sizes = dict(expert_mesh.jax_mesh.shape)
        kept: tuple[str, ...] = ()
        product = 1
        for name in batch_axis_names:
            candidate = product * int(sizes.get(name, 1))
            if batch_size % candidate != 0:
                break
            kept += (name,)
            product = candidate
        if kept != tuple(batch_axis_names):
            logger.info_once(
                f"fused MoE: batch {batch_size} does not divide over {tuple(batch_axis_names)} "
                f"(sizes {[int(sizes.get(n, 1)) for n in batch_axis_names]}); placing it over {kept or 'no axis'}."
            )
        return kept

    def get_moe_spec(
        self,
        direction: tp.Literal["row", "column"],
        tensors_are_expert: bool,
        is_bias: bool = False,
        fsdp_shards_experts: bool = False,
        module_view: bool = False,
    ) -> PartitionSpec:
        """Generate the :class:`PartitionSpec` for an expert weight or bias tensor.

        Thin wrapper over :func:`get_moe_partition_spec` that fills in the
        module-bound configuration (resolver, FSDP/SP-bound flags).

        Args:
            direction: Weight matrix orientation:
                - "column": For column-wise sharding (wi/wu kernels)
                - "row": For row-wise sharding (wd kernel)
            tensors_are_expert: If True, uses expert tensor mode (experts on TP axis).
                If False, uses standard mode (experts on EP axis).
            is_bias: If True, generates spec for bias tensor (2D instead of 3D).
            fsdp_shards_experts: If True, add the FSDP axis to the expert-dim
                placement (matches ``moe_fsdp_shard_expert_weights`` at-rest
                sharding so the fused ``shard_map`` receives the fsdp-local
                expert slice instead of gathering at the boundary).
            module_view: If True, name the compound expert axis ``(ep, sp?, fsdp?)`` for bound sp/fsdp axes (the
                fused ``shard_map`` on the stage mesh with a compound expert axis).

        Returns:
            PartitionSpec appropriate for the tensor.

        Examples:
            Standard mode (tensors_are_expert=False):
                - Column weight: [expert, None, tp]  # wi/wu: [E, H, M]
                - Row weight: [expert, tp, None]     # wd: [E, M, H]
                - Bias: [expert, None]               # [E, dim]

            Expert tensor mode (tensors_are_expert=True):
                - Column weight: [tp, None, None]    # Experts on TP
                - Row weight: [tp, None, None]       # Experts on TP
                - Bias: [tp, None]                   # [E, dim]
                - With fsdp_shards_experts (fsdp not ep-bound), weights shard their
                  second (feature) dim over fsdp: [tp, fsdp, None]; biases stay
                  fsdp-replicated.
        """

        return get_moe_partition_spec(
            runtime_sharding_resolver=self.runtime_sharding_resolver,
            direction=direction,
            tensors_are_expert=tensors_are_expert,
            is_bias=is_bias,
            fsdp_is_ep_bound=self.config.fsdp_is_ep_bound,
            sp_is_ep_bound=self.config.sp_is_ep_bound,
            module_view=module_view,
            fsdp_shards_experts=fsdp_shards_experts,
        )

    def _get_sharding_status(self):
        """Resolve all parallelism axis names and their sizes for this MoE layer.

        Queries the runtime sharding resolver to translate the logical axes
        (DP/FSDP/EP/TP/SP) into physical mesh axis names, then reads the
        per-axis sizes from the active stage mesh. Handles both standard
        and expert-tensor parallelism modes:

        In standard mode:
            - Expert axis → EP (expert parallel)
            - Tensor axis → TP (tensor parallel)

        In expert-tensor mode (`use_expert_tensor_mode=True`):
            - Expert axis → TP (tensor parallel)
            - Tensor axis → EP (expert parallel)

        This axis swapping allows alternative sharding strategies for specific use cases.

        Returns:
            A tuple containing 10 elements:
                1. data_axis_name (str): Resolved data parallel axis name
                2. fsdp_axis_name (str): Resolved FSDP axis name
                3. expert_axis_name (str): Resolved expert parallel axis name
                4. tensor_axis_name (str): Resolved tensor parallel axis name
                5. sp_axis_name (str): Resolved sequence parallel axis name
                6. dp_size (int): Data parallel degree (number of devices)
                7. fsdp_size (int): FSDP degree
                8. ep_size (int): Expert parallel degree
                9. tp_size (int): Tensor parallel degree
                10. sp_size (int): Sequence parallel degree

        Note:
            Sizes default to 1 if the axis doesn't exist in the mesh.
        """
        mesh = self.mesh
        runtime_sharding_resolver = self.runtime_sharding_resolver.with_mesh(mesh)
        data_axis_name = resolve_eformer_axis(DP, runtime_sharding_resolver)

        if self.config.use_expert_tensor_mode:
            expert_axis_name = resolve_eformer_axis(TP, runtime_sharding_resolver)
            tensor_axis_name = resolve_eformer_axis(EP, runtime_sharding_resolver)
        else:
            expert_axis_name = resolve_eformer_axis(EP, runtime_sharding_resolver)
            tensor_axis_name = resolve_eformer_axis(TP, runtime_sharding_resolver)

        fsdp_axis_name = resolve_eformer_axis(FSDP, runtime_sharding_resolver)
        sp_axis_name = resolve_eformer_axis(SP, runtime_sharding_resolver)

        dp_size = mesh.shape.get(data_axis_name, 1) if mesh is not None else 1
        ep_size = mesh.shape.get(expert_axis_name, 1) if mesh is not None else 1
        tp_size = mesh.shape.get(tensor_axis_name, 1) if mesh is not None else 1
        fsdp_size = mesh.shape.get(fsdp_axis_name, 1) if mesh is not None else 1
        sp_size = mesh.shape.get(sp_axis_name, 1) if mesh is not None else 1

        return (
            data_axis_name,
            fsdp_axis_name,
            expert_axis_name,
            tensor_axis_name,
            sp_axis_name,
            dp_size,
            fsdp_size,
            ep_size,
            tp_size,
            sp_size,
        )

    def _validate_fused_moe_layout(
        self,
        *,
        global_tokens: int,
        expert_params_bytes: int,
        chunk_size: int | None,
        ep_carries_batch: bool = False,
    ) -> None:
        """Log the fused-MoE layout estimate and hard-fail impossible layouts.

        Runs at trace time from :meth:`_sparse_moe_call` with static shapes
        only. The underlying :func:`validate_moe_layout` memoizes on the full
        layout tuple, so a model with many identical MoE layers computes and
        logs the estimate once per distinct configuration (not per layer or
        per step). Raises when the permuted dispatch buffer exceeds the TPU
        int32 single-allocation bound - a config that can never compile.

        Args:
            global_tokens: Stage-global token count ``B * S`` seen by this
                MoE layer (pre-shard_map shapes are global).
            expert_params_bytes: Total bytes of this layer's expert
                parameters (kernels + biases) at their storage dtype.
            chunk_size: Active ``moe_chunk_size`` (``None`` when chunking is
                disabled).
            ep_carries_batch: Whether the ep-carries-batch dispatch is active
                for this invocation (batch sharded over ep, worst-case a2a
                receive buffer accounted instead of the replicated dispatch
                buffer).

        Raises:
            ValueError: Propagated from :func:`validate_moe_layout` when the
                dispatch buffer exceeds the int32 single-allocation bound.
        """
        if self.config.use_expert_tensor_mode:
            return
        from easydel.infra.sharding import active_dp_spmd_axis

        try:
            (_, _, _, _, _, dp_size, fsdp_size, ep_size, tp_size, sp_size) = self._get_sharding_status()
        except Exception:  # pragma: no cover - mesh/resolver unavailable (e.g. abstract stage)
            return
        total_devices = int(dp_size) * int(fsdp_size) * int(ep_size) * int(tp_size) * int(sp_size)
        if total_devices <= 0:
            return
        if active_dp_spmd_axis() is not None:
            global_tokens = int(global_tokens) * int(dp_size)
        ep_cap_factor = (
            getattr(self.config, "moe_ep_capacity_factor", 1.5)
            if (jax.default_backend() in ("gpu", "cuda") and ep_size > 1 and not is_inference_mode())
            else None
        )
        validate_moe_layout(
            {"dp": dp_size, "fsdp": fsdp_size, "ep": ep_size, "tp": tp_size, "sp": sp_size},
            tokens_per_device=-(-int(global_tokens) // total_devices),
            num_experts_per_tok=self.num_experts_per_tok,
            hidden_size=self.hidden_size,
            num_experts=self.n_routed_experts,
            expert_params_bytes=expert_params_bytes,
            dtype_bytes=jnp.dtype(self.dtype).itemsize,
            fsdp_is_ep_bound=bool(self.config.fsdp_is_ep_bound),
            use_ring_of_experts=bool(self.config.use_ring_of_experts),
            chunk_size=chunk_size,
            fsdp_shard_expert_weights=bool(getattr(self.config, "moe_fsdp_shard_expert_weights", False)),
            ep_carries_batch=bool(ep_carries_batch),
            sp_is_ep_bound=bool(self.config.sp_is_ep_bound),
            ep_capacity_factor=ep_cap_factor,
        )

    def _replicate_and_sort_tokens(
        self,
        inputs_flat: jax.Array,
        selected_experts: jax.Array,
        use_custom_sort_vjp: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Replicate each token k times and sort the replicas by assigned expert id.

        This function prepares tokens for expert computation by:
        1. Replicating each token k times (once per selected expert)
        2. Sorting all replicated tokens so tokens for the same expert are contiguous
        3. Computing group sizes (how many tokens per expert)
        4. Creating sorted expert ID array aligned with sorted tokens

        The sorted layout enables efficient grouped/ragged matrix multiplication where
        each expert processes its assigned tokens as a contiguous batch.

        Args:
            inputs_flat: Flattened token representations. Shape: (num_tokens, hidden_dim).
            selected_experts: Expert assignments per token. Shape: (num_tokens, k)
                where k = `num_experts_per_tok`.
            use_custom_sort_vjp: Whether to use custom VJP for memory-efficient sorting.
                Defaults to True.

        Returns:
            A tuple containing:
                - sorted_inputs: Token representations sorted by expert. Shape: (num_tokens*k, hidden_dim).
                - sorted_by_expert: Sorting indices for the permutation. Shape: (num_tokens*k,).
                - group_sizes: Number of tokens assigned to each expert. Shape: (n_routed_experts,).
                - sorted_experts: Expert IDs aligned with sorted_inputs. Shape: (num_tokens*k,).

        Example:
            >>> # 2 tokens, 2 experts per token, 4 total experts
            >>> inputs = jnp.ones((2, 128))
            >>> selected = jnp.array([[0, 2], [1, 3]])  # token 0→experts 0,2; token 1→experts 1,3
            >>> sorted_inputs, indices, sizes, expert_ids = _replicate_and_sort_tokens(inputs, selected)
            >>> # sorted_inputs: tokens grouped as [token0_e0, token1_e1, token0_e2, token1_e3]
            >>> # sizes: [1, 1, 1, 1] - one token per expert
        """
        k = selected_experts.shape[-1]
        flat_idx = selected_experts.reshape(-1)
        route_sorted = _try_gpu_moe_route_sort(flat_idx, self.n_routed_experts)
        if route_sorted is not None:
            sorted_by_expert, inv_by_expert, group_sizes = route_sorted
        else:
            sorted_by_expert = jnp.argsort(flat_idx)
            inv_by_expert = None
            group_sizes = jnp.bincount(flat_idx, length=self.n_routed_experts)
        replicated = jnp.repeat(inputs_flat, k, axis=0)
        sorted_inputs = sort_activations(
            replicated,
            sorted_by_expert,
            use_custom_sort_vjp,
            inverse_indices=inv_by_expert,
        )
        sorted_experts = jnp.repeat(
            jnp.arange(self.n_routed_experts),
            repeats=group_sizes,
            total_repeat_length=flat_idx.shape[0],
        )
        return sorted_inputs, sorted_by_expert, group_sizes, sorted_experts

    @staticmethod
    def _expert_assignment_positions(
        flat_experts: jax.Array,
        num_experts: int,
        valid_routes: jax.Array | None = None,
    ) -> jax.Array:
        """Compute 1-based per-expert assignment ranks in slot order using ``O(M)`` memory.

        Replaces ``one_hot(experts, num_experts) + cumsum`` (which allocates an
        ``O(M * num_experts)`` tensor) with a stable ``argsort`` by expert ID
        followed by a segmented prefix-max run-start scan.

        Args:
            flat_experts: 1-D integer array of shape ``(M,)`` with values in
                ``[0, num_experts)``.
            num_experts: Total number of routed experts.
            valid_routes: Optional 1-D boolean mask of shape ``(M,)``. Invalid
                slots are sent to a sentinel bucket so they never consume real
                expert capacity, and receive position ``0``.

        Returns:
            1-D ``int32`` array of shape ``(M,)`` holding each slot's 1-based
            occurrence rank within its expert (or ``0`` where ``valid_routes``
            is ``False``).
        """
        num_routes = int(flat_experts.shape[0])
        if num_routes == 0:
            return jnp.zeros((0,), dtype=jnp.int32)
        if valid_routes is not None:
            sentinel = jnp.asarray(num_experts, dtype=flat_experts.dtype)
            sort_keys = jnp.where(valid_routes, flat_experts, sentinel)
        else:
            sort_keys = flat_experts
        order = jnp.argsort(sort_keys, stable=True)
        sorted_keys = sort_keys[order]
        idx = jnp.arange(num_routes, dtype=jnp.int32)
        is_run_start = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1]])
        run_starts = jax.lax.associative_scan(jnp.maximum, jnp.where(is_run_start, idx, 0))
        sorted_positions = (idx - run_starts) + 1
        positions = jnp.zeros((num_routes,), dtype=jnp.int32).at[order].set(sorted_positions)
        if valid_routes is not None:
            positions = jnp.where(valid_routes, positions, 0)
        return positions

    def _apply_capacity_mask(
        self,
        selected_experts: jax.Array,
        weights: jax.Array,
        capacity_factor: float,
    ) -> jax.Array:
        """Zero out per-token weights for experts that have exceeded their capacity.

        This method limits the number of tokens each expert can process by zeroing out
        weights for tokens that exceed the expert's capacity. This helps prevent expert
        overload and improves load balancing during training.

        The capacity is computed as:
            capacity = max(ceil(tokens_per_batch / n_experts) * capacity_factor, capacity_factor)

        Tokens are processed in order, and once an expert reaches capacity, subsequent
        token assignments to that expert receive zero weight.

        Args:
            selected_experts: Expert assignments per token. Shape: (B, S, k) where
                B=batch_size, S=seq_len, k=num_experts_per_tok.
            weights: Expert weights per token. Shape: (B, S, k).
            capacity_factor: Multiplier for base capacity. Values > 1.0 allow more tokens,
                values < 1.0 enforce stricter limits. Typically in range [1.0, 2.0].

        Returns:
            Modified weights with overflow tokens masked to zero. Shape: (B, S, k).
            Tokens within capacity retain their original weights; overflow tokens get 0.

        Example:
            >>> # 2 batches, 4 tokens per batch, 2 experts per token, 4 total experts
            >>> experts = jnp.array([[[0, 1], [0, 2], [1, 3], [2, 3]],  # batch 0
            ...                      [[0, 1], [1, 2], [2, 3], [3, 0]]])  # batch 1
            >>> weights = jnp.ones((2, 4, 2))
            >>> masked_weights = _apply_capacity_mask(experts, weights, capacity_factor=1.5)
            >>> # Some tokens will have zero weight if they exceed expert capacity
        """
        B, S, k = selected_experts.shape
        tokens_per_batch = S * k
        if B == 0 or tokens_per_batch == 0:
            return weights
        cap = int(max(math.ceil(tokens_per_batch / self.n_routed_experts) * capacity_factor, capacity_factor))
        positions = jax.vmap(
            lambda batch_experts: BaseMoeModule._expert_assignment_positions(batch_experts, self.n_routed_experts)
        )(selected_experts.reshape(B, tokens_per_batch))
        keep_for_slot = (positions <= cap).reshape(B, S, k)
        return weights * keep_for_slot.astype(weights.dtype)

    def _compute_load_balancing_loss(
        self,
        router_probs: jax.Array,
        expert_loads: jax.Array,
        strategy: MoeLoadBalancingStrategy | None = None,
    ) -> Array | float | None:
        """Compute the load balancing auxiliary loss for even expert utilization.

        This method calculates an auxiliary loss term that encourages the router to
        distribute tokens evenly across all experts, preventing expert collapse where
        a few experts receive most tokens while others are underutilized.

        The loss formulation depends on the chosen strategy:

        **STANDARD:**
            loss = lbl_coef * sum(f_i * p_i)
            where f_i = (expert_loads[i] * n_experts) / k is the normalized fraction
            of tokens to expert i, and p_i = mean(router_probs[:, i]) is the mean
            routing probability to expert i across all tokens.

        **SWITCH_TRANSFORMER:**
            loss = lbl_coef * n_experts * sum(f_i * p_i)
            where f_i = expert_loads[i] / n_tokens and p_i = mean(router_probs[:, i]).
            This matches the formulation from the Switch Transformer paper.

        **EXPERT_CHOICE:**
            loss = lbl_coef * variance(expert_loads)
            Penalizes variance in expert loads, encouraging uniform distribution.

        Args:
            router_probs: Router output probabilities for all tokens and experts.
                Shape: (num_tokens, num_experts). These are the softmax-normalized
                routing probabilities.
            expert_loads: Count of tokens assigned to each expert.
                Shape: (num_experts,). Computed via bincount of selected experts.
            strategy: Load balancing strategy to use. If None, uses
                self.load_balancing_strategy.

        Returns:
            The computed load balancing loss as a scalar float, or None if:
                - strategy is MoeLoadBalancingStrategy.NONE
                - self.lbl_coef is None (load balancing disabled)

        Raises:
            ValueError: If an unknown load balancing strategy is provided.

        Example:
            >>> # Compute loss during forward pass
            >>> expert_loads = jnp.bincount(selected_experts.flatten(), length=n_experts)
            >>> lb_loss = self._compute_load_balancing_loss(router_probs, expert_loads)
            >>> if lb_loss is not None:
            ...     total_loss = main_loss + lb_loss
        """
        strategy = strategy or self.load_balancing_strategy

        if strategy == MoeLoadBalancingStrategy.NONE or self.lbl_coef is None:
            return None

        if strategy == MoeLoadBalancingStrategy.STANDARD:
            f = expert_loads * self.n_routed_experts / self.num_experts_per_tok
            p = jnp.mean(router_probs, axis=0)
            return self.lbl_coef * jnp.sum(f * p)

        elif strategy == MoeLoadBalancingStrategy.SWITCH_TRANSFORMER:
            num_tokens = router_probs.shape[0]
            expert_fraction = expert_loads / num_tokens
            router_fraction = jnp.mean(router_probs, axis=0)
            return self.lbl_coef * self.n_routed_experts * jnp.sum(expert_fraction * router_fraction)

        elif strategy == MoeLoadBalancingStrategy.EMPTY_CHOICE:
            return self.lbl_coef * jnp.var(expert_loads)

        else:
            raise ValueError(f"Unknown load balancing strategy: {strategy}")

    def _compute_router_z_loss(self, router_logits: Float[Array, "batch_seq num_experts"]) -> Array | float | None:
        """Compute router z-loss to encourage numerical stability.

        The router z-loss penalizes large router logit magnitudes, which helps prevent
        router saturation and numerical instability. Large logits cause the softmax to
        produce near-one-hot distributions, reducing exploration and making training
        unstable.

        The loss is computed as:
            z_loss = rzl_coef * mean(logsumexp(logits)^2)

        The logsumexp term measures the "size" of the logits - if all logits are large,
        logsumexp will be large. Squaring and averaging creates a penalty that
        encourages the router to keep logits in a reasonable range.

        Args:
            router_logits: Pre-softmax router output logits for all tokens.
                Shape: (batch_size * seq_len, num_experts).

        Returns:
            The computed z-loss as a scalar float, or None if self.rzl_coef is None
            (z-loss disabled).

        Note:
            This loss was introduced in the ST-MoE paper and is commonly used
            alongside load balancing loss for stable MoE training.

        Example:
            >>> # During forward pass
            >>> router_logits = gate_layer(hidden_states_flat)
            >>> z_loss = self._compute_router_z_loss(router_logits)
            >>> if z_loss is not None:
            ...     aux_loss += z_loss
        """
        if self.rzl_coef is None:
            return None

        log_z = jax.nn.logsumexp(router_logits.astype(jnp.float32), axis=-1)
        return self.rzl_coef * jnp.mean(log_z**2)

    def _compute_metrics(
        self,
        router_logits: jax.Array,
        router_probs: jax.Array,
        selected_experts: jax.Array,
        selected_weights: jax.Array,
        expert_loads: jax.Array,
    ) -> MoeMetrics:
        """Compute and aggregate all MoE-related metrics and auxiliary losses.

        This method calculates various metrics useful for monitoring MoE training
        health, including load balancing loss, router z-loss, expert utilization,
        and routing entropy. These metrics help diagnose issues like expert collapse,
        router saturation, and load imbalance.

        Computed metrics include:
            - **load_balancing_loss**: Auxiliary loss encouraging even expert usage
            - **router_z_loss**: Auxiliary loss preventing large router logits
            - **expert_utilization**: Fraction of experts receiving at least one token
            - **routing_entropy**: Average entropy of routing distributions

        Args:
            router_logits: Pre-softmax router output logits.
                Shape: (batch_size * seq_len, num_experts).
            router_probs: Post-softmax routing probabilities.
                Shape: (batch_size * seq_len, num_experts).
            selected_experts: Expert indices selected for each token.
                Shape: (batch_size * seq_len, num_experts_per_tok).
            selected_weights: Weights for selected experts.
                Shape: (batch_size * seq_len, num_experts_per_tok).
            expert_loads: Number of tokens assigned to each expert.
                Shape: (num_experts,).

        Returns:
            MoeMetrics dataclass containing:
                - expert_loads: Input expert_loads array
                - router_probs: Input router_probs array
                - selected_experts: Input selected_experts array
                - selected_weights: Input selected_weights array
                - load_balancing_loss: Computed LB loss or None
                - router_z_loss: Computed z-loss or None
                - expert_utilization: Fraction of utilized experts (0 to 1)
                - routing_entropy: Mean entropy of routing distributions

        Example:
            >>> metrics = self._compute_metrics(
            ...     router_logits, router_probs, selected_experts, weights, loads
            ... )
            >>> print(f"Expert utilization: {metrics.expert_utilization:.2%}")
            >>> print(f"Routing entropy: {metrics.routing_entropy:.3f}")
            >>> if metrics.load_balancing_loss:
            ...     aux_loss = metrics.load_balancing_loss + (metrics.router_z_loss or 0)
        """
        metrics = MoeMetrics(
            expert_loads=expert_loads,
            router_probs=router_probs,
            selected_experts=selected_experts,
            selected_weights=selected_weights,
        )
        metrics.load_balancing_loss = self._compute_load_balancing_loss(router_probs, expert_loads)
        metrics.router_z_loss = self._compute_router_z_loss(router_logits)
        metrics.expert_utilization = jnp.mean(expert_loads > 0)
        metrics.routing_entropy = jnp.mean(-jnp.sum(router_probs * jnp.log(router_probs + 1e-8), axis=-1))
        return metrics

    def _validate_routing_inputs(
        self, hidden_states: Float[Array, "batch seq hidden_dim"], router_logits: Float[Array, "batch_seq num_experts"]
    ) -> None:
        """Validate input tensor shapes for routing operations.

        Performs shape validation to ensure inputs are compatible with the MoE
        configuration. This helps catch configuration errors early and provides
        clear error messages.

        Checks performed:
            1. Hidden dimension matches config.hidden_size
            2. Router logits expert dimension matches config.n_routed_experts
            3. Router logits batch dimension matches flattened input batch

        Args:
            hidden_states: Input hidden states from transformer layer.
                Shape: (batch_size, seq_len, hidden_dim).
            router_logits: Router output logits for expert selection.
                Shape: (batch_size * seq_len, num_experts).

        Raises:
            ValueError: If any shape validation fails, with a descriptive message
                indicating the mismatch.

        Example:
            >>> # This will raise ValueError if shapes don't match
            >>> self._validate_routing_inputs(hidden_states, router_logits)
        """
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Input hidden dimension {hidden_states.shape[-1]} doesn't "
                f"match config hidden dimension {self.hidden_size}"
            )

        if router_logits.shape[-1] != self.n_routed_experts:
            raise ValueError(
                f"Router logits expert dimension {router_logits.shape[-1]} doesn't match "
                f"config expert count {self.n_routed_experts}"
            )

        if router_logits.shape[0] != hidden_states.shape[0] * hidden_states.shape[1]:
            raise ValueError(
                f"Router logits batch dimension {router_logits.shape[0]} doesn't match "
                f"flattened input batch dimension {hidden_states.shape[0] * hidden_states.shape[1]}"
            )

    def _apply_capacity_constraint(
        self,
        selected_experts: jax.Array,
        selected_weights: jax.Array,
        capacity_factor: float | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Apply soft capacity constraint to limit tokens per expert.

        This method implements a soft capacity constraint by adjusting expert
        weights based on how much each expert is over capacity. Unlike hard
        capacity constraints (which drop tokens), this approach reduces weights
        proportionally to the over-capacity ratio.

        The algorithm:
            1. Compute maximum capacity: cap = capacity_factor * n_tokens / n_experts
            2. Count tokens assigned to each expert
            3. Compute over-capacity ratio: max(count / cap, 1.0)
            4. Scale weights by 1 / over_capacity_ratio
            5. Re-normalize weights to sum to 1 per token

        Args:
            selected_experts: Expert indices for each token.
                Shape: (batch_size * seq_len, num_experts_per_tok).
            selected_weights: Weights for selected experts.
                Shape: (batch_size * seq_len, num_experts_per_tok).
            capacity_factor: Multiplier for base capacity. Base capacity is
                n_tokens / n_experts (perfect balance). Values > 1.0 allow
                experts to receive more tokens than perfect balance.
                Defaults to 1.0 if None.

        Returns:
            Tuple of (selected_experts, constrained_weights) where:
                - selected_experts: Unchanged expert indices
                - constrained_weights: Adjusted weights with over-capacity
                  experts receiving reduced contribution. Normalized to sum
                  to 1 per token.

        Note:
            This is a "soft" constraint - no tokens are dropped, but over-used
            experts have their contributions reduced. This maintains gradient
            flow while encouraging load balance.

        Example:
            >>> # Apply capacity constraint with 1.5x buffer
            >>> experts, weights = self._apply_capacity_constraint(
            ...     selected_experts, selected_weights, capacity_factor=1.5
            ... )
        """
        if capacity_factor is None:
            capacity_factor = 1.0
        num_tokens = selected_experts.shape[0]
        # Clamp to >= 1: with fewer tokens than experts the raw ratio floors to
        # 0 and the division below produces inf/nan adjustments (all-zero output).
        max_capacity = max(int(capacity_factor * num_tokens / self.n_routed_experts), 1)
        expert_counts = jnp.bincount(selected_experts.flatten(), length=self.n_routed_experts)
        over_capacity_ratio = jnp.maximum(expert_counts / max_capacity, 1.0)
        weight_adjustments = 1.0 / over_capacity_ratio[selected_experts]
        constrained_weights = selected_weights * weight_adjustments
        weight_sum = jnp.sum(constrained_weights, axis=-1, keepdims=True)
        constrained_weights = jnp.where(weight_sum > 0, constrained_weights / weight_sum, constrained_weights)
        return selected_experts, constrained_weights

    @staticmethod
    def _validate_expert_kernels(
        *,
        wi_kernel: tp.Any,
        wu_kernel: tp.Any,
        gate_up_kernel: tp.Any,
        wu_bias: tp.Any,
        gate_up_bias: tp.Any,
        gated: bool,
    ) -> None:
        """Check that the expert kernels match the requested FFN form.

        Ungated experts must be requested explicitly (``gated=False``) so a gated
        model that accidentally passes ``wu_kernel=None`` fails loudly instead of
        silently dropping its up projection.

        Args:
            wi_kernel: Gate (or sole up, when ungated) projection kernel.
            wu_kernel: Up projection kernel; must be ``None`` when ungated.
            gate_up_kernel: Fused gate/up kernel; gated experts only.
            wu_bias: Up projection bias; must be ``None`` when ungated.
            gate_up_bias: Fused gate/up bias; gated experts only.
            gated: Whether the experts are gated (``act(x @ wi) * (x @ wu)``).

        Raises:
            ValueError: If the kernels do not describe the requested FFN form.
        """
        if gated:
            if gate_up_kernel is None and (wi_kernel is None or wu_kernel is None):
                raise ValueError(
                    "Gated MoE requires either gate_up_kernel or both wi_kernel and wu_kernel "
                    "(pass gated=False for ungated experts with a single up projection)."
                )
            return
        if gate_up_kernel is not None or gate_up_bias is not None:
            raise ValueError("Ungated MoE (gated=False) cannot take a fused gate_up_kernel/gate_up_bias.")
        if wi_kernel is None:
            raise ValueError("Ungated MoE (gated=False) requires wi_kernel (the expert up projection).")
        if wu_kernel is not None or wu_bias is not None:
            raise ValueError("Ungated MoE (gated=False) requires wu_kernel=None and wu_bias=None.")

    def _sparse_moe_call(
        self,
        hidden_state: jax.Array,  # [B, S, H]
        gate_layer: spx.Module,  # [H, E]
        wi_kernel: jax.Array | None,  # [E, H, M]
        wu_kernel: jax.Array | None,  # [E, H, M]
        wd_kernel: jax.Array | None = None,  # [E, M, H]
        wi_bias: jax.Array | None = None,  # [E, H]
        wu_bias: jax.Array | None = None,  # [E, H]
        wd_bias: jax.Array | None = None,  # [E, M]
        gate_up_kernel: jax.Array | None = None,  # [E, H, 2M]
        gate_up_bias: jax.Array | None = None,  # [E, 2M]
        ffn_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
        gate_hidden_state: jax.Array | None = None,  # [B, S, H]
        hooks: MoeFusedHooks | None = None,
        *,
        act_fn: Callable[[jax.Array], jax.Array],
        layer_idx: int | None = None,
        gated: bool = True,
        shared_expert: spx.Module | Callable[[jax.Array], jax.Array] | None = None,
        expert_layer: spx.Module | None = None,
        post_write_gate: jax.Array | None = None,
        post_expert_norm_weight: jax.Array | None = None,
        post_expert_norm_eps: float = 1e-6,
        per_expert_scale: jax.Array | None = None,
    ):
        """Fused MoE path using grouped matmul and shard_map.

        This is the core fused MoE implementation that routes tokens to experts,
        permutes them to an expert-grouped layout, applies expert FFNs via grouped
        matmul kernels, and unpermutes/combines outputs. It supports both
        ring-of-experts and all-to-all expert-parallel communication depending on
        configuration and mesh sizes.

        **Architecture Overview:**
            1. **Routing**: Compute router logits via gate_layer and apply softmax
            2. **Permutation**: Sort tokens by expert assignment for grouped computation
            3. **Expert Computation**: Apply grouped matmul for W_i, W_u, activation, W_d
            4. **Communication** (if EP > 1):
               - Ring-of-Experts: EP-replicated tokens with local expert subsets
                 and an expert-axis sum of partial outputs
               - All-to-All: Ragged all-to-all for token redistribution
            5. **Unpermutation**: Restore token order and combine expert outputs
            6. **Resharding**: Convert from 3D expert mesh back to 5D model mesh

        **Hook Integration:**
            This method reads hooks from `self.moe_hooks` (automatically configured
            by `moe_call()` based on routing strategy). The following hooks
            are used at specific points:

            - `select_hook`: Refines expert selection weights. For TOP_K routing,
              this defaults to weight normalization (softmax). Called during permutation.
            - `refine_weights_hook`: Refines weights before W_i and W_u projections.
            - `refine_inputs_hook`: Refines token representations before expert-parallel
              all-to-all communication in distributed settings.

            Other hooks in `MoeFusedHooks` are not used in this path but could be
            added in future extensions.

        Args:
            hidden_state: Input tensor. Shape: [B, S, H].
            gate_layer: Router module mapping H -> E (produces logits).
            wi_kernel: Expert W_i kernel. Shape: [E, H, M].
            wu_kernel: Expert W_u kernel. Shape: [E, H, M].
            wd_kernel: Expert W_d kernel. Shape: [E, M, H].
            wi_bias: Optional bias for W_i. Shape: [E, H].
            wu_bias: Optional bias for W_u. Shape: [E, H].
            wd_bias: Optional bias for W_d. Shape: [E, M].
            ffn_activation: Optional custom activation combining (w0, w1) -> output.
                For ungated experts it is called as ``ffn_activation(w0, None)``.
            act_fn: Activation used when `ffn_activation` is not provided.
            gated: ``False`` selects ungated experts (``wu_kernel=None``):
                ``out = wd(act(x @ wi))``. See :meth:`moe_call`.
            shared_expert: Optional shared expert (see :meth:`moe_call`). It is folded into the inference-mode
                deferred dispatch when that dispatch runs, the input is already in ``self.dtype`` and
                ``_shared_expert_fold_spec`` accepts the module; otherwise it is left to the caller.
            expert_layer: The routed expert module; read only for its declared combine under
                ``moe_decode_fused_segment_kernel``.
            post_expert_norm_weight: Optional per-expert RMSNorm scale table ``[E, H]``
                applied to each routed expert's output before top-k weighted combination.
            post_expert_norm_eps: Epsilon for ``post_expert_norm_weight``. Defaults to ``1e-6``.

        Returns:
            Tuple `(output, router_logits, shared_folded)` where:
            - output: MoE layer output. Shape: [B, S, H]. Includes the shared expert when ``shared_folded``.
            - router_logits: Pre-softmax router logits for auxiliary losses. Shape: [B*S, E].
            - shared_folded: Whether ``shared_expert`` ran inside the dispatch (the caller adds it otherwise).

        Raises:
            ValueError: If the expert kernels do not match ``gated`` (see
                :meth:`_validate_expert_kernels`), if ``use_expert_tensor_mode`` is set
                while the physical ``ep`` axis (with any fsdp / sp axis folded into it by
                ``fsdp_is_ep_bound`` / ``sp_is_ep_bound``) is larger than 1, or if
                ``use_ring_of_experts`` is set with an expert count that the
                expert-parallel size does not divide.

        Note:
            ``use_expert_tensor_mode`` shards the experts over the physical
            ``tp`` axis (each tp rank owns ``n_routed_experts / tp`` whole
            experts), and the physical ``ep`` axis takes the role of the
            in-expert tensor split. That split must be 1: use ``ep=1`` and set
            ``fsdp_is_ep_bound=False`` / ``sp_is_ep_bound=False`` on meshes
            with fsdp or sp larger than 1.

        Example:
            >>> # Setup MoE layer with 8 experts, top-2 routing
            >>> config.n_routed_experts = 8
            >>> config.num_experts_per_tok = 2
            >>> config.use_ring_of_experts = False  # Use all-to-all
            >>>
            >>> # Initialize expert kernels
            >>> wi_kernel = jax.random.normal(key, (8, 768, 3072))  # gate/up
            >>> wu_kernel = jax.random.normal(key, (8, 768, 3072))  # up
            >>> wd_kernel = jax.random.normal(key, (8, 3072, 768))  # down
            >>>
            >>> # Call fused MoE
            >>> hidden_states = jnp.ones((2, 512, 768))  # (batch, seq, hidden)
            >>> output, logits, _shared_folded = moe_layer._sparse_moe_call(
            ...     hidden_state=hidden_states,
            ...     gate_layer=gate,
            ...     wi_kernel=wi_kernel,
            ...     wu_kernel=wu_kernel,
            ...     wd_kernel=wd_kernel,
            ...     act_fn=jax.nn.silu,
            ... )
            >>> # output.shape = (2, 512, 768)
            >>> # logits.shape = (1024, 8)  # batch*seq, n_experts
        """

        self._validate_expert_kernels(
            wi_kernel=wi_kernel,
            wu_kernel=wu_kernel,
            gate_up_kernel=gate_up_kernel,
            wu_bias=wu_bias,
            gate_up_bias=gate_up_bias,
            gated=gated,
        )
        # Resolve routing-strategy defaults (e.g. TOP_K weight renormalization) the same
        # way the dense/standard paths do - the fused default path previously read the raw
        # self.moe_hooks and silently skipped the default refine/select hook, so TOP_K MoE
        # models relying on the framework default (Mixtral/Arctic, norm_topk_prob Qwen) were
        # not renormalizing top-k weights. _configure_hooks_for_routing_strategy returns
        # self.moe_hooks unchanged when the model set its own hooks, so this is a no-op there.
        hooks = self._configure_hooks_for_routing_strategy() if hooks is None else hooks
        select_hook = hooks.select_hook if hooks else None
        refine_weights_hook = hooks.refine_weights_hook if hooks else None
        refine_inputs_hook = hooks.refine_inputs_hook if hooks else None
        scale_replicated_inputs = hooks.scale_replicated_inputs if hooks else None
        output_weights_hook = hooks.output_weights_hook if hooks else None
        _BS, _SQLN, HD = hidden_state.shape

        # Capture per-projection precision before entering shard_map. Its
        # array arguments retain the legacy two-tensor tuple/spec structure.
        # Do not infer this from a global config: projections may differ.
        def _unpack_precision(kernel):
            if isinstance(kernel, tuple):
                return (
                    tuple(kernel),
                    getattr(kernel, "activation_bits", None),
                    getattr(kernel, "grouped_platform", None),
                )
            return kernel, None, None

        wi_kernel, wi_activation_bits, wi_grouped_platform = _unpack_precision(wi_kernel)
        wu_kernel, wu_activation_bits, wu_grouped_platform = _unpack_precision(wu_kernel)
        wd_kernel, wd_activation_bits, wd_grouped_platform = _unpack_precision(wd_kernel)
        gate_up_kernel, gate_up_activation_bits, gate_up_grouped_platform = _unpack_precision(gate_up_kernel)
        prequantize_dispatch_rows = _prefill_prequantize_dispatch_rows(
            [(gate_up_kernel, gate_up_activation_bits)]
            if gate_up_kernel is not None
            else [(k, b) for k, b in ((wi_kernel, wi_activation_bits), (wu_kernel, wu_activation_bits)) if k is not None]
        )

        # The folded shared expert reads the dispatch's input, so it folds only when this cast changes nothing.
        input_in_module_dtype = jnp.dtype(hidden_state.dtype) == jnp.dtype(self.dtype)
        hidden_state = hidden_state.astype(self.dtype)
        gate_hidden_state = hidden_state if gate_hidden_state is None else gate_hidden_state.astype(self.dtype)
        if hooks is not None and hooks.before_gate is not None:
            gate_hidden_state = hooks.before_gate(gate_hidden_state)

        # Run standard linear/TopK routers on 3D ``[B, S, H]`` when available so
        # sequence-sharded activations stay sharded across ``sp`` without an
        # all-gather before flattening, while preserving the 2D ``[B*S, H]``
        # contract for custom closure gates and 2D router hooks.
        from easydel.layers.linears import ParallelLinear

        from ._routing import TopKRouter

        prein_gate_logits_3d: jax.Array | None = None
        if (
            gate_hidden_state.ndim == 3
            and isinstance(gate_layer, TopKRouter)
            and type(gate_layer).forward is TopKRouter.forward
        ):
            prein_gate_logits_3d = gate_layer(gate_hidden_state, flatten=False)
        elif gate_hidden_state.ndim == 3 and isinstance(gate_layer, ParallelLinear):
            prein_gate_logits_3d = gate_layer(gate_hidden_state)
        else:
            # Flatten by the gate input's OWN width: `gate_hidden_state` exists so the
            # router can score a different tensor than the experts consume (LatentMoE
            # routes on full-width hidden while experts run in a narrower latent), and
            # reusing the expert width `HD` here would reshape it wrongly.
            prein_gate_logits = gate_layer(gate_hidden_state.reshape(-1, gate_hidden_state.shape[-1]))

        has_custom_logit_hooks = hooks is not None and (
            hooks.after_gate is not None or hooks.normalize_gate_logits is not None or hooks.before_topk is not None
        )
        raw_logits_for_fused = prein_gate_logits_3d if prein_gate_logits_3d is not None else prein_gate_logits
        fused_softmax_select_hook = _resolve_gpu_fused_softmax_topk(
            raw_logits_for_fused,
            n_routed_experts=self.n_routed_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            hooks=hooks,
            select_hook=select_hook,
            refine_weights_hook=refine_weights_hook,
        )
        if fused_softmax_select_hook is not None:
            gate_logits = raw_logits_for_fused
            if prein_gate_logits_3d is not None:
                prein_gate_logits = prein_gate_logits_3d.reshape(-1, prein_gate_logits_3d.shape[-1])
            select_hook = fused_softmax_select_hook
            refine_weights_hook = None
        elif prein_gate_logits_3d is not None and not inference_mode_forces_decode() and not has_custom_logit_hooks:
            gate_logits = jax.nn.softmax(prein_gate_logits_3d.astype("f4"), axis=-1).astype(prein_gate_logits_3d.dtype)
            prein_gate_logits = prein_gate_logits_3d.reshape(-1, prein_gate_logits_3d.shape[-1])
        else:
            if prein_gate_logits_3d is not None:
                prein_gate_logits = prein_gate_logits_3d.reshape(-1, prein_gate_logits_3d.shape[-1])
            if inference_mode_forces_decode():
                # Decode-replicated scope: materialize the tiny [tokens, E] router
                # logits with replicated feature dim (preserving batch sharding) so
                # softmax/top-k run locally without unnecessary DP/FSDP all-gathers.
                gate_spec = self.runtime_sharding_resolver.resolve(
                    [common_types.BATCH, common_types.EMPTY],
                    mode=common_types.MODE_DECODE,
                    shape=prein_gate_logits.shape,
                )
                prein_gate_logits = spx.with_sharding_constraint(
                    prein_gate_logits,
                    gate_spec,
                    mesh=self.mesh,
                )
            if hooks is not None and hooks.after_gate is not None:
                prein_gate_logits = hooks.after_gate(prein_gate_logits)

            if hooks is not None and hooks.normalize_gate_logits is not None:
                gate_logits = hooks.normalize_gate_logits(prein_gate_logits)
            else:
                gate_logits = jax.nn.softmax(prein_gate_logits.astype("f4"), axis=-1).astype(prein_gate_logits.dtype)
            if hooks is not None and hooks.before_topk is not None:
                gate_logits = hooks.before_topk(gate_logits)

        expert_mesh: spx.SpxMesh = self._build_active_expert_mesh(
            axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
            arr=hidden_state,
        )
        runtime_sharding_resolver = self.runtime_sharding_resolver

        # Honour ExpertTensorMode's EP/TP axis swap consistently. The generic
        # status resolver already maps experts onto physical TP and tensor
        # contraction onto physical EP in that mode; hard-coding EP/TP here
        # incorrectly rejected the supported tp=4, ep=1 layout.
        (
            dp_axis_name,
            _,
            expert_axis_name,
            tensor_axis_name,
            _,
            _,
            _,
            ep_size,
            tp_size,
            _,
        ) = self._get_sharding_status()
        # The shard_map below runs on ``expert_mesh``. When fsdp/sp are bound
        # into experts it is the folded (dp, ep, tp) mesh whose expert axis
        # spans ep*fsdp*sp devices, while the model mesh above reports the
        # physical ep axis alone. Local expert counts must follow the mesh the
        # weights are actually partitioned over.
        # On the stage mesh, bound fsdp/sp axes join the expert axis as a compound name instead (one abstract mesh per
        # program); its size is the product of its members.
        expert_mesh_sizes = dict(expert_mesh.jax_mesh.shape)
        compound_expert_axis = False
        if not self.config.use_expert_tensor_mode:
            expert_axis_name = self._expert_axis_group(expert_mesh)
            compound_expert_axis = isinstance(expert_axis_name, tuple)
        if compound_expert_axis:
            ep_size = 1
            for _name in expert_axis_name:
                ep_size *= int(expert_mesh_sizes[_name])
        else:
            ep_size = int(expert_mesh_sizes.get(expert_axis_name, ep_size))
        tp_size = int(expert_mesh_sizes.get(tensor_axis_name, tp_size))

        # Detect whether we are already tracing inside a fully-manual outer
        # ``jax.shard_map`` (e.g. ZeRO-1 or EP-once gradient accumulation) whose
        # manual axes cover every active expert/TP axis of ``expert_mesh``.
        _ambient_mesh = jax.sharding.get_abstract_mesh()
        _ambient_fully_manual = bool(
            not _ambient_mesh.empty
            and _ambient_mesh.manual_axes
            and not any(
                int(_ambient_mesh.shape[nm]) > 1
                for nm in _ambient_mesh.axis_names
                if nm not in _ambient_mesh.manual_axes
            )
        )
        _active_expert_axes = tuple(nm for nm, sz in expert_mesh_sizes.items() if int(sz) > 1)
        _skip_inner_shard_map = bool(
            _ambient_fully_manual
            and (
                (ep_size <= 1 and tp_size <= 1)
                or all(
                    nm in _ambient_mesh.manual_axes and int(_ambient_mesh.shape[nm]) == int(expert_mesh_sizes[nm])
                    for nm in _active_expert_axes
                )
            )
        )

        # Quantization-aware training reaches the experts here rather than
        # through ``ParallelMoELinear.forward``: this fused path reads the
        # stacked kernels directly and runs the grouped matmul itself, so a
        # rule stamped on the expert linears alone would never fire. The rule
        # is resolved from the MoE module, which is the module performing the
        # ``ragged_dot``. Already-quantized kernels arrive as ``(codes,
        # scales)`` tuples from ``kernel_view()``; those are post-training
        # quantized weights for serving and are left alone.
        quant_rule = spx.quantization.rule_for(self, "ragged_dot")
        if quant_rule is not None and any(
            isinstance(k, tuple) for k in (wi_kernel, wu_kernel, wd_kernel, gate_up_kernel)
        ):
            quant_rule = None

        if self.config.use_expert_tensor_mode:
            if tp_size != 1:
                # Axes are swapped in expert tensor mode: ``ep_size`` counts the physical tp axis (the experts)
                # and ``tp_size`` the physical ep axis together with any fsdp / sp axis folded into it.
                raise ValueError(
                    f"`use_expert_tensor_mode` shards the experts over the physical tp axis (size {ep_size}) and "
                    f"needs the in-expert split to be 1, but the physical ep axis together with the fsdp / sp axes "
                    f"folded into it (fsdp_is_ep_bound={bool(self.config.fsdp_is_ep_bound)}, "
                    f"sp_is_ep_bound={bool(self.config.sp_is_ep_bound)}) has size {tp_size}. Use ep=1 and set "
                    "fsdp_is_ep_bound=False / sp_is_ep_bound=False when fsdp or sp is larger than 1."
                )

        if self.config.use_ring_of_experts and self.n_routed_experts % ep_size != 0:
            owned = (self.n_routed_experts // ep_size) * ep_size
            raise ValueError(
                f"use_ring_of_experts=True requires n_routed_experts "
                f"({self.n_routed_experts}) to be divisible by ep_size ({ep_size}); "
                f"otherwise experts [{owned}..{self.n_routed_experts - 1}] are silently "
                f"dropped from compute."
            )

        chunk_setting = getattr(self.config, "moe_chunk_size", None)
        if chunk_setting is not None and int(chunk_setting) < 0:
            raise ValueError(f"`moe_chunk_size` must be a non-negative integer, got {chunk_setting}.")
        # Pallas TPU row gathers for the dispatch/combine: permute / unpermute use them where they apply under ``None``
        # (the default) and ``True``, and under ``True`` warn once where they do not.
        row_gather_kernel = getattr(self.config, "moe_row_gather_kernel", None)

        # ZeRO-3-style expert weights (moe_fsdp_shard_expert_weights): fsdp-sharded
        # at rest, all-gathered over the fsdp axis inside the shard_map right
        # before use. Active only when the active expert mesh carries a
        # non-trivial fsdp axis of its own (the 5-D SPMD stage mesh; the folded
        # 3-D mesh has no fsdp axis) and the expert dim divides over (ep, fsdp).
        fsdp_axis_name = resolve_eformer_axis(FSDP, runtime_sharding_resolver)
        fsdp_size = (
            int(expert_mesh.shape[fsdp_axis_name])
            if isinstance(fsdp_axis_name, str) and fsdp_axis_name in expert_mesh.jax_mesh.axis_names
            else 1
        )
        fsdp_expert_weights_requested = bool(getattr(self.config, "moe_fsdp_shard_expert_weights", False))
        wants_fsdp_expert_weights = fsdp_expert_weights_requested and not self.config.fsdp_is_ep_bound
        if self.config.use_expert_tensor_mode:
            # Expert-tensor mode shards each kernel's second (feature) dim over fsdp (``_moe_parameter_layout``);
            # the body all-gathers that dim before use. Quantized ``(codes, scales)`` kernels keep the boundary gather.
            dense_kernels = [k for k in (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel) if k is not None]
            et_blockers = [
                why
                for why, bad in (
                    ("fsdp_is_ep_bound=True", bool(self.config.fsdp_is_ep_bound)),
                    ("no fsdp axis on the active expert mesh", fsdp_size <= 1),
                    ("quantized expert kernels", any(isinstance(k, tuple) for k in dense_kernels)),
                    (
                        f"an expert-kernel feature dim not divisible by fsdp={fsdp_size}",
                        fsdp_size > 1
                        and any(not isinstance(k, tuple) and int(k.shape[1]) % fsdp_size for k in dense_kernels),
                    ),
                )
                if bad
            ]
            gather_expert_weights_over_fsdp = fsdp_expert_weights_requested and not et_blockers
            model_fsdp_size = int(dict(getattr(self.mesh, "shape", {}) or {}).get(fsdp_axis_name, 1))
            if fsdp_expert_weights_requested and et_blockers and model_fsdp_size > 1:
                logger.warn_once(
                    "moe_fsdp_shard_expert_weights=True in expert tensor mode, but the fused MoE cannot gather the "
                    f"fsdp-sharded expert kernels explicitly ({'; '.join(et_blockers)}); any at-rest fsdp sharding "
                    "is gathered at the shard_map boundary instead."
                )
        else:
            gather_expert_weights_over_fsdp = (
                wants_fsdp_expert_weights and fsdp_size > 1 and self.n_routed_experts % (ep_size * fsdp_size) == 0
            )
            if gather_expert_weights_over_fsdp and _skip_inner_shard_map:
                # Under ZeRO-1 outer shard_map, expert kernels arrive already
                # AllGathered to full ep-local expert count before the loop;
                # skip per-layer fsdp AllGather when kernels are already full.
                expected_local_experts = self.n_routed_experts // max(1, ep_size)
                sample_k = next(
                    (k for k in (gate_up_kernel, wi_kernel, wd_kernel) if k is not None and not isinstance(k, tuple)),
                    None,
                )
                if sample_k is not None and int(sample_k.shape[0]) == expected_local_experts:
                    gather_expert_weights_over_fsdp = False
            if (
                wants_fsdp_expert_weights
                and fsdp_size > 1
                and not gather_expert_weights_over_fsdp
                and not _skip_inner_shard_map
            ):
                logger.warn_once(
                    f"moe_fsdp_shard_expert_weights=True but n_routed_experts={self.n_routed_experts} is not "
                    f"divisible by ep*fsdp={ep_size * fsdp_size}; expert weights stay fsdp-replicated inside the "
                    "fused MoE shard_map (any at-rest fsdp sharding is gathered at the boundary instead)."
                )

        # Experts-over-tp local expert FFN (moe_local_expert_ffn); see ``_local_expert_dispatch``.
        use_local_expert_ffn = False
        if bool(getattr(self.config, "moe_local_expert_ffn", False)):
            local_blockers = [
                why
                for why, bad in (
                    ("use_expert_tensor_mode is off", not self.config.use_expert_tensor_mode),
                    (
                        "quantized or quantization-aware expert kernels",
                        quant_rule is not None
                        or any(isinstance(k, tuple) for k in (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel)),
                    ),
                    ("expert biases", any(b is not None for b in (wi_bias, wu_bias, gate_up_bias, wd_bias))),
                    ("post-expert RMSNorm", post_expert_norm_weight is not None),
                    ("ungated experts", not gated),
                    ("a scale_replicated_inputs hook", scale_replicated_inputs is not None),
                    (
                        f"n_routed_experts={self.n_routed_experts} not divisible by the expert axis ({ep_size})",
                        self.n_routed_experts % ep_size != 0,
                    ),
                    (f"hidden size {HD} not divisible by the expert axis ({ep_size})", HD % ep_size != 0),
                    ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                )
                if bad
            ]
            if local_blockers:
                logger.warn_once(
                    f"moe_local_expert_ffn is set but inactive here ({'; '.join(local_blockers)}); "
                    "the fused MoE keeps its regular dispatch."
                )
            else:
                use_local_expert_ffn = True
                # The local FFN picks its own row gathers and always reduces the combined [tokens, H] output, so
                # these dispatch knobs have no effect here; warn instead of ignoring them.
                inert = [
                    name
                    for name in ("moe_row_gather_kernel", "moe_defer_tp_reduce")
                    if bool(getattr(self.config, name, False))
                ]
                if inert:
                    logger.warn_once(
                        f"{', '.join(inert)} set but not used: moe_local_expert_ffn runs its own row gathers and "
                        "reduces the combined [tokens, H] output over the expert axis."
                    )
        local_ffn_window_rows = getattr(self.config, "moe_local_ffn_window_rows", None)
        # Under the decode-replicated serving scope the residual stream is replicated over tp, so the local path
        # sums its partials in full instead of reduce-scattering them.
        local_out_replicated = use_local_expert_ffn and inference_mode_forces_decode()

        # MaxText-style "ep carries batch" (moe_ep_carries_batch): shard the
        # token batch over ep as well and dispatch tokens to their expert-
        # owning shard with a ragged all-to-all. Static mesh/config conditions
        # live in _ep_carries_batch_active; the batch-divisibility check needs
        # the traced shapes, so it lives here and may deactivate per layer.
        ep_carries_batch = self._ep_carries_batch_active(expert_mesh)
        if ep_carries_batch and not _skip_inner_shard_map:
            from easydel.infra.sharding import active_dp_spmd_axis

            dp_size = (
                int(expert_mesh.shape[dp_axis_name])
                if isinstance(dp_axis_name, str)
                and dp_axis_name in expert_mesh.jax_mesh.axis_names
                and dp_axis_name != active_dp_spmd_axis()
                else 1
            )
            batch_ways = dp_size * fsdp_size * ep_size
            if _BS % batch_ways != 0:
                logger.warn_once(
                    f"moe_ep_carries_batch=True but batch={_BS} is not divisible by "
                    f"dp*fsdp*ep={batch_ways}; falling back to (dp, fsdp) batch sharding "
                    "with the batch-replicated ep dispatch for this layer."
                )
                ep_carries_batch = False

        # Partition specs over the active expert layout. On MPMD stages this is
        # the folded 3D expert mesh; on SPMD (pp=1) it is the stage mesh,
        # where dp and fsdp are separate axes and the batch dimension must name
        # both - otherwise dp=1/fsdp-dominant training meshes replicate the
        # whole global batch into every shard of the region below. When sp > 1
        # is unbound, the sequence dimension similarly stays sharded over sp so
        # MoE does not all-gather the full sequence on entry.
        batch_axis_names = self._moe_batch_axis_names(expert_mesh, dp_axis_name, ep_carries_batch=ep_carries_batch)
        # Inference only: small serving batches keep the longest divisible prefix of batch axes;
        # training batches that don't divide must still fail loudly.
        if is_inference_mode() or inference_mode_forces_decode():
            batch_axis_names = self._divisible_batch_axes(batch_axis_names, expert_mesh, int(_BS))
        if bool(getattr(self.config, "moe_batch_axes_follow_resolver", False)):
            batch_axis_names = self._resolver_batch_axis_order(batch_axis_names, tuple(hidden_state.shape))
        batch_axes = (
            batch_axis_names if len(batch_axis_names) > 1 else (batch_axis_names[0] if batch_axis_names else None)
        )
        seq_axis = self._moe_seq_axis_name(
            expert_mesh,
            batch_axis_names=batch_axis_names,
            expert_axis_name=expert_axis_name,
            tensor_axis_name=tensor_axis_name,
            seq_len=int(_SQLN),
        )
        if seq_axis is not None and not (
            (gate_logits.ndim == 2 and int(gate_logits.shape[0]) == int(_BS) * int(_SQLN))
            or (gate_logits.ndim == 3 and tuple(gate_logits.shape[:2]) == (int(_BS), int(_SQLN)))
        ):
            seq_axis = None

        # Token chunks of the dispatch (``moe_chunk_size``): ``0`` is a single pass. ``None`` sizes the chunks from this
        # shard's dispatch buffer (``auto_moe_chunk_size``) on the regular dispatch outside inference mode.
        if chunk_setting is not None:
            moe_chunk_size = int(chunk_setting) or None
        elif (
            use_local_expert_ffn
            or ep_carries_batch
            or is_inference_mode()
            or inference_mode_forces_decode()
            or jax.default_backend() not in ("tpu", "gpu")
        ):
            moe_chunk_size = None
        else:
            if _skip_inner_shard_map:
                dispatch_tokens = int(_BS) * int(_SQLN)
            else:
                mesh_sizes = dict(expert_mesh.jax_mesh.shape)
                shard_ways = 1
                for axis_name in batch_axis_names:
                    shard_ways *= int(mesh_sizes.get(axis_name, 1))
                seq_shard_ways = int(mesh_sizes.get(seq_axis, 1)) if seq_axis is not None else 1
                # Under the ring of experts every expert shard holds this same share of the tokens.
                dispatch_tokens = -(-int(_BS) // shard_ways) * -(-int(_SQLN) // seq_shard_ways)
            moe_chunk_size = auto_moe_chunk_size(
                dispatch_tokens,
                num_experts_per_tok=self.num_experts_per_tok,
                hidden_size=HD,
                dtype_bytes=jnp.dtype(self.dtype).itemsize,
            )

        # Deferred tp reduce (``moe_defer_tp_reduce``), decided by ``resolve_moe_defer_tp_reduce``: under inference
        # mode the single-pass non-ring dispatch switches to ``_replicated_deferred_dispatch`` (``True``, or automatic
        # with an expert axis, including ``use_expert_tensor_mode`` where experts shard over physical ``tp``); the
        # chunked non-ring ep=1 dispatch defers inside its scan (``True`` or automatic).
        defer_setting = getattr(self.config, "moe_defer_tp_reduce", None)
        defer_tp_reduce = False
        replicated_deferred_dispatch = False
        if not use_local_expert_ffn and (defer_setting is None or bool(defer_setting)):
            if moe_chunk_size is None:
                replicated_blockers = [
                    why
                    for why, bad in (
                        (
                            "not in inference mode (the single-pass deferred dispatch is forward-only)",
                            not is_inference_mode(),
                        ),
                        ("the ep-carries-batch dispatch is active", ep_carries_batch),
                        ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                        ("a down-projection bias", wd_bias is not None),
                        ("post-expert RMSNorm", post_expert_norm_weight is not None),
                        ("a scale_replicated_inputs hook", scale_replicated_inputs is not None),
                        ("ep_size == tp_size == 1", ep_size <= 1 and tp_size <= 1),
                        (
                            f"n_routed_experts={self.n_routed_experts} not divisible by ep_size={ep_size}",
                            self.n_routed_experts % ep_size != 0,
                        ),
                    )
                    if bad
                ]
                replicated_deferred_dispatch = resolve_moe_defer_tp_reduce(
                    defer_setting, path="replicated", blockers=replicated_blockers, ep_size=ep_size
                )
                if replicated_deferred_dispatch and row_gather_kernel:
                    # This dispatch picks its own row gathers (an XLA dispatch gather and a top-k combine chosen by
                    # row count), so the knob does not apply; warn instead of dropping it silently.
                    logger.warn_once(
                        "moe_row_gather_kernel set but not used: the inference-mode deferred MoE dispatch keeps its "
                        "XLA dispatch gather and picks its moe_row_gather_sum combine from the step's row count."
                    )
            else:
                defer_blockers = [
                    why
                    for why, bad in (
                        ("the ep-carries-batch dispatch is active", ep_carries_batch),
                        ("tp_size == 1", tp_size <= 1),
                        ("ep_size > 1", ep_size > 1),
                        ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                        ("a down-projection bias", wd_bias is not None),
                        ("post-expert RMSNorm", post_expert_norm_weight is not None),
                    )
                    if bad
                ]
                defer_tp_reduce = resolve_moe_defer_tp_reduce(
                    defer_setting, path="chunked", blockers=defer_blockers, ep_size=ep_size
                )
        if local_ffn_window_rows is not None and not (use_local_expert_ffn or replicated_deferred_dispatch):
            logger.warn_once(
                "moe_local_ffn_window_rows is set but not used: it only sizes the row windows of the active "
                "moe_local_expert_ffn path and of the inference-mode moe_defer_tp_reduce dispatch."
            )
        # The shared expert joins the deferred dispatch's one reduction where ``_shared_expert_fold_spec`` accepts it;
        # anywhere else ``moe_call`` adds it after the routed experts, as before. Expert-tensor mode swaps physical
        # ``ep``/``tp`` axes so shared-expert weights (sharded over physical ``tp``) stay outside the expert shard_map.
        shared_fold = (
            _shared_expert_fold_spec(shared_expert, hidden_size=HD, tp_size=tp_size)
            if shared_expert is not None
            and replicated_deferred_dispatch
            and input_in_module_dtype
            and not self.config.use_expert_tensor_mode
            else None
        )
        shared_kernels, shared_combine = shared_fold if shared_fold is not None else (None, None)
        shared_fused_act = _shared_expert_fused_act(self.config, shared_expert) if shared_kernels is not None else None

        expert_params_bytes = 0
        for _param in (
            wi_kernel,
            wu_kernel,
            gate_up_kernel,
            wd_kernel,
            wi_bias,
            wu_bias,
            gate_up_bias,
            wd_bias,
            post_expert_norm_weight,
        ):
            if _param is None:
                continue
            for _leaf in _param if isinstance(_param, tuple) else (_param,):
                expert_params_bytes += int(_leaf.size) * jnp.dtype(_leaf.dtype).itemsize
        self._validate_fused_moe_layout(
            global_tokens=_BS * _SQLN,
            expert_params_bytes=expert_params_bytes,
            chunk_size=moe_chunk_size,
            ep_carries_batch=ep_carries_batch,
        )

        input_ps = jax.sharding.PartitionSpec(batch_axes, seq_axis, None)
        if seq_axis is not None:
            gate_logits_arg = (
                gate_logits.reshape(_BS, _SQLN, gate_logits.shape[-1]) if gate_logits.ndim == 2 else gate_logits
            )
            glps = jax.sharding.PartitionSpec(batch_axes, seq_axis, None)
        else:
            gate_logits_arg = gate_logits
            glps = jax.sharding.PartitionSpec(batch_axes, None)

        # Mode-aware decode boundary: inside a ``decode_mode_specs()`` scope the
        # residual stream is replicated over TP (decode_hidden_state_axis=None),
        # so the MoE block must EMIT replicated hidden - otherwise its
        # tp-sharded output re-anchors the ~7/layer norm/qkv/router collectives
        # the decode layout removes (measured: constraint-only forcing made the
        # step WORSE, 435→482 collectives, because this producer didn't flip).
        # The body keeps the cheap psum_scatter over the top-k-expanded rows
        # and adds one small all-gather on the combined [tokens, H/tp] output.
        decode_replicated_out = inference_mode_forces_decode() and not self.config.use_expert_tensor_mode and tp_size > 1
        if decode_replicated_out:
            logger.debug("MoE decode-replicated boundary active for this trace")

        if use_local_expert_ffn:
            # Each expert shard's partial sums are reduce-scattered over the expert (tp) axis on the hidden dim,
            # which is the [DP, SP?, TP] boundary layout of the regular (non-expert-tensor) dispatch.
            output_ps = jax.sharding.PartitionSpec(
                batch_axes, seq_axis, expert_axis_name if ep_size > 1 and not local_out_replicated else None
            )
        elif self.config.use_expert_tensor_mode or decode_replicated_out:
            output_ps = jax.sharding.PartitionSpec(batch_axes, seq_axis, None)
        else:
            output_ps = jax.sharding.PartitionSpec(batch_axes, seq_axis, tensor_axis_name)

        fused_gmm_act: str | None = None
        fused_gmm_act_params: tuple[float, ...] | None = None
        if expert_layer is not None:
            declared_act_name = getattr(expert_layer, "fused_act_name", None)
            if declared_act_name in ("silu", "gelu", "swigluoai", "situ"):
                raw_params = getattr(expert_layer, "fused_act_params", None)
                if declared_act_name == "situ":
                    if raw_params is not None and len(raw_params) == 2:
                        gmm_sig = inspect.signature(grouped_matmul).parameters
                        if "fuse_act_params" in gmm_sig or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in gmm_sig.values()
                        ):
                            fused_gmm_act = "situ"
                            fused_gmm_act_params = tuple(float(v) for v in raw_params)
                elif not raw_params:
                    fused_gmm_act = str(declared_act_name)
        if fused_gmm_act is None and ffn_activation is None:
            if act_fn is jax.nn.silu:
                fused_gmm_act = "silu"
            elif act_fn is jax.nn.gelu or (
                isinstance(act_fn, partial)
                and act_fn.func is jax.nn.gelu
                and act_fn.keywords.get("approximate", True) is True
            ):
                fused_gmm_act = "gelu"
            elif getattr(act_fn, "__name__", None) == "relu2":
                fused_gmm_act = "relu2"
        if (
            fused_gmm_act is None
            and gated
            and expert_layer is not None
            and getattr(expert_layer, "binary_act", False)
            and ffn_activation is getattr(expert_layer, "act_fn", None)
            and not isinstance(ffn_activation, partial)
        ):
            hidden_act = str(getattr(getattr(expert_layer, "config", None), "hidden_act", "") or "").lower()
            if hidden_act in ("silu", "swish"):
                fused_gmm_act = "silu"
            elif hidden_act in ("gelu_new", "gelu_pytorch_tanh"):
                fused_gmm_act = "gelu"
        if ffn_activation is None:
            ffn_activation = _default_ffn_activation(act_fn)

        # Clamped-SwiGLU (``silu(min(gate, limit)) * clip(up, -limit, limit)``) metadata for the
        # GPU ``direct_moe_decode`` fast path only (kept separate from ``fused_gmm_act`` so
        # ``grouped_matmul`` prefill stays on the exact fallback ``ffn_activation``).
        direct_clamped_swiglu_limit: float | None = None
        if expert_layer is not None and act_fn in (jax.nn.silu, jax.nn.swish):
            declared_act_name = getattr(expert_layer, "fused_act_name", None)
            cand_limit: float | None = None
            if declared_act_name == "clamped_swiglu":
                raw_params = getattr(expert_layer, "fused_act_params", None)
                if raw_params is not None and len(raw_params) == 1:
                    cand_limit = float(raw_params[0])
                elif raw_params is None:
                    raw_lim = getattr(expert_layer, "limit", None)
                    if raw_lim is not None:
                        cand_limit = float(raw_lim)
            elif (
                declared_act_name is None
                and getattr(expert_layer, "alpha", None) is None
                and getattr(expert_layer, "swiglu_alpha", None) is None
                and getattr(expert_layer, "limit", None) is not None
                and shared_expert is not None
                and getattr(shared_expert, "fused_act_name", None) == "clamped_swiglu"
            ):
                raw_shared_params = getattr(shared_expert, "fused_act_params", None)
                raw_lim = float(expert_layer.limit)
                if (
                    raw_shared_params is not None
                    and len(raw_shared_params) == 1
                    and float(raw_shared_params[0]) == raw_lim
                ):
                    cand_limit = raw_lim
            if cand_limit is not None and math.isfinite(cand_limit) and cand_limit > 0.0:
                direct_clamped_swiglu_limit = cand_limit

        from easydel.infra.sharding import is_mpmd_mesh

        model_jax_mesh = getattr(self.mesh, "jax_mesh", self.mesh)
        unfolded_stage_mesh = (
            model_jax_mesh is not None
            and not is_mpmd_mesh(self.mesh)
            and tuple(expert_mesh.jax_mesh.axis_names) == tuple(getattr(model_jax_mesh, "axis_names", ()))
        )
        can_fuse_post_write = (
            unfolded_stage_mesh
            and moe_chunk_size is not None
            and not use_local_expert_ffn
            and not ep_carries_batch
            and not replicated_deferred_dispatch
            and not self.config.use_ring_of_experts
            and not decode_replicated_out
            and not self.config.use_expert_tensor_mode
            and ep_size == 1
            and defer_tp_reduce
            and quant_rule is None
            and not any(isinstance(k, tuple) for k in (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel) if k is not None)
            and all(b is None for b in (wi_bias, wu_bias, gate_up_bias, wd_bias))
            and post_expert_norm_weight is None
            and refine_inputs_hook is None
            and scale_replicated_inputs is None
            and output_weights_hook is None
        )
        fuse_post_write = (
            can_fuse_post_write
            and post_write_gate is not None
            and (seq_axis is None or (post_write_gate.ndim >= 2 and int(post_write_gate.shape[1]) == int(_SQLN)))
        )
        pre_shared_arg = None
        if fuse_post_write and shared_expert is not None:
            if self.mesh is not None:
                with self.mesh:
                    pre_shared_arg = _eval_shared_expert(shared_expert, hidden_state)
            else:
                pre_shared_arg = _eval_shared_expert(shared_expert, hidden_state)
        post_gate_arg = post_write_gate if fuse_post_write else None
        pre_shared_ps = output_ps if pre_shared_arg is not None else None
        post_gate_ps = jax.sharding.PartitionSpec(batch_axes, seq_axis, None) if fuse_post_write else None
        smap_out_ps = (
            jax.sharding.PartitionSpec(batch_axes, seq_axis, None, tensor_axis_name) if fuse_post_write else output_ps
        )

        # ``moe_decode_fused_segment_kernel`` (approximate, off by default): in decode-layout serving programs the
        # deferred dispatch runs each expert shard's segment between top-k and the output all-reduce as one kernel.
        fused_segment_acts = None
        decode_replicated_for_fused = decode_replicated_out or (
            inference_mode_forces_decode() and bool(self.config.use_expert_tensor_mode)
        )
        has_fused_w8a8_split = (
            gate_up_kernel is None
            and all(isinstance(k, tuple) for k in (wi_kernel, wu_kernel, wd_kernel))
            and wi_activation_bits == 8
            and wu_activation_bits == 8
            and wd_activation_bits == 8
        )
        has_fused_w8a8_gate_up = (
            gate_up_kernel is not None
            and isinstance(gate_up_kernel, tuple)
            and isinstance(wd_kernel, tuple)
            and gate_up_activation_bits == 8
            and wd_activation_bits == 8
        )
        if bool(getattr(self.config, "moe_decode_fused_segment_kernel", False)):
            fused_blockers = [
                why
                for why, bad in (
                    (
                        "not the decode-layout inference deferred dispatch",
                        not (replicated_deferred_dispatch and decode_replicated_for_fused),
                    ),
                    ("not on TPU", jax.default_backend() != "tpu"),
                    (
                        "not gated int8 W8A8 experts",
                        not (gated and (has_fused_w8a8_split or has_fused_w8a8_gate_up)),
                    ),
                    ("expert biases", any(b is not None for b in (wi_bias, wu_bias, gate_up_bias, wd_bias))),
                    (
                        "fsdp gather-at-use, a quantization rule or an input hook",
                        (gather_expert_weights_over_fsdp or quant_rule is not None or refine_inputs_hook is not None),
                    ),
                    ("input not in the module dtype", not input_in_module_dtype),
                )
                if bad
            ]
            if not fused_blockers:
                fused_segment_acts = _fused_segment_acts(
                    expert_layer, shared_expert if shared_kernels is not None else None
                )
                if fused_segment_acts is None:
                    fused_blockers.append("no declared routed/shared combine")
            if fused_blockers and inference_mode_forces_decode():
                logger.warn_once(
                    f"moe_decode_fused_segment_kernel is set but inactive here: {', '.join(fused_blockers)}."
                )

        # Blackwell-SOTA zero-permute direct-indexed TileLang MoE decode fast path
        # for small-batch and sparse-decode GPU inference (``1 <= local_tokens <= 8``,
        # or up to ``64`` when expected routes per local expert stays sparse).
        _direct_decode_no_exotic_hooks = hooks is None or (
            hooks.after_ep_receive is None
            and hooks.after_wiwu is None
            and hooks.before_wo is None
            and hooks.after_wo is None
            and hooks.before_combine is None
            and hooks.finalize_output is None
        )
        direct_moe_decode_eligible = (
            is_inference_mode()
            and jax.default_backend() == "gpu"
            and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            and not self.config.moe_force_xla_gmm
            and not self.config.use_ring_of_experts
            and not ep_carries_batch
            and not use_local_expert_ffn
            and not fuse_post_write
            and quant_rule is None
            and moe_chunk_size is None
            and shared_kernels is None
            and post_expert_norm_weight is None
            and refine_inputs_hook is None
            and scale_replicated_inputs is None
            and _direct_decode_no_exotic_hooks
            and jnp.dtype(self.dtype) in (jnp.bfloat16, jnp.float16)
            and (ep_size == 1 or self.n_routed_experts % ep_size == 0)
            and (tp_size == 1 or (wd_bias is None and HD % tp_size == 0))
            and direct_moe_decode_tilelang_available()
        )

        # Generate weight sharding specs using helper function
        use_expert_tensor = self.config.use_expert_tensor_mode

        # With gather-at-use active the weight in-specs name (ep, fsdp) on the
        # expert dim so each shard receives its fsdp-local expert slice; the
        # shard_map body then all-gathers over fsdp explicitly.
        wspec = partial(
            self.get_moe_spec,
            fsdp_shards_experts=gather_expert_weights_over_fsdp,
            module_view=compound_expert_axis,
        )

        def _wspec_for(kernel_arg, direction):
            """Weight spec; quantized (codes, scales) tuples get a matching
            spec tuple - scales ``[E, 1, N]`` drop the contraction-axis
            placement (its axis is size 1)."""
            if kernel_arg is None:
                return None
            base = wspec(direction, use_expert_tensor, is_bias=False)
            if isinstance(kernel_arg, tuple):
                scales_spec = PartitionSpec(base[0], None, base[2] if direction == "column" else None)
                return (base, scales_spec)
            return base

        wikps = _wspec_for(wi_kernel, "column") if gate_up_kernel is None else None
        wukps = _wspec_for(wu_kernel, "column") if gate_up_kernel is None else None
        wgukps = _wspec_for(gate_up_kernel, "column") if gate_up_kernel is not None else None
        wdkps = _wspec_for(wd_kernel, "row")

        wibps = (
            wspec("column", use_expert_tensor, is_bias=True) if gate_up_kernel is None and wi_bias is not None else None
        )
        wubps = (
            wspec("column", use_expert_tensor, is_bias=True) if gate_up_kernel is None and wu_bias is not None else None
        )
        wgubps = (
            wspec("column", use_expert_tensor, is_bias=True)
            if gate_up_kernel is not None and gate_up_bias is not None
            else None
        )
        wdbps = wspec("row", use_expert_tensor, is_bias=True) if wd_bias is not None else None
        w_enorm_ps = (
            PartitionSpec(wspec("row", use_expert_tensor, is_bias=True)[0], None)
            if post_expert_norm_weight is not None
            else None
        )
        per_expert_scale_ps = PartitionSpec() if per_expert_scale is not None else None
        # Folded shared expert: each TP rank receives its own column shard of the fused gate/up codes (one
        # ``[gate | up]`` interleave segment) and the matching row shard of the down codes, as the weights are stored.
        shared_ps = (
            (
                PartitionSpec(None, tensor_axis_name),
                PartitionSpec(None, tensor_axis_name),
                PartitionSpec(tensor_axis_name, None),
                PartitionSpec(None, None),
            )
            if shared_kernels is not None
            else None
        )

        preferred_element_type = jnp.bfloat16
        if jnp.dtype(self.dtype) == jnp.float32:
            preferred_element_type = jnp.float32
        elif jnp.dtype(self.dtype) == jnp.float16:
            preferred_element_type = jnp.float16
        gmm_kws = {"preferred_element_type": preferred_element_type}
        if jnp.dtype(self.dtype) == jnp.float32:
            # An f32 grouped matmul at the default precision is a single bf16
            # MXU pass: measured 4e-2 (decode, m=1) and 7e-2 (prefill, m=13)
            # against an f64 reference on v5p, versus ~1e-6 at HIGHEST. Because
            # the rounding depends on m, prefill and decode disagree by ~2.6e-3
            # end-to-end, which is what broke DeepSeek-V4's cached-decode parity
            # on TPU while CPU (exact f32) stayed clean. bf16 keeps DEFAULT: the
            # operands are already at the bf16 floor, so extra passes are pure
            # cost.
            gmm_kws["precision"] = jax.lax.Precision.HIGHEST
        # True only when the configured tiles (not the user's force-XLA knob) sent the dense matmul to XLA; measured
        # training families may then use their Pallas tiles (see ``_training_gmm_config``).
        dense_gmm_tile_fallback = False
        if self.config.moe_force_xla_gmm:
            gmm_kws.update(cfg=GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True))
        else:
            if jax.default_backend() == "tpu":
                moe_block_m = int(getattr(self.config, "moe_tiling_size_batch", 1024))
                moe_block_n = int(getattr(self.config, "moe_tiling_size_dim", 1024))
                # Pallas TPU grouped matmul does not support float16; stay on XLA
                # for both forward and backward (leave dense_gmm_tile_fallback=False).
                if jnp.dtype(self.dtype) == jnp.float16:
                    gmm_kws.update(dict(cfg=GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)))
                # Pallas TPU lowering requires block shapes that satisfy hardware constraints.
                # If the configured tile sizes are incompatible, fall back to XLA.
                elif (moe_block_m % 8 != 0) or (moe_block_n % 128 != 0):
                    gmm_kws.update(dict(cfg=GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)))
                    dense_gmm_tile_fallback = True
                else:
                    gmm_kws.update(platform="pallas")
                    if check_bool_flag("DISABLE_MOE_AUTOTUNE_ON_TPU", False):
                        gmm_kws.update(
                            cfg=GroupedMatmulConfig(
                                platform="pallas",
                                bypass_xla_tiling=True,
                                block_m=moe_block_m,
                                block_n=moe_block_n,
                                block_k=512,
                            )
                        )

        # Two ways to honour a quantization rule on the expert matmul, and
        # the choice is about what has to be given up.
        #
        # Handing the contraction to ``spx.quantization.qragged_dot`` lets
        # the forward run in the narrow type and the backward quantize the
        # cotangent -- the regime that can actually be faster -- but it
        # replaces the tuned grouped-matmul kernel with XLA's ragged_dot, so
        # it is only taken when that kernel was going to be XLA anyway.
        #
        # Otherwise the kernels are discretized in place and the existing
        # grouped matmul runs unchanged: no speed, but the forward still
        # carries quantization error, and every backend and tuned tile
        # configuration keeps working.
        gmm_is_xla = gmm_kws.get("platform") != "pallas"
        use_quantized_ragged_dot = quant_rule is not None and quant_rule.act_qtype is not None and gmm_is_xla
        if quant_rule is not None:
            # Which regime this is depends on the branch: a narrow-type
            # contraction is quantized training, discretize-and-reconstruct
            # is quantization-aware training. Do not label both the latter.
            logger.info(
                "MoE %s on %s: %s.",
                "quantized training" if use_quantized_ragged_dot else "quantization-aware training",
                type(self).__name__,
                "quantized ragged_dot (narrow-type contraction)"
                if use_quantized_ragged_dot
                else "discretized kernels with the existing grouped matmul (no narrow-type compute)",
            )

        def _chunked_dispatch(
            x: jax.Array,
            gate_logits: jax.Array,
            expert_ffn: Callable[..., jax.Array],
            expert_shard_id: jax.Array,
            defer_tp_reduce: bool = False,
            *,
            explicit_kernels: tuple[jax.Array | None, ...] | None = None,
            pre_shared_local: jax.Array | None = None,
            post_gate_local: jax.Array | None = None,
            active_select_hook: Callable[..., tuple[jax.Array, jax.Array]] | None = select_hook,
        ) -> jax.Array:
            """Chunk-scanned fused-MoE dispatch body (``moe_chunk_size``).

            Runs inside the shard_map on the shard-local ``[b, s, H]`` token
            block (replicated over EP in ring mode). The
            flattened token stream is zero-padded to a multiple of
            ``moe_chunk_size`` and processed chunk-by-chunk under
            :func:`_anchored_chunk_map` (custom-VJP ``fori_loop`` with
            per-chunk recomputation and scalar-barrier-anchored loop buffers),
            so both forward and backward peak memory are capped at roughly
            ``moe_chunk_size * top_k * H`` per live buffer instead of
            ``local_tokens * top_k * H``, without XLA hoisting zero-initialized
            chunk accumulators across MoE layers. Selection and weight
            refinement run once on the complete, unpadded dispatch-local gate
            block before chunking, preserving block-wide routing/capacity
            decisions. Only the selected weights/indices (``local_tokens *
            top_k``) are carried through the chunk loop alongside tokens.
            Padded rows receive zero combine weights and are sliced off before
            returning.

            Args:
                x: Shard-local hidden states ``[b_local, s, H]`` (already
                    replicated over the expert axis in ring mode).
                gate_logits: Shard-local normalized gate scores
                    ``[b_local * s, E]`` aligned with ``x``'s token order.
                expert_ffn: Grouped-matmul FFN core closure (gate/up ->
                    activation -> down -> TP psum_scatter -> down bias).
                expert_shard_id: This shard's index along the expert axis.
                defer_tp_reduce: Non-ring ep=1 only: skip the per-row TP
                    ``psum_scatter`` inside ``expert_ffn`` and apply it to the
                    combined ``[chunk, H]`` output instead (see
                    ``EasyDeLBaseConfig.moe_defer_tp_reduce``).

            Returns:
                Combined per-token expert outputs ``[b_local, s, H //
                tp_size]`` in the same token order as ``x`` (ring mode
                returns per-shard partials that still need the expert-axis
                ``psum`` combine).
            """
            local_batch, local_seq, _hd = x.shape
            tokens = local_batch * local_seq
            x2d = x.reshape(tokens, HD)
            # Capacity and other cross-token routing hooks must see the same
            # complete, unpadded block as single-pass dispatch.
            # Refine here as well, exactly once and before adding padding.
            selected_weights, selected_experts = get_experts_location(
                gate_logits=gate_logits,
                pre_bias_logits=None,
                select_hook=active_select_hook,
                refine_weights_hook=refine_weights_hook,
                num_experts_per_tok=self.num_experts_per_tok,
            )
            num_chunks = -(-tokens // moe_chunk_size)
            padded_tokens = num_chunks * moe_chunk_size
            if padded_tokens != tokens:
                padding = ((0, padded_tokens - tokens), (0, 0))
                x2d = jnp.pad(x2d, padding)
                selected_weights = jnp.pad(selected_weights, padding)
                selected_experts = jnp.pad(selected_experts, padding)
            x_chunks = x2d.reshape(num_chunks, moe_chunk_size, HD)
            weights_chunks = selected_weights.reshape(num_chunks, moe_chunk_size, self.num_experts_per_tok)
            experts_chunks = selected_experts.reshape(num_chunks, moe_chunk_size, self.num_experts_per_tok)

            if fuse_post_write and explicit_kernels is not None and post_gate_local is not None:
                k_present = tuple(idx for idx, k in enumerate(explicit_kernels) if k is not None)
                k_diff = tuple(explicit_kernels[idx] for idx in k_present)  # type: ignore[misc]
                has_sh = pre_shared_local is not None
                pc_inputs = (pre_shared_local, post_gate_local) if has_sh else (post_gate_local,)

                def _moe_chunk_single(
                    x_c: jax.Array, w_c: jax.Array, e_c: jax.Array, sd: tuple[jax.Array, ...]
                ) -> jax.Array:
                    full_k: list[jax.Array | None] = [None, None, None, None]
                    for idx, val in zip(k_present, sd, strict=True):
                        full_k[idx] = val
                    xs, sorted_sel, weights, group_sizes, selected, inv_sel = permute(
                        inputs=x_c[None, :, :],
                        gate_logits=w_c,
                        preselected_routing=(w_c, e_c),
                        pre_bias_logits=None,
                        use_custom_sort_vjp=True,
                        row_gather_kernel=row_gather_kernel,
                        roll_to_expert_id=None,
                        num_experts_per_tok=self.num_experts_per_tok,
                        num_experts=self.n_routed_experts,
                        dtype=self.dtype,
                        select_hook=None,
                        refine_weights_hook=None,
                        refine_inputs_hook=None,
                        scale_replicated_inputs=None,
                        layer_idx=layer_idx if isinstance(layer_idx, int) else None,
                        record_replica_id=(
                            jax.lax.axis_index(expert_axis_name) * tp_size + jax.lax.axis_index(tensor_axis_name)
                        ),
                        return_inverse=True,
                    )
                    inter = expert_ffn(
                        xs,
                        group_sizes,
                        selected,
                        tp_reduce=False,
                        explicit_kernels=tuple(full_k),
                    )
                    out_c = unpermute(
                        inter,
                        sorted_sel,
                        weights,
                        batch_size=1,
                        sequence_length=x_c.shape[0],
                        use_custom_sort_vjp=True,
                        row_gather_kernel=row_gather_kernel,
                        weight_modif_fn=None,
                        num_experts_per_tok=self.num_experts_per_tok,
                        dtype=self.dtype,
                        inverse_selected_experts=inv_sel,
                    )
                    return out_c[0]

                def _to_routed_3d(out_chunks_arr: jax.Array) -> jax.Array:
                    c2d = out_chunks_arr.reshape(padded_tokens, HD)
                    if padded_tokens != tokens:
                        c2d = c2d[:tokens]
                    r2d = (
                        jax.lax.psum_scatter(c2d, tensor_axis_name, scatter_dimension=1, tiled=True)
                        if tp_size > 1
                        else c2d
                    )
                    return r2d.reshape(local_batch, local_seq, -1)

                @jax.custom_vjp
                def _fused_post_moe(xc_in, wc_in, ec_in, sd_in, pc_in):
                    y_struct = jax.eval_shape(
                        _moe_chunk_single,
                        jax.ShapeDtypeStruct(xc_in.shape[1:], xc_in.dtype),
                        jax.ShapeDtypeStruct(wc_in.shape[1:], wc_in.dtype),
                        jax.ShapeDtypeStruct(ec_in.shape[1:], ec_in.dtype),
                        sd_in,
                    )
                    xc_anchored, (out_init,) = _anchored_zeros_like(
                        xc_in, [((num_chunks, *y_struct.shape), y_struct.dtype)]
                    )

                    def _fwd_body(i, out_buf):
                        x_c = jax.lax.dynamic_index_in_dim(xc_anchored, i, axis=0, keepdims=False)
                        w_c = jax.lax.dynamic_index_in_dim(wc_in, i, axis=0, keepdims=False)
                        e_c = jax.lax.dynamic_index_in_dim(ec_in, i, axis=0, keepdims=False)
                        y_c = _moe_chunk_single(x_c, w_c, e_c, sd_in)
                        return jax.lax.dynamic_update_index_in_dim(out_buf, y_c, i, axis=0)

                    out_chunks_arr = jax.lax.fori_loop(0, num_chunks, _fwd_body, out_init)
                    routed_3d = _to_routed_3d(out_chunks_arr)
                    sub_3d = (routed_3d + pc_in[0]).astype(self.dtype) if has_sh else routed_3d
                    pg = pc_in[-1]
                    return pg[..., None] * sub_3d[..., None, :]

                def _fused_post_moe_fwd(xc_in, wc_in, ec_in, sd_in, pc_in):
                    return _fused_post_moe(xc_in, wc_in, ec_in, sd_in, pc_in), (xc_in, wc_in, ec_in, sd_in, pc_in)

                def _fused_post_moe_bwd(res, ct):
                    xc_in, wc_in, ec_in, sd_in, pc_in = res
                    pg = pc_in[-1]
                    d_sub3d = jnp.sum(ct * pg[..., None], axis=-2).astype(self.dtype)
                    d_r2d = d_sub3d.reshape(tokens, -1)
                    d_c2d = jax.lax.all_gather(d_r2d, tensor_axis_name, axis=1, tiled=True) if tp_size > 1 else d_r2d
                    if padded_tokens != tokens:
                        d_c2d = jnp.pad(d_c2d, ((0, padded_tokens - tokens), (0, 0)))
                    g_chunks = d_c2d.reshape(num_chunks, moe_chunk_size, HD)

                    y_struct = jax.eval_shape(
                        _moe_chunk_single,
                        jax.ShapeDtypeStruct(xc_in.shape[1:], xc_in.dtype),
                        jax.ShapeDtypeStruct(wc_in.shape[1:], wc_in.dtype),
                        jax.ShapeDtypeStruct(ec_in.shape[1:], ec_in.dtype),
                        sd_in,
                    )
                    bwd_specs = [
                        (xc_in.shape, xc_in.dtype),
                        (wc_in.shape, wc_in.dtype),
                        ((num_chunks, *y_struct.shape), y_struct.dtype),
                        *((k.shape, k.dtype) for k in sd_in),
                    ]
                    g_chunks_anchored, bwd_inits = _anchored_zeros_like(g_chunks, bwd_specs)
                    dx_init, dw_init, recomp_init = bwd_inits[0], bwd_inits[1], bwd_inits[2]
                    init_d_sd = tuple(bwd_inits[3:])

                    def _bwd_body(i, carry):
                        d_sd_acc, dx_buf, dw_buf, recomp_buf = carry
                        x_c = jax.lax.dynamic_index_in_dim(xc_in, i, axis=0, keepdims=False)
                        w_c = jax.lax.dynamic_index_in_dim(wc_in, i, axis=0, keepdims=False)
                        e_c = jax.lax.dynamic_index_in_dim(ec_in, i, axis=0, keepdims=False)
                        g_c = jax.lax.dynamic_index_in_dim(g_chunks_anchored, i, axis=0, keepdims=False)
                        prim_c, vjp_fn = jax.vjp(lambda a, b, s: _moe_chunk_single(a, b, e_c, s), x_c, w_c, sd_in)
                        dx_c, dw_c, d_sd_c = vjp_fn(g_c)
                        d_sd_acc = tuple(jnp.add(acc, d) for acc, d in zip(d_sd_acc, d_sd_c, strict=True))
                        dx_buf = jax.lax.dynamic_update_index_in_dim(dx_buf, dx_c, i, axis=0)
                        dw_buf = jax.lax.dynamic_update_index_in_dim(dw_buf, dw_c, i, axis=0)
                        recomp_buf = jax.lax.dynamic_update_index_in_dim(recomp_buf, prim_c, i, axis=0)
                        return d_sd_acc, dx_buf, dw_buf, recomp_buf

                    d_sd_out, dx_chunks, dw_chunks, recomp_chunks = jax.lax.fori_loop(
                        0, num_chunks, _bwd_body, (init_d_sd, dx_init, dw_init, recomp_init)
                    )
                    routed_3d = _to_routed_3d(recomp_chunks)
                    sub_3d = (routed_3d + pc_in[0]).astype(self.dtype) if has_sh else routed_3d
                    d_pg = jnp.sum(ct * sub_3d[..., None, :], axis=-1).astype(pg.dtype)
                    d_pc_out = (d_sub3d.astype(pc_in[0].dtype), d_pg) if has_sh else (d_pg,)
                    return (
                        dx_chunks,
                        dw_chunks,
                        np.zeros(ec_in.shape, jax.dtypes.float0),
                        d_sd_out,
                        d_pc_out,
                    )

                _fused_post_moe.defvjp(_fused_post_moe_fwd, _fused_post_moe_bwd)
                return _fused_post_moe(x_chunks, weights_chunks, experts_chunks, k_diff, pc_inputs)

            def _combine_chunk(x_chunk: jax.Array, weights_chunk: jax.Array, experts_chunk: jax.Array) -> jax.Array:
                """Run the permute->FFN->combine pipeline using preselected routes.

                Args:
                    x_chunk: Token chunk of shape ``[chunk, H]``.
                    weights_chunk: Already-refined weights, ``[chunk, top_k]``.
                    experts_chunk: Selected expert indices, ``[chunk, top_k]``.

                Returns:
                    Combined outputs ``[chunk, H // tp_size]`` in chunk-local
                    token order.
                """
                xc = x_chunk[None, :, :]
                if self.config.use_ring_of_experts:
                    experts_per_shard = self.n_routed_experts // ep_size
                    xs, sorted_sel, weights, group_sizes, selected, inv_sel = permute(
                        inputs=xc,
                        gate_logits=weights_chunk,  # Ignored with preselected_routing.
                        preselected_routing=(weights_chunk, experts_chunk),
                        pre_bias_logits=None,
                        use_custom_sort_vjp=True,
                        row_gather_kernel=row_gather_kernel,
                        roll_to_expert_id=experts_per_shard * expert_shard_id,
                        num_experts_per_tok=self.num_experts_per_tok,
                        num_experts=self.n_routed_experts,
                        dtype=self.dtype,
                        select_hook=active_select_hook,
                        refine_weights_hook=refine_weights_hook,
                        refine_inputs_hook=refine_inputs_hook,
                        scale_replicated_inputs=scale_replicated_inputs,
                        layer_idx=layer_idx,
                        record_replica_id=expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name),
                        return_inverse=True,
                    )
                    inter = expert_ffn(xs, group_sizes[:experts_per_shard], selected)
                    # Same tail-zeroing as the single-pass ring branch: only
                    # rows owned by this shard's local experts may be nonzero
                    # before the expert-axis psum_scatter combine.
                    local_mask = (selected < experts_per_shard)[:, None]
                    inter = jnp.where(local_mask, inter, 0)
                else:
                    xs, sorted_sel, weights, group_sizes, selected, inv_sel = permute(
                        inputs=xc,
                        gate_logits=weights_chunk,  # Ignored with preselected_routing.
                        preselected_routing=(weights_chunk, experts_chunk),
                        pre_bias_logits=None,
                        use_custom_sort_vjp=True,
                        row_gather_kernel=row_gather_kernel,
                        roll_to_expert_id=None,
                        num_experts_per_tok=self.num_experts_per_tok,
                        num_experts=self.n_routed_experts,
                        dtype=self.dtype,
                        select_hook=active_select_hook,
                        refine_weights_hook=refine_weights_hook,
                        refine_inputs_hook=refine_inputs_hook,
                        scale_replicated_inputs=scale_replicated_inputs,
                        layer_idx=layer_idx,
                        record_replica_id=expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name),
                        return_inverse=True,
                    )
                    chunk_shard_group_sizes = None
                    if ep_size > 1:
                        local_expert_size = self.n_routed_experts // ep_size
                        chunk_shard_group_sizes = jnp.sum(group_sizes.reshape(-1, local_expert_size), axis=1)
                        global_group_sizes = group_sizes
                        xs, _local_sorted, group_sizes, selected = local_permute(
                            xs,
                            global_group_sizes[None, :],
                            local_expert_size,
                            shard_index=expert_shard_id,
                            is_offset=True,
                            global_sorted_experts=selected,
                            use_custom_sort_vjp=True,
                        )
                    inter = expert_ffn(xs, group_sizes, selected, tp_reduce=not defer_tp_reduce)
                    if ep_size > 1 and (is_inference_mode() or jax.default_backend() in ("gpu", "cuda")):
                        # Local combine + one psum of [chunk, H] (see replicated_expert_psum_unpermute).
                        out = replicated_expert_psum_unpermute(
                            inter,
                            chunk_shard_group_sizes,
                            sorted_sel,
                            weights,
                            axis_name=expert_axis_name,
                            batch_size=1,
                            sequence_length=moe_chunk_size,
                            num_experts_per_tok=self.num_experts_per_tok,
                            dtype=self.dtype,
                            weight_modif_fn=output_weights_hook,
                            row_gather_kernel=row_gather_kernel,
                            inverse_selected_experts=inv_sel,
                        )
                        return out[0]
                    if ep_size > 1:
                        # Unlike the ring combine, no tail-zeroing is needed
                        # here: ragged_all_to_all sends only the leading
                        # ``send_sizes`` rows of each shard's buffer and the
                        # receive buffer is fresh zeros, so the TPU grouped-
                        # matmul garbage tail never propagates (verified by a
                        # masked/unmasked A/B on a v5p-2048 ep=4 mesh).
                        rows = moe_chunk_size * self.num_experts_per_tok
                        inter = replicated_expert_combine(
                            inter,
                            chunk_shard_group_sizes,
                            axis_name=expert_axis_name,
                            output_rows=rows,
                        )
                out = unpermute(
                    inter,
                    sorted_sel,
                    weights,
                    batch_size=1,
                    sequence_length=moe_chunk_size,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    weight_modif_fn=output_weights_hook,
                    num_experts_per_tok=self.num_experts_per_tok,
                    dtype=self.dtype,
                    inverse_selected_experts=inv_sel,
                )
                if defer_tp_reduce:
                    # Reduce the tp-partial sums after the linear top-k combine: [chunk, H] instead of [chunk*k, H].
                    return jax.lax.psum_scatter(out[0], tensor_axis_name, scatter_dimension=1, tiled=True)
                return out[0]

            def _chunk_body(chunk_inputs: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                """Process one chunk of tokens and their preselected routing.

                Args:
                    chunk_inputs: Tuple of tokens, refined weights and expert indices.

                Returns:
                    Combined chunk output ``[chunk, H // tp_size]``.
                """
                x_chunk, weights_chunk, experts_chunk = chunk_inputs
                return _combine_chunk(x_chunk, weights_chunk, experts_chunk)

            out_chunks = _anchored_chunk_map(_chunk_body, (x_chunks, weights_chunks, experts_chunks))
            combined = out_chunks.reshape(padded_tokens, -1)
            if padded_tokens != tokens:
                combined = combined[:tokens]
            return combined.reshape(local_batch, local_seq, -1)

        def _local_row_windows(
            x2d: jax.Array,
            order: jax.Array,
            positions: jax.Array,
            sort_keys: jax.Array,
            group_sizes: jax.Array,
            is_local: jax.Array,
            combine_weights: jax.Array,
            expert_ffn: Callable[..., jax.Array],
            *,
            window_rows: int,
            experts_per_shard: int,
        ) -> jax.Array:
            """Expert FFN and top-k combine over this shard's local pairs only, in static row windows.

            Inference-only helper of ``_replicated_deferred_dispatch``, whose stable sort lists the ``n_local`` local
            pairs first, grouped by local expert. Window ``w`` covers sorted rows ``[w * R, (w + 1) * R)``: it
            gathers those ``R`` token rows (from ``_DMA_ROW_GATHER_MIN_ROWS`` rows through the Pallas TPU
            ``moe_row_gather`` entry, bit for bit the XLA gather), runs the expert FFN with window-local group sizes
            (rows past the window's
            local count form the FFN's masked dispatch tail) and adds every pair sitting in the window, weighted,
            into an fp32 ``[tokens, H]`` sum through the ejkernel ``moe_row_gather_sum`` op with ``skip_negative``:
            slot ``-1`` marks a pair outside the window or not local and is never read (the FFN's tail rows are not
            guaranteed finite on TPU). From ``_LIVE_COMBINE_MIN_LOCAL_ROWS`` expected local rows per shard the Pallas
            TPU entry runs, whose live-slot kernel copies only the live slots' rows where its shapes apply
            (``row_gather_sum_unsupported_reason``); below that, and off TPU, the XLA entry gathers every slot,
            selects the live ones and sums. With ``R >= tokens * k`` (decode buckets, ep == 1) one window holds every
            pair. Window 0 always runs and later windows run only while ``w * R < n_local`` (a ``while_loop``), so
            the dispatch is dropless under any routing skew while balanced routing runs one window of ``R`` rows
            instead of the full ``tokens * k`` buffer.

            Args:
                x2d: Token rows ``[tokens, H]``.
                order: Stable argsort of ``sort_keys`` (local pairs first), ``[tokens * k]`` int32.
                positions: Inverse permutation of ``order``: pair ``p`` sits at sorted row ``positions[p]``.
                sort_keys: Per-pair local expert id; ``experts_per_shard`` for non-local pairs.
                group_sizes: Local pairs per local expert, ``[experts_per_shard]`` int32.
                is_local: Per-pair locality, ``[tokens * k]``.
                combine_weights: fp32 combine weights ``[tokens, k]``.
                expert_ffn: The ``_expert_ffn`` closure; called with ``tp_reduce=False``.
                window_rows: Static rows per window ``R``.
                experts_per_shard: Local experts on this shard.

            Returns:
                fp32 ``[tokens, H]``: this shard's weighted expert rows summed per token, not yet reduced over TP
                or the expert axis.
            """
            tokens = x2d.shape[0]
            top_k = self.num_experts_per_tok
            total_rows = tokens * top_k
            n_windows = -(-total_rows // window_rows)
            pad = n_windows * window_rows - total_rows
            # Pair p sits at sorted row positions[p]; local pairs fill sorted rows [0, n_local).
            sorted_ids = jnp.minimum(sort_keys[order], experts_per_shard - 1).astype(jnp.int32)
            if pad:
                # Padding rows follow every local row of the last window: masked FFN tail, never combined.
                order = jnp.concatenate([order, jnp.zeros((pad,), order.dtype)])
                sorted_ids = jnp.concatenate([sorted_ids, jnp.full((pad,), experts_per_shard - 1, jnp.int32)])
            ends = jnp.cumsum(group_sizes).astype(jnp.int32)
            starts = ends - group_sizes.astype(jnp.int32)
            n_local = ends[-1]
            x_src = x2d.astype(self.dtype)
            is_gpu = jax.default_backend() in ("gpu", "cuda")
            force_native = check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
                row_gather_sum_unsupported_reason,
                row_gather_unsupported_reason,
            )

            # On NVIDIA GPU, the 128-bit TileLang ``moe_row_gather`` and ``moe_row_gather_sum`` kernels run with zero
            # pack/sort overhead across all decode and prefill shapes, so bypass the TPU-only row thresholds unless
            # ``FORCE_NATIVE_RUNTIME=1`` or eligibility rejects the shape. On TPU high-EP shards (ep >= 4), XLA's
            # gather_sum materializes all ``total_rows = tokens * top_k`` slots even though only ~1/ep of them are
            # active; the Pallas live-slot kernel only touches active rows and measured 1.72x faster (-15.3ms/step on
            # Qwen3-30B-A3B T=4096) once total_rows >= 16384.
            if is_gpu:
                live_slot_kernel = (
                    not force_native
                    and row_gather_sum_unsupported_reason(
                        jax.ShapeDtypeStruct((window_rows, x2d.shape[1]), self.dtype),
                        jax.ShapeDtypeStruct((tokens, top_k), jnp.int32),
                        jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
                        jnp.float32,
                        skip_negative=True,
                    )
                    is None
                )
                unread_tail = live_slot_kernel
            else:
                live_slot_kernel = total_rows >= _LIVE_COMBINE_MIN_LOCAL_ROWS * max(ep_size, 1) or (
                    ep_size >= 4 and total_rows >= 16384 and total_rows >= 2048 * ep_size
                )
                # The down projection may leave its dispatch tail unwritten (and write its output dtype from the
                # kernel) only where the combine is the live-slot kernel: that kernel reads only live FFN rows from
                # HBM, so the skipped tail-mask + cast pass is a real saving. The XLA entry's gather fuses that pass
                # into its own reads, so there the default (masked) call stays, unchanged.
                unread_tail = (
                    live_slot_kernel
                    and row_gather_sum_unsupported_reason(
                        jax.ShapeDtypeStruct((window_rows, x2d.shape[1]), self.dtype),
                        jax.ShapeDtypeStruct((tokens, top_k), jnp.int32),
                        jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
                        jnp.float32,
                        skip_negative=True,
                    )
                    is None
                )
            gather_sum = _moe_row_gather_sum_entry(live_slot_kernel=live_slot_kernel)
            if is_gpu:
                dma_gather = (
                    _moe_row_gather_kernels()[0]
                    if (
                        not force_native
                        and row_gather_unsupported_reason(
                            x_src,
                            jax.ShapeDtypeStruct((window_rows,), jnp.int32),
                        )
                        is None
                    )
                    else None
                )
            else:
                dma_gather = _moe_row_gather_kernels()[0] if window_rows >= _DMA_ROW_GATHER_MIN_ROWS else None
            # Prefill: the live-slot combine reads the down projection's rows in its int32 paired layout, which the
            # A8 slab kernel then writes from its epilogue (no separate pack pass; same bits, same sums).
            packed_down = False
            if unread_tail and is_inference_mode() and not inference_mode_forces_decode():
                from ejkernel.modules import packed_row_gather_sum_unsupported_reason  # pyright: ignore

                hidden = x2d.shape[1]
                packed_down = (window_rows * hidden) % 256 == 0 and packed_row_gather_sum_unsupported_reason(
                    jax.ShapeDtypeStruct((window_rows * hidden // 256, 128), jnp.int32),
                    jax.ShapeDtypeStruct((tokens, top_k), jnp.int32),
                    jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
                    hidden,
                    hidden,
                    jnp.float32,
                    skip_negative=True,
                ) is None
            q_src = None
            quantized_gather = False
            if prequantize_dispatch_rows and dma_gather is not None:
                from ejkernel.modules import grouped_matmul_channelwise_quantize_rows  # pyright: ignore

                # Prefill (``_prefill_prequantize_dispatch_rows``): quantize the ``tokens`` rows once; the window then
                # gathers their int8 codes (carried as bf16, which holds every int8 value exactly, through the same
                # bf16 row gather) and f32 row scales, bit for bit what the A8 entry computes from the gathered rows.
                codes, scale = grouped_matmul_channelwise_quantize_rows(x_src, 8)
                from ejkernel.modules import quantized_row_gather_unsupported_reason  # pyright: ignore

                # Where the quantized row gather runs, each row's int8 codes and f32 scale travel in one DMA (no
                # separate scale gather, no bf16 carry); elsewhere the codes ride the bf16 row gather.
                quantized_gather = (
                    quantized_row_gather_unsupported_reason(
                        jax.ShapeDtypeStruct(codes.shape, jnp.int8),
                        jax.ShapeDtypeStruct((codes.shape[0],), jnp.float32),
                        jax.ShapeDtypeStruct((window_rows,), jnp.int32),
                    )
                    is None
                )
                q_src = jax.lax.optimization_barrier(
                    (codes if quantized_gather else codes.astype(self.dtype), scale[:, 0])
                )
            # ``moe_decode_matmul_combine`` (approximate, off by default): in decode-layout programs the single-window
            # XLA combine runs as one fp32 matmul of a [tokens, rows] combine-weight matrix with the FFN rows.
            matmul_combine = (
                n_windows == 1
                and not live_slot_kernel
                and is_inference_mode()
                and inference_mode_forces_decode()
                and bool(getattr(self.config, "moe_decode_matmul_combine", False))
            )

            expected_local_rows = min(window_rows, -(-total_rows // max(1, ep_size)))

            def _window(w) -> jax.Array:
                if n_windows == 1:
                    rows, ids, sizes, rel, live = order, sorted_ids, group_sizes.astype(jnp.int32), positions, is_local
                else:
                    start = w * window_rows
                    rows = jax.lax.dynamic_slice_in_dim(order, start, window_rows)
                    ids = jax.lax.dynamic_slice_in_dim(sorted_ids, start, window_rows)
                    sizes = jnp.clip(
                        jnp.minimum(ends, start + window_rows) - jnp.maximum(starts, start), 0, window_rows
                    ).astype(jnp.int32)
                    rel = positions - start
                    live = is_local & (rel >= 0) & (rel < window_rows)
                src_rows = rows // top_k
                if q_src is not None and quantized_gather:
                    codes_rows, scale_rows = _moe_row_gather_quantized_kernel()(q_src[0], q_src[1], src_rows)
                    gathered = _QuantizedRows(codes_rows, scale_rows[:, None])
                elif q_src is not None:
                    # The row gather writes the integer-valued bf16 rows as int8 itself (no separate convert pass).
                    codes_rows = dma_gather(q_src[0], src_rows, out_dtype=jnp.int8)[0]
                    scale_rows = jnp.take(q_src[1], src_rows, axis=0, mode="clip")[:, None]
                    gathered = _QuantizedRows(codes_rows, scale_rows)
                else:
                    gathered = x_src[src_rows] if dma_gather is None else dma_gather(x_src, src_rows)[0]
                inter = expert_ffn(
                    gathered,
                    sizes,
                    ids,
                    tp_reduce=False,
                    unread_tail=unread_tail,
                    packed_down=packed_down,
                    expected_rows=expected_local_rows,
                    unwritten_down_tail=not matmul_combine,
                )
                # Window rows past its local count are the FFN's unwritten tail (not guaranteed finite on TPU): dead
                # slots are -1, which the live-slot combine never reads (its XLA entry selects them away).
                slots = jnp.where(live, rel, -1).reshape(tokens, top_k)
                if matmul_combine:
                    # Dead slots (-1) match no row, so they get weight 0 and their rows are never selected.
                    row_ids = jnp.arange(inter.shape[0], dtype=slots.dtype)
                    weight_matrix = jnp.sum(
                        jnp.where(slots[..., None] == row_ids, combine_weights[..., None], 0.0), axis=1
                    )
                    return jnp.dot(weight_matrix, inter.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
                if isinstance(inter, _PackedRows):
                    return _moe_row_gather_sum_packed_kernel()(
                        inter.packed,
                        slots,
                        combine_weights,
                        inter.hidden,
                        inter.pair_width,
                        jnp.float32,
                        skip_negative=True,
                    )
                return gather_sum(inter, slots, combine_weights, jnp.float32, skip_negative=True)

            partial = _window(0)
            if n_windows > 1:

                def _more(carry):
                    w, _ = carry
                    return (w < n_windows) & (w * window_rows < n_local)

                def _next(carry):
                    w, acc = carry
                    return w + 1, acc + _window(w)

                _, partial = jax.lax.while_loop(_more, _next, (jnp.asarray(1, jnp.int32), partial))
            return partial

        def _replicated_deferred_dispatch(
            x: jax.Array,
            gate_logits: jax.Array,
            expert_ffn: Callable[..., jax.Array],
            expert_shard_id: jax.Array,
            shared_kernels: SharedExpertKernels | None = None,
            fused_kernels: tuple[tp.Any, tp.Any, tp.Any] | None = None,
            *,
            active_select_hook: Callable[..., tuple[jax.Array, jax.Array]] | None = select_hook,
        ) -> jax.Array:
            """Inference-only single-pass dispatch with the TP reduction after the top-k combine.

            ``moe_defer_tp_reduce`` under inference mode for the non-ring, non-chunked dispatch, where tokens are
            replicated over the expert axis. One stable sort puts this shard's ``(token, expert)`` pairs first,
            grouped by local expert (the default dispatch's row order); one gather builds the expert rows; the FFN
            runs without its per-row TP ``psum_scatter``; one gather-combine sums each token's local rows in fp32;
            and the ``[tokens, H]`` partial is reduced once: a reduce-scatter over TP (``_reduce_scatter``, two
            ppermute rings) then the expert-axis sum (``_expert_axis_sum``), or a single ``psum`` over both under
            the decode-replicated boundary (which then needs no output all-gather). Against the default dispatch this drops the ``local_permute`` sort and gather, the
            placement gather, and the TP reduction of the top-k-expanded ``[tokens * k, H]`` rows. When the static
            row window (``_deferred_window_rows``: ``5/4`` of one shard's expected ``tokens * k / ep`` local rows
            rounded up to 1024, or ``moe_local_ffn_window_rows``) is shorter than ``tokens * k``, the gather, FFN
            and combine cover only the local prefix of the sorted pairs, window by window (``_local_row_windows``;
            balanced routing runs one window), instead of all ``tokens * k`` rows. Forward only.

            In the prefill layout the expert-axis reduction is ``_expert_axis_sum``: an fp32 reduce-scatter whose
            row slices are rounded to the activation dtype and all-gathered. The decode layout keeps one all-reduce.

            Args:
                x: Local hidden states ``[b, s, H]`` (replicated over the expert and TP axes).
                gate_logits: Normalized gate scores ``[b * s, E]`` aligned with ``x``.
                expert_ffn: The ``_expert_ffn`` closure; called with ``tp_reduce=False``.
                expert_shard_id: This shard's index along the expert axis.
                shared_kernels: This TP rank's shards of the folded W8A8 shared expert (``shared_ps``), or ``None``.
                    Each expert shard runs it on its ``ceil(tokens / ep)`` rows of ``x`` (``_shared_expert_rows``)
                    and adds the float32 result into the routed partial before the one reduction, which then sums it
                    over TP and the expert axis with the routed rows: the shared expert needs no collective of its own.
                fused_kernels: This shard's ``(gate, up, down)`` quantized kernels when
                    ``moe_decode_fused_segment_kernel`` applies (``_fused_decode_segment``); ``None`` runs the XLA
                    dispatch.

            Returns:
                ``[b, s, H]`` summed over the expert and TP axes when ``decode_replicated_out``, otherwise
                ``[b, s, H // tp_size]`` (TP-scattered, summed over the expert axis), in ``self.dtype``.
            """
            local_batch, local_seq, _hd = x.shape
            tokens = local_batch * local_seq
            top_k = self.num_experts_per_tok
            experts_per_shard = self.n_routed_experts // ep_size
            x2d = x.reshape(tokens, HD)
            weights, experts = get_experts_location(
                gate_logits=gate_logits,
                pre_bias_logits=None,
                select_hook=active_select_hook,
                refine_weights_hook=refine_weights_hook,
                num_experts_per_tok=top_k,
            )
            shared_source = x2d  # the shared expert reads the block input, as it does outside the dispatch
            if refine_inputs_hook is not None:
                x2d = refine_inputs_hook(x2d, weights, x.shape)
            flat_experts = jnp.ravel(experts).astype(jnp.int32)
            maybe_record_group_sizes(
                jnp.bincount(flat_experts, length=self.n_routed_experts),
                num_experts=self.n_routed_experts,
                layer_idx=layer_idx,
                replica_id=expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name),
            )
            if fused_kernels is not None and fused_segment_acts is not None:
                rows_per_shard = -(-tokens // ep_size)
                own_start = jnp.minimum((expert_shard_id * rows_per_shard).astype(jnp.int32), tokens)
                control = jnp.stack(
                    [
                        (expert_shard_id * experts_per_shard).astype(jnp.int32),
                        own_start,
                        jnp.minimum(own_start + rows_per_shard, tokens).astype(jnp.int32),
                    ]
                )
                fused_weights = weights if output_weights_hook is None else output_weights_hook(weights)
                fused = _fused_decode_segment(
                    x2d,
                    experts.astype(jnp.int32),
                    fused_weights.astype(jnp.float32),
                    fused_kernels,
                    shared_kernels,
                    fused_segment_acts,
                    control,
                )
                if fused is not None:
                    fused_axes = tuple(expert_axis_name) if isinstance(expert_axis_name, tuple) else (expert_axis_name,)
                    reduce_axes = tuple(dict.fromkeys((*fused_axes, tensor_axis_name)))
                    if (
                        bool(getattr(self.config, "decode_allreduce_bf16_wire", False))
                        and jnp.dtype(self.dtype).itemsize < 4
                    ):
                        fused = fused.astype(self.dtype)
                    fused = jax.lax.psum(fused, reduce_axes)
                    return fused.astype(self.dtype).reshape(local_batch, local_seq, -1)
            local_ids = flat_experts - expert_shard_id * experts_per_shard
            is_local = (local_ids >= 0) & (local_ids < experts_per_shard)
            # Non-local pairs take key ``experts_per_shard`` and sort past every local group; the stable sort keeps
            # pair order inside each group.
            sort_keys = jnp.where(is_local, local_ids, experts_per_shard)
            route_sorted = _try_gpu_moe_route_sort(sort_keys, experts_per_shard)
            if route_sorted is not None:
                order, positions, group_sizes = route_sorted
            else:
                order, positions = _stable_order(sort_keys)
                group_sizes = jnp.bincount(sort_keys, length=experts_per_shard + 1)[:experts_per_shard].astype(jnp.int32)
            total_rows = tokens * top_k
            combine_weights = weights if output_weights_hook is None else output_weights_hook(weights)
            shared_ring_add = None
            # ``moe_prefill_bf16_ep_reduce`` (approximate, off by default): the prefill expert-axis reduce-scatter
            # moves activation-dtype rows (the TP ring's result rounded once) instead of fp32.
            bf16_ep = (
                ep_size > 1
                and tokens % ep_size == 0
                and not decode_replicated_out
                and not inference_mode_forces_decode()
                and bool(getattr(self.config, "moe_prefill_bf16_ep_reduce", False))
                and jnp.dtype(self.dtype).itemsize < 4
            )
            partial = _local_row_windows(
                x2d,
                order,
                positions,
                sort_keys,
                group_sizes,
                is_local,
                combine_weights.astype(jnp.float32),
                expert_ffn,
                window_rows=_deferred_window_rows(total_rows, ep_size, local_ffn_window_rows),
                experts_per_shard=experts_per_shard,
            )
            if shared_kernels is not None:
                # Expert shard s runs the shared expert on rows [s * r, (s + 1) * r). The slice start is clamped so it
                # stays in bounds when tokens % ep != 0; rows it then covers outside its own range are zeroed, so
                # every token is counted by exactly one expert shard.
                rows_per_shard = -(-tokens // ep_size)
                own_start = expert_shard_id * rows_per_shard
                start = jnp.minimum(own_start, tokens - rows_per_shard)
                shared_out = None
                if shared_fused_act is not None:
                    shared_out = _shared_expert_rows_fused(
                        jax.lax.dynamic_slice_in_dim(shared_source, start, rows_per_shard),
                        shared_kernels,
                        shared_fused_act,
                    )
                if shared_out is None:
                    shared_out = _shared_expert_rows(
                        jax.lax.dynamic_slice_in_dim(shared_source, start, rows_per_shard),
                        shared_kernels,
                        shared_combine,
                    )
                if tokens % ep_size:
                    row_ids = start + jnp.arange(rows_per_shard)
                    own = (row_ids >= own_start) & (row_ids < own_start + rows_per_shard)
                    shared_out = jnp.where(own[:, None], shared_out, jnp.zeros((), shared_out.dtype))
                if (
                    not decode_replicated_out
                    and tp_size > 1
                    and tokens % ep_size == 0
                    and (tokens // 2) % rows_per_shard == 0
                    and _ring_reduce_scatter_applies(partial.shape, tensor_axis_name, tp_size, 1)
                ):
                    # The TP ring adds the shared rows to the blocks it reads: the same f32 values as the update
                    # below, without rewriting the [tokens, H] partial.
                    shared_ring_add = (shared_out, start)
                else:
                    current = jax.lax.dynamic_slice_in_dim(partial, start, rows_per_shard)
                    partial = jax.lax.dynamic_update_slice_in_dim(partial, current + shared_out, start, axis=0)
            ep_axes = tuple(expert_axis_name) if isinstance(expert_axis_name, tuple) else (expert_axis_name,)
            if decode_replicated_out:
                # Decode: one small fp32 all-reduce over both axes replaces the default dispatch's TP
                # reduce-scatter, expert-axis psum and output all-gather.
                if (
                    bool(getattr(self.config, "decode_allreduce_bf16_wire", False))
                    and jnp.dtype(self.dtype).itemsize < 4
                ):
                    # ``decode_allreduce_bf16_wire`` (approximate, off by default): reduce activation-dtype partials.
                    partial = partial.astype(self.dtype)
                reduce_axes = tuple(dict.fromkeys((*ep_axes, tensor_axis_name)))
                partial = jax.lax.psum(partial, reduce_axes)
                return partial.astype(self.dtype).reshape(local_batch, local_seq, -1)
            if tp_size > 1:
                # The TP reduction moves the combined [tokens, H] partial in the activation dtype, as the default
                # dispatch does for its top-k-expanded rows; the expert-axis sum stays fp32 like
                # ``replicated_expert_psum_unpermute``. The TP reduction runs as ppermute rings that read the fp32
                # partial in place and send activation-dtype running sums (``_reduce_scatter``).
                partial = _reduce_scatter(
                    partial,
                    tensor_axis_name,
                    tp_size,
                    1,
                    self.dtype if bf16_ep else jnp.float32,
                    wire_dtype=self.dtype,
                    row_add=shared_ring_add,
                )
            if ep_size > 1:
                if (
                    inference_mode_forces_decode()
                    and bool(getattr(self.config, "decode_allreduce_bf16_wire", False))
                    and jnp.dtype(self.dtype).itemsize < 4
                ):
                    partial = partial.astype(self.dtype)
                out = _expert_axis_sum(
                    partial,
                    ep_axes,
                    ep_size,
                    self.dtype,
                    gather_rounded=not inference_mode_forces_decode(),
                    rounded_wire=bf16_ep,
                )
            else:
                out = partial.astype(self.dtype)
            return out.reshape(local_batch, local_seq, -1)

        def _local_expert_dispatch(
            x: jax.Array,
            gate_logits: jax.Array,
            wi_kernel: jax.Array | None,
            wu_kernel: jax.Array | None,
            gate_up_kernel: jax.Array | None,
            wd_kernel: jax.Array,
            *,
            active_select_hook: Callable[..., tuple[jax.Array, jax.Array]] | None = select_hook,
        ) -> jax.Array:
            """Experts-over-tp dispatch (``moe_local_expert_ffn``): this shard's experts over all of its tokens.

            In expert tensor mode the tokens are replicated over the expert axis and every shard owns
            ``n_routed_experts / ep`` full-width experts. Routing (select / refine hooks) runs once on the whole
            dispatch-local block, the expert-load histogram is recorded from expert shard 0 only, and the
            ``output_weights_hook`` adjusts the combine weights exactly as in ``unpermute``. ejkernel's
            ``moe_local_ffn`` (one custom VJP over dropless dynamic row windows; ``moe_chunk_size`` sets its token
            chunk and ``moe_local_ffn_window_rows`` its window, default ``9/8`` of a chunk's expected local rows)
            returns this shard's partial ``[tokens, H]`` sum, which is reduce-scattered over the expert axis on the
            hidden dim (summed in full under the decode-replicated serving scope). The expert intermediates are
            recomputed inside the custom VJP, so the ``mlp_gate`` / ``mlp_up`` / ``mlp_down`` checkpoint names of
            the regular dispatch are not emitted on this path.

            Args:
                x: Shard-local hidden states ``[b_local, s, H]`` (replicated over the expert axis).
                gate_logits: Shard-local normalized gate scores ``[b_local * s, E]``.
                wi_kernel: Local gate kernel ``[E_local, H, M]`` (``None`` with a fused gate-up kernel).
                wu_kernel: Local up kernel ``[E_local, H, M]`` (``None`` with a fused gate-up kernel).
                gate_up_kernel: Local fused ``[E_local, H, 2M]`` kernel (gate half first) or ``None``.
                wd_kernel: Local down kernel ``[E_local, M, H]``.

            Returns:
                ``[b_local, s, H / ep]`` (``H`` when replicated or ``ep == 1``) in ``self.dtype``.
            """
            from easydel.operations import resolve_operation

            local_batch, local_seq, _hd = x.shape
            tokens = local_batch * local_seq
            top_k = self.num_experts_per_tok
            x2d = x.reshape(tokens, HD)
            weights, experts = get_experts_location(
                gate_logits=gate_logits,
                pre_bias_logits=None,
                select_hook=active_select_hook,
                refine_weights_hook=refine_weights_hook,
                num_experts_per_tok=top_k,
            )
            if refine_inputs_hook is not None:
                x2d = refine_inputs_hook(x2d, weights, x.shape)
            expert_shard_id = jax.lax.axis_index(expert_axis_name)
            # Every expert shard sees the same (replicated) routing; keep shard 0's histogram only.
            maybe_record_group_sizes(
                jnp.bincount(jnp.ravel(experts), length=self.n_routed_experts),
                num_experts=self.n_routed_experts,
                layer_idx=layer_idx,
                replica_id=expert_shard_id,
            )
            combine_weights = output_weights_hook(weights) if output_weights_hook is not None else weights
            experts_per_shard = self.n_routed_experts // ep_size
            local_experts = experts.astype(jnp.int32) - expert_shard_id * experts_per_shard
            if gate_up_kernel is not None:
                w_gate, w_up = jnp.split(gate_up_kernel, 2, axis=-1)
            else:
                w_gate, w_up = wi_kernel, wu_kernel
            compute_dtype = x2d.dtype
            chunk_tokens = tokens if moe_chunk_size is None else min(int(moe_chunk_size), tokens)
            window_rows = local_ffn_window_rows
            if window_rows is None:
                window_rows = -(-chunk_tokens * top_k * 9 // (8 * ep_size))
            # ``moe_force_xla_gmm`` keeps this path on XLA too (the Pallas entry warns once where it cannot run).
            local_ffn = resolve_operation("moe_local_ffn", self.config, runtime_dtype=compute_dtype)
            local_ffn_platform = (
                "pallas" if (jax.default_backend() == "tpu" and not self.config.moe_force_xla_gmm) else "xla"
            )
            partial_out = local_ffn(
                x2d,
                combine_weights,
                local_experts,
                w_gate.astype(compute_dtype),
                w_up.astype(compute_dtype),
                wd_kernel.astype(compute_dtype),
                ffn_activation,
                moe_chunk_size,
                window_rows,
                platform=local_ffn_platform,
            )
            if ep_size > 1:
                if local_out_replicated:
                    partial_out = jax.lax.psum(partial_out, expert_axis_name)
                else:
                    partial_out = jax.lax.psum_scatter(partial_out, expert_axis_name, scatter_dimension=1, tiled=True)
            return partial_out.astype(self.dtype).reshape(local_batch, local_seq, -1)

        def _sparse_call_body(
            x: jax.Array,
            gate_logits: jax.Array,
            wi_kernel: jax.Array,
            wu_kernel: jax.Array,
            gate_up_kernel: jax.Array | None,
            wd_kernel: jax.Array,
            wi_bias: jax.Array | None,
            wu_bias: jax.Array | None,
            gate_up_bias: jax.Array | None,
            wd_bias: jax.Array | None,
            post_expert_norm_weight: jax.Array | None = None,
            shared_kernels: SharedExpertKernels | None = None,
            pre_shared_local: jax.Array | None = None,
            post_gate_local: jax.Array | None = None,
            per_expert_scale_local: jax.Array | None = None,
        ):
            """Per-shard fused-MoE body executed under :func:`jax.shard_map`.

            Permutes tokens by expert assignment, runs the three grouped
            matmuls (gate / up / down) with ``ffn_activation`` in between,
            handles inter-shard token redistribution (ring-of-experts or
            ragged all-to-all), and unpermutes the expert outputs back into
            the original token order on each device.

            Args:
                x: Local hidden-state slice of shape ``[B_local, S, H]``.
                gate_logits: Local router logits of shape ``[B_local*S, E]``.
                wi_kernel: Gate kernel of shape ``[E, H, M]``.
                wu_kernel: Up kernel of shape ``[E, H, M]``.
                wd_kernel: Down kernel of shape ``[E, M, H]``.
                wi_bias: Optional gate bias ``[E, H]`` or ``None``.
                wu_bias: Optional up bias ``[E, H]`` or ``None``.
                wd_bias: Optional down bias ``[E, M]`` or ``None``.
                shared_kernels: This TP rank's folded shared-expert shards, or ``None``; only the inference-mode
                    deferred dispatch receives them.

            Returns:
                Per-shard MoE output sharded according to ``output_ps``;
                shape matches the input ``x`` modulo the chosen output
                partition spec.
            """
            batch_size, sequence_length, _ = x.shape
            if gate_logits.ndim == 3:
                gate_logits = gate_logits.reshape(-1, gate_logits.shape[-1])
            active_select_hook = _wrap_select_hook_with_scale(select_hook, per_expert_scale_local)
            if _skip_inner_shard_map and ep_size <= 1:
                expert_shard_id = jnp.int32(0)
            else:
                expert_shard_id = jax.lax.axis_index(expert_axis_name)
            reshaped_group_sizes: jax.Array | None = None

            if gather_expert_weights_over_fsdp:
                # ZeRO-3 gather-at-use: rebuild the ep-local expert block from
                # the fsdp shards once per layer invocation - outside any chunk
                # scan, so chunking never re-gathers per chunk. The all_gather's
                # transpose is a psum_scatter over fsdp, so expert-weight
                # gradients leave the shard_map already sharded like the
                # parameters (optimizer states mirror that sharding).
                fsdp_gather_stages = (
                    _hierarchical_tpu_all_gather_groups(fsdp_size) if jax.default_backend() == "tpu" else None
                )

                def _gather_expert_param(t: jax.Array | None, *, is_bias: bool = False) -> jax.Array | None:
                    """All-gather one expert parameter's fsdp shards: dim 0, or dim 1 of kernels in expert tensor mode.

                    Expert-tensor biases are fsdp-replicated and pass through unchanged. On TPU with
                    ``fsdp_size >= 16``, multi-dimensional kernels use staged ``axis_index_groups``
                    so every backward stage lowers to a native ``reduce-scatter`` instead of an
                    unsharded ``all-reduce``.
                    """
                    if t is None:
                        return None
                    if use_expert_tensor:
                        if is_bias:
                            return t
                        gather_axis = 1
                    else:
                        gather_axis = 0
                    if fsdp_gather_stages is not None and not is_bias and t.ndim >= 2:
                        gathered = t
                        for groups in fsdp_gather_stages:
                            gathered = jax.lax.all_gather(
                                gathered,
                                fsdp_axis_name,
                                axis=gather_axis,
                                axis_index_groups=groups,
                                tiled=True,
                            )
                        return gathered
                    return jax.lax.all_gather(t, fsdp_axis_name, axis=gather_axis, tiled=True)

                wi_kernel = _gather_expert_param(wi_kernel)
                wu_kernel = _gather_expert_param(wu_kernel)
                gate_up_kernel = _gather_expert_param(gate_up_kernel)
                wd_kernel = _gather_expert_param(wd_kernel)
                wi_bias = _gather_expert_param(wi_bias, is_bias=True)
                wu_bias = _gather_expert_param(wu_bias, is_bias=True)
                gate_up_bias = _gather_expert_param(gate_up_bias, is_bias=True)
                wd_bias = _gather_expert_param(wd_bias, is_bias=True)
                post_expert_norm_weight = _gather_expert_param(post_expert_norm_weight, is_bias=True)

            if quant_rule is not None and not use_quantized_ragged_dot:

                def _fake_quant_expert_kernel(t: jax.Array | None, *, tp_sharded_contraction: bool) -> jax.Array | None:
                    """Discretize one stacked expert kernel for quantization-aware training.

                    Stacked expert kernels are ``[experts, contracted, out]``,
                    so axis 1 is contracted and axes 0 and 2 are channelwise:
                    every expert and every output channel keeps its own scale,
                    which is exactly the ``[E, 1, N]`` layout
                    :class:`ParallelMoELinearQuantized` stores for serving.

                    The kernel itself is left to the existing grouped matmul.
                    That is deliberate: the tuned Pallas tiles, the v3 kernel
                    and the XLA ``ragged_dot`` path all keep working unchanged,
                    which is what lets quantization-aware training reach the
                    experts at all - on a large mixture-of-experts model they
                    are the overwhelming majority of the parameters, and they
                    never flow through :class:`ParallelLinear`.

                    Args:
                        t: The stacked expert kernel, or ``None`` when this
                            projection is not in use.
                        tp_sharded_contraction: Whether the contracted axis is
                            split across the tensor-parallel axis. When it is,
                            a purely local calibration would see one shard of
                            a logically single tensor and every rank would
                            derive a different scale, so the statistic is
                            reduced across the axis first.

                    Returns:
                        The discretized kernel, or ``None``.
                    """
                    if t is None:
                        return None
                    return spx.quantization.fake_quant(
                        t,
                        rule=quant_rule,
                        contracting_axes=(1,),
                        is_weight=True,
                        calibration_axis_name=tensor_axis_name if tp_sharded_contraction and tp_size > 1 else None,
                    )

                # Gate/up are column-parallel: tensor parallelism splits their
                # *output* axis, which is channelwise, so each rank already
                # owns whole channels and its local scales are exact. Down is
                # row-parallel: tensor parallelism splits its *contracted*
                # axis, so its calibration needs the collective.
                wi_kernel = _fake_quant_expert_kernel(wi_kernel, tp_sharded_contraction=False)
                wu_kernel = _fake_quant_expert_kernel(wu_kernel, tp_sharded_contraction=False)
                gate_up_kernel = _fake_quant_expert_kernel(gate_up_kernel, tp_sharded_contraction=False)
                wd_kernel = _fake_quant_expert_kernel(wd_kernel, tp_sharded_contraction=True)

            def _mask_dispatch_tail(t: jax.Array, group_sizes: jax.Array) -> jax.Array:
                """Zero rows past ``sum(group_sizes)`` of a dispatch-buffer tensor.

                With ep>1 the expert-sorted buffers keep their full static
                length but only the leading ``sum(group_sizes)`` rows belong to
                this shard's experts; the grouped-matmul kernels never *write*
                the remaining rows - forward or backward - so on TPU that tail
                holds whatever the buffer held, including NaNs (see the ring
                combine note below). The forward is protected (non-ring:
                ``ragged_all_to_all`` sends only the leading rows; ring: the
                explicit ``local_mask``), but the BACKWARD was not:
                ``back_grouped_matmul`` leaves the tail of ``d(x_rows)`` /
                ``d(intermediate)`` unwritten, and the sort-VJP scatter then
                routes that garbage into real token cotangents - the "M3" NaN
                (finite loss, non-finite grads, ep>1 meshes only; the top MoE
                layer's weight grads stay finite while its d(x) is NaN).
                Masking the gmm operands on the valid prefix is a forward
                no-op, and its transpose zeroes exactly those unwritten
                cotangent rows. At ep=1 every row belongs to a group (no
                tail), so this branch is not emitted and the ep=1 graph is
                unchanged.
                """
                if ep_size <= 1 or is_inference_mode():
                    return t
                keep = jnp.arange(t.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes)
                return jnp.where(keep[:, None], t, jnp.zeros_like(t))

            def _expert_ffn(
                x_rows: jax.Array,
                group_sizes: jax.Array,
                selected_experts: jax.Array,
                *,
                tp_reduce: bool = True,
                unread_tail: bool = False,
                packed_down: bool = False,
                expected_rows: int | None = None,
                unwritten_down_tail: bool = False,
                explicit_kernels: tuple[jax.Array | None, ...] | None = None,
                skip_tail_mask: bool = False,
                return_before_down: bool = False,
            ) -> jax.Array:
                """Grouped-matmul expert FFN core over expert-sorted rows.

                Applies gate/up (or fused gate-up) grouped matmuls with their
                biases, the configured activation, the down grouped matmul,
                the TP ``psum_scatter`` reduction, and the down bias - exactly
                the single-pass pipeline between token permutation and the
                combine, shared by the chunked and single-pass dispatch paths.

                Args:
                    x_rows: Expert-sorted token rows ``[rows, H]``.
                    group_sizes: Rows per (shard-local) expert group.
                    selected_experts: Per-row (shard-local) expert ids used
                        for bias gathers.
                    tp_reduce: Apply the TP ``psum_scatter`` here. ``False``
                        returns the unreduced ``[rows, H]`` tp-partial sums so
                        the caller can reduce AFTER the (linear) top-k combine;
                        only valid without a down bias.
                    unread_tail: The caller never reads the down projection's rows past ``sum(group_sizes)``
                        (inference mode only), so they may be left unspecified.
                    packed_down: The caller combines from the int32 paired layout: where the A8 whole-slab
                        Pallas kernel writes it from its epilogue, return :class:`_PackedRows` (same bits).

                Returns:
                    Down-projected rows ``[rows, H // tp_size]`` (``H`` when
                    ``tp_size == 1`` or ``tp_reduce`` is ``False``).
                """

                def _expert_gmm(
                    rows,
                    kernel,
                    *,
                    tp_sharded_contraction: bool = False,
                    activation_bits=None,
                    grouped_platform=None,
                    mask_padding=True,
                    skip_zero_init=False,
                    packed_out=False,
                    fuse_act: str | None = None,
                    fuse_act_params: tuple[float, ...] | None = None,
                ):
                    """Dense bf16 grouped matmul, or - when the kernel is a
                    quantized ``(codes, scales)`` pair from ``kernel_view()`` -
                    the v3 grouped matmul's native quantised-weight path:
                    int8/int4 codes dequantised in-VMEM against per-channel
                    scales (measured 1.9-2.1x over bf16 at decode shapes and
                    1.5x at prefill on v5p; the auto-tiler loses to explicit
                    whole-K/whole-N tiles at MoE shapes, hence the cfg).

                    Under a quantization-aware-training rule that also
                    quantizes activations, and only where the grouped matmul
                    was already going to be XLA's ``ragged_dot``, the whole
                    contraction is handed to the quantized ragged dot so the
                    forward runs in the narrow type and the backward can
                    quantize the cotangent.

                    Args:
                        rows: Expert-sorted token rows.
                        kernel: The stacked expert kernel, or a
                            ``(codes, scales)`` pair for a pre-quantized one.
                        tp_sharded_contraction: Whether the contracted axis is
                            split across the tensor-parallel axis, which makes
                            a purely local calibration see one shard of a
                            logically single tensor.

                    Returns:
                        The projected rows.
                    """
                    if isinstance(rows, _QuantizedRows):
                        from ejkernel.modules import grouped_matmul_channelwise

                        codes, scales = kernel
                        # Platform chosen as for the bf16 rows these codes were quantized from.
                        platform = grouped_platform or _channelwise_grouped_platform(
                            jax.ShapeDtypeStruct(rows.codes.shape, jnp.bfloat16),
                            codes,
                            activation_bits,
                            force_xla=self.config.moe_force_xla_gmm,
                        )
                        return grouped_matmul_channelwise(
                            rows.codes,
                            codes,
                            scales,
                            group_sizes,
                            activation_bits=activation_bits,
                            platform=platform,
                            preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            lhs_scale=rows.scale,
                        )
                    collective_axis = tensor_axis_name if (tp_sharded_contraction and tp_size > 1) else None
                    if use_quantized_ragged_dot and not isinstance(kernel, tuple):
                        return spx.quantization.qragged_dot(
                            rows,
                            kernel,
                            group_sizes,
                            rule=quant_rule,
                            precision=gmm_kws.get("precision"),
                            preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            calibration_axis_name=collective_axis,
                        )
                    if quant_rule is not None and quant_rule.act_qtype is not None:
                        # The kernels were discretized once, up where they are
                        # gathered; the activations have to be done here,
                        # because they only exist inside the dispatch. Without
                        # this an ``act_qtype`` rule would quantize weights and
                        # silently leave activations alone whenever the tuned
                        # kernel keeps us off the quantized ragged dot.
                        rows = spx.quantization.fake_quant(
                            rows,
                            rule=quant_rule,
                            contracting_axes=(rows.ndim - 1,),
                            is_weight=False,
                            calibration_axis_name=collective_axis,
                        )
                    if isinstance(kernel, tuple):
                        codes, scales = kernel
                        if activation_bits is not None:
                            from ejkernel.modules import grouped_matmul_channelwise

                            # ``mask_padding=False`` only from the inference deferred dispatch's down projection,
                            # whose dispatch-tail rows the skip_negative combine never reads.
                            extra = {} if mask_padding else {"mask_padding": False}
                            platform = grouped_platform or _channelwise_grouped_platform(
                                rows,
                                codes,
                                activation_bits,
                                force_xla=self.config.moe_force_xla_gmm,
                            )
                            out_dtype = gmm_kws.get("preferred_element_type", jnp.bfloat16)
                            pair_width = None
                            if packed_out and platform == "pallas" and not mask_padding:
                                from ejkernel.modules import grouped_matmul_channelwise_packed_pair_width

                                if jnp.dtype(out_dtype) == jnp.dtype(jnp.bfloat16) and rows.shape[0] % 32 == 0:
                                    pair_width = grouped_matmul_channelwise_packed_pair_width(
                                        rows.shape[0], codes.shape, codes.dtype, activation_bits=activation_bits
                                    )
                            if pair_width is not None:
                                # ``_local_row_windows`` prefill: the slab epilogue writes the combine's DMA layout.
                                packed = grouped_matmul_channelwise(
                                    rows,
                                    codes,
                                    scales,
                                    group_sizes,
                                    **extra,
                                    activation_bits=activation_bits,
                                    platform=platform,
                                    preferred_element_type=out_dtype,
                                    packed_pair_width=pair_width,
                                )
                                return _PackedRows(packed, int(codes.shape[2]), int(pair_width))
                            return grouped_matmul_channelwise(
                                rows,
                                codes,
                                scales,
                                group_sizes,
                                **extra,
                                activation_bits=activation_bits,
                                platform=platform,
                                preferred_element_type=out_dtype,
                            )
                        n_groups, k_dim, n_dim = codes.shape
                        # Channelwise-int8 codes go through the dedicated w8a8
                        # op (runtime per-row activation quant + exact int32
                        # ragged-dot accumulation). The v3 ``rhs_scale`` path
                        # is a block-float contract: it bakes the scale into
                        # the rhs, which truncates to zero on int8 codes (and
                        # cannot express per-row activation quantization).
                        # Exact dtype check: 4-bit variants also occupy one
                        # byte per element and must stay on the v3 path, which
                        # handles int4 codes+scales natively.
                        if codes.dtype == jnp.int8:
                            from ejkernel.modules import grouped_matmul_w8a8  # pyright: ignore[reportMissingImports]

                            return grouped_matmul_w8a8(
                                rows,
                                codes,
                                scales,
                                group_sizes,
                                preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            )
                        # `moe_force_xla_gmm` is a user-facing override that the
                        # dense branch honours through `gmm_kws`. Re-check it
                        # here or the knob silently applies to dense experts
                        # only, leaving quantized experts on Pallas.
                        on_pallas = jax.default_backend() == "tpu" and not self.config.moe_force_xla_gmm
                        # Explicit whole-K/whole-N tiles beat the auto-tiler by
                        # ~10x at MoE shapes, but Mosaic requires 128-aligned
                        # slice shapes - non-aligned contractions (e.g. a
                        # tp-sharded down projection with local k=192) must
                        # fall back to the auto-tiler.
                        tile_m = _expert_tile_m(expected_rows if expected_rows is not None else rows.shape[0], n_groups)
                        if k_dim % 128 == 0 and n_dim % 128 == 0:
                            cfg = GroupedMatmulConfig(block_m=tile_m, block_k=k_dim, block_n=n_dim)
                        else:
                            # block_k/n=0 sentinel: defer to the v3 kernel's
                            # own tiler, which handles non-aligned contractions.
                            cfg = GroupedMatmulConfig(block_m=tile_m, block_k=0, block_n=0)
                        return grouped_matmul(
                            rows,
                            codes,
                            group_sizes,
                            preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            rhs_scale=scales.reshape(n_groups, 1, 1, n_dim),
                            use_v3=True,
                            platform="pallas" if on_pallas else "xla",
                            cfg=cfg,
                        )
                    if dense_gmm_tile_fallback and not use_quantized_ragged_dot:
                        training_cfg = _training_gmm_config(rows, kernel)
                        if training_cfg is not None:
                            pallas_kws = dict(gmm_kws, cfg=training_cfg)
                            if _training_gmm_uses_pallas_forward(rows.shape[0], kernel.shape, kernel.dtype):
                                return grouped_matmul(rows, kernel, group_sizes, **pallas_kws)
                            return _xla_forward_pallas_backward_gmm(
                                rows,
                                kernel,
                                group_sizes,
                                xla_kws=gmm_kws,
                                pallas_kws=pallas_kws,
                            )
                        if _use_ct_first_dw(rows, kernel):
                            return _xla_ct_first_dw_gmm(rows, kernel, group_sizes, xla_kws=gmm_kws)
                    if (
                        is_inference_mode()
                        and jax.default_backend() == "tpu"
                        and not self.config.moe_force_xla_gmm
                        and not use_quantized_ragged_dot
                        and jnp.dtype(self.dtype) == jnp.bfloat16
                        and not isinstance(kernel, tuple)
                        and not isinstance(rows, _QuantizedRows)
                        and kernel.ndim == 3
                    ):
                        n_groups = int(kernel.shape[0])
                        eff_rows = int(expected_rows) if expected_rows is not None else int(rows.shape[0])
                        rows_per_expert = eff_rows // max(1, n_groups)
                        # On TPU v6e (256x256 MXU), XLA's native ragged_dot beats
                        # Pallas grouped_matmulv3 by 1.12x-1.39x on large BF16 prefill
                        # batches (e.g. 4096 rows / 16 experts = 256 rows/exp).
                        if (
                            fuse_act is None
                            and _is_tpu_v6_or_newer()
                            and int(rows.shape[0]) >= 2048
                            and rows_per_expert >= 128
                        ):
                            return grouped_matmul(
                                rows,
                                kernel,
                                group_sizes,
                                preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                                platform="xla",
                            )
                        tile_m = _expert_tile_m(eff_rows, n_groups)
                        v3_cfg = GroupedMatmulConfig(block_m=tile_m, block_k=0, block_n=0)
                        v3_extra = {"fuse_act_params": fuse_act_params} if fuse_act_params is not None else {}
                        return grouped_matmul(
                            rows,
                            kernel,
                            group_sizes,
                            preferred_element_type=gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            use_v3=True,
                            platform="pallas",
                            cfg=v3_cfg,
                            fuse_act=fuse_act,
                            zero_initialize=mask_padding and not skip_zero_init,
                            **v3_extra,
                        )
                    if fuse_act is not None and jax.default_backend() == "gpu":
                        return grouped_matmul(rows, kernel, group_sizes, fuse_act=fuse_act, **gmm_kws)
                    return grouped_matmul(rows, kernel, group_sizes, **gmm_kws)

                eff_wi, eff_wu, eff_gup, eff_wd = (
                    explicit_kernels
                    if explicit_kernels is not None
                    else (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel)
                )
                if not isinstance(x_rows, _QuantizedRows) and not skip_tail_mask:
                    # Pre-quantized rows are masked by the A8 entry itself (codes 0, scale 1 past sum(group_sizes)).
                    x_rows = _mask_dispatch_tail(x_rows, group_sizes)
                used_fused_gate_up_act = False
                if eff_gup is not None:
                    prefer_xla_v6_prefill = (
                        _is_tpu_v6_or_newer()
                        and is_inference_mode()
                        and not isinstance(eff_gup, tuple)
                        and not isinstance(x_rows, _QuantizedRows)
                        and eff_gup.ndim == 3
                        and int(x_rows.shape[0]) >= 2048
                        and (int(expected_rows) if expected_rows is not None else int(x_rows.shape[0]))
                        // max(1, int(eff_gup.shape[0]))
                        >= 128
                    )
                    can_fuse_gate_up_act = (
                        fused_gmm_act in ("silu", "gelu", "swigluoai", "situ")
                        and not prefer_xla_v6_prefill
                        and is_inference_mode()
                        and jax.default_backend() == "tpu"
                        and not self.config.moe_force_xla_gmm
                        and not use_quantized_ragged_dot
                        and jnp.dtype(self.dtype) == jnp.bfloat16
                        and gate_up_bias is None
                        and not isinstance(eff_gup, tuple)
                        and not isinstance(x_rows, _QuantizedRows)
                        and eff_gup.ndim == 3
                        and int(eff_gup.shape[2]) % 256 == 0
                    )
                    gpu_gup_fuse_act: str | None = None
                    if direct_clamped_swiglu_limit is not None:
                        gpu_gup_fuse_act = f"clamped_swiglu:{float(direct_clamped_swiglu_limit)!r}"
                    elif fused_gmm_act == "silu":
                        gpu_gup_fuse_act = "swiglu"
                    elif fused_gmm_act == "gelu":
                        gpu_gup_fuse_act = "geglu"
                    can_fuse_gate_up_act_gpu = (
                        gpu_gup_fuse_act is not None
                        and jax.default_backend() == "gpu"
                        and not self.config.moe_force_xla_gmm
                        and not use_quantized_ragged_dot
                        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                        and gate_up_grouped_platform in (None, "auto", "cute", "triton", "tilelang")
                        and jnp.dtype(self.dtype) in (jnp.bfloat16, jnp.float16)
                        and gate_up_bias is None
                        and not isinstance(eff_gup, tuple)
                        and not isinstance(x_rows, _QuantizedRows)
                        and eff_gup.ndim == 3
                        and int(eff_gup.shape[2]) % 2 == 0
                    )
                    if can_fuse_gate_up_act:
                        intermediate_layer = _expert_gmm(
                            x_rows,
                            eff_gup,
                            activation_bits=gate_up_activation_bits,
                            grouped_platform=gate_up_grouped_platform,
                            mask_padding=False,
                            fuse_act=fused_gmm_act,
                            fuse_act_params=fused_gmm_act_params,
                        )
                        intermediate_layer = checkpoint_name(intermediate_layer, "mlp_gate_up")
                        used_fused_gate_up_act = True
                    elif can_fuse_gate_up_act_gpu:
                        intermediate_layer = _expert_gmm(
                            x_rows,
                            eff_gup,
                            activation_bits=gate_up_activation_bits,
                            grouped_platform=gate_up_grouped_platform,
                            mask_padding=False,
                            fuse_act=gpu_gup_fuse_act,
                        )
                        intermediate_layer = checkpoint_name(intermediate_layer, "mlp_gate_up")
                        if not skip_tail_mask:
                            intermediate_layer = _mask_dispatch_tail(intermediate_layer, group_sizes)
                        used_fused_gate_up_act = True
                    else:
                        layer_gate_up = _expert_gmm(
                            x_rows,
                            eff_gup,
                            activation_bits=gate_up_activation_bits,
                            grouped_platform=gate_up_grouped_platform,
                            mask_padding=not is_inference_mode(),
                        )
                        layer_gate_up = checkpoint_name(layer_gate_up, "mlp_gate_up")
                        if gate_up_bias is not None:
                            layer_gate_up = layer_gate_up + gate_up_bias[selected_experts]
                        if not skip_tail_mask:
                            layer_gate_up = _mask_dispatch_tail(layer_gate_up, group_sizes)
                        layer_w0, layer_w1 = jnp.split(layer_gate_up, 2, axis=-1)
                else:
                    dual_gated_act_gpu: str | None = None
                    dual_gated_limit_gpu: float | None = None
                    if direct_clamped_swiglu_limit is not None:
                        dual_gated_act_gpu = "clamped_swiglu"
                        dual_gated_limit_gpu = direct_clamped_swiglu_limit
                    elif fused_gmm_act in ("silu", "gelu"):
                        dual_gated_act_gpu = "swiglu" if fused_gmm_act == "silu" else "geglu"
                    can_fuse_dual_gated_gpu = (
                        eff_wu is not None
                        and dual_gated_act_gpu is not None
                        and is_inference_mode()
                        and jax.default_backend() == "gpu"
                        and not self.config.moe_force_xla_gmm
                        and not use_quantized_ragged_dot
                        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                        and wi_grouped_platform in (None, "auto", "triton", "tilelang")
                        and wu_grouped_platform in (None, "auto", "triton", "tilelang")
                        and jnp.dtype(self.dtype) in (jnp.bfloat16, jnp.float16)
                        and wi_bias is None
                        and wu_bias is None
                        and not isinstance(eff_wi, tuple)
                        and not isinstance(eff_wu, tuple)
                        and not isinstance(x_rows, _QuantizedRows)
                        and eff_wi.ndim == 3
                        and eff_wu.ndim == 3
                        and eff_wi.shape == eff_wu.shape
                        and jnp.dtype(x_rows.dtype) == jnp.dtype(eff_wi.dtype) == jnp.dtype(eff_wu.dtype)
                        and int(x_rows.shape[0]) > 0
                        and int(eff_wi.shape[0]) <= 65535
                        and int(group_sizes.shape[0]) >= int(eff_wi.shape[0])
                    )
                    can_fuse_ungated_gpu = (
                        eff_wu is None
                        and fused_gmm_act in ("relu2", "silu")
                        and jax.default_backend() == "gpu"
                        and not self.config.moe_force_xla_gmm
                        and not use_quantized_ragged_dot
                        and jnp.dtype(self.dtype) in (jnp.bfloat16, jnp.float16)
                        and wi_bias is None
                        and not isinstance(eff_wi, tuple)
                        and not isinstance(x_rows, _QuantizedRows)
                        and eff_wi.ndim == 3
                    )
                    if can_fuse_dual_gated_gpu:
                        dual_out = _try_gpu_dual_gated_gmm(
                            x_rows,
                            eff_wi,
                            eff_wu,
                            group_sizes,
                            fuse_act=dual_gated_act_gpu,
                            act_limit=dual_gated_limit_gpu,
                            out_dtype=self.dtype,
                        )
                        if dual_out is not None:
                            intermediate_layer = checkpoint_name(dual_out, "mlp_gate_up")
                            if not skip_tail_mask:
                                intermediate_layer = _mask_dispatch_tail(intermediate_layer, group_sizes)
                            used_fused_gate_up_act = True
                    if not used_fused_gate_up_act and can_fuse_ungated_gpu:
                        intermediate_layer = _expert_gmm(
                            x_rows,
                            eff_wi,
                            activation_bits=wi_activation_bits,
                            grouped_platform=wi_grouped_platform,
                            fuse_act=fused_gmm_act,
                        )
                        intermediate_layer = checkpoint_name(intermediate_layer, "mlp_gate")
                        if not skip_tail_mask:
                            intermediate_layer = _mask_dispatch_tail(intermediate_layer, group_sizes)
                        used_fused_gate_up_act = True
                    elif not used_fused_gate_up_act:
                        layer_w0 = _expert_gmm(
                            x_rows,
                            eff_wi,
                            activation_bits=wi_activation_bits,
                            grouped_platform=wi_grouped_platform,
                        )

                        layer_w0 = checkpoint_name(layer_w0, "mlp_gate")
                        if wi_bias is not None:
                            layer_w0 = layer_w0 + wi_bias[selected_experts]
                        if not skip_tail_mask:
                            layer_w0 = _mask_dispatch_tail(layer_w0, group_sizes)

                        if eff_wu is None:
                            # Ungated experts (``gated=False``, validated at entry): a single up projection.
                            layer_w1 = None
                        else:
                            layer_w1 = _expert_gmm(
                                x_rows,
                                eff_wu,
                                activation_bits=wu_activation_bits,
                                grouped_platform=wu_grouped_platform,
                            )

                            layer_w1 = checkpoint_name(layer_w1, "mlp_up")
                            if wu_bias is not None:
                                layer_w1 = layer_w1 + wu_bias[selected_experts]
                            if not skip_tail_mask:
                                layer_w1 = _mask_dispatch_tail(layer_w1, group_sizes)

                if not used_fused_gate_up_act:
                    intermediate_layer = ffn_activation(layer_w0, layer_w1)
                    if not skip_tail_mask:
                        intermediate_layer = _mask_dispatch_tail(intermediate_layer, group_sizes)

                if return_before_down:
                    return intermediate_layer

                intermediate_output = _expert_gmm(
                    intermediate_layer,
                    eff_wd,
                    tp_sharded_contraction=True,
                    activation_bits=wd_activation_bits,
                    grouped_platform=wd_grouped_platform,
                    # ``_local_row_windows`` (inference only): its skip_negative combine reads only routed rows, so
                    # the A8 slab kernel may write the output dtype itself and skip the tail mask + cast pass, and
                    # dense BF16 grouped_matmulv3 skips zero-initializing its unwritten dispatch tail.
                    mask_padding=not (unread_tail and is_inference_mode()),
                    skip_zero_init=unwritten_down_tail and is_inference_mode(),
                    packed_out=packed_down and unread_tail and is_inference_mode() and not tp_reduce,
                )
                if isinstance(intermediate_output, _PackedRows):
                    return intermediate_output
                intermediate_output = checkpoint_name(intermediate_output, "mlp_down")

                # TP reduction: psum_scatter to shard output across TP on hidden dimension
                # This matches output_ps = [DP, EMPTY, TP]
                if not tp_reduce:
                    if wd_bias is not None:
                        raise ValueError("Deferring the MoE TP reduction requires a bias-free down projection.")
                    if post_expert_norm_weight is not None:
                        raise ValueError("Deferring the MoE TP reduction is incompatible with post_expert_norm_weight.")
                    return intermediate_output
                if post_expert_norm_weight is not None:
                    # Per-expert RMSNorm is nonlinear across the hidden dimension and
                    # therefore requires the full hidden vector before normalization.
                    if tp_size > 1:
                        intermediate_output = jax.lax.psum(intermediate_output, tensor_axis_name)
                    if wd_bias is not None:
                        full_wd_bias = (
                            jax.lax.all_gather(wd_bias, tensor_axis_name, axis=-1, tiled=True)
                            if tp_size > 1
                            else wd_bias
                        )
                        intermediate_output = intermediate_output + full_wd_bias[selected_experts]
                    # Zero unwritten Pallas GMM tail rows before and after RMSNorm so
                    # uninitialized tails cannot produce 0 * NaN gradients or poison
                    # d_post_expert_norm_weight via clamped sentinel expert indices.
                    intermediate_output = _mask_dispatch_tail(intermediate_output, group_sizes)
                    intermediate_output = apply_expert_rms_norm(
                        intermediate_output,
                        post_expert_norm_weight,
                        selected_experts,
                        eps=post_expert_norm_eps,
                    )
                    intermediate_output = _mask_dispatch_tail(intermediate_output, group_sizes)
                    if tp_size > 1:
                        local_hd = intermediate_output.shape[-1] // tp_size
                        start = jax.lax.axis_index(tensor_axis_name) * local_hd
                        intermediate_output = jax.lax.dynamic_slice_in_dim(intermediate_output, start, local_hd, axis=-1)
                    return intermediate_output
                if tp_size > 1:
                    intermediate_output = jax.lax.psum_scatter(
                        intermediate_output,
                        tensor_axis_name,
                        scatter_dimension=1,
                        tiled=True,
                    )

                if wd_bias is not None:
                    intermediate_output = intermediate_output + wd_bias[selected_experts]
                return intermediate_output

            def _dispatch_ep_batch(x: jax.Array, gate_logits: jax.Array) -> jax.Array:
                """MaxText-style "ep carries batch" dispatch (``moe_ep_carries_batch``).

                The token batch is sharded over ep as well, so each shard
                permutes only its own ``B/(dp*fsdp*ep)`` tokens and the
                tokens travel to their expert-owning shard:

                1. ``permute`` sorts the local rows by *global* expert id, so
                   each destination shard's rows are contiguous.
                2. One ``all_gather`` of the per-expert group sizes yields the
                   global routing table; folding it gives the ``[ep, ep]``
                   traffic matrix for both all-to-all directions.
                3. DISPATCH ``ragged_all_to_all`` moves rows into a worst-case
                   sized receive buffer (see
                   :func:`ep_batch_receive_buffer_rows`); its output is
                   ``checkpoint_name``-tagged ``"moe_dispatch"`` so remat
                   policies can save it instead of replaying the collective.
                4. ``local_permute`` re-sorts the received rows by local
                   expert id; the valid rows form the leading prefix, the
                   buffer slack is a zero/garbage tail that every grouped
                   matmul masks away (``_mask_dispatch_tail``) - on TPU the
                   kernels never write rows past ``sum(group_sizes)``, so the
                   tail must be assumed garbage in forward AND backward.
                5. ``_expert_ffn`` (optionally chunk-scanned over the received
                   rows when ``moe_chunk_size`` is set - the a2a stays outside
                   the scan) computes the expert outputs.
                6. Local unsort + COMBINE ``ragged_all_to_all`` (the transposed
                   traffic matrix) returns each row to its home shard at its
                   original sorted position; tagged ``"moe_combine"``.
                7. ``unpermute`` restores token order and applies the top-k
                   combine weights.

                Args:
                    x: Local hidden-state block ``[B_local, S, H]`` (batch
                        sharded over dp, fsdp AND ep).
                    gate_logits: Local normalized gate scores
                        ``[B_local*S, E]``.

                Returns:
                    Combined per-token outputs ``[B_local, S, H // tp_size]``.
                """
                local_expert_size = self.n_routed_experts // ep_size

                def _mask_row_tail(t: jax.Array, valid_rows: jax.Array) -> jax.Array:
                    """Zero rows past the valid prefix of a receive-sized buffer.

                    Forward no-op (the tail is already zero on backends that
                    honor the a2a/gmm zero-fill), but its transpose zeroes the
                    corresponding cotangent rows - on TPU the unwritten tails
                    of ``ragged_all_to_all`` transposes and grouped-matmul
                    backward outputs hold garbage that the sort/scatter
                    transposes would otherwise route into real token
                    cotangents (the 8ef1ddb9 "M3" NaN class).
                    """
                    if is_inference_mode():
                        return t
                    keep = jnp.arange(t.shape[0], dtype=jnp.int32) < valid_rows
                    return jnp.where(keep[:, None], t, jnp.zeros_like(t))

                def _run_ep_ffn(
                    x_sorted: jax.Array,
                    local_group_sizes: jax.Array,
                    local_sorted_experts: jax.Array,
                    recv_rows: int,
                    *,
                    skip_tail_mask: bool,
                ) -> jax.Array:
                    if moe_chunk_size is None:
                        return _expert_ffn(
                            x_sorted,
                            local_group_sizes,
                            local_sorted_experts,
                            unread_tail=True,
                            skip_tail_mask=skip_tail_mask,
                        )
                    # Chunk-scan over the *received* rows: the dispatch a2a is
                    # already done, so the scan only bounds grouped-matmul
                    # live buffers. Group boundaries per chunk come from the
                    # cumulative group offsets (exact, and rows past the valid
                    # prefix fall outside every group automatically).
                    chunk_rows = int(moe_chunk_size) * self.num_experts_per_tok
                    num_chunks = -(-recv_rows // chunk_rows)
                    padded_rows = num_chunks * chunk_rows
                    x_p = (
                        x_sorted
                        if padded_rows == recv_rows
                        else jnp.pad(x_sorted, ((0, padded_rows - recv_rows), (0, 0)))
                    )
                    ids_p = (
                        local_sorted_experts
                        if padded_rows == recv_rows
                        else jnp.pad(
                            local_sorted_experts,
                            (0, padded_rows - recv_rows),
                            constant_values=local_expert_size - 1,
                        )
                    )
                    group_ends = jnp.cumsum(local_group_sizes)
                    group_starts = group_ends - local_group_sizes
                    x_chunks = x_p.reshape(num_chunks, chunk_rows, HD)
                    id_chunks = ids_p.reshape(num_chunks, chunk_rows)
                    chunk_offsets = jnp.arange(num_chunks, dtype=group_ends.dtype) * chunk_rows

                    def _ep_chunk_body(chunk_inputs: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                        """Run ``_expert_ffn`` on one contiguous row chunk."""
                        x_c, ids_c, c0 = chunk_inputs
                        gs_c = chunk_group_sizes(group_starts, group_ends, c0, chunk_rows)
                        return _expert_ffn(x_c, gs_c, ids_c)

                    inter_chunks = _anchored_chunk_map(_ep_chunk_body, (x_chunks, id_chunks, chunk_offsets))
                    inter = inter_chunks.reshape(padded_rows, -1)
                    if padded_rows != recv_rows:
                        inter = inter[:recv_rows]
                    return inter

                use_gpu_ep_all_to_all = (
                    jax.default_backend() in ("gpu", "cuda")
                    and ep_size > 1
                    and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                )
                if use_gpu_ep_all_to_all:
                    # On NVIDIA GPUs (JAX 0.11.2 / NVLink-5), ``ragged_all_to_all``
                    # drops to ~15 GB/s whereas fixed-shape ``jax.lax.all_to_all``
                    # sustains 300-450 GB/s (~20x faster) in both forward and VJP.
                    # Pack local routed tokens into fixed ``[ep * cap_per_peer, H]``
                    # peer slots (fused with permute), exchange via ``all_to_all``,
                    # compact locally via ``moe_route_sort`` + ``moe_row_gather``,
                    # run CuTe GMM, unsort, combine via ``all_to_all``, and fuse
                    # unpack + weighted unpermute.
                    local_tokens = int(x.shape[0]) * int(x.shape[1])
                    ep_cap_factor = (
                        getattr(self.config, "moe_ep_capacity_factor", 1.5) if not is_inference_mode() else None
                    )
                    cap_per_peer = ep_batch_all_to_all_peer_capacity(
                        local_tokens,
                        self.num_experts_per_tok,
                        ep_size,
                        local_expert_size,
                        capacity_factor=ep_cap_factor,
                    )
                    recv_rows = ep_size * cap_per_peer
                    (
                        send_buf,
                        sorted_selected_experts,
                        inverse_selected_experts,
                        weights,
                        clipped_group_sizes,
                        pack_src_idx,
                        pack_valid,
                        unpack_slot_idx,
                        unpack_valid,
                    ) = ep_permute_and_pack(
                        inputs=x,
                        gate_logits=gate_logits,
                        ep_size=ep_size,
                        local_expert_size=local_expert_size,
                        cap_per_peer=cap_per_peer,
                        num_experts_per_tok=self.num_experts_per_tok,
                        num_experts=self.n_routed_experts,
                        dtype=self.dtype,
                        layer_idx=layer_idx,
                        select_hook=active_select_hook,
                        refine_weights_hook=refine_weights_hook,
                        refine_inputs_hook=refine_inputs_hook,
                        scale_replicated_inputs=scale_replicated_inputs,
                        record_replica_id=(
                            jax.lax.axis_index(tensor_axis_name)
                            if ep_carries_batch
                            else expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name)
                        ),
                        row_gather_kernel=row_gather_kernel,
                    )
                    global_group_sizes = jax.lax.all_gather(clipped_group_sizes, axis_name=expert_axis_name)
                    x = jax.lax.all_to_all(
                        send_buf,
                        axis_name=expert_axis_name,
                        split_axis=0,
                        concat_axis=0,
                        tiled=True,
                    )

                    expert_indices, local_group_sizes = build_ep_all_to_all_recv_expert_indices(
                        global_group_sizes,
                        ep_size,
                        local_expert_size,
                        expert_shard_id,
                        cap_per_peer,
                    )
                    valid_rows = jnp.sum(local_group_sizes)
                    route_sorted = (
                        _try_gpu_moe_route_sort(expert_indices, local_expert_size)
                        if (row_gather_kernel is None or row_gather_kernel)
                        else None
                    )
                    if route_sorted is not None:
                        local_sorted_indices, local_inv_indices, _ = route_sorted
                    else:
                        local_sorted_indices = jnp.argsort(expert_indices).astype(jnp.int32)
                        local_inv_indices = _inverse_permutation(local_sorted_indices)
                    recv_valid = expert_indices < jnp.asarray(local_expert_size, dtype=expert_indices.dtype)

                    # Tag compact non-differentiable receive-side int32/bool routing maps
                    # as ``moe_route_meta`` (send-side maps are already tagged inside
                    # ``ep_permute_and_pack``) so selective remat policies never replay the
                    # latency-bound ``all_gather(clipped_group_sizes)`` barrier, local
                    # ``moe_route_sort``, or recv-index cumsums in backward.
                    if not is_inference_mode():
                        local_group_sizes = checkpoint_name(local_group_sizes, "moe_route_meta")
                        valid_rows = checkpoint_name(valid_rows, "moe_route_meta")
                        local_sorted_indices = checkpoint_name(local_sorted_indices, "moe_route_meta")
                        local_inv_indices = checkpoint_name(local_inv_indices, "moe_route_meta")
                        recv_valid = checkpoint_name(recv_valid, "moe_route_meta")

                    x = ep_local_sort_masked(
                        x,
                        local_sorted_indices,
                        valid_rows,
                        local_inv_indices,
                        recv_valid,
                        row_gather_kernel=row_gather_kernel,
                    )
                    # Tag AFTER ``ep_local_sort_masked`` so saving ``moe_dispatch`` eliminates
                    # replay of BOTH ``dispatch all_to_all`` AND ``ep_local_sort_masked`` /
                    # ``ep_permute_and_pack`` forward gathers at 0.00 GiB extra HBM.
                    x = checkpoint_name(x, "moe_dispatch")
                    local_sorted_experts = expert_indices[local_sorted_indices]

                    # ``ep_local_sort_masked`` and ``ep_local_unsort_masked`` hermetically seal
                    # ``[0, valid_rows)`` in both forward and backward (skipping unwritten tail
                    # rows via ``skip_negative=True`` / masked gather), so all five intermediate
                    # ``_mask_dispatch_tail`` passes and the trailing ``_mask_row_tail`` pass
                    # are redundant when no bias, post-expert norm, or quantized weight reads
                    # tail rows.
                    hermetic_prefix_seal = (
                        wi_bias is None
                        and wu_bias is None
                        and gate_up_bias is None
                        and wd_bias is None
                        and post_expert_norm_weight is None
                        and quant_rule is None
                        and not use_quantized_ragged_dot
                        and not isinstance(gate_up_kernel, tuple)
                        and not isinstance(wi_kernel, tuple)
                        and not isinstance(wu_kernel, tuple)
                        and not isinstance(wd_kernel, tuple)
                    )
                    can_fuse_ep_down_combine = (
                        not is_inference_mode()
                        and moe_chunk_size is None
                        and tp_size == 1
                        and post_expert_norm_weight is None
                        and wd_bias is None
                        and quant_rule is None
                        and not use_quantized_ragged_dot
                        and not dense_gmm_tile_fallback
                        and wd_grouped_platform is None
                        and gmm_kws.get("cfg") is None
                        and wd_kernel is not None
                        and not isinstance(wd_kernel, tuple)
                        and wd_kernel.ndim == 3
                    )
                    if can_fuse_ep_down_combine:
                        can_fuse_ep_relu2_bwd = (
                            jax.default_backend() == "gpu"
                            and hermetic_prefix_seal
                            and not gated
                            and gate_up_kernel is None
                            and wu_kernel is None
                            and wi_kernel is not None
                            and not isinstance(wi_kernel, tuple)
                            and not isinstance(x, _QuantizedRows)
                            and wi_kernel.ndim == 3
                            and wi_bias is None
                            and wi_grouped_platform is None
                            and fused_gmm_act == "relu2"
                            and not self.config.moe_force_xla_gmm
                            and jnp.dtype(self.dtype) == jnp.bfloat16
                            and jnp.dtype(x.dtype) == jnp.bfloat16
                            and jnp.dtype(wi_kernel.dtype) == jnp.bfloat16
                            and jnp.dtype(wd_kernel.dtype) == jnp.bfloat16
                            and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                            and _grouped_matmul_down_bwd_supports_dh_act_bwd()
                        )
                        if can_fuse_ep_relu2_bwd:
                            intermediate_layer = _grouped_matmul_relu2_prefused_bwd(
                                x,
                                wi_kernel,
                                local_group_sizes,
                                gmm_kws.get("preferred_element_type", jnp.bfloat16),
                                gmm_kws.get("precision"),
                                gmm_kws.get("platform"),
                            )
                            intermediate_layer = checkpoint_name(intermediate_layer, "mlp_gate")
                            intermediate_layer = checkpoint_name(intermediate_layer, "moe_up_fwd")
                            ep_down_dh_act_bwd: str | None = "relu2"
                        else:
                            intermediate_layer = _expert_ffn(
                                x,
                                local_group_sizes,
                                local_sorted_experts,
                                return_before_down=True,
                                unread_tail=True,
                                skip_tail_mask=hermetic_prefix_seal,
                            )
                            ep_down_dh_act_bwd = None
                        return _fused_ep_down_gmm_combine_unpermute(
                            intermediate_layer,
                            wd_kernel,
                            weights,
                            local_group_sizes,
                            valid_rows,
                            local_sorted_indices.astype(jnp.int32),
                            local_inv_indices.astype(jnp.int32),
                            recv_valid,
                            sorted_selected_experts.astype(jnp.int32),
                            inverse_selected_experts.astype(jnp.int32),
                            pack_src_idx.astype(jnp.int32),
                            pack_valid,
                            unpack_slot_idx.astype(jnp.int32),
                            unpack_valid,
                            expert_axis_name,
                            batch_size,
                            sequence_length,
                            self.num_experts_per_tok,
                            self.dtype,
                            gmm_kws.get("preferred_element_type", jnp.bfloat16),
                            gmm_kws.get("precision"),
                            gmm_kws.get("platform"),
                            row_gather_kernel,
                            output_weights_hook,
                            ep_down_dh_act_bwd,
                        )

                    intermediate = _run_ep_ffn(
                        x,
                        local_group_sizes,
                        local_sorted_experts,
                        recv_rows,
                        skip_tail_mask=hermetic_prefix_seal,
                    )
                    if not hermetic_prefix_seal:
                        intermediate = _mask_row_tail(intermediate, valid_rows)
                    local_output = ep_local_unsort_masked(
                        intermediate,
                        local_inv_indices,
                        recv_valid,
                        local_sorted_indices,
                        valid_rows,
                        row_gather_kernel=row_gather_kernel,
                    )

                    combined = jax.lax.all_to_all(
                        local_output,
                        axis_name=expert_axis_name,
                        split_axis=0,
                        concat_axis=0,
                        tiled=True,
                    )
                    combined = checkpoint_name(combined, "moe_combine")

                    return ep_unpack_and_unpermute(
                        combined,
                        sorted_selected_experts,
                        inverse_selected_experts,
                        weights,
                        pack_src_idx,
                        pack_valid,
                        unpack_slot_idx,
                        unpack_valid,
                        batch_size=batch_size,
                        sequence_length=sequence_length,
                        num_experts_per_tok=self.num_experts_per_tok,
                        dtype=self.dtype,
                        weight_modif_fn=output_weights_hook,
                        row_gather_kernel=row_gather_kernel,
                    )

                x, sorted_selected_experts, weights, group_sizes, _selected_experts, inverse_selected_experts = permute(
                    inputs=x,
                    gate_logits=gate_logits,
                    pre_bias_logits=None,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    roll_to_expert_id=None,
                    num_experts_per_tok=self.num_experts_per_tok,
                    num_experts=self.n_routed_experts,
                    dtype=self.dtype,
                    select_hook=active_select_hook,
                    refine_weights_hook=refine_weights_hook,
                    refine_inputs_hook=refine_inputs_hook,
                    scale_replicated_inputs=scale_replicated_inputs,
                    layer_idx=layer_idx,
                    record_replica_id=(
                        jax.lax.axis_index(tensor_axis_name)
                        if ep_carries_batch
                        else expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name)
                    ),
                    return_inverse=True,
                )
                local_rows = x.shape[0]  # B_local * S * k
                local_tokens = local_rows // self.num_experts_per_tok

                # One all_gather feeds both the [ep, ep] traffic matrix and
                # local_permute's per-source group layout.
                raw_global_group_sizes = jax.lax.all_gather(group_sizes, axis_name=expert_axis_name)
                ep_cap_factor = (
                    getattr(self.config, "moe_ep_capacity_factor", 1.5)
                    if (jax.default_backend() in ("gpu", "cuda") and ep_size > 1 and not is_inference_mode())
                    else None
                )
                recv_rows = ep_batch_receive_buffer_rows(
                    local_tokens,
                    self.num_experts_per_tok,
                    ep_size,
                    local_expert_size,
                    capacity_factor=ep_cap_factor,
                )
                global_group_sizes = (
                    clip_ep_group_sizes(raw_global_group_sizes, ep_size, local_expert_size, recv_rows)
                    if ep_cap_factor is not None
                    else raw_global_group_sizes
                )
                raw_all_shards_group_sizes = build_ep_traffic_matrix(raw_global_group_sizes, ep_size, local_expert_size)
                all_shards_group_sizes = (
                    build_ep_traffic_matrix(global_group_sizes, ep_size, local_expert_size)
                    if ep_cap_factor is not None
                    else raw_all_shards_group_sizes
                )

                in_off, send_sz, out_off, recv_sz = get_all_to_all_params(
                    all_shards_group_sizes,
                    expert_shard_id,
                    ep_size,
                    is_batch_sharded=True,
                    is_dispatch=True,
                    raw_all_shards_group_sizes=raw_all_shards_group_sizes,
                )
                recv_buf = jnp.zeros((recv_rows, HD), dtype=x.dtype)
                x = jax.lax.ragged_all_to_all(
                    x,
                    recv_buf,
                    in_off,
                    send_sz,
                    out_off,
                    recv_sz,
                    axis_name=expert_axis_name,
                )
                x = checkpoint_name(x, "moe_dispatch")

                use_valid_prefix_kernel = (
                    ep_size >= 2
                    and row_gather_kernel is not False
                    and moe_chunk_size is None
                    and row_gather_valid_prefix_unsupported_reason(x, out_hidden=HD // tp_size) is None
                )
                # When both local_permute and local_unsort use the prefix-bounded row-gather
                # kernel (and neither biases, post-expert RMSNorm, nor quantization read/scatter
                # tail rows), rows at or past ``valid_rows`` are never read in forward or backward:
                # grouped_matmul forward/backward and elementwise ffn_activation are strictly
                # row-local on ``[0, valid_rows)``, and transposed_grouped_matmul masks both operands
                # via ``lax.select`` before the MXU dot. Skip the five redundant full-buffer tail
                # masks in that sealed regime.
                hermetic_prefix_seal = (
                    use_valid_prefix_kernel
                    and wi_bias is None
                    and wu_bias is None
                    and gate_up_bias is None
                    and wd_bias is None
                    and post_expert_norm_weight is None
                    and quant_rule is None
                    and not use_quantized_ragged_dot
                    and not isinstance(gate_up_kernel, tuple)
                    and not isinstance(wi_kernel, tuple)
                    and not isinstance(wu_kernel, tuple)
                    and not isinstance(wd_kernel, tuple)
                )

                x, local_sorted_indices, local_group_sizes, local_sorted_experts, local_inv_indices = local_permute(
                    x,
                    global_group_sizes,
                    local_expert_size,
                    shard_index=expert_shard_id,
                    is_offset=False,
                    use_custom_sort_vjp=True,
                    use_valid_prefix_kernel=use_valid_prefix_kernel,
                    return_inverse=True,
                )
                valid_rows = jnp.sum(local_group_sizes)

                intermediate = _run_ep_ffn(
                    x,
                    local_group_sizes,
                    local_sorted_experts,
                    recv_rows,
                    skip_tail_mask=hermetic_prefix_seal,
                )

                # Mask the gmm output tail before the unsort moves it around,
                # and the unsorted buffer before the combine reads from it
                # (skipped when the valid-prefix kernel hermetically seals [0, valid_rows)).
                local_unsort_indices = (
                    local_inv_indices if local_inv_indices is not None else jnp.argsort(local_sorted_indices)
                )
                if use_valid_prefix_kernel:
                    if not hermetic_prefix_seal:
                        intermediate = _mask_row_tail(intermediate, valid_rows)
                    local_output = sort_activations_valid_prefix(
                        intermediate,
                        local_unsort_indices,
                        valid_rows,
                        inverse_indices=local_sorted_indices,
                    )
                else:
                    intermediate = _mask_row_tail(intermediate, valid_rows)
                    local_output = sort_activations(
                        intermediate, local_unsort_indices, True, inverse_indices=local_sorted_indices
                    )
                    local_output = _mask_row_tail(local_output, valid_rows)

                c_in_off, c_send_sz, c_out_off, c_recv_sz = get_all_to_all_params(
                    all_shards_group_sizes,
                    expert_shard_id,
                    ep_size,
                    is_batch_sharded=True,
                    is_dispatch=False,
                    raw_all_shards_group_sizes=raw_all_shards_group_sizes,
                )
                combine_buf = jnp.zeros((local_rows, HD // tp_size), dtype=local_output.dtype)
                combined = jax.lax.ragged_all_to_all(
                    local_output,
                    combine_buf,
                    c_in_off,
                    c_send_sz,
                    c_out_off,
                    c_recv_sz,
                    axis_name=expert_axis_name,
                )
                combined = checkpoint_name(combined, "moe_combine")

                return unpermute(
                    combined,
                    sorted_selected_experts,
                    weights,
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    weight_modif_fn=output_weights_hook,
                    num_experts_per_tok=self.num_experts_per_tok,
                    dtype=self.dtype,
                    inverse_selected_experts=inverse_selected_experts,
                )

            if use_local_expert_ffn:
                return _local_expert_dispatch(
                    x,
                    gate_logits,
                    wi_kernel,
                    wu_kernel,
                    gate_up_kernel,
                    wd_kernel,
                    active_select_hook=active_select_hook,
                )

            if ep_carries_batch:
                # Batch is sharded over ep; chunking (if any) happens inside,
                # after the dispatch all-to-all.
                return _dispatch_ep_batch(x, gate_logits)

            # Zero-permute direct-indexed TileLang MoE decode fast path on GPU:
            # active for single-token decode (``local_tokens == 1``). Measured across
            # all 7 MoE families on B300 (Nemotron-3.5, Qwen4-MoE, Kimi-Linear,
            # DeepSeek-V3/V4.1, GLM-5, GLM-5.3-Flash): direct_moe wins cleanly at
            # ``local_tokens == 1`` by avoiding permute/schedule/unpermute overhead,
            # while at ``local_tokens >= 2`` Tensor-Core SM100 TMEM grouped_matmul
            # (fused single-RHS and dual-RHS gated/clamped_swiglu + inverse_selected_experts)
            # coalesces shared experts and beats direct_moe by 0.5-1.6 ms/step.
            local_tokens = batch_size * sequence_length
            direct_token_ok = local_tokens == 1
            if (
                direct_moe_decode_eligible
                and direct_token_ok
                and wd_kernel is not None
                and not isinstance(wd_kernel, tuple)
                and wd_kernel.ndim == 3
                and jnp.dtype(wd_kernel.dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
            ):
                direct_w_gate: jax.Array | None = None
                direct_w_gate_bias: jax.Array | None = None
                direct_w_up: jax.Array | None = None
                direct_w_up_bias: jax.Array | None = None
                direct_act: str | None = None
                direct_act_limit: float | None = None

                if direct_clamped_swiglu_limit is not None:
                    gated_direct_act: str | None = "clamped_swiglu"
                    gated_direct_limit: float | None = direct_clamped_swiglu_limit
                elif fused_gmm_act in ("silu", "gelu"):
                    gated_direct_act = "swiglu" if fused_gmm_act == "silu" else "geglu"
                    gated_direct_limit = None
                else:
                    gated_direct_act = None
                    gated_direct_limit = None

                if (
                    gate_up_kernel is not None
                    and not isinstance(gate_up_kernel, tuple)
                    and gate_up_kernel.ndim == 3
                    and int(gate_up_kernel.shape[2]) % 2 == 0
                    and jnp.dtype(gate_up_kernel.dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
                    and gated_direct_act is not None
                ):
                    direct_w_up = gate_up_kernel
                    direct_w_up_bias = gate_up_bias
                    direct_act = gated_direct_act
                    direct_act_limit = gated_direct_limit
                elif (
                    gate_up_kernel is None
                    and gated
                    and wi_kernel is not None
                    and wu_kernel is not None
                    and not isinstance(wi_kernel, tuple)
                    and not isinstance(wu_kernel, tuple)
                    and wi_kernel.ndim == 3
                    and wu_kernel.ndim == 3
                    and wi_kernel.shape == wu_kernel.shape
                    and jnp.dtype(wi_kernel.dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
                    and jnp.dtype(wu_kernel.dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
                    and gated_direct_act is not None
                ):
                    direct_w_gate = wi_kernel
                    direct_w_gate_bias = wi_bias
                    direct_w_up = wu_kernel
                    direct_w_up_bias = wu_bias
                    direct_act = gated_direct_act
                    direct_act_limit = gated_direct_limit
                elif (
                    gate_up_kernel is None
                    and not gated
                    and wi_kernel is not None
                    and wu_kernel is None
                    and not isinstance(wi_kernel, tuple)
                    and wi_kernel.ndim == 3
                    and jnp.dtype(wi_kernel.dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
                    and fused_gmm_act in ("relu2", "silu", "gelu")
                ):
                    direct_w_up = wi_kernel
                    direct_w_up_bias = wi_bias
                    direct_act = fused_gmm_act

                if direct_w_up is not None and direct_act is not None:
                    weights, selected_experts = get_experts_location(
                        gate_logits=gate_logits,
                        pre_bias_logits=None,
                        select_hook=active_select_hook,
                        refine_weights_hook=refine_weights_hook,
                        num_experts_per_tok=self.num_experts_per_tok,
                    )
                    if active_expert_load_recorder() is not None:
                        maybe_record_group_sizes(
                            jnp.bincount(
                                jnp.ravel(selected_experts).astype(jnp.int32),
                                length=self.n_routed_experts,
                            ),
                            num_experts=self.n_routed_experts,
                            layer_idx=layer_idx,
                            replica_id=expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name),
                        )
                    combine_weights = output_weights_hook(weights) if output_weights_hook is not None else weights
                    route_experts = selected_experts.astype(jnp.int32)
                    if ep_size > 1:
                        experts_per_shard = self.n_routed_experts // ep_size
                        route_experts = route_experts - (expert_shard_id * experts_per_shard).astype(jnp.int32)
                    out_2d = direct_moe_decode(
                        x.reshape(local_tokens, HD),
                        route_experts,
                        combine_weights,
                        direct_w_up,
                        wd_kernel,
                        activation=direct_act,
                        act_limit=direct_act_limit,
                        w_gate=direct_w_gate,
                        w_gate_bias=direct_w_gate_bias,
                        w_up_bias=direct_w_up_bias,
                        w_down_bias=wd_bias,
                        platform="tilelang",
                    )
                    if tp_size > 1:
                        if decode_replicated_out and replicated_deferred_dispatch:
                            ep_axes = (
                                tuple(expert_axis_name) if isinstance(expert_axis_name, tuple) else (expert_axis_name,)
                            )
                            reduce_axes = (
                                tuple(dict.fromkeys((*ep_axes, tensor_axis_name))) if ep_size > 1 else tensor_axis_name
                            )
                            out_2d = jax.lax.psum(out_2d.astype(jnp.float32), reduce_axes).astype(self.dtype)
                        else:
                            out_2d = jax.lax.psum_scatter(
                                out_2d.astype(jnp.float32),
                                tensor_axis_name,
                                scatter_dimension=1,
                                tiled=True,
                            )
                            if ep_size > 1:
                                out_2d = jax.lax.psum(out_2d, expert_axis_name)
                            out_2d = out_2d.astype(self.dtype)
                    elif ep_size > 1:
                        out_2d = jax.lax.psum(out_2d.astype(jnp.float32), expert_axis_name).astype(self.dtype)
                    return out_2d.reshape(batch_size, sequence_length, -1)

            if replicated_deferred_dispatch:
                fused_kernels_arg = None
                if fused_segment_acts is not None:
                    if gate_up_kernel is not None:
                        g_codes, u_codes = jnp.split(gate_up_kernel[0], 2, axis=-1)
                        g_scales, u_scales = jnp.split(gate_up_kernel[1], 2, axis=-1)
                        fused_kernels_arg = ((g_codes, g_scales), (u_codes, u_scales), wd_kernel)
                    else:
                        fused_kernels_arg = (wi_kernel, wu_kernel, wd_kernel)
                return _replicated_deferred_dispatch(
                    x,
                    gate_logits,
                    _expert_ffn,
                    expert_shard_id,
                    shared_kernels,
                    fused_kernels=fused_kernels_arg,
                    active_select_hook=active_select_hook,
                )

            if moe_chunk_size is not None:
                partial_output = _chunked_dispatch(
                    x,
                    gate_logits,
                    _expert_ffn,
                    expert_shard_id,
                    defer_tp_reduce=defer_tp_reduce,
                    explicit_kernels=(wi_kernel, wu_kernel, gate_up_kernel, wd_kernel),
                    pre_shared_local=pre_shared_local,
                    post_gate_local=post_gate_local,
                    active_select_hook=active_select_hook,
                )
                if self.config.use_ring_of_experts:
                    # The default input spec already replicates tokens over EP.
                    # Gathering those replicas doubles capacity and lets each
                    # original token survive via one of its duplicate routes.
                    return jax.lax.psum(partial_output, expert_axis_name)
                return partial_output

            if self.config.use_ring_of_experts:
                # Tokens are EP-replicated; each shard computes only its experts.
                # "Route" tokens within each shard.
                experts_per_shard = self.n_routed_experts // ep_size
                x, sorted_selected_experts, weights, group_sizes, selected_experts, inverse_selected_experts = permute(
                    inputs=x,
                    gate_logits=gate_logits,
                    pre_bias_logits=None,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    roll_to_expert_id=experts_per_shard * expert_shard_id,
                    num_experts_per_tok=self.num_experts_per_tok,
                    num_experts=self.n_routed_experts,
                    dtype=self.dtype,
                    select_hook=active_select_hook,
                    refine_weights_hook=refine_weights_hook,
                    refine_inputs_hook=refine_inputs_hook,
                    scale_replicated_inputs=scale_replicated_inputs,
                    layer_idx=layer_idx,
                    record_replica_id=(
                        jax.lax.axis_index(tensor_axis_name)
                        if ep_carries_batch
                        else expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name)
                    ),
                    return_inverse=True,
                )

                # Keep only this shard's local experts. ``roll_to_expert_id`` above
                # rotated the local experts to ids ``[0, experts_per_shard)`` so their
                # tokens are the leading rows of the sorted buffer; the remaining rows
                # belong to non-local experts.
                #
                # We deliberately do NOT truncate ``x`` to ``sum(group_sizes)`` here.
                # The old code sliced with a traced length
                # (``jax.lax.dynamic_slice_in_dim(x, 0, jnp.sum(group_sizes), ...)``),
                # which is illegal under jit because a dynamic-slice *size* must be a
                # static Python int (it raised ``TracerIntegerConversionError`` at
                # trace time). Instead we leave ``x`` at its full static length and let
                # the grouped matmul below consume only the leading ``sum(group_sizes)``
                # rows: ``ragged_dot_general`` writes zeros for every row past
                # ``sum(group_sizes)`` (the same guarantee the XLA grouped_matmul relies
                # on for its m-alignment padding), so the non-local tail contributes
                # exactly zero and this shard's contribution is unchanged. The zero tail
                # is later summed across expert shards by the ``psum_scatter`` combine.
                group_sizes = group_sizes[:experts_per_shard]
            else:
                x, sorted_selected_experts, weights, group_sizes, selected_experts, inverse_selected_experts = permute(
                    inputs=x,
                    gate_logits=gate_logits,
                    pre_bias_logits=None,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    roll_to_expert_id=None,
                    num_experts_per_tok=self.num_experts_per_tok,
                    num_experts=self.n_routed_experts,
                    dtype=self.dtype,
                    select_hook=active_select_hook,
                    refine_weights_hook=refine_weights_hook,
                    refine_inputs_hook=refine_inputs_hook,
                    scale_replicated_inputs=scale_replicated_inputs,
                    layer_idx=layer_idx,
                    record_replica_id=(
                        jax.lax.axis_index(tensor_axis_name)
                        if ep_carries_batch
                        else expert_shard_id * tp_size + jax.lax.axis_index(tensor_axis_name)
                    ),
                    return_inverse=True,
                )

                if ep_size > 1:
                    local_expert_size = self.n_routed_experts // ep_size
                    reshaped_group_sizes = jnp.sum(group_sizes.reshape(-1, local_expert_size), axis=1)
                    global_group_sizes = group_sizes

                    x, _local_sorted_indices, group_sizes, selected_experts = local_permute(
                        x,
                        global_group_sizes[None, :],
                        local_expert_size,
                        shard_index=expert_shard_id,
                        is_offset=True,
                        global_sorted_experts=selected_experts,
                        use_custom_sort_vjp=True,
                    )

            can_fuse_down_unpermute = (
                jax.default_backend() == "gpu"
                and not is_inference_mode()
                and ep_size == 1
                and tp_size == 1
                and not self.config.use_ring_of_experts
                and post_expert_norm_weight is None
                and wd_bias is None
                and quant_rule is None
                and not use_quantized_ragged_dot
                and not dense_gmm_tile_fallback
                and wd_grouped_platform is None
                and gmm_kws.get("cfg") is None
                and wd_kernel is not None
                and not isinstance(wd_kernel, tuple)
                and wd_kernel.ndim == 3
            )
            if can_fuse_down_unpermute:
                can_fuse_relu2_bwd = (
                    not gated
                    and gate_up_kernel is None
                    and wu_kernel is None
                    and wi_kernel is not None
                    and not isinstance(wi_kernel, tuple)
                    and not isinstance(x, _QuantizedRows)
                    and wi_kernel.ndim == 3
                    and wi_bias is None
                    and wi_grouped_platform is None
                    and fused_gmm_act == "relu2"
                    and not self.config.moe_force_xla_gmm
                    and jnp.dtype(self.dtype) == jnp.bfloat16
                    and jnp.dtype(x.dtype) == jnp.bfloat16
                    and jnp.dtype(wi_kernel.dtype) == jnp.bfloat16
                    and jnp.dtype(wd_kernel.dtype) == jnp.bfloat16
                    and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                    and _grouped_matmul_down_bwd_supports_dh_act_bwd()
                )
                if can_fuse_relu2_bwd:
                    intermediate_layer = _grouped_matmul_relu2_prefused_bwd(
                        x,
                        wi_kernel,
                        group_sizes,
                        gmm_kws.get("preferred_element_type", jnp.bfloat16),
                        gmm_kws.get("precision"),
                        gmm_kws.get("platform"),
                    )
                    intermediate_layer = checkpoint_name(intermediate_layer, "mlp_gate")
                    intermediate_layer = checkpoint_name(intermediate_layer, "moe_up_fwd")
                    down_dh_act_bwd: str | None = "relu2"
                else:
                    intermediate_layer = _expert_ffn(
                        x,
                        group_sizes,
                        selected_experts,
                        return_before_down=True,
                    )
                    down_dh_act_bwd = None
                inv_idx = (
                    inverse_selected_experts.astype(jnp.int32)
                    if inverse_selected_experts is not None
                    else jnp.argsort(sorted_selected_experts).astype(jnp.int32)
                )
                return _fused_down_gmm_unpermute(
                    intermediate_layer,
                    wd_kernel,
                    weights,
                    group_sizes,
                    sorted_selected_experts,
                    inv_idx,
                    batch_size,
                    sequence_length,
                    self.num_experts_per_tok,
                    self.dtype,
                    gmm_kws.get("preferred_element_type", jnp.bfloat16),
                    gmm_kws.get("precision"),
                    gmm_kws.get("platform"),
                    row_gather_kernel,
                    output_weights_hook,
                    down_dh_act_bwd,
                )

            intermediate_output = _expert_ffn(x, group_sizes, selected_experts)

            if self.config.use_ring_of_experts:
                # The unpermute + expert-axis ``psum_scatter`` combine below sums every
                # row across expert shards, so only the shard that OWNS a token's expert
                # may carry a nonzero value - the non-local tail (rolled expert ids
                # ``>= experts_per_shard``) MUST be exactly zero. The down grouped_matmul
                # is *supposed* to zero rows past ``sum(local group_sizes)``, but that
                # implicit zeroing is not guaranteed on every backend: XLA:CPU honors it,
                # but on TPU the tail holds garbage (ep=4 zero-bias output diverged 373x
                # from the non-ring reference, with NaNs at small magnitudes). ``wd_bias``,
                # added AFTER the matmul, additionally taints the tail via its clamped
                # out-of-bounds gather. Zero the tail explicitly so the combine is correct;
                # this is a no-op on backends that already zero it (bit-identical on CPU).
                local_mask = (selected_experts < (self.n_routed_experts // ep_size))[:, None]
                intermediate_output = jnp.where(local_mask, intermediate_output, 0)
                # ``intermediate_output`` keeps the full static length here, so it already
                # matches ``sorted_selected_experts`` and needs no padding before unpermute.
                output = unpermute(
                    intermediate_output,
                    sorted_selected_experts,
                    weights,
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    # Match the non-ring unpermute and the permute calls above, which all
                    # pass a literal ``True``. ``use_custom_sort_vjp`` is a permute/unpermute
                    # argument, not a config field, so ``self.config.use_custom_sort_vjp``
                    # raised AttributeError once the trace reached this (previously
                    # unreachable) ring branch.
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    weight_modif_fn=output_weights_hook,
                    num_experts_per_tok=self.num_experts_per_tok,
                    dtype=self.dtype,
                    inverse_selected_experts=inverse_selected_experts,
                )

                # The batch is replicated over EP, matching input_ps and
                # output_ps. Sum disjoint expert contributions without gathering
                # duplicate tokens or scattering the already-local batch.
                output = jax.lax.psum(output, expert_axis_name)

            else:
                if ep_size > 1:
                    # Unlike the ring combine, no tail-zeroing is needed here:
                    # the ragged_all_to_all below sends only the leading
                    # ``send_sizes`` rows of each shard's buffer (offsets and
                    # sizes derive from the local group sizes) and the receive
                    # buffer is fresh zeros, so the TPU grouped-matmul garbage
                    # tail never reaches another shard's combine (verified by
                    # a masked/unmasked A/B on a v5p-2048 ep=4 mesh:
                    # identical outputs and finite grads either way).
                    original_inputs_first_dim = batch_size * sequence_length * self.num_experts_per_tok

                    if sorted_selected_experts.shape[0] != original_inputs_first_dim:
                        raise ValueError("original_inputs_first_dim does not match the original tensor shape!")
                    if is_inference_mode() or jax.default_backend() in ("gpu", "cuda"):
                        # Local combine + one psum of [tokens, H] instead of moving the
                        # [tokens * k, H] rows through a ragged all-to-all.
                        return replicated_expert_psum_unpermute(
                            intermediate_output,
                            reshaped_group_sizes,
                            sorted_selected_experts,
                            weights,
                            axis_name=expert_axis_name,
                            batch_size=batch_size,
                            sequence_length=sequence_length,
                            num_experts_per_tok=self.num_experts_per_tok,
                            dtype=self.dtype,
                            weight_modif_fn=output_weights_hook,
                            row_gather_kernel=row_gather_kernel,
                            inverse_selected_experts=inverse_selected_experts,
                        )
                    intermediate_output = replicated_expert_combine(
                        intermediate_output,
                        reshaped_group_sizes,
                        axis_name=expert_axis_name,
                        output_rows=original_inputs_first_dim,
                    )

                output = unpermute(
                    intermediate_output,
                    sorted_selected_experts,
                    weights,
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    use_custom_sort_vjp=True,
                    row_gather_kernel=row_gather_kernel,
                    weight_modif_fn=output_weights_hook,
                    num_experts_per_tok=self.num_experts_per_tok,
                    dtype=self.dtype,
                    inverse_selected_experts=inverse_selected_experts,
                )
            return output

        def _sparse_call_impl(*call_args):
            """Run the fused body, then match the mode-aware boundary layout.

            In decode-replicated mode the body's tp-sharded ``[B, S, H/tp]``
            result is all-gathered back to full hidden so the block's output
            matches the replicated decode residual stream declared by
            ``output_ps``. The replicated deferred dispatch already returns
            the full hidden width there (one psum over the expert and TP axes).
            """
            out = _sparse_call_body(*call_args)
            if decode_replicated_out and not replicated_deferred_dispatch:
                out = jax.lax.all_gather(out, tensor_axis_name, axis=2, tiled=True)
            return out

        if _skip_inner_shard_map:
            _sparse_call = _sparse_call_impl
        else:
            _sparse_call = shard_map(
                _sparse_call_impl,
                mesh=expert_mesh.jax_mesh,
                in_specs=(
                    input_ps,
                    glps,
                    wikps,
                    wukps,
                    wgukps,
                    wdkps,
                    wibps,
                    wubps,
                    wgubps,
                    wdbps,
                    w_enorm_ps,
                    shared_ps,
                    pre_shared_ps,
                    post_gate_ps,
                    per_expert_scale_ps,
                ),
                out_specs=smap_out_ps,
                check_vma=False,
            )

        output = _sparse_call(
            hidden_state,
            gate_logits_arg,
            wi_kernel,
            wu_kernel,
            gate_up_kernel,
            wd_kernel,
            wi_bias,
            wu_bias,
            gate_up_bias,
            wd_bias,
            post_expert_norm_weight,
            shared_kernels,
            pre_shared_arg,
            post_gate_arg,
            per_expert_scale,
        )

        # Reshard output back to original stage mesh for compatibility with rest of model
        # This ensures the output can be used in residual connections
        seq_logical = SP if seq_axis is not None else EMPTY
        original_output_ps = self.runtime_sharding_resolver.resolve(
            axes=(
                [DP, seq_logical, EMPTY, TP]
                if fuse_post_write
                else (
                    [DP, seq_logical, EMPTY]
                    if (self.config.use_expert_tensor_mode or decode_replicated_out)
                    and not (use_local_expert_ffn and not local_out_replicated)
                    else [DP, seq_logical, TP]
                )
            ),
            mode=MODE_TRAIN,
            shape=output.shape,
        )
        if len(batch_axis_names) > 1 or seq_axis is not None:
            # Keep the shard_map output's batch/sequence axes on the boundary
            # constraint instead of letting a narrower spec all-gather over
            # fsdp or sp right after shard_map exits.
            orig_axes = tuple(original_output_ps)
            batch_boundary = batch_axis_names if len(batch_axis_names) > 1 else orig_axes[0]
            seq_boundary = seq_axis if seq_axis is not None else orig_axes[1]
            original_output_ps = jax.sharding.PartitionSpec(batch_boundary, seq_boundary, *orig_axes[2:])
        # # @erfanzar NOTE: spx.with_sharding_constraint (NOT jax.lax.*) so the
        # constraint is MPMD-aware and the spec lands on the resolved
        # stage-local submesh.
        if self.config.use_sharding_constraint:
            output = spx.with_sharding_constraint(output, original_output_ps, mesh=self.mesh)

        return output, prein_gate_logits, (shared_kernels is not None or fuse_post_write)

    def gated_shared_expert_call(
        self,
        shared_expert: spx.Module,
        shared_expert_gate: spx.Module,
        *,
        fp32_combine: bool = False,
    ) -> Callable[[jax.Array], jax.Array]:
        """Build a stage-mesh-aware ``sigmoid(gate(x)) * shared_expert(x)`` callable for ``moe_call``.

        When ``fp32_combine=True``, computes the sigmoid gate and product in float32 so ``moe_call``
        also promotes the ``routed + shared`` sum to float32 before casting back to ``self.dtype``.
        """

        def _eval(x: jax.Array) -> jax.Array:
            stage_mesh = resolve_stage_mesh(self.config.mesh, arr=x)
            if stage_mesh is not None:
                with spx.use_mesh(stage_mesh):
                    fused_out = _try_eval_fused_gated_shared_expert(
                        shared_expert,
                        shared_expert_gate,
                        x,
                        config=self.config,
                        fp32_combine=fp32_combine,
                    )
                    if fused_out is not None:
                        return fused_out
                    shared_out = _eval_shared_expert(shared_expert, x)
                    gate_input = shared_expert_gate(x)
            else:
                fused_out = _try_eval_fused_gated_shared_expert(
                    shared_expert,
                    shared_expert_gate,
                    x,
                    config=self.config,
                    fp32_combine=fp32_combine,
                )
                if fused_out is not None:
                    return fused_out
                shared_out = _eval_shared_expert(shared_expert, x)
                gate_input = shared_expert_gate(x)
            if fp32_combine:
                return shared_out.astype(jnp.float32) * jax.nn.sigmoid(gate_input.astype(jnp.float32))
            return shared_out * jax.nn.sigmoid(gate_input)

        return _eval

    def moe_call(
        self,
        hidden_state: jax.Array,  # [B, S, H]
        gate_layer: spx.Module,
        expert_layer: spx.Module,
        wi_kernel: jax.Array | None = None,  # [E, H, M]
        wu_kernel: jax.Array | None = None,  # [E, H, M]
        wd_kernel: jax.Array | None = None,  # [E, M, H]
        wi_bias: jax.Array | None = None,  # [E, H]
        wu_bias: jax.Array | None = None,  # [E, H]
        wd_bias: jax.Array | None = None,  # [E, M]
        gate_up_kernel: jax.Array | None = None,  # [E, H, 2M]
        gate_up_bias: jax.Array | None = None,  # [E, 2M]
        ffn_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
        reform_router_probs_fn: typing.Callable[[jax.Array], jax.Array] | None = None,
        hooks: MoeFusedHooks | None = None,
        gate_hidden_state: jax.Array | None = None,
        *,
        act_fn: Callable[[jax.Array], jax.Array],
        output_metrics: bool = False,
        layer_idx: int | None = None,
        gated: bool = True,
        shared_expert: spx.Module | Callable[[jax.Array], jax.Array] | None = None,
        post_write_gate: jax.Array | None = None,
        post_expert_norm_weight: jax.Array | None = None,
        post_expert_norm_eps: float = 1e-6,
        per_expert_scale: jax.Array | None = None,
    ):
        """Dispatch to the configured MoE execution path with auto-configured hooks.

        Reads ``self.module_moe_method`` and routes to one of three engines:
        :meth:`_moe_call_standard`, :meth:`_sparse_moe_call` (the fused
        grouped-matmul path, recommended), or :meth:`_moe_call_dense`. Before
        dispatch, :meth:`_configure_hooks_for_routing_strategy` installs the
        default ``select_hook`` for the active routing strategy if the user
        has not already supplied one. The whole call is wrapped in the
        auto-resharding 3-D expert mesh.

        **Hook Auto-Configuration:**
            - **TOP_K**: Normalizes weights by their sum (softmax-like distribution).
            - **TOP_K_NDIV**: Passes weights through unchanged (raw logit values).
            - **SWITCH**: Enforces hard assignment with weight = 1.0.
            - **EMPTY_CHOICE**: Uniform weights across expert selections.
            - **HASH**: Uniform weights for deterministic assignments.

            User-provided hooks on ``self.moe_hooks`` are preserved and override
            the defaults.

        **Routing scores seen by hooks:** the fused and dense engines both hand
        ``before_topk`` and ``select_hook`` the *normalized* gate scores - the
        output of ``normalize_gate_logits`` when the model sets it, otherwise
        the float32 softmax of the (``after_gate``-processed) logits. Raw
        logits are only returned as the auxiliary output.

        **Ungated experts:** ``gated=False`` with ``wi_kernel`` set and
        ``wu_kernel=None`` computes ``wd(act(x @ wi))`` per expert (for
        example squared-ReLU experts, ``act_fn=ACT2FN["relu2"]``);
        ``ffn_activation`` is then called as ``ffn_activation(w0, None)``.
        The flag is explicit so a gated model that omits ``wu_kernel`` fails
        instead of silently dropping its up projection. It applies to the
        fused and dense engines; the standard engine runs ``expert_layer``,
        which defines its own FFN.

        Args:
            hidden_state: Input hidden states fed to the expert FFNs.
                Shape ``[B, S, H]``.
            gate_layer: Router/gate module mapping ``H -> E`` (produces logits).
            expert_layer: Expert layer module consumed by the standard
                (non-fused) path.
            wi_kernel: Expert gate-projection kernel. Shape ``[E, H, M]``.
                ``None`` when ``gate_up_kernel`` is provided instead.
            wu_kernel: Expert up-projection kernel. Shape ``[E, H, M]``.
                ``None`` when ``gate_up_kernel`` is provided instead.
            wd_kernel: Expert down-projection kernel. Shape ``[E, M, H]``.
                Required.
            wi_bias: Optional bias for the gate projection. Shape ``[E, H]``.
            wu_bias: Optional bias for the up projection. Shape ``[E, H]``.
            wd_bias: Optional bias for the down projection. Shape ``[E, M]``.
            gate_up_kernel: Optional fused gate/up kernel of shape
                ``[E, H, 2M]``; mutually exclusive with the split
                ``wi_kernel`` / ``wu_kernel`` pair.
            gate_up_bias: Optional bias for the fused gate/up projection.
                Shape ``[E, 2M]``.
            ffn_activation: Optional custom activation combining
                ``(w0, w1) -> output``. Defaults to ``act_fn(w0) * w1``.
            reform_router_probs_fn: Optional callable applied to router
                probabilities; used by the standard path only.
            hooks: Optional override for ``self.moe_hooks``.
            gate_hidden_state: Optional alternate hidden state fed to the
                gate (e.g. for "shared expert as router" architectures).
                Defaults to ``hidden_state``.
            act_fn: Activation function used when ``ffn_activation`` is
                ``None``.
            output_metrics: When ``True`` and the standard path is taken,
                returns :class:`MoeMetrics` instead of raw logits.
            layer_idx: Optional owning layer index for expert-load recording and
                standard-path logging. Fused recording defaults to self.layer_idx
                when available.
            gated: ``True`` (default) for gated experts
                ``wd(act(x @ wi) * (x @ wu))``; ``False`` for ungated experts
                with a single up projection (requires ``wu_kernel=None`` and no
                fused ``gate_up_kernel``).
            shared_expert: Optional shared expert, a module every token runs
                whose output is added to the routed output. Under inference
                mode the fused engine's deferred dispatch
                (``moe_defer_tp_reduce``) runs a W8A8 gated-MLP shared expert
                inside its ``shard_map`` and sums it with the routed rows in
                its one reduction (``_shared_expert_fold_spec`` lists the
                conditions). Everywhere else ``shared_expert(hidden_state)``
                is added after the routed experts, exactly as a caller adding
                it itself would.
            post_expert_norm_weight: Optional per-expert RMSNorm scale table
                ``[E, H]`` applied to each routed expert's output prior to
                weighted top-k combination (supported on both fused and dense
                MoE paths).
            post_expert_norm_eps: Variance epsilon for ``post_expert_norm_weight``.
                Defaults to ``1e-6``.

        Returns:
            Tuple ``(output, aux)`` where ``output`` has shape ``[B, S, H]``
            (routed plus shared expert output when ``shared_expert`` is given)
            and ``aux`` is the pre-softmax router logits of shape ``[B*S, E]``
            (or :class:`MoeMetrics` when ``output_metrics`` is requested via
            the standard path).

        Raises:
            ValueError: If ``wd_kernel`` is ``None``, or if the expert kernels
                do not match ``gated`` (fused and dense engines).
            NotImplementedError: If ``self.module_moe_method`` is not one of
                the three known :class:`MoEMethods` values.
        """
        if wd_kernel is None:
            raise ValueError("MoE requires wd_kernel.")
        if (
            any(isinstance(_k, tuple) for _k in (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel) if _k is not None)
            and self.module_moe_method != MoEMethods.FUSED_MOE
        ):
            raise NotImplementedError(
                "Quantized (codes, scales) expert kernels are only supported on the FUSED_MOE path."
            )
        shared_folded = False
        with self._active_auto_expert_mesh(hidden_state):
            match self.module_moe_method:
                case MoEMethods.STANDARD_MOE:
                    logger.warn_once(
                        "You are using MoEMethods.STANDARD_MOE which is not really recommended please switch to FUSED_MOE"
                    )
                    output, aux = self._moe_call_standard(
                        gate_layer=gate_layer,
                        expert_layer=expert_layer,
                        hidden_state=hidden_state,
                        gate_hidden_state=gate_hidden_state,
                        output_metrics=output_metrics,
                        validate_inputs=False,
                        apply_capacity_constraint=False,
                        reform_router_probs_fn=reform_router_probs_fn,
                        layer_idx=layer_idx,
                        hooks=hooks,
                        per_expert_scale=per_expert_scale,
                    )
                case MoEMethods.FUSED_MOE:
                    output, aux, shared_folded = self._sparse_moe_call(
                        hidden_state=hidden_state,
                        gate_hidden_state=gate_hidden_state,
                        gate_layer=gate_layer,
                        wi_kernel=wi_kernel,
                        wu_kernel=wu_kernel,
                        wd_kernel=wd_kernel,
                        wi_bias=wi_bias,
                        wu_bias=wu_bias,
                        wd_bias=wd_bias,
                        gate_up_kernel=gate_up_kernel,
                        gate_up_bias=gate_up_bias,
                        act_fn=act_fn,
                        ffn_activation=ffn_activation,
                        hooks=hooks,
                        layer_idx=getattr(self, "layer_idx", None) if layer_idx is None else layer_idx,
                        gated=gated,
                        shared_expert=shared_expert,
                        expert_layer=expert_layer,
                        post_write_gate=post_write_gate,
                        post_expert_norm_weight=post_expert_norm_weight,
                        post_expert_norm_eps=post_expert_norm_eps,
                        per_expert_scale=per_expert_scale,
                    )
                case MoEMethods.DENSE_MOE:
                    logger.warn_once(
                        "You are using MoEMethods.DENSE_MOE which is not really recommended please switch to FUSED_MOE"
                    )
                    output, aux = self._moe_call_dense(
                        hidden_state=hidden_state,
                        gate_hidden_state=gate_hidden_state,
                        gate_layer=gate_layer,
                        wi_kernel=wi_kernel,
                        wu_kernel=wu_kernel,
                        wd_kernel=wd_kernel,
                        wi_bias=wi_bias,
                        wu_bias=wu_bias,
                        wd_bias=wd_bias,
                        gate_up_kernel=gate_up_kernel,
                        gate_up_bias=gate_up_bias,
                        act_fn=act_fn,
                        ffn_activation=ffn_activation,
                        hooks=hooks,
                        gated=gated,
                        post_expert_norm_weight=post_expert_norm_weight,
                        post_expert_norm_eps=post_expert_norm_eps,
                        per_expert_scale=per_expert_scale,
                    )
                case _:
                    raise NotImplementedError()
        if shared_expert is not None and not shared_folded:
            # Outside the expert mesh, on the block input, as a caller adding the shared expert itself does.
            shared_out = _eval_shared_expert(shared_expert, hidden_state)
            if shared_out.dtype != output.dtype:
                output = (output.astype(shared_out.dtype) + shared_out).astype(output.dtype)
            else:
                output = output + shared_out
        if (
            post_write_gate is not None
            and not shared_folded
            and jax.default_backend() == "gpu"
            and not is_inference_mode()
        ):
            # Models with gated hyper-connection writebacks (e.g. Qwen4-MoE, Qwen4-Exp,
            # DeepSeek-V4) immediately multiply ``output * injection`` in ``inject_streams``.
            # When the single-pass GPU dispatch runs (``not shared_folded``), tagging the
            # compact ``[B, S, H]`` block output as ``moe_up_fwd`` lets
            # ``save_attn_ssm_inproj_moe_fwd`` / ``save_moe_up_fwd`` save it directly instead
            # of recomputing ``down_proj`` GMM + ``unpermute`` + ``shared_expert`` forward in
            # backward solely for ``d(injection)``.
            output = checkpoint_name(output, "moe_up_fwd")
        return output, aux

    def _moe_call_dense(
        self,
        hidden_state: jax.Array,  # [B, S, H]
        gate_layer: spx.Module,
        wi_kernel: jax.Array | None,  # [E, H, M]
        wu_kernel: jax.Array | None,  # [E, H, M]
        wd_kernel: jax.Array,  # [E, M, H]
        wi_bias: jax.Array | None = None,  # [E, M]
        wu_bias: jax.Array | None = None,  # [E, M]
        wd_bias: jax.Array | None = None,  # [E, H]
        gate_up_kernel: jax.Array | None = None,  # [E, H, 2M]
        gate_up_bias: jax.Array | None = None,  # [E, 2M]
        ffn_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
        gate_hidden_state: jax.Array | None = None,  # [B, S, H]
        hooks: MoeFusedHooks | None = None,
        *,
        act_fn: Callable[[jax.Array], jax.Array],
        capacity_factor: float | None = None,
        output_metrics: bool = False,
        gated: bool = True,
        post_expert_norm_weight: jax.Array | None = None,
        post_expert_norm_eps: float = 1e-6,
        per_expert_scale: jax.Array | None = None,
    ):
        """Dense MoE forward pass using per-token batched matmuls.

        This method implements MoE using dense einsum operations instead of ragged
        or grouped matrix multiplications. For each token, it selects the top-k
        expert weight matrices and computes the expert outputs via batched
        operations.

        **Key Differences from Fused MoE:**
            - Uses jnp.take to select expert weights per token
            - Computes via einsum with token-local expert batching
            - More memory intensive but works without grouped matmul kernels
            - Good for debugging or when Pallas kernels are unavailable

        **Algorithm:**
            1. Compute router logits and probabilities
            2. Select top-k experts per token
            3. For each token, gather weights for selected experts
            4. Compute expert FFN: act(x @ wi) * (x @ wu) @ wd
            5. Combine expert outputs with weighted sum

        **Hook Integration:**
            Uses the MoeFusedHooks system for customization:
            - before_gate: Preprocess hidden states
            - after_gate: Postprocess gate logits
            - before_topk: Modify router probs before selection
            - select_hook: Custom expert selection
            - refine_weights_hook: Modify selected weights
            - before_wo: Modify intermediate before output projection
            - after_wo: Modify expert outputs
            - before_combine: Modify outputs/weights before combination
            - finalize_output: Final output postprocessing

        Args:
            hidden_state: Input tensor. Shape: [B, S, H].
            gate_layer: Router module mapping H -> E (produces logits).
            wi_kernel: Expert W_i (gate) kernel. Shape: [E, H, M].
            wu_kernel: Expert W_u (up) kernel. Shape: [E, H, M].
            wd_kernel: Expert W_d (down) kernel. Shape: [E, M, H].
            wi_bias: Optional bias for W_i. Shape: [E, M].
            wu_bias: Optional bias for W_u. Shape: [E, M].
            wd_bias: Optional bias for W_d. Shape: [E, H].
            ffn_activation: Optional custom activation combining (w0, w1) -> output.
                If None, uses act_fn(w0) * w1 (gated activation), or act_fn(w0)
                for ungated experts (called as ``ffn_activation(w0, None)``).
            act_fn: Activation function used when ffn_activation is not provided.
            capacity_factor: If provided, applies soft capacity constraints
                to limit tokens per expert.
            output_metrics: If True, returns MoeMetrics instead of router logits.
            gated: ``False`` selects ungated experts (``wu_kernel=None``). See
                :meth:`moe_call`.
            post_expert_norm_weight: Optional per-expert RMSNorm scale table
                ``[E, H]`` applied to each routed expert's output before combine.
            post_expert_norm_eps: Variance epsilon for ``post_expert_norm_weight``.
                Defaults to ``1e-6``.

        Returns:
            Tuple of (output, metrics_or_logits) where:
                - output: MoE layer output. Shape: [B, S, H].
                - metrics_or_logits: MoeMetrics if output_metrics=True,
                  else pre-softmax router logits with shape [B*S, E].

        Note:
            This method is slower than fused MoE but useful for debugging
            and as a fallback when grouped matmul kernels are unavailable.
        """
        self._validate_expert_kernels(
            wi_kernel=wi_kernel,
            wu_kernel=wu_kernel,
            gate_up_kernel=gate_up_kernel,
            wu_bias=wu_bias,
            gate_up_bias=gate_up_bias,
            gated=gated,
        )
        hooks = self._configure_hooks_for_routing_strategy() if hooks is None else hooks

        hidden_state = hidden_state.astype(self.dtype)
        gate_hidden_state = hidden_state if gate_hidden_state is None else gate_hidden_state.astype(self.dtype)
        if hooks.before_gate is not None:
            gate_hidden_state = hooks.before_gate(gate_hidden_state)

        batch_size, seq_len, hidden_dim = hidden_state.shape
        tokens = batch_size * seq_len
        hidden_flat = hidden_state.reshape(tokens, hidden_dim)
        # Gate input keeps its own width; see `_sparse_moe_call` for why this is
        # not `hidden_dim` (the expert width).
        gate_hidden_flat = gate_hidden_state.reshape(tokens, gate_hidden_state.shape[-1])

        prein_gate_logits = gate_layer(gate_hidden_flat)
        gate_logits = prein_gate_logits
        if hooks.after_gate is not None:
            gate_logits = hooks.after_gate(gate_logits)

        # Same gate contract as the fused path: a model's ``normalize_gate_logits``
        # (identity for sigmoid / pre-scored routers) replaces the default softmax,
        # and selection runs in float32.
        if hooks.normalize_gate_logits is not None:
            router_probs = hooks.normalize_gate_logits(gate_logits)
        else:
            router_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1)
        if hooks.before_topk is not None:
            router_probs = hooks.before_topk(router_probs)

        selected_weights, selected_experts = get_experts_location(
            gate_logits=router_probs,
            pre_bias_logits=None,
            select_hook=_wrap_select_hook_with_scale(hooks.select_hook, per_expert_scale),
            refine_weights_hook=hooks.refine_weights_hook,
            num_experts_per_tok=self.num_experts_per_tok,
        )

        weights = selected_weights.astype(self.dtype)
        experts = selected_experts.astype(jnp.int32)

        if capacity_factor is not None and capacity_factor > 0:
            weights_shaped = weights.reshape(batch_size, seq_len, self.num_experts_per_tok)
            experts_shaped = experts.reshape(batch_size, seq_len, self.num_experts_per_tok)
            weights_shaped = self._apply_capacity_mask(experts_shaped, weights_shaped, capacity_factor)
            weights = weights_shaped.reshape(tokens, self.num_experts_per_tok)
        # No blanket renormalization here: the routing hooks decide (TOP_K
        # renormalizes, TOP_K_NDIV and custom select hooks keep scaled or
        # unnormalized weights), exactly as on the fused path.

        if ffn_activation is None:
            ffn_activation = _default_ffn_activation(act_fn)

        precision = getattr(self, "precision", None)
        if hooks.refine_inputs_hook is not None:
            hidden_flat = hooks.refine_inputs_hook(hidden_flat, weights, hidden_state.shape)
        hidden_expanded = jnp.broadcast_to(hidden_flat[:, None, :], (tokens, self.num_experts_per_tok, hidden_dim))
        if hooks.scale_replicated_inputs is not None:
            hidden_expanded = hooks.scale_replicated_inputs(
                hidden_expanded.reshape(-1, hidden_dim), weights.reshape(-1)
            ).reshape(tokens, self.num_experts_per_tok, hidden_dim)

        if gate_up_kernel is not None:
            gate_up_sel = jnp.take(gate_up_kernel.astype(self.dtype), experts, axis=0)
            gate_up = jnp.einsum("tkh,tkhm->tkm", hidden_expanded, gate_up_sel, precision=precision)
            if gate_up_bias is not None:
                gate_up = gate_up + jnp.take(gate_up_bias.astype(self.dtype), experts, axis=0)
            w0, w1 = jnp.split(gate_up, 2, axis=-1)
        else:
            wi_sel = jnp.take(wi_kernel.astype(self.dtype), experts, axis=0)
            w0 = jnp.einsum("tkh,tkhm->tkm", hidden_expanded, wi_sel, precision=precision)
            if wi_bias is not None:
                w0 = w0 + jnp.take(wi_bias.astype(self.dtype), experts, axis=0)

            if wu_kernel is None:
                # Ungated experts (``gated=False``, validated at entry): a single up projection.
                w1 = None
            else:
                wu_sel = jnp.take(wu_kernel.astype(self.dtype), experts, axis=0)
                w1 = jnp.einsum("tkh,tkhm->tkm", hidden_expanded, wu_sel, precision=precision)
                if wu_bias is not None:
                    w1 = w1 + jnp.take(wu_bias.astype(self.dtype), experts, axis=0)

        intermediate = ffn_activation(w0, w1)
        if hooks.before_wo is not None:
            intermediate = hooks.before_wo(intermediate)

        wd_sel = jnp.take(wd_kernel.astype(self.dtype), experts, axis=0)
        outputs = jnp.einsum("tkm,tkmh->tkh", intermediate, wd_sel, precision=precision)
        if wd_bias is not None:
            outputs = outputs + jnp.take(wd_bias.astype(self.dtype), experts, axis=0)
        if post_expert_norm_weight is not None:
            outputs = apply_expert_rms_norm(
                outputs,
                post_expert_norm_weight,
                experts,
                eps=post_expert_norm_eps,
            )

        if hooks.after_wo is not None:
            outputs = hooks.after_wo(outputs)

        if hooks.before_combine is not None:
            outputs, weights = hooks.before_combine(outputs, weights)

        combine_weights = hooks.output_weights_hook(weights) if hooks.output_weights_hook is not None else weights
        combined = jnp.sum(outputs * combine_weights[..., None], axis=1)
        output = combined.reshape(batch_size, seq_len, hidden_dim)

        if hooks.finalize_output is not None:
            output = hooks.finalize_output(output)

        if output_metrics:
            expert_mask = (weights > 0).astype(self.dtype)
            expert_loads = jnp.bincount(
                experts.reshape(-1),
                weights=expert_mask.reshape(-1),
                length=self.n_routed_experts,
            ).astype(self.dtype)
            metrics = self._compute_metrics(
                router_logits=prein_gate_logits,
                router_probs=router_probs,
                selected_experts=experts,
                selected_weights=weights,
                expert_loads=expert_loads,
            )
            return output, metrics

        return output, prein_gate_logits

    def _configure_hooks_for_routing_strategy(self) -> MoeFusedHooks:
        """Resolve the effective hooks for the current routing strategy.

        This method ensures each routing strategy has appropriate hook configuration
        without requiring manual setup. Only fills in a default ``refine_weights_hook``
        if one has not been explicitly configured by the user.

        The resolved :class:`MoeFusedHooks` is *returned* rather than written back to
        ``self.moe_hooks``: assigning a new attribute on an :class:`spx.Module` bumps
        the graph epoch, which is an illegal structural mutation when the forward runs
        under a readonly transform (e.g. the jitted training step). Callers thread the
        returned value through instead of relying on a side effect.

        **Hook Configuration by Strategy:**

            TOP_K: Sets `select_hook` to normalize weights by their sum.
                Ensures expert weights sum to 1.0 for proper weighted combination.

            TOP_K_NDIV: Sets `select_hook` to pass through weights unchanged.
                Uses raw logit values without normalization.

            SWITCH: Sets `select_hook` to enforce hard assignment (weight = 1.0).
                Only one expert gets non-zero weight.

            EMPTY_CHOICE: Sets `select_hook` to normalize per-expert selections.
                Each expert receives equal contribution from selected tokens.

            HASH: Sets `select_hook` to uniform weight distribution.
                All assigned experts get equal weight (1/k).
        """
        # Only set default refine_weights_hook if one wasn't already configured by the user.
        if self.moe_hooks.refine_weights_hook is not None:
            return self.moe_hooks

        refine_weights_hook = None
        if self.routing_strategy == MoeRoutingStrategy.TOP_K:
            # TOP_K: Normalize weights by their sum (softmax-like)
            if self.moe_hooks.select_hook is None:
                refine_weights_hook = _default_topk_normalize_weights

        elif self.routing_strategy == MoeRoutingStrategy.TOP_K_NDIV:
            # TOP_K_NDIV: Use weights as-is (raw logits, no normalization)
            if self.moe_hooks.select_hook is None:
                refine_weights_hook = _default_passthrough_weights

        elif self.routing_strategy == MoeRoutingStrategy.SWITCH:
            # SWITCH: Hard assignment - single expert gets weight 1.0, others 0.0
            if self.moe_hooks.select_hook is None:

                def hard_assignment_weights(weights: jax.Array) -> jax.Array:
                    """Enforce hard assignment for SWITCH routing.

                    Only one expert per token is selected (top-1). This hook ensures
                    the weight is exactly 1.0, creating a hard (non-differentiable)
                    expert assignment.
                    """
                    return jnp.ones_like(weights)

                refine_weights_hook = hard_assignment_weights

        elif self.routing_strategy == MoeRoutingStrategy.EMPTY_CHOICE:
            # EMPTY_CHOICE: Expert-driven selection - normalize per expert
            if self.moe_hooks.select_hook is None:

                def expert_choice_weights(weights: jax.Array) -> jax.Array:
                    """Normalize weights for Expert Choice routing.

                    In Expert Choice routing, each expert selects its own top-k tokens.
                    This hook ensures proper weight distribution across the selected
                    tokens for each expert.
                    """
                    # For expert choice, normalize differently - each expert's selections
                    # should have equal contribution
                    num_experts_selected = weights.shape[-1]
                    return jnp.ones_like(weights) / jnp.maximum(num_experts_selected, 1)

                refine_weights_hook = expert_choice_weights

        elif self.routing_strategy == MoeRoutingStrategy.HASH:
            # HASH: Deterministic routing - uniform weights for all assigned experts
            if self.moe_hooks.select_hook is None:

                def uniform_weights(weights: jax.Array) -> jax.Array:
                    """Uniform weights for hash-based routing.

                    In hash-based routing, tokens are deterministically assigned to experts
                    based on token ID. Each expert in the assignment group gets equal weight.
                    """
                    num_experts_per_token = weights.shape[-1]
                    return jnp.ones_like(weights) / jnp.maximum(num_experts_per_token, 1)

                refine_weights_hook = uniform_weights

        if refine_weights_hook is not None:
            return self.moe_hooks.replace(refine_weights_hook=refine_weights_hook)
        return self.moe_hooks

    def _moe_call_standard(
        self,
        gate_layer: spx.Module,
        expert_layer: spx.Module,
        hidden_state: jax.Array,
        output_metrics: bool = False,
        validate_inputs: bool = False,
        apply_capacity_constraint: bool = False,
        reform_router_probs_fn: typing.Callable[[jax.Array], jax.Array] | None = None,
        layer_idx: int | None = None,
        hooks: MoeFusedHooks | None = None,
        gate_hidden_state: jax.Array | None = None,
        per_expert_scale: jax.Array | None = None,
    ) -> tuple[jax.Array, MoeMetrics | jax.Array]:
        """Standard MoE forward pass: routing, permutation, expert computation, and combining.

        This method uses the MoeFusedHooks system to allow custom interventions at key
        points during execution:

        **Hook Integration:**
            - `before_gate`: Applied before gate/router computation.
            - `after_gate`: Applied after gate logits computation.
            - `before_topk`: Applied before expert selection (top-k).
            - `refine_weights_hook`: Refines expert weights after selection.
            - `refine_inputs_hook`: Refines token representations before expert computation.
            - `before_combine`: Applied before combining expert outputs.
            - `finalize_output`: Applied to the final output.

        Args:
            gate_layer: Router module mapping hidden states to expert logits.
            expert_layer: Expert layer module for computing expert outputs.
            hidden_state: Expert input tensor. Shape: [B, S, H].
            gate_hidden_state: Optional distinct router stream, with its own feature
                width. before_gate modifies only this stream, never expert inputs.
            output_metrics: Whether to return detailed MoE metrics.
            validate_inputs: Whether to validate input shapes.
            apply_capacity_constraint: Whether to apply capacity constraints.
            reform_router_probs_fn: Optional function to modify router probabilities.
            hooks: Per-call hooks; resolved exactly like the fused and dense paths (``None`` falls back to the
                routing-strategy defaults on ``self.moe_hooks``).

        Returns:
            Tuple of (output, metrics_or_logits) where:
            - output: MoE layer output. Shape: [B, S, H].
            - metrics_or_logits: MoeMetrics if output_metrics=True, else router_logits.
        """
        hooks = self._configure_hooks_for_routing_strategy() if hooks is None else hooks

        hidden_state = hidden_state.astype(self.dtype)
        gate_hidden_state = hidden_state if gate_hidden_state is None else gate_hidden_state.astype(self.dtype)
        if hooks.before_gate is not None:
            gate_hidden_state = hooks.before_gate(gate_hidden_state)

        batch_size, seq_len, hidden_size = hidden_state.shape
        hidden_state_flat = hidden_state.reshape(-1, hidden_size)
        gate_hidden_flat = gate_hidden_state.reshape(-1, gate_hidden_state.shape[-1])

        router_logits = gate_layer(gate_hidden_flat).astype(jnp.promote_types(self.dtype, jnp.float32))

        # Same gate contract as the fused and dense paths: ``after_gate`` edits the
        # logits, the model's ``normalize_gate_logits`` (identity for sigmoid /
        # pre-scored routers) replaces the default softmax, and selection runs on
        # those normalized scores (top-k of raw logits picks the right experts but
        # combines them with logit-valued weights).
        if hooks.after_gate is not None:
            router_logits = hooks.after_gate(router_logits)
        if hooks.normalize_gate_logits is not None:
            router_probs = hooks.normalize_gate_logits(router_logits)
        else:
            router_probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)

        if reform_router_probs_fn is not None:
            router_probs = reform_router_probs_fn(router_probs)

        if hooks.before_topk is not None:
            router_probs = hooks.before_topk(router_probs)

        if validate_inputs:
            self._validate_routing_inputs(hidden_state, router_logits)

        selected_weights, selected_experts = get_experts_location(
            gate_logits=router_probs,
            pre_bias_logits=None,
            select_hook=_wrap_select_hook_with_scale(hooks.select_hook, per_expert_scale),
            refine_weights_hook=hooks.refine_weights_hook,
            num_experts_per_tok=self.num_experts_per_tok,
        )

        if layer_idx is not None:
            # Get top-k logits (before softmax) for comparison
            top_k_logits_pre, _ = jax.lax.top_k(router_logits, self.num_experts_per_tok)
            jax.debug.print("  [ED Router L{}] logits[0]: {}", layer_idx, router_logits[0])
            jax.debug.print(
                "  [ED Router L{}] top_idx[0]: {}, top_logits[0]: {}",
                layer_idx,
                selected_experts[0],
                top_k_logits_pre[0],
            )
            jax.debug.print(
                "  [ED Router L{}] top_weights[0]: {} (sum={})",
                layer_idx,
                selected_weights[0],
                selected_weights[0].sum(),
            )
            jax.debug.print("  [ED Experts L{}] input[0,:5]: {}", layer_idx, hidden_state_flat[0, :5])

        if apply_capacity_constraint:
            selected_experts, selected_weights = self._apply_capacity_constraint(selected_experts, selected_weights)

        # Share dispatch's exact hook order: refine per token, replicate,
        # scale per route, then sort. Scaling already-sorted rows changes the
        # contract for hooks that depend on route order rather than pointwise
        # multiplication alone.
        sorted_inputs, sort_order, _, group_sizes, sorted_experts, inverse_order = permute(
            inputs=hidden_state,
            gate_logits=router_probs,
            preselected_routing=(selected_weights, selected_experts),
            num_experts_per_tok=self.num_experts_per_tok,
            num_experts=self.n_routed_experts,
            dtype=self.dtype,
            layer_idx=layer_idx,
            refine_inputs_hook=hooks.refine_inputs_hook,
            scale_replicated_inputs=hooks.scale_replicated_inputs,
            return_inverse=True,
        )
        out_sorted = expert_layer(sorted_inputs, group_sizes, sorted_experts)
        unsort_order = inverse_order if inverse_order is not None else jnp.argsort(sort_order)
        out_unsorted = sort_activations(out_sorted, unsort_order, inverse_indices=sort_order)
        out_unflat = out_unsorted.reshape(batch_size * seq_len, self.num_experts_per_tok, hidden_size)

        if hooks.before_combine is not None:
            out_unflat, selected_weights = hooks.before_combine(out_unflat, selected_weights)

        combine_weights = (
            hooks.output_weights_hook(selected_weights) if hooks.output_weights_hook is not None else selected_weights
        )
        output = jnp.sum(out_unflat * combine_weights[..., None], axis=1).reshape(batch_size, seq_len, hidden_size)

        if layer_idx is not None:
            jax.debug.print("  [ED Experts L{}] output[0,:5]: {}", layer_idx, output.reshape(-1, hidden_size)[0, :5])

        if hooks.finalize_output is not None:
            output = hooks.finalize_output(output)

        if output_metrics:
            metrics = self._compute_metrics(
                router_logits,
                router_probs,
                selected_experts,
                selected_weights,
                group_sizes,
            )
            return output, metrics
        return output, router_logits

    @abstractmethod
    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden_dim"],
        **kwargs,
    ) -> tuple[Float[Array, "batch seq hidden_dim"], MoeMetrics]:
        """Run the MoE forward pass; concrete subclasses must implement this.

        Subclasses are expected to own their gate layer and expert kernels
        and to dispatch into :meth:`moe_call` (or build a custom routing
        pipeline on top of the helpers provided by :class:`BaseMoeModule`).

        Args:
            hidden_states: Input hidden states of shape ``[B, S, H]``.
            **kwargs: Subclass-specific extra arguments (e.g. attention
                outputs that get summed back in via a shared-expert path).

        Returns:
            Tuple ``(output, metrics)`` where ``output`` has the same shape
            as ``hidden_states`` and ``metrics`` is a :class:`MoeMetrics`
            holding routing diagnostics and auxiliary losses.
        """
        pass
