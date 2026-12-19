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

"""Mixture-of-Experts (MoE) base module and distributed fused/dense/standard dispatch engines."""

from __future__ import annotations

import inspect
import math
import typing
import typing as tp
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any

import jax
import numpy as np
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    GroupedMatmulConfig,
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
    _moe_row_gather_kernels,
    _moe_row_gather_quantized_kernel,
    _moe_row_gather_sum_entry,
    _moe_row_gather_sum_packed_kernel,
    build_ep_traffic_matrix,
    chunk_group_sizes,
    ep_batch_receive_buffer_rows,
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
from ._expert_stats import maybe_record_group_sizes
from ._layout_planner import auto_moe_chunk_size, ep_carries_batch_inactive_reason, validate_moe_layout

if typing.TYPE_CHECKING:
    from easydel.infra.base_config import EasyDeLBaseConfig

logger = get_logger(__name__)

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

_TRAINING_GMM_TILES = {(96, 5120, 2304): (1024, 1152), (96, 2304, 5120): (1152, 1280)}
_TRAINING_GMM_ROWS = (1536, 49152)
_INKLING2_TRAINING_EXPERT_COUNTS = frozenset({8, 16, 32, 64, 128})
_INKLING2_TRAINING_GMM_ROWS = (1536, 262144)
_INKLING2_DOWN_XLA_VMEM_ROW_LIMIT = 49152
_CT_FIRST_DW_FAMILIES = {(288, 4096, 512): (32768, 262144)}
_CT_FIRST_DW_DIMS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((0,), (0,)), ((), ())), lhs_ragged_dimensions=(0,), rhs_group_dimensions=()
)
_DEFERRED_WINDOW_ALIGN = 1024
_DEFERRED_WINDOW_ALIGN_SMALL = 512
_RANKED_ORDER_MAX_PAIRS = 2048
_LIVE_COMBINE_MIN_LOCAL_ROWS = 8192
_DMA_ROW_GATHER_MIN_ROWS = 20480

SharedExpertKernels = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def _is_tpu_v5p() -> bool:
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.get_tpu_info().chip_version.value == "v5p"


def _collect_blockers(checks: tp.Sequence[tuple[str, bool]]) -> list[str]:
    return [why for why, bad in checks if bad]


def _hierarchical_tpu_all_gather_groups(axis_size: int) -> tuple[list[list[int]], ...] | None:
    """Factor a large TPU FSDP axis into stages of size ``<= 8`` preserving shard order."""
    if axis_size <= 8:
        return None
    factors: list[int] = []
    rem = int(axis_size)
    if rem % 4 == 0:
        factors.append(4)
        rem //= 4
    while rem > 8:
        picked = next((c for c in (4, 8, 6, 5, 3, 2) if rem % c == 0), None)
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
        stages.append(
            [
                [outer + off + m * stride for m in range(factor)]
                for outer in range(0, axis_size, block)
                for off in range(stride)
            ]
        )
        stride = block
    return tuple(stages)


def _default_ffn_activation(
    act_fn: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array, jax.Array | None], jax.Array]:
    """Return ``act_fn(x0) * x1`` for gated experts, or ``act_fn(x0)`` when ``x1 is None``."""

    def ffn_activation(x0: jax.Array, x1: jax.Array | None) -> jax.Array:
        return act_fn(x0) if x1 is None else act_fn(x0) * x1

    return ffn_activation


class _QuantizedRows(tp.NamedTuple):
    """Dispatch rows in the A8 form of ``grouped_matmul_channelwise``."""

    codes: jax.Array
    scale: jax.Array


class _PackedRows(tp.NamedTuple):
    """Down-projection rows as int32 in the ``moe_row_gather`` paired DMA layout."""

    packed: jax.Array
    hidden: int
    pair_width: int


def _prefill_prequantize_dispatch_rows(consumers: tp.Sequence[tuple[tp.Any, int | None]]) -> bool:
    """Whether prefill deferred dispatch quantizes source token rows once before the gather."""
    if not consumers or not is_inference_mode() or inference_mode_forces_decode():
        return False
    return all(
        isinstance(kernel, tuple) and bits == 8 and jnp.dtype(kernel[0].dtype) == jnp.dtype(jnp.int8)
        for kernel, bits in consumers
    )


def _channelwise_grouped_platform(rows, codes, activation_bits, *, force_xla=False):
    """Pick ``'pallas'`` or ``'xla'`` for an integer-mode (4 / 8 / 16) expert grouped matmul."""
    if (
        force_xla
        or rows.dtype != jnp.bfloat16
        or codes.dtype not in (jnp.int4, jnp.int8)
        or jax.default_backend() != "tpu"
    ):
        return "xla"
    if is_inference_mode():
        if (
            len(codes.shape) != 3
            or grouped_matmul_channelwise_pallas_tiles(
                rows.shape[0], codes.shape, codes.dtype, activation_bits=int(activation_bits)
            )
            is None
        ):
            return "xla"
        return "pallas" if _is_tpu_v5p() else "xla"
    measured_rows = 0 < rows.shape[0] <= 128 or (activation_bits == 4 and 1280 <= rows.shape[0] <= 81920)
    if (
        activation_bits not in (4, 16)
        or (activation_bits == 4 and codes.dtype != jnp.int4)
        or not measured_rows
        or codes.shape not in ((128, 2560, 1280), (128, 640, 2560))
    ):
        return "xla"
    return "pallas" if _is_tpu_v5p() else "xla"


def _training_gmm_tiles(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> tuple[int, int, int] | None:
    """Measured Pallas ``(block_m, block_k, block_n)`` for dense bf16 training grouped matmul, else ``None``."""
    if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
        return None
    shape, rows_i = tuple(int(d) for d in kernel_shape), int(rows)
    if (tiles := _TRAINING_GMM_TILES.get(shape)) is not None:
        return (
            (128 if rows_i <= 12288 else 256, *tiles)
            if _TRAINING_GMM_ROWS[0] <= rows_i <= _TRAINING_GMM_ROWS[1]
            else None
        )
    if len(shape) == 3 and shape[0] in _INKLING2_TRAINING_EXPERT_COUNTS:
        experts, k_dim, n_dim = shape
        if not _INKLING2_TRAINING_GMM_ROWS[0] <= rows_i <= _INKLING2_TRAINING_GMM_ROWS[1]:
            return None
        rpe = rows_i // experts
        if (k_dim, n_dim) == (2304, 2304):
            return (128 if rpe <= 128 else (256 if rpe < 1024 else 512), 1152, 1152)
        if (k_dim, n_dim) == (1152, 2304):
            if rows_i >= _INKLING2_DOWN_XLA_VMEM_ROW_LIMIT:
                return (128 if rpe <= 512 else (256 if rpe < 2048 else 512), 1152, 1152)
            if experts >= 16:
                return (128 if rpe <= 512 else 256, 1152, 1152)
    return None


def _training_gmm_uses_pallas_forward(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> bool:
    """Whether a measured training GMM family runs Pallas in both forward and backward."""
    if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16) or len(kernel_shape) != 3:
        return False
    experts, k_dim, n_dim = (int(d) for d in kernel_shape)
    rows_i = int(rows)
    if (
        experts not in _INKLING2_TRAINING_EXPERT_COUNTS
        or not _INKLING2_TRAINING_GMM_ROWS[0] <= rows_i <= _INKLING2_TRAINING_GMM_ROWS[1]
    ):
        return False
    return (k_dim, n_dim) == (2304, 2304) or (
        (k_dim, n_dim) == (1152, 2304) and rows_i >= _INKLING2_DOWN_XLA_VMEM_ROW_LIMIT
    )


def _xla_forward_pallas_backward_gmm(
    rows: jax.Array,
    kernel: jax.Array,
    group_sizes: jax.Array,
    *,
    xla_kws: dict[str, tp.Any],
    pallas_kws: dict[str, tp.Any],
) -> jax.Array:
    """Dense grouped matmul with XLA forward and measured Pallas backward."""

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
    """Measured Pallas config for a dense bf16 training grouped matmul on TPU v5p, else ``None``."""
    if is_inference_mode() or jax.default_backend() != "tpu" or rows.dtype != jnp.bfloat16:
        return None
    tiles = _training_gmm_tiles(rows.shape[0], kernel.shape, kernel.dtype)
    if tiles is None or not _is_tpu_v5p():
        return None
    block_m, block_k, block_n = tiles
    return GroupedMatmulConfig(
        platform="pallas", bypass_xla_tiling=True, block_m=block_m, block_k=block_k, block_n=block_n
    )


def _ct_first_dw_shape(rows: int, kernel_shape: tuple[int, ...], dtype: tp.Any) -> bool:
    """Whether a dense bf16 training grouped matmul is a listed cotangent-first weight-gradient family."""
    bounds = _CT_FIRST_DW_FAMILIES.get(tuple(int(d) for d in kernel_shape))
    if bounds is None or jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
        return False
    return bounds[0] <= int(rows) <= bounds[1] and int(rows) % 32 == 0


def _use_ct_first_dw(rows: jax.Array, kernel: jax.Array) -> bool:
    if is_inference_mode() or jax.default_backend() != "tpu" or rows.dtype != jnp.bfloat16 or kernel.ndim != 3:
        return False
    return _ct_first_dw_shape(rows.shape[0], kernel.shape, kernel.dtype) and _is_tpu_v5p()


def _xla_ct_first_dw_gmm(
    rows: jax.Array, kernel: jax.Array, group_sizes: jax.Array, *, xla_kws: dict[str, tp.Any]
) -> jax.Array:
    """XLA grouped matmul computing ``dW`` cotangent-first via ``swapaxes(ragged_dot_general(ct, x), 1, 2)``."""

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
        return dx, jnp.swapaxes(dw_t, 1, 2).astype(w.dtype), np.zeros(g.shape, jax.dtypes.float0)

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
    """Grouped-matmul ``block_m`` for stacked experts, rounded up to a power of two in ``[8|16, 128]``."""
    rows_per_expert = -(-int(buffer_rows) // max(1, int(num_experts)))
    min_tile = 16 if _is_tpu_v6_or_newer() else 8
    return min(128, max(min_tile, 1 << max(0, int(rows_per_expert) - 1).bit_length()))


def _deferred_window_rows(total_rows: int, ep_size: int, override: int | None) -> int:
    """Static rows per window of inference-mode ``moe_defer_tp_reduce`` dispatch."""
    if override is not None:
        return max(1, min(int(override), total_rows))
    if ep_size <= 1:
        return total_rows
    rows = -(-5 * total_rows // (4 * ep_size))
    align = _DEFERRED_WINDOW_ALIGN if rows >= _DEFERRED_WINDOW_ALIGN else _DEFERRED_WINDOW_ALIGN_SMALL
    return min(-(-rows // align) * align, total_rows)


def _stable_order(sort_keys: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``(order, positions)``: stable argsort of ``sort_keys`` and its inverse permutation."""
    pairs = int(sort_keys.shape[0])
    if pairs > _RANKED_ORDER_MAX_PAIRS:
        order = jnp.argsort(sort_keys).astype(jnp.int32)
        return order, jnp.argsort(order).astype(jnp.int32)
    ids = jnp.arange(pairs, dtype=jnp.int32)
    keys = sort_keys.astype(jnp.int32)
    other, mine = keys[None, :], keys[:, None]
    positions = jnp.sum((other < mine) | ((other == mine) & (ids[None, :] < ids[:, None])), axis=1, dtype=jnp.int32)
    order = jnp.sum(jnp.where(positions[None, :] == ids[:, None], ids[None, :], 0), axis=1, dtype=jnp.int32)
    return order, positions


def _wrap_select_hook_with_scale(
    base_select: Callable[..., tuple[jax.Array, jax.Array]] | None, scale: jax.Array | None
) -> Callable[..., tuple[jax.Array, jax.Array]] | None:
    """Wrap a routing ``select_hook`` to multiply top-k weights by ``scale[indices]``."""
    if scale is None:
        return base_select

    def _scaled_select(
        router_logits: jax.Array, pre_bias_logits: jax.Array | None, k: int
    ) -> tuple[jax.Array, jax.Array]:
        weights, indices = (
            base_select(router_logits, pre_bias_logits, k)
            if base_select is not None
            else jax.lax.top_k(router_logits, k)
        )
        return weights * scale[indices].astype(weights.dtype), indices

    return _scaled_select


def _ring_reduce_scatter_applies(shape, axis_name, axis_size: int, scatter_dimension: int) -> bool:
    """Whether :func:`_reduce_scatter` runs its two bidirectional ``ppermute`` rings."""
    name = axis_name[0] if isinstance(axis_name, tuple) and len(axis_name) == 1 else axis_name
    n, other = int(axis_size), 1 - scatter_dimension
    return (
        isinstance(name, str)
        and len(shape) == 2
        and n >= 2
        and not shape[scatter_dimension] % n
        and not (shape[other] % 2)
    )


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
    """Sum ``x`` over ``axis_name`` inside ``shard_map`` and keep this shard's block along ``scatter_dimension``."""
    out_dtype = jnp.dtype(out_dtype or x.dtype)
    wire_dtype = jnp.dtype(wire_dtype or x.dtype)
    name = axis_name[0] if isinstance(axis_name, tuple) and len(axis_name) == 1 else axis_name
    n, other = int(axis_size), 1 - scatter_dimension
    if not _ring_reduce_scatter_applies(x.shape, axis_name, axis_size, scatter_dimension):
        if row_add is not None:
            raise ValueError("row_add needs the ring reduce-scatter")
        return jax.lax.psum_scatter(
            x.astype(wire_dtype), axis_name, scatter_dimension=scatter_dimension, tiled=True
        ).astype(out_dtype)
    if row_add is not None and (scatter_dimension != 1 or (x.shape[0] // 2) % row_add[0].shape[0]):
        raise ValueError("row_add needs scatter_dimension 1 and rows dividing half of x's rows")
    size, half = x.shape[scatter_dimension] // n, x.shape[other] // 2
    index = jax.lax.axis_index(name)

    def block(lead: int, j) -> jax.Array:
        starts, sizes = [0, 0], [0, 0]
        starts[other], sizes[other] = lead * half, half
        starts[scatter_dimension], sizes[scatter_dimension] = j * size, size
        part = jax.lax.dynamic_slice(x, starts, sizes)
        if row_add is not None:
            rows, row_start = row_add
            r = rows.shape[0]
            seg = jnp.clip(row_start - lead * half, 0, half - r)
            cur = jax.lax.dynamic_slice_in_dim(part, seg, r, axis=0)
            add = jax.lax.dynamic_slice_in_dim(rows, j * size, size, axis=1)
            new = jnp.where(lead * half + seg == row_start, (cur + add).astype(part.dtype), cur)
            part = jax.lax.dynamic_update_slice_in_dim(part, new, seg, axis=0)
        return part.astype(jnp.float32)

    def ring(lead: int, step: int) -> jax.Array:
        perm = [(j, (j + step) % n) for j in range(n)]
        acc = block(lead, (index - step) % n)
        for s in range(n - 1):
            acc = jax.lax.ppermute(acc.astype(wire_dtype), name, perm).astype(jnp.float32) + block(
                lead, (index - step * (s + 2)) % n
            )
        return acc.astype(out_dtype)

    return jnp.concatenate([ring(0, 1), ring(1, -1)], axis=other)


def _expert_axis_sum(
    partial: jax.Array, ep_axes: tuple[str, ...], ep_size: int, dtype, *, gather_rounded: bool, rounded_wire=False
) -> jax.Array:
    """Sum an fp32 ``[rows, H]`` partial over the expert axis inside ``shard_map``, returned in ``dtype``."""
    if gather_rounded and partial.shape[0] % ep_size == 0 and jnp.dtype(dtype).itemsize < 4:
        partial = jax.lax.psum_scatter(
            partial.astype(dtype) if rounded_wire else partial, ep_axes, scatter_dimension=0, tiled=True
        )
        return jax.lax.all_gather(partial.astype(dtype), ep_axes, axis=0, tiled=True)
    return jax.lax.psum(partial, ep_axes).astype(dtype)


def resolve_moe_defer_tp_reduce(
    setting: bool | None,
    *,
    path: tp.Literal["replicated", "chunked"],
    blockers: tp.Sequence[str],
    ep_size: int,
) -> bool:
    """Whether the fused MoE defers TP reduction until after the top-k combine on ``path``."""
    if setting is None:
        return (not blockers and jax.default_backend() == "tpu") if path == "chunked" else (not blockers and ep_size > 1)
    if not bool(setting):
        return False
    if blockers:
        logger.warn_once(f"moe_defer_tp_reduce is set but inactive here: {', '.join(blockers)}.")
        return False
    return True


def _eval_shared_expert(shared_expert: tp.Any, hidden_state: jax.Array) -> jax.Array:
    """Invoke a shared-expert module or callable and unwrap optional ``(output, aux)`` tuples."""
    out = shared_expert(hidden_state)
    return out[0] if isinstance(out, tuple) else out


def _shared_expert_fold_spec(
    shared_expert: tp.Any, *, hidden_size: int, tp_size: int
) -> tuple[SharedExpertKernels, Callable[[jax.Array, jax.Array], jax.Array]] | None:
    """Return ``(kernels, combine)`` for folding a W8A8 gated-MLP ``shared_expert`` into deferred dispatch, or ``None``."""
    from ejkernel.modules import resolve_mlp_combine  # pyright: ignore[reportMissingTypeStubs]

    from easydel.layers.layouts import tensor_parallel_size
    from easydel.layers.linears import ParallelLinearQuantized
    from easydel.layers.mlp import GatedMLP, _act_name, _declared_combine, _mesh_supported

    config = getattr(shared_expert, "config", None)
    gate_up, down = getattr(shared_expert, "gate_up_proj", None), getattr(shared_expert, "down_proj", None)
    if config is None or not all(isinstance(p, ParallelLinearQuantized) for p in (gate_up, down)):
        return None
    if (
        not getattr(config, "use_fused_mlp", True)
        or check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        or _mesh_supported(config) is None
    ):
        return None
    for proj in (gate_up, down):
        runtime_cfg, proj_cfg = getattr(proj, "_runtime_config", None), getattr(proj, "config", None)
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
    if (
        tuple(gu_codes.shape) != (hidden_size, 2 * inter)
        or int(dn_codes.shape[1]) != hidden_size
        or int(gu_scales.size) != 2 * inter
        or int(dn_scales.size) != hidden_size
        or max(1, int(tensor_parallel_size(config, arr=gu_codes))) != tp_size
        or inter % tp_size
    ):
        return None
    kernels = (
        gu_codes,
        gu_scales.reshape(1, -1).astype(jnp.float32),
        dn_codes,
        dn_scales.reshape(1, -1).astype(jnp.float32),
    )
    return kernels, resolve_mlp_combine(act, tuple(act_params))


def _shared_expert_rows(
    rows: jax.Array, kernels: SharedExpertKernels, combine: Callable[[jax.Array, jax.Array], jax.Array]
) -> jax.Array:
    """W8A8 shared expert on ``rows`` using one-group int8 ``grouped_matmul_channelwise`` calls."""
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
    if (
        not bool(getattr(config, "moe_shared_expert_fused_kernel", False))
        or not is_inference_mode()
        or jax.default_backend() != "tpu"
    ):
        return None
    from easydel.layers.mlp import _act_name, _declared_combine

    declared = _declared_combine(shared_expert)
    act, act_params = declared if declared is not None else (_act_name(config, shared_expert), ())
    return None if act is None else (str(act), tuple(float(v) for v in act_params))


def _shared_expert_rows_fused(
    rows: jax.Array, kernels: SharedExpertKernels, act: tuple[str, tuple[float, ...]]
) -> jax.Array | None:
    """``_shared_expert_rows`` via eJKernel's ``shared_expert_w8a8`` Pallas kernel, or ``None`` if unsupported."""
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        shared_expert_w8a8,
        shared_expert_w8a8_unsupported_reason,
    )

    gu_codes, gu_scales, dn_codes, dn_scales = kernels
    if shared_expert_w8a8_unsupported_reason(rows, gu_codes, gu_scales, dn_codes, dn_scales) is not None:
        return None
    return shared_expert_w8a8(
        jax.lax.optimization_barrier(rows),
        gu_codes,
        gu_scales,
        dn_codes,
        dn_scales,
        activation=act[0],
        act_params=act[1],
        platform="pallas",
    )


def _fused_segment_acts(
    expert_layer: tp.Any, shared_expert: tp.Any
) -> tuple[tuple[str, tuple[float, ...]], tuple[str, tuple[float, ...]] | None] | None:
    """Routed and shared ``(activation, act_params)`` for ``moe_decode_fused_segment_kernel``, or ``None``."""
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
    """Run one expert shard's decode MoE segment through eJKernel's ``moe_decode_fused_w8a8``."""
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        moe_decode_fused_w8a8,
        moe_decode_fused_w8a8_unsupported_reason,
    )

    (gate_codes, gate_scales), (up_codes, up_scales), (down_codes, down_scales) = kernels
    shared = tuple(shared_kernels) if shared_kernels is not None else (None, None, None, None)
    operands = (x2d, experts, combine_weights, gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales)
    routed_act, shared_act = acts
    if (shared_kernels is not None and shared_act is None) or moe_decode_fused_w8a8_unsupported_reason(
        *operands, control, *shared
    ) is not None:
        return None
    return moe_decode_fused_w8a8(
        jax.lax.optimization_barrier(x2d),
        *operands[1:],
        control,
        *shared,
        activation=routed_act[0],
        act_params=routed_act[1],
        shared_activation=shared_act[0] if shared_act is not None else "silu",
        shared_act_params=shared_act[1] if shared_act is not None else (),
        platform="pallas",
    )


@dataclass(frozen=True)
class _MoeDispatchContext:
    """Resolved trace-time configuration and helpers for one fused-MoE ``shard_map`` invocation."""

    config: tp.Any
    dtype: jnp.dtype
    hidden_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    layer_idx: int | None
    expert_axis_name: str | tuple[str, ...]
    tensor_axis_name: str
    fsdp_axis_name: str | None
    ep_size: int
    tp_size: int
    fsdp_size: int
    use_expert_tensor: bool
    use_ring_of_experts: bool
    ep_carries_batch: bool
    moe_chunk_size: int | None
    row_gather_kernel: bool | None
    defer_tp_reduce: bool
    replicated_deferred_dispatch: bool
    use_local_expert_ffn: bool
    local_out_replicated: bool
    local_ffn_window_rows: int | None
    decode_replicated_out: bool
    fuse_post_write: bool
    gather_expert_weights_over_fsdp: bool
    prequantize_dispatch_rows: bool
    quant_rule: tp.Any
    use_quantized_ragged_dot: bool
    gmm_kws: dict[str, tp.Any]
    dense_gmm_tile_fallback: bool
    fused_gmm_act: str | None
    fused_gmm_act_params: tuple[float, ...] | None
    ffn_activation: Callable[[jax.Array, jax.Array | None], jax.Array]
    act_bits: tuple[int | None, int | None, int | None, int | None]
    platforms: tuple[str | None, str | None, str | None, str | None]
    hooks: MoeFusedHooks
    shared_combine: Callable | None
    shared_fused_act: tuple[str, tuple[float, ...]] | None
    fused_segment_acts: tuple[tp.Any, tp.Any] | None
    post_expert_norm_eps: float

    def replica_id(self, expert_shard_id: jax.Array) -> jax.Array:
        tp_id = jax.lax.axis_index(self.tensor_axis_name)
        return tp_id if self.ep_carries_batch else expert_shard_id * self.tp_size + tp_id

    def route_flat_tokens(
        self,
        x: jax.Array,
        gate_logits: jax.Array,
        *,
        active_select_hook: Callable | None,
        replica_id: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Flatten tokens, route top-k experts, refine inputs, record stats, and return combine weights."""
        tokens = x.shape[0] * x.shape[1]
        x2d = shared_source = x.reshape(tokens, self.hidden_size)
        weights, experts = get_experts_location(
            gate_logits=gate_logits,
            pre_bias_logits=None,
            select_hook=active_select_hook,
            refine_weights_hook=self.hooks.refine_weights_hook,
            num_experts_per_tok=self.num_experts_per_tok,
        )
        if self.hooks.refine_inputs_hook is not None:
            x2d = self.hooks.refine_inputs_hook(x2d, weights, x.shape)
        maybe_record_group_sizes(
            jnp.bincount(jnp.ravel(experts).astype(jnp.int32), length=self.n_routed_experts),
            num_experts=self.n_routed_experts,
            layer_idx=self.layer_idx,
            replica_id=replica_id,
        )
        combine_weights = weights if self.hooks.output_weights_hook is None else self.hooks.output_weights_hook(weights)
        return x2d, shared_source, weights, experts, combine_weights

    def permute_tokens(
        self,
        inputs: jax.Array,
        gate_logits: jax.Array,
        expert_shard_id: jax.Array,
        *,
        active_select_hook: Callable | None,
        roll_to_expert_id: jax.Array | int | None = None,
        preselected_routing: tuple[jax.Array, jax.Array] | None = None,
        disable_hooks: bool = False,
    ) -> tuple[Array, Array, Array, Array, Array]:
        return permute(
            inputs=inputs,
            gate_logits=gate_logits,
            preselected_routing=preselected_routing,
            pre_bias_logits=None,
            use_custom_sort_vjp=True,
            row_gather_kernel=self.row_gather_kernel,
            roll_to_expert_id=roll_to_expert_id,
            num_experts_per_tok=self.num_experts_per_tok,
            num_experts=self.n_routed_experts,
            dtype=self.dtype,
            select_hook=None if disable_hooks else active_select_hook,
            refine_weights_hook=None if disable_hooks else self.hooks.refine_weights_hook,
            refine_inputs_hook=None if disable_hooks else self.hooks.refine_inputs_hook,
            scale_replicated_inputs=None if disable_hooks else self.hooks.scale_replicated_inputs,
            layer_idx=self.layer_idx if (not disable_hooks or isinstance(self.layer_idx, int)) else None,
            record_replica_id=self.replica_id(expert_shard_id),
        )

    def unpermute_tokens(
        self,
        intermediate: jax.Array,
        sorted_sel: jax.Array,
        weights: jax.Array,
        *,
        batch_size: int,
        sequence_length: int,
        use_output_weights_hook: bool = True,
    ) -> jax.Array:
        return unpermute(
            intermediate,
            sorted_sel,
            weights,
            batch_size=batch_size,
            sequence_length=sequence_length,
            use_custom_sort_vjp=True,
            row_gather_kernel=self.row_gather_kernel,
            weight_modif_fn=self.hooks.output_weights_hook if use_output_weights_hook else None,
            num_experts_per_tok=self.num_experts_per_tok,
            dtype=self.dtype,
        )

    def mask_dispatch_tail(self, t: jax.Array, group_sizes: jax.Array) -> jax.Array:
        """Zero unwritten rows past ``sum(group_sizes)`` during EP training so backward tails stay finite."""
        if self.ep_size <= 1 or is_inference_mode():
            return t
        keep = jnp.arange(t.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes)
        return jnp.where(keep[:, None], t, jnp.zeros_like(t))


def _moe_gather_fsdp_params(
    ctx: _MoeDispatchContext,
    kernels: tuple[jax.Array | None, ...],
    biases_and_norm: tuple[jax.Array | None, ...],
) -> tuple[tuple[jax.Array | None, ...], tuple[jax.Array | None, ...]]:
    """All-gather ZeRO-3 FSDP-sharded expert weights/biases once per layer inside ``shard_map``."""
    stages = _hierarchical_tpu_all_gather_groups(ctx.fsdp_size) if jax.default_backend() == "tpu" else None

    def _gather(t: jax.Array | None, *, is_bias: bool = False) -> jax.Array | None:
        if t is None or (ctx.use_expert_tensor and is_bias):
            return t
        axis = 1 if ctx.use_expert_tensor else 0
        if stages is not None and not is_bias and t.ndim >= 2:
            out = t
            for groups in stages:
                out = jax.lax.all_gather(out, ctx.fsdp_axis_name, axis=axis, axis_index_groups=groups, tiled=True)
            return out
        return jax.lax.all_gather(t, ctx.fsdp_axis_name, axis=axis, tiled=True)

    return tuple(_gather(k) for k in kernels), tuple(_gather(b, is_bias=True) for b in biases_and_norm)


def _moe_fake_quant_kernels(
    ctx: _MoeDispatchContext, wi: jax.Array | None, wu: jax.Array | None, gup: jax.Array | None, wd: jax.Array
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array]:
    """Discretize stacked expert kernels for QAT when not using narrow ``qragged_dot``."""

    def _fq(t: jax.Array | None, *, tp_sharded: bool) -> jax.Array | None:
        if t is None:
            return None
        return spx.quantization.fake_quant(
            t,
            rule=ctx.quant_rule,
            contracting_axes=(1,),
            is_weight=True,
            calibration_axis_name=ctx.tensor_axis_name if tp_sharded and ctx.tp_size > 1 else None,
        )

    return (
        _fq(wi, tp_sharded=False),
        _fq(wu, tp_sharded=False),
        _fq(gup, tp_sharded=False),
        _fq(wd, tp_sharded=True),
    )


def _moe_run_expert_gmm(
    ctx: _MoeDispatchContext,
    rows,
    kernel,
    group_sizes: jax.Array,
    *,
    tp_sharded_contraction: bool = False,
    activation_bits=None,
    grouped_platform=None,
    mask_padding: bool = True,
    skip_zero_init: bool = False,
    packed_out: bool = False,
    expected_rows: int | None = None,
    fuse_act: str | None = None,
    fuse_act_params: tuple[float, ...] | None = None,
):
    """Execute one expert grouped matmul across quantized, QAT, training-tuned, and inference paths."""
    out_dtype = ctx.gmm_kws.get("preferred_element_type", jnp.bfloat16)
    if isinstance(rows, _QuantizedRows) or (isinstance(kernel, tuple) and activation_bits is not None):
        from ejkernel.modules import grouped_matmul_channelwise

        codes, scales = kernel
        is_qrows = isinstance(rows, _QuantizedRows)
        probe_rows = jax.ShapeDtypeStruct(rows.codes.shape, jnp.bfloat16) if is_qrows else rows
        platform = grouped_platform or _channelwise_grouped_platform(
            probe_rows, codes, activation_bits, force_xla=ctx.config.moe_force_xla_gmm
        )
        kw: dict[str, tp.Any] = dict(
            activation_bits=activation_bits, platform=platform, preferred_element_type=out_dtype
        )
        if is_qrows:
            return grouped_matmul_channelwise(rows.codes, codes, scales, group_sizes, lhs_scale=rows.scale, **kw)
        if not mask_padding:
            kw["mask_padding"] = False
        pair_width = None
        if (
            packed_out
            and platform == "pallas"
            and not mask_padding
            and jnp.dtype(out_dtype) == jnp.dtype(jnp.bfloat16)
            and rows.shape[0] % 32 == 0
        ):
            from ejkernel.modules import grouped_matmul_channelwise_packed_pair_width

            pair_width = grouped_matmul_channelwise_packed_pair_width(
                rows.shape[0], codes.shape, codes.dtype, activation_bits=activation_bits
            )
        if pair_width is not None:
            packed = grouped_matmul_channelwise(rows, codes, scales, group_sizes, packed_pair_width=pair_width, **kw)
            return _PackedRows(packed, int(codes.shape[2]), int(pair_width))
        return grouped_matmul_channelwise(rows, codes, scales, group_sizes, **kw)
    collective_axis = ctx.tensor_axis_name if (tp_sharded_contraction and ctx.tp_size > 1) else None
    if ctx.use_quantized_ragged_dot and not isinstance(kernel, tuple):
        return spx.quantization.qragged_dot(
            rows,
            kernel,
            group_sizes,
            rule=ctx.quant_rule,
            precision=ctx.gmm_kws.get("precision"),
            preferred_element_type=out_dtype,
            calibration_axis_name=collective_axis,
        )
    if ctx.quant_rule is not None and ctx.quant_rule.act_qtype is not None:
        rows = spx.quantization.fake_quant(
            rows,
            rule=ctx.quant_rule,
            contracting_axes=(rows.ndim - 1,),
            is_weight=False,
            calibration_axis_name=collective_axis,
        )
    if isinstance(kernel, tuple):
        codes, scales = kernel
        n_groups, k_dim, n_dim = codes.shape
        if codes.dtype == jnp.int8:
            from ejkernel.modules import grouped_matmul_w8a8  # pyright: ignore[reportMissingImports]

            return grouped_matmul_w8a8(rows, codes, scales, group_sizes, preferred_element_type=out_dtype)
        on_pallas = jax.default_backend() == "tpu" and not ctx.config.moe_force_xla_gmm
        tile_m = _expert_tile_m(expected_rows if expected_rows is not None else rows.shape[0], n_groups)
        cfg = GroupedMatmulConfig(
            block_m=tile_m,
            block_k=k_dim if k_dim % 128 == 0 and n_dim % 128 == 0 else 0,
            block_n=n_dim if k_dim % 128 == 0 and n_dim % 128 == 0 else 0,
        )
        return grouped_matmul(
            rows,
            codes,
            group_sizes,
            preferred_element_type=out_dtype,
            rhs_scale=scales.reshape(n_groups, 1, 1, n_dim),
            use_v3=True,
            platform="pallas" if on_pallas else "xla",
            cfg=cfg,
        )
    if ctx.dense_gmm_tile_fallback and not ctx.use_quantized_ragged_dot:
        if (training_cfg := _training_gmm_config(rows, kernel)) is not None:
            pallas_kws = dict(ctx.gmm_kws, cfg=training_cfg)
            if _training_gmm_uses_pallas_forward(rows.shape[0], kernel.shape, kernel.dtype):
                return grouped_matmul(rows, kernel, group_sizes, **pallas_kws)
            return _xla_forward_pallas_backward_gmm(
                rows, kernel, group_sizes, xla_kws=ctx.gmm_kws, pallas_kws=pallas_kws
            )
        if _use_ct_first_dw(rows, kernel):
            return _xla_ct_first_dw_gmm(rows, kernel, group_sizes, xla_kws=ctx.gmm_kws)
    if (
        is_inference_mode()
        and jax.default_backend() == "tpu"
        and not ctx.config.moe_force_xla_gmm
        and not ctx.use_quantized_ragged_dot
        and jnp.dtype(ctx.dtype) == jnp.bfloat16
        and kernel.ndim == 3
    ):
        n_groups = int(kernel.shape[0])
        eff_rows = int(expected_rows) if expected_rows is not None else int(rows.shape[0])
        if (
            fuse_act is None
            and _is_tpu_v6_or_newer()
            and int(rows.shape[0]) >= 2048
            and eff_rows // max(1, n_groups) >= 128
        ):
            return grouped_matmul(rows, kernel, group_sizes, preferred_element_type=out_dtype, platform="xla")
        v3_cfg = GroupedMatmulConfig(block_m=_expert_tile_m(eff_rows, n_groups), block_k=0, block_n=0)
        v3_extra = {"fuse_act_params": fuse_act_params} if fuse_act_params is not None else {}
        return grouped_matmul(
            rows,
            kernel,
            group_sizes,
            preferred_element_type=out_dtype,
            use_v3=True,
            platform="pallas",
            cfg=v3_cfg,
            fuse_act=fuse_act,
            zero_initialize=mask_padding and not skip_zero_init,
            **v3_extra,
        )
    return grouped_matmul(rows, kernel, group_sizes, **ctx.gmm_kws)


def _moe_run_expert_ffn(
    ctx: _MoeDispatchContext,
    x_rows,
    group_sizes: jax.Array,
    selected_experts: jax.Array,
    *,
    kernels: tuple[tp.Any, tp.Any, tp.Any, tp.Any],
    biases: tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None],
    post_expert_norm_weight: jax.Array | None,
    tp_reduce: bool = True,
    unread_tail: bool = False,
    packed_down: bool = False,
    expected_rows: int | None = None,
    unwritten_down_tail: bool = False,
    skip_tail_mask: bool = False,
):
    """Grouped-matmul expert FFN core shared across all fused dispatch strategies."""
    _, eff_wu, eff_gup, eff_wd = kernels
    wi_bias, wu_bias, gate_up_bias, wd_bias = biases
    if not isinstance(x_rows, _QuantizedRows) and not skip_tail_mask:
        x_rows = ctx.mask_dispatch_tail(x_rows, group_sizes)

    def _proj(idx: int, name: str, bias: jax.Array | None, **extra):
        val = checkpoint_name(
            _moe_run_expert_gmm(
                ctx,
                x_rows,
                kernels[idx],
                group_sizes,
                activation_bits=ctx.act_bits[idx],
                grouped_platform=ctx.platforms[idx],
                expected_rows=expected_rows,
                **extra,
            ),
            name,
        )
        if bias is not None:
            val = val + bias[selected_experts]
        return val if skip_tail_mask else ctx.mask_dispatch_tail(val, group_sizes)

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
        can_fuse_act = (
            ctx.fused_gmm_act is not None
            and not prefer_xla_v6_prefill
            and is_inference_mode()
            and jax.default_backend() == "tpu"
            and not ctx.config.moe_force_xla_gmm
            and not ctx.use_quantized_ragged_dot
            and jnp.dtype(ctx.dtype) == jnp.bfloat16
            and gate_up_bias is None
            and not isinstance(eff_gup, tuple)
            and not isinstance(x_rows, _QuantizedRows)
            and eff_gup.ndim == 3
            and int(eff_gup.shape[2]) % 256 == 0
        )
        if can_fuse_act:
            intermediate_layer = checkpoint_name(
                _moe_run_expert_gmm(
                    ctx,
                    x_rows,
                    eff_gup,
                    group_sizes,
                    activation_bits=ctx.act_bits[2],
                    grouped_platform=ctx.platforms[2],
                    mask_padding=False,
                    expected_rows=expected_rows,
                    fuse_act=ctx.fused_gmm_act,
                    fuse_act_params=ctx.fused_gmm_act_params,
                ),
                "mlp_gate_up",
            )
            used_fused_gate_up_act = True
        else:
            layer_w0, layer_w1 = jnp.split(
                _proj(2, "mlp_gate_up", gate_up_bias, mask_padding=not is_inference_mode()), 2, axis=-1
            )
    else:
        layer_w0 = _proj(0, "mlp_gate", wi_bias)
        layer_w1 = None if eff_wu is None else _proj(1, "mlp_up", wu_bias)

    if not used_fused_gate_up_act:
        intermediate_layer = ctx.ffn_activation(layer_w0, layer_w1)
        if not skip_tail_mask:
            intermediate_layer = ctx.mask_dispatch_tail(intermediate_layer, group_sizes)

    out = _moe_run_expert_gmm(
        ctx,
        intermediate_layer,
        eff_wd,
        group_sizes,
        tp_sharded_contraction=True,
        activation_bits=ctx.act_bits[3],
        grouped_platform=ctx.platforms[3],
        mask_padding=not (unread_tail and is_inference_mode()),
        skip_zero_init=unwritten_down_tail and is_inference_mode(),
        packed_out=packed_down and unread_tail and is_inference_mode() and not tp_reduce,
        expected_rows=expected_rows,
    )
    if isinstance(out, _PackedRows):
        return out
    out = checkpoint_name(out, "mlp_down")

    if not tp_reduce:
        if wd_bias is not None:
            raise ValueError("Deferring the MoE TP reduction requires a bias-free down projection.")
        if post_expert_norm_weight is not None:
            raise ValueError("Deferring the MoE TP reduction is incompatible with post_expert_norm_weight.")
        return out

    if post_expert_norm_weight is not None:
        if ctx.tp_size > 1:
            out = jax.lax.psum(out, ctx.tensor_axis_name)
        if wd_bias is not None:
            full_bias = (
                jax.lax.all_gather(wd_bias, ctx.tensor_axis_name, axis=-1, tiled=True) if ctx.tp_size > 1 else wd_bias
            )
            out = out + full_bias[selected_experts]
        out = ctx.mask_dispatch_tail(out, group_sizes)
        out = apply_expert_rms_norm(out, post_expert_norm_weight, selected_experts, eps=ctx.post_expert_norm_eps)
        out = ctx.mask_dispatch_tail(out, group_sizes)
        if ctx.tp_size > 1:
            local_hd = out.shape[-1] // ctx.tp_size
            out = jax.lax.dynamic_slice_in_dim(
                out, jax.lax.axis_index(ctx.tensor_axis_name) * local_hd, local_hd, axis=-1
            )
        return out

    if ctx.tp_size > 1:
        out = jax.lax.psum_scatter(out, ctx.tensor_axis_name, scatter_dimension=1, tiled=True)
    if wd_bias is not None:
        out = out + wd_bias[selected_experts]
    return out


def _moe_dispatch_replicated_block(
    ctx: _MoeDispatchContext,
    x: jax.Array,
    gate_logits: jax.Array,
    expert_ffn: Callable[..., jax.Array],
    expert_shard_id: jax.Array,
    *,
    active_select_hook: Callable | None,
    preselected_routing: tuple[jax.Array, jax.Array] | None = None,
    defer_tp_reduce: bool = False,
    ring_psum: bool = True,
) -> jax.Array:
    """Unified permute -> FFN -> EP combine -> unpermute for single-pass and chunked blocks."""
    batch_size, sequence_length, _ = x.shape
    if ctx.use_ring_of_experts:
        experts_per_shard = ctx.n_routed_experts // ctx.ep_size
        xs, sorted_sel, weights, group_sizes, selected = ctx.permute_tokens(
            x,
            gate_logits,
            expert_shard_id,
            active_select_hook=active_select_hook,
            roll_to_expert_id=experts_per_shard * expert_shard_id,
            preselected_routing=preselected_routing,
        )
        inter = expert_ffn(xs, group_sizes[:experts_per_shard], selected)
        inter = jnp.where((selected < experts_per_shard)[:, None], inter, 0)
        out = ctx.unpermute_tokens(inter, sorted_sel, weights, batch_size=batch_size, sequence_length=sequence_length)
        return jax.lax.psum(out, ctx.expert_axis_name) if ring_psum else out

    xs, sorted_sel, weights, group_sizes, selected = ctx.permute_tokens(
        x,
        gate_logits,
        expert_shard_id,
        active_select_hook=active_select_hook,
        roll_to_expert_id=None,
        preselected_routing=preselected_routing,
    )
    shard_group_sizes = None
    if ctx.ep_size > 1:
        local_expert_size = ctx.n_routed_experts // ctx.ep_size
        shard_group_sizes = jnp.sum(group_sizes.reshape(-1, local_expert_size), axis=1)
        xs, _, group_sizes, selected = local_permute(
            xs,
            group_sizes[None, :],
            local_expert_size,
            shard_index=expert_shard_id,
            is_offset=True,
            global_sorted_experts=selected,
            use_custom_sort_vjp=True,
        )
    inter = expert_ffn(xs, group_sizes, selected, tp_reduce=not defer_tp_reduce)
    if ctx.ep_size > 1:
        rows = batch_size * sequence_length * ctx.num_experts_per_tok
        if sorted_sel.shape[0] != rows:
            raise ValueError("original_inputs_first_dim does not match the original tensor shape!")
        if is_inference_mode():
            return replicated_expert_psum_unpermute(
                inter,
                shard_group_sizes,
                sorted_sel,
                weights,
                axis_name=ctx.expert_axis_name,
                batch_size=batch_size,
                sequence_length=sequence_length,
                num_experts_per_tok=ctx.num_experts_per_tok,
                dtype=ctx.dtype,
                weight_modif_fn=ctx.hooks.output_weights_hook,
                row_gather_kernel=ctx.row_gather_kernel,
            )
        inter = replicated_expert_combine(inter, shard_group_sizes, axis_name=ctx.expert_axis_name, output_rows=rows)
    out = ctx.unpermute_tokens(inter, sorted_sel, weights, batch_size=batch_size, sequence_length=sequence_length)
    if defer_tp_reduce:
        return jax.lax.psum_scatter(out, ctx.tensor_axis_name, scatter_dimension=2, tiled=True)
    return out


def _moe_dispatch_chunked(
    ctx: _MoeDispatchContext,
    x: jax.Array,
    gate_logits: jax.Array,
    expert_ffn: Callable[..., jax.Array],
    expert_shard_id: jax.Array,
    *,
    active_select_hook: Callable | None,
    explicit_kernels: tuple[jax.Array | None, ...] | None = None,
    pre_shared_local: jax.Array | None = None,
    post_gate_local: jax.Array | None = None,
) -> jax.Array:
    """Chunk-scanned fused-MoE dispatch body (``moe_chunk_size``), including fused post-write VJP."""
    local_batch, local_seq, _ = x.shape
    tokens = local_batch * local_seq
    chunk_size = int(ctx.moe_chunk_size)
    x2d = x.reshape(tokens, ctx.hidden_size)
    selected_weights, selected_experts = get_experts_location(
        gate_logits=gate_logits,
        pre_bias_logits=None,
        select_hook=active_select_hook,
        refine_weights_hook=ctx.hooks.refine_weights_hook,
        num_experts_per_tok=ctx.num_experts_per_tok,
    )
    num_chunks = -(-tokens // chunk_size)
    padded_tokens = num_chunks * chunk_size
    if padded_tokens != tokens:
        pad = ((0, padded_tokens - tokens), (0, 0))
        x2d, selected_weights, selected_experts = (
            jnp.pad(x2d, pad),
            jnp.pad(selected_weights, pad),
            jnp.pad(selected_experts, pad),
        )
    x_chunks = x2d.reshape(num_chunks, chunk_size, ctx.hidden_size)
    weights_chunks = selected_weights.reshape(num_chunks, chunk_size, ctx.num_experts_per_tok)
    experts_chunks = selected_experts.reshape(num_chunks, chunk_size, ctx.num_experts_per_tok)

    if ctx.fuse_post_write and explicit_kernels is not None and post_gate_local is not None:
        k_present = tuple(idx for idx, k in enumerate(explicit_kernels) if k is not None)
        k_diff = tuple(explicit_kernels[idx] for idx in k_present)  # type: ignore[misc]
        has_sh = pre_shared_local is not None
        pc_inputs = (pre_shared_local, post_gate_local) if has_sh else (post_gate_local,)

        def _moe_chunk_single(x_c: jax.Array, w_c: jax.Array, e_c: jax.Array, sd: tuple[jax.Array, ...]) -> jax.Array:
            full_k: list[jax.Array | None] = [None, None, None, None]
            for idx, val in zip(k_present, sd, strict=True):
                full_k[idx] = val
            xs, sorted_sel, weights, group_sizes, selected = ctx.permute_tokens(
                x_c[None, :, :],
                w_c,
                expert_shard_id,
                active_select_hook=None,
                preselected_routing=(w_c, e_c),
                disable_hooks=True,
            )
            inter = expert_ffn(xs, group_sizes, selected, tp_reduce=False, explicit_kernels=tuple(full_k))
            return ctx.unpermute_tokens(
                inter, sorted_sel, weights, batch_size=1, sequence_length=x_c.shape[0], use_output_weights_hook=False
            )[0]

        def _to_routed_3d(out_chunks_arr: jax.Array) -> jax.Array:
            c2d = out_chunks_arr.reshape(padded_tokens, ctx.hidden_size)[:tokens]
            r2d = (
                jax.lax.psum_scatter(c2d, ctx.tensor_axis_name, scatter_dimension=1, tiled=True)
                if ctx.tp_size > 1
                else c2d
            )
            return r2d.reshape(local_batch, local_seq, -1)

        @jax.custom_vjp
        def _fused_post_moe(xc_in, wc_in, ec_in, sd_in, pc_in):
            _, out_chunks_arr = jax.lax.scan(
                lambda _, inp: (None, _moe_chunk_single(inp[0], inp[1], inp[2], sd_in)), None, (xc_in, wc_in, ec_in)
            )
            routed_3d = _to_routed_3d(out_chunks_arr)
            sub_3d = (routed_3d + pc_in[0]).astype(ctx.dtype) if has_sh else routed_3d
            return pc_in[-1][..., None] * sub_3d[..., None, :]

        def _fused_post_moe_fwd(xc_in, wc_in, ec_in, sd_in, pc_in):
            return _fused_post_moe(xc_in, wc_in, ec_in, sd_in, pc_in), (xc_in, wc_in, ec_in, sd_in, pc_in)

        def _fused_post_moe_bwd(res, ct):
            xc_in, wc_in, ec_in, sd_in, pc_in = res
            pg = pc_in[-1]
            d_sub3d = jnp.sum(ct * pg[..., None], axis=-2).astype(ctx.dtype)
            d_r2d = d_sub3d.reshape(tokens, -1)
            d_c2d = jax.lax.all_gather(d_r2d, ctx.tensor_axis_name, axis=1, tiled=True) if ctx.tp_size > 1 else d_r2d
            if padded_tokens != tokens:
                d_c2d = jnp.pad(d_c2d, ((0, padded_tokens - tokens), (0, 0)))
            g_chunks = d_c2d.reshape(num_chunks, chunk_size, ctx.hidden_size)

            def _bwd_scan(d_sd_acc, inp):
                x_c, w_c, e_c, g_c = inp
                prim_c, vjp_fn = jax.vjp(lambda a, b, s: _moe_chunk_single(a, b, e_c, s), x_c, w_c, sd_in)
                dx_c, dw_c, d_sd_c = vjp_fn(g_c)
                return tuple(jnp.add(acc, d) for acc, d in zip(d_sd_acc, d_sd_c, strict=True)), (dx_c, dw_c, prim_c)

            d_sd_out, (dx_chunks, dw_chunks, recomp_chunks) = jax.lax.scan(
                _bwd_scan, tuple(jnp.zeros_like(k) for k in sd_in), (xc_in, wc_in, ec_in, g_chunks)
            )
            routed_3d = _to_routed_3d(recomp_chunks)
            sub_3d = (routed_3d + pc_in[0]).astype(ctx.dtype) if has_sh else routed_3d
            d_pg = jnp.sum(ct * sub_3d[..., None, :], axis=-1).astype(pg.dtype)
            return (
                dx_chunks,
                dw_chunks,
                np.zeros(ec_in.shape, jax.dtypes.float0),
                d_sd_out,
                (d_sub3d.astype(pc_in[0].dtype), d_pg) if has_sh else (d_pg,),
            )

        _fused_post_moe.defvjp(_fused_post_moe_fwd, _fused_post_moe_bwd)
        return _fused_post_moe(x_chunks, weights_chunks, experts_chunks, k_diff, pc_inputs)

    def _scan_body(carry: None, chunk_inputs: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[None, jax.Array]:
        x_c, w_c, e_c = chunk_inputs
        out_c = _moe_dispatch_replicated_block(
            ctx,
            x_c[None, :, :],
            w_c,
            expert_ffn,
            expert_shard_id,
            active_select_hook=active_select_hook,
            preselected_routing=(w_c, e_c),
            defer_tp_reduce=ctx.defer_tp_reduce,
            ring_psum=False,
        )
        return carry, out_c[0]

    _, out_chunks = jax.lax.scan(jax.checkpoint(_scan_body), None, (x_chunks, weights_chunks, experts_chunks))
    combined = out_chunks.reshape(padded_tokens, -1)[:tokens].reshape(local_batch, local_seq, -1)
    return jax.lax.psum(combined, ctx.expert_axis_name) if ctx.use_ring_of_experts else combined


def _moe_local_row_windows(
    ctx: _MoeDispatchContext,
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
    """Inference-only windowed FFN and live-slot combine over this shard's local pairs."""
    tokens, top_k = x2d.shape[0], ctx.num_experts_per_tok
    total_rows = tokens * top_k
    n_windows = -(-total_rows // window_rows)
    pad = n_windows * window_rows - total_rows
    sorted_ids = jnp.minimum(sort_keys[order], experts_per_shard - 1).astype(jnp.int32)
    if pad:
        order = jnp.concatenate([order, jnp.zeros((pad,), order.dtype)])
        sorted_ids = jnp.concatenate([sorted_ids, jnp.full((pad,), experts_per_shard - 1, jnp.int32)])
    ends = jnp.cumsum(group_sizes).astype(jnp.int32)
    starts = ends - group_sizes.astype(jnp.int32)
    n_local = ends[-1]
    x_src = x2d.astype(ctx.dtype)

    # Read module globals dynamically so tests can monkeypatch thresholds/entries.
    live_slot_kernel = total_rows >= _LIVE_COMBINE_MIN_LOCAL_ROWS * max(ctx.ep_size, 1) or (
        ctx.ep_size >= 4 and total_rows >= 16384 and total_rows >= 2048 * ctx.ep_size
    )
    gather_sum = _moe_row_gather_sum_entry(live_slot_kernel=live_slot_kernel)
    from ejkernel.modules import row_gather_sum_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    unread_tail = (
        live_slot_kernel
        and row_gather_sum_unsupported_reason(
            jax.ShapeDtypeStruct((window_rows, x2d.shape[1]), ctx.dtype),
            jax.ShapeDtypeStruct((tokens, top_k), jnp.int32),
            jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
            jnp.float32,
            skip_negative=True,
        )
        is None
    )
    dma_gather = _moe_row_gather_kernels()[0] if window_rows >= _DMA_ROW_GATHER_MIN_ROWS else None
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

    q_src, quantized_gather = None, False
    if ctx.prequantize_dispatch_rows and dma_gather is not None:
        from ejkernel.modules import (  # pyright: ignore
            grouped_matmul_channelwise_quantize_rows,
            quantized_row_gather_unsupported_reason,
        )

        codes, scale = grouped_matmul_channelwise_quantize_rows(x_src, 8)
        quantized_gather = (
            quantized_row_gather_unsupported_reason(
                jax.ShapeDtypeStruct(codes.shape, jnp.int8),
                jax.ShapeDtypeStruct((codes.shape[0],), jnp.float32),
                jax.ShapeDtypeStruct((window_rows,), jnp.int32),
            )
            is None
        )
        q_src = jax.lax.optimization_barrier((codes if quantized_gather else codes.astype(ctx.dtype), scale[:, 0]))

    matmul_combine = (
        n_windows == 1
        and not live_slot_kernel
        and is_inference_mode()
        and inference_mode_forces_decode()
        and bool(getattr(ctx.config, "moe_decode_matmul_combine", False))
    )
    expected_local_rows = min(window_rows, -(-total_rows // max(1, ctx.ep_size)))

    def _window(w) -> jax.Array:
        if n_windows == 1:
            rows, ids, sizes, rel, live = order, sorted_ids, group_sizes.astype(jnp.int32), positions, is_local
        else:
            start = w * window_rows
            rows = jax.lax.dynamic_slice_in_dim(order, start, window_rows)
            ids = jax.lax.dynamic_slice_in_dim(sorted_ids, start, window_rows)
            sizes = jnp.clip(jnp.minimum(ends, start + window_rows) - jnp.maximum(starts, start), 0, window_rows).astype(
                jnp.int32
            )
            rel = positions - start
            live = is_local & (rel >= 0) & (rel < window_rows)
        src_rows = rows // top_k
        if q_src is not None and quantized_gather:
            codes_rows, scale_rows = _moe_row_gather_quantized_kernel()(q_src[0], q_src[1], src_rows)
            gathered = _QuantizedRows(codes_rows, scale_rows[:, None])
        elif q_src is not None:
            gathered = _QuantizedRows(
                dma_gather(q_src[0], src_rows, out_dtype=jnp.int8)[0],
                jnp.take(q_src[1], src_rows, axis=0, mode="clip")[:, None],
            )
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
        slots = jnp.where(live, rel, -1).reshape(tokens, top_k)
        if matmul_combine:
            row_ids = jnp.arange(inter.shape[0], dtype=slots.dtype)
            weight_matrix = jnp.sum(jnp.where(slots[..., None] == row_ids, combine_weights[..., None], 0.0), axis=1)
            return jnp.dot(weight_matrix, inter.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        if isinstance(inter, _PackedRows):
            return _moe_row_gather_sum_packed_kernel()(
                inter.packed, slots, combine_weights, inter.hidden, inter.pair_width, jnp.float32, skip_negative=True
            )
        return gather_sum(inter, slots, combine_weights, jnp.float32, skip_negative=True)

    partial = _window(0)
    if n_windows > 1:
        _, partial = jax.lax.while_loop(
            lambda carry: (carry[0] < n_windows) & (carry[0] * window_rows < n_local),
            lambda carry: (carry[0] + 1, carry[1] + _window(carry[0])),
            (jnp.asarray(1, jnp.int32), partial),
        )
    return partial


def _moe_dispatch_replicated_deferred(
    ctx: _MoeDispatchContext,
    x: jax.Array,
    gate_logits: jax.Array,
    expert_ffn: Callable[..., jax.Array],
    expert_shard_id: jax.Array,
    shared_kernels: SharedExpertKernels | None,
    fused_kernels: tuple[tp.Any, tp.Any, tp.Any] | None,
    *,
    active_select_hook: Callable | None,
) -> jax.Array:
    """Inference-only single-pass dispatch deferring TP reduction until after the top-k combine."""
    local_batch, local_seq, _ = x.shape
    tokens, top_k = local_batch * local_seq, ctx.num_experts_per_tok
    experts_per_shard = ctx.n_routed_experts // ctx.ep_size
    x2d, shared_source, _, experts, combine_weights = ctx.route_flat_tokens(
        x, gate_logits, active_select_hook=active_select_hook, replica_id=ctx.replica_id(expert_shard_id)
    )
    flat_experts = jnp.ravel(experts).astype(jnp.int32)
    ep_axes = tuple(ctx.expert_axis_name) if isinstance(ctx.expert_axis_name, tuple) else (ctx.expert_axis_name,)
    decode_bf16_wire = (
        bool(getattr(ctx.config, "decode_allreduce_bf16_wire", False)) and jnp.dtype(ctx.dtype).itemsize < 4
    )

    if fused_kernels is not None and ctx.fused_segment_acts is not None:
        rows_per_shard = -(-tokens // ctx.ep_size)
        own_start = jnp.minimum((expert_shard_id * rows_per_shard).astype(jnp.int32), tokens)
        control = jnp.stack(
            [
                (expert_shard_id * experts_per_shard).astype(jnp.int32),
                own_start,
                jnp.minimum(own_start + rows_per_shard, tokens).astype(jnp.int32),
            ]
        )
        fused = _fused_decode_segment(
            x2d,
            experts.astype(jnp.int32),
            combine_weights.astype(jnp.float32),
            fused_kernels,
            shared_kernels,
            ctx.fused_segment_acts,
            control,
        )
        if fused is not None:
            reduce_axes = tuple(dict.fromkeys((*ep_axes, ctx.tensor_axis_name)))
            if decode_bf16_wire:
                fused = fused.astype(ctx.dtype)
            return jax.lax.psum(fused, reduce_axes).astype(ctx.dtype).reshape(local_batch, local_seq, -1)

    local_ids = flat_experts - expert_shard_id * experts_per_shard
    is_local = (local_ids >= 0) & (local_ids < experts_per_shard)
    sort_keys = jnp.where(is_local, local_ids, experts_per_shard)
    order, positions = _stable_order(sort_keys)
    group_sizes = jnp.bincount(sort_keys, length=experts_per_shard + 1)[:experts_per_shard].astype(jnp.int32)
    bf16_ep = (
        ctx.ep_size > 1
        and tokens % ctx.ep_size == 0
        and not ctx.decode_replicated_out
        and not inference_mode_forces_decode()
        and bool(getattr(ctx.config, "moe_prefill_bf16_ep_reduce", False))
        and jnp.dtype(ctx.dtype).itemsize < 4
    )
    partial = _moe_local_row_windows(
        ctx,
        x2d,
        order,
        positions,
        sort_keys,
        group_sizes,
        is_local,
        combine_weights.astype(jnp.float32),
        expert_ffn,
        window_rows=_deferred_window_rows(tokens * top_k, ctx.ep_size, ctx.local_ffn_window_rows),
        experts_per_shard=experts_per_shard,
    )

    shared_ring_add = None
    if shared_kernels is not None:
        rows_per_shard = -(-tokens // ctx.ep_size)
        own_start = expert_shard_id * rows_per_shard
        start = jnp.minimum(own_start, tokens - rows_per_shard)
        shared_slice = jax.lax.dynamic_slice_in_dim(shared_source, start, rows_per_shard)
        shared_out = (
            _shared_expert_rows_fused(shared_slice, shared_kernels, ctx.shared_fused_act)
            if ctx.shared_fused_act is not None
            else None
        )
        if shared_out is None:
            shared_out = _shared_expert_rows(shared_slice, shared_kernels, ctx.shared_combine)
        if tokens % ctx.ep_size:
            row_ids = start + jnp.arange(rows_per_shard)
            own = (row_ids >= own_start) & (row_ids < own_start + rows_per_shard)
            shared_out = jnp.where(own[:, None], shared_out, jnp.zeros((), shared_out.dtype))
        if (
            not ctx.decode_replicated_out
            and ctx.tp_size > 1
            and tokens % ctx.ep_size == 0
            and (tokens // 2) % rows_per_shard == 0
            and _ring_reduce_scatter_applies(partial.shape, ctx.tensor_axis_name, ctx.tp_size, 1)
        ):
            shared_ring_add = (shared_out, start)
        else:
            cur = jax.lax.dynamic_slice_in_dim(partial, start, rows_per_shard)
            partial = jax.lax.dynamic_update_slice_in_dim(partial, cur + shared_out, start, axis=0)

    if ctx.decode_replicated_out:
        if decode_bf16_wire:
            partial = partial.astype(ctx.dtype)
        reduce_axes = tuple(dict.fromkeys((*ep_axes, ctx.tensor_axis_name)))
        return jax.lax.psum(partial, reduce_axes).astype(ctx.dtype).reshape(local_batch, local_seq, -1)
    if ctx.tp_size > 1:
        partial = _reduce_scatter(
            partial,
            ctx.tensor_axis_name,
            ctx.tp_size,
            1,
            ctx.dtype if bf16_ep else jnp.float32,
            wire_dtype=ctx.dtype,
            row_add=shared_ring_add,
        )
    if ctx.ep_size > 1:
        if inference_mode_forces_decode() and decode_bf16_wire:
            partial = partial.astype(ctx.dtype)
        out = _expert_axis_sum(
            partial,
            ep_axes,
            ctx.ep_size,
            ctx.dtype,
            gather_rounded=not inference_mode_forces_decode(),
            rounded_wire=bf16_ep,
        )
    else:
        out = partial.astype(ctx.dtype)
    return out.reshape(local_batch, local_seq, -1)


def _moe_dispatch_local_expert(
    ctx: _MoeDispatchContext,
    x: jax.Array,
    gate_logits: jax.Array,
    wi_kernel: jax.Array | None,
    wu_kernel: jax.Array | None,
    gate_up_kernel: jax.Array | None,
    wd_kernel: jax.Array,
    expert_shard_id: jax.Array,
    *,
    active_select_hook: Callable | None,
) -> jax.Array:
    """Experts-over-tp dispatch (``moe_local_expert_ffn``): this shard's experts over all tokens."""
    from easydel.operations import resolve_operation

    local_batch, local_seq, _ = x.shape
    tokens, top_k = local_batch * local_seq, ctx.num_experts_per_tok
    x2d, _, _, experts, combine_weights = ctx.route_flat_tokens(
        x, gate_logits, active_select_hook=active_select_hook, replica_id=expert_shard_id
    )
    local_experts = experts.astype(jnp.int32) - expert_shard_id * (ctx.n_routed_experts // ctx.ep_size)
    w_gate, w_up = jnp.split(gate_up_kernel, 2, axis=-1) if gate_up_kernel is not None else (wi_kernel, wu_kernel)
    compute_dtype = x2d.dtype
    chunk_tokens = tokens if ctx.moe_chunk_size is None else min(int(ctx.moe_chunk_size), tokens)
    window_rows = ctx.local_ffn_window_rows or -(-chunk_tokens * top_k * 9 // (8 * ctx.ep_size))
    local_ffn = resolve_operation("moe_local_ffn", ctx.config, runtime_dtype=compute_dtype)
    platform = "pallas" if (jax.default_backend() == "tpu" and not ctx.config.moe_force_xla_gmm) else "xla"
    partial_out = local_ffn(
        x2d,
        combine_weights,
        local_experts,
        w_gate.astype(compute_dtype),
        w_up.astype(compute_dtype),
        wd_kernel.astype(compute_dtype),
        ctx.ffn_activation,
        ctx.moe_chunk_size,
        window_rows,
        platform=platform,
    )
    if ctx.ep_size > 1:
        partial_out = (
            jax.lax.psum(partial_out, ctx.expert_axis_name)
            if ctx.local_out_replicated
            else jax.lax.psum_scatter(partial_out, ctx.expert_axis_name, scatter_dimension=1, tiled=True)
        )
    return partial_out.astype(ctx.dtype).reshape(local_batch, local_seq, -1)


def _moe_dispatch_ep_batch(
    ctx: _MoeDispatchContext,
    x: jax.Array,
    gate_logits: jax.Array,
    expert_ffn: Callable[..., jax.Array],
    expert_shard_id: jax.Array,
    *,
    active_select_hook: Callable | None,
    has_bias_or_norm_or_quant: bool,
) -> jax.Array:
    """MaxText-style ``ep_carries_batch`` double ragged-all-to-all dispatch."""
    batch_size, sequence_length, _ = x.shape
    local_expert_size = ctx.n_routed_experts // ctx.ep_size
    x, sorted_sel, weights, group_sizes, _ = ctx.permute_tokens(
        x, gate_logits, expert_shard_id, active_select_hook=active_select_hook, roll_to_expert_id=None
    )
    local_rows = x.shape[0]
    local_tokens = local_rows // ctx.num_experts_per_tok

    global_group_sizes = jax.lax.all_gather(group_sizes, axis_name=ctx.expert_axis_name)
    traffic = build_ep_traffic_matrix(global_group_sizes, ctx.ep_size, local_expert_size)
    disp_params = get_all_to_all_params(traffic, expert_shard_id, ctx.ep_size, is_batch_sharded=True, is_dispatch=True)
    recv_rows = ep_batch_receive_buffer_rows(local_tokens, ctx.num_experts_per_tok, ctx.ep_size, local_expert_size)
    x = checkpoint_name(
        jax.lax.ragged_all_to_all(
            x, jnp.zeros((recv_rows, ctx.hidden_size), dtype=x.dtype), *disp_params, axis_name=ctx.expert_axis_name
        ),
        "moe_dispatch",
    )

    use_valid_prefix = (
        ctx.ep_size >= 2
        and ctx.row_gather_kernel is not False
        and ctx.moe_chunk_size is None
        and row_gather_valid_prefix_unsupported_reason(x, out_hidden=ctx.hidden_size // ctx.tp_size) is None
    )
    hermetic_seal = use_valid_prefix and not has_bias_or_norm_or_quant
    x, local_sorted_indices, local_group_sizes, local_sorted_experts = local_permute(
        x,
        global_group_sizes,
        local_expert_size,
        shard_index=expert_shard_id,
        is_offset=False,
        use_custom_sort_vjp=True,
        use_valid_prefix_kernel=use_valid_prefix,
    )
    valid_rows = jnp.sum(local_group_sizes)

    def _mask_row_tail(t: jax.Array) -> jax.Array:
        if is_inference_mode():
            return t
        return jnp.where((jnp.arange(t.shape[0], dtype=jnp.int32) < valid_rows)[:, None], t, jnp.zeros_like(t))

    if ctx.moe_chunk_size is None:
        intermediate = expert_ffn(
            x, local_group_sizes, local_sorted_experts, unread_tail=True, skip_tail_mask=hermetic_seal
        )
    else:
        chunk_rows = int(ctx.moe_chunk_size) * ctx.num_experts_per_tok
        num_chunks = -(-recv_rows // chunk_rows)
        padded_rows = num_chunks * chunk_rows
        x_p = x if padded_rows == recv_rows else jnp.pad(x, ((0, padded_rows - recv_rows), (0, 0)))
        ids_p = (
            local_sorted_experts
            if padded_rows == recv_rows
            else jnp.pad(local_sorted_experts, (0, padded_rows - recv_rows), constant_values=local_expert_size - 1)
        )
        group_ends = jnp.cumsum(local_group_sizes)
        group_starts = group_ends - local_group_sizes
        chunk_offsets = jnp.arange(num_chunks, dtype=group_ends.dtype) * chunk_rows

        def _scan_body(carry: None, inp):
            x_c, ids_c, c0 = inp
            return carry, expert_ffn(x_c, chunk_group_sizes(group_starts, group_ends, c0, chunk_rows), ids_c)

        _, inter_chunks = jax.lax.scan(
            jax.checkpoint(_scan_body),
            None,
            (x_p.reshape(num_chunks, chunk_rows, ctx.hidden_size), ids_p.reshape(num_chunks, chunk_rows), chunk_offsets),
        )
        intermediate = inter_chunks.reshape(padded_rows, -1)[:recv_rows]

    inv_local = jnp.argsort(local_sorted_indices)
    if use_valid_prefix:
        if not hermetic_seal:
            intermediate = _mask_row_tail(intermediate)
        local_output = sort_activations_valid_prefix(
            intermediate, inv_local, valid_rows, inverse_indices=local_sorted_indices
        )
    else:
        local_output = _mask_row_tail(
            sort_activations(_mask_row_tail(intermediate), inv_local, True, inverse_indices=local_sorted_indices)
        )

    comb_params = get_all_to_all_params(traffic, expert_shard_id, ctx.ep_size, is_batch_sharded=True, is_dispatch=False)
    combined = checkpoint_name(
        jax.lax.ragged_all_to_all(
            local_output,
            jnp.zeros((local_rows, ctx.hidden_size // ctx.tp_size), dtype=local_output.dtype),
            *comb_params,
            axis_name=ctx.expert_axis_name,
        ),
        "moe_combine",
    )
    return ctx.unpermute_tokens(combined, sorted_sel, weights, batch_size=batch_size, sequence_length=sequence_length)


class BaseMoeModule(spx.Module, ABC):
    """Abstract base class shared by Mixture-of-Experts modules in EasyDeL."""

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
        """Resolve the active stage-local mesh for this MoE module."""
        return resolve_stage_mesh(self._mesh)

    def _build_active_expert_mesh(
        self, *, axis_types: tuple[jax.sharding.AxisType, ...], arr: jax.Array | None = None
    ) -> spx.SpxMesh:
        """Return the active stage-local mesh (or folded 3-D expert mesh) for fused MoE kernels."""
        mesh = resolve_stage_mesh(self._mesh, arr=arr)
        if mesh is None:
            return self.auto_expert_mesh

        resolver = self.runtime_sharding_resolver
        dpname, fsdpname, epname, tpname, spname = (
            typing.cast(str, resolve_eformer_axis(ax, resolver)) for ax in (DP, FSDP, EP, TP, SP)
        )
        axis_sizes = dict[MeshAxisName, Any](mesh.shape)
        axis_names = tuple(mesh.axis_names)
        pp_size = int(axis_sizes.get("pp", 1)) if "pp" in axis_names else 1
        fsdp_size = int(axis_sizes.get(fsdpname, 1)) if fsdpname is not None else 1
        sp_size = int(axis_sizes.get(spname, 1)) if spname is not None else 1
        bound_folds = (self.config.fsdp_is_ep_bound and fsdp_size > 1) or (self.config.sp_is_ep_bound and sp_size > 1)

        if (
            pp_size == 1
            and dpname in axis_names
            and epname in axis_names
            and tpname in axis_names
            and (not bound_folds or not self.config.use_expert_tensor_mode)
        ):
            manual_axis_types = {dpname: axis_types[0], epname: axis_types[1], tpname: axis_types[2]}
            for bound_name in self._expert_axis_group_names(axis_sizes)[1:]:
                manual_axis_types[bound_name] = axis_types[1]
            stage_mesh = jax.sharding.Mesh(
                mesh.devices.reshape(tuple(axis_sizes[n] for n in axis_names)),
                axis_names=axis_names,
                axis_types=tuple[AxisType, ...](
                    manual_axis_types.get(n, jax.sharding.AxisType.Auto) for n in axis_names
                ),
            )
            return spx.SpxMesh(jax_mesh=stage_mesh, mpmd_axis=None)

        assigned: dict[str, str] = {}
        size_by_group = {"dp": 1, "ep": 1, "tp": 1}
        for axis_name, group in (
            (tpname, "tp"),
            (epname, "ep"),
            (dpname, "dp"),
            (fsdpname, "ep" if self.config.fsdp_is_ep_bound else "dp"),
            (spname, "ep" if self.config.sp_is_ep_bound else "dp"),
        ):
            if axis_name is not None and axis_name not in assigned:
                assigned[axis_name] = group
                size_by_group[group] *= axis_sizes.get(axis_name, 1)

        return spx.SpxMesh(
            jax_mesh=jax.sharding.Mesh(
                mesh.devices.flatten().reshape(size_by_group["dp"], size_by_group["ep"], size_by_group["tp"]),
                axis_names=(dpname, epname, tpname),
                axis_types=axis_types,
            ),
            mpmd_axis=None,
        )

    def _expert_axis_group_names(self, axis_sizes: dict) -> tuple[str, ...]:
        """Physical axes forming the expert dimension on a stage mesh: ``ep`` then bound ``sp``/``fsdp``."""
        resolver = self.runtime_sharding_resolver
        names = [typing.cast(str, resolve_eformer_axis(EP, resolver))]
        for logical, bound in ((SP, self.config.sp_is_ep_bound), (FSDP, self.config.fsdp_is_ep_bound)):
            name = resolve_eformer_axis(logical, resolver)
            if bound and isinstance(name, str) and name not in names and int(axis_sizes.get(name, 1)) > 1:
                names.append(name)
        return tuple(names)

    def _expert_axis_group(self, expert_mesh: spx.SpxMesh) -> str | tuple[str, ...]:
        """Collective/partition name of the expert dimension on ``expert_mesh``."""
        epname = typing.cast(str, resolve_eformer_axis(EP, self.runtime_sharding_resolver))
        axis_names = tuple(expert_mesh.jax_mesh.axis_names)
        if len(axis_names) == 3 or self.config.use_expert_tensor_mode or epname not in axis_names:
            return epname
        group = self._expert_axis_group_names(dict(expert_mesh.jax_mesh.shape))
        return group if len(group) > 1 else epname

    def _active_auto_expert_mesh(self, arr: jax.Array | None = None) -> spx.SpxMesh:
        return self._build_active_expert_mesh(axis_types=(jax.sharding.AxisType.Auto,) * 3, arr=arr)

    def _ep_carries_batch_active(self, expert_mesh: spx.SpxMesh) -> bool:
        """Whether static mesh/config conditions permit ``moe_ep_carries_batch``."""
        if not bool(getattr(self.config, "moe_ep_carries_batch", False)):
            return False
        axis_names = expert_mesh.jax_mesh.axis_names
        axis_sizes = dict(expert_mesh.jax_mesh.shape)
        ep_name, fsdp_name, sp_name = resolve_eformer_axis([EP, FSDP, SP], self.runtime_sharding_resolver)
        if not (
            isinstance(ep_name, str) and ep_name in axis_names and isinstance(fsdp_name, str) and fsdp_name in axis_names
        ):
            return False
        ep_size = int(axis_sizes[ep_name])
        sp_size = int(axis_sizes.get(sp_name, 1)) if isinstance(sp_name, str) else 1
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
        self, expert_mesh: spx.SpxMesh, dp_axis_name: str, *, ep_carries_batch: bool | None = None
    ) -> tuple[str, ...]:
        """Mesh axes carrying the token batch inside the fused-MoE ``shard_map``."""
        from easydel.infra.sharding import active_dp_spmd_axis

        axis_names = expert_mesh.jax_mesh.axis_names
        batch_axes: tuple[str, ...] = () if dp_axis_name == active_dp_spmd_axis() else (dp_axis_name,)
        if not self.config.fsdp_is_ep_bound:
            fsdp_name = resolve_eformer_axis(FSDP, self.runtime_sharding_resolver)
            if isinstance(fsdp_name, str) and fsdp_name != dp_axis_name and fsdp_name in axis_names:
                batch_axes += (fsdp_name,)
        if self._ep_carries_batch_active(expert_mesh) if ep_carries_batch is None else ep_carries_batch:
            ep_name = resolve_eformer_axis(EP, self.runtime_sharding_resolver)
            if isinstance(ep_name, str) and ep_name not in batch_axes and ep_name in axis_names:
                batch_axes += (ep_name,)
        return batch_axes

    def _moe_seq_axis_name(
        self,
        expert_mesh: spx.SpxMesh,
        *,
        batch_axis_names: tuple[str, ...],
        expert_axis_name: str | tuple[str, ...],
        tensor_axis_name: str | None,
        seq_len: int,
    ) -> str | None:
        """Mesh axis carrying sequence sharding inside the fused-MoE ``shard_map``."""
        if self.config.sp_is_ep_bound or inference_mode_forces_decode():
            return None
        from easydel.infra.sharding import active_dp_spmd_axis

        sp_name = resolve_eformer_axis(SP, self.runtime_sharding_resolver)
        expert_names = expert_axis_name if isinstance(expert_axis_name, tuple) else (expert_axis_name,)
        if (
            not isinstance(sp_name, str)
            or sp_name == active_dp_spmd_axis()
            or sp_name not in expert_mesh.jax_mesh.axis_names
            or sp_name in batch_axis_names
            or sp_name in expert_names
            or sp_name == tensor_axis_name
        ):
            return None
        sp_size = int(expert_mesh.jax_mesh.shape.get(sp_name, 1))
        return sp_name if sp_size > 1 and int(seq_len) % sp_size == 0 else None

    def _resolver_batch_axis_order(self, batch_axis_names: tuple[str, ...], shape: tuple[int, ...]) -> tuple[str, ...]:
        """Reorder ``batch_axis_names`` to match ``HiddenStateSharding``'s batch axis order."""
        try:
            spec = self.runtime_sharding_resolver.resolve(dynamic_axes=common_types.HiddenStateSharding, shape=shape)
        except Exception as err:
            logger.warn_once(f"moe_batch_axes_follow_resolver: resolver failed for {shape} ({err}); order unchanged.")
            return batch_axis_names
        entry = next(iter(spec), None)
        order = () if entry is None else ((entry,) if isinstance(entry, str) else tuple(entry))
        if self.config.fsdp_is_ep_bound:
            fsdp_name, ep_name = resolve_eformer_axis([FSDP, EP], self.runtime_sharding_resolver)
            if ep_name in batch_axis_names and fsdp_name not in batch_axis_names:
                order = tuple(ep_name if name == fsdp_name else name for name in order)
        reordered = tuple(n for n in order if n in batch_axis_names) + tuple(
            n for n in batch_axis_names if n not in order
        )
        if reordered != tuple(batch_axis_names):
            logger.info_once(f"fused MoE batch axes {tuple(batch_axis_names)} -> {reordered} (resolver order)")
        return reordered

    @staticmethod
    def _divisible_batch_axes(
        batch_axis_names: tuple[str, ...], expert_mesh: spx.SpxMesh, batch_size: int
    ) -> tuple[str, ...]:
        """Longest prefix of ``batch_axis_names`` whose mesh-size product divides ``batch_size``."""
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
        """Generate the :class:`PartitionSpec` for an expert weight or bias tensor."""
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
        """Resolve all 5 parallelism axis names and their sizes for this MoE layer."""
        mesh = self.mesh
        resolver = self.runtime_sharding_resolver.with_mesh(mesh)
        dp_ax, fsdp_ax, ep_ax, tp_ax, sp_ax = resolve_eformer_axis([DP, FSDP, EP, TP, SP], resolver)
        if self.config.use_expert_tensor_mode:
            ep_ax, tp_ax = tp_ax, ep_ax
        shape = mesh.shape if mesh is not None else {}
        return (
            dp_ax,
            fsdp_ax,
            ep_ax,
            tp_ax,
            sp_ax,
            shape.get(dp_ax, 1),
            shape.get(fsdp_ax, 1),
            shape.get(ep_ax, 1),
            shape.get(tp_ax, 1),
            shape.get(sp_ax, 1),
        )

    def _validate_fused_moe_layout(
        self, *, global_tokens: int, expert_params_bytes: int, chunk_size: int | None, ep_carries_batch: bool = False
    ) -> None:
        """Log the fused-MoE layout estimate and hard-fail impossible TPU allocations."""
        if self.config.use_expert_tensor_mode:
            return
        from easydel.infra.sharding import active_dp_spmd_axis

        try:
            (_, _, _, _, _, dp_size, fsdp_size, ep_size, tp_size, sp_size) = self._get_sharding_status()
        except Exception:
            return
        total_devices = int(dp_size) * int(fsdp_size) * int(ep_size) * int(tp_size) * int(sp_size)
        if total_devices <= 0:
            return
        if active_dp_spmd_axis() is not None:
            global_tokens = int(global_tokens) * int(dp_size)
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
        )

    def _replicate_and_sort_tokens(
        self, inputs_flat: jax.Array, selected_experts: jax.Array, use_custom_sort_vjp: bool = True
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Replicate each token ``k`` times and sort replicas by assigned expert id."""
        flat_idx = selected_experts.reshape(-1)
        sorted_by_expert = jnp.argsort(flat_idx)
        sorted_inputs = sort_activations(
            jnp.repeat(inputs_flat, selected_experts.shape[-1], axis=0), sorted_by_expert, use_custom_sort_vjp
        )
        group_sizes = jnp.bincount(flat_idx, length=self.n_routed_experts)
        sorted_experts = jnp.repeat(
            jnp.arange(self.n_routed_experts), repeats=group_sizes, total_repeat_length=flat_idx.shape[0]
        )
        return sorted_inputs, sorted_by_expert, group_sizes, sorted_experts

    @staticmethod
    def _expert_assignment_positions(
        flat_experts: jax.Array, num_experts: int, valid_routes: jax.Array | None = None
    ) -> jax.Array:
        """Compute 1-based per-expert assignment ranks in ``O(M)`` memory via stable argsort + scan."""
        num_routes = int(flat_experts.shape[0])
        if num_routes == 0:
            return jnp.zeros((0,), dtype=jnp.int32)
        sort_keys = (
            jnp.where(valid_routes, flat_experts, jnp.asarray(num_experts, dtype=flat_experts.dtype))
            if valid_routes is not None
            else flat_experts
        )
        order = jnp.argsort(sort_keys, stable=True)
        sorted_keys = sort_keys[order]
        idx = jnp.arange(num_routes, dtype=jnp.int32)
        is_run_start = jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1]])
        run_starts = jax.lax.associative_scan(jnp.maximum, jnp.where(is_run_start, idx, 0))
        positions = jnp.zeros((num_routes,), dtype=jnp.int32).at[order].set((idx - run_starts) + 1)
        return jnp.where(valid_routes, positions, 0) if valid_routes is not None else positions

    def _apply_capacity_mask(self, selected_experts: jax.Array, weights: jax.Array, capacity_factor: float) -> jax.Array:
        """Zero out per-token weights for experts that exceed their token capacity."""
        b, s, k = selected_experts.shape
        tokens_per_batch = s * k
        if b == 0 or tokens_per_batch == 0:
            return weights
        cap = int(max(math.ceil(tokens_per_batch / self.n_routed_experts) * capacity_factor, capacity_factor))
        positions = jax.vmap(lambda row: BaseMoeModule._expert_assignment_positions(row, self.n_routed_experts))(
            selected_experts.reshape(b, tokens_per_batch)
        )
        return weights * (positions <= cap).reshape(b, s, k).astype(weights.dtype)

    def _compute_load_balancing_loss(
        self,
        router_probs: jax.Array,
        expert_loads: jax.Array,
        strategy: MoeLoadBalancingStrategy | None = None,
    ) -> Array | float | None:
        """Compute auxiliary load-balancing loss for even expert utilization."""
        strategy = strategy or self.load_balancing_strategy
        if strategy == MoeLoadBalancingStrategy.NONE or self.lbl_coef is None:
            return None
        if strategy == MoeLoadBalancingStrategy.STANDARD:
            return self.lbl_coef * jnp.sum(
                (expert_loads * self.n_routed_experts / self.num_experts_per_tok) * jnp.mean(router_probs, axis=0)
            )
        if strategy == MoeLoadBalancingStrategy.SWITCH_TRANSFORMER:
            return (
                self.lbl_coef
                * self.n_routed_experts
                * jnp.sum((expert_loads / router_probs.shape[0]) * jnp.mean(router_probs, axis=0))
            )
        if strategy == MoeLoadBalancingStrategy.EMPTY_CHOICE:
            return self.lbl_coef * jnp.var(expert_loads)
        raise ValueError(f"Unknown load balancing strategy: {strategy}")

    def _compute_router_z_loss(self, router_logits: Float[Array, "batch_seq num_experts"]) -> Array | float | None:
        if self.rzl_coef is None:
            return None
        return self.rzl_coef * jnp.mean(jax.nn.logsumexp(router_logits.astype(jnp.float32), axis=-1) ** 2)

    def _compute_metrics(
        self,
        router_logits: jax.Array,
        router_probs: jax.Array,
        selected_experts: jax.Array,
        selected_weights: jax.Array,
        expert_loads: jax.Array,
    ) -> MoeMetrics:
        return MoeMetrics(
            expert_loads=expert_loads,
            router_probs=router_probs,
            selected_experts=selected_experts,
            selected_weights=selected_weights,
            load_balancing_loss=self._compute_load_balancing_loss(router_probs, expert_loads),
            router_z_loss=self._compute_router_z_loss(router_logits),
            expert_utilization=jnp.mean(expert_loads > 0),
            routing_entropy=jnp.mean(-jnp.sum(router_probs * jnp.log(router_probs + 1e-8), axis=-1)),
        )

    def _validate_routing_inputs(
        self, hidden_states: Float[Array, "batch seq hidden_dim"], router_logits: Float[Array, "batch_seq num_experts"]
    ) -> None:
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Input hidden dimension {hidden_states.shape[-1]} doesn't match config hidden dimension {self.hidden_size}"
            )
        if router_logits.shape[-1] != self.n_routed_experts:
            raise ValueError(
                f"Router logits expert dimension {router_logits.shape[-1]} doesn't match config expert count {self.n_routed_experts}"
            )
        if router_logits.shape[0] != hidden_states.shape[0] * hidden_states.shape[1]:
            raise ValueError(
                f"Router logits batch dimension {router_logits.shape[0]} doesn't match flattened input batch dimension "
                f"{hidden_states.shape[0] * hidden_states.shape[1]}"
            )

    def _apply_capacity_constraint(
        self, selected_experts: jax.Array, selected_weights: jax.Array, capacity_factor: float | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Apply soft capacity constraint by down-weighting over-capacity experts."""
        capacity_factor = 1.0 if capacity_factor is None else capacity_factor
        max_capacity = max(int(capacity_factor * selected_experts.shape[0] / self.n_routed_experts), 1)
        expert_counts = jnp.bincount(selected_experts.flatten(), length=self.n_routed_experts)
        constrained = selected_weights / jnp.maximum(expert_counts / max_capacity, 1.0)[selected_experts]
        weight_sum = jnp.sum(constrained, axis=-1, keepdims=True)
        return selected_experts, jnp.where(weight_sum > 0, constrained / weight_sum, constrained)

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
        """Check that the provided expert kernels match ``gated``."""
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

    def _compute_router_scores(
        self,
        hidden_state: jax.Array,
        gate_layer: spx.Module,
        hooks: MoeFusedHooks,
        *,
        gate_hidden_state: jax.Array | None = None,
        keep_3d: bool = False,
        promote_logits_f32: bool = False,
        cast_softmax_back: bool = False,
        reform_router_probs_fn: Callable[[jax.Array], jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Run gate projection and normalization/pre-topk hooks, returning ``(prein_gate_logits, scores)``."""
        gate_in = hidden_state if gate_hidden_state is None else gate_hidden_state.astype(self.dtype)
        if hooks.before_gate is not None:
            gate_in = hooks.before_gate(gate_in)

        prein_3d: jax.Array | None = None
        if keep_3d and gate_in.ndim == 3:
            from easydel.layers.linears import ParallelLinear

            from ._routing import TopKRouter

            if isinstance(gate_layer, TopKRouter) and type(gate_layer).forward is TopKRouter.forward:
                prein_3d = gate_layer(gate_in, flatten=False)
            elif isinstance(gate_layer, ParallelLinear):
                prein_3d = gate_layer(gate_in)

        has_custom = any(h is not None for h in (hooks.after_gate, hooks.normalize_gate_logits, hooks.before_topk))
        if (
            prein_3d is not None
            and not inference_mode_forces_decode()
            and not has_custom
            and reform_router_probs_fn is None
        ):
            scores = jax.nn.softmax(prein_3d.astype("f4"), axis=-1)
            return prein_3d.reshape(-1, prein_3d.shape[-1]), (
                scores.astype(prein_3d.dtype) if cast_softmax_back else scores
            )

        raw = (
            prein_3d.reshape(-1, prein_3d.shape[-1])
            if prein_3d is not None
            else gate_layer(gate_in.reshape(-1, gate_in.shape[-1]))
        )
        if promote_logits_f32:
            raw = raw.astype(jnp.promote_types(self.dtype, jnp.float32))
        if keep_3d and inference_mode_forces_decode():
            gate_spec = self.runtime_sharding_resolver.resolve(
                [common_types.BATCH, common_types.EMPTY], mode=common_types.MODE_DECODE, shape=raw.shape
            )
            raw = spx.with_sharding_constraint(raw, gate_spec, mesh=self.mesh)
        logits = hooks.after_gate(raw) if hooks.after_gate is not None else raw
        if hooks.normalize_gate_logits is not None:
            scores = hooks.normalize_gate_logits(logits)
        else:
            scores = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
            if cast_softmax_back:
                scores = scores.astype(logits.dtype)
        if reform_router_probs_fn is not None:
            scores = reform_router_probs_fn(scores)
        if hooks.before_topk is not None:
            scores = hooks.before_topk(scores)
        return (logits if (keep_3d or promote_logits_f32) else raw), scores

    def _sparse_moe_call(
        self,
        hidden_state: jax.Array,
        gate_layer: spx.Module,
        wi_kernel: jax.Array | None,
        wu_kernel: jax.Array | None,
        wd_kernel: jax.Array | None = None,
        wi_bias: jax.Array | None = None,
        wu_bias: jax.Array | None = None,
        wd_bias: jax.Array | None = None,
        gate_up_kernel: jax.Array | None = None,
        gate_up_bias: jax.Array | None = None,
        ffn_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
        gate_hidden_state: jax.Array | None = None,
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
        """Fused MoE path using grouped matmul and ``shard_map``."""
        self._validate_expert_kernels(
            wi_kernel=wi_kernel,
            wu_kernel=wu_kernel,
            gate_up_kernel=gate_up_kernel,
            wu_bias=wu_bias,
            gate_up_bias=gate_up_bias,
            gated=gated,
        )
        hooks = self._configure_hooks_for_routing_strategy() if hooks is None else hooks
        _bs, _sqln, hd = hidden_state.shape

        def _unpack(kernel):
            if isinstance(kernel, tuple):
                return tuple(kernel), getattr(kernel, "activation_bits", None), getattr(kernel, "grouped_platform", None)
            return kernel, None, None

        wi_kernel, wi_act_bits, wi_plat = _unpack(wi_kernel)
        wu_kernel, wu_act_bits, wu_plat = _unpack(wu_kernel)
        wd_kernel, wd_act_bits, wd_plat = _unpack(wd_kernel)
        gate_up_kernel, gup_act_bits, gup_plat = _unpack(gate_up_kernel)
        all_kernels = (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel)
        all_biases = (wi_bias, wu_bias, gate_up_bias, wd_bias)
        any_quant_kernel = any(isinstance(k, tuple) for k in all_kernels)
        prequantize_dispatch_rows = _prefill_prequantize_dispatch_rows(
            [(gate_up_kernel, gup_act_bits)]
            if gate_up_kernel is not None
            else [(k, b) for k, b in ((wi_kernel, wi_act_bits), (wu_kernel, wu_act_bits)) if k is not None]
        )

        input_in_module_dtype = jnp.dtype(hidden_state.dtype) == jnp.dtype(self.dtype)
        hidden_state = hidden_state.astype(self.dtype)
        prein_gate_logits, gate_logits = self._compute_router_scores(
            hidden_state,
            gate_layer,
            hooks,
            gate_hidden_state=gate_hidden_state,
            keep_3d=True,
            cast_softmax_back=True,
        )

        expert_mesh = self._active_auto_expert_mesh(hidden_state)
        resolver = self.runtime_sharding_resolver
        dp_axis_name, _, expert_axis_name, tensor_axis_name, _, _, _, ep_size, tp_size, _ = self._get_sharding_status()
        expert_mesh_sizes = dict(expert_mesh.jax_mesh.shape)
        compound_expert_axis = False
        if not self.config.use_expert_tensor_mode:
            expert_axis_name = self._expert_axis_group(expert_mesh)
            compound_expert_axis = isinstance(expert_axis_name, tuple)
        ep_size = (
            math.prod(int(expert_mesh_sizes[n]) for n in expert_axis_name)
            if compound_expert_axis
            else int(expert_mesh_sizes.get(expert_axis_name, ep_size))
        )
        tp_size = int(expert_mesh_sizes.get(tensor_axis_name, tp_size))

        quant_rule = spx.quantization.rule_for(self, "ragged_dot")
        if quant_rule is not None and any_quant_kernel:
            quant_rule = None

        if self.config.use_expert_tensor_mode and tp_size != 1:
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
                f"use_ring_of_experts=True requires n_routed_experts ({self.n_routed_experts}) to be divisible "
                f"by ep_size ({ep_size}); otherwise experts [{owned}..{self.n_routed_experts - 1}] are silently "
                "dropped from compute."
            )

        chunk_setting = getattr(self.config, "moe_chunk_size", None)
        if chunk_setting is not None and int(chunk_setting) < 0:
            raise ValueError(f"`moe_chunk_size` must be a non-negative integer, got {chunk_setting}.")
        row_gather_kernel = getattr(self.config, "moe_row_gather_kernel", None)

        fsdp_axis_name = resolve_eformer_axis(FSDP, resolver)
        fsdp_size = (
            int(expert_mesh.shape[fsdp_axis_name])
            if isinstance(fsdp_axis_name, str) and fsdp_axis_name in expert_mesh.jax_mesh.axis_names
            else 1
        )
        fsdp_req = bool(getattr(self.config, "moe_fsdp_shard_expert_weights", False))
        wants_fsdp = fsdp_req and not self.config.fsdp_is_ep_bound
        if self.config.use_expert_tensor_mode:
            dense_k = [k for k in all_kernels if k is not None]
            et_blockers = _collect_blockers(
                [
                    ("fsdp_is_ep_bound=True", bool(self.config.fsdp_is_ep_bound)),
                    ("no fsdp axis on the active expert mesh", fsdp_size <= 1),
                    ("quantized expert kernels", any_quant_kernel),
                    (
                        f"an expert-kernel feature dim not divisible by fsdp={fsdp_size}",
                        fsdp_size > 1 and any(not isinstance(k, tuple) and int(k.shape[1]) % fsdp_size for k in dense_k),
                    ),
                ]
            )
            gather_expert_weights_over_fsdp = fsdp_req and not et_blockers
            model_fsdp_size = int(dict(getattr(self.mesh, "shape", {}) or {}).get(fsdp_axis_name, 1))
            if fsdp_req and et_blockers and model_fsdp_size > 1:
                logger.warn_once(
                    "moe_fsdp_shard_expert_weights=True in expert tensor mode, but the fused MoE cannot gather the "
                    f"fsdp-sharded expert kernels explicitly ({'; '.join(et_blockers)}); any at-rest fsdp sharding "
                    "is gathered at the shard_map boundary instead."
                )
        else:
            gather_expert_weights_over_fsdp = (
                wants_fsdp and fsdp_size > 1 and self.n_routed_experts % (ep_size * fsdp_size) == 0
            )
            if wants_fsdp and fsdp_size > 1 and not gather_expert_weights_over_fsdp:
                logger.warn_once(
                    f"moe_fsdp_shard_expert_weights=True but n_routed_experts={self.n_routed_experts} is not "
                    f"divisible by ep*fsdp={ep_size * fsdp_size}; expert weights stay fsdp-replicated inside the "
                    "fused MoE shard_map (any at-rest fsdp sharding is gathered at the boundary instead)."
                )

        use_local_expert_ffn = False
        if bool(getattr(self.config, "moe_local_expert_ffn", False)):
            local_blockers = _collect_blockers(
                [
                    ("use_expert_tensor_mode is off", not self.config.use_expert_tensor_mode),
                    ("quantized or quantization-aware expert kernels", quant_rule is not None or any_quant_kernel),
                    ("expert biases", any(b is not None for b in all_biases)),
                    ("post-expert RMSNorm", post_expert_norm_weight is not None),
                    ("ungated experts", not gated),
                    ("a scale_replicated_inputs hook", hooks.scale_replicated_inputs is not None),
                    (
                        f"n_routed_experts={self.n_routed_experts} not divisible by the expert axis ({ep_size})",
                        self.n_routed_experts % ep_size != 0,
                    ),
                    (f"hidden size {hd} not divisible by the expert axis ({ep_size})", hd % ep_size != 0),
                    ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                ]
            )
            if local_blockers:
                logger.warn_once(
                    f"moe_local_expert_ffn is set but inactive here ({'; '.join(local_blockers)}); "
                    "the fused MoE keeps its regular dispatch."
                )
            else:
                use_local_expert_ffn = True
                inert = [
                    n for n in ("moe_row_gather_kernel", "moe_defer_tp_reduce") if bool(getattr(self.config, n, False))
                ]
                if inert:
                    logger.warn_once(
                        f"{', '.join(inert)} set but not used: moe_local_expert_ffn runs its own row gathers and "
                        "reduces the combined [tokens, H] output over the expert axis."
                    )
        local_ffn_window_rows = getattr(self.config, "moe_local_ffn_window_rows", None)
        local_out_replicated = use_local_expert_ffn and inference_mode_forces_decode()

        ep_carries_batch = self._ep_carries_batch_active(expert_mesh)
        if ep_carries_batch:
            from easydel.infra.sharding import active_dp_spmd_axis

            dp_size = (
                int(expert_mesh.shape[dp_axis_name])
                if isinstance(dp_axis_name, str)
                and dp_axis_name in expert_mesh.jax_mesh.axis_names
                and dp_axis_name != active_dp_spmd_axis()
                else 1
            )
            batch_ways = dp_size * fsdp_size * ep_size
            if _bs % batch_ways != 0:
                logger.warn_once(
                    f"moe_ep_carries_batch=True but batch={_bs} is not divisible by dp*fsdp*ep={batch_ways}; "
                    "falling back to (dp, fsdp) batch sharding with the batch-replicated ep dispatch for this layer."
                )
                ep_carries_batch = False

        batch_axis_names = self._moe_batch_axis_names(expert_mesh, dp_axis_name, ep_carries_batch=ep_carries_batch)
        if is_inference_mode() or inference_mode_forces_decode():
            batch_axis_names = self._divisible_batch_axes(batch_axis_names, expert_mesh, int(_bs))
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
            seq_len=int(_sqln),
        )
        if seq_axis is not None and not (
            (gate_logits.ndim == 2 and int(gate_logits.shape[0]) == int(_bs) * int(_sqln))
            or (gate_logits.ndim == 3 and tuple(gate_logits.shape[:2]) == (int(_bs), int(_sqln)))
        ):
            seq_axis = None

        if chunk_setting is not None:
            moe_chunk_size = int(chunk_setting) or None
        elif (
            use_local_expert_ffn
            or ep_carries_batch
            or is_inference_mode()
            or inference_mode_forces_decode()
            or jax.default_backend() != "tpu"
        ):
            moe_chunk_size = None
        else:
            shard_ways = math.prod(int(expert_mesh_sizes.get(n, 1)) for n in batch_axis_names)
            seq_ways = int(expert_mesh_sizes.get(seq_axis, 1)) if seq_axis is not None else 1
            moe_chunk_size = auto_moe_chunk_size(
                -(-int(_bs) // shard_ways) * -(-int(_sqln) // seq_ways),
                num_experts_per_tok=self.num_experts_per_tok,
                hidden_size=hd,
                dtype_bytes=jnp.dtype(self.dtype).itemsize,
            )

        defer_setting = getattr(self.config, "moe_defer_tp_reduce", None)
        defer_tp_reduce = replicated_deferred_dispatch = False
        if not use_local_expert_ffn and (defer_setting is None or bool(defer_setting)):
            if moe_chunk_size is None:
                rep_blockers = _collect_blockers(
                    [
                        (
                            "not in inference mode (the single-pass deferred dispatch is forward-only)",
                            not is_inference_mode(),
                        ),
                        ("the ep-carries-batch dispatch is active", ep_carries_batch),
                        ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                        ("a down-projection bias", wd_bias is not None),
                        ("post-expert RMSNorm", post_expert_norm_weight is not None),
                        ("a scale_replicated_inputs hook", hooks.scale_replicated_inputs is not None),
                        ("ep_size == tp_size == 1", ep_size <= 1 and tp_size <= 1),
                        (
                            f"n_routed_experts={self.n_routed_experts} not divisible by ep_size={ep_size}",
                            self.n_routed_experts % ep_size != 0,
                        ),
                    ]
                )
                replicated_deferred_dispatch = resolve_moe_defer_tp_reduce(
                    defer_setting, path="replicated", blockers=rep_blockers, ep_size=ep_size
                )
                if replicated_deferred_dispatch and row_gather_kernel:
                    logger.warn_once(
                        "moe_row_gather_kernel set but not used: the inference-mode deferred MoE dispatch keeps its "
                        "XLA dispatch gather and picks its moe_row_gather_sum combine from the step's row count."
                    )
            else:
                defer_blockers = _collect_blockers(
                    [
                        ("the ep-carries-batch dispatch is active", ep_carries_batch),
                        ("tp_size == 1", tp_size <= 1),
                        ("ep_size > 1", ep_size > 1),
                        ("use_ring_of_experts", bool(self.config.use_ring_of_experts)),
                        ("a down-projection bias", wd_bias is not None),
                        ("post-expert RMSNorm", post_expert_norm_weight is not None),
                    ]
                )
                defer_tp_reduce = resolve_moe_defer_tp_reduce(
                    defer_setting, path="chunked", blockers=defer_blockers, ep_size=ep_size
                )
        if local_ffn_window_rows is not None and not (use_local_expert_ffn or replicated_deferred_dispatch):
            logger.warn_once(
                "moe_local_ffn_window_rows is set but not used: it only sizes the row windows of the active "
                "moe_local_expert_ffn path and of the inference-mode moe_defer_tp_reduce dispatch."
            )

        shared_fold = (
            _shared_expert_fold_spec(shared_expert, hidden_size=hd, tp_size=tp_size)
            if shared_expert is not None
            and replicated_deferred_dispatch
            and input_in_module_dtype
            and not self.config.use_expert_tensor_mode
            else None
        )
        shared_kernels, shared_combine = shared_fold if shared_fold is not None else (None, None)
        shared_fused_act = _shared_expert_fused_act(self.config, shared_expert) if shared_kernels is not None else None

        expert_params_bytes = sum(
            int(leaf.size) * jnp.dtype(leaf.dtype).itemsize
            for param in (*all_kernels, *all_biases, post_expert_norm_weight)
            if param is not None
            for leaf in (param if isinstance(param, tuple) else (param,))
        )
        self._validate_fused_moe_layout(
            global_tokens=_bs * _sqln,
            expert_params_bytes=expert_params_bytes,
            chunk_size=moe_chunk_size,
            ep_carries_batch=ep_carries_batch,
        )

        input_ps = PartitionSpec(batch_axes, seq_axis, None)
        if seq_axis is not None:
            gate_logits_arg = (
                gate_logits.reshape(_bs, _sqln, gate_logits.shape[-1]) if gate_logits.ndim == 2 else gate_logits
            )
            glps = PartitionSpec(batch_axes, seq_axis, None)
        else:
            gate_logits_arg, glps = gate_logits, PartitionSpec(batch_axes, None)

        decode_replicated_out = inference_mode_forces_decode() and not self.config.use_expert_tensor_mode and tp_size > 1
        if decode_replicated_out:
            logger.debug("MoE decode-replicated boundary active for this trace")
        if use_local_expert_ffn:
            output_ps = PartitionSpec(
                batch_axes, seq_axis, expert_axis_name if ep_size > 1 and not local_out_replicated else None
            )
        elif self.config.use_expert_tensor_mode or decode_replicated_out:
            output_ps = PartitionSpec(batch_axes, seq_axis, None)
        else:
            output_ps = PartitionSpec(batch_axes, seq_axis, tensor_axis_name)

        fused_gmm_act: str | None = None
        fused_gmm_act_params: tuple[float, ...] | None = None
        if expert_layer is not None:
            declared = getattr(expert_layer, "fused_act_name", None)
            if declared in ("silu", "gelu", "swigluoai", "situ"):
                raw_params = getattr(expert_layer, "fused_act_params", None)
                if declared == "situ":
                    if raw_params is not None and len(raw_params) == 2:
                        gmm_sig = inspect.signature(grouped_matmul).parameters
                        if "fuse_act_params" in gmm_sig or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in gmm_sig.values()
                        ):
                            fused_gmm_act, fused_gmm_act_params = "situ", tuple(float(v) for v in raw_params)
                elif not raw_params:
                    fused_gmm_act = str(declared)
        if fused_gmm_act is None and ffn_activation is None:
            fused_gmm_act = "silu" if act_fn is jax.nn.silu else ("gelu" if act_fn is jax.nn.gelu else None)
        if ffn_activation is None:
            ffn_activation = _default_ffn_activation(act_fn)

        from easydel.infra.sharding import is_mpmd_mesh

        model_jax_mesh = getattr(self.mesh, "jax_mesh", self.mesh)
        unfolded_stage_mesh = (
            model_jax_mesh is not None
            and not is_mpmd_mesh(self.mesh)
            and tuple(expert_mesh.jax_mesh.axis_names) == tuple(getattr(model_jax_mesh, "axis_names", ()))
        )
        fuse_post_write = (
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
            and not any_quant_kernel
            and all(b is None for b in all_biases)
            and post_expert_norm_weight is None
            and hooks.refine_inputs_hook is None
            and hooks.scale_replicated_inputs is None
            and hooks.output_weights_hook is None
            and post_write_gate is not None
            and (seq_axis is None or (post_write_gate.ndim >= 2 and int(post_write_gate.shape[1]) == int(_sqln)))
        )
        pre_shared_arg = None
        if fuse_post_write and shared_expert is not None:
            if self.mesh is not None:
                with self.mesh:
                    pre_shared_arg = _eval_shared_expert(shared_expert, hidden_state)
            else:
                pre_shared_arg = _eval_shared_expert(shared_expert, hidden_state)
        post_gate_arg = post_write_gate if fuse_post_write else None
        smap_out_ps = PartitionSpec(batch_axes, seq_axis, None, tensor_axis_name) if fuse_post_write else output_ps

        fused_segment_acts = None
        if bool(getattr(self.config, "moe_decode_fused_segment_kernel", False)):
            decode_for_fused = decode_replicated_out or (
                inference_mode_forces_decode() and bool(self.config.use_expert_tensor_mode)
            )
            has_w8a8_split = (
                gate_up_kernel is None
                and all(isinstance(k, tuple) for k in (wi_kernel, wu_kernel, wd_kernel))
                and wi_act_bits == wu_act_bits == wd_act_bits == 8
            )
            has_w8a8_gup = (
                isinstance(gate_up_kernel, tuple) and isinstance(wd_kernel, tuple) and gup_act_bits == wd_act_bits == 8
            )
            fused_blockers = _collect_blockers(
                [
                    (
                        "not the decode-layout inference deferred dispatch",
                        not (replicated_deferred_dispatch and decode_for_fused),
                    ),
                    ("not on TPU", jax.default_backend() != "tpu"),
                    ("not gated int8 W8A8 experts", not (gated and (has_w8a8_split or has_w8a8_gup))),
                    ("expert biases", any(b is not None for b in all_biases)),
                    (
                        "fsdp gather-at-use, a quantization rule or an input hook",
                        gather_expert_weights_over_fsdp
                        or quant_rule is not None
                        or hooks.refine_inputs_hook is not None,
                    ),
                    ("input not in the module dtype", not input_in_module_dtype),
                ]
            )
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

        use_expert_tensor = self.config.use_expert_tensor_mode
        wspec = partial(
            self.get_moe_spec, fsdp_shards_experts=gather_expert_weights_over_fsdp, module_view=compound_expert_axis
        )

        def _wspec_for(kernel_arg, direction):
            if kernel_arg is None:
                return None
            base = wspec(direction, use_expert_tensor, is_bias=False)
            if isinstance(kernel_arg, tuple):
                return (base, PartitionSpec(base[0], None, base[2] if direction == "column" else None))
            return base

        col_bias_spec = wspec("column", use_expert_tensor, is_bias=True)
        row_bias_spec = wspec("row", use_expert_tensor, is_bias=True)
        wikps = _wspec_for(wi_kernel, "column") if gate_up_kernel is None else None
        wukps = _wspec_for(wu_kernel, "column") if gate_up_kernel is None else None
        wgukps = _wspec_for(gate_up_kernel, "column") if gate_up_kernel is not None else None
        wdkps = _wspec_for(wd_kernel, "row")
        wibps = col_bias_spec if gate_up_kernel is None and wi_bias is not None else None
        wubps = col_bias_spec if gate_up_kernel is None and wu_bias is not None else None
        wgubps = col_bias_spec if gate_up_kernel is not None and gate_up_bias is not None else None
        wdbps = row_bias_spec if wd_bias is not None else None
        w_enorm_ps = PartitionSpec(row_bias_spec[0], None) if post_expert_norm_weight is not None else None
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

        preferred = (
            jnp.float32
            if jnp.dtype(self.dtype) == jnp.float32
            else (jnp.float16 if jnp.dtype(self.dtype) == jnp.float16 else jnp.bfloat16)
        )
        gmm_kws: dict[str, tp.Any] = {"preferred_element_type": preferred}
        if jnp.dtype(self.dtype) == jnp.float32:
            gmm_kws["precision"] = jax.lax.Precision.HIGHEST
        dense_gmm_tile_fallback = False
        if self.config.moe_force_xla_gmm:
            gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)
        elif jax.default_backend() == "tpu":
            moe_bm = int(getattr(self.config, "moe_tiling_size_batch", 1024))
            moe_bn = int(getattr(self.config, "moe_tiling_size_dim", 1024))
            if jnp.dtype(self.dtype) == jnp.float16:
                gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)
            elif (moe_bm % 8 != 0) or (moe_bn % 128 != 0):
                gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)
                dense_gmm_tile_fallback = True
            else:
                gmm_kws["platform"] = "pallas"
                if check_bool_flag("DISABLE_MOE_AUTOTUNE_ON_TPU", False):
                    gmm_kws["cfg"] = GroupedMatmulConfig(
                        platform="pallas", bypass_xla_tiling=True, block_m=moe_bm, block_n=moe_bn, block_k=512
                    )

        use_quantized_ragged_dot = (
            quant_rule is not None and quant_rule.act_qtype is not None and gmm_kws.get("platform") != "pallas"
        )
        if quant_rule is not None:
            logger.info(
                "MoE %s on %s: %s.",
                "quantized training" if use_quantized_ragged_dot else "quantization-aware training",
                type(self).__name__,
                "quantized ragged_dot (narrow-type contraction)"
                if use_quantized_ragged_dot
                else "discretized kernels with the existing grouped matmul (no narrow-type compute)",
            )

        ctx = _MoeDispatchContext(
            config=self.config,
            dtype=self.dtype,
            hidden_size=hd,
            n_routed_experts=self.n_routed_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            layer_idx=layer_idx,
            expert_axis_name=expert_axis_name,
            tensor_axis_name=tensor_axis_name,
            fsdp_axis_name=fsdp_axis_name,
            ep_size=ep_size,
            tp_size=tp_size,
            fsdp_size=fsdp_size,
            use_expert_tensor=use_expert_tensor,
            use_ring_of_experts=bool(self.config.use_ring_of_experts),
            ep_carries_batch=ep_carries_batch,
            moe_chunk_size=moe_chunk_size,
            row_gather_kernel=row_gather_kernel,
            defer_tp_reduce=defer_tp_reduce,
            replicated_deferred_dispatch=replicated_deferred_dispatch,
            use_local_expert_ffn=use_local_expert_ffn,
            local_out_replicated=local_out_replicated,
            local_ffn_window_rows=local_ffn_window_rows,
            decode_replicated_out=decode_replicated_out,
            fuse_post_write=fuse_post_write,
            gather_expert_weights_over_fsdp=gather_expert_weights_over_fsdp,
            prequantize_dispatch_rows=prequantize_dispatch_rows,
            quant_rule=quant_rule,
            use_quantized_ragged_dot=use_quantized_ragged_dot,
            gmm_kws=gmm_kws,
            dense_gmm_tile_fallback=dense_gmm_tile_fallback,
            fused_gmm_act=fused_gmm_act,
            fused_gmm_act_params=fused_gmm_act_params,
            ffn_activation=ffn_activation,
            act_bits=(wi_act_bits, wu_act_bits, gup_act_bits, wd_act_bits),
            platforms=(wi_plat, wu_plat, gup_plat, wd_plat),
            hooks=hooks,
            shared_combine=shared_combine,
            shared_fused_act=shared_fused_act,
            fused_segment_acts=fused_segment_acts,
            post_expert_norm_eps=post_expert_norm_eps,
        )

        @partial(
            shard_map,
            mesh=expert_mesh.jax_mesh,
            in_specs=(
                input_ps,
                glps,
                (wikps, wukps, wgukps, wdkps),
                (wibps, wubps, wgubps, wdbps),
                w_enorm_ps,
                shared_ps,
                output_ps if pre_shared_arg is not None else None,
                PartitionSpec(batch_axes, seq_axis, None) if fuse_post_write else None,
                PartitionSpec() if per_expert_scale is not None else None,
            ),
            out_specs=smap_out_ps,
            check_vma=False,
        )
        def _sparse_call(
            x,
            g_logits,
            kernels_tuple,
            biases_tuple,
            enorm_w=None,
            sh_k=None,
            pre_sh=None,
            post_g=None,
            per_exp_scale=None,
        ):
            if g_logits.ndim == 3:
                g_logits = g_logits.reshape(-1, g_logits.shape[-1])
            active_select_hook = _wrap_select_hook_with_scale(ctx.hooks.select_hook, per_exp_scale)
            expert_shard_id = jax.lax.axis_index(ctx.expert_axis_name)

            if ctx.gather_expert_weights_over_fsdp:
                kernels_tuple, (*biases_list, enorm_w) = _moe_gather_fsdp_params(
                    ctx, kernels_tuple, (*biases_tuple, enorm_w)
                )
                biases_tuple = tuple(biases_list)
            if ctx.quant_rule is not None and not ctx.use_quantized_ragged_dot:
                kernels_tuple = _moe_fake_quant_kernels(ctx, *kernels_tuple)
            wi_k, wu_k, gup_k, wd_k = kernels_tuple

            def _ffn(x_r, gs, sel, *, explicit_kernels=None, **kw):
                return _moe_run_expert_ffn(
                    ctx,
                    x_r,
                    gs,
                    sel,
                    kernels=explicit_kernels if explicit_kernels is not None else kernels_tuple,
                    biases=biases_tuple,
                    post_expert_norm_weight=enorm_w,
                    **kw,
                )

            if ctx.use_local_expert_ffn:
                out = _moe_dispatch_local_expert(
                    ctx, x, g_logits, wi_k, wu_k, gup_k, wd_k, expert_shard_id, active_select_hook=active_select_hook
                )
            elif ctx.ep_carries_batch:
                has_extra = (
                    any(b is not None for b in biases_tuple)
                    or enorm_w is not None
                    or ctx.quant_rule is not None
                    or ctx.use_quantized_ragged_dot
                    or any(isinstance(k, tuple) for k in kernels_tuple)
                )
                out = _moe_dispatch_ep_batch(
                    ctx,
                    x,
                    g_logits,
                    _ffn,
                    expert_shard_id,
                    active_select_hook=active_select_hook,
                    has_bias_or_norm_or_quant=has_extra,
                )
            elif ctx.replicated_deferred_dispatch:
                fused_k = None
                if ctx.fused_segment_acts is not None:
                    if gup_k is not None:
                        gc, uc = jnp.split(gup_k[0], 2, axis=-1)
                        gs_, us_ = jnp.split(gup_k[1], 2, axis=-1)
                        fused_k = ((gc, gs_), (uc, us_), wd_k)
                    else:
                        fused_k = (wi_k, wu_k, wd_k)
                out = _moe_dispatch_replicated_deferred(
                    ctx, x, g_logits, _ffn, expert_shard_id, sh_k, fused_k, active_select_hook=active_select_hook
                )
            elif ctx.moe_chunk_size is not None:
                out = _moe_dispatch_chunked(
                    ctx,
                    x,
                    g_logits,
                    _ffn,
                    expert_shard_id,
                    active_select_hook=active_select_hook,
                    explicit_kernels=kernels_tuple,
                    pre_shared_local=pre_sh,
                    post_gate_local=post_g,
                )
            else:
                out = _moe_dispatch_replicated_block(
                    ctx, x, g_logits, _ffn, expert_shard_id, active_select_hook=active_select_hook
                )

            if ctx.decode_replicated_out and not ctx.replicated_deferred_dispatch:
                out = jax.lax.all_gather(out, ctx.tensor_axis_name, axis=2, tiled=True)
            return out

        output = _sparse_call(
            hidden_state,
            gate_logits_arg,
            (wi_kernel, wu_kernel, gate_up_kernel, wd_kernel),
            (wi_bias, wu_bias, gate_up_bias, wd_bias),
            post_expert_norm_weight,
            shared_kernels,
            pre_shared_arg,
            post_gate_arg,
            per_expert_scale,
        )

        seq_logical = SP if seq_axis is not None else EMPTY
        original_output_ps = resolver.resolve(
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
            orig_axes = tuple(original_output_ps)
            original_output_ps = PartitionSpec(
                batch_axis_names if len(batch_axis_names) > 1 else orig_axes[0],
                seq_axis if seq_axis is not None else orig_axes[1],
                *orig_axes[2:],
            )
        if self.config.use_sharding_constraint:
            output = spx.with_sharding_constraint(output, original_output_ps, mesh=self.mesh)

        return output, prein_gate_logits, (shared_kernels is not None or fuse_post_write)

    def gated_shared_expert_call(
        self, shared_expert: spx.Module, shared_expert_gate: spx.Module, *, fp32_combine: bool = False
    ) -> Callable[[jax.Array], jax.Array]:
        """Build a stage-mesh-aware ``sigmoid(gate(x)) * shared_expert(x)`` callable for ``moe_call``."""

        def _eval(x: jax.Array) -> jax.Array:
            stage_mesh = resolve_stage_mesh(self.config.mesh, arr=x)
            if stage_mesh is not None:
                with spx.use_mesh(stage_mesh):
                    shared_out, gate_input = _eval_shared_expert(shared_expert, x), shared_expert_gate(x)
            else:
                shared_out, gate_input = _eval_shared_expert(shared_expert, x), shared_expert_gate(x)
            if fp32_combine:
                return shared_out.astype(jnp.float32) * jax.nn.sigmoid(gate_input.astype(jnp.float32))
            return shared_out * jax.nn.sigmoid(gate_input)

        return _eval

    def moe_call(
        self,
        hidden_state: jax.Array,
        gate_layer: spx.Module,
        expert_layer: spx.Module,
        wi_kernel: jax.Array | None = None,
        wu_kernel: jax.Array | None = None,
        wd_kernel: jax.Array | None = None,
        wi_bias: jax.Array | None = None,
        wu_bias: jax.Array | None = None,
        wd_bias: jax.Array | None = None,
        gate_up_kernel: jax.Array | None = None,
        gate_up_bias: jax.Array | None = None,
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
        """Dispatch to the configured MoE execution path (FUSED_MOE / STANDARD_MOE / DENSE_MOE)."""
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
            shared_out = _eval_shared_expert(shared_expert, hidden_state)
            output = (
                (output.astype(shared_out.dtype) + shared_out).astype(output.dtype)
                if shared_out.dtype != output.dtype
                else output + shared_out
            )
        return output, aux

    def _moe_call_dense(
        self,
        hidden_state: jax.Array,
        gate_layer: spx.Module,
        wi_kernel: jax.Array | None,
        wu_kernel: jax.Array | None,
        wd_kernel: jax.Array,
        wi_bias: jax.Array | None = None,
        wu_bias: jax.Array | None = None,
        wd_bias: jax.Array | None = None,
        gate_up_kernel: jax.Array | None = None,
        gate_up_bias: jax.Array | None = None,
        ffn_activation: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
        gate_hidden_state: jax.Array | None = None,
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
        """Dense MoE forward pass using per-token batched einsums."""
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
        batch_size, seq_len, hidden_dim = hidden_state.shape
        tokens = batch_size * seq_len
        prein_gate_logits, router_probs = self._compute_router_scores(
            hidden_state, gate_layer, hooks, gate_hidden_state=gate_hidden_state
        )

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
            weights = self._apply_capacity_mask(
                experts.reshape(batch_size, seq_len, self.num_experts_per_tok),
                weights.reshape(batch_size, seq_len, self.num_experts_per_tok),
                capacity_factor,
            ).reshape(tokens, self.num_experts_per_tok)

        if ffn_activation is None:
            ffn_activation = _default_ffn_activation(act_fn)
        precision = getattr(self, "precision", None)
        hidden_flat = hidden_state.reshape(tokens, hidden_dim)
        if hooks.refine_inputs_hook is not None:
            hidden_flat = hooks.refine_inputs_hook(hidden_flat, weights, hidden_state.shape)
        hidden_exp = jnp.broadcast_to(hidden_flat[:, None, :], (tokens, self.num_experts_per_tok, hidden_dim))
        if hooks.scale_replicated_inputs is not None:
            hidden_exp = hooks.scale_replicated_inputs(hidden_exp.reshape(-1, hidden_dim), weights.reshape(-1)).reshape(
                tokens, self.num_experts_per_tok, hidden_dim
            )

        def _proj(k: jax.Array, b: jax.Array | None, inp: jax.Array, eq: str) -> jax.Array:
            res = jnp.einsum(eq, inp, jnp.take(k.astype(self.dtype), experts, axis=0), precision=precision)
            return res if b is None else res + jnp.take(b.astype(self.dtype), experts, axis=0)

        if gate_up_kernel is not None:
            w0, w1 = jnp.split(_proj(gate_up_kernel, gate_up_bias, hidden_exp, "tkh,tkhm->tkm"), 2, axis=-1)
        else:
            w0 = _proj(wi_kernel, wi_bias, hidden_exp, "tkh,tkhm->tkm")
            w1 = None if wu_kernel is None else _proj(wu_kernel, wu_bias, hidden_exp, "tkh,tkhm->tkm")

        intermediate = ffn_activation(w0, w1)
        if hooks.before_wo is not None:
            intermediate = hooks.before_wo(intermediate)
        outputs = _proj(wd_kernel, wd_bias, intermediate, "tkm,tkmh->tkh")
        if post_expert_norm_weight is not None:
            outputs = apply_expert_rms_norm(outputs, post_expert_norm_weight, experts, eps=post_expert_norm_eps)
        if hooks.after_wo is not None:
            outputs = hooks.after_wo(outputs)
        loads = (
            jnp.bincount(
                experts.reshape(-1), weights=(weights > 0).astype(self.dtype).reshape(-1), length=self.n_routed_experts
            ).astype(self.dtype)
            if output_metrics
            else None
        )
        return self._finalize_moe_combine(
            outputs,
            weights,
            hooks,
            shape=(batch_size, seq_len, hidden_dim),
            router_logits=prein_gate_logits,
            router_probs=router_probs,
            experts=experts,
            loads=loads,
            output_metrics=output_metrics,
        )

    def _finalize_moe_combine(
        self,
        outputs: jax.Array,
        weights: jax.Array,
        hooks: MoeFusedHooks,
        *,
        shape: tuple[int, int, int],
        router_logits: jax.Array,
        router_probs: jax.Array,
        experts: jax.Array,
        loads: jax.Array | None,
        output_metrics: bool,
    ) -> tuple[jax.Array, MoeMetrics | jax.Array]:
        """Apply combine hooks, weighted sum over top-k experts, and optional metrics packaging."""
        if hooks.before_combine is not None:
            outputs, weights = hooks.before_combine(outputs, weights)
        combine_w = hooks.output_weights_hook(weights) if hooks.output_weights_hook is not None else weights
        output = jnp.sum(outputs * combine_w[..., None], axis=1).reshape(*shape)
        if hooks.finalize_output is not None:
            output = hooks.finalize_output(output)
        if output_metrics:
            return output, self._compute_metrics(router_logits, router_probs, experts, weights, loads)
        return output, router_logits

    def _configure_hooks_for_routing_strategy(self) -> MoeFusedHooks:
        """Resolve effective hooks for the current routing strategy without mutating ``self``."""
        if self.moe_hooks.refine_weights_hook is not None or self.moe_hooks.select_hook is not None:
            return self.moe_hooks
        default_hooks: dict[MoeRoutingStrategy, Callable[[jax.Array], jax.Array]] = {
            MoeRoutingStrategy.TOP_K: lambda w: (
                w if w.shape[-1] <= 1 else w / jnp.maximum(w.sum(axis=-1, keepdims=True), 1e-8)
            ),
            MoeRoutingStrategy.TOP_K_NDIV: lambda w: w,
            MoeRoutingStrategy.SWITCH: lambda w: jnp.ones_like(w),
            MoeRoutingStrategy.EMPTY_CHOICE: lambda w: jnp.ones_like(w) / jnp.maximum(w.shape[-1], 1),
            MoeRoutingStrategy.HASH: lambda w: jnp.ones_like(w) / jnp.maximum(w.shape[-1], 1),
        }
        hook = default_hooks.get(self.routing_strategy)
        return self.moe_hooks.replace(refine_weights_hook=hook) if hook is not None else self.moe_hooks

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
        """Standard MoE forward pass: routing, permutation, ``expert_layer`` call, and combining."""
        hooks = self._configure_hooks_for_routing_strategy() if hooks is None else hooks
        hidden_state = hidden_state.astype(self.dtype)
        batch_size, seq_len, hidden_size = hidden_state.shape
        router_logits, router_probs = self._compute_router_scores(
            hidden_state,
            gate_layer,
            hooks,
            gate_hidden_state=gate_hidden_state,
            promote_logits_f32=True,
            reform_router_probs_fn=reform_router_probs_fn,
        )
        if validate_inputs:
            self._validate_routing_inputs(hidden_state, router_logits)

        selected_weights, selected_experts = get_experts_location(
            gate_logits=router_probs,
            pre_bias_logits=None,
            select_hook=_wrap_select_hook_with_scale(hooks.select_hook, per_expert_scale),
            refine_weights_hook=hooks.refine_weights_hook,
            num_experts_per_tok=self.num_experts_per_tok,
        )
        if apply_capacity_constraint:
            selected_experts, selected_weights = self._apply_capacity_constraint(selected_experts, selected_weights)

        sorted_inputs, sort_order, _, group_sizes, sorted_experts = permute(
            inputs=hidden_state,
            gate_logits=router_probs,
            preselected_routing=(selected_weights, selected_experts),
            num_experts_per_tok=self.num_experts_per_tok,
            num_experts=self.n_routed_experts,
            dtype=self.dtype,
            layer_idx=layer_idx,
            refine_inputs_hook=hooks.refine_inputs_hook,
            scale_replicated_inputs=hooks.scale_replicated_inputs,
        )
        out_sorted = expert_layer(sorted_inputs, group_sizes, sorted_experts)
        out_unflat = sort_activations(out_sorted, jnp.argsort(sort_order), inverse_indices=sort_order).reshape(
            batch_size * seq_len, self.num_experts_per_tok, hidden_size
        )
        return self._finalize_moe_combine(
            out_unflat,
            selected_weights,
            hooks,
            shape=(batch_size, seq_len, hidden_size),
            router_logits=router_logits,
            router_probs=router_probs,
            experts=selected_experts,
            loads=group_sizes,
            output_metrics=output_metrics,
        )

    @abstractmethod
    def forward(
        self, hidden_states: Float[Array, "batch seq hidden_dim"], **kwargs
    ) -> tuple[Float[Array, "batch seq hidden_dim"], MoeMetrics]:
        """Run the MoE forward pass; concrete subclasses must implement this."""
        pass
