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

"""Runtime multi-projection fusion with concat-free backward VJP.

Linear-attention blocks (KDA ``q/k/v/b/g_a/f_a_proj``, split-mode GDN
``in_proj_{qkv,z,b,a}``) and gated hyper-connections (``input_mix_weight_down``
+ ``block_inject_weight``) apply several independent parallel linear modules to
the exact same activation tensor while preserving separate parameter leaves for
checkpoint compatibility.

When tensor parallelism is inactive (``tp_size <= 1``) and token count is large
enough that activation bandwidth dominates weight concatenation (training and
long prefill, never single-token decode), concatenating the compact weights
along their replicated output axis fuses:

* ``k`` separate forward reads of the shared input and ``k`` GEMMs (including
  starved narrow ``N = 4..128`` gate projections) into one 128-bit-aligned GEMM;
* ``k`` separate FSDP weight AllGathers into one coalesced AllGather;
* narrow backward cotangents (combined width ``<= hidden_size``) into one
  coalesced 128-bit-aligned GEMM pair while keeping wide cotangents (``q``,
  ``k``, ``v``, ``qkv``, ``z``) concat-free so backward never allocates
  activation-sized concatenation buffers.
"""

from __future__ import annotations

import functools
import math
import typing as tp

import jax
import jax.lax as lax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array

from easydel.infra.sharding import mesh_axis_size, resolve_stage_mesh
from easydel.layers.norms import promote_dtype
from easydel.utils import is_inference_mode

from ._linear import ColumnParallelLinear, RowParallelLinear

__all__ = (
    "can_fuse_column_linears",
    "can_fuse_parallel_linears",
    "fused_column_projections_and_split",
    "fused_parallel_projections_and_split",
)

# Minimum token count (product of leading batch/seq dims) for runtime weight
# concatenation to beat separate GEMMs. Single-token decode and tiny prefills
# stay on separate projections so decode never copies full weight matrices.
_FUSED_MULTI_PROJ_MIN_TOKENS: tp.Final[int] = 512

# Pad non-aligned fused output widths (e.g. GatedResidual 320 + 4 = 324 -> 328)
# with zero columns to satisfy 16-byte (8 BF16/FP16) GPU Tensor Core / TMA
# alignment without changing any unpadded output or gradient values.
_FUSED_MULTI_PROJ_ALIGN_TO: tp.Final[int] = 8


# Minimum trailing-width alignment (in elements) required to greedily coalesce
# adjacent backward cotangent groups into one concatenated GEMM. Excluding odd /
# sub-64-bit widths (e.g. ``shared_expert_gate`` with width=1 = 2 bytes in bf16)
# prevents XLA:GPU's ``input_concatenate_fusion`` from losing 128-bit vectorization
# across a wide companion tensor (1024-1280 cols -> 30-35 ms on 8x B300).
_BWD_COALESCE_MIN_ALIGN: tp.Final[int] = 4


def _normalize_precision(precision: lax.PrecisionLike) -> lax.PrecisionLike:
    """Convert list-form JAX precision specs into hashable tuples."""
    return tuple(precision) if isinstance(precision, list) else precision


def _axis_entry_names(entry: tp.Any) -> tuple[str, ...]:
    """Flatten a PartitionSpec axis entry into a tuple of physical axis names."""
    if entry is None:
        return ()
    if isinstance(entry, str):
        return (entry,)
    if isinstance(entry, (tuple, list)):
        return tuple(ax for ax in entry if isinstance(ax, str))
    return ()


def _column_axis_is_unsharded(sharding: tp.Any) -> bool:
    """Return ``True`` unless ``sharding`` shards axis 1 across a live mesh axis."""
    if not isinstance(sharding, NamedSharding):
        return True
    spec = sharding.spec
    if len(spec) < 2 or spec[1] is None:
        return True
    mesh_shape = getattr(sharding.mesh, "shape", {})
    return not any(int(mesh_shape.get(ax, 1)) > 1 for ax in _axis_entry_names(spec[1]))


def _row_sharding_signature(sharding: tp.Any) -> tuple[str, ...] | None:
    """Return active mesh axes sharding axis 0 of a ``NamedSharding``, or ``None``."""
    if not isinstance(sharding, NamedSharding):
        return None
    spec = sharding.spec
    if len(spec) < 1 or spec[0] is None:
        return ()
    mesh_shape = getattr(sharding.mesh, "shape", {})
    return tuple(ax for ax in _axis_entry_names(spec[0]) if int(mesh_shape.get(ax, 1)) > 1)


def _active_tp_size(config: tp.Any, hidden_states: Array) -> int:
    """Resolve the active tensor-parallel mesh axis size from ``config`` or live context."""
    eff_config = config
    if eff_config is None:
        try:
            from easydel.operations.runtime import _ACTIVE_OP_CONFIG

            eff_config = _ACTIVE_OP_CONFIG.get()
        except Exception:
            eff_config = None
    if eff_config is not None:
        raw_mesh = getattr(eff_config, "mesh", None)
        paxis = getattr(eff_config, "partition_axis", None)
        if raw_mesh is not None and paxis is not None:
            tp_axis = getattr(paxis, "tensor_parallel_axis", None)
            if tp_axis is not None:
                stage_mesh = resolve_stage_mesh(raw_mesh, arr=hidden_states)
                return int(mesh_axis_size(stage_mesh, tp_axis))

    incontext_mesh = spx.get_current_stage_mesh(spx.get_incontext_mesh(raise_error=False), raise_error=False)
    jax_mesh = getattr(incontext_mesh, "jax_mesh", incontext_mesh) if incontext_mesh is not None else None
    if jax_mesh is not None:
        mesh_shape = getattr(jax_mesh, "shape", {})
        if "tp" in mesh_shape:
            return int(mesh_shape["tp"])
    return 1


def can_fuse_parallel_linears(
    linears: tp.Sequence[tp.Any],
    hidden_states: Array,
    *,
    config: tp.Any = None,
    tp_size: int | None = None,
    min_tokens: int = _FUSED_MULTI_PROJ_MIN_TOKENS,
    allow_fused_layout: bool = False,
) -> bool:
    """Return whether ``linears`` can safely run through :func:`fused_parallel_projections_and_split`.

    Supports homogeneous tuples of plain, bias-free :class:`ColumnParallelLinear`
    or :class:`RowParallelLinear` modules sharing ``hidden_states`` when tensor
    parallelism is inactive (``tp_size <= 1``).

    Args:
        linears: Two or more :class:`ColumnParallelLinear` or
            :class:`RowParallelLinear` modules sharing ``hidden_states`` as input.
        hidden_states: Input activation tensor ``[..., hidden_size]``.
        config: Optional model config used to check tensor-parallel mesh size.
        tp_size: Optional precomputed tensor-parallel axis size.
        min_tokens: Minimum leading token count required to fuse.
        allow_fused_layout: When ``True``, allow :class:`ColumnParallelLinear`
            modules that carry a :class:`FusedProjectionLayout` metadata object
            (which ``ParallelLinear.forward`` does not read; callers remain
            responsible for splitting that slice with the layout's splitter).

    Returns:
        ``True`` when runtime weight concatenation is exact, TP-safe, hook-free,
        and beneficial for the current input shape.
    """
    if len(linears) < 2 or is_inference_mode():
        return False
    if getattr(hidden_states, "ndim", 0) < 2:
        return False
    num_tokens = math.prod(int(d) for d in hidden_states.shape[:-1])
    if num_tokens < int(min_tokens):
        return False
    if tp_size is not None and int(tp_size) > 1:
        return False
    if _active_tp_size(config, hidden_states) > 1:
        return False

    first_cls = type(linears[0])
    if first_cls not in (ColumnParallelLinear, RowParallelLinear):
        return False

    hidden_size = int(hidden_states.shape[-1])
    ref_dtype: jnp.dtype | None = None
    ref_precision: lax.PrecisionLike = None
    ref_weight_dtype: jnp.dtype | None = None
    ref_layout: tp.Any = None
    ref_row_sig: tuple[str, ...] | None = None
    has_ref_row_sig = False

    for idx, lin in enumerate(linears):
        if type(lin) is not first_cls:
            return False
        if lin.use_bias or getattr(lin, "bias", None) is not None:
            return False
        if getattr(lin.forward, "_easydel_auto_remat_wrapped", False):
            return False
        if (
            lin.distributed_matmul is not None
            or (lin.layout is not None and not (allow_fused_layout and first_cls is ColumnParallelLinear))
            or lin.output_scale != 1.0
            or lin.output_dtype is not None
            or lin.input_cast_mode != "promote"
        ):
            return False
        if (
            getattr(lin, "_spx_pre_hooks", None)
            or getattr(lin, "_spx_fwd_hooks", None)
            or getattr(lin, "_spx_contexts", None)
            or getattr(lin, "_spx_policy", None) is not None
        ):
            return False
        if spx.quantization.rule_for(lin, "dot_general") is not None:
            return False

        weight_param = getattr(lin, "weight", None)
        kernel = None if weight_param is None else weight_param.value
        if not isinstance(kernel, jax.Array) or kernel.ndim != 2 or int(kernel.shape[0]) != hidden_size:
            return False

        k_sharding = getattr(kernel, "sharding", None)
        if first_cls is ColumnParallelLinear and not _column_axis_is_unsharded(k_sharding):
            return False
        row_sig = _row_sharding_signature(k_sharding)

        lin_dtype = jnp.dtype(lin.dtype)
        lin_precision = _normalize_precision(lin.precision)
        lin_w_dtype = jnp.dtype(kernel.dtype)
        lin_layout = lin.sharding_layout

        if idx == 0:
            ref_dtype = lin_dtype
            ref_precision = lin_precision
            ref_weight_dtype = lin_w_dtype
            ref_layout = lin_layout
            if row_sig is not None:
                ref_row_sig = row_sig
                has_ref_row_sig = True
        else:
            if (
                lin_dtype != ref_dtype
                or lin_precision != ref_precision
                or lin_w_dtype != ref_weight_dtype
                or lin_layout != ref_layout
            ):
                return False
            if has_ref_row_sig and row_sig is not None and row_sig != ref_row_sig:
                return False
            if not has_ref_row_sig and row_sig is not None:
                ref_row_sig = row_sig
                has_ref_row_sig = True

    return True


def _split_trailing_widths(arr: Array, widths: tuple[int, ...], *, axis: int, padded: bool) -> tuple[Array, ...]:
    """Split ``arr`` along ``axis`` into ``widths``, discarding trailing zero padding if ``padded``."""
    offsets: list[int] = []
    acc = 0
    limit = len(widths) if padded else len(widths) - 1
    for sz in widths[:limit]:
        acc += sz
        offsets.append(acc)
    parts = jnp.split(arr, offsets, axis=axis)
    return tuple(parts[: len(widths)])


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def _fused_multi_column_dot(
    x: Array,
    weights: tuple[Array, ...],
    precision: lax.PrecisionLike,
    pad_align_to: int,
    replicate_weights: bool,
    group_counts: tuple[int, ...],
    leaf_splits: tuple[tuple[int, ...] | None, ...] | None,
) -> tuple[Array, ...]:
    """Concatenate weights along axis 1 (optionally zero-padded to ``pad_align_to``), run one GEMM, and split."""
    if replicate_weights:
        # RowParallelLinear kernels are FSDP/SP-sharded along axis 1 (the concat axis),
        # while companion narrow weights (e.g. GatedResidual block_inject_weight [H, 4])
        # may be replicated. Replicating compact weights BEFORE concatenating on axis 1
        # turns cross-rank sharded-axis concat/split (which triggers XLA all-to-all +
        # collective-permute) into one clean AllGather + zero-comm local concat/split.
        weights = tuple(spx.sharding.with_sharding_constraint(w, PartitionSpec(None, None)) for w in weights)
    leaf_widths = tuple(int(w.shape[1]) for w in weights)
    out_widths_list: list[int] = []
    if leaf_splits is not None:
        for w_width, sub in zip(leaf_widths, leaf_splits, strict=True):
            if sub is None:
                out_widths_list.append(w_width)
            else:
                out_widths_list.extend(sub)
    else:
        pos = 0
        for count in group_counts:
            out_widths_list.append(sum(leaf_widths[pos : pos + count]))
            pos += count
    out_widths = tuple(out_widths_list)
    total_out = sum(out_widths)
    pad = (-total_out) % pad_align_to if pad_align_to > 1 else 0
    if pad > 0:
        zero_cols = jnp.zeros((int(weights[0].shape[0]), pad), dtype=weights[0].dtype)
        merged_w = jnp.concatenate((*weights, zero_cols), axis=1)
    else:
        merged_w = jnp.concatenate(weights, axis=1)
    projected = lax.dot_general(
        x,
        merged_w,
        (((x.ndim - 1,), (0,)), ((), ())),
        precision=precision,
    )
    return _split_trailing_widths(projected, out_widths, axis=-1, padded=pad > 0)


def _fused_multi_column_dot_fwd(
    x: Array,
    weights: tuple[Array, ...],
    precision: lax.PrecisionLike,
    pad_align_to: int,
    replicate_weights: bool,
    group_counts: tuple[int, ...],
    leaf_splits: tuple[tuple[int, ...] | None, ...] | None,
) -> tuple[tuple[Array, ...], tuple[Array, tuple[Array, ...]]]:
    outputs = _fused_multi_column_dot(x, weights, precision, pad_align_to, replicate_weights, group_counts, leaf_splits)
    # Keep individual parameter leaves in the residual (not ``merged_w``) so
    # remat saves zero extra weight-concat activation buffers.
    return outputs, (x, weights)


def _fused_multi_column_dot_bwd(
    precision: lax.PrecisionLike,
    pad_align_to: int,
    replicate_weights: bool,
    group_counts: tuple[int, ...],
    leaf_splits: tuple[tuple[int, ...] | None, ...] | None,
    res: tuple[Array, tuple[Array, ...]],
    cotangents: tuple[Array, ...],
) -> tuple[Array, tuple[Array, ...]]:
    x, orig_weights = res
    batch_axes = tuple(range(x.ndim - 1))
    hidden_size = int(x.shape[-1])

    # When ``leaf_splits`` sub-splits a fused linear (e.g. GDN ``in_proj_qkv``
    # into ``(q, k, v)``), slice its compact weight matrix along axis 1 so each
    # split cotangent contracts directly without an activation-sized concat, then
    # concatenate only the compact weight gradients back to each original leaf.
    if leaf_splits is not None:
        expanded_weights: list[Array] = []
        leaf_reassemble: list[int] = []
        for w, sub in zip(orig_weights, leaf_splits, strict=True):
            if sub is None or len(sub) == 1:
                expanded_weights.append(w)
                leaf_reassemble.append(1)
            else:
                if replicate_weights:
                    w = spx.sharding.with_sharding_constraint(w, PartitionSpec(None, None))
                off = 0
                for sz in sub:
                    expanded_weights.append(w[:, off : off + sz])
                    off += sz
                leaf_reassemble.append(len(sub))
        weights = tuple(expanded_weights)
        eff_group_counts = (1,) * len(weights)
    else:
        weights = orig_weights
        leaf_reassemble = []
        eff_group_counts = group_counts

    leaf_widths = tuple(int(w.shape[1]) for w in weights)
    group_ranges: list[tuple[int, int, int]] = []
    pos = 0
    for count in eff_group_counts:
        end = pos + count
        group_ranges.append((pos, end, sum(leaf_widths[pos:end])))
        pos = end
    n_groups = len(group_ranges)

    d_x: Array | None = None
    d_weights: list[Array] = []

    # Greedily coalesce consecutive aligned narrow cotangent groups whose
    # combined width stays within ``hidden_size`` (e.g. KDA ``[d_b, d_g_a, d_f_a]``
    # = 288 <= 2304, GDN ``[d_b, d_a]`` = 64/96, GatedResidual ``[d_down, d_inj]``
    # = 324 -> padded 328 <= 8192) into one high-occupancy GEMM pair while keeping
    # wide cotangents (``q``, ``k``, ``v``, ``qkv``, ``z``) and sub-64-bit unaligned
    # slices (e.g. ``shared_expert_gate`` width=1) strictly concat-free.
    idx = 0
    while idx < n_groups:
        w_start, w_end, group_width = group_ranges[idx]
        group_end = idx + 1
        if group_width % _BWD_COALESCE_MIN_ALIGN == 0:
            while (
                group_end < n_groups
                and group_ranges[group_end][2] % _BWD_COALESCE_MIN_ALIGN == 0
                and group_width + group_ranges[group_end][2] <= hidden_size
            ):
                group_width += group_ranges[group_end][2]
                w_end = group_ranges[group_end][1]
                group_end += 1

        if group_end == idx + 1 and (w_end - w_start) == 1:
            d_part = cotangents[idx]
            d_group_dot = d_part.astype(x.dtype) if d_part.dtype != x.dtype else d_part
            w_part = weights[w_start]
            if replicate_weights:
                w_part = spx.sharding.with_sharding_constraint(w_part, PartitionSpec(None, None))
            dx_term = lax.dot_general(
                d_group_dot,
                w_part,
                (((d_group_dot.ndim - 1,), (1,)), ((), ())),
                precision=precision,
            )
            d_x = dx_term if d_x is None else (d_x + dx_term)
            dw_part = lax.dot_general(
                x,
                d_group_dot,
                ((batch_axes, batch_axes), ((), ())),
                precision=precision,
            )
            d_weights.append(dw_part.astype(w_part.dtype) if dw_part.dtype != w_part.dtype else dw_part)
        else:
            group_leaf_widths = leaf_widths[w_start:w_end]
            group_parts = [(ct.astype(x.dtype) if ct.dtype != x.dtype else ct) for ct in cotangents[idx:group_end]]
            w_parts = list(weights[w_start:w_end])
            if replicate_weights:
                w_parts = [spx.sharding.with_sharding_constraint(w, PartitionSpec(None, None)) for w in w_parts]
            g_pad = (-group_width) % pad_align_to if pad_align_to > 1 else 0
            if g_pad > 0:
                group_parts.append(jnp.zeros((*x.shape[:-1], g_pad), dtype=x.dtype))
                w_parts.append(jnp.zeros((hidden_size, g_pad), dtype=w_parts[0].dtype))
            d_group_dot = group_parts[0] if len(group_parts) == 1 else jnp.concatenate(group_parts, axis=-1)
            w_group = w_parts[0] if len(w_parts) == 1 else jnp.concatenate(w_parts, axis=1)
            dx_term = lax.dot_general(
                d_group_dot,
                w_group,
                (((d_group_dot.ndim - 1,), (1,)), ((), ())),
                precision=precision,
            )
            d_x = dx_term if d_x is None else (d_x + dx_term)
            dw_group = lax.dot_general(
                x,
                d_group_dot,
                ((batch_axes, batch_axes), ((), ())),
                precision=precision,
            )
            if replicate_weights:
                # Keep the compact concatenated gradient replicated across axis 1
                # before splitting so XLA performs a zero-comm local slice instead
                # of cross-rank collective-permute / all-to-all resharding.
                dw_group = spx.sharding.with_sharding_constraint(dw_group, PartitionSpec(None, None))
            for dw_part, w_orig in zip(
                _split_trailing_widths(dw_group, group_leaf_widths, axis=1, padded=g_pad > 0),
                weights[w_start:w_end],
                strict=True,
            ):
                d_weights.append(dw_part.astype(w_orig.dtype) if dw_part.dtype != w_orig.dtype else dw_part)

        idx = group_end

    assert d_x is not None
    d_x = d_x.astype(x.dtype) if d_x.dtype != x.dtype else d_x
    if leaf_splits is not None:
        merged_d_weights: list[Array] = []
        d_pos = 0
        for count, w_orig in zip(leaf_reassemble, orig_weights, strict=True):
            if count == 1:
                dw_leaf = d_weights[d_pos]
            else:
                dw_leaf = jnp.concatenate(d_weights[d_pos : d_pos + count], axis=1)
                if dw_leaf.dtype != w_orig.dtype:
                    dw_leaf = dw_leaf.astype(w_orig.dtype)
            merged_d_weights.append(dw_leaf)
            d_pos += count
        return d_x, tuple(merged_d_weights)
    return d_x, tuple(d_weights)


_fused_multi_column_dot.defvjp(_fused_multi_column_dot_fwd, _fused_multi_column_dot_bwd)


def _should_replicate_fused_row_weights(first: tp.Any) -> bool:
    """Return whether fused ``RowParallelLinear`` weights should be constrained replicated before concat.

    Disabled inside ``shard_map`` (e.g. ``zero1``/``zero2``/``ep_once``) when any active
    non-trivial mesh axis is manual, because ``with_sharding_constraint(PartitionSpec(None, None))``
    is redundant on already-local tensors and conflicts with manual mesh axes.
    """
    if not isinstance(first, RowParallelLinear):
        return False
    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty and ambient.manual_axes:
        if any(int(ambient.shape.get(nm, 1)) > 1 for nm in ambient.manual_axes):
            return False
    return True


def fused_parallel_projections_and_split(
    linears: tp.Sequence[ColumnParallelLinear | RowParallelLinear],
    hidden_states: Array,
    *,
    checkpoint_tag: str | None = None,
    pad_align_to: int = _FUSED_MULTI_PROJ_ALIGN_TO,
    group_counts: tuple[int, ...] | None = None,
    leaf_splits: tuple[tuple[int, ...] | None, ...] | None = None,
) -> tuple[Array, ...]:
    """Run multiple bias-free parallel linear modules as one fused GEMM.

    Callers should gate execution with :func:`can_fuse_parallel_linears`.

    Args:
        linears: Two or more eligible :class:`ColumnParallelLinear` or
            :class:`RowParallelLinear` modules.
        hidden_states: Shared input activation tensor ``[..., hidden_size]``.
        checkpoint_tag: Optional ``checkpoint_name`` label applied to each split
            output tensor.
        pad_align_to: Zero-pad total output width (and coalesced narrow backward
            groups) to a multiple of this alignment (default ``8`` for 128-bit
            BF16/FP16 GPU Tensor Core / TMA alignment). Pass ``1`` to disable.
        group_counts: Optional tuple of positive integers summing to
            ``len(linears)`` specifying contiguous runs of projections whose
            outputs stay concatenated into a single slice (e.g. ``(3, 1, 1, 1)``
            to keep ``(q, k, v)`` contiguous for a single fused depthwise conv1d
            with zero activation concat in both forward and backward). Mutually
            exclusive with ``leaf_splits``.
        leaf_splits: Optional per-linear sub-split widths (length ``len(linears)``)
            splitting a single wide projection directly during the fused forward
            split (e.g. ``((key_dim, key_dim, value_dim), None, None, None)`` for
            GDN ``in_proj_qkv``) while slicing only its compact weight matrix in
            backward (zero activation concat). Mutually exclusive with
            ``group_counts``.

    Returns:
        Tuple of projection outputs (one per linear when both ``group_counts``
        and ``leaf_splits`` are ``None``).
    """
    first = linears[0]
    raw_weights = tuple(lin.weight.value for lin in linears)
    if group_counts is not None and leaf_splits is not None:
        raise ValueError("`group_counts` and `leaf_splits` are mutually exclusive.")
    eff_leaf_splits: tuple[tuple[int, ...] | None, ...] | None = None
    if leaf_splits is not None:
        if len(leaf_splits) != len(raw_weights):
            raise ValueError(f"leaf_splits length ({len(leaf_splits)}) must match len(linears) ({len(raw_weights)}).")
        norm_splits: list[tuple[int, ...] | None] = []
        for w, sub in zip(raw_weights, leaf_splits, strict=True):
            if sub is None:
                norm_splits.append(None)
            else:
                sub_t = tuple(int(s) for s in sub)
                if not sub_t or any(s <= 0 for s in sub_t) or sum(sub_t) != int(w.shape[1]):
                    raise ValueError(f"leaf_splits entry {sub_t} must contain positive ints summing to {w.shape[1]}.")
                norm_splits.append(sub_t)
        eff_leaf_splits = tuple(norm_splits)
        eff_group_counts = (1,) * len(raw_weights)
    elif group_counts is None:
        eff_group_counts = (1,) * len(raw_weights)
    else:
        eff_group_counts = tuple(int(c) for c in group_counts)
        if any(c < 1 for c in eff_group_counts) or sum(eff_group_counts) != len(raw_weights):
            raise ValueError(
                f"group_counts {eff_group_counts} must contain positive integers summing to {len(raw_weights)}."
            )
    promoted = promote_dtype((hidden_states, *raw_weights), dtype=first.dtype)
    inputs_p = promoted[0]
    weights_p = tuple(promoted[1:])

    dot_dtype = jnp.result_type(inputs_p.dtype, *(w.dtype for w in weights_p))
    if inputs_p.dtype != dot_dtype:
        inputs_p = inputs_p.astype(dot_dtype)
    weights_p = tuple(w.astype(dot_dtype) if w.dtype != dot_dtype else w for w in weights_p)

    precision = _normalize_precision(first.precision)
    out_features = sum(int(w.shape[1]) for w in weights_p)
    align = max(1, int(pad_align_to))
    replicate_weights = _should_replicate_fused_row_weights(first)
    with jax.named_scope(f"easydel/linear/FusedMultiProj/in{first.in_features}/out{out_features}"):
        parts = _fused_multi_column_dot(
            inputs_p, weights_p, precision, align, replicate_weights, eff_group_counts, eff_leaf_splits
        )
    if checkpoint_tag is not None:
        return tuple(checkpoint_name(part, name=checkpoint_tag) for part in parts)
    return parts


can_fuse_column_linears = can_fuse_parallel_linears
fused_column_projections_and_split = fused_parallel_projections_and_split
