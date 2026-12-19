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

"""Shared helpers for sequence-packed model inputs, masks, and SP causal conv1d."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
from ejkernel.types import MaskInfo
from jax import lax
from jax import numpy as jnp
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec
from jaxtyping import Array

from easydel.infra.sharding import pick_array_mesh, resolve_stage_mesh


def _sequence_axis_length(value: tp.Any) -> int | None:
    shape = getattr(value, "shape", None)
    if not shape:
        return None
    return int(shape[1] if len(shape) >= 2 else shape[0])


def _target_sequence_length(kwargs: collections.abc.Mapping[str, tp.Any], segment_ids: tp.Any) -> int:
    for key in ("input_ids", "inputs_embeds"):
        if (length := _sequence_axis_length(kwargs.get(key))) is not None:
            return length
    if (attention_mask := kwargs.get("attention_mask")) is not None:
        attention_mask = jnp.asarray(attention_mask)
        return int(attention_mask.shape[-2] if attention_mask.ndim >= 3 else attention_mask.shape[-1])
    if (length := _sequence_axis_length(segment_ids)) is None:
        raise ValueError("`segment_ids` must have a sequence axis when folding sequence packing metadata.")
    return length


def _match_sequence_length(value: tp.Any, target_length: int, *, pad_value: int | bool) -> jnp.ndarray:
    array = jnp.asarray(value)
    seq_len = _sequence_axis_length(array)
    if seq_len is None or seq_len == target_length:
        return array
    axis = 1 if array.ndim >= 2 else 0
    array = lax.slice_in_dim(array, 0, min(seq_len, target_length), axis=axis)
    cur_len = int(array.shape[axis])
    if cur_len == target_length:
        return array
    pad_shape = (*array.shape[:axis], target_length - cur_len, *array.shape[axis + 1 :])
    return jnp.concatenate([array, jnp.full(pad_shape, pad_value, dtype=array.dtype)], axis=axis)


def _segment_match_mask(q_seg: Array, kv_seg: Array) -> Array:
    return (q_seg[:, :, None] >= 0) & (kv_seg[:, None, :] >= 0) & (q_seg[:, :, None] == kv_seg[:, None, :])


def _squeeze_head_segments(seg: Array) -> Array:
    return seg[:, 0, :] if seg.ndim == 3 else seg


def normalize_packed_segment_ids(segment_ids: tp.Any, target_length: int, *, pad_from_last: bool = True) -> jnp.ndarray:
    """Match packed segment ids to a model-internal sequence length."""
    segment_ids = jnp.asarray(segment_ids)[:, :target_length]
    seq_len = int(segment_ids.shape[1])
    if seq_len == target_length:
        return segment_ids
    if seq_len == 0:
        return jnp.full((segment_ids.shape[0], target_length), -1, dtype=segment_ids.dtype)
    pad_value = (
        segment_ids[:, -1:] if pad_from_last else jnp.full((segment_ids.shape[0], 1), -1, dtype=segment_ids.dtype)
    )
    return jnp.concatenate(
        [segment_ids, jnp.broadcast_to(pad_value, (segment_ids.shape[0], target_length - seq_len))], axis=1
    )


def packed_segment_ids_from_mask_info(mask_info: MaskInfo | None, target_length: int) -> jnp.ndarray | None:
    """Return normalized packed segment ids from ``MaskInfo`` when present."""
    if mask_info is None or (q_segment_ids := getattr(mask_info, "_q_segment_ids", None)) is None:
        return None
    return normalize_packed_segment_ids(
        _squeeze_head_segments(q_segment_ids), target_length, pad_from_last=False
    ).astype(jnp.int32)


def _depthwise_kernel(kernel: Array, channels: int) -> Array:
    kernel = jnp.asarray(kernel)
    if kernel.ndim == 3:
        kernel = kernel.squeeze(1).T
    if kernel.shape[0] != channels:
        raise ValueError(f"Depthwise kernel channels ({kernel.shape[0]}) must match inputs ({channels}).")
    return kernel


def _initial_window_segment(
    segment_ids: Array,
    *,
    has_initial_state: bool,
    initial_segment_id: Array | int | None,
) -> Array:
    batch_size, seq_len = segment_ids.shape
    if initial_segment_id is not None:
        return jnp.broadcast_to(jnp.asarray(initial_segment_id, dtype=segment_ids.dtype), (batch_size,))
    if has_initial_state and seq_len > 0:
        valid_tokens = segment_ids >= 0
        first_valid = jnp.argmax(valid_tokens, axis=1)
        first_segment = jnp.take_along_axis(segment_ids, first_valid[:, None], axis=1)[:, 0]
        return jnp.where(jnp.any(valid_tokens, axis=1), first_segment, -1).astype(segment_ids.dtype)
    return jnp.full((batch_size,), -1, dtype=segment_ids.dtype)


def _conv_compute_dtype(inputs: Array, kernel: Array, output_dtype: jnp.dtype | None) -> jnp.dtype:
    compute_dtype = jnp.promote_types(inputs.dtype, kernel.dtype)
    return jnp.promote_types(compute_dtype, output_dtype) if output_dtype is not None else compute_dtype


def _axis_is_explicit(mesh: tp.Any, axis_name: str) -> bool:
    axis_names = getattr(mesh, "axis_names", ())
    axis_types = getattr(mesh, "axis_types", None)
    return (
        axis_types is not None
        and axis_name in axis_names
        and axis_types[axis_names.index(axis_name)] == AxisType.Explicit
    )


def _array_shards_axis(array: Array | None, axis_dim: int, axis_name: str) -> bool:
    if array is None:
        return True
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        try:
            sharding = jax.typeof(array).sharding
        except Exception:
            return False
    spec = getattr(sharding, "spec", None)
    if spec is None or len(spec) <= axis_dim:
        return False
    entry = spec[axis_dim]
    return axis_name in entry if isinstance(entry, tuple) else entry == axis_name


def _spec_with_axis(ndim: int, axis_dim: int, axis_name: str) -> PartitionSpec:
    return PartitionSpec(*(axis_name if i == axis_dim else None for i in range(ndim)))


def resolve_sp_halo_context(
    array: Array,
    seq_len: int,
    halo_len: int,
    *,
    seq_dim: int = 1,
    sp_axis: str = "sp",
    extra_seq_arrays: tuple[Array | tuple[Array | None, int] | None, ...] = (),
) -> tuple[Mesh | AbstractMesh | None, str | None, int, bool]:
    """Resolve whether a 1-hop SP ``ppermute`` left-halo exchange applies to ``array``.

    Returns ``(mesh_for_shard_map, active_sp_axis, sp_size, already_manual)``.
    """
    if halo_len <= 0:
        return None, None, 1, False

    ambient = jax.sharding.get_abstract_mesh()
    if not ambient.empty:
        manual_axes = tuple(getattr(ambient, "manual_axes", ()))
        if sp_axis in manual_axes:
            sp_size = int(ambient.shape[sp_axis])
            if sp_size <= 1 or seq_len == 0:
                return None, None, 1, False
            if seq_len < halo_len:
                raise ValueError(
                    f"Manual sequence-parallel causal shift over axis {sp_axis!r} (size={sp_size}) "
                    f"requires local sequence length >= {halo_len} for 1-hop ppermute halo exchange, "
                    f"got local_len={seq_len}."
                )
            return None, sp_axis, sp_size, True
        if manual_axes:
            return None, None, 1, False

    if seq_len <= 1:
        return None, None, 1, False

    resolved_mesh = resolve_stage_mesh(pick_array_mesh(array), arr=array)
    if not ambient.empty:
        mesh_info: tp.Any = ambient
        mesh_for_shmap: Mesh | AbstractMesh | None = (
            resolved_mesh
            if isinstance(resolved_mesh, (Mesh, AbstractMesh))
            and getattr(resolved_mesh, "abstract_mesh", None) == ambient
            else None
        )
    else:
        if not isinstance(resolved_mesh, (Mesh, AbstractMesh)):
            return None, None, 1, False
        mesh_info = mesh_for_shmap = resolved_mesh

    mesh_axis_names = getattr(mesh_info, "axis_names", ())
    candidate_axis: str | None = sp_axis if sp_axis in mesh_axis_names else None
    if candidate_axis is None:
        sharding = getattr(array, "sharding", None)
        spec = getattr(sharding, "spec", None)
        if isinstance(sharding, NamedSharding) and spec is not None and len(spec) > seq_dim:
            seq_entry = spec[seq_dim]
            if isinstance(seq_entry, str) and seq_entry in mesh_axis_names:
                candidate_axis = seq_entry

    if candidate_axis is None or (sp_size := int(mesh_info.shape[candidate_axis])) <= 1:
        return None, None, 1, False

    if _axis_is_explicit(mesh_info, candidate_axis):
        if not _array_shards_axis(array, seq_dim, candidate_axis):
            return None, None, 1, False
        for item in extra_seq_arrays:
            if item is None:
                continue
            arr_item, dim_item = item if isinstance(item, tuple) else (item, seq_dim)
            if not _array_shards_axis(arr_item, dim_item, candidate_axis):
                return None, None, 1, False

    if seq_len % sp_size != 0 or (seq_len // sp_size) < halo_len:
        return None, None, 1, False
    return mesh_for_shmap, candidate_axis, sp_size, False


def exchange_sp_left_halo(
    local_x: Array,
    *,
    halo_len: int,
    sp_axis: str,
    sp_size: int,
    seq_dim: int = 1,
    fill_value: tp.Any = 0,
    rank0_halo: Array | None = None,
) -> Array:
    """Send each SP rank's trailing ``halo_len`` tokens along ``seq_dim`` to the next rank via ``ppermute``."""
    fwd_perm = tuple((i, (i + 1) % sp_size) for i in range(sp_size))
    local_len = int(local_x.shape[seq_dim])
    tail = lax.slice_in_dim(local_x, local_len - halo_len, local_len, axis=seq_dim)
    halo = lax.ppermute(tail, axis_name=sp_axis, perm=fwd_perm)
    if rank0_halo is not None:
        r0 = rank0_halo.astype(local_x.dtype)
    elif fill_value == 0 and not isinstance(fill_value, bool):
        r0 = jnp.zeros_like(halo)
    else:
        r0 = jnp.full_like(halo, fill_value)
    return jnp.where(lax.axis_index(sp_axis) == 0, r0, halo)


def _shift_tokens(values: Array, shift: int, fill_value: tp.Any, *, sp_axis: str = "sp") -> Array:
    """Length-preserving causal right-shift along axis 1 (with 1-hop SP ``ppermute`` when sharded)."""
    if shift == 0:
        return values
    seq_len = int(values.shape[1])
    if shift >= seq_len and not getattr(jax.sharding.get_abstract_mesh(), "manual_axes", ()):
        return jnp.full_like(values, fill_value)

    mesh, active_sp, sp_size, already_manual = resolve_sp_halo_context(
        values, seq_len, shift, seq_dim=1, sp_axis=sp_axis
    )
    if active_sp is not None:

        def _shift_body(local_v: Array) -> Array:
            halo = exchange_sp_left_halo(
                local_v, halo_len=shift, sp_axis=active_sp, sp_size=sp_size, seq_dim=1, fill_value=fill_value
            )
            return jnp.concatenate([halo, local_v[:, : int(local_v.shape[1]) - shift]], axis=1)

        if already_manual:
            return _shift_body(values)
        spec = _spec_with_axis(values.ndim, 1, active_sp)
        return jax.shard_map(
            _shift_body,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            axis_names=frozenset({active_sp}),
            check_vma=False,
        )(values)

    if shift >= seq_len:
        return jnp.full_like(values, fill_value)
    pad_width = [(0, 0)] * values.ndim
    pad_width[1] = (shift, 0)
    return jnp.pad(values[:, : seq_len - shift], pad_width, constant_values=fill_value)


def causal_depthwise_conv1d_sp(
    inputs: Array,
    weight: Array,
    *,
    seq_dim: int = 1,
    bias: Array | None = None,
    segment_ids: Array | None = None,
    prefix: Array | None = None,
    compute_dtype: jnp.dtype | None = None,
    accum_dtype: jnp.dtype | None = None,
    output_dtype: jnp.dtype | None = None,
    sp_axis: str = "sp",
) -> Array:
    """Run a length-preserving causal depthwise 1-D conv with optional SP halo exchange, packing, or prefix."""
    if seq_dim not in (1, 2):
        raise ValueError(f"causal_depthwise_conv1d_sp expects seq_dim in (1, 2), got {seq_dim}.")
    if prefix is not None and segment_ids is not None:
        raise ValueError(
            "causal_depthwise_conv1d_sp does not combine cached `prefix` and packed `segment_ids`; "
            "use segmented_depthwise_causal_conv1d(..., initial_state=...) instead."
        )
    w_kc = weight[:, 0, :] if weight.ndim == 3 else weight
    k = int(w_kc.shape[0])
    seq_len = int(inputs.shape[seq_dim])
    comp_dt = jnp.promote_types(inputs.dtype, w_kc.dtype) if compute_dtype is None else compute_dtype
    acc_dt = comp_dt if accum_dtype is None else accum_dtype
    out_dt = inputs.dtype if output_dtype is None else output_dtype

    def _bcast_w(vec: Array) -> Array:
        return vec[None, :, None] if seq_dim == 2 else vec

    def _expand_mask(mask_2d: Array) -> Array:
        return mask_2d[:, None, :] if seq_dim == 2 else mask_2d[:, :, None]

    def _conv_body(
        local_x: Array,
        w_local: Array,
        local_seg: Array | None,
        local_prefix: Array | None,
        *,
        sp_name: str | None,
        sp_sz: int,
    ) -> Array:
        local_len = int(local_x.shape[seq_dim])
        w_c = w_local.astype(comp_dt)
        acc = (local_x.astype(comp_dt) * _bcast_w(w_c[k - 1])).astype(acc_dt)
        if k <= 1:
            return acc

        if sp_name is not None:
            halo_x = exchange_sp_left_halo(
                local_x,
                halo_len=k - 1,
                sp_axis=sp_name,
                sp_size=sp_sz,
                seq_dim=seq_dim,
                fill_value=0,
                rank0_halo=local_prefix,
            )
            halo_seg = (
                exchange_sp_left_halo(
                    local_seg, halo_len=k - 1, sp_axis=sp_name, sp_size=sp_sz, seq_dim=1, fill_value=-2
                )
                if local_seg is not None
                else None
            )
            for lag in range(1, k):
                shifted = jnp.concatenate(
                    [
                        lax.slice_in_dim(halo_x, (k - 1) - lag, k - 1, axis=seq_dim),
                        lax.slice_in_dim(local_x, 0, local_len - lag, axis=seq_dim),
                    ],
                    axis=seq_dim,
                )
                tap = (shifted.astype(comp_dt) * _bcast_w(w_c[k - 1 - lag])).astype(acc_dt)
                if local_seg is not None and halo_seg is not None:
                    shifted_seg = jnp.concatenate([halo_seg[:, -lag:], local_seg[:, : local_len - lag]], axis=1)
                    tap = jnp.where(_expand_mask(shifted_seg == local_seg), tap, jnp.zeros((), dtype=acc_dt))
                acc = acc + tap
            return acc

        if local_prefix is not None:
            pref = local_prefix.astype(local_x.dtype)
            for lag in range(1, k):
                start = (k - 1) - lag
                if lag <= local_len:
                    shifted = jnp.concatenate(
                        [
                            lax.slice_in_dim(pref, start, k - 1, axis=seq_dim),
                            lax.slice_in_dim(local_x, 0, local_len - lag, axis=seq_dim),
                        ],
                        axis=seq_dim,
                    )
                else:
                    shifted = lax.slice_in_dim(pref, start, start + local_len, axis=seq_dim)
                acc = acc + (shifted.astype(comp_dt) * _bcast_w(w_c[k - 1 - lag])).astype(acc_dt)
            return acc

        pad_w = [(0, 0)] * local_x.ndim
        for lag in range(1, min(k, local_len)):
            pad_w[seq_dim] = (lag, 0)
            shifted = jnp.pad(lax.slice_in_dim(local_x, 0, local_len - lag, axis=seq_dim), pad_w)
            tap = (shifted.astype(comp_dt) * _bcast_w(w_c[k - 1 - lag])).astype(acc_dt)
            if local_seg is not None:
                same_seg = jnp.pad(
                    local_seg[:, : local_len - lag] == local_seg[:, lag:], ((0, 0), (lag, 0)), constant_values=False
                )
                tap = jnp.where(_expand_mask(same_seg), tap, jnp.zeros((), dtype=acc_dt))
            acc = acc + tap
        return acc

    seg_arg = (
        segment_ids[:, :seq_len] if (segment_ids is not None and int(segment_ids.shape[1]) != seq_len) else segment_ids
    )
    mesh, active_sp, sp_size, already_manual = resolve_sp_halo_context(
        inputs,
        seq_len,
        k - 1,
        seq_dim=seq_dim,
        sp_axis=sp_axis,
        extra_seq_arrays=((seg_arg, 1),) if seg_arg is not None else (),
    )
    if active_sp is None:
        acc = _conv_body(inputs, w_kc, seg_arg, prefix, sp_name=None, sp_sz=1)
    elif already_manual:
        acc = _conv_body(inputs, w_kc, seg_arg, prefix, sp_name=active_sp, sp_sz=sp_size)
    else:
        x_spec = _spec_with_axis(inputs.ndim, seq_dim, active_sp)
        dyn_args: list[Array] = [inputs, w_kc]
        in_specs: list[PartitionSpec] = [x_spec, PartitionSpec()]
        has_seg, has_prefix = seg_arg is not None, prefix is not None
        if has_seg:
            dyn_args.append(seg_arg)
            in_specs.append(PartitionSpec(None, active_sp))
        if has_prefix:
            dyn_args.append(prefix)
            in_specs.append(PartitionSpec())

        def _shmap_body(*args: Array) -> Array:
            idx = 2
            lseg = args[idx] if has_seg else None
            idx += int(has_seg)
            lpref = args[idx] if has_prefix else None
            return _conv_body(args[0], args[1], lseg, lpref, sp_name=active_sp, sp_sz=sp_size)

        acc = jax.shard_map(
            _shmap_body,
            mesh=mesh,
            in_specs=tuple(in_specs),
            out_specs=x_spec,
            axis_names=frozenset({active_sp}),
            check_vma=False,
        )(*dyn_args)

    out = acc.astype(comp_dt)
    if bias is not None:
        out = out + _bcast_w(jnp.asarray(bias, dtype=comp_dt))
    return out.astype(out_dt)


def segmented_depthwise_causal_conv1d(
    inputs: Array,
    kernel: Array,
    segment_ids: Array,
    *,
    bias: Array | None = None,
    initial_state: Array | None = None,
    initial_segment_id: Array | int | None = None,
    activation: tp.Callable[[Array], Array] | None = None,
    output_dtype: jnp.dtype | None = None,
    sp_axis: str = "sp",
) -> tuple[Array, Array]:
    """Closed-form parallel causal depthwise conv1d resetting its rolling window at packed segment boundaries.

    Returns ``(outputs [B, L, C], final_state [B, C, K])``.
    """
    batch_size, seq_len, channels = inputs.shape
    kernel = _depthwise_kernel(kernel, channels)
    kernel_size = int(kernel.shape[-1])
    segment_ids = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
    has_initial_state = initial_state is not None
    state_dtype = initial_state.dtype if has_initial_state else inputs.dtype
    compute_dtype = _conv_compute_dtype(inputs, kernel, output_dtype)
    zero_state = jnp.zeros((batch_size, channels, kernel_size), dtype=state_dtype)

    if seq_len == 0:
        return jnp.zeros((batch_size, 0, channels), dtype=output_dtype or compute_dtype), (
            initial_state if has_initial_state else zero_state
        )

    x_state = inputs.astype(state_dtype)
    taps = kernel.astype(compute_dtype)
    zero = jnp.zeros((), dtype=compute_dtype)
    accum_dtype = jnp.promote_types(compute_dtype, jnp.float32)

    mesh, active_sp, sp_size, already_manual = resolve_sp_halo_context(
        x_state, int(seq_len), kernel_size - 1, seq_dim=1, sp_axis=sp_axis, extra_seq_arrays=((segment_ids, 1),)
    )
    if active_sp is not None:

        def _seg_conv_sp_body(
            local_x: Array, local_seg: Array, local_taps: Array
        ) -> tuple[Array, Array, tuple[Array, ...]]:
            local_len = int(local_x.shape[1])
            halo_x = exchange_sp_left_halo(
                local_x, halo_len=kernel_size - 1, sp_axis=active_sp, sp_size=sp_size, seq_dim=1, fill_value=0
            )
            halo_seg = exchange_sp_left_halo(
                local_seg, halo_len=kernel_size - 1, sp_axis=active_sp, sp_size=sp_size, seq_dim=1, fill_value=-1
            )
            keep_local: list[Array] = [local_seg >= 0]
            for j in range(1, kernel_size):
                seg_j = jnp.concatenate([halo_seg[:, -j:], local_seg[:, : local_len - j]], axis=1)
                keep_local.append(keep_local[-1] & (seg_j >= 0) & (seg_j == local_seg))
            conv_local: Array | None = None
            for j in range(kernel_size - 1, -1, -1):
                shifted = (
                    local_x.astype(compute_dtype)
                    if j == 0
                    else jnp.concatenate([halo_x[:, -j:, :], local_x[:, : local_len - j, :]], axis=1).astype(
                        compute_dtype
                    )
                )
                tap = (jnp.where(keep_local[j][..., None], shifted, zero) * local_taps[:, kernel_size - 1 - j]).astype(
                    accum_dtype
                )
                conv_local = tap if conv_local is None else conv_local + tap
            return conv_local, keep_local[1], tuple(keep_local)

        if already_manual:
            conv, same_prev, keep_tuple = _seg_conv_sp_body(x_state, segment_ids, taps)
        else:
            conv, same_prev, keep_tuple = jax.shard_map(
                _seg_conv_sp_body,
                mesh=mesh,
                in_specs=(PartitionSpec(None, active_sp, None), PartitionSpec(None, active_sp), PartitionSpec()),
                out_specs=(
                    PartitionSpec(None, active_sp, None),
                    PartitionSpec(None, active_sp),
                    (PartitionSpec(None, active_sp),) * kernel_size,
                ),
                axis_names=frozenset({active_sp}),
                check_vma=False,
            )(x_state, segment_ids, taps)
        keep, valid = list(keep_tuple), keep_tuple[0]
    else:
        valid = segment_ids >= 0
        same_prev = (
            valid
            & _shift_tokens(valid, 1, False, sp_axis=sp_axis)
            & (segment_ids == _shift_tokens(segment_ids, 1, -1, sp_axis=sp_axis))
            if seq_len > 1
            else jnp.zeros_like(valid)
        )
        keep = [valid]
        for j in range(1, kernel_size):
            keep.append(keep[-1] & _shift_tokens(same_prev, j - 1, False, sp_axis=sp_axis))
        conv = None
        for j in range(kernel_size - 1, -1, -1):
            shifted = _shift_tokens(x_state, j, 0, sp_axis=sp_axis).astype(compute_dtype)
            tap = (jnp.where(keep[j][..., None], shifted, zero) * taps[:, kernel_size - 1 - j]).astype(accum_dtype)
            conv = tap if conv is None else conv + tap

    any_valid = jnp.any(valid, axis=1)
    if has_initial_state:
        initial_window = _initial_window_segment(
            segment_ids, has_initial_state=True, initial_segment_id=initial_segment_id
        )
        first_valid = jnp.argmax(valid, axis=1)
        first_segment = jnp.take_along_axis(segment_ids, first_valid[:, None], axis=1)[:, 0]
        continues_state = any_valid & (first_segment == initial_window)
        first_run = valid & (jnp.cumsum((valid & ~same_prev).astype(jnp.int32), axis=1) == 1)
        continued_run = first_run & continues_state[:, None]
        state_c = initial_state.astype(compute_dtype)
        for n in range(1, kernel_size):
            at_n = continued_run & keep[n - 1] & ~keep[n]
            carried = jnp.sum((taps[None, :, : kernel_size - n] * state_c[:, :, n:]).astype(accum_dtype), axis=-1)
            conv = conv + jnp.where(at_n[..., None], carried[:, None, :], jnp.zeros((), dtype=accum_dtype))

    conv = conv.astype(compute_dtype)
    if bias is not None:
        conv = conv + jnp.asarray(bias, dtype=conv.dtype)
    if activation is not None:
        conv = activation(conv)
    outputs = jnp.where(valid[..., None], conv, jnp.zeros_like(conv))
    if output_dtype is not None:
        outputs = outputs.astype(output_dtype)

    last_valid = (seq_len - 1) - jnp.argmax(valid[:, ::-1], axis=1)
    run_length = sum(jnp.take_along_axis(k, last_valid[:, None], axis=1)[:, 0].astype(jnp.int32) for k in keep)
    slots = []
    for i in range(kernel_size):
        back = kernel_size - 1 - i
        token = jnp.take_along_axis(x_state, jnp.maximum(last_valid - back, 0)[:, None, None], axis=1)[:, 0]
        slot = jnp.where((back < run_length)[:, None], token, jnp.zeros((), dtype=state_dtype))
        if has_initial_state:
            last_in_continued = jnp.take_along_axis(continued_run, last_valid[:, None], axis=1)[:, 0]
            carried_slot = jnp.take_along_axis(
                initial_state, jnp.minimum(i + run_length, kernel_size - 1)[:, None, None], axis=-1
            )[..., 0]
            slot = jnp.where((last_in_continued & (back >= run_length))[:, None], carried_slot, slot)
        slots.append(slot)
    final_state = jnp.where(
        any_valid[:, None, None], jnp.stack(slots, axis=-1), initial_state if has_initial_state else zero_state
    )
    return outputs, final_state


def _segmented_depthwise_causal_conv1d_scan(
    inputs: Array,
    kernel: Array,
    segment_ids: Array,
    *,
    bias: Array | None = None,
    initial_state: Array | None = None,
    initial_segment_id: Array | int | None = None,
    activation: tp.Callable[[Array], Array] | None = None,
    output_dtype: jnp.dtype | None = None,
) -> tuple[Array, Array]:
    """Token-serial ``lax.scan`` reference for :func:`segmented_depthwise_causal_conv1d`."""
    batch_size, seq_len, channels = inputs.shape
    kernel = _depthwise_kernel(kernel, channels)
    kernel_size = kernel.shape[-1]
    segment_ids = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
    has_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = jnp.zeros((batch_size, channels, kernel_size), dtype=inputs.dtype)
    last_segment = _initial_window_segment(
        segment_ids, has_initial_state=has_initial_state, initial_segment_id=initial_segment_id
    )
    bias_value = 0 if bias is None else jnp.asarray(bias)
    compute_dtype = _conv_compute_dtype(inputs, kernel, output_dtype)

    def _step(carry, step_inputs):
        state, prev_segment, seen_valid = carry
        token, segment = step_inputs
        valid = segment >= 0
        rolled = jnp.where((valid & (segment != prev_segment))[:, None, None], jnp.zeros_like(state), state)
        rolled = (
            jnp.roll(rolled, shift=-1, axis=-1)
            .at[:, :, -1]
            .set(jnp.where(valid[:, None], token, jnp.zeros_like(token)).astype(state.dtype))
        )
        state = jnp.where(valid[:, None, None], rolled, state)
        conv = jnp.sum(state.astype(compute_dtype) * kernel.astype(compute_dtype)[None, :, :], axis=-1)
        conv = conv + jnp.asarray(bias_value, dtype=conv.dtype)
        if activation is not None:
            conv = activation(conv)
        conv = jnp.where(valid[:, None], conv, jnp.zeros_like(conv))
        prev_segment = jnp.where(valid, segment, jnp.where(seen_valid, -1, prev_segment))
        return (state, prev_segment, seen_valid | valid), conv

    (final_state, _, _), outputs = jax.lax.scan(
        _step,
        (initial_state, last_segment, jnp.zeros((batch_size,), dtype=jnp.bool_)),
        (inputs.swapaxes(0, 1), segment_ids.swapaxes(0, 1)),
    )
    outputs = outputs.swapaxes(0, 1)
    return (outputs.astype(output_dtype) if output_dtype is not None else outputs), final_state


def token_attention_mask_from_mask_info(
    mask_info: MaskInfo | None, target_length: int | None = None
) -> jnp.ndarray | None:
    """Return a boolean token validity mask from ``MaskInfo`` without materializing pairwise attention."""
    if mask_info is None:
        return None
    if (q_segment_ids := getattr(mask_info, "_q_segment_ids", None)) is not None:
        mask = _squeeze_head_segments(q_segment_ids) >= 0
    else:
        attention_mask = getattr(mask_info, "_attention_mask", None)
        if attention_mask is None:
            return None
        if attention_mask.ndim == 2:
            mask = attention_mask.astype(jnp.bool_)
        elif attention_mask.ndim == 3:
            mask = jnp.any(attention_mask.astype(jnp.bool_), axis=-1)
        elif attention_mask.ndim == 4:
            mask = jnp.any(attention_mask.astype(jnp.bool_), axis=(1, 3))
        else:
            return None
    if target_length is not None:
        mask = _match_sequence_length(mask, target_length, pad_value=False)
    return mask.astype(jnp.bool_)


def pairwise_attention_mask_from_mask_info(
    mask_info: MaskInfo | None, q_length: int, kv_length: int
) -> jnp.ndarray | None:
    """Return a ``[batch, query, key]`` boolean mask from ``MaskInfo`` without invoking its materializing property."""
    if mask_info is None:
        return None

    pairwise = None
    if (explicit := getattr(mask_info, "_attention_mask", None)) is not None:
        explicit = _explicit_pairwise_mask(explicit, q_length, kv_length)
        if explicit.shape[1] != 1:
            raise ValueError("A head-dependent attention mask cannot be represented by a [batch, query, key] mask.")
        pairwise = explicit[:, 0]

    q_segment_ids = getattr(mask_info, "_q_segment_ids", None)
    kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None)
    if q_segment_ids is not None or kv_segment_ids is not None:
        q_seg = normalize_packed_segment_ids(
            _shared_segment_ids(kv_segment_ids if q_segment_ids is None else q_segment_ids),
            q_length,
            pad_from_last=False,
        )
        kv_seg = normalize_packed_segment_ids(
            _shared_segment_ids(q_segment_ids if kv_segment_ids is None else kv_segment_ids),
            kv_length,
            pad_from_last=False,
        )
        segments = _segment_match_mask(q_seg, kv_seg)
        pairwise = segments if pairwise is None else pairwise & segments
    return pairwise


def visible_interval_runs(pairwise: Array) -> tuple[Array, Array]:
    """Split keys into contiguous document runs that no query's visible interval crosses."""
    key_positions = jnp.arange(pairwise.shape[-1], dtype=jnp.int32)
    first_visible_key = jnp.argmax(pairwise, axis=-1)
    last_visible_key = jnp.max(jnp.where(pairwise, key_positions, -1), axis=-1)
    splits = key_positions[:-1]
    crosses = (first_visible_key[:, :, None] <= splits) & (last_visible_key[:, :, None] > splits)
    boundaries = jnp.pad(~jnp.any(crosses, axis=-2), ((0, 0), (1, 0)), constant_values=False)
    return jnp.cumsum(boundaries, axis=-1, dtype=jnp.int32), first_visible_key


def document_segment_ids(mask_info: MaskInfo, pairwise_mask: Array | None) -> tuple[Array, Array]:
    """Return ``(query_segment_ids, key_segment_ids)`` with ``-1`` for padding, recovering packed docs if needed."""
    query_segments, key_segments = mask_info.get_or_compute_segment_ids()
    query_segments, key_segments = _squeeze_head_segments(query_segments), _squeeze_head_segments(key_segments)
    if pairwise_mask is None:
        return query_segments, key_segments
    padding_labels = jnp.all(query_segments <= 0, axis=-1) & jnp.all(key_segments <= 0, axis=-1)
    runs, first_visible_key = visible_interval_runs(pairwise_mask)
    recovered_keys = jnp.where(jnp.any(pairwise_mask, axis=-2), runs, -1)
    recovered_queries = jnp.where(
        jnp.any(pairwise_mask, axis=-1), jnp.take_along_axis(recovered_keys, first_visible_key, axis=-1), -1
    )
    return (
        jnp.where(padding_labels[:, None], recovered_queries, query_segments),
        jnp.where(padding_labels[:, None], recovered_keys, key_segments),
    )


def _shared_segment_ids(segment_ids: tp.Any) -> jnp.ndarray:
    segment_ids = jnp.asarray(segment_ids)
    if segment_ids.ndim == 3 and segment_ids.shape[1] == 1:
        segment_ids = segment_ids[:, 0]
    if segment_ids.ndim != 2:
        raise ValueError("Packed segment IDs must have shape [batch, sequence] (or a singleton head axis).")
    return segment_ids


def _explicit_pairwise_mask(attention_mask: tp.Any, q_length: int, kv_length: int) -> jnp.ndarray:
    mask = jnp.asarray(attention_mask, dtype=jnp.bool_)
    if mask.ndim == 2:
        q_valid = _match_sequence_length(mask, q_length, pad_value=False)
        kv_valid = _match_sequence_length(mask, kv_length, pad_value=False)
        return q_valid[:, None, :, None] & kv_valid[:, None, None, :]
    if mask.ndim == 3:
        mask = mask[:, None]
    if mask.ndim != 4:
        raise ValueError("Attention masks must have two, three, or four dimensions.")
    mask = mask[:, :, :q_length, :kv_length]
    return jnp.pad(mask, ((0, 0), (0, 0), (0, q_length - mask.shape[-2]), (0, kv_length - mask.shape[-1])))


def fold_sequence_packing_segments(kwargs: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """Fold packed ``segment_ids`` into ``mask_info`` before model dispatch, forcing padded positions to ``-1``."""
    normalized = dict(kwargs)
    segment_ids = normalized.get("segment_ids", None)
    if segment_ids is None:
        return normalized

    target_length = _target_sequence_length(normalized, segment_ids)
    source_segments = _shared_segment_ids(segment_ids).astype(jnp.int32)
    mask_info = normalized.get("mask_info")
    attention_mask = normalized.get("attention_mask")
    if attention_mask is not None:
        attention_mask = jnp.asarray(attention_mask)
    explicit = getattr(mask_info, "_attention_mask", None)
    kv_length = target_length
    for mask in (explicit, attention_mask):
        if mask is not None and mask.ndim >= 3:
            kv_length = int(mask.shape[-1])
            break
    old_kv = getattr(mask_info, "_kv_segment_ids", None)
    if explicit is None and attention_mask is None and old_kv is not None:
        kv_length = int(old_kv.shape[-1])

    q_seg = _match_sequence_length(source_segments, target_length, pad_value=-1)
    kv_seg = _match_sequence_length(source_segments, kv_length, pad_value=-1)

    old_q = getattr(mask_info, "_q_segment_ids", None)
    if old_q is not None or old_kv is not None:
        q_old = _match_sequence_length(
            _shared_segment_ids(old_kv if old_q is None else old_q), target_length, pad_value=-1
        )
        kv_old = _match_sequence_length(
            _shared_segment_ids(old_q if old_kv is None else old_kv), kv_length, pad_value=-1
        )
        batch_shape = jnp.broadcast_shapes(q_seg.shape[:1], kv_seg.shape[:1], q_old.shape[:1], kv_old.shape[:1])
        q_seg = jnp.broadcast_to(q_seg, (*batch_shape, target_length))
        kv_seg = jnp.broadcast_to(kv_seg, (*batch_shape, kv_length))
        q_old = jnp.broadcast_to(q_old, (*batch_shape, target_length))
        kv_old = jnp.broadcast_to(kv_old, (*batch_shape, kv_length))
        # Assign a unique segment ID to each (supplied, existing) pair via lexsort without O(L^2) allocation.
        supplied = jnp.concatenate([q_seg, kv_seg], axis=1)
        existing = jnp.concatenate([q_old, kv_old], axis=1)
        order = jnp.lexsort((existing, supplied), axis=-1)
        sorted_new = jnp.take_along_axis(supplied, order, axis=1)
        sorted_old = jnp.take_along_axis(existing, order, axis=1)
        changes = (sorted_new[:, 1:] != sorted_new[:, :-1]) | (sorted_old[:, 1:] != sorted_old[:, :-1])
        labels = jnp.cumsum(
            jnp.concatenate([jnp.zeros_like(sorted_new[:, :1]), changes.astype(jnp.int32)], axis=1),
            axis=1,
            dtype=jnp.int32,
        )
        merged = jnp.take_along_axis(labels, jnp.argsort(order, axis=1), axis=1)
        q_seg = jnp.where((q_seg >= 0) & (q_old >= 0), merged[:, :target_length], -1)
        kv_seg = jnp.where((kv_seg >= 0) & (kv_old >= 0), merged[:, target_length:], -1)

    pairwise = None
    for mask in (explicit, attention_mask):
        if mask is None:
            continue
        if mask.ndim == 2:
            q_valid = _match_sequence_length(mask, target_length, pad_value=False).astype(jnp.bool_)
            kv_valid = _match_sequence_length(mask, kv_length, pad_value=False).astype(jnp.bool_)
            if mask is explicit:
                pairwise = _explicit_pairwise_mask(mask, target_length, kv_length)
        else:
            current = _explicit_pairwise_mask(mask, target_length, kv_length)
            q_valid, kv_valid = jnp.any(current, axis=(1, 3)), jnp.any(current, axis=(1, 2))
            pairwise = current if pairwise is None else pairwise & current
        q_seg = jnp.where(q_valid, q_seg, -1)
        kv_seg = jnp.where(kv_valid, kv_seg, -1)

    if pairwise is not None:
        pairwise = pairwise & _segment_match_mask(q_seg, kv_seg)[:, None]
    if mask_info is None:
        mask_info = MaskInfo.from_segments(q_segment_ids=q_seg, kv_segment_ids=kv_seg)
    normalized["mask_info"] = mask_info.replace(q_segment_ids=q_seg, kv_segment_ids=kv_seg, attention_mask=pairwise)
    normalized.pop("segment_ids", None)
    return normalized
