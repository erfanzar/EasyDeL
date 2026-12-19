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

"""Torch-side helpers for TP-interleaved packing of fused checkpoint tensors."""

from __future__ import annotations

import typing as tp

from ._runtime import normalize_segment_sizes


def _resolve_valid_dim(tensor: tp.Any, segment_sizes: tuple[int, ...], tp_size: int, dim: int) -> int | None:
    if tp_size <= 1 or not segment_sizes or any(size <= 0 or size % tp_size != 0 for size in segment_sizes):
        return None
    if dim < 0:
        dim += tensor.ndim
    if dim < 0 or dim >= tensor.ndim or int(tensor.shape[dim]) != sum(segment_sizes):
        return None
    return dim


def torch_interleave_segments_for_tp(
    torch: tp.Any,
    segments: tp.Sequence[tp.Any],
    *,
    tp_size: int,
    dim: int = 0,
) -> tp.Any:
    """Pack separate torch tensors into rank-major TP-interleaved order along ``dim``."""
    segments = tuple(segments)
    if tp_size <= 1 or not segments or any(int(seg.shape[dim]) % tp_size != 0 for seg in segments):
        return torch.cat(segments, dim=dim)
    chunks_by_segment = [segment.chunk(tp_size, dim=dim) for segment in segments]
    chunks = [seg_chunks[rank_idx] for rank_idx in range(tp_size) for seg_chunks in chunks_by_segment]
    return torch.cat(chunks, dim=dim).contiguous()


def torch_deinterleave_segments_for_tp(
    torch: tp.Any,
    tensor: tp.Any,
    segment_sizes: tp.Sequence[int],
    *,
    tp_size: int,
    dim: int = 0,
) -> tuple[tp.Any, ...]:
    """Split a TP-interleaved torch tensor back into contiguous per-segment tensors."""
    sizes = normalize_segment_sizes(segment_sizes)
    resolved_dim = _resolve_valid_dim(tensor, sizes, tp_size, dim)
    if resolved_dim is None:
        return tuple(torch.split(tensor, sizes, dim=dim))
    local_sizes = tuple(size // tp_size for size in sizes)
    shape = tuple(tensor.shape)
    packed = tensor.reshape(*shape[:resolved_dim], tp_size, sum(local_sizes), *shape[resolved_dim + 1 :])
    local_parts = torch.split(packed, local_sizes, dim=resolved_dim + 1)
    return tuple(
        part.reshape(*shape[:resolved_dim], size, *shape[resolved_dim + 1 :]).contiguous()
        for part, size in zip(local_parts, sizes, strict=True)
    )


def torch_interleave_axis_segments_for_tp(
    torch: tp.Any,
    tensor: tp.Any,
    segment_sizes: tp.Sequence[int],
    *,
    tp_size: int,
    dim: int,
) -> tp.Any:
    """Re-interleave contiguous segments inside a single torch tensor for TP."""
    sizes = normalize_segment_sizes(segment_sizes)
    resolved_dim = _resolve_valid_dim(tensor, sizes, tp_size, dim)
    if resolved_dim is None:
        return tensor
    parts = torch.split(tensor, sizes, dim=resolved_dim)
    chunks = [
        part.narrow(resolved_dim, rank_idx * (size // tp_size), size // tp_size)
        for rank_idx in range(tp_size)
        for part, size in zip(parts, sizes, strict=True)
    ]
    return torch.cat(chunks, dim=resolved_dim).contiguous()


def torch_deinterleave_axis_segments_for_tp(
    torch: tp.Any,
    tensor: tp.Any,
    segment_sizes: tp.Sequence[int],
    *,
    tp_size: int,
    dim: int,
) -> tp.Any:
    """De-interleave a single torch tensor back into contiguous per-segment order."""
    return torch.cat(
        torch_deinterleave_segments_for_tp(torch, tensor, segment_sizes, tp_size=tp_size, dim=dim), dim=dim
    ).contiguous()
