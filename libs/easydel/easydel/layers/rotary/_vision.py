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

"""Shared learned-position interpolation and axial RoPE for packed vision grids."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal

import jax
import numpy as np
import spectrax as spx
from jax import Array
from jax import numpy as jnp

from ._compute_fns import apply_basic_rope, compute_basic_inv_frequencies
from ._utils import apply_rope_interleaved, apply_rope_split_half

VisionAxisFreqLayout = Literal["shared", "even_odd"]
VisionClsTokenPosition = Literal["first", "last"] | None

__all__ = (
    "AxialVisionRotaryEmbedding",
    "vision_grid_pos_embed_interpolate",
    "vision_grid_pos_embed_interpolation_indices_and_weights",
    "vision_grid_position_ids",
    "vision_grid_rotary_embeddings",
)


def _vision_grid_shapes(grid_thw: Iterable[Sequence[int]], spatial_merge_size: int) -> list[tuple[int, int, int]]:
    """Validate concrete ``(t, h, w)`` grid metadata before constructing position arrays."""
    if spatial_merge_size < 1:
        raise ValueError("spatial_merge_size must be positive")
    grids = [tuple(int(size) for size in grid) for grid in grid_thw]
    if not grids:
        raise ValueError("grid_thw must contain at least one vision grid")
    for grid in grids:
        if len(grid) != 3 or any(size < 1 for size in grid):
            raise ValueError("Each vision grid must contain positive (temporal, height, width) dimensions")
        _, height, width = grid
        if height % spatial_merge_size or width % spatial_merge_size:
            raise ValueError("Vision grid height and width must be divisible by spatial_merge_size")
    return grids


def _frame_hw_flat(height: int, width: int, merge: int, dtype) -> tuple[np.ndarray, np.ndarray]:
    """Return block-major flattened ``(h, w)`` patch indices for a single frame."""
    h_grid, w_grid = np.meshgrid(np.arange(height, dtype=dtype), np.arange(width, dtype=dtype), indexing="ij")
    if merge > 1:
        block_shape = (height // merge, merge, width // merge, merge)
        return (
            h_grid.reshape(block_shape).transpose(0, 2, 1, 3).reshape(-1),
            w_grid.reshape(block_shape).transpose(0, 2, 1, 3).reshape(-1),
        )
    return h_grid.reshape(-1), w_grid.reshape(-1)


def vision_grid_pos_embed_interpolate(
    pos_embed: Callable[[Array], Array],
    grid_thw: Iterable[Sequence[int]],
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> Array:
    """Bilinearly interpolate learned square-grid positions in spatial-merge order."""
    grids = _vision_grid_shapes(grid_thw, spatial_merge_size)
    if num_grid_per_side < 1:
        raise ValueError("num_grid_per_side must be positive")
    merge_size, side = spatial_merge_size, num_grid_per_side
    indices: list[list[Array]] = [[] for _ in range(4)]
    weights: list[list[Array]] = [[] for _ in range(4)]
    for _, height, width in grids:
        h_grid, w_grid = jnp.linspace(0, side - 1, height), jnp.linspace(0, side - 1, width)
        h_floor, w_floor = jnp.floor(h_grid).astype(jnp.int32), jnp.floor(w_grid).astype(jnp.int32)
        h_ceil, w_ceil = jnp.minimum(h_floor + 1, side - 1), jnp.minimum(w_floor + 1, side - 1)
        dh, dw = h_grid - h_floor, w_grid - w_floor
        corners = (
            (h_floor[:, None] * side + w_floor[None, :], (1 - dh)[:, None] * (1 - dw)[None, :]),
            (h_floor[:, None] * side + w_ceil[None, :], (1 - dh)[:, None] * dw[None, :]),
            (h_ceil[:, None] * side + w_floor[None, :], dh[:, None] * (1 - dw)[None, :]),
            (h_ceil[:, None] * side + w_ceil[None, :], dh[:, None] * dw[None, :]),
        )
        for corner, (idx, weight) in enumerate(corners):
            indices[corner].append(idx.reshape(-1))
            weights[corner].append(weight.reshape(-1))
    weighted = [
        pos_embed(jnp.concatenate(idx)) * jnp.concatenate(weight)[:, None]
        for idx, weight in zip(indices, weights, strict=True)
    ]
    interpolated = weighted[0] + weighted[1] + weighted[2] + weighted[3]
    positions = []
    offset = 0
    for temporal, height, width in grids:
        pos = interpolated[offset : offset + height * width]
        offset += height * width
        pos = pos.reshape(height // merge_size, merge_size, width // merge_size, merge_size, -1)
        pos = jnp.transpose(pos, (0, 2, 1, 3, 4)).reshape(height * width, -1)
        positions.append(jnp.tile(pos, (temporal, 1)))
    return jnp.concatenate(positions, axis=0)


def vision_grid_position_ids(
    grid_thw: Iterable[Sequence[int]] | np.ndarray,
    spatial_merge_size: int,
) -> np.ndarray:
    """Compute block-major 2-D ``(row, col)`` patch position ids for packed vision grids."""
    grids = _vision_grid_shapes(grid_thw, spatial_merge_size)
    merge = int(spatial_merge_size)
    pos_list = []
    for temporal, height, width in grids:
        h_flat, w_flat = _frame_hw_flat(height, width, merge, np.int64)
        pos_list.append(np.tile(np.stack([h_flat, w_flat], axis=-1), (temporal, 1)))
    return np.concatenate(pos_list, axis=0)


def vision_grid_rotary_embeddings(
    grid_thw: Iterable[Sequence[int]],
    max_grid_size: int,
    head_dim: int,
    spatial_merge_size: int,
    *,
    theta: float = 10000.0,
) -> Array:
    """Compute height/width RoPE angles in the packed spatial-merge token order."""
    grids = _vision_grid_shapes(grid_thw, spatial_merge_size)
    if head_dim < 2 or head_dim % 2:
        raise ValueError("head_dim must be a positive even per-axis rotary dimension")
    if max_grid_size < max(max(height, width) for _, height, width in grids):
        raise ValueError("max_grid_size must cover every vision grid's height and width")
    if theta <= 0:
        raise ValueError("theta must be positive")
    pos_ids = jnp.asarray(vision_grid_position_ids(grids, spatial_merge_size), dtype=jnp.int32)
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    freq_table = jnp.outer(jnp.arange(max_grid_size, dtype=jnp.float32), inv_freq)
    return freq_table[pos_ids].reshape(pos_ids.shape[0], -1)


def _bilinear_axis_taps_and_weights(
    index: np.ndarray,
    size: np.ndarray,
    side: int,
    *,
    align_corners: bool = False,
    padding_mode: Literal["border", "zeros"] = "border",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1-D bilinear interpolation indices and weights matching ``F.interpolate``/``F.grid_sample``."""
    if padding_mode not in ("border", "zeros"):
        raise ValueError(f"padding_mode must be 'border' or 'zeros', got {padding_mode!r}")
    work_dtype = np.float64 if padding_mode == "zeros" else np.float32
    idx, sz = index.astype(work_dtype), size.astype(work_dtype)
    src = idx * (side - 1) / np.maximum(sz - 1.0, 1.0) if align_corners else (idx + 0.5) * side / sz - 0.5
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int64)
    raw_taps = floor.astype(np.int64)[:, None] + offsets[None, :]
    taps = np.clip(raw_taps, 0, side - 1)
    weights = np.maximum(1.0 - np.abs(src[:, None] - floor[:, None] - offsets[None, :].astype(work_dtype)), 0.0)
    if padding_mode == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights.astype(np.float32)


def vision_grid_pos_embed_interpolation_indices_and_weights(
    grid_thw: Iterable[Sequence[int]] | np.ndarray,
    num_grid_per_side: int,
    *,
    spatial_merge_size: int = 2,
    align_corners: bool = False,
    padding_mode: Literal["border", "zeros"] = "border",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-tap bilinear lookup indices and weights for a square learned position grid."""
    if padding_mode not in ("border", "zeros"):
        raise ValueError(f"padding_mode must be 'border' or 'zeros', got {padding_mode!r}")
    grids = _vision_grid_shapes(grid_thw, spatial_merge_size)
    side = int(num_grid_per_side)
    if side < 1:
        raise ValueError("num_grid_per_side must be positive")
    merge = int(spatial_merge_size)
    grid_np = np.asarray(grids, dtype=np.int64)
    counts = grid_np[:, 0] * grid_np[:, 1] * grid_np[:, 2]
    heights, widths = np.repeat(grid_np[:, 1], counts), np.repeat(grid_np[:, 2], counts)
    starts = np.repeat(np.concatenate([np.zeros((1,), dtype=np.int64), np.cumsum(counts)[:-1]]), counts)

    within = (np.arange(int(counts.sum()), dtype=np.int64) - starts) % (heights * widths)
    blocks_w = widths // merge
    row = (within // (merge * merge * blocks_w)) * merge + (within // merge) % merge
    col = ((within // (merge * merge)) % blocks_w) * merge + within % merge

    h_taps, h_weights = _bilinear_axis_taps_and_weights(
        row, heights, side, align_corners=align_corners, padding_mode=padding_mode
    )
    w_taps, w_weights = _bilinear_axis_taps_and_weights(
        col, widths, side, align_corners=align_corners, padding_mode=padding_mode
    )
    return (
        (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4),
        (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4),
    )


_AXIS_NAME_TO_THW_INDEX: dict[str, int] = {"t": 0, "h": 1, "w": 2, "y": 1, "x": 2}


class AxialVisionRotaryEmbedding(spx.Module):
    """Unified 2-D / 3-D axial Rotary Position Embedding for vision encoders."""

    def __init__(
        self,
        dim: int,
        *,
        num_axes: int = 2,
        theta: float = 10000.0,
        max_position: int | None = None,
        axis_freq_layout: VisionAxisFreqLayout = "shared",
        interleave_axes: bool = False,
        is_neox_style: bool = True,
        axis_order: Sequence[str] | None = None,
        spatial_merge_size: int = 1,
        coord_offset: int = 0,
        cls_token: VisionClsTokenPosition = None,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        if num_axes not in (2, 3):
            raise ValueError(f"num_axes must be 2 or 3, got {num_axes}.")
        if theta <= 0:
            raise ValueError(f"theta must be positive, got {theta}.")
        if axis_freq_layout not in ("shared", "even_odd"):
            raise ValueError(f"axis_freq_layout must be 'shared' or 'even_odd', got {axis_freq_layout!r}.")
        if cls_token not in (None, "first", "last"):
            raise ValueError(f"cls_token must be None, 'first', or 'last', got {cls_token!r}.")
        if spatial_merge_size < 1:
            raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}.")

        resolved_order = (
            tuple(axis_order) if axis_order is not None else (("h", "w") if num_axes == 2 else ("t", "h", "w"))
        )
        if len(resolved_order) != num_axes or any(ax not in _AXIS_NAME_TO_THW_INDEX for ax in resolved_order):
            raise ValueError(f"Invalid axis_order={resolved_order!r} for num_axes={num_axes}.")

        rotary_dim_per_axis = 2 * (int(dim) // (2 * num_axes))
        if rotary_dim_per_axis <= 0:
            raise ValueError(f"dim must be at least {2 * num_axes} for {num_axes}-D axial RoPE, got {dim}.")
        if axis_freq_layout == "even_odd" and int(dim) % (2 * num_axes) != 0:
            raise ValueError(f"axis_freq_layout='even_odd' requires dim divisible by {2 * num_axes}, got {dim}.")

        self.dim = int(dim)
        self.num_axes = int(num_axes)
        self.theta = float(theta)
        self.max_position = None if max_position is None else int(max_position)
        self.axis_freq_layout: VisionAxisFreqLayout = axis_freq_layout
        self.interleave_axes = bool(interleave_axes)
        self.is_neox_style = bool(is_neox_style)
        self.axis_order = resolved_order
        self.spatial_merge_size = int(spatial_merge_size)
        self.coord_offset = int(coord_offset)
        self.cls_token: VisionClsTokenPosition = cls_token
        self.dtype = dtype
        self.rotary_dim_per_axis = rotary_dim_per_axis
        self.rotary_dim = rotary_dim_per_axis * num_axes
        self.frequencies: Array | None = None

        if self.max_position is not None and self.axis_freq_layout == "shared" and not self.interleave_axes:
            with jax.ensure_compile_time_eval():
                inv_freq = compute_basic_inv_frequencies(self.theta, self.rotary_dim_per_axis)
                angles = jnp.arange(self.max_position, dtype=jnp.float32)[:, None] * inv_freq[None, :]
                self.frequencies = jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=-1).astype(dtype)

    def axis_inv_frequencies(self) -> tuple[Array, ...]:
        """Return float32 inverse-frequency vectors, one ``[rotary_dim_per_axis // 2]`` per axis."""
        if self.axis_freq_layout == "even_odd":
            full = 1.0 / (self.theta ** (jnp.arange(0, self.dim, 2, dtype=jnp.float32) / self.dim))
            return tuple(full[a :: self.num_axes] for a in range(self.num_axes))
        return (compute_basic_inv_frequencies(self.theta, self.rotary_dim_per_axis),) * self.num_axes

    def _normalize_grids(self, grids: Iterable[Sequence[int]] | np.ndarray) -> list[tuple[int, int, int]]:
        raw = [tuple(int(v) for v in g) for g in grids]
        if not raw:
            raise ValueError("grids must contain at least one vision grid")
        thw = [(1, g[0], g[1]) if len(g) == 2 else g for g in raw]
        return _vision_grid_shapes(thw, self.spatial_merge_size)

    def grid_positions(self, grids: Iterable[Sequence[int]] | np.ndarray) -> tuple[Array, Array]:
        """Build integer axial coordinates and a valid-patch mask for one or more vision grids."""
        pieces: list[np.ndarray] = []
        valid_pieces: list[np.ndarray] = []
        for temporal, height, width in self._normalize_grids(grids):
            h_flat, w_flat = _frame_hw_flat(height, width, self.spatial_merge_size, np.int32)
            by_idx = (
                np.repeat(np.arange(temporal, dtype=np.int32), height * width),
                np.tile(h_flat, temporal),
                np.tile(w_flat, temporal),
            )
            coords = np.stack([by_idx[_AXIS_NAME_TO_THW_INDEX[ax]] for ax in self.axis_order], axis=-1)
            if self.coord_offset:
                coords = coords + self.coord_offset
            valid = np.ones((coords.shape[0],), dtype=np.bool_)
            if self.cls_token is not None:
                cls_coord = np.zeros((1, self.num_axes), dtype=np.int32)
                cls_valid = np.zeros((1,), dtype=np.bool_)
                pair_c = [cls_coord, coords] if self.cls_token == "first" else [coords, cls_coord]
                pair_v = [cls_valid, valid] if self.cls_token == "first" else [valid, cls_valid]
                coords, valid = np.concatenate(pair_c, axis=0), np.concatenate(pair_v, axis=0)
            pieces.append(coords)
            valid_pieces.append(valid)
        return (
            jnp.asarray(np.concatenate(pieces, axis=0), dtype=jnp.int32),
            jnp.asarray(np.concatenate(valid_pieces, axis=0), dtype=jnp.bool_),
        )

    def angles_from_positions(
        self,
        positions: Array,
        *,
        valid_mask: Array | None = None,
        double: bool = False,
    ) -> Array:
        """Compute float32 axial RoPE angles from explicit integer coordinates ``[..., num_axes]``."""
        inv_freqs = self.axis_inv_frequencies()
        pos_f32 = positions.astype(jnp.float32)
        per_axis = [pos_f32[..., a : a + 1] * inv_freqs[a] for a in range(self.num_axes)]
        if self.interleave_axes:
            angles = jnp.stack(per_axis, axis=-1).reshape(*positions.shape[:-1], -1)
        else:
            angles = jnp.concatenate(per_axis, axis=-1)
        if valid_mask is not None:
            angles = jnp.where(valid_mask[..., None], angles, 0.0)
        return jnp.concatenate([angles, angles], axis=-1) if double else angles

    def grid_angles(self, grids: Iterable[Sequence[int]] | np.ndarray, *, double: bool = False) -> Array:
        """Compute float32 axial RoPE angles for one or more concrete vision grids."""
        positions, valid_mask = self.grid_positions(grids)
        return self.angles_from_positions(
            positions, valid_mask=valid_mask if self.cls_token is not None else None, double=double
        )

    def grid_cos_sin(
        self,
        grids: Iterable[Sequence[int]] | np.ndarray,
        *,
        double: bool = True,
        dtype: jnp.dtype | None = None,
    ) -> tuple[Array, Array]:
        """Compute real ``(cos, sin)`` tables for one or more concrete vision grids."""
        angles = self.grid_angles(grids, double=double)
        out_dtype = self.dtype if dtype is None else dtype
        return jnp.cos(angles).astype(out_dtype), jnp.sin(angles).astype(out_dtype)

    def grid_complex(self, grids: Iterable[Sequence[int]] | np.ndarray) -> Array:
        """Compute complex64 exponentials ``exp(1j * angles)`` for one or more vision grids."""
        return jnp.exp(1j * self.grid_angles(grids, double=False)).astype(jnp.complex64)

    def apply_to_qk(
        self,
        query: Array,
        key: Array | None,
        positions: Array | None,
        *,
        valid_mask: Array | None = None,
    ) -> tuple[Array, Array | None]:
        """Apply axial RoPE directly to ``query`` and optional ``key`` tensors."""
        if positions is None:
            return query, key

        pos_i32 = jnp.clip(positions.astype(jnp.int32), min=0)
        ndim = int(pos_i32.shape[-1])
        per_axis_dim = 2 * (int(query.shape[-1]) // (2 * ndim))
        rotated_channels = per_axis_dim * ndim

        if (
            self.frequencies is not None
            and valid_mask is None
            and ndim == self.num_axes
            and per_axis_dim == self.rotary_dim_per_axis
            and not self.interleave_axes
        ):
            q_parts = jnp.split(query[..., :rotated_channels], ndim, axis=-1)
            k_parts = jnp.split(key[..., :rotated_channels], ndim, axis=-1) if key is not None else (None,) * ndim
            out_q, out_k = [], []
            for axis, (q_part, k_part) in enumerate(zip(q_parts, k_parts, strict=True)):
                q_ax, k_ax = apply_basic_rope(
                    query=q_part,
                    key=k_part,
                    positions=pos_i32[..., axis],
                    frequencies=self.frequencies,
                    rotary_dim=q_part.shape[-1],
                    is_neox_style=self.is_neox_style,
                    dtype=query.dtype,
                )
                out_q.append(q_ax)
                if k_ax is not None:
                    out_k.append(k_ax)
            return (
                jnp.concatenate([*out_q, query[..., rotated_channels:]], axis=-1),
                None if key is None else jnp.concatenate([*out_k, key[..., rotated_channels:]], axis=-1),
            )

        angles_half = self.angles_from_positions(pos_i32, valid_mask=valid_mask, double=False)
        cos_half, sin_half = jnp.cos(angles_half), jnp.sin(angles_half)
        if self.is_neox_style:
            if not self.interleave_axes:
                cos_parts = jnp.split(cos_half, self.num_axes, axis=-1)
                sin_parts = jnp.split(sin_half, self.num_axes, axis=-1)

                def _rotate_per_axis(x: Array) -> Array:
                    out_parts = [
                        apply_rope_split_half(
                            x_p,
                            jnp.concatenate([c_p, c_p], axis=-1),
                            jnp.concatenate([s_p, s_p], axis=-1),
                            unsqueeze_dim=-2,
                        )
                        for x_p, c_p, s_p in zip(
                            jnp.split(x[..., : self.rotary_dim], self.num_axes, axis=-1),
                            cos_parts,
                            sin_parts,
                            strict=True,
                        )
                    ]
                    if self.rotary_dim < x.shape[-1]:
                        out_parts.append(x[..., self.rotary_dim :])
                    return jnp.concatenate(out_parts, axis=-1)

                return _rotate_per_axis(query), None if key is None else _rotate_per_axis(key)

            cos, sin = jnp.concatenate([cos_half, cos_half], axis=-1), jnp.concatenate([sin_half, sin_half], axis=-1)
            return (
                apply_rope_split_half(query, cos, sin, unsqueeze_dim=-2),
                None if key is None else apply_rope_split_half(key, cos, sin, unsqueeze_dim=-2),
            )

        cos_b, sin_b = jnp.expand_dims(cos_half, axis=-2), jnp.expand_dims(sin_half, axis=-2)

        def _rotate_interleaved(x: Array) -> Array:
            x_f32 = x.astype(jnp.float32)
            rot = apply_rope_interleaved(x_f32[..., : self.rotary_dim], cos_b, sin_b)
            if self.rotary_dim < x.shape[-1]:
                rot = jnp.concatenate([rot, x_f32[..., self.rotary_dim :]], axis=-1)
            return rot.astype(x.dtype)

        return _rotate_interleaved(query), None if key is None else _rotate_interleaved(key)

    def forward(
        self,
        query: Array,
        key: Array | None,
        positions: Array | None,
        *,
        valid_mask: Array | None = None,
    ) -> tuple[Array, Array | None]:
        """Alias for :meth:`apply_to_qk`."""
        return self.apply_to_qk(query, key, positions, valid_mask=valid_mask)
