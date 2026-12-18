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

"""Collators for precomputed embeds-only VLM data packs (dynamic, bucket-static, and packed)."""

from __future__ import annotations

import typing as tp

import numpy as np

from .mixture import ASSISTANT_ONLY_FIELD, ASSISTANT_ONLY_TOKEN_FIELD, DATASET_ID_FIELD, DATASET_ID_TOKEN_FIELD

PositionIdFn = tp.Callable[..., tuple[tp.Any, tp.Any]]


def _resolve_embed_dtype(embed_dtype: tp.Any) -> np.dtype:
    return np.dtype(embed_dtype)


def _scalar_sideband(value: tp.Any, field: str) -> tp.Any:
    if isinstance(value, (list, tuple, str, bytes, dict)):
        raise TypeError(f"{field} must be a scalar, got {type(value).__name__}: {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise TypeError(f"{field} must be a scalar, got array shape {value.shape}")
        value = value.item()
    return value


def _assistant_only_value(value: tp.Any) -> int:
    value = _scalar_sideband(value, ASSISTANT_ONLY_FIELD)
    if isinstance(value, (bool, np.bool_)):
        return 1 if value else 0
    if isinstance(value, (int, np.integer)) and int(value) in (-1, 0, 1):
        return int(value)
    raise TypeError(f"{ASSISTANT_ONLY_FIELD} must be a bool or -1/0/1, got {value!r}")


def _dataset_id_value(value: tp.Any) -> int:
    value = _scalar_sideband(value, DATASET_ID_FIELD)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{DATASET_ID_FIELD} must be a scalar int, got {value!r}")
    return int(value)


def _as_list(value: tp.Any) -> list[tp.Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def _infer_row_embed_dim(row: dict, embed_dim: int | None = None) -> int:
    if embed_dim is not None:
        return int(embed_dim)
    row_dim = row.get("embed_dim")
    if row_dim is not None:
        return int(row_dim)
    embed_n_tok = [int(v) for v in _as_list(row.get("embed_n_tok"))]
    blobs = _as_list(row.get("image_embeds"))
    for n_tok, blob in zip(embed_n_tok, blobs, strict=False):
        if n_tok <= 0:
            continue
        denom = n_tok * 2
        if len(blob) % denom != 0:
            raise ValueError(f"cannot infer embed_dim: blob has {len(blob)} bytes for {n_tok} bf16 rows")
        return len(blob) // denom
    raise ValueError("embed_dim is required for an all-text batch/row with no image embedding blobs")


def _infer_batch_embed_dim(rows: list[dict], embeds_list: list[np.ndarray], embed_dim: int | None = None) -> int:
    dims: set[int] = set()
    if embed_dim is not None:
        dims.add(int(embed_dim))
    for row in rows:
        row_dim = row.get("embed_dim")
        if row_dim is not None:
            dims.add(int(row_dim))
        counts = [int(v) for v in _as_list(row.get("embed_n_tok"))]
        blobs = _as_list(row.get("image_embeds"))
        if len(counts) != len(blobs):
            raise ValueError(f"embed_n_tok/image_embeds length mismatch: {len(counts)} != {len(blobs)}")
        for count, blob in zip(counts, blobs, strict=True):
            if count < 0:
                raise ValueError("embed_n_tok must be nonnegative")
            if count == 0:
                if len(blob):
                    raise ValueError("nonempty image embedding blob has zero embed_n_tok")
                continue
            denom = count * 2
            if len(blob) % denom:
                raise ValueError(f"cannot infer embed_dim: blob has {len(blob)} bytes for {count} bf16 rows")
            dims.add(len(blob) // denom)
    for embeds in embeds_list:
        if embeds.ndim == 2 and embeds.shape[1] > 0:
            dims.add(int(embeds.shape[1]))
    if not dims:
        raise ValueError("embed_dim is required when every packed row is text-only")
    if len(dims) != 1:
        raise ValueError(f"mixed embed_dim values in one packed batch: {sorted(dims)}")
    dimension = dims.pop()
    if dimension <= 0:
        raise ValueError("embed_dim must be positive")
    return dimension


def _decode_row_embeds(
    row: dict,
    embed_dim: int | None = None,
    embed_dtype: tp.Any = np.float32,
    *,
    image_token_id: int | None = None,
) -> np.ndarray:
    import ml_dtypes

    resolved_dtype = _resolve_embed_dtype(embed_dtype)
    ed = _infer_row_embed_dim(row, embed_dim)
    ent = [int(v) for v in _as_list(row.get("embed_n_tok"))]
    blobs = _as_list(row.get("image_embeds"))
    if len(ent) != len(blobs):
        raise ValueError(f"embed_n_tok/image_embeds length mismatch: {len(ent)} != {len(blobs)}")
    if image_token_id is not None:
        placeholders = int(np.count_nonzero(np.asarray(row["input_ids"]) == image_token_id))
        if placeholders != sum(ent):
            raise ValueError(
                f"per-row placeholder/embed mismatch: {placeholders} image-placeholder tokens "
                f"but {sum(ent)} decoded embed rows"
            )
    mats = [
        np.frombuffer(b, dtype=ml_dtypes.bfloat16).reshape(ent[i], ed).astype(resolved_dtype, copy=False)
        for i, b in enumerate(blobs)
    ]
    return np.concatenate(mats, axis=0) if mats else np.zeros((0, ed), dtype=resolved_dtype)


def _collate_unpacked_embeds(
    rows: list[dict],
    pad_id: int,
    target_len: int,
    max_embed_rows: int,
    *,
    image_token_id: int,
    embed_dim: int | None = None,
    embed_dtype: tp.Any = np.float32,
    enforce_seq_len: bool = False,
    cap_label: str = "max_total",
) -> dict:
    assert pad_id != image_token_id, "pad_id must not collide with the image placeholder id"
    resolved_dtype = _resolve_embed_dtype(embed_dtype)
    resolved_embed_dim = _infer_batch_embed_dim(rows, [], embed_dim)
    bsz = len(rows)

    input_ids = np.full((bsz, target_len), pad_id, dtype=np.int32)
    attention_mask = np.zeros((bsz, target_len), dtype=np.int32)
    labels = np.full((bsz, target_len), -100, dtype=np.int32)
    embeds_list, grids = [], []
    image_embed_positions = np.zeros((max_embed_rows, 2), dtype=np.int32)
    image_embed_mask = np.zeros((max_embed_rows,), dtype=np.int32)
    embed_cursor = 0

    for bi, r in enumerate(rows):
        ids = np.asarray(r["input_ids"], dtype=np.int32)
        length = ids.shape[0]
        if enforce_seq_len:
            assert length <= target_len, (
                f"overflow guard: row seq_len {length} exceeds bucket static window {target_len} -- "
                "raise the bucket ceiling, route to a larger bucket, or truncate TEXT before collation"
            )
        input_ids[bi, :length] = ids
        attention_mask[bi, :length] = np.asarray(r["attention_mask"], dtype=np.int32)
        labels[bi, :length] = np.asarray(r["labels"], dtype=np.int32)
        embeds_list.append(_decode_row_embeds(r, resolved_embed_dim, resolved_dtype, image_token_id=image_token_id))
        grids.append(np.asarray(r["image_grid_thw"], dtype=np.int32).reshape(-1, 3))
        place_positions = np.flatnonzero(ids == image_token_id).astype(np.int32, copy=False)
        n_place = place_positions.shape[0]
        image_embed_positions[embed_cursor : embed_cursor + n_place, 0] = bi
        image_embed_positions[embed_cursor : embed_cursor + n_place, 1] = place_positions
        image_embed_mask[embed_cursor : embed_cursor + n_place] = 1
        embed_cursor += n_place

    resolved_embed_dim = _infer_batch_embed_dim(rows, embeds_list, embed_dim)
    all_embeds = (
        np.concatenate(embeds_list, axis=0) if embeds_list else np.zeros((0, resolved_embed_dim), resolved_dtype)
    )
    n_real = all_embeds.shape[0]
    assert embed_cursor == n_real, (
        f"placeholder/embed mismatch: {embed_cursor} image-placeholder tokens but {n_real} decoded embed rows"
    )
    assert n_real <= max_embed_rows, f"decoded embed rows {n_real} exceed {cap_label} {max_embed_rows}"
    padded = np.zeros((max_embed_rows, resolved_embed_dim), dtype=resolved_dtype)
    padded[:n_real] = all_embeds
    grid_thw = np.concatenate(grids, axis=0) if grids else np.zeros((0, 3), np.int32)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "image_embeds": padded,
        "image_embed_positions": image_embed_positions,
        "image_embed_mask": image_embed_mask,
        "image_grid_thw": grid_thw,
        "n_real_embeds": n_real,
    }


def collate_embeds_pack(
    rows: list[dict],
    pad_id: int,
    max_total: int,
    *,
    image_token_id: int,
    embed_dim: int | None = None,
    embed_dtype: tp.Any = np.float32,
) -> dict:
    """Collate embeds-pack rows padded to the per-batch max length with a static ``max_total`` embed buffer."""
    max_len = max(len(r["input_ids"]) for r in rows)
    return _collate_unpacked_embeds(
        rows,
        pad_id,
        max_len,
        max_total,
        image_token_id=image_token_id,
        embed_dim=embed_dim,
        embed_dtype=embed_dtype,
        enforce_seq_len=False,
        cap_label="max_total",
    )


def collate_bucket_static(
    rows: list[dict],
    pad_id: int,
    seq_len: int,
    max_embed_rows: int,
    *,
    image_token_id: int,
    embed_dim: int | None = None,
    embed_dtype: tp.Any = np.float32,
) -> dict:
    """Collate embeds-pack rows to static ``(batch, seq_len)`` and ``max_embed_rows`` shapes."""
    for key in ("source", "area_bucket", "slen_band"):
        vals = {r[key] for r in rows if key in r}
        assert len(vals) <= 1, (
            f"heterogeneous batch: static-S collation requires one source x area_bucket x slen_band "
            f"partition per batch, got mixed {key} {sorted(vals)} -- configure one loader per "
            "partition dir (no spanning glob / no cross-partition shuffle)"
        )
    band_vals = {int(r["slen_band"]) for r in rows if "slen_band" in r}
    if band_vals:
        (band_edge,) = band_vals
        assert band_edge == seq_len, (
            f"static-S mismatch: collator seq_len {seq_len} != partition slen_band edge {band_edge} -- "
            "the bucketed window must equal the band's upper edge"
        )
    return _collate_unpacked_embeds(
        rows,
        pad_id,
        seq_len,
        max_embed_rows,
        image_token_id=image_token_id,
        embed_dim=embed_dim,
        embed_dtype=embed_dtype,
        enforce_seq_len=True,
        cap_label="max_embed_rows",
    )


def collate_packed_embeds(
    packs: list[list[dict]],
    pad_id: int,
    seq_len: int,
    max_embed_rows: int,
    n_windows: int,
    *,
    image_token_id: int,
    embed_dim: int | None = None,
    embed_dtype: tp.Any = np.float32,
    position_id_fn: PositionIdFn | None = None,
    rows_per_window: int | None = None,
) -> dict:
    """Materialize per-window packed row lists into a static ``(n_windows, seq_len)`` VLM batch."""
    assert pad_id != image_token_id, "pad_id must not collide with the image placeholder id"
    resolved_dtype = _resolve_embed_dtype(embed_dtype)

    blocked = rows_per_window is not None
    if blocked:
        if isinstance(rows_per_window, bool) or not isinstance(rows_per_window, (int, np.integer)):
            raise ValueError(f"rows_per_window must be an int or None, got {rows_per_window!r}")
        rows_per_window = int(rows_per_window)
        if rows_per_window < 1:
            raise ValueError(f"rows_per_window must be >= 1, got {rows_per_window}")
        if max_embed_rows != n_windows * rows_per_window:
            raise ValueError(
                f"window-blocked layout requires max_embed_rows == n_windows * rows_per_window "
                f"({n_windows} * {rows_per_window} = {n_windows * rows_per_window}), got {max_embed_rows}; "
                "a consumer deriving K from the buffer would otherwise silently re-block the batch."
            )
        if rows_per_window > seq_len:
            raise ValueError(
                f"rows_per_window={rows_per_window} exceeds seq_len={seq_len}. A window holds {seq_len} token "
                f"positions, so it can carry at most {seq_len} image placeholders; the extra rows are unreachable "
                "padding in every batch. Use max(placeholders per window) for a dense buffer; K == seq_len is the "
                "upper bound."
            )

    flat_rows = [r for pack in packs for r in pack]
    resolved_embed_dim = _infer_batch_embed_dim(flat_rows, [], embed_dim)
    for key in ("source", "area_bucket"):
        vals = {r[key] for r in flat_rows if key in r}
        assert len(vals) <= 1, (
            f"heterogeneous batch: packing requires one source x area_bucket partition per batch, "
            f"got mixed {key} {sorted(vals)} -- configure one loader per source/area_bucket dir"
        )
    assert len(packs) <= n_windows, (
        f"window overflow: {len(packs)} windows handed in but n_windows={n_windows} -- the packer "
        "opens exactly n_windows bins per emit and carries overflow forward (it never drops rows)"
    )

    input_ids = np.full((n_windows, seq_len), pad_id, dtype=np.int32)
    attention_mask = np.zeros((n_windows, seq_len), dtype=np.int32)
    labels = np.full((n_windows, seq_len), -100, dtype=np.int32)
    segment_ids = np.full((n_windows, seq_len), -1, dtype=np.int32)
    assistant_only_mask = np.full((n_windows, seq_len), -1, dtype=np.int32)
    dataset_ids = np.full((n_windows, seq_len), -1, dtype=np.int32)
    position_ids = np.zeros((3, n_windows, seq_len), dtype=np.int32)

    embeds_list, grids = [], []
    image_embed_positions = np.zeros((max_embed_rows, 2), dtype=np.int32)
    image_embed_mask = np.zeros((max_embed_rows,), dtype=np.int32)
    embed_cursor = 0
    window_embed_counts = [0] * n_windows

    for wi, pack in enumerate(packs):
        offset = 0
        window_cursor = 0
        for seg_idx, r in enumerate(pack):
            ids = np.asarray(r["input_ids"], dtype=np.int32)
            length = ids.shape[0]
            assert offset + length <= seq_len, (
                f"window capacity exceeded: window {wi} fills to {offset + length} tokens > seq_len "
                f"{seq_len} -- the packer must never overfill a bin (hand-built packs?)"
            )
            window_slice = slice(offset, offset + length)
            input_ids[wi, window_slice] = ids
            attention_mask[wi, window_slice] = np.asarray(r["attention_mask"], dtype=np.int32)
            labels[wi, window_slice] = np.asarray(r["labels"], dtype=np.int32)
            segment_ids[wi, window_slice] = seg_idx
            if r.get(ASSISTANT_ONLY_FIELD) is not None:
                assistant_only_mask[wi, window_slice] = _assistant_only_value(r[ASSISTANT_ONLY_FIELD])
            if r.get(DATASET_ID_FIELD) is not None:
                dataset_ids[wi, window_slice] = max(_dataset_id_value(r[DATASET_ID_FIELD]), -1)

            grid = np.asarray(r["image_grid_thw"], dtype=np.int32).reshape(-1, 3)
            if bool(np.any(ids == image_token_id)):
                if position_id_fn is None:
                    raise ValueError("position_id_fn is required for packed rows containing image placeholders")
                position_kwargs = {
                    "input_ids": ids.reshape(1, -1),
                    "mm_token_type_ids": (ids == image_token_id).astype(np.int32).reshape(1, -1),
                    "image_grid_thw": grid if grid.shape[0] else None,
                    "attention_mask": None,
                }
                try:
                    example_positions, _ = position_id_fn(**position_kwargs, return_jax_arrays=False)
                except TypeError as exc:
                    if "return_jax_arrays" not in str(exc):
                        raise
                    example_positions, _ = position_id_fn(**position_kwargs)
            else:
                example_positions = np.arange(length, dtype=np.int32).reshape(1, 1, -1).repeat(3, axis=0)
            position_ids[:, wi, window_slice] = np.asarray(example_positions)[:, 0, :]

            decoded = _decode_row_embeds(r, resolved_embed_dim, resolved_dtype, image_token_id=image_token_id)
            embeds_list.append(decoded)
            grids.append(grid)
            place_positions = np.flatnonzero(ids == image_token_id).astype(np.int32, copy=False)
            n_place = place_positions.shape[0]
            if blocked:
                if int(decoded.shape[0]) != int(n_place):
                    raise ValueError(
                        f"window {wi} segment {seg_idx}: {n_place} image placeholders but {decoded.shape[0]} "
                        "decoded embed rows; the window-blocked layout would mis-attach every later block."
                    )
                if window_cursor + n_place > rows_per_window:
                    raise ValueError(
                        f"window {wi} carries {window_cursor + n_place} embed rows > rows_per_window "
                        f"{rows_per_window}; an overflow would gather into the NEXT window's block."
                    )
                dest = wi * rows_per_window + window_cursor
            else:
                dest = embed_cursor
            image_embed_positions[dest : dest + n_place, 0] = wi
            image_embed_positions[dest : dest + n_place, 1] = offset + place_positions
            image_embed_mask[dest : dest + n_place] = 1
            window_cursor += n_place
            window_embed_counts[wi] += int(decoded.shape[0])
            embed_cursor += n_place
            offset += length

    resolved_embed_dim = _infer_batch_embed_dim(flat_rows, embeds_list, embed_dim)
    all_embeds = (
        np.concatenate(embeds_list, axis=0) if embeds_list else np.zeros((0, resolved_embed_dim), resolved_dtype)
    )
    n_real = all_embeds.shape[0]
    n_place = int((input_ids == image_token_id).sum())
    assert n_place == n_real, (
        f"placeholder/embed mismatch: {n_place} image-placeholder tokens but {n_real} decoded embed "
        "rows -- packing must preserve the per-example placeholder<->embed alignment"
    )
    assert embed_cursor == n_real, (
        f"placeholder/embed metadata mismatch: {embed_cursor} coordinate rows but {n_real} decoded embed rows"
    )
    assert n_real <= max_embed_rows, f"decoded embed rows {n_real} exceed max_embed_rows {max_embed_rows}"
    padded = np.zeros((max_embed_rows, resolved_embed_dim), dtype=resolved_dtype)
    if blocked:
        cursor = 0
        for wi, count in enumerate(window_embed_counts):
            if count:
                base = wi * rows_per_window
                padded[base : base + count] = all_embeds[cursor : cursor + count]
                cursor += count
        assert cursor == n_real, f"blocked scatter consumed {cursor} of {n_real} embed rows"
    else:
        padded[:n_real] = all_embeds
    grid_thw = np.concatenate(grids, axis=0) if grids else np.zeros((0, 3), np.int32)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "segment_ids": segment_ids,
        ASSISTANT_ONLY_TOKEN_FIELD: assistant_only_mask,
        DATASET_ID_TOKEN_FIELD: dataset_ids,
        "position_ids": position_ids,
        "image_embeds": padded,
        "image_embed_positions": image_embed_positions,
        "image_embed_mask": image_embed_mask,
        "image_grid_thw": grid_thw,
        "n_real_embeds": n_real,
    }
