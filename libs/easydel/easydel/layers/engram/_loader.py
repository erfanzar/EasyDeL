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

"""Row-chunked loader of fp8 engram tables (``embed.weight`` + e8m0 ``embed.scale``) from safetensors."""

from __future__ import annotations

import json
import os
import re
import struct
import typing as tp
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ._layer import FP8_SCALE_BLOCK, engram_table_padded_rows

__all__ = [
    "ENGRAM_TABLE_KEY_RE",
    "EngramTensorRef",
    "engram_table_checkpoint_keys",
    "load_engram_tables",
    "read_engram_rows",
    "scan_engram_tensors",
]

ENGRAM_TABLE_KEY_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
_ALLOWED_DTYPES: dict[str, tuple[str, ...]] = {"weight": ("F8_E4M3", "U8"), "scale": ("F8_E8M0", "U8")}
_PAD_VALUE = {"weight": 0, "scale": 1}
_DEFAULT_BLOCK_ROWS = 1 << 20


def engram_table_checkpoint_keys(keys: Iterable[str]) -> dict[int, dict[str, str]]:
    """Find ``layers.<id>.engram.embed.{weight,scale}`` keys grouped by layer id."""
    found: dict[int, dict[str, str]] = {}
    for key in keys:
        m = ENGRAM_TABLE_KEY_RE.match(key)
        if m is not None:
            found.setdefault(int(m.group(1)), {})[m.group(2)] = key
    return found


@dataclass(frozen=True)
class EngramTensorRef:
    """Location of one 2-D one-byte-per-element tensor inside a safetensors file."""

    path: str
    name: str
    dtype: str
    shape: tuple[int, int]
    data_start: int

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]


def _read_header(path: str) -> tuple[dict[str, tp.Any], int]:
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    return header, 8 + size


def scan_engram_tensors(paths: Iterable[str | os.PathLike]) -> dict[int, dict[str, EngramTensorRef]]:
    """Locate engram table tensors across safetensors files without reading tensor data."""
    found: dict[int, dict[str, EngramTensorRef]] = {}
    for raw_path in paths:
        path = os.fspath(raw_path)
        header, base = _read_header(path)
        for layer, leaves in engram_table_checkpoint_keys(k for k in header if k != "__metadata__").items():
            for leaf, key in leaves.items():
                entry = header[key]
                dtype, shape = entry["dtype"], tuple(int(d) for d in entry["shape"])
                if dtype not in _ALLOWED_DTYPES[leaf] or len(shape) != 2:
                    raise ValueError(
                        f"{key} in {path}: expected 2-D {leaf} tensor of dtype {_ALLOWED_DTYPES[leaf]}; got {dtype} {shape}."
                    )
                begin, end = entry["data_offsets"]
                if end - begin != shape[0] * shape[1]:
                    raise ValueError(f"{key} in {path}: byte range {end - begin} disagrees with shape {shape}.")
                if leaf in found.get(layer, {}):
                    raise ValueError(f"{key} appears in more than one file ({found[layer][leaf].path} and {path}).")
                found.setdefault(layer, {})[leaf] = EngramTensorRef(path, key, dtype, shape, base + begin)  # type: ignore[arg-type]
    return found


def read_engram_rows(
    ref: EngramTensorRef,
    start: int,
    stop: int,
    *,
    padded_rows: int | None = None,
    pad_value: int = 0,
) -> np.ndarray:
    """Read rows ``[start, stop)`` as raw uint8 bytes, padding rows past ``ref.rows`` up to ``padded_rows``."""
    limit = ref.rows if padded_rows is None else int(padded_rows)
    if not 0 <= start <= stop <= limit:
        raise ValueError(f"row range [{start}, {stop}) is outside [0, {limit}).")
    out = np.full((stop - start, ref.cols), pad_value, dtype=np.uint8)
    real_stop = min(stop, ref.rows)
    if real_stop > start:
        count = (real_stop - start) * ref.cols
        data = np.fromfile(ref.path, dtype=np.uint8, count=count, offset=ref.data_start + start * ref.cols)
        if data.size != count:
            raise ValueError(f"short read from {ref.path}: wanted {count} bytes, got {data.size}.")
        out[: real_stop - start] = data.reshape(real_stop - start, ref.cols)
    return out


def _read_blocks(
    ref: EngramTensorRef, start: int, stop: int, padded_rows: int, pad_value: int, block_rows: int
) -> np.ndarray:
    buf = np.empty((stop - start, ref.cols), dtype=np.uint8)
    for lo in range(start, stop, block_rows):
        hi = min(lo + block_rows, stop)
        buf[lo - start : hi - start] = read_engram_rows(ref, lo, hi, padded_rows=padded_rows, pad_value=pad_value)
    return buf


def load_engram_tables(
    model: tp.Any,
    paths: Iterable[str | os.PathLike],
    mesh: tp.Any = None,
    *,
    block_rows: int = _DEFAULT_BLOCK_ROWS,
    mmap: bool = False,
) -> dict[int, int]:
    """Fill every fp8 engram table of ``model`` from safetensors files, shard by shard."""
    import jax
    import ml_dtypes

    refs = scan_engram_tensors(paths)
    layers = getattr(model, "model", model).layers
    loaded: dict[int, int] = {}
    for layer_id in sorted(refs):
        if layer_id >= len(layers) or getattr(layers[layer_id], "engram", None) is None:
            continue
        tables = refs[layer_id]
        if set(tables) != {"weight", "scale"}:
            raise ValueError(f"layer {layer_id}: need both embed.weight and embed.scale; found {sorted(tables)}.")
        engram = layers[layer_id].engram
        rows, head_dim = engram.table_rows, engram.embed.features
        leaf_specs = (("weight", head_dim), ("scale", head_dim // FP8_SCALE_BLOCK))
        for leaf, cols in leaf_specs:
            if tables[leaf].shape != (rows, cols):
                raise ValueError(
                    f"layer {layer_id} {leaf}: file shape {tables[leaf].shape} != module shape {(rows, cols)}."
                )

        sharding = engram.table_sharding(mesh)
        if sharding.memory_kind == "pinned_host":
            host = {
                leaf: (
                    np.memmap(
                        tables[leaf].path, dtype=np.uint8, mode="r", offset=tables[leaf].data_start, shape=(rows, cols)
                    )
                    if mmap
                    else _read_blocks(tables[leaf], 0, rows, rows, _PAD_VALUE[leaf], block_rows)
                )
                for leaf, cols in leaf_specs
            }
            engram.set_table(host["weight"].view(ml_dtypes.float8_e4m3fn), host["scale"], mesh)
        else:
            padded = engram_table_padded_rows(rows, len(sharding.mesh.devices.flat))
            for leaf, cols in leaf_specs:
                shape = (padded, cols)
                pieces = []
                for device, index in sharding.addressable_devices_indices_map(shape).items():
                    start = 0 if index[0].start is None else index[0].start
                    stop = padded if index[0].stop is None else index[0].stop
                    buf = _read_blocks(tables[leaf], start, stop, padded, _PAD_VALUE[leaf], block_rows)
                    piece = buf.view(ml_dtypes.float8_e4m3fn) if leaf == "weight" else buf
                    placed = jax.device_put(
                        piece, jax.sharding.SingleDeviceSharding(device, memory_kind=sharding.memory_kind)
                    )
                    jax.block_until_ready(placed)
                    pieces.append(placed)
                    del buf, piece
                variable = engram.embed.weight if leaf == "weight" else engram.embed.scale
                variable.kind = "buffers"
                variable.value = jax.make_array_from_single_device_arrays(shape, sharding, pieces)
        loaded[layer_id] = rows
    return loaded
