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

"""Row-level random access over Parquet corpora implementing Grain's ``RandomAccessDataSource``."""

from __future__ import annotations

import bisect
import threading
import typing as tp
from collections import OrderedDict

from .base import ParquetShardedSource
from .rowgroup_shuffle import (
    _decode_guard_bytes,
    _project_row,
    enumerate_parquet_row_groups,
    max_row_group_bytes,
    read_parquet_row_group_table,
)

if tp.TYPE_CHECKING:
    import os

__all__ = ("DEFAULT_CACHE_GROUPS", "ParquetRandomAccessSource")

DEFAULT_CACHE_GROUPS: tp.Final[int] = 4


class ParquetRandomAccessSource(ParquetShardedSource):
    """Grain ``RandomAccessDataSource`` over Parquet files via a footer-count index + bisect."""

    _HANDLES_PER_THREAD = 8

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        columns: list[str] | None = None,
        *,
        cache_groups: int = DEFAULT_CACHE_GROUPS,
        max_row_group_bytes: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        metadata_cache_dir: str | None = None,
        process_index: int | None = None,
        footer_scan_workers: int | None = None,
    ):
        """Capture random-access settings; the cumulative row-group index is built lazily."""
        super().__init__(
            data_files,
            storage_options=storage_options,
            columns=columns,
            max_row_group_bytes=max_row_group_bytes,
            max_retries=max_retries,
            retry_delay=retry_delay,
            metadata_cache_dir=metadata_cache_dir,
            process_index=process_index,
        )
        cache_groups = int(cache_groups)
        if cache_groups < 1:
            raise ValueError(f"cache_groups must be >= 1 (got {cache_groups}); the current group is always held.")
        self._cache_groups = cache_groups
        self._footer_scan_workers = footer_scan_workers
        self._group_index: list[tuple[str, int, int]] | None = None
        self._group_starts: list[int] | None = None
        self._total_rows: int | None = None
        self._group_cache: OrderedDict[tuple[str, int], tuple[tp.Any, bool]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._handles = threading.local()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_group_cache"] = OrderedDict()
        state["_cache_lock"] = None
        state["_handles"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._handles = threading.local()

    def _cached_parquet_file(self, path: str):
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        cache = getattr(self._handles, "lru", None)
        if cache is None:
            cache = self._handles.lru = OrderedDict()
        entry = cache.get(path)
        if entry is None:
            handle = self._open_file(path).open()
            entry = (handle, pq.ParquetFile(handle))
            cache[path] = entry
            while len(cache) > self._HANDLES_PER_THREAD:
                old_handle, _ = cache.popitem(last=False)[1]
                try:
                    old_handle.close()
                except Exception:
                    pass
        else:
            cache.move_to_end(path)
        return entry[1]

    def _drop_cached_parquet_file(self, path: str) -> None:
        cache = getattr(self._handles, "lru", None)
        if cache is not None and path in cache:
            handle, _ = cache.pop(path)
            try:
                handle.close()
            except Exception:
                pass

    def _preflight_group_sizes(self, groups: list[tuple[str, int, int]]) -> None:
        cap = _decode_guard_bytes(self)
        if cap <= 0:
            return
        paths = sorted({g[0] for g in groups})
        biggest = max_row_group_bytes(self, paths)
        offenders = [f"{p} largest rg {biggest[p] / 2**30:.2f} GiB" for p in paths if biggest.get(p, 0) > cap]
        if offenders:
            raise ValueError(
                f"{type(self).__name__}: {len(offenders)} file(s) have row groups exceeding the decode guard "
                f"({cap / 2**30:.2f} GiB) and would fail mid-run: "
                + "; ".join(offenders[:8])
                + (" ..." if len(offenders) > 8 else "")
                + ". Exclude these files, rewrite them with a smaller row_group_size, or raise "
                "max_row_group_bytes deliberately."
            )

    def _index(self) -> tuple[list[tuple[str, int, int]], list[int], int]:
        if self._group_index is None:
            groups = enumerate_parquet_row_groups(self)
            starts: list[int] = []
            total = 0
            for _path, _rg, rows in groups:
                starts.append(total)
                total += rows
            if total == 0:
                raise ValueError(f"{type(self).__name__}: corpus {self._files!r} contains 0 rows.")
            self._preflight_group_sizes(groups)
            self._group_index = groups
            self._group_starts = starts
            self._total_rows = total
        return self._group_index, self._group_starts, self._total_rows  # type: ignore[return-value]

    def _locate_entry(self, idx: int) -> tuple[str, int, int, int]:
        groups, starts, total = self._index()
        idx = idx.__index__()
        if idx < 0:
            idx += total
        if not 0 <= idx < total:
            raise IndexError(f"row index {idx} out of range for {total} rows")
        k = bisect.bisect_right(starts, idx) - 1
        path, rg, n_rows = groups[k]
        return path, rg, n_rows, idx - starts[k]

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return True

    def locate(self, idx: int) -> tuple[str, int, int]:
        """Map a global row index to ``(path, row_group, row_within_group)`` without reading data."""
        path, rg, _n_rows, row_in_group = self._locate_entry(idx)
        return path, rg, row_in_group

    def __len__(self) -> int:
        return self._index()[2]

    def __getitem__(self, idx: int) -> dict:
        path, rg, n_rows, row_in_group = self._locate_entry(idx)
        key = (path, rg)
        with self._cache_lock:
            cached = self._group_cache.get(key)
            if cached is not None:
                self._group_cache.move_to_end(key)
        if cached is None:
            try:
                cached = read_parquet_row_group_table(
                    self, path, rg, expected_rows=n_rows, parquet_file=self._cached_parquet_file(path)
                )
            except Exception:
                self._drop_cached_parquet_file(path)
                raise
            with self._cache_lock:
                self._group_cache[key] = cached
                self._group_cache.move_to_end(key)
                while len(self._group_cache) > self._cache_groups:
                    self._group_cache.popitem(last=False)
        table, needs_row_projection = cached
        row = table.slice(row_in_group, 1).to_pylist()[0]
        return _project_row(self._columns, row) if needs_row_projection else row

    def __repr__(self) -> str:
        return f"{type(self).__name__}(files={len(self._files)}, cache_groups={self._cache_groups})"
