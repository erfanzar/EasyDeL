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

"""ShardedDataSource implementations for Parquet, JSON, Arrow, CSV, Text, and Hub datasets."""

from __future__ import annotations

import itertools
import os
import typing as tp
from collections.abc import Mapping
from dataclasses import dataclass

from ejkernel.loggings import get_logger

from ..core.protocols import ShardedDataSource, ShardInfo, _DelegatingShardedSource
from ..core.types import _uncompressed_filename
from ..utils import glob_files, with_retry

if tp.TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ..core.config import DatasetConfig, SourceStageConfig

logger = get_logger(__name__)

_PYARROW_NESTED_CHUNKED_ARRAY_ERROR = "Nested data conversions not implemented for chunked array outputs"
_PARQUET_SLOW_NESTED_COLUMNS = frozenset({"image_embeds"})
_PARQUET_NESTED_FALLBACK_BATCH_SIZE = 256
_PARQUET_NESTED_FALLBACK_BATCH_SIZES = (256, 64, 16, 1)
_PARQUET_NESTED_TARGET_BATCH_BYTES = 256 * 2**20
_PARQUET_NESTED_CHUNK_SAFE_BYTES = 1_500_000_000
_PARQUET_MAX_SAFE_ROW_GROUP_BYTES_DEFAULT = 24 * 2**30
_PARQUET_STREAM_MAX_REOPENS = 4

try:
    from aiohttp import ClientError as _AiohttpClientError

    _PARQUET_TRANSIENT_IO_ERRORS: tuple[type[BaseException], ...] = (
        IOError,
        OSError,
        TimeoutError,
        ConnectionError,
        _AiohttpClientError,
    )
except Exception:  # pragma: no cover
    _PARQUET_TRANSIENT_IO_ERRORS = (IOError, OSError, TimeoutError, ConnectionError)

_EXTS_PRIORITY = (".arrow", ".parquet", ".jsonl", ".json", ".csv", ".tsv", ".pq", ".txt")
_FORMAT_BY_EXT = {
    ".json": "json",
    ".jsonl": "json",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "txt",
    ".arrow": "arrow",
}
_CANONICAL_FORMAT = {
    "json": "json",
    "jsonl": "json",
    "parquet": "parquet",
    "csv": "csv",
    "tsv": "csv",
    "arrow": "arrow",
    "txt": "txt",
}


def _parquet_max_safe_row_group_bytes() -> int:
    return _PARQUET_MAX_SAFE_ROW_GROUP_BYTES_DEFAULT


def _is_pathlike(s: str) -> bool:
    return "://" in s or s.startswith(("/", "./", "../"))


def _fix_missing_dot(pattern: str) -> str:
    fixes = {
        "*parquet": "*.parquet",
        "*jsonl": "*.jsonl",
        "*json": "*.json",
        "*csv": "*.csv",
        "*arrow": "*.arrow",
        "*pq": "*.pq",
    }
    out = pattern
    for bad, good in fixes.items():
        if bad in out and good not in out:
            out = out.replace(bad, good)
    return out


def _detect_format(files: list[str]) -> str:
    for f in files:
        f_lower = _uncompressed_filename(f)
        for ext in _EXTS_PRIORITY:
            if f_lower.endswith(ext):
                return _FORMAT_BY_EXT[ext]
    return "arrow"


def _resolve_file_format(source_type: str | None, files: list[str]) -> str:
    if source_type and source_type in _CANONICAL_FORMAT:
        return _CANONICAL_FORMAT[source_type]
    return _detect_format(files)


def _pydict_rows(table_or_batch: tp.Any) -> Iterator[dict]:
    cols = table_or_batch.to_pydict()
    if not cols:
        return
    n = len(next(iter(cols.values()), []))
    for i in range(n):
        yield {k: v[i] for k, v in cols.items()}


def _coerce_example(example: tp.Any) -> dict[str, tp.Any]:
    if isinstance(example, dict):
        return example
    if isinstance(example, Mapping):
        return dict(example)
    if hasattr(example, "items"):
        try:
            return dict(example.items())
        except Exception:
            pass
    raise TypeError(f"Expected mapping-like dataset row, got {type(example).__name__}")


def _apply_hf_row_limit(dataset, num_rows: int | None, *, streaming: bool, label: str = "num_rows"):
    """Truncate a HuggingFace ``Dataset`` or ``IterableDataset`` to ``num_rows``."""
    if num_rows is None:
        return dataset
    limit = int(num_rows)
    if limit < 0:
        raise ValueError(f"{label} must be >= 0")
    if streaming:
        if hasattr(dataset, "take"):
            return dataset.take(limit)
        logger.warning("%s=%d requested but dataset has no .take() method; returning unlimited.", label, limit)
        return dataset
    if hasattr(dataset, "select"):
        return dataset.select(range(min(limit, len(dataset))))
    if hasattr(dataset, "take"):
        return dataset.take(limit)
    return dataset


def expand_data_files(
    data_files: str | os.PathLike | list[str | os.PathLike],
    storage_options: dict | None = None,
) -> list[str]:
    """Expand glob patterns, paths, or directories into a deduplicated, sorted list of file URIs."""
    exts_priority = [ext + suffix for ext in _EXTS_PRIORITY for suffix in ("", ".gz", ".zst", ".bz2", ".xz")]

    def expand_glob(pattern: str) -> list[str]:
        if not storage_options:
            return glob_files(pattern)
        import fsspec

        fs, path = fsspec.core.url_to_fs(pattern, **storage_options)
        matches = fs.glob(path, recursive=True)
        protocol = fs.protocol[0] if isinstance(fs.protocol, tuple | list) else fs.protocol
        if protocol not in ("file", "local", ""):
            return [fs.unstrip_protocol(match) for match in matches]
        return matches

    def expand_one(p: str) -> list[str]:
        p = _fix_missing_dot(p)
        if any(ch in p for ch in ("*", "?", "[")):
            return expand_glob(p)
        for ext in exts_priority:
            if p.endswith(ext):
                return expand_glob(p)
            m = expand_glob(p.rstrip("/") + f"/**/*{ext}")
            if m:
                return m
        return []

    raw_paths = [data_files] if isinstance(data_files, (str, os.PathLike)) else data_files
    files = [match for p in raw_paths for match in expand_one(os.fspath(p))]
    if not files:
        raise FileNotFoundError(f"No files matched: {data_files}")
    return sorted(set(files))


class _FileShardedSource(ShardedDataSource[dict]):
    """Shared base for file-backed sharded sources (one file per shard, fsspec I/O)."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
    ):
        self._files = expand_data_files(data_files, storage_options=storage_options)
        self._storage_options = storage_options or {}

    @property
    def shard_names(self) -> Sequence[str]:
        return self._files

    def num_shards(self) -> int:
        return len(self._files)

    def _open_file(self, path: str):
        import fsspec  # pyright: ignore[reportMissingTypeStubs]

        return fsspec.open(path, "rb", **self._storage_options)

    def _open_text_file(self, path: str):
        import fsspec  # pyright: ignore[reportMissingTypeStubs]

        return fsspec.open(path, "r", **{"compression": "infer", **self._storage_options})

    def __len__(self) -> int:
        if not hasattr(self, "_cached_len"):
            self._cached_len = sum(1 for shard_name in self._files for _ in self.open_shard(shard_name))
        return self._cached_len


@dataclass
class ParquetShardInfo(ShardInfo):
    """Parquet :class:`ShardInfo` carrying ``num_row_groups`` from the file footer."""

    num_row_groups: int = 0


class ParquetShardedSource(_FileShardedSource):
    """:class:`ShardedDataSource` for Apache Parquet files with row-group seeking and retry."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        columns: list[str] | None = None,
        max_row_group_bytes: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        *,
        metadata_cache_dir: str | None = None,
        process_index: int | None = None,
    ):
        """Resolve Parquet shards and configure projection, memory guard, retries, and metadata cache."""
        from ..shard_info_cache import cache_for_files

        super().__init__(data_files, storage_options=storage_options)
        self._columns = columns
        self._max_row_group_bytes = None if max_row_group_bytes is None else int(max_row_group_bytes)
        self._max_retries = None if max_retries is None else max(int(max_retries), 0)
        self._retry_delay = None if retry_delay is None else max(float(retry_delay), 0.0)
        self._metadata_cache_dir = (metadata_cache_dir or "").strip() or None
        self._process_index = None if process_index is None else int(process_index)
        self._shard_info_cache: dict[str, ParquetShardInfo] = {}
        self._shard_info_disk = cache_for_files(
            self._files,
            self._storage_options,
            root=self._metadata_cache_dir,
            process_index=self._process_index,
        )
        self._warned_projection_fallback = False
        self._force_single_threaded_reads = False

    @staticmethod
    def _is_nested_projection_error(exc: Exception) -> bool:
        return type(exc).__name__ == "ArrowNotImplementedError" and _PYARROW_NESTED_CHUNKED_ARRAY_ERROR in str(exc)

    def _warn_projection_fallback_once(self) -> None:
        if self._warned_projection_fallback:
            return
        logger.warning(
            "Projected Parquet row-group reads failed for nested columns; retrying with single-threaded Parquet reads."
        )
        self._warned_projection_fallback = True

    def _guard_bytes(self) -> int:
        if self._max_row_group_bytes is not None:
            return self._max_row_group_bytes
        return _parquet_max_safe_row_group_bytes()

    def _call_with_retries(self, fn: tp.Callable[..., tp.Any], *args: tp.Any) -> tp.Any:
        retries = 3 if self._max_retries is None else self._max_retries
        delay = 1.0 if self._retry_delay is None else self._retry_delay
        return with_retry(max_retries=retries, initial_delay=delay)(fn)(*args)

    @staticmethod
    def _table_to_rows(table: tp.Any) -> Iterator[dict]:
        """Yield row dicts from an Arrow table using a zero-copy numpy fast path for numeric columns."""
        try:
            numpy_rows = ParquetShardedSource._table_to_rows_numpy(table)
        except Exception:
            numpy_rows = None
        if numpy_rows is not None:
            yield from numpy_rows
            return
        try:
            yield from _pydict_rows(table)
        except Exception as exc:
            if not ParquetShardedSource._is_nested_projection_error(exc):
                raise
            combine_chunks = getattr(table, "combine_chunks", None)
            if combine_chunks is None:
                raise
            yield from _pydict_rows(combine_chunks())

    @staticmethod
    def _table_to_rows_numpy(table: tp.Any) -> Iterator[dict]:
        import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]

        n = int(table.num_rows)
        if n == 0:
            return iter(())
        fast_list: dict[str, tuple[tp.Any, tp.Any]] = {}
        fast_flat: dict[str, tp.Any] = {}
        slow: dict[str, list] = {}
        for name in table.column_names:
            column = table.column(name)
            arr = column.combine_chunks() if hasattr(column, "combine_chunks") else column
            atype = arr.type
            if (
                (pa.types.is_list(atype) or pa.types.is_large_list(atype))
                and pa.types.is_primitive(atype.value_type)
                and not pa.types.is_boolean(atype.value_type)
                and arr.null_count == 0
                and arr.values.null_count == 0
            ):
                fast_list[name] = (
                    arr.offsets.to_numpy(zero_copy_only=False),
                    arr.values.to_numpy(zero_copy_only=False),
                )
            elif pa.types.is_primitive(atype) and not pa.types.is_boolean(atype) and arr.null_count == 0:
                fast_flat[name] = arr.to_numpy(zero_copy_only=False)
            else:
                slow[name] = arr.to_pylist()
        del table

        def _rows() -> Iterator[dict]:
            for i in range(n):
                row: dict[str, tp.Any] = {}
                for name, (offsets, values) in fast_list.items():
                    row[name] = values[offsets[i] : offsets[i + 1]]
                for name, flat in fast_flat.items():
                    row[name] = flat[i]
                for name, pylist in slow.items():
                    row[name] = pylist[i]
                yield row

        return _rows()

    @staticmethod
    def _column_output_key(column: str) -> str:
        return column.split(".", 1)[0]

    @classmethod
    def _projection_pairs(cls, columns: list[str]) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for column in columns:
            key = cls._column_output_key(column)
            if key not in seen:
                pairs.append((column, key))
                seen.add(key)
        return pairs

    @classmethod
    def _uses_slow_nested_projection(cls, columns: list[str] | None) -> bool:
        return columns is not None and any(cls._column_output_key(c) in _PARQUET_SLOW_NESTED_COLUMNS for c in columns)

    def _iter_row_group_batches(
        self,
        pf: tp.Any,
        rg_idx: int,
        columns: list[str] | None,
        *,
        batch_size: int | None = None,
    ) -> Iterator[dict]:
        kwargs = {"row_groups": [rg_idx], "columns": columns, "use_threads": False}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        for batch in pf.iter_batches(**kwargs):
            yield from self._table_to_rows(batch)

    def _projected_row_group_bytes(self, pf: tp.Any, rg_idx: int) -> tuple[int, int]:
        rg = pf.metadata.row_group(rg_idx)
        roots = {self._column_output_key(c) for c in self._columns} if self._columns is not None else None
        total = sum(
            rg.column(c).total_uncompressed_size
            for c in range(rg.num_columns)
            if roots is None or rg.column(c).path_in_schema.split(".", 1)[0] in roots
        )
        return total, rg.num_rows

    def _nested_batch_ladder(self, pf: tp.Any, rg_idx: int) -> tuple[int, ...]:
        proj_bytes, n_rows = self._projected_row_group_bytes(pf, rg_idx)
        if n_rows <= 0 or proj_bytes <= 0:
            return _PARQUET_NESTED_FALLBACK_BATCH_SIZES
        per_row = max(proj_bytes // n_rows, 1)
        first = max(1, min(int(_PARQUET_NESTED_TARGET_BATCH_BYTES // per_row), _PARQUET_NESTED_FALLBACK_BATCH_SIZE))
        sizes: list[int] = []
        while True:
            sizes.append(max(first, 1))
            if first <= 1:
                break
            first //= 4
        return tuple(sizes)

    def _iter_row_group_batches_with_fallback(
        self,
        pf: tp.Any,
        rg_idx: int,
        columns: list[str] | None,
        *,
        batch_sizes: tuple[int, ...] | None = None,
    ) -> Iterator[dict]:
        last_nested_error: Exception | None = None
        emitted = 0
        for batch_size in batch_sizes or _PARQUET_NESTED_FALLBACK_BATCH_SIZES:
            try:
                row_iter = self._iter_row_group_batches(pf, rg_idx, columns, batch_size=batch_size)
                for row in itertools.islice(row_iter, emitted, None):
                    emitted += 1
                    yield row
                return
            except Exception as exc:
                if not self._is_nested_projection_error(exc):
                    raise
                last_nested_error = exc
        if last_nested_error is not None:
            raise last_nested_error

    def _iter_row_group_columns(self, pf: tp.Any, rg_idx: int, columns: list[str]) -> Iterator[dict]:
        pairs = self._projection_pairs(columns)
        if not pairs:
            return
        iterators = [
            (
                parquet_column,
                key,
                self._iter_row_group_batches(
                    pf, rg_idx, [parquet_column], batch_size=_PARQUET_NESTED_FALLBACK_BATCH_SIZE
                ),
            )
            for parquet_column, key in pairs
        ]
        while True:
            chunks: list[tuple[str, str, list[tp.Any]]] = []
            any_values = False
            for parquet_column, key, row_iter in iterators:
                values = [
                    row[key] for row in itertools.islice(row_iter, _PARQUET_NESTED_FALLBACK_BATCH_SIZE) if key in row
                ]
                if values:
                    any_values = True
                chunks.append((parquet_column, key, values))
            if not any_values:
                return
            expected_rows = len(chunks[0][2])
            for parquet_column, _key, values in chunks[1:]:
                if len(values) != expected_rows:
                    raise ValueError(
                        f"Projected Parquet column {parquet_column!r} yielded {len(values)} rows in a fallback "
                        f"batch; expected {expected_rows}."
                    )
            for i in range(expected_rows):
                yield {key: values[i] for _parquet_column, key, values in chunks}

    def _iter_row_group_rows(self, pf: tp.Any, rg_idx: int) -> Iterator[dict]:
        skip_projected_read = self._uses_slow_nested_projection(self._columns)
        proj_bytes, n_rows = self._projected_row_group_bytes(pf, rg_idx)
        max_safe_bytes = self._guard_bytes()
        oversized = 0 < max_safe_bytes < proj_bytes
        warned = getattr(pf, "_ed_oversized_warned", None)
        if warned is None:
            warned = set()
            try:
                pf._ed_oversized_warned = warned
            except AttributeError:
                pass
        if oversized and rg_idx not in warned:
            warned.add(rg_idx)
            logger.warning(
                f"Oversized parquet row group {rg_idx} ({n_rows} rows, projected payload "
                f"{proj_bytes / 2**30:.1f} GiB > {max_safe_bytes / 2**30:.1f} GiB guard): streaming it in "
                "byte-budgeted batches instead of a whole-group decode. Rewrite the file with a smaller "
                "row_group_size for throughput."
            )
        heavy = oversized or skip_projected_read or proj_bytes > _PARQUET_NESTED_CHUNK_SAFE_BYTES
        use_threads = not self._force_single_threaded_reads
        if not heavy:
            try:
                table = pf.read_row_group(rg_idx, columns=self._columns, use_threads=use_threads)
                yield from self._table_to_rows(table)
                return
            except Exception as exc:
                if not self._is_nested_projection_error(exc):
                    raise
            self._warn_projection_fallback_once()
            self._force_single_threaded_reads = True
            if use_threads:
                try:
                    table = pf.read_row_group(rg_idx, columns=self._columns, use_threads=False)
                    yield from self._table_to_rows(table)
                    return
                except Exception as exc:
                    if not self._is_nested_projection_error(exc):
                        raise
        else:
            self._warn_projection_fallback_once()

        last_nested_error: Exception | None = None
        try:
            yield from self._iter_row_group_batches_with_fallback(
                pf, rg_idx, self._columns, batch_sizes=self._nested_batch_ladder(pf, rg_idx)
            )
            return
        except Exception as exc:
            if not self._is_nested_projection_error(exc):
                raise
            last_nested_error = exc

        if self._columns is None:
            raise last_nested_error
        yield from self._iter_row_group_columns(pf, rg_idx, self._columns)

    def get_shard_info(self, shard_name: str) -> ParquetShardInfo:
        """Return footer metadata for ``shard_name`` (using process and optional durable cache)."""
        if shard_name in self._shard_info_cache:
            return self._shard_info_cache[shard_name]
        cached = self._shard_info_disk.get(shard_name)
        if cached is not None:
            num_rows, num_row_groups = cached
            info = ParquetShardInfo(
                shard_id=self._files.index(shard_name),
                shard_name=shard_name,
                num_rows=num_rows,
                num_row_groups=num_row_groups,
            )
            self._shard_info_cache[shard_name] = info
            return info
        return self._call_with_retries(self._read_shard_info, shard_name)

    def _read_shard_info(self, shard_name: str) -> ParquetShardInfo:
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        with self._open_file(shard_name) as fh:
            pf = pq.ParquetFile(fh)
            info = ParquetShardInfo(
                shard_id=self._files.index(shard_name),
                shard_name=shard_name,
                num_rows=pf.metadata.num_rows,
                num_row_groups=pf.num_row_groups,
            )
            self._shard_info_cache[shard_name] = info
        self._shard_info_disk.record(shard_name, info.num_rows, info.num_row_groups)
        return info

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Stream rows from ``shard_name``, reopening after transient I/O failures."""
        yield from self._open_shard_resumable(shard_name, 0)

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return True

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Seek directly to the row group containing ``row`` and stream with transient I/O retry."""
        yield from self._open_shard_resumable(shard_name, None, delivered_row=row)

    def _open_shard_resumable(self, shard_name: str, start_row: int | None, *, delivered_row: int = 0) -> Iterator[dict]:
        import time as _time

        position = None if start_row is None else int(start_row)
        max_reopens = _PARQUET_STREAM_MAX_REOPENS if self._max_retries is None else self._max_retries
        base_delay = 1.0 if self._retry_delay is None else self._retry_delay
        failures_without_progress = 0
        while True:
            try:
                if position is None:
                    position = self._physical_row_for_delivered_row(shard_name, delivered_row)
                for abs_row, example in self._iter_shard_rows(shard_name, position):
                    position = abs_row + 1
                    failures_without_progress = 0
                    yield example
                return
            except _PARQUET_TRANSIENT_IO_ERRORS as exc:
                failures_without_progress += 1
                if failures_without_progress > max_reopens:
                    raise
                delay = min(base_delay * (2 ** (failures_without_progress - 1)), 30.0)
                logger.warning(
                    f"Transient I/O error streaming {shard_name!r} at row {position} "
                    f"({type(exc).__name__}: {str(exc)[:120]}); reopening at that row in {delay:.0f}s "
                    f"(attempt {failures_without_progress}/{max_reopens})."
                )
                _time.sleep(delay)

    def _physical_row_for_delivered_row(self, shard_name: str, row: int) -> int:
        del shard_name
        return max(int(row), 0)

    def _iter_shard_rows(self, shard_name: str, row: int) -> Iterator[tuple[int, dict]]:
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        row = max(int(row), 0)
        with self._open_file(shard_name) as fh:
            pf = pq.ParquetFile(fh)
            rg_starts: list[int] = []
            cumulative_rows = 0
            for rg_idx in range(pf.num_row_groups):
                rg_starts.append(cumulative_rows)
                cumulative_rows += pf.metadata.row_group(rg_idx).num_rows
            if row >= cumulative_rows:
                return

            start_rg, skip_in_rg = 0, row
            for rg_idx in range(pf.num_row_groups - 1, -1, -1):
                if rg_starts[rg_idx] <= row:
                    start_rg = rg_idx
                    skip_in_rg = row - rg_starts[rg_idx]
                    break

            for rg_idx in range(start_rg, pf.num_row_groups):
                start_i = skip_in_rg if rg_idx == start_rg else 0
                base = rg_starts[rg_idx]
                for i, example in enumerate(self._iter_row_group_rows(pf, rg_idx)):
                    if i >= start_i:
                        yield base + i, example

    def __len__(self) -> int:
        return sum(self.get_shard_info(shard_name).num_rows for shard_name in self._files)

    def __repr__(self) -> str:
        return f"ParquetShardedSource(files={len(self._files)}, columns={self._columns})"


class JsonShardedSource(_FileShardedSource):
    """:class:`ShardedDataSource` for JSON Lines (default) or single-value JSON files."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        jsonl: bool = True,
    ):
        super().__init__(data_files, storage_options=storage_options)
        self._jsonl = jsonl

    def _open_file(self, path: str):
        return self._open_text_file(path)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Yield decoded JSON records from ``shard_name``."""
        yield from self.open_shard_at_row(shard_name, 0)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Yield decoded JSON records from ``shard_name`` starting at ``row``."""
        import json

        row = max(int(row), 0)
        with self._open_file(shard_name) as fh:
            if self._jsonl:
                delivered = 0
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    if delivered >= row:
                        yield json.loads(line)
                    delivered += 1
            else:
                data = json.load(fh)
                if isinstance(data, list):
                    yield from data[row:]
                elif row == 0:
                    yield data

    def __repr__(self) -> str:
        fmt = "jsonl" if self._jsonl else "json"
        return f"JsonShardedSource(files={len(self._files)}, format={fmt!r})"


class ArrowShardedSource(_FileShardedSource):
    """:class:`ShardedDataSource` for Apache Arrow IPC file or stream shards."""

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Yield row dicts from an Arrow IPC file or stream shard."""
        import pyarrow.ipc as ipc  # pyright: ignore[reportMissingTypeStubs]

        with self._open_file(shard_name) as fh:
            is_file = fh.read(6) == b"ARROW1"
            fh.seek(0)
            if is_file:
                reader = ipc.open_file(fh)
                batches = (reader.get_batch(index) for index in range(reader.num_record_batches))
            else:
                batches = ipc.open_stream(fh)
            for batch in batches:
                yield from _pydict_rows(batch)

    def __repr__(self) -> str:
        return f"ArrowShardedSource(files={len(self._files)})"


class CsvShardedSource(_FileShardedSource):
    """:class:`ShardedDataSource` for CSV/TSV files with optional pandas/Arrow type inference."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        delimiter: str = ",",
        infer_types: bool = False,
    ):
        super().__init__(data_files, storage_options=storage_options)
        self._delimiter = delimiter
        self._infer_types = infer_types

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Yield rows keyed by header column from ``shard_name``."""
        import csv

        with self._open_text_file(shard_name) as fh:
            if self._infer_types:
                import pandas as pd
                import pyarrow as pa

                with pd.read_csv(fh, sep=self._delimiter, chunksize=10_000) as batches:
                    for batch in batches:
                        yield from pa.Table.from_pandas(batch, preserve_index=False).to_pylist()
            else:
                yield from csv.DictReader(fh, delimiter=self._delimiter)

    def __repr__(self) -> str:
        return f"CsvShardedSource(files={len(self._files)}, delimiter={self._delimiter!r})"


class TextShardedSource(_FileShardedSource):
    """:class:`ShardedDataSource` for plain text files (one row per line)."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        text_field: str = "text",
    ):
        super().__init__(data_files, storage_options=storage_options)
        self._text_field = text_field

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Yield ``{text_field: line}`` for each line in ``shard_name``."""
        with self._open_text_file(shard_name) as fh:
            for line in fh:
                yield {self._text_field: line.rstrip("\n\r")}

    def __repr__(self) -> str:
        return f"TextShardedSource(files={len(self._files)}, text_field={self._text_field!r})"


def _load_hf_dataset(path: str, *, streaming: bool, **kwargs):
    """Load an HF dataset while using synchronous Parquet batch reads for streaming."""
    from datasets import load_dataset, load_dataset_builder

    if not streaming:
        return load_dataset(path, streaming=False, **kwargs)
    if kwargs.pop("num_proc", None) is not None:
        raise NotImplementedError("Streaming datasets do not support num_proc.")
    split = kwargs.pop("split", None)
    builder = load_dataset_builder(path, **kwargs)
    if builder.info.builder_name == "parquet":
        import inspect

        from datasets import DownloadConfig

        from ._hf_parquet import SynchronousParquetTables

        if "row_groups_list" not in inspect.signature(builder._generate_tables).parameters:
            return builder.as_streaming_dataset(split=split)
        options = builder.config.fragment_scan_options
        if options is None or options.decryption_config is None:
            builder._generate_tables = SynchronousParquetTables(
                builder.config,
                builder.info,
                DownloadConfig(token=builder.token, storage_options=builder.storage_options),
            )
    return builder.as_streaming_dataset(split=split)


class HuggingFaceShardedSource(ShardedDataSource[dict]):
    """Lazy single-shard :class:`ShardedDataSource` adapter around ``datasets.load_dataset``."""

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        subset: str | None = None,
        streaming: bool = True,
        cache_dir: str | None = None,
        storage_options: dict | None = None,
    ):
        self._dataset_name = dataset_name
        self._split = split
        self._subset = subset
        self._streaming = streaming
        self._cache_dir = cache_dir
        self._storage_options = storage_options
        self._dataset = None

    @property
    def shard_names(self) -> Sequence[str]:
        if self._subset:
            return [f"{self._dataset_name}:{self._subset}:{self._split}"]
        return [f"{self._dataset_name}:{self._split}"]

    def num_shards(self) -> int:
        return 1

    def _load_dataset(self):
        if self._dataset is None:
            self._dataset = _load_hf_dataset(
                self._dataset_name,
                name=self._subset,
                split=self._split,
                streaming=self._streaming,
                cache_dir=self._cache_dir,
                **({"storage_options": self._storage_options} if self._storage_options is not None else {}),
            )
        return self._dataset

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Iterate examples from the HuggingFace dataset as plain dicts."""
        del shard_name
        for example in self._load_dataset():
            yield _coerce_example(example)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Iterate examples starting at ``row`` (using ``select`` for materialized datasets)."""
        del shard_name
        ds = self._load_dataset()
        if self._streaming:
            it = iter(ds)
            for _ in range(row):
                next(it, None)
            for example in it:
                yield _coerce_example(example)
        else:
            for example in ds.select(range(row, len(ds))):
                yield _coerce_example(example)

    def __len__(self) -> int:
        if self._streaming:
            raise TypeError("Streaming HuggingFace datasets don't support len()")
        return len(self._load_dataset())

    def __repr__(self) -> str:
        subset_str = f", subset={self._subset!r}" if self._subset else ""
        return f"HuggingFaceShardedSource({self._dataset_name!r}, split={self._split!r}{subset_str})"


class CompositeShardedSource(ShardedDataSource[dict]):
    """Concatenation source exposing multiple :class:`ShardedDataSource` instances sequentially."""

    def __init__(self, sources: list[ShardedDataSource]):
        self._sources = sources
        self._shard_map: list[tuple[int, int]] = []
        self._shard_names: list[str] = []
        seen: dict[str, int] = {}
        for src_idx, source in enumerate(sources):
            for shard_idx, shard_name in enumerate(source.shard_names):
                if shard_name in seen:
                    raise ValueError(
                        f"CompositeShardedSource shard name collision: {shard_name!r} is exposed by both "
                        f"source {seen[shard_name]} and source {src_idx}. Name-based dispatch would read "
                        "the first owner twice and the second never; give the sources distinct shard "
                        "names (e.g. distinct HF subsets/paths)."
                    )
                seen[shard_name] = src_idx
                self._shard_map.append((src_idx, shard_idx))
                self._shard_names.append(shard_name)

    @property
    def shard_names(self) -> Sequence[str]:
        return self._shard_names

    def num_shards(self) -> int:
        return len(self._shard_names)

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return all(source.delivers_all_metadata_rows for source in self._sources)

    def _owner(self, shard_name: str) -> ShardedDataSource:
        src_idx, _ = self._shard_map[self._shard_names.index(shard_name)]
        return self._sources[src_idx]

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Dispatch to the constituent source owning ``shard_name``."""
        return self._owner(shard_name).open_shard(shard_name)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Dispatch row-seeking to the constituent source owning ``shard_name``."""
        return self._owner(shard_name).open_shard_at_row(shard_name, row)

    def __len__(self) -> int:
        return sum(len(source) for source in self._sources)

    def __repr__(self) -> str:
        return f"CompositeShardedSource(sources={len(self._sources)}, shards={len(self._shard_names)})"


class RetryingShardedSource(_DelegatingShardedSource[dict]):
    """Wrapper reopening shards at the next undelivered row on transient I/O errors."""

    def __init__(self, source: ShardedDataSource, max_retries: int = 3, retry_delay: float = 1.0):
        super().__init__(source)
        self._max_retries = max(int(max_retries), 0)
        self._retry_delay = max(float(retry_delay), 0.0)

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        """Read shard metadata with this wrapper's retry budget."""
        return with_retry(max_retries=self._max_retries, initial_delay=self._retry_delay)(self._source.get_shard_info)(
            shard_name
        )

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Stream ``shard_name`` from row 0, reopening after transient I/O errors."""
        yield from self._open_resumable(shard_name, 0)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Stream ``shard_name`` from ``row``, reopening after transient I/O errors."""
        yield from self._open_resumable(shard_name, max(int(row), 0))

    def _open_resumable(self, shard_name: str, position: int) -> Iterator[dict]:
        import time as _time

        failures = 0
        while True:
            try:
                rows = (
                    self._source.open_shard(shard_name)
                    if position == 0
                    else self._source.open_shard_at_row(shard_name, position)
                )
                for example in rows:
                    position += 1
                    failures = 0
                    yield example
                return
            except _PARQUET_TRANSIENT_IO_ERRORS as exc:
                failures += 1
                if failures > self._max_retries:
                    raise
                delay = min(self._retry_delay * (2 ** (failures - 1)), 30.0)
                logger.warning(
                    f"Transient I/O error streaming {shard_name!r} at row {position} "
                    f"({type(exc).__name__}: {str(exc)[:120]}); reopening in {delay:.0f}s "
                    f"(attempt {failures}/{self._max_retries})."
                )
                _time.sleep(delay)

    def __repr__(self) -> str:
        return f"RetryingShardedSource({self._source!r}, max_retries={self._max_retries})"


class MaterializedShardedSource(ShardedDataSource[dict]):
    """In-memory adapter loading every shard of ``source`` up front (``streaming=False``)."""

    def __init__(self, source: ShardedDataSource):
        self._names = list(source.shard_names)
        self._rows: dict[str, list[dict]] = {name: list(source.open_shard(name)) for name in self._names}

    @property
    def shard_names(self) -> Sequence[str]:
        return self._names

    def num_shards(self) -> int:
        return len(self._names)

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        return ShardInfo(
            shard_id=self._names.index(shard_name),
            shard_name=shard_name,
            num_rows=len(self._rows[shard_name]),
        )

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        return iter(self._rows[shard_name])

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        return itertools.islice(self._rows[shard_name], max(int(row), 0), None)

    def __len__(self) -> int:
        return sum(len(rows) for rows in self._rows.values())

    def __repr__(self) -> str:
        return f"MaterializedShardedSource(shards={len(self._names)}, rows={len(self)})"


def create_source(
    config: DatasetConfig,
    source_config: SourceStageConfig | None = None,
    streaming: bool | None = None,
    infer_csv_types: bool = False,
) -> ShardedDataSource:
    """Instantiate the appropriate :class:`ShardedDataSource` for a :class:`DatasetConfig`."""
    data_files = config.data_files
    source_type = config.type
    storage_options = None
    max_retries: int | None = None
    retry_delay: float | None = None
    metadata_cache_dir: str | None = None
    process_index: int | None = None
    use_streaming = True if streaming is None else bool(streaming)
    if source_config is not None:
        use_streaming = use_streaming and bool(source_config.streaming)
        if source_config.dask_storage_options:
            storage_options = dict(source_config.dask_storage_options)
        max_retries = int(source_config.cloud_max_retries)
        retry_delay = float(source_config.cloud_retry_delay)
        metadata_cache_dir = getattr(source_config, "metadata_cache_dir", None)
        process_index = getattr(source_config, "process_index", None)

    def hub_source() -> ShardedDataSource:
        kwargs = {"storage_options": storage_options} if storage_options else {}
        result: ShardedDataSource = HuggingFaceShardedSource(
            dataset_name=data_files,
            split=config.split,
            subset=config.dataset_split_name,
            streaming=use_streaming,
            **kwargs,
        )
        if max_retries is not None:
            result = RetryingShardedSource(result, max_retries=max_retries, retry_delay=retry_delay or 0.0)
        if not use_streaming:
            result = MaterializedShardedSource(result)
        return result

    if source_type in ("huggingface", "hf") and isinstance(data_files, str) and not _is_pathlike(data_files):
        return hub_source()

    try:
        files = expand_data_files(data_files, storage_options=storage_options)
    except FileNotFoundError:
        if isinstance(data_files, str):
            return hub_source()
        raise

    fmt = _resolve_file_format(source_type, files)
    source: ShardedDataSource
    if fmt == "parquet":
        source = ParquetShardedSource(
            files,
            storage_options,
            max_row_group_bytes=getattr(config, "max_row_group_bytes", None),
            max_retries=max_retries,
            retry_delay=retry_delay,
            metadata_cache_dir=metadata_cache_dir,
            process_index=process_index,
        )
    else:
        if fmt == "json":
            jsonl = source_type == "jsonl" or any(_uncompressed_filename(f).endswith(".jsonl") for f in files)
            source = JsonShardedSource(files, storage_options, jsonl=jsonl)
        elif fmt == "csv":
            delimiter = (
                "\t" if source_type == "tsv" or any(_uncompressed_filename(f).endswith(".tsv") for f in files) else ","
            )
            source = CsvShardedSource(files, storage_options, delimiter=delimiter, infer_types=infer_csv_types)
        elif fmt == "txt":
            source = TextShardedSource(files, storage_options, text_field=config.content_field)
        else:
            source = ArrowShardedSource(files, storage_options)
        if max_retries is not None and any("://" in str(f) and not str(f).startswith("file://") for f in files):
            source = RetryingShardedSource(
                source, max_retries=max_retries, retry_delay=1.0 if retry_delay is None else retry_delay
            )

    return source if use_streaming else MaterializedShardedSource(source)


def _detect_builder_and_files(
    data_files: str | os.PathLike | list[str | os.PathLike], storage_options: dict | None = None
) -> tuple[str, list[str]]:
    files = expand_data_files(data_files, storage_options=storage_options)
    return _detect_format(files), files


def load_for_inform(inform, mixture):
    """Load one :class:`BaseDatasetInform` constituent as a HuggingFace Dataset/IterableDataset."""
    from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    t = str(inform.get_str_type())
    df = inform.data_files

    def _limit(dataset):
        return _apply_hf_row_limit(dataset, getattr(inform, "num_rows", None), streaming=mixture.streaming)

    def _apply_file_split(dataset):
        split = str(inform.split or "train")
        if mixture.streaming:
            if split != "train":
                raise ValueError(f"Bad split: {split}. Available splits: ['train']")
            return dataset
        if split in {"train", "all"}:
            return dataset

        from datasets import ReadInstruction

        instructions = ReadInstruction.from_spec(split).to_absolute({"train": len(dataset)})
        if all(instruction.from_ == instruction.to for instruction in instructions):
            raise ValueError(f'Instruction "{split}" corresponds to no data!')
        ranges = [
            range(instruction.from_, len(dataset) if instruction.to - instruction.from_ == -1 else instruction.to)
            for instruction in instructions
        ]
        indices = ranges[0] if len(ranges) == 1 else itertools.chain.from_iterable(ranges)
        return dataset.select(indices)

    if t in {"huggingface", "hf"} and isinstance(df, str) and not _is_pathlike(df):
        dataset = _load_hf_dataset(
            path=df,
            name=inform.dataset_split_name,
            split=inform.split or "train",
            cache_dir=mixture.cache_dir,
            streaming=mixture.streaming,
            num_proc=None if mixture.streaming else 1,
        )
        return _limit(dataset)

    storage_options = getattr(mixture, "dask_storage_options", None) or {}
    if getattr(mixture, "use_fast_loader", False):
        from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

        from ..core.config import DatasetConfig, SourceStageConfig

        source = create_source(
            DatasetConfig(
                data_files=df,
                type=t,
                split=inform.split or "train",
                content_field=getattr(inform, "content_field", None) or "text",
            ),
            source_config=SourceStageConfig(
                streaming=True,
                dask_storage_options=storage_options,
                cloud_max_retries=mixture.cloud_max_retries,
                cloud_retry_delay=mixture.cloud_retry_delay,
            ),
            infer_csv_types=True,
        )

        def rows():
            for shard_name in source.shard_names:
                yield from source.open_shard(shard_name)

        if mixture.streaming:
            dataset = IterableDataset.from_generator(rows)
        else:
            materialized = list(rows())
            keys = dict.fromkeys(key for row in materialized for key in row)
            dataset = Dataset.from_dict({key: [row.get(key) for row in materialized] for key in keys})
        return _limit(_apply_file_split(dataset))

    builder, files = _detect_builder_and_files(df, storage_options=storage_options)
    builder = t if t in {"json", "jsonl", "csv", "parquet", "arrow", "tsv", "txt"} else builder
    is_tsv = builder in {"csv", "tsv"} and (t == "tsv" or any(_uncompressed_filename(f).endswith(".tsv") for f in files))
    builder_kwargs = {"delimiter": "\t"} if is_tsv else {}

    def _iter_parquet_rows(paths: list[str]):
        import fsspec  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        for path in paths:
            with fsspec.open(path, "rb", **storage_options) as fh:
                pf = pq.ParquetFile(fh)
                for rg in range(pf.num_row_groups):
                    yield from _pydict_rows(pf.read_row_group(rg))

    try:
        dataset = _load_hf_dataset(
            path={"jsonl": "json", "tsv": "csv", "txt": "text"}.get(builder, builder),
            data_files=files,
            split=inform.split or "train",
            cache_dir=mixture.cache_dir,
            streaming=mixture.streaming,
            num_proc=None if mixture.streaming else 1,
            storage_options=storage_options or None,
            **builder_kwargs,
        )
        return _limit(dataset)
    except ValueError as e:
        msg = str(e)
        if builder == "parquet" and ("Feature type 'List' not found" in msg or "from_dict" in msg):
            if mixture.streaming:
                dataset = IterableDataset.from_generator(lambda: _iter_parquet_rows(files))
            else:
                from datasets import Dataset  # pyright: ignore[reportMissingTypeStubs]

                dataset = Dataset.from_generator(lambda: _iter_parquet_rows(files))
            return _limit(_apply_file_split(dataset))
        raise
