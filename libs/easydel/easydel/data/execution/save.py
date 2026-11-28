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

"""Save stage for the data pipeline.

This module provides:
- Per-dataset save paths
- Multiple output formats (parquet, arrow, jsonl)
- Sharded output with configurable shard sizes
- Cloud storage support via fsspec
- HuggingFace Hub upload
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import tempfile
import typing as tp
from contextlib import ExitStack
from dataclasses import dataclass, field

from ..core.config import SaveStageConfig
from ..core.protocols import BaseStage, PipelineContext, ShardedDataSource

if tp.TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

_JSON_ENCODED_ARROW_COLUMNS = frozenset({"tools"})


class _SpoolSource(ShardedDataSource[dict]):
    """Replay trusted in-process rows from a temporary file without retaining them in RAM."""

    def __init__(self, source: ShardedDataSource, spool: tp.BinaryIO):
        self._spool = spool
        for name in source.shard_names:
            for row in source.open_shard(name):
                pickle.dump(row, spool, protocol=pickle.HIGHEST_PROTOCOL)

    @property
    def shard_names(self) -> tuple[str]:
        """Expose the spool as one ordered shard."""
        return ("spool",)

    def num_shards(self) -> int:
        """Return the single temporary shard count."""
        return 1

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Rewind and replay exactly the rows captured from the original source."""
        if shard_name != "spool":
            raise KeyError(shard_name)
        self._spool.seek(0)
        while True:
            try:
                row = pickle.load(self._spool)
            except EOFError:
                return
            yield row


def _json_default(value: tp.Any) -> tp.Any:
    """Fallback ``default`` hook for :func:`json.dumps` over pretokenized rows.

    Bridges the small set of non-builtin types that pretokenization
    transforms tend to leave on rows: ``bytes``/``bytearray`` payloads
    (decoded as UTF-8 with replacement) and any object exposing a
    NumPy-style ``tolist`` method. Anything else still raises
    :class:`TypeError` so unexpected payloads fail loudly.

    Args:
        value: Object encountered by :func:`json.dumps` that the encoder
            cannot natively serialise.

    Returns:
        Any: A JSON-friendly replacement (``str`` for byte buffers, the
        result of ``value.tolist()`` for array-likes).

    Raises:
        TypeError: When ``value`` is neither a bytes-like nor exposes
            ``tolist``.
    """
    if isinstance(value, bytes | bytearray):
        return bytes(value).decode("utf-8", errors="replace")
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_encode_metadata_value(value: tp.Any) -> str | None:
    """Encode a sideband metadata value as JSON text for storage in Arrow/Parquet.

    Used by :func:`_rows_to_arrow_table` to flatten heterogeneous
    metadata columns (e.g. ``tools``) into a single string column so
    PyArrow can settle on a stable schema across shards. Strings are
    passed through unchanged; ``None`` propagates as ``None`` (Arrow
    null).

    Args:
        value: Arbitrary metadata payload (``None``, string, dict,
            list, …) attached to a single row's column.

    Returns:
        str | None: ``None`` for null values, the original string when
        already a string, or the :func:`json.dumps` encoding otherwise.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _contains_nested_metadata(values: tp.Iterable[tp.Any]) -> bool:
    """Return whether ``values`` looks like a column of nested JSON metadata.

    Heuristic used by :func:`_rows_to_arrow_table` to decide whether to
    fall back to the JSON-text path after a direct
    :func:`pyarrow.array` build fails. Returns ``True`` for columns
    containing dicts, or lists/tuples whose entries are themselves
    nested.

    Args:
        values: Iterable of column values.

    Returns:
        bool: ``True`` if at least one entry suggests nested-metadata
        shape.
    """
    for value in values:
        if isinstance(value, dict):
            return True
        if isinstance(value, list | tuple) and any(isinstance(item, dict | list | tuple) for item in value):
            return True
    return False


def _row_keys(rows: list[dict[str, tp.Any]]) -> list[str]:
    """Collect column keys across ``rows`` preserving first-seen order.

    Tolerant of rows that do not all share the same key set —
    important because pretokenization transforms can produce optional
    fields (e.g. ``segment_ids`` only on packed rows). The ``rows[0]``
    keys come first; later rows contribute their unique keys at the
    end of the list.

    Args:
        rows: Buffer of row dicts to be written as a single Arrow
            table.

    Returns:
        list[str]: Deduplicated column names in deterministic order.
    """
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                keys.append(key)
                seen.add(key)
    return keys


def _rows_to_arrow_table(
    rows: list[dict[str, tp.Any]],
    pa: tp.Any,
    schema: tp.Any = None,
    use_fixed_size_lists: bool = True,
) -> tp.Any:
    """Build an Arrow table while keeping token arrays typed and metadata stable.

    PyArrow cannot infer a nested schema for tool/function metadata
    when one shard contains mixed JSON scalar types, such as ``20`` in
    one row and ``"20"`` in another. Known sideband metadata columns
    (:data:`_JSON_ENCODED_ARROW_COLUMNS`) are stored as JSON text so
    tokenized Parquet shards stay writable and have a stable
    cross-shard schema. Numeric token arrays of equal length get the
    fixed-size-list fast path via
    :func:`_try_fixed_size_numeric_list`.

    Args:
        rows: Buffer of row dicts collected by the writer.
        pa: ``pyarrow`` module reference; passed in instead of imported
            so the helper does not depend on the caller's import path.
        schema: Optional dataset-wide schema. Missing fields become null columns
            and every batch uses its declared types, including empty batches.
        use_fixed_size_lists: Whether equal-length numeric rows may infer a
            fixed-size list. Disable for batches belonging to a streaming writer.

    Returns:
        pyarrow.Table: Table whose columns mirror :func:`_row_keys`,
        with mixed/nested columns coerced to JSON-text columns when
        direct array construction fails.
    """
    if schema is not None:
        columns = []
        for field in schema:
            values = [row.get(field.name) for row in rows]
            if pa.types.is_string(field.type):
                values = [_json_encode_metadata_value(value) for value in values]
            columns.append(pa.array(values, type=field.type))
        return pa.Table.from_arrays(columns, schema=schema)

    columns = {}
    for key in _row_keys(rows):
        values = [row.get(key) for row in rows]
        if key in _JSON_ENCODED_ARROW_COLUMNS:
            columns[key] = pa.array([_json_encode_metadata_value(value) for value in values], type=pa.string())
            continue

        fixed_size_column = _try_fixed_size_numeric_list(values, pa)
        if fixed_size_column is not None:
            # Variable list widths must not discard the compact, lossless scalar dtype.
            columns[key] = (
                fixed_size_column
                if use_fixed_size_lists
                else fixed_size_column.cast(pa.list_(fixed_size_column.type.value_type))
            )
            continue

        try:
            columns[key] = pa.array(values)
        except Exception as exc:
            if not _contains_nested_metadata(values):
                raise ValueError(f"Failed to convert column {key!r} to an Arrow array: {exc}") from exc
            logger.warning(
                "Column %r contains nested metadata with mixed Arrow types; storing it as JSON text.",
                key,
            )
            columns[key] = pa.array([_json_encode_metadata_value(value) for value in values], type=pa.string())
    return pa.table(columns)


def _try_fixed_size_numeric_list(values: list[tp.Any], pa: tp.Any) -> tp.Any | None:
    """Build a fixed-size Arrow list when every element shares a 1-D shape and dtype.

    Promotes equal-length numeric arrays to a typed
    :class:`pyarrow.FixedSizeListArray` for compact, schema-stable
    output. Falls back gracefully (returns ``None``) when shapes
    mismatch, dtypes are non-numeric, or NumPy is unavailable —
    callers then take the generic :func:`pyarrow.array` path. Large
    integer dtypes are downcast to ``int32`` only when all values fit,
    keeping bounded token id arrays compact without corrupting arbitrary IDs.

    Args:
        values: Column values for one row buffer key.
        pa: ``pyarrow`` module reference, supplied by the caller.

    Returns:
        pyarrow.FixedSizeListArray | None: The constructed array on
        success, or ``None`` when the column does not qualify and the
        caller should take a different path.
    """
    try:
        import numpy as np

        arrays = [np.asarray(value) for value in values]
        if not arrays or any(array.ndim != 1 for array in arrays):
            return None
        size = arrays[0].shape[0]
        if any(array.shape != (size,) for array in arrays):
            return None
        dtype = np.result_type(*[array.dtype for array in arrays])
        if dtype.kind not in {"b", "i", "u", "f"}:
            return None
        if dtype.kind in {"i", "u"} and dtype.itemsize > 4:
            bounds = np.iinfo(np.int32)
            if all(array.size == 0 or (array.min() >= bounds.min and array.max() <= bounds.max) for array in arrays):
                dtype = np.dtype("int32")
        elif dtype.kind == "b":
            dtype = np.dtype("bool")
        stacked = np.asarray(arrays, dtype=dtype)
        flat = pa.array(stacked.reshape(-1), type=pa.from_numpy_dtype(stacked.dtype))
        return pa.FixedSizeListArray.from_arrays(flat, size)
    except Exception:
        return None


def estimate_row_size(value: tp.Any) -> int:
    """Approximate the serialized footprint of a row value cheaply.

    Used by the writers to decide when to roll over a shard without
    paying the cost of fully serialising the buffer (which would
    defeat the purpose of buffering). Recognises the common shapes —
    ``str``/``bytes`` (length), bool/int/float (constant), nested
    dict/list/tuple (recursion), numeric Python lists (length × 8),
    and NumPy arrays (``nbytes``) — and falls back to ``len(str(value))``
    for anything else.

    Args:
        value: Row value (or sub-value when recursing) to estimate.

    Returns:
        int: Approximate size in bytes; intentionally rough so
        thread-safe and allocation-free for typical token-id payloads.
    """
    if value is None:
        return 0
    if isinstance(value, str | bytes | bytearray):
        return len(value)
    if isinstance(value, bool):
        return 1
    if isinstance(value, int | float):
        return 8
    if isinstance(value, dict):
        return sum(len(str(key)) + estimate_row_size(item) for key, item in value.items())
    if isinstance(value, list | tuple):
        if not value:
            return 0
        first = value[0]
        if isinstance(first, int | float | bool):
            return len(value) * 8
        return sum(estimate_row_size(item) for item in value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return int(value.nbytes)
    except Exception:
        pass
    return len(str(value))


def parse_size(size: str | int) -> int:
    """Convert a human-readable size string into a raw byte count.

    Recognises the suffixes ``B``, ``KB``, ``MB``, ``GB``, and ``TB``
    (powers of 1024, case-insensitive). Integer inputs are passed
    through unchanged so the helper is convenient to use even when
    the caller already has a byte count. Strings without a recognised
    unit are coerced to ``int`` directly.

    Args:
        size: Either a raw byte count (``int``) or a string with an
            optional unit suffix (``"500MB"``, ``"1 gb"``, ``"1024"``).

    Returns:
        int: Size in bytes.

    Examples:
        >>> parse_size(1024)
        1024
        >>> parse_size("500MB")
        524288000
        >>> parse_size("1GB")
        1073741824
        >>> parse_size("100KB")
        102400
    """
    if isinstance(size, int):
        return size

    size = size.strip().upper()

    # Check longer suffixes first to avoid "MB" matching "B"
    units = [
        ("TB", 1024**4),
        ("GB", 1024**3),
        ("MB", 1024**2),
        ("KB", 1024),
        ("B", 1),
    ]

    for unit, multiplier in units:
        if size.endswith(unit):
            num_str = size[: -len(unit)].strip()
            return int(float(num_str) * multiplier)

    return int(size)


@dataclass
class WriteStats:
    """Summary returned by every :class:`DatasetWriter` after a successful save.

    Aggregates the row count, shard count, total on-disk size, and
    the list of files produced — enough for callers to report progress
    and (optionally) drive a subsequent Hub upload (see
    :meth:`SaveStage._push_to_hub`).

    Attributes:
        num_examples (int): Total rows written across every shard.
        num_shards (int): Number of distinct output files produced.
            Differs from :attr:`SaveStageConfig.num_shards` when the
            writer is size-bounded rather than count-bounded.
        total_bytes (int): Sum of file sizes across :attr:`output_paths`
            in bytes; queried via the writer's filesystem after each
            shard is flushed.
        output_paths (list[str]): Filesystem (or fsspec URI) paths
            of the produced shards in write order.
    """

    num_examples: int = 0
    num_shards: int = 0
    total_bytes: int = 0
    output_paths: list[str] = field(default_factory=list)


DEFAULT_ROW_GROUP_TARGET_BYTES = 64 * 1024 * 1024


def _parquet_row_group_size(rows: list, approx_bytes: int, row_group_size: int | None, target_bytes: int) -> int:
    """Rows per Parquet row group for one buffered write.

    Args:
        rows: The buffered rows about to be written.
        approx_bytes: :func:`estimate_row_size` total of ``rows``.
        row_group_size: Explicit rows per group; wins when set.
        target_bytes: Target uncompressed bytes per group used otherwise.

    Returns:
        int: Rows per group (``>= 1``).
    """
    if row_group_size is not None:
        return int(row_group_size)
    if not rows:
        return 1
    avg_row_bytes = max(1, approx_bytes // len(rows))
    return max(1, int(target_bytes) // avg_row_bytes)


class DatasetWriter:
    """Abstract base for the format-specific writers used by the save stage.

    Subclasses (:class:`ParquetWriter`, :class:`ArrowWriter`,
    :class:`JsonlWriter`) implement :meth:`write` to consume a
    :class:`ShardedDataSource` and produce one or more on-disk files.
    The base class exists to share the constructor and to give the
    factory :func:`create_writer` a common return type. All sharding
    and compression decisions are made by the subclass; the base
    fields are configuration storage.
    """

    def _prepare_output_dir(self, fs, path: str, suffix: str | tuple[str, ...]) -> None:
        """Enforce the ``overwrite`` contract before any shard is written.

        Pre-existing ``shard-*{suffix}`` files in the target are fatal when
        ``overwrite`` is False (the documented behavior, previously
        unimplemented) and are DELETED when ``overwrite`` is True — leaving
        them in place mixed shards from different runs into one directory
        (a re-run producing fewer shards silently kept the old tail).
        """
        try:
            existing = [
                p for p in fs.ls(path) if str(p).rsplit("/", 1)[-1].startswith("shard-") and str(p).endswith(suffix)
            ]
        except FileNotFoundError:
            return
        if not existing:
            return
        if not getattr(self, "overwrite", False):
            raise FileExistsError(
                f"{len(existing)} existing {suffix} shard(s) found under {self.output_path!r} and "
                "overwrite=False. Delete them or pass overwrite=True (stale shards from a previous "
                "run would otherwise be read alongside the new ones)."
            )
        for stale in existing:
            fs.rm(stale)
        logger.warning(f"overwrite=True: removed {len(existing)} pre-existing shard(s) under {self.output_path!r}")

    def _shard_uri(self, path_in_fs: str) -> str:
        """Map a filesystem-internal shard path back to a caller-facing URI.

        ``fsspec.core.url_to_fs`` strips the scheme (``gs://bucket/x`` ->
        ``bucket/x``); recorded output paths (and the Hub push) need the
        real URI.
        """
        _fs, root = __import__("fsspec").core.url_to_fs(self.output_path)
        root = str(root).rstrip("/")
        rel = str(path_in_fs)
        if rel.startswith(root):
            rel = rel[len(root) :].lstrip("/")
        return f"{self.output_path.rstrip('/')}/{rel}"

    def __init__(
        self,
        output_path: str,
        max_shard_size: int = 500 * 1024 * 1024,  # 500MB
        num_shards: int | None = None,
        compression: str | None = None,
        overwrite: bool = False,
        shard_column: str | None = None,
        row_group_size: int | None = None,
        row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
    ):
        """Capture the writer's output settings without performing any I/O.

        Args:
            output_path: Filesystem path or fsspec URI used as the
                directory for the produced shard files (one file per
                shard, named ``shard-NNNNN.<ext>``).
            max_shard_size: Soft cap on per-shard byte size; once a
                buffer exceeds this it is flushed to a new file.
                Ignored when ``num_shards`` forces a fixed shard
                count.
            num_shards: Fixed shard count; when set, overrides the
                size-based shard rotation.
            compression: Codec name forwarded to the subclass-specific
                writer (``"snappy"``, ``"gzip"``, …); semantics depend
                on the format.
            overwrite: Whether to replace existing shards at ``output_path``.
            shard_column: Optional column used for stable hash partitioning. Without
                ``num_shards``, a size-estimation pass determines the bucket count.
            row_group_size: Explicit rows per Parquet row group (Parquet only).
                ``None`` derives it from ``row_group_target_bytes`` and each
                buffer's own size estimate, the preferred mode: a fixed row
                count cannot suit both ~20 KB text rows and multi-MB rows.
            row_group_target_bytes: Target uncompressed bytes per Parquet row
                group when ``row_group_size`` is ``None`` (Parquet only).

        Raises:
            ValueError: On a non-positive ``num_shards``, ``row_group_size`` or
                ``row_group_target_bytes``.
        """
        self.output_path = output_path
        self.max_shard_size = max_shard_size
        self.num_shards = num_shards
        if num_shards is not None and num_shards < 1:
            raise ValueError("num_shards must be positive")
        if row_group_size is not None and int(row_group_size) < 1:
            raise ValueError(f"row_group_size must be >= 1 when set (got {row_group_size}).")
        if int(row_group_target_bytes) < 1:
            raise ValueError(f"row_group_target_bytes must be >= 1 (got {row_group_target_bytes}).")
        self.row_group_size = None if row_group_size is None else int(row_group_size)
        self.row_group_target_bytes = int(row_group_target_bytes)
        self.compression = compression
        self.overwrite = overwrite
        self.shard_column = shard_column

    def _partition_schema(self, source: ShardedDataSource, pa: tp.Any) -> tuple[tp.Any, int]:
        """Discover one dataset schema and size using bounded buffers of a reopenable source.

        Variable-size lists, null promotion, and the union of optional fields must be
        known before opening any fixed-schema Arrow/Parquet writer. This also gives
        empty partitions the same schema as populated partitions. Incompatible nested
        metadata retains the existing JSON-text fallback, consistently across batches.
        """
        schema = pa.schema([])
        json_columns = set(_JSON_ENCODED_ARROW_COLUMNS)
        rows = []
        size = total_size = 0
        limit = max(1, min(self.max_shard_size, 1024 * 1024))

        def merge_buffer():
            nonlocal schema
            normalized = [
                {key: _json_encode_metadata_value(value) if key in json_columns else value for key, value in row.items()}
                for row in rows
            ]
            incoming = _rows_to_arrow_table(normalized, pa, use_fixed_size_lists=False).schema
            for column in incoming:
                if pa.types.is_string(column.type) and _contains_nested_metadata(row.get(column.name) for row in rows):
                    json_columns.add(column.name)
            fields = dict.fromkeys([*schema.names, *incoming.names])
            merged = []
            for name in fields:
                if name in json_columns:
                    merged.append(pa.field(name, pa.string()))
                    continue
                old = schema.field(name) if name in schema.names else None
                new = incoming.field(name) if name in incoming.names else None
                if old is None or new is None:
                    merged.append(new if old is None else old)
                    continue
                try:
                    merged.append(
                        pa.unify_schemas([pa.schema([old]), pa.schema([new])], promote_options="permissive")[0]
                    )
                except (pa.ArrowInvalid, pa.ArrowTypeError):
                    if not any(pa.types.is_nested(field.type) for field in (old, new)):
                        raise
                    json_columns.add(name)
                    merged.append(pa.field(name, pa.string()))
            schema = pa.schema(merged)

        for name in source.shard_names:
            for row in source.open_shard(name):
                rows.append(row)
                row_size = estimate_row_size(row)
                total_size += row_size
                size += row_size
                if size >= limit:
                    merge_buffer()
                    rows = []
                    size = 0
        if rows:
            merge_buffer()
        return schema, total_size

    def _write_partitioned(self, source: ShardedDataSource, format: str) -> WriteStats:  # noqa: A002
        """Write partitions while preserving one-shot sources during discovery passes."""
        if format != "jsonl" or self.num_shards is None:
            # Schema discovery and automatic partition sizing must see exactly
            # the rows later written, even when the input cannot be reopened.
            # A local spool bounds memory and preserves Python/NumPy row types.
            with tempfile.TemporaryFile(dir="/tmp") as spool:
                return self._write_replayable_partitions(_SpoolSource(source, spool), format)
        return self._write_replayable_partitions(source, format)

    def _write_replayable_partitions(self, source: ShardedDataSource, format: str) -> WriteStats:  # noqa: A002
        """Write a fixed number of partitions from a replayable source."""
        import fsspec

        schema = None
        total_size = None
        if format != "jsonl":
            import pyarrow as pa

            schema, total_size = self._partition_schema(source, pa)
        count = self.num_shards
        if count is None:
            # Stable key routing needs the final bucket count up front. Sources are reopenable;
            # estimate the total in a memory-bounded first pass instead of retaining all rows.
            if total_size is None:
                total_size = sum(
                    estimate_row_size(row) for name in source.shard_names for row in source.open_shard(name)
                )
            count = max((total_size + max(self.max_shard_size, 1) - 1) // max(self.max_shard_size, 1), 1)
        fs, path = fsspec.core.url_to_fs(self.output_path)
        suffix = "." + format
        if format == "jsonl":
            suffix += ".gz" if self.compression == "gzip" else ""
        else:
            import pyarrow as pa
            import pyarrow.ipc as ipc
            import pyarrow.parquet as pq

            options = ipc.IpcWriteOptions(compression=self.compression) if format == "arrow" else None
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, (".jsonl", ".jsonl.gz") if format == "jsonl" else suffix)
        stats = WriteStats()
        buffers = [[] for _ in range(count)]
        sizes = [0] * count
        writers = {}
        paths = [f"{path}/shard-{index:05d}{suffix}" for index in range(count)]
        buffer_limit = max(self.max_shard_size // count, 1)

        with ExitStack() as stack:

            def flush(index: int, final: bool = False):
                rows = buffers[index]
                if not rows and (index in writers or not final):
                    return
                if format == "jsonl":
                    if index not in writers:
                        handle = stack.enter_context(fs.open(paths[index], "wb"))
                        if self.compression == "gzip":
                            import gzip

                            handle = stack.enter_context(gzip.GzipFile(fileobj=handle, mode="wb"))
                        writers[index] = handle
                    for row in rows:
                        encoded = json.dumps(row, ensure_ascii=False, default=_json_default) + "\n"
                        writers[index].write(encoded.encode("utf-8"))
                else:
                    table = _rows_to_arrow_table(rows, pa, schema=schema)
                    if index not in writers:
                        handle = stack.enter_context(fs.open(paths[index], "wb"))
                        if format == "parquet":
                            writer = pq.ParquetWriter(handle, table.schema, compression=self.compression)
                        else:
                            writer = ipc.new_file(handle, table.schema, options=options)
                        writers[index] = stack.enter_context(writer)
                    if format == "parquet":
                        writers[index].write_table(
                            table,
                            row_group_size=_parquet_row_group_size(
                                rows, sizes[index], self.row_group_size, self.row_group_target_bytes
                            ),
                        )
                    else:
                        writers[index].write_table(table)
                buffers[index] = []
                sizes[index] = 0

            for name in source.shard_names:
                for row in source.open_shard(name):
                    if self.shard_column is not None:
                        key = json.dumps(row[self.shard_column], sort_keys=True, default=_json_default).encode()
                        index = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % count
                    else:
                        index = stats.num_examples % count
                    buffers[index].append(row)
                    sizes[index] += estimate_row_size(row)
                    stats.num_examples += 1
                    if sizes[index] >= buffer_limit:
                        flush(index)
            for index in range(count):
                flush(index, final=True)
        stats.num_shards = count
        stats.output_paths = [self._shard_uri(name) for name in paths]
        stats.total_bytes = sum(fs.info(name).get("size", 0) for name in paths)
        return stats

    def write(self, source: ShardedDataSource) -> WriteStats:
        """Abstract: walk ``source`` and produce sharded files in this writer's format.

        Args:
            source: :class:`ShardedDataSource` whose rows are streamed
                out and grouped into shards.

        Returns:
            WriteStats: Counts (rows, shards, bytes) and the list of
            files produced.

        Raises:
            NotImplementedError: Always, in the base class. Subclasses
                must override.
        """
        raise NotImplementedError


class ParquetWriter(DatasetWriter):
    """Apache Parquet writer that produces sharded ``.parquet`` files via PyArrow.

    Buffers rows in memory and flushes to a fresh ``shard-NNNNN.parquet``
    file when the rough byte estimate exceeds
    :attr:`max_shard_size`. Output paths are passed through ``fsspec``
    so cloud URIs (``s3://``, ``gs://``) work transparently.
    Compression defaults to ``"snappy"`` when not set, matching the
    Parquet ecosystem norm.
    """

    def write(self, source: ShardedDataSource) -> WriteStats:
        """Stream rows from ``source`` into one or more Parquet shards.

        Builds a row buffer, periodically converting it to a PyArrow
        table and writing to disk via :func:`pyarrow.parquet.write_table`.
        Uses the rough length of ``str(example)`` as a size estimate
        — intentionally cheap, intentionally approximate.

        Args:
            source: :class:`ShardedDataSource` whose rows are
                serialised and grouped into shards.

        Returns:
            WriteStats: Aggregated stats about the produced files.
        """
        import fsspec  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        if self.num_shards is not None or self.shard_column is not None:
            return self._write_partitioned(source, "parquet")
        fs, path = fsspec.core.url_to_fs(self.output_path)
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, ".parquet")

        stats = WriteStats()
        current_shard = 0
        current_rows = []
        current_size = 0

        def flush_shard():
            """Inline closure: serialise the buffered rows to a Parquet shard.

            Captures ``self``, ``fs``, ``path``, ``pa``/``pq``,
            ``stats``, and the rolling buffer state (via ``nonlocal``)
            from the enclosing :meth:`write` scope. Builds an
            in-memory PyArrow table from the buffered row dicts,
            writes it through ``fsspec`` to ``shard-NNNNN.parquet``,
            updates :class:`WriteStats`, and rolls the buffer/index
            counters. A no-op when the buffer is empty so a final
            ``flush_shard()`` after iteration is idempotent.
            """
            nonlocal current_rows, current_size, current_shard

            if not current_rows:
                return

            if current_rows:
                table = _rows_to_arrow_table(current_rows, pa, use_fixed_size_lists=False)
                # Bound the row group so the loader's per-row decode and its K-group pool stay
                # bounded; see DEFAULT_ROW_GROUP_TARGET_BYTES.
                row_group_size = _parquet_row_group_size(
                    current_rows, current_size, self.row_group_size, self.row_group_target_bytes
                )

                shard_path = f"{path}/shard-{current_shard:05d}.parquet"
                with fs.open(shard_path, "wb") as f:
                    pq.write_table(table, f, compression=self.compression, row_group_size=row_group_size)

                shard_info = fs.info(shard_path)
                stats.total_bytes += shard_info.get("size", 0)
                stats.output_paths.append(self._shard_uri(shard_path))
                stats.num_shards += 1

            current_rows = []
            current_size = 0
            current_shard += 1

        for shard_name in source.shard_names:
            for example in source.open_shard(shard_name):
                current_rows.append(example)
                current_size += estimate_row_size(example)
                stats.num_examples += 1

                if current_size >= self.max_shard_size:
                    flush_shard()

        flush_shard()

        logger.info(f"Wrote {stats.num_examples} examples to {stats.num_shards} Parquet shards")
        return stats


class ArrowWriter(DatasetWriter):
    """Apache Arrow IPC (Feather) writer that produces sharded ``.arrow`` files.

    Like :class:`ParquetWriter` but writes the row buffers using
    :func:`pyarrow.ipc.new_file`, which is lossless for arbitrary
    Arrow types and faster to load back via memory mapping at the
    cost of larger on-disk size. Supports ``fsspec`` URIs so cloud
    targets work without code changes.
    """

    def write(self, source: ShardedDataSource) -> WriteStats:
        """Stream rows from ``source`` into one or more Arrow IPC shards.

        Args:
            source: :class:`ShardedDataSource` whose rows are buffered
                and flushed to sharded Arrow files.

        Returns:
            WriteStats: Aggregated stats about the produced files.
        """
        import fsspec  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow.ipc as ipc  # pyright: ignore[reportMissingTypeStubs]

        if self.num_shards is not None or self.shard_column is not None:
            return self._write_partitioned(source, "arrow")
        options = ipc.IpcWriteOptions(compression=self.compression)
        fs, path = fsspec.core.url_to_fs(self.output_path)
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, ".arrow")

        stats = WriteStats()
        current_shard = 0
        current_rows = []
        current_size = 0

        def flush_shard():
            """Inline closure: serialise the buffered rows to a single Arrow IPC shard.

            Mirrors :meth:`ParquetWriter.write`'s flush helper: builds
            a PyArrow table from the buffer, writes it through
            :func:`pyarrow.ipc.new_file` to a fresh
            ``shard-NNNNN.arrow`` file via ``fsspec``, updates
            :class:`WriteStats`, and rolls the buffer/index counters.
            No-op on empty buffer.
            """
            nonlocal current_rows, current_size, current_shard

            if not current_rows:
                return

            table = _rows_to_arrow_table(current_rows, pa, use_fixed_size_lists=False)

            shard_path = f"{path}/shard-{current_shard:05d}.arrow"
            with fs.open(shard_path, "wb") as f:
                writer = ipc.new_file(f, table.schema, options=options)
                writer.write_table(table)
                writer.close()

            shard_info = fs.info(shard_path)
            stats.total_bytes += shard_info.get("size", 0)
            stats.output_paths.append(self._shard_uri(shard_path))
            stats.num_shards += 1

            current_rows = []
            current_size = 0
            current_shard += 1

        for shard_name in source.shard_names:
            for example in source.open_shard(shard_name):
                current_rows.append(example)
                current_size += estimate_row_size(example)
                stats.num_examples += 1

                if current_size >= self.max_shard_size:
                    flush_shard()

        flush_shard()

        logger.info(f"Wrote {stats.num_examples} examples to {stats.num_shards} Arrow shards")
        return stats


class JsonlWriter(DatasetWriter):
    """JSON-Lines writer that produces sharded ``.jsonl`` (or ``.jsonl.gz``) files.

    Each row is serialised with :func:`json.dumps` (UTF-8, no ASCII
    escaping) and written one-per-line. Optional ``gzip`` compression
    appends ``.gz`` to the filename. Cloud targets are supported via
    ``fsspec``. Despite being the least efficient on-disk
    representation, JSONL is convenient for human inspection and
    cross-tool interchange.
    """

    def write(self, source: ShardedDataSource) -> WriteStats:
        """Stream rows from ``source`` into one or more JSONL shards.

        Args:
            source: :class:`ShardedDataSource` whose rows are
                serialised line-by-line.

        Returns:
            WriteStats: Aggregated stats about the produced files;
            paths reflect the ``.gz`` suffix when gzip compression is
            in effect.
        """
        import fsspec  # pyright: ignore[reportMissingTypeStubs]

        if self.num_shards is not None or self.shard_column is not None:
            return self._write_partitioned(source, "jsonl")
        fs, path = fsspec.core.url_to_fs(self.output_path)
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, (".jsonl", ".jsonl.gz"))

        stats = WriteStats()
        current_shard = 0
        current_lines = []
        current_size = 0

        def flush_shard():
            """Inline closure: persist buffered JSON lines as a JSONL shard.

            Joins the buffered already-encoded JSON strings with
            newlines and writes them to ``shard-NNNNN.jsonl`` via
            ``fsspec``. When ``self.compression == "gzip"``, wraps
            the file object with :class:`gzip.GzipFile` and renames
            the path to add ``.gz``. Updates :class:`WriteStats` and
            rolls buffer/index counters.
            """
            nonlocal current_lines, current_size, current_shard

            if not current_lines:
                return

            shard_path = f"{path}/shard-{current_shard:05d}.jsonl"

            if self.compression == "gzip":
                import gzip

                with fs.open(shard_path + ".gz", "wb") as f:
                    with gzip.open(f, "wt") as gz:
                        gz.write("\n".join(current_lines) + "\n")
                shard_path = shard_path + ".gz"
            else:
                with fs.open(shard_path, "w") as f:
                    f.write("\n".join(current_lines) + "\n")

            shard_info = fs.info(shard_path)
            stats.total_bytes += shard_info.get("size", 0)
            stats.output_paths.append(self._shard_uri(shard_path))
            stats.num_shards += 1

            current_lines = []
            current_size = 0
            current_shard += 1

        for shard_name in source.shard_names:
            for example in source.open_shard(shard_name):
                line = json.dumps(example, ensure_ascii=False, default=_json_default)
                current_lines.append(line)
                current_size += len(line)
                stats.num_examples += 1

                if current_size >= self.max_shard_size:
                    flush_shard()

        flush_shard()

        logger.info(f"Wrote {stats.num_examples} examples to {stats.num_shards} JSONL shards")
        return stats


def create_writer(
    output_path: str,
    format: str = "parquet",  # noqa:A002
    max_shard_size: str | int = "500MB",
    num_shards: int | None = None,
    compression: str | None = None,
    overwrite: bool = False,
    shard_column: str | None = None,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> DatasetWriter:
    """Build the appropriate :class:`DatasetWriter` for a given format string.

    Resolves the human-readable size cap via :func:`parse_size` and
    constructs the matching subclass. Defaults to ``snappy``
    compression for Parquet (matching the ecosystem norm) and leaves
    the other formats' compression at the caller's choice.

    Args:
        output_path: Filesystem path or fsspec URI for the output
            directory.
        format: Container format — one of ``"parquet"``, ``"arrow"``,
            ``"jsonl"``.
        max_shard_size: Soft cap on per-shard byte size; accepts the
            same syntax as :func:`parse_size`.
        num_shards: Optional fixed shard count; overrides the
            size-based rotation.
        compression: Codec name forwarded to the writer; semantics
            depend on the format. ``None`` lets each writer pick its
            sensible default.
        overwrite: Whether existing shards may be replaced.
        shard_column: Optional column used for deterministic hash partitioning;
            ``None`` uses round-robin routing when ``num_shards`` is set.
        row_group_size: Parquet only: explicit rows per row group; ``None``
            derives it from ``row_group_target_bytes``.
        row_group_target_bytes: Parquet only: target uncompressed bytes per row
            group used when ``row_group_size`` is ``None``.

    Returns:
        DatasetWriter: A configured :class:`ParquetWriter`,
        :class:`ArrowWriter`, or :class:`JsonlWriter` instance.

    Raises:
        ValueError: When ``format`` is not one of the supported values.
    """
    max_size_bytes = parse_size(max_shard_size)

    if format == "parquet":
        return ParquetWriter(
            output_path=output_path,
            max_shard_size=max_size_bytes,
            num_shards=num_shards,
            compression=compression or "snappy",
            overwrite=overwrite,
            shard_column=shard_column,
            row_group_size=row_group_size,
            row_group_target_bytes=row_group_target_bytes,
        )
    elif format == "arrow":
        return ArrowWriter(
            output_path=output_path,
            max_shard_size=max_size_bytes,
            num_shards=num_shards,
            compression=compression,
            overwrite=overwrite,
            shard_column=shard_column,
        )
    elif format == "jsonl":
        return JsonlWriter(
            output_path=output_path,
            max_shard_size=max_size_bytes,
            num_shards=num_shards,
            compression=compression,
            overwrite=overwrite,
            shard_column=shard_column,
        )
    else:
        raise ValueError(f"Unsupported format: {format}")


class SaveStage(BaseStage):
    """Pipeline stage that persists each dataset and optionally uploads it to the Hub.

    For every entry in the rolling source dict, the stage resolves the
    output location (per-dataset :attr:`DatasetConfig.save_path` if
    set, else ``output_dir/<dataset_name>``), constructs an appropriate
    :class:`DatasetWriter` via :func:`create_writer`, runs it, and
    records counts as stage metrics. When :attr:`SaveStageConfig.push_to_hub`
    is enabled it forwards the produced shards to the configured
    HuggingFace Hub repo via :class:`huggingface_hub.HfApi`. Save is a
    side-effect-only stage — the input data dict is returned unchanged
    so further stages can chain after it.
    """

    def __init__(self, config: SaveStageConfig | None = None):
        """Capture the save configuration and prime the base stage.

        Args:
            config: :class:`SaveStageConfig` controlling output
                directory, format, sharding, compression, overwrite,
                and Hub upload behaviour. Defaulted to a fresh
                :class:`SaveStageConfig` when ``None`` so the stage
                is constructible without arguments in tests.
        """
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or SaveStageConfig()

    @property
    def name(self) -> str:
        """Stage identifier used in metric and log namespaces.

        Returns:
            str: The constant string ``"save"``.
        """
        return "save"

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, ShardedDataSource]:
        """Persist every dataset in ``data`` according to the configured save policy.

        For each ``(name, source)`` pair, looks up the matching
        :class:`DatasetConfig` on the context to honour per-dataset
        overrides (``save_path``, ``save_format``), constructs the
        right writer, runs it, and records ``"<name>_save_path"``,
        ``"<name>_num_examples"``, and ``"<name>_num_shards"`` as
        stage metrics. When the stage is disabled the data dict is
        returned unchanged so callers can chain saves conditionally.

        Args:
            data: Rolling ``{dataset_name: ShardedDataSource}`` dict
                from the previous stage.
            context: Shared pipeline context whose
                :class:`PipelineConfig` is consulted for per-dataset
                overrides.

        Returns:
            dict[str, ShardedDataSource]: ``data`` itself, unchanged
            — saving is a pure side effect.
        """
        if not self._stage_config.enabled:
            return data

        for ds_name, source in data.items():
            ds_config = context.config.get_dataset_by_name(ds_name)

            # Determine save path (per-dataset or global)
            save_path = None
            save_format = self._stage_config.format

            if ds_config is not None:
                save_path = ds_config.save_path
                if ds_config.save_format:
                    save_format = ds_config.save_format

            if save_path is None:
                save_path = f"{self._stage_config.output_dir}/{ds_name}"

            writer = create_writer(
                output_path=save_path,
                format=save_format,
                max_shard_size=self._stage_config.max_shard_size,
                num_shards=(
                    ds_config.num_shards
                    if ds_config is not None and ds_config.num_shards is not None
                    else self._stage_config.num_shards
                ),
                compression=self._stage_config.compression,
                overwrite=self._stage_config.overwrite,
                shard_column=ds_config.shard_column if ds_config is not None else None,
                row_group_size=getattr(self._stage_config, "row_group_size", None),
                row_group_target_bytes=getattr(
                    self._stage_config, "row_group_target_bytes", DEFAULT_ROW_GROUP_TARGET_BYTES
                ),
            )

            stats = writer.write(source)
            logger.info(f"Saved dataset '{ds_name}' to {save_path}")
            self._update_metric(f"{ds_name}_save_path", save_path)
            self._update_metric(f"{ds_name}_num_examples", stats.num_examples)
            self._update_metric(f"{ds_name}_num_shards", stats.num_shards)

            if self._stage_config.push_to_hub and self._stage_config.hub_repo_id:
                self._push_to_hub(save_path, ds_name, stats)

        return data

    def _push_to_hub(self, local_path: str, ds_name: str, stats: WriteStats):
        """Upload every produced shard to the configured Hub dataset repo.

        Idempotently creates the destination repo (with the configured
        privacy flag) and then uploads each entry in
        ``stats.output_paths`` under ``<ds_name>/<filename>``.
        Gracefully no-ops on missing optional dependency
        (``huggingface_hub``) and logs (rather than raises) on upload
        errors so a Hub outage does not lose the local artefacts.

        Args:
            local_path: Local base path of the saved dataset (purely
                informational; the upload itself is driven from
                ``stats.output_paths``).
            ds_name: Dataset name used as the in-repo directory prefix.
            stats: :class:`WriteStats` whose ``output_paths`` lists the
                files to upload.
        """
        try:
            from eformer.paths import ePath
            from huggingface_hub import HfApi

            api = HfApi(token=self._stage_config.hub_token)
            repo_id = self._stage_config.hub_repo_id

            api.create_repo(
                repo_id=repo_id,
                repo_type="dataset",
                private=self._stage_config.hub_private,
                exist_ok=True,
            )

            if stats.output_paths is None:
                logger.warning("No output paths to upload")
                return
            for file_path in stats.output_paths:
                if "://" in str(file_path):
                    # Remote shard (gs://, s3://, ...): upload_file would treat
                    # the URI as a local path and FileNotFoundError; stream it
                    # through fsspec instead.
                    import fsspec  # pyright: ignore[reportMissingTypeStubs]

                    with fsspec.open(file_path, "rb") as fobj:
                        api.upload_file(
                            path_or_fileobj=fobj,
                            path_in_repo=f"{ds_name}/{ePath(file_path).name}",
                            repo_id=repo_id,
                            repo_type="dataset",
                        )
                else:
                    api.upload_file(
                        path_or_fileobj=file_path,
                        path_in_repo=f"{ds_name}/{ePath(file_path).name}",
                        repo_id=repo_id,
                        repo_type="dataset",
                    )

            logger.info(f"Pushed dataset '{ds_name}' to Hub: {repo_id}")

        except ImportError:
            logger.warning("huggingface_hub not installed, skipping Hub upload")
        except Exception as e:
            logger.error(f"Failed to push to Hub: {e}")


def save_dataset(
    source: ShardedDataSource,
    output_path: str,
    format: str = "parquet",  # noqa:A002
    max_shard_size: str | int = "500MB",
    num_shards: int | None = None,
    compression: str | None = None,
    overwrite: bool = False,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> WriteStats:
    """One-call helper: write a sharded source to disk without setting up a pipeline.

    Constructs the appropriate :class:`DatasetWriter` via
    :func:`create_writer` and runs it. Convenient for scripts that
    have already built a :class:`ShardedDataSource` (often after some
    transforms) and just need to persist it.

    Args:
        source: :class:`ShardedDataSource` to write.
        output_path: Filesystem path or fsspec URI for the output
            directory.
        format: Container format — ``"parquet"``, ``"arrow"``, or
            ``"jsonl"``.
        max_shard_size: Soft size cap per shard; same syntax as
            :func:`parse_size`.
        num_shards: Optional fixed shard count; overrides
            ``max_shard_size``.
        compression: Codec name forwarded to the writer.
        overwrite: Whether existing shards may be replaced.
        row_group_size: Parquet only: explicit rows per row group.
        row_group_target_bytes: Parquet only: target uncompressed bytes per
            row group when ``row_group_size`` is ``None``.

    Returns:
        WriteStats: Aggregated statistics (rows, shards, bytes,
        produced paths).
    """
    writer = create_writer(
        output_path=output_path,
        format=format,
        max_shard_size=max_shard_size,
        num_shards=num_shards,
        compression=compression,
        overwrite=overwrite,
        row_group_size=row_group_size,
        row_group_target_bytes=row_group_target_bytes,
    )
    return writer.write(source)


def save_iterator(
    iterator: "Iterator[dict]",
    output_path: str,
    format: str = "parquet",  # noqa:A002
    max_shard_size: str | int = "500MB",
    compression: str | None = None,
    overwrite: bool = False,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> WriteStats:
    """Persist an arbitrary iterator-of-rows by adapting it as a single-shard source.

    Wraps the input iterator into a degenerate :class:`ShardedDataSource`
    with one synthetic shard, then defers to :func:`save_dataset`.
    Useful when callers have a plain Python generator they want to
    persist without rebuilding it as a real sharded source.

    Args:
        iterator: Iterator yielding row dicts; consumed once.
        output_path: Filesystem path or fsspec URI for the output
            directory.
        format: Container format — ``"parquet"``, ``"arrow"``, or
            ``"jsonl"``.
        max_shard_size: Soft size cap per shard; same syntax as
            :func:`parse_size`.
        compression: Codec name forwarded to the writer.
        overwrite: Whether existing shards may be replaced.
        row_group_size: Parquet only: explicit rows per row group.
        row_group_target_bytes: Parquet only: target uncompressed bytes per
            row group when ``row_group_size`` is ``None``.

    Returns:
        WriteStats: Aggregated statistics from the underlying
        :func:`save_dataset` call.
    """

    # Wrap iterator as a simple sharded source
    class IteratorSource(ShardedDataSource[dict]):
        """Local adapter that exposes a plain iterator as a single-shard sharded source.

        Defined inside :func:`save_iterator` because it is purely an
        implementation detail of the helper — the only consumer is
        :func:`save_dataset` immediately below. Reports a single
        synthetic shard named ``"shard_0"`` and forwards
        :meth:`open_shard` to the captured iterator (which therefore
        gets consumed exactly once).
        """

        def __init__(self, it):
            """Capture the iterator that backs the synthetic shard.

            Args:
                it: Iterator of row dicts. The adapter does not copy
                    or duplicate it; iterating the source once
                    exhausts it.
            """
            self._it = it

        @property
        def shard_names(self):
            """Single-element shard list satisfying the protocol.

            Returns:
                list[str]: ``["shard_0"]`` — the only shard the
                adapter exposes.
            """
            return ["shard_0"]

        def num_shards(self):
            """Constant shard count — this adapter is single-shard by construction.

            Returns:
                int: Always ``1``.
            """
            return 1

        def open_shard(self, shard_name):
            """Return the wrapped iterator regardless of which shard was requested.

            ``shard_name`` is ignored because only one synthetic shard
            exists. The iterator is returned as-is and is consumed in
            place by the caller.

            Args:
                shard_name: Ignored.

            Returns:
                Iterator: The wrapped row iterator.
            """
            return self._it

    source = IteratorSource(iterator)
    return save_dataset(
        source,
        output_path,
        format,
        max_shard_size,
        compression=compression,
        overwrite=overwrite,
        row_group_size=row_group_size,
        row_group_target_bytes=row_group_target_bytes,
    )
