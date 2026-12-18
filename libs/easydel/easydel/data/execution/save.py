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

"""Save stage and sharded dataset writers (Parquet, Arrow IPC, JSONL)."""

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
DEFAULT_ROW_GROUP_TARGET_BYTES = 64 * 1024 * 1024


class _SpoolSource(ShardedDataSource[dict]):
    """Replay trusted in-process rows from a temporary file without retaining them in RAM."""

    def __init__(self, source: ShardedDataSource, spool: tp.BinaryIO):
        self._spool = spool
        for name in source.shard_names:
            for row in source.open_shard(name):
                pickle.dump(row, spool, protocol=pickle.HIGHEST_PROTOCOL)

    @property
    def shard_names(self) -> tuple[str]:
        return ("spool",)

    def num_shards(self) -> int:
        return 1

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        if shard_name != "spool":
            raise KeyError(shard_name)
        self._spool.seek(0)
        while True:
            try:
                yield pickle.load(self._spool)
            except EOFError:
                return


class _IteratorSource(ShardedDataSource[dict]):
    """Single-shard adapter exposing a plain iterator as a :class:`ShardedDataSource`."""

    def __init__(self, iterator: Iterator[dict]):
        self._it = iterator

    @property
    def shard_names(self) -> list[str]:
        return ["shard_0"]

    def num_shards(self) -> int:
        return 1

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        del shard_name
        return self._it


def _json_default(value: tp.Any) -> tp.Any:
    if isinstance(value, bytes | bytearray):
        return bytes(value).decode("utf-8", errors="replace")
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_encode_metadata_value(value: tp.Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _contains_nested_metadata(values: tp.Iterable[tp.Any]) -> bool:
    for value in values:
        if isinstance(value, dict):
            return True
        if isinstance(value, list | tuple) and any(isinstance(item, dict | list | tuple) for item in value):
            return True
    return False


def _row_keys(rows: list[dict[str, tp.Any]]) -> list[str]:
    return list(dict.fromkeys(key for row in rows for key in row.keys()))


def _try_fixed_size_numeric_list(values: list[tp.Any], pa: tp.Any) -> tp.Any | None:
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


def _rows_to_arrow_table(
    rows: list[dict[str, tp.Any]],
    pa: tp.Any,
    schema: tp.Any = None,
    use_fixed_size_lists: bool = True,
) -> tp.Any:
    """Build an Arrow table while keeping token arrays typed and nested metadata schema-stable."""
    if schema is not None:
        columns = []
        for col_field in schema:
            values = [row.get(col_field.name) for row in rows]
            if pa.types.is_string(col_field.type):
                values = [_json_encode_metadata_value(value) for value in values]
            columns.append(pa.array(values, type=col_field.type))
        return pa.Table.from_arrays(columns, schema=schema)

    columns = {}
    for key in _row_keys(rows):
        values = [row.get(key) for row in rows]
        if key in _JSON_ENCODED_ARROW_COLUMNS:
            columns[key] = pa.array([_json_encode_metadata_value(value) for value in values], type=pa.string())
            continue

        fixed_size_column = _try_fixed_size_numeric_list(values, pa)
        if fixed_size_column is not None:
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


def estimate_row_size(value: tp.Any) -> int:
    """Cheaply approximate the serialized byte footprint of a row value."""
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
        if isinstance(value[0], int | float | bool):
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
    """Convert a byte count or human-readable size string (e.g. ``"500MB"``) to bytes."""
    if isinstance(size, int):
        return size
    size = size.strip().upper()
    for unit, multiplier in (("TB", 1024**4), ("GB", 1024**3), ("MB", 1024**2), ("KB", 1024), ("B", 1)):
        if size.endswith(unit):
            return int(float(size[: -len(unit)].strip()) * multiplier)
    return int(size)


@dataclass
class WriteStats:
    """Summary returned by :class:`DatasetWriter` after persisting shards."""

    num_examples: int = 0
    num_shards: int = 0
    total_bytes: int = 0
    output_paths: list[str] = field(default_factory=list)


def _parquet_row_group_size(rows: list, approx_bytes: int, row_group_size: int | None, target_bytes: int) -> int:
    if row_group_size is not None:
        return int(row_group_size)
    if not rows:
        return 1
    return max(1, int(target_bytes) // max(1, approx_bytes // len(rows)))


class DatasetWriter:
    """Base sharded dataset writer sharing directory preparation, buffering, and partitioning.

    Format subclasses (:class:`ParquetWriter`, :class:`ArrowWriter`, :class:`JsonlWriter`)
    provide format metadata and :meth:`_write_shard_file` hooks while inheriting the shared
    size-bounded streaming loop and hash/round-robin partitioned writer.
    """

    _format_name: str | None = None
    _file_suffix: str = ""
    _stale_suffixes: str | tuple[str, ...] = ""
    _log_label: str = ""

    def __init__(
        self,
        output_path: str,
        max_shard_size: int = 500 * 1024 * 1024,
        num_shards: int | None = None,
        compression: str | None = None,
        overwrite: bool = False,
        shard_column: str | None = None,
        row_group_size: int | None = None,
        row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
    ):
        """Configure sharding, compression, overwrite, and Parquet row-group parameters."""
        if num_shards is not None and num_shards < 1:
            raise ValueError("num_shards must be positive")
        if row_group_size is not None and int(row_group_size) < 1:
            raise ValueError(f"row_group_size must be >= 1 when set (got {row_group_size}).")
        if int(row_group_target_bytes) < 1:
            raise ValueError(f"row_group_target_bytes must be >= 1 (got {row_group_target_bytes}).")
        self.output_path = output_path
        self.max_shard_size = max_shard_size
        self.num_shards = num_shards
        self.row_group_size = None if row_group_size is None else int(row_group_size)
        self.row_group_target_bytes = int(row_group_target_bytes)
        self.compression = compression
        self.overwrite = overwrite
        self.shard_column = shard_column

    def _prepare_output_dir(self, fs, path: str, suffix: str | tuple[str, ...]) -> None:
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
        _fs, root = __import__("fsspec").core.url_to_fs(self.output_path)
        root = str(root).rstrip("/")
        rel = str(path_in_fs)
        if rel.startswith(root):
            rel = rel[len(root) :].lstrip("/")
        return f"{self.output_path.rstrip('/')}/{rel}"

    def _prepare_format_state(self) -> tp.Any:
        return None

    def _shard_path(self, base_path: str, shard_index: int) -> str:
        return f"{base_path}/shard-{shard_index:05d}{self._file_suffix}"

    def _buffer_row(self, example: dict) -> tuple[tp.Any, int]:
        return example, estimate_row_size(example)

    def _write_shard_file(
        self,
        fs: tp.Any,
        shard_path: str,
        items: list[tp.Any],
        approx_bytes: int,
        state: tp.Any,
    ) -> str:
        raise NotImplementedError

    def _partition_schema(self, source: ShardedDataSource, pa: tp.Any) -> tuple[tp.Any, int]:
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
        if format != "jsonl" or self.num_shards is None:
            # Spool to disk so schema discovery / sizing sees the exact rows even for one-shot sources.
            with tempfile.TemporaryFile(dir="/tmp") as spool:
                return self._write_replayable_partitions(_SpoolSource(source, spool), format)
        return self._write_replayable_partitions(source, format)

    def _write_replayable_partitions(self, source: ShardedDataSource, format: str) -> WriteStats:  # noqa: A002
        import fsspec

        pa: tp.Any = None
        ipc: tp.Any = None
        pq: tp.Any = None
        options: tp.Any = None
        schema = None
        total_size = None
        if format != "jsonl":
            import pyarrow as pa
            import pyarrow.ipc as ipc
            import pyarrow.parquet as pq

            options = ipc.IpcWriteOptions(compression=self.compression) if format == "arrow" else None
            schema, total_size = self._partition_schema(source, pa)
        count = self.num_shards
        if count is None:
            if total_size is None:
                total_size = sum(
                    estimate_row_size(row) for name in source.shard_names for row in source.open_shard(name)
                )
            count = max((total_size + max(self.max_shard_size, 1) - 1) // max(self.max_shard_size, 1), 1)
        fs, path = fsspec.core.url_to_fs(self.output_path)
        suffix = "." + format + (".gz" if format == "jsonl" and self.compression == "gzip" else "")
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, (".jsonl", ".jsonl.gz") if format == "jsonl" else suffix)
        stats = WriteStats()
        buffers: list[list[dict]] = [[] for _ in range(count)]
        sizes = [0] * count
        writers: dict[int, tp.Any] = {}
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
                        writer = (
                            pq.ParquetWriter(handle, table.schema, compression=self.compression)
                            if format == "parquet"
                            else ipc.new_file(handle, table.schema, options=options)
                        )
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
        """Stream ``source`` into sharded output files and return :class:`WriteStats`."""
        if self._format_name is None:
            raise NotImplementedError
        import fsspec  # pyright: ignore[reportMissingTypeStubs]

        # Validate format-specific options (e.g. Arrow IPC codec) before touching existing files.
        format_state = self._prepare_format_state()
        if self.num_shards is not None or self.shard_column is not None:
            return self._write_partitioned(source, self._format_name)

        fs, path = fsspec.core.url_to_fs(self.output_path)
        fs.makedirs(path, exist_ok=True)
        self._prepare_output_dir(fs, path, self._stale_suffixes or self._file_suffix)

        stats = WriteStats()
        current_shard = 0
        current_items: list[tp.Any] = []
        current_size = 0

        def flush_shard():
            nonlocal current_items, current_size, current_shard
            if not current_items:
                return
            shard_path = self._shard_path(path, current_shard)
            written_path = self._write_shard_file(fs, shard_path, current_items, current_size, format_state)
            stats.total_bytes += fs.info(written_path).get("size", 0)
            stats.output_paths.append(self._shard_uri(written_path))
            stats.num_shards += 1
            current_items = []
            current_size = 0
            current_shard += 1

        for shard_name in source.shard_names:
            for example in source.open_shard(shard_name):
                item, item_size = self._buffer_row(example)
                current_items.append(item)
                current_size += item_size
                stats.num_examples += 1
                if current_size >= self.max_shard_size:
                    flush_shard()

        flush_shard()
        logger.info(f"Wrote {stats.num_examples} examples to {stats.num_shards} {self._log_label} shards")
        return stats


class ParquetWriter(DatasetWriter):
    """Apache Parquet writer producing sharded ``.parquet`` files via PyArrow."""

    _format_name = "parquet"
    _file_suffix = ".parquet"
    _stale_suffixes = ".parquet"
    _log_label = "Parquet"

    def _prepare_format_state(self):
        import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

        return pa, pq

    def _write_shard_file(self, fs, shard_path: str, items: list, approx_bytes: int, state) -> str:
        pa, pq = state
        table = _rows_to_arrow_table(items, pa, use_fixed_size_lists=False)
        row_group_size = _parquet_row_group_size(items, approx_bytes, self.row_group_size, self.row_group_target_bytes)
        with fs.open(shard_path, "wb") as f:
            pq.write_table(table, f, compression=self.compression, row_group_size=row_group_size)
        return shard_path


class ArrowWriter(DatasetWriter):
    """Apache Arrow IPC (Feather) writer producing sharded ``.arrow`` files."""

    _format_name = "arrow"
    _file_suffix = ".arrow"
    _stale_suffixes = ".arrow"
    _log_label = "Arrow"

    def _prepare_format_state(self):
        import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
        import pyarrow.ipc as ipc  # pyright: ignore[reportMissingTypeStubs]

        return pa, ipc, ipc.IpcWriteOptions(compression=self.compression)

    def _write_shard_file(self, fs, shard_path: str, items: list, approx_bytes: int, state) -> str:
        del approx_bytes
        pa, ipc, options = state
        table = _rows_to_arrow_table(items, pa, use_fixed_size_lists=False)
        with fs.open(shard_path, "wb") as f:
            writer = ipc.new_file(f, table.schema, options=options)
            writer.write_table(table)
            writer.close()
        return shard_path


class JsonlWriter(DatasetWriter):
    """JSON-Lines writer producing sharded ``.jsonl`` (or ``.jsonl.gz``) files."""

    _format_name = "jsonl"
    _file_suffix = ".jsonl"
    _stale_suffixes = (".jsonl", ".jsonl.gz")
    _log_label = "JSONL"

    def _buffer_row(self, example: dict) -> tuple[str, int]:
        line = json.dumps(example, ensure_ascii=False, default=_json_default)
        return line, len(line)

    def _write_shard_file(self, fs, shard_path: str, items: list[str], approx_bytes: int, state) -> str:
        del approx_bytes, state
        payload = "\n".join(items) + "\n"
        if self.compression == "gzip":
            import gzip

            shard_path = shard_path + ".gz"
            with fs.open(shard_path, "wb") as f, gzip.open(f, "wt") as gz:
                gz.write(payload)
        else:
            with fs.open(shard_path, "w") as f:
                f.write(payload)
        return shard_path


def create_writer(
    output_path: str,
    format: str = "parquet",  # noqa: A002
    max_shard_size: str | int = "500MB",
    num_shards: int | None = None,
    compression: str | None = None,
    overwrite: bool = False,
    shard_column: str | None = None,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> DatasetWriter:
    """Create a :class:`DatasetWriter` for ``"parquet"``, ``"arrow"``, or ``"jsonl"``."""
    max_size_bytes = parse_size(max_shard_size)
    common = dict(
        output_path=output_path,
        max_shard_size=max_size_bytes,
        num_shards=num_shards,
        overwrite=overwrite,
        shard_column=shard_column,
    )
    if format == "parquet":
        return ParquetWriter(
            **common,
            compression=compression or "snappy",
            row_group_size=row_group_size,
            row_group_target_bytes=row_group_target_bytes,
        )
    if format == "arrow":
        return ArrowWriter(**common, compression=compression)
    if format == "jsonl":
        return JsonlWriter(**common, compression=compression)
    raise ValueError(f"Unsupported format: {format}")


class SaveStage(BaseStage):
    """Pipeline stage that persists each dataset to disk/cloud and optionally uploads to the Hub."""

    def __init__(self, config: SaveStageConfig | None = None):
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or SaveStageConfig()

    @property
    def name(self) -> str:
        return "save"

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, ShardedDataSource]:
        """Persist every dataset in ``data`` according to config and return ``data`` unchanged."""
        if not self._stage_config.enabled:
            return data

        for ds_name, source in data.items():
            ds_config = context.config.get_dataset_by_name(ds_name)
            save_path = ds_config.save_path if ds_config is not None else None
            save_format = (ds_config.save_format if ds_config is not None and ds_config.save_format else None) or (
                self._stage_config.format
            )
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
        del local_path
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
                repo_path = f"{ds_name}/{ePath(file_path).name}"
                if "://" in str(file_path):
                    import fsspec  # pyright: ignore[reportMissingTypeStubs]

                    with fsspec.open(file_path, "rb") as fobj:
                        api.upload_file(
                            path_or_fileobj=fobj,
                            path_in_repo=repo_path,
                            repo_id=repo_id,
                            repo_type="dataset",
                        )
                else:
                    api.upload_file(
                        path_or_fileobj=file_path,
                        path_in_repo=repo_path,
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
    format: str = "parquet",  # noqa: A002
    max_shard_size: str | int = "500MB",
    num_shards: int | None = None,
    compression: str | None = None,
    overwrite: bool = False,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> WriteStats:
    """Write ``source`` to sharded files at ``output_path`` and return :class:`WriteStats`."""
    return create_writer(
        output_path=output_path,
        format=format,
        max_shard_size=max_shard_size,
        num_shards=num_shards,
        compression=compression,
        overwrite=overwrite,
        row_group_size=row_group_size,
        row_group_target_bytes=row_group_target_bytes,
    ).write(source)


def save_iterator(
    iterator: Iterator[dict],
    output_path: str,
    format: str = "parquet",  # noqa: A002
    max_shard_size: str | int = "500MB",
    compression: str | None = None,
    overwrite: bool = False,
    row_group_size: int | None = None,
    row_group_target_bytes: int = DEFAULT_ROW_GROUP_TARGET_BYTES,
) -> WriteStats:
    """Persist an iterator of row dicts by adapting it as a single-shard source."""
    return save_dataset(
        _IteratorSource(iterator),
        output_path,
        format,
        max_shard_size,
        compression=compression,
        overwrite=overwrite,
        row_group_size=row_group_size,
        row_group_target_bytes=row_group_target_bytes,
    )
