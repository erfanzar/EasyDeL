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

"""Row-group-granular global shuffle over Parquet corpora and shared footer-index sidecars."""

from __future__ import annotations

import gzip
import hashlib
import json
import posixpath
import time
import typing as tp

import numpy as np
from ejkernel.loggings import get_logger

from ..core.protocols import ShardInfo
from ..shard_info_cache import _fs_for, _has_discriminator, _stat_key
from .base import _PARQUET_TRANSIENT_IO_ERRORS, ParquetShardedSource

if tp.TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator, Sequence

logger = get_logger(__name__)

__all__ = (
    "DEFAULT_FOOTER_SCAN_WORKERS",
    "DEFAULT_MAX_DECODE_GROUP_BYTES",
    "RowGroupShuffledParquetSource",
    "enumerate_parquet_row_groups",
    "max_row_group_bytes",
    "read_parquet_row_group_rows",
    "read_parquet_row_group_table",
)

DEFAULT_MAX_DECODE_GROUP_BYTES: tp.Final[int] = 2 * 2**30
DEFAULT_FOOTER_SCAN_WORKERS: tp.Final[int] = 32

_DEFAULT_READ_ATTEMPTS = 3
_DEFAULT_READ_BACKOFF = 1.5
_RG_INDEX_VERSION = 1
_SYNTHETIC_SHARD = "rg_shuffled_0"


def _decode_guard_bytes(source: ParquetShardedSource) -> int:
    value = getattr(source, "_max_row_group_bytes", None)
    return DEFAULT_MAX_DECODE_GROUP_BYTES if value is None else int(value)


def _read_attempts(source: ParquetShardedSource) -> int:
    retries = getattr(source, "_max_retries", None)
    return _DEFAULT_READ_ATTEMPTS if retries is None else max(int(retries), 0) + 1


def _read_backoff(source: ParquetShardedSource) -> float:
    delay = getattr(source, "_retry_delay", None)
    return _DEFAULT_READ_BACKOFF if delay is None else float(delay)


def _project_row(columns: list[str] | None, row: dict[str, tp.Any]) -> dict[str, tp.Any]:
    if columns is None:
        return row
    projected: dict[str, tp.Any] = {}
    for column in columns:
        key = column if column in row else column.split(".", 1)[0]
        if key in row and key not in projected:
            projected[key] = row[key]
    return projected


def _is_remote(uri: str) -> bool:
    return "://" in uri and not uri.startswith("file://")


def _sidecar_writer(uri: str, process_index: int | None) -> bool:
    return True if not _is_remote(uri) else process_index in (None, 0)


def _sidecar_uri(base: str, kind: str, files: Sequence[str]) -> str:
    digest = hashlib.sha256("\n".join(sorted(files)).encode()).hexdigest()[:20]
    return f"{base.rstrip('/')}/{kind}_v{_RG_INDEX_VERSION}_{digest}.json.gz"


def _bulk_identities(source: ParquetShardedSource, files: Sequence[str]) -> tuple[dict[str, str], Callable]:
    try:
        fs, _ = _fs_for(files[0], getattr(source, "_storage_options", None))
    except Exception:
        return {}, lambda p: p
    norm = getattr(fs, "_strip_protocol", None) or (lambda p: p)
    out: dict[str, str] = {}
    for parent in sorted({posixpath.dirname(f) for f in files}):
        try:
            listing = fs.ls(parent, detail=True)
        except Exception:
            continue
        for entry in listing:
            try:
                key = _stat_key(entry)
                if _has_discriminator(key):
                    out[norm(entry["name"])] = json.dumps(list(key))
            except Exception:
                continue
    return out, norm


def _read_sidecar(uri: str, storage_options: dict | None, label: str) -> dict:
    try:
        fs, path = _fs_for(uri, storage_options)
        if not fs.exists(path):
            return {}
        with fs.open(path, "rb") as fh:
            payload = json.loads(gzip.decompress(fh.read()))
        if isinstance(payload, dict) and payload.get("version") == _RG_INDEX_VERSION:
            entries = payload.get("entries", {})
            return entries if isinstance(entries, dict) else {}
    except Exception as exc:
        logger.warning("%s sidecar unreadable (%s: %s); rescanning.", label, uri, exc)
    return {}


def _write_sidecar(uri: str, entries: dict, storage_options: dict | None, process_index: int | None, label: str):
    if not _sidecar_writer(uri, process_index):
        logger.info("%s sidecar: shared write left to process 0 (%s).", label, uri)
        return
    try:
        blob = gzip.compress(json.dumps({"version": _RG_INDEX_VERSION, "entries": entries}).encode())
        fs, path = _fs_for(uri, storage_options)
        parent = path.rsplit("/", 1)[0]
        if parent and parent != path:
            try:
                fs.makedirs(parent, exist_ok=True)
            except Exception:
                pass
        with fs.open(path, "wb") as fh:
            fh.write(blob)
        logger.info("%s sidecar written: %s (%d files).", label, uri, len(entries))
    except Exception as exc:
        logger.warning("%s sidecar write failed (%s): %s", label, uri, exc)


def _footer_scan_workers(requested: int | None, n_files: int) -> int:
    workers = DEFAULT_FOOTER_SCAN_WORKERS if requested is None else int(requested)
    return max(1, min(max(workers, 1), n_files))


def _scan_paths_parallel(paths: Sequence[str], fn: Callable[[str], tp.Any], workers: int | None) -> dict:
    paths = list(paths)
    if not paths:
        return {}
    n = _footer_scan_workers(workers, len(paths))
    if n == 1:
        return {p: fn(p) for p in paths}
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=n) as pool:
        return dict(zip(paths, pool.map(fn, paths), strict=True))


def _read_metadata(source: ParquetShardedSource, path: str):
    import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

    attempts = _read_attempts(source)
    for attempt in range(attempts):
        try:
            with source._open_file(path) as handle:
                return pq.ParquetFile(handle).metadata
        except _PARQUET_TRANSIENT_IO_ERRORS:
            if attempt >= attempts - 1:
                raise
            time.sleep(_read_backoff(source) * (attempt + 1))
    raise RuntimeError("unreachable")  # pragma: no cover


def _scan_one_file(source: ParquetShardedSource, path: str) -> list[list[int]]:
    md = _read_metadata(source, path)
    return [[rg, int(md.row_group(rg).num_rows)] for rg in range(md.num_row_groups) if md.row_group(rg).num_rows > 0]


def _biggest_group_bytes(source: ParquetShardedSource, path: str) -> int:
    md = _read_metadata(source, path)
    return max((int(md.row_group(rg).total_byte_size) for rg in range(md.num_row_groups)), default=0)


def _cached_per_file_scan(
    source: ParquetShardedSource,
    files: list[str],
    *,
    kind: str,
    value_key: str,
    scan: Callable[[str], tp.Any],
    cache_dir: str | None,
    process_index: int | None,
    scan_workers: int | None,
) -> dict[str, tp.Any]:
    if not cache_dir:
        return _scan_paths_parallel(files, scan, scan_workers)

    storage_options = getattr(source, "_storage_options", None)
    identities, norm = _bulk_identities(source, files)
    uri = _sidecar_uri(cache_dir, kind, files)
    cached = _read_sidecar(uri, storage_options, kind)

    values: dict[str, tp.Any] = {}
    entries: dict[str, dict] = {}
    to_scan: list[str] = []
    for path in files:
        ident = identities.get(norm(path))
        hit = cached.get(path)
        if ident is not None and isinstance(hit, dict) and hit.get("identity") == ident and value_key in hit:
            values[path] = hit[value_key]
            entries[path] = hit
        else:
            to_scan.append(path)

    if not to_scan:
        logger.info("%s sidecar: HIT, %d files, footer scan skipped.", kind, len(files))
        return values

    logger.info(
        "%s sidecar: scanning %d/%d files (cache %s).",
        kind,
        len(to_scan),
        len(files),
        "MISS" if len(to_scan) == len(files) else "partial",
    )
    scanned = _scan_paths_parallel(to_scan, scan, scan_workers)
    for path in to_scan:
        values[path] = scanned[path]
        ident = identities.get(norm(path))
        if ident is not None:
            entries[path] = {"identity": ident, value_key: scanned[path]}
    _write_sidecar(uri, entries, storage_options, process_index, kind)
    return values


def enumerate_parquet_row_groups(
    source: ParquetShardedSource,
    *,
    cache_dir: str | None = None,
    process_index: int | None = None,
    scan_workers: int | None = None,
) -> list[tuple[str, int, int]]:
    """Enumerate non-empty ``(path, row_group, num_rows)`` triples in file order from footers."""
    files = list(source._files)
    scanned = _cached_per_file_scan(
        source,
        files,
        kind="rg_index",
        value_key="groups",
        scan=lambda p: _scan_one_file(source, p),
        cache_dir=cache_dir if cache_dir is not None else getattr(source, "_metadata_cache_dir", None),
        process_index=process_index if process_index is not None else getattr(source, "_process_index", None),
        scan_workers=scan_workers if scan_workers is not None else getattr(source, "_footer_scan_workers", None),
    )
    return [(path, int(rg), int(rows)) for path in files for rg, rows in scanned[path]]


def max_row_group_bytes(
    source: ParquetShardedSource,
    files: Sequence[str],
    *,
    cache_dir: str | None = None,
    process_index: int | None = None,
    scan_workers: int | None = None,
) -> dict[str, int]:
    """Return ``{path: largest row-group total_byte_size}`` using the sidecar cache when enabled."""
    files = list(files)
    if not files:
        return {}
    scanned = _cached_per_file_scan(
        source,
        files,
        kind="rg_bytes",
        value_key="max_bytes",
        scan=lambda p: _biggest_group_bytes(source, p),
        cache_dir=cache_dir if cache_dir is not None else getattr(source, "_metadata_cache_dir", None),
        process_index=process_index if process_index is not None else getattr(source, "_process_index", None),
        scan_workers=scan_workers if scan_workers is not None else getattr(source, "_footer_scan_workers", None),
    )
    return {path: int(scanned[path]) for path in files}


def _check_group_size(source: ParquetShardedSource, pf, path: str, row_group: int) -> None:
    limit = _decode_guard_bytes(source)
    if limit > 0:
        nbytes = int(pf.metadata.row_group(row_group).total_byte_size)
        if nbytes > limit:
            raise MemoryError(
                f"Row group {row_group} of {path} is {nbytes / 2**30:.2f} GiB (> max_row_group_bytes={limit}); "
                "decoding it whole risks the host. Rewrite the file with a smaller row_group_size or raise "
                "max_row_group_bytes on the source."
            )


def _readable_columns(source: ParquetShardedSource, pf) -> list[str] | None:
    columns = source._columns
    if columns is None:
        return None
    available = set(pf.schema_arrow.names)
    return [c for c in columns if c.split(".", 1)[0] in available] or None


def _retrying_group_read(source, path: str, row_group: int, expected_rows, parquet_file, decode):
    import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

    attempts = _read_attempts(source)
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            if parquet_file is not None and attempt == 0:
                result, n = decode(parquet_file)
            else:
                with source._open_file(path) as handle:
                    result, n = decode(pq.ParquetFile(handle))
            if expected_rows is not None and n != expected_rows:
                raise RuntimeError(
                    f"Row group {row_group} of {path} read {n} rows but metadata promised {expected_rows}; "
                    "the file changed since indexing and seek arithmetic would silently misalign. "
                    "Rebuild the source."
                )
            return result
        except _PARQUET_TRANSIENT_IO_ERRORS as exc:
            last_exc = exc
            logger.warning(f"transient read error on {path} rg={row_group} (attempt {attempt + 1}): {exc!r}")
            if attempt < attempts - 1:
                time.sleep(_read_backoff(source) * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _decode_row_group_table(source: ParquetShardedSource, pf, path: str, row_group: int):
    _check_group_size(source, pf, path, row_group)
    read_columns = _readable_columns(source, pf)
    try:
        table = pf.read_row_group(row_group, columns=read_columns)
        if read_columns is not None and table.num_columns == 0 and table.num_rows > 0:
            raise RuntimeError(f"Projected read of {path} rg={row_group} returned 0 columns for {table.num_rows} rows.")
        return table, read_columns is None and source._columns is not None
    except Exception as exc:
        if source._columns is not None and source._is_nested_projection_error(exc):
            source._warn_projection_fallback_once()
            return pf.read_row_group(row_group), True
        raise


def read_parquet_row_group_table(
    source: ParquetShardedSource,
    path: str,
    row_group: int,
    expected_rows: int | None = None,
    parquet_file=None,
):
    """Read one row group as ``(Arrow Table, needs_row_projection)`` with guard and retries."""

    def _decode(pf):
        table, needs_proj = _decode_row_group_table(source, pf, path, row_group)
        return (table, needs_proj), table.num_rows

    return _retrying_group_read(source, path, row_group, expected_rows, parquet_file, _decode)


def read_parquet_row_group_rows(
    source: ParquetShardedSource,
    path: str,
    row_group: int,
    expected_rows: int | None = None,
    parquet_file=None,
) -> list[dict]:
    """Read one row group as row dicts with the size guard, retries, and row-count check."""
    columns = source._columns

    def _decode(pf):
        try:
            table, needs_proj = _decode_row_group_table(source, pf, path, row_group)
            rows = list(source._table_to_rows(table))
            if needs_proj:
                rows = [_project_row(columns, r) for r in rows]
        except Exception as exc:
            if columns is not None and source._is_nested_projection_error(exc):
                source._warn_projection_fallback_once()
                rows = [_project_row(columns, r) for r in source._table_to_rows(pf.read_row_group(row_group))]
            else:
                raise
        return rows, len(rows)

    return _retrying_group_read(source, path, row_group, expected_rows, parquet_file, _decode)


class RowGroupShuffledParquetSource(ParquetShardedSource):
    """:class:`ParquetShardedSource` streaming globally permuted row groups with optional K-way pooling."""

    def __init__(
        self,
        data_files: str | os.PathLike | list[str | os.PathLike],
        storage_options: dict | None = None,
        columns: list[str] | None = None,
        *,
        seed: int = 0,
        shuffle_within_group: bool = True,
        emit_original_index: bool = False,
        group_pool_size: int = 1,
        max_row_group_bytes: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        metadata_cache_dir: str | None = None,
        process_index: int | None = None,
        footer_scan_workers: int | None = None,
    ):
        """Capture row-group shuffle settings; the corpus is indexed lazily on first access."""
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
        self._footer_scan_workers = footer_scan_workers
        self._rg_seed = int(seed)
        self._shuffle_within_group = bool(shuffle_within_group)
        self._emit_original_index = bool(emit_original_index)
        self._group_pool_size = max(1, int(group_pool_size))
        self._group_index: list[tuple[str, int, int]] | None = None
        self._orig_starts: dict[tuple[str, int], int] = {}

    def _groups(self) -> list[tuple[str, int, int]]:
        if self._group_index is None:
            groups = enumerate_parquet_row_groups(self)
            offset = 0
            for path, rg, rows in groups:
                self._orig_starts[(path, rg)] = offset
                offset += rows
            order = np.random.default_rng(self._rg_seed).permutation(len(groups))
            self._group_index = [groups[i] for i in order]
        return self._group_index

    @property
    def shard_names(self) -> Sequence[str]:
        return [_SYNTHETIC_SHARD]

    def num_shards(self) -> int:
        return 1

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return True

    def get_shard_info(self, shard_name: str) -> ShardInfo:
        del shard_name
        return ShardInfo(shard_id=0, shard_name=_SYNTHETIC_SHARD, num_rows=len(self))

    def _read_group_rows(self, path: str, row_group: int, expected_rows: int | None = None) -> list[dict]:
        return read_parquet_row_group_rows(self, path, row_group, expected_rows=expected_rows)

    def _group_row_order(self, group_idx: int, n_rows: int) -> np.ndarray:
        if not self._shuffle_within_group or n_rows < 2:
            return np.arange(n_rows)
        return np.random.default_rng((self._rg_seed, 0x5247, int(group_idx))).permutation(n_rows)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Iterate the full permuted row-group stream."""
        yield from self.open_shard_at_row(shard_name, 0)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Iterate the permuted stream starting at ``row`` without reading skipped groups."""
        del shard_name
        skip = max(int(row), 0)
        if self._group_pool_size > 1:
            yield from self._open_pooled_at_row(skip)
            return
        for group_idx, (path, rg, n_rows) in enumerate(self._groups()):
            if skip >= n_rows:
                skip -= n_rows
                continue
            rows = self._read_group_rows(path, rg, expected_rows=n_rows)
            order = self._group_row_order(group_idx, len(rows))
            base = self._orig_starts.get((path, rg), 0)
            for i in order[skip:]:
                out = rows[int(i)]
                if self._emit_original_index:
                    out["__orig_row__"] = base + int(i)
                yield out
            skip = 0

    def _open_pooled_at_row(self, skip: int) -> Iterator[dict]:
        deck = self._groups()
        pool_k = min(self._group_pool_size, len(deck))
        rng = np.random.default_rng((self._rg_seed, 0x504F4F4C))
        slots: list[list] = []
        next_deck = 0

        def _refill() -> None:
            nonlocal next_deck
            while len(slots) < pool_k and next_deck < len(deck):
                slots.append([next_deck, 0, None, None, 0])
                next_deck += 1

        _refill()
        while slots:
            m = int(rng.integers(len(slots)))
            slot = slots[m]
            deck_idx = slot[0]
            n_rows = deck[deck_idx][2]
            if skip > 0:
                skip -= 1
                slot[1] += 1
            else:
                if slot[2] is None:
                    path, rg, exp = deck[deck_idx]
                    slot[2] = self._read_group_rows(path, rg, expected_rows=exp)
                    slot[3] = self._group_row_order(deck_idx, len(slot[2]))
                    slot[4] = self._orig_starts.get((path, rg), 0)
                i = int(slot[3][slot[1]])
                slot[1] += 1
                out = slot[2][i]
                if self._emit_original_index:
                    out["__orig_row__"] = slot[4] + i
                yield out
            if slot[1] >= n_rows:
                slots.pop(m)
                _refill()

    def __len__(self) -> int:
        return sum(rows for _, _, rows in self._groups())

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(files={len(self._files)}, seed={self._rg_seed}, "
            f"group_pool_size={self._group_pool_size})"
        )
