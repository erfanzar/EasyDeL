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

"""Durable parquet shard-metadata cache, validated against ``(size, mtime, generation)`` on every serve.

Backs :meth:`ParquetShardedSource.get_shard_info` with an optional shared JSON object keyed on the
digest of the sorted file list. Every hit is re-validated against a pre-footer-read bulk listing
baseline, proven-stale records are evicted on flush, and all I/O failures fail open.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import socket
import typing as tp
import weakref

from ejkernel.loggings import get_logger

__all__ = (
    "DEFAULT_FLUSH_EVERY",
    "ShardInfoDiskCache",
    "cache_for_files",
    "prewarm",
)

logger = get_logger(__name__)

_SCHEMA: tp.Final[int] = 2
DEFAULT_FLUSH_EVERY: tp.Final[int] = 256
_GENERATION_KEYS: tp.Final[tuple[str, ...]] = ("generation", "etag", "ETag")
_MTIME_KEYS: tp.Final[tuple[str, ...]] = ("mtime", "LastModified", "updated")

_LIVE_CACHES: weakref.WeakSet = weakref.WeakSet()
_ATEXIT_REGISTERED: bool = False


def _fs_for(path: str, storage_options: dict | None):
    import fsspec  # pyright: ignore[reportMissingTypeStubs]

    return fsspec.core.url_to_fs(path, **(storage_options or {}))


def _stat_key(entry: tp.Mapping) -> tuple:
    size = entry.get("size")
    size = int(size) if size is not None else None

    mtime = None
    for key in _MTIME_KEYS:
        value = entry.get(key)
        if value is not None:
            mtime = value if isinstance(value, int | float | str) else str(value)
            break

    generation = None
    for key in _GENERATION_KEYS:
        value = entry.get(key)
        if value is not None:
            generation = str(value)
            break

    return (size, mtime, generation)


def _has_discriminator(stat: tp.Sequence | None) -> bool:
    return stat is not None and any(part is not None for part in stat)


def _tmp_suffix() -> str:
    try:
        host = socket.gethostname() or "nohost"
    except Exception:
        host = "nohost"
    host = re.sub(r"[^A-Za-z0-9_.-]", "-", host)[:64] or "nohost"
    return f"{host}-{os.getpid()}-{os.urandom(4).hex()}"


def _valid_counts(rec: tp.Any) -> bool:
    if not isinstance(rec, dict):
        return False
    rows, groups = rec.get("num_rows"), rec.get("num_row_groups")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        return False
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        return False
    return True


class ShardInfoDiskCache:
    """Durable ``shard_name -> (num_rows, num_row_groups)`` cache keyed by object stat.

    Inert unless ``root`` is set. Every method fails open and never raises.

    Args:
        files: Expanded shard paths for a source.
        storage_options: ``fsspec`` storage options for listings and cache I/O.
        root: Cache root directory or URI prefix; ``None``/``""`` disables caching.
        process_index: Writer-election index (``0`` or ``None`` writes; others only read).
        flush_every: Persist after this many newly learned entries.
    """

    def __init__(
        self,
        files: tp.Sequence[str],
        storage_options: dict | None = None,
        *,
        root: str | None = None,
        process_index: int | None = None,
        flush_every: int = DEFAULT_FLUSH_EVERY,
    ):
        self._files = list(files)
        self._storage_options = storage_options or {}
        self._root = (root or "").strip()
        if self._root and "://" not in self._root and not os.path.isabs(self._root):
            logger.warning("shard-info cache root %r is relative; it resolves against each process's CWD.", self._root)
        self._process_index = None if process_index is None else int(process_index)
        self._flush_every = max(1, int(flush_every))
        self.enabled = bool(self._root) and bool(self._files)
        self._entries: dict[str, dict] = {}
        self._learned: dict[str, dict] = {}
        self._loaded = False
        self._stats: dict[str, tuple] | None = None
        self._forced_writer = False
        digest = hashlib.sha256("\n".join(sorted(self._files)).encode()).hexdigest()[:32]
        self._uri = f"{self._root.rstrip('/')}/shardinfo-v{_SCHEMA}-{digest}.json" if self.enabled else ""

    @property
    def uri(self) -> str:
        """Location of this file set's cache object (``""`` when disabled)."""
        return self._uri

    def force_writer(self) -> None:
        """Write regardless of ``process_index``."""
        self._forced_writer = True

    def _may_write(self) -> bool:
        return self._forced_writer or self._process_index in (None, 0)

    def _current_stats(self) -> dict[str, tuple]:
        if self._stats is not None:
            return self._stats
        stats: dict[str, tuple] = {}
        try:
            fs, _ = _fs_for(self._files[0], self._storage_options)
            for parent in sorted({f.rsplit("/", 1)[0] for f in self._files}):
                try:
                    listing = fs.ls(parent, detail=True)
                except Exception:
                    continue
                for entry in listing:
                    try:
                        name = entry.get("name")
                        if not name:
                            continue
                        key = _stat_key(entry)
                        stats[name] = key
                        try:
                            stats[fs.unstrip_protocol(name)] = key
                        except Exception:
                            pass
                    except Exception:
                        continue
        except Exception:
            stats = {}
        self._stats = stats
        return stats

    def _stat_of(self, shard_name: str) -> tuple | None:
        stats = self._current_stats()
        if shard_name in stats:
            return stats[shard_name]
        return stats.get(shard_name.split("://", 1)[-1])

    def _entry_is_fresh(self, shard_name: str, rec: tp.Any) -> bool:
        try:
            if not _valid_counts(rec):
                return False
            want = (rec.get("size"), rec.get("mtime"), rec.get("generation"))
            got = self._stat_of(shard_name)
            if not _has_discriminator(want) or not _has_discriminator(got):
                return False
            return list(got) == list(want)
        except Exception:
            return False

    def _read_object(self) -> dict:
        try:
            fs, path = _fs_for(self._uri, self._storage_options)
            if not fs.exists(path):
                return {}
            with fs.open(path, "rb") as fh:
                blob = json.loads(fh.read().decode())
            if not isinstance(blob, dict) or blob.get("schema") != _SCHEMA:
                return {}
            stored = blob.get("shards")
            return stored if isinstance(stored, dict) else {}
        except Exception:
            return {}

    def load(self) -> None:
        """Capture the stat baseline and load valid records from disk. Never raises."""
        if self._loaded or not self.enabled:
            self._loaded = True
            return
        self._loaded = True
        self._current_stats()
        stored = self._read_object()
        kept = 0
        try:
            items = list(stored.items())
        except Exception:
            return
        for name, rec in items:
            try:
                if isinstance(rec, dict) and self._entry_is_fresh(name, rec):
                    self._entries[name] = rec
                    kept += 1
            except Exception:
                continue
        if kept:
            logger.info(
                "shard-info cache: %d/%d entries valid from %s (%d shards in this source).",
                kept,
                len(stored),
                self._uri,
                len(self._files),
            )

    def get(self, shard_name: str) -> tuple[int, int] | None:
        """Return a re-validated ``(num_rows, num_row_groups)``, or ``None`` on miss."""
        if not self.enabled:
            return None
        try:
            if not self._loaded:
                self.load()
            rec = self._entries.get(shard_name)
            if rec is None or not self._entry_is_fresh(shard_name, rec):
                return None
            return int(rec["num_rows"]), int(rec["num_row_groups"])
        except Exception:
            return None

    def _keep_on_disk(self, shard_name: str, rec: tp.Any) -> bool:
        try:
            if not _valid_counts(rec):
                return False
            want = (rec.get("size"), rec.get("mtime"), rec.get("generation"))
            if not _has_discriminator(want):
                return False
            if self._stats is None:
                return True
            got = self._stat_of(shard_name)
            if not _has_discriminator(got):
                return True
            return list(got) == list(want)
        except Exception:
            return True

    def record(self, shard_name: str, num_rows: int, num_row_groups: int) -> None:
        """Record a footer read for incremental or exit-time persistence. Never raises."""
        if not self.enabled or not self._may_write():
            return
        try:
            if self._stats is None:
                logger.debug("shard-info cache: no stat baseline for %s; not banking it.", shard_name)
                return
            stat = self._stat_of(shard_name)
            if stat is None or not _has_discriminator(stat):
                return
            if isinstance(num_rows, bool) or isinstance(num_row_groups, bool):
                return
            rec = {
                "size": stat[0],
                "mtime": stat[1],
                "generation": stat[2],
                "num_rows": int(num_rows),
                "num_row_groups": int(num_row_groups),
            }
            if not _valid_counts(rec):
                return
            self._learned[shard_name] = rec
        except Exception:
            return
        if len(self._learned) >= self._flush_every:
            self.flush()

    def persisted_count(self) -> int:
        """Count shards in this source with a servable stored record on the backend."""
        if not self.enabled:
            return 0
        try:
            stored = self._read_object()
            return sum(1 for name in self._files if self._entry_is_fresh(name, stored.get(name)))
        except Exception:
            return 0

    def flush(self, *, force_writer: bool = False) -> bool:
        """Merge learned entries with stored records and write atomically via a staging path. Never raises."""
        if force_writer:
            self.force_writer()
        if not self.enabled:
            return False
        if not self._may_write():
            self._learned = {}
            return False
        if not self._learned:
            return False
        try:
            merged = {name: rec for name, rec in self._read_object().items() if self._keep_on_disk(name, rec)}
            merged.update({name: rec for name, rec in self._entries.items() if self._keep_on_disk(name, rec)})
            merged.update(self._learned)
            payload = json.dumps({"schema": _SCHEMA, "shards": merged}, sort_keys=True).encode()
            fs, path = _fs_for(self._uri, self._storage_options)
            parent = path.rsplit("/", 1)[0]
            if parent and parent != path:
                try:
                    fs.makedirs(parent, exist_ok=True)
                except Exception:
                    pass
            tmp = f"{path}.tmp-{_tmp_suffix()}"
            with fs.open(tmp, "wb") as fh:
                fh.write(payload)
            try:
                fs.mv(tmp, path)
            except Exception:
                with fs.open(path, "wb") as fh:
                    fh.write(payload)
                try:
                    fs.rm(tmp)
                except Exception:
                    pass
            logger.info("shard-info cache: wrote %d entries (%d new) to %s.", len(merged), len(self._learned), self._uri)
            self._learned = {}
            return True
        except Exception as exc:
            logger.warning("shard-info cache: write skipped (%s: %s).", type(exc).__name__, exc)
            return False


def _flush_live_caches() -> None:
    for cache in list(_LIVE_CACHES):
        try:
            cache.flush()
        except Exception:
            continue


def _register_atexit_once() -> None:
    global _ATEXIT_REGISTERED
    if _ATEXIT_REGISTERED:
        return
    try:
        atexit.register(_flush_live_caches)
        _ATEXIT_REGISTERED = True
    except Exception:
        pass


def cache_for_files(
    files: tp.Sequence[str],
    storage_options: dict | None = None,
    *,
    root: str | None = None,
    process_index: int | None = None,
    flush_every: int = DEFAULT_FLUSH_EVERY,
) -> ShardInfoDiskCache:
    """Create a :class:`ShardInfoDiskCache` and register it weakly for process-exit flush."""
    cache = ShardInfoDiskCache(files, storage_options, root=root, process_index=process_index, flush_every=flush_every)
    if cache.enabled:
        _register_atexit_once()
        _LIVE_CACHES.add(cache)
    return cache


def prewarm(patterns: tp.Sequence[str], root: str, storage_options: dict | None = None) -> int:
    """Walk every shard matched by ``patterns`` and bank its footer counts into ``root``."""
    from .sources.base import ParquetShardedSource

    if not root:
        raise ValueError("prewarm needs a cache root.")
    total = 0
    for pattern in patterns:
        source = ParquetShardedSource(pattern, storage_options=storage_options, metadata_cache_dir=root)
        cache = source._shard_info_disk
        cache.force_writer()
        names = list(source.shard_names)
        logger.info("prewarm %s: %d shards.", pattern, len(names))
        for i, name in enumerate(names, 1):
            source.get_shard_info(name)
            if i % 200 == 0:
                logger.info("prewarm %s: %d/%d.", pattern, i, len(names))
        cache.flush(force_writer=True)
        banked = cache.persisted_count()
        total += banked
        logger.info("prewarm %s: %d/%d shards banked and servable.", pattern, banked, len(names))
    logger.info("prewarm done: %d shards banked.", total)
    return total


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prewarm the parquet shard-info cache.")
    ap.add_argument("--root", required=True, help="Cache root directory or URI prefix.")
    ap.add_argument("--prewarm", nargs="+", required=True, metavar="GLOB")
    args = ap.parse_args()
    prewarm(args.prewarm, args.root)
