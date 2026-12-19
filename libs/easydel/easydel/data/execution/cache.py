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

"""Multi-layer TreeCache-style caching (LRU memory, compressed disk, HF Dataset cache)."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import shutil
import time
import typing as tp
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

if tp.TYPE_CHECKING:
    from datasets import Dataset, DatasetDict, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    DatasetLike = Dataset | IterableDataset | DatasetDict

logger = logging.getLogger(__name__)


def _validate_local_cache_dir(cache_dir: str | Path) -> Path:
    if "://" in str(cache_dir):
        raise ValueError(
            f"cache_dir {cache_dir!r} looks like a remote URI; pathlib would silently collapse "
            "it into a local './gs:/...' directory. The data cache only supports local paths."
        )
    return Path(cache_dir)


def _apply_codec(compression: str, data: bytes, *, decompress: bool = False) -> bytes:
    op = "decompress" if decompress else "compress"
    if compression == "gzip":
        import gzip

        return getattr(gzip, op)(data)
    if compression == "lz4":
        try:
            import lz4.frame  # pyright: ignore[reportMissingImports]

            return getattr(lz4.frame, op)(data)
        except ImportError:
            return data
    if compression == "zstd":
        try:
            import zstandard

            return getattr(zstandard, op)(data)
        except ImportError:
            return data
    return data


@dataclass
class CacheMetadata:
    """Metadata stored alongside cached payloads for config/source invalidation."""

    version: str = "1.0"
    created_at: float = field(default_factory=time.time)
    source_hash: str = ""
    tokenizer_hash: str | None = None
    transform_hash: str | None = None
    num_examples: int = 0
    config_hash: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize metadata to a JSON-friendly dict."""
        return {
            "version": self.version,
            "created_at": self.created_at,
            "source_hash": self.source_hash,
            "tokenizer_hash": self.tokenizer_hash,
            "transform_hash": self.transform_hash,
            "num_examples": self.num_examples,
            "config_hash": self.config_hash,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CacheMetadata:
        """Reconstruct :class:`CacheMetadata` from a dict produced by :meth:`to_dict`."""
        return cls(
            version=data.get("version", "1.0"),
            created_at=data.get("created_at", time.time()),
            source_hash=data.get("source_hash", ""),
            tokenizer_hash=data.get("tokenizer_hash"),
            transform_hash=data.get("transform_hash"),
            num_examples=data.get("num_examples", 0),
            config_hash=data.get("config_hash", ""),
            extra=data.get("extra", {}),
        )

    def is_valid_for(self, config_hash: str, source_hash: str | None = None) -> bool:
        """Return whether this entry matches ``config_hash`` (and ``source_hash`` when provided)."""
        if self.config_hash != config_hash:
            return False
        return source_hash is None or self.source_hash == source_hash


class CacheLayer(ABC):
    """Abstract interface for a single tier in :class:`TreeCacheManager`."""

    @abstractmethod
    def get(self, key: str) -> tuple[tp.Any, CacheMetadata | None] | None: ...

    @abstractmethod
    def put(self, key: str, value: tp.Any, metadata: CacheMetadata | None = None) -> None: ...

    @abstractmethod
    def contains(self, key: str) -> bool: ...

    @abstractmethod
    def invalidate(self, key: str | None = None) -> None: ...

    def get_metadata(self, key: str) -> CacheMetadata | None:
        """Return cached :class:`CacheMetadata` for ``key``, or ``None`` on miss."""
        result = self.get(key)
        return result[1] if result else None


class MemoryCache(CacheLayer):
    """In-process LRU cache layer backed by :class:`~collections.OrderedDict`."""

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache: OrderedDict[str, tuple[tp.Any, CacheMetadata | None]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> tuple[tp.Any, CacheMetadata | None] | None:
        if key in self._cache:
            self._cache.move_to_end(key)
            self._hits += 1
            return self._cache[key]
        self._misses += 1
        return None

    def put(self, key: str, value: tp.Any, metadata: CacheMetadata | None = None) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (value, metadata)
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def contains(self, key: str) -> bool:
        return key in self._cache

    def invalidate(self, key: str | None = None) -> None:
        if key is None:
            self._cache.clear()
        elif key in self._cache:
            del self._cache[key]

    @property
    def stats(self) -> dict:
        """Return hit/miss/capacity statistics."""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0,
            "size": len(self._cache),
            "max_size": self.max_size,
        }


class DiskCache(CacheLayer):
    """Local file-backed cache layer with optional compression and TTL expiry."""

    def __init__(self, cache_dir: str | Path, compression: str = "none", expiry_seconds: int | None = None):
        self.cache_dir = _validate_local_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.compression = compression
        self.expiry_seconds = expiry_seconds

    def _get_paths(self, key: str) -> tuple[Path, Path]:
        safe_key = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self.cache_dir / f"{safe_key}.data", self.cache_dir / f"{safe_key}.meta"

    def _compress(self, data: bytes) -> bytes:
        return _apply_codec(self.compression, data, decompress=False)

    def _decompress(self, data: bytes) -> bytes:
        return _apply_codec(self.compression, data, decompress=True)

    def _is_expired(self, data_path: Path) -> bool:
        return self.expiry_seconds is not None and (time.time() - data_path.stat().st_mtime) > self.expiry_seconds

    def get(self, key: str) -> tuple[tp.Any, CacheMetadata | None] | None:
        data_path, meta_path = self._get_paths(key)
        if not data_path.exists():
            return None
        if self._is_expired(data_path):
            self.invalidate(key)
            return None

        metadata = None
        if meta_path.exists():
            try:
                metadata = CacheMetadata.from_dict(json.loads(meta_path.read_text()))
            except Exception:
                logger.warning(
                    "Failed to read cache metadata for key %s from %s; discarding stale metadata.",
                    key,
                    meta_path,
                    exc_info=True,
                )
                try:
                    meta_path.unlink(missing_ok=True)
                except OSError:
                    logger.debug("Failed to delete invalid cache metadata at %s.", meta_path, exc_info=True)

        try:
            data = pickle.loads(self._decompress(data_path.read_bytes()))
            return (data, metadata)
        except Exception:
            logger.warning(
                "Failed to read cached value for key %s from %s; invalidating cache entry.",
                key,
                data_path,
                exc_info=True,
            )
            self.invalidate(key)
            return None

    def put(self, key: str, value: tp.Any, metadata: CacheMetadata | None = None) -> None:
        data_path, meta_path = self._get_paths(key)
        data_path.write_bytes(self._compress(pickle.dumps(value)))
        if metadata is not None:
            meta_path.write_text(json.dumps(metadata.to_dict()))
        else:
            meta_path.unlink(missing_ok=True)

    def contains(self, key: str) -> bool:
        data_path, _ = self._get_paths(key)
        return data_path.exists() and not self._is_expired(data_path)

    def invalidate(self, key: str | None = None) -> None:
        if key is None:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            data_path, meta_path = self._get_paths(key)
            data_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)


class TreeCacheManager:
    """Hierarchical multi-layer cache (memory, disk, or memory-over-disk with promotion)."""

    def __init__(
        self,
        cache_dir: str | Path,
        memory_size: int = 100,
        disk_expiry: int | None = 86400,
        compression: str = "none",
        cache_type: str = "hierarchical",
        hash_fn: str = "combined",
    ):
        self.cache_dir = _validate_local_cache_dir(cache_dir)
        if cache_type not in {"memory", "disk", "hierarchical"}:
            raise ValueError(f"Unknown cache_type: {cache_type!r}")
        if hash_fn not in {"content", "path", "combined"}:
            raise ValueError(f"Unknown hash_fn: {hash_fn!r}")
        self.hash_fn = hash_fn
        self._memory = MemoryCache(max_size=memory_size)
        self._disk = (
            DiskCache(cache_dir=self.cache_dir, compression=compression, expiry_seconds=disk_expiry)
            if cache_type != "memory"
            else None
        )
        self._layers: list[CacheLayer] = []
        if cache_type != "disk":
            self._layers.append(self._memory)
        if self._disk is not None:
            self._layers.append(self._disk)

    def get(self, key: str) -> tuple[tp.Any, CacheMetadata | None] | None:
        """Query layers fastest-first, promoting deeper hits into shallower layers."""
        for i, layer in enumerate(self._layers):
            result = layer.get(key)
            if result is not None:
                for higher_layer in self._layers[:i]:
                    higher_layer.put(key, result[0], result[1])
                return result
        return None

    def put(self, key: str, value: tp.Any, metadata: CacheMetadata | None = None) -> None:
        """Write-through ``(value, metadata)`` to all configured layers."""
        for layer in self._layers:
            layer.put(key, value, metadata)

    def contains(self, key: str) -> bool:
        """Return whether any layer holds a valid entry for ``key``."""
        return any(layer.contains(key) for layer in self._layers)

    def invalidate(self, key: str | None = None) -> None:
        """Invalidate ``key`` (or all entries if ``None``) across every layer."""
        for layer in self._layers:
            layer.invalidate(key)

    def get_or_compute(
        self,
        key: str,
        compute_fn: tp.Callable[[], tp.Any],
        metadata: CacheMetadata | None = None,
        validate_fn: tp.Callable[[CacheMetadata], bool] | None = None,
    ) -> tp.Any:
        """Return a valid cached entry for ``key``, or compute, store, and return it."""
        result = self.get(key)
        if result is not None:
            data, cached_meta = result
            if validate_fn is None or cached_meta is None or validate_fn(cached_meta):
                return data
            self.invalidate(key)
        value = compute_fn()
        self.put(key, value, metadata)
        return value

    @staticmethod
    def compute_key(
        config: dict,
        prefix: str = "",
        include_content_hash: bool = False,
        content: str | None = None,
    ) -> str:
        """Derive a stable SHA-256 cache key from ``config`` and optional ``content``."""
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]
        parts = [p for p in (prefix, config_hash) if p]
        if include_content_hash and content:
            parts.append(hashlib.sha256(content.encode()).hexdigest()[:8])
        return "_".join(parts)

    @property
    def stats(self) -> dict:
        """Return aggregated memory and disk layer stats."""
        return {
            "memory": self._memory.stats,
            "disk": (
                {"cache_dir": str(self.cache_dir), "compression": self._disk.compression}
                if self._disk is not None
                else None
            ),
        }


class DatasetCache:
    """On-disk cache for HuggingFace ``Dataset`` / ``DatasetDict`` using ``save_to_disk``."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = _validate_local_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_dataset_path(self, key: str) -> Path:
        return self.cache_dir / hashlib.sha256(key.encode()).hexdigest()[:32]

    def get(self, key: str) -> DatasetLike | None:
        """Load a cached HF dataset from disk, invalidating corrupt entries."""
        from datasets import load_from_disk  # pyright: ignore[reportMissingTypeStubs]

        path = self._get_dataset_path(key)
        if not path.exists():
            return None
        try:
            return load_from_disk(str(path))
        except Exception:
            logger.warning(
                "Failed to load cached dataset for key %s from %s; invalidating cache entry.",
                key,
                path,
                exc_info=True,
            )
            self.invalidate(key)
            return None

    def put(self, key: str, dataset: DatasetLike) -> None:
        """Persist ``dataset`` using ``save_to_disk`` when supported."""
        if hasattr(dataset, "save_to_disk"):
            dataset.save_to_disk(str(self._get_dataset_path(key)))

    def contains(self, key: str) -> bool:
        """Return whether a cached dataset directory exists for ``key``."""
        return self._get_dataset_path(key).exists()

    def invalidate(self, key: str | None = None) -> None:
        """Delete one cached dataset or clear the entire dataset cache directory."""
        if key is None:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            shutil.rmtree(self._get_dataset_path(key), ignore_errors=True)
