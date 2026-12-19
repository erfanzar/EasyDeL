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

"""Thread-safe memory-bounded LRU cache for vision encoder outputs and media preprocessing."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from .types import compute_content_hash


class VisionEncoderCache:
    """Thread-safe LRU cache with recursive byte-size accounting and BLAKE2b content keys."""

    def __init__(self, capacity_mb: int = 1024):
        self.capacity_bytes = capacity_mb * 1024 * 1024
        self.current_size = 0
        self._cache: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _nbytes(value: object) -> int:
        if value is None:
            return 0
        if isinstance(value, (tuple, list)):
            return sum(VisionEncoderCache._nbytes(v) for v in value)
        return int(value.nbytes) if hasattr(value, "nbytes") else 0

    def compute_hash(self, pixel_values: np.ndarray) -> str:
        """Compute an exhaustive BLAKE2b content hash for ``pixel_values``."""
        return compute_content_hash(pixel_values)

    def get(self, hash_key: str) -> Any | None:
        """Look up ``hash_key``, updating LRU recency and hit/miss counters."""
        with self._lock:
            if hash_key not in self._cache:
                self.misses += 1
                return None
            self._cache.move_to_end(hash_key)
            self.hits += 1
            return self._cache[hash_key][0]

    def put(self, hash_key: str, embeddings: Any) -> None:
        """Insert ``embeddings`` under ``hash_key``, evicting LRU entries as needed."""
        size_bytes = self._nbytes(embeddings)
        if size_bytes > self.capacity_bytes:
            return
        with self._lock:
            if hash_key in self._cache:
                self._cache.move_to_end(hash_key)
                return
            while self.current_size + size_bytes > self.capacity_bytes and self._cache:
                _, (_, evicted_size) = self._cache.popitem(last=False)
                self.current_size -= evicted_size
            self._cache[hash_key] = (embeddings, size_bytes)
            self.current_size += size_bytes

    def contains(self, hash_key: str) -> bool:
        """Return whether ``hash_key`` is cached without altering LRU order or stats."""
        with self._lock:
            return hash_key in self._cache

    def clear(self) -> None:
        """Evict all entries and reset size and hit/miss statistics."""
        with self._lock:
            self._cache.clear()
            self.current_size = 0
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def size_mb(self) -> float:
        return self.current_size / (1024 * 1024)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def get_stats(self) -> dict:
        """Return a thread-safe snapshot of cache hit/miss, size, and entry statistics."""
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": self.hit_rate,
                "size_mb": self.size_mb,
                "num_entries": len(self._cache),
                "capacity_mb": self.capacity_bytes / (1024 * 1024),
            }
