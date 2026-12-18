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

"""Utility functions for dataset I/O, retries, globbing, and column alignment."""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import wraps
from pathlib import Path

import fsspec  # pyright: ignore[reportMissingTypeStubs]


def with_retry(
    max_retries: int = 3,
    initial_delay: float = 0.1,
    max_delay: float = 10.0,
    backoff_factor: float = 2.0,
    retryable_exceptions: tuple = (IOError, OSError, TimeoutError),
) -> Callable:
    """Return a decorator that retries ``retryable_exceptions`` with exponential backoff."""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        time.sleep(min(delay, max_delay))
                        delay *= backoff_factor
                    else:
                        raise
            raise last_exception

        return wrapper

    return decorator


def get_cached_filesystem(
    protocol: str,
    cache_dir: str | Path,
    cache_type: str = "filecache",
    expiry_time: int = 86400,
    storage_options: dict | None = None,
):
    """Wrap a remote fsspec protocol with a local read-through cache (local protocols bypass caching)."""
    if protocol in ("file", "local", ""):
        return fsspec.filesystem("file")

    cache_path = Path(cache_dir) / "fsspec_cache" / protocol
    cache_path.mkdir(parents=True, exist_ok=True)
    target_options = (storage_options or {}).get(protocol, {})

    return fsspec.filesystem(
        cache_type,
        target_protocol=protocol,
        target_options=target_options,
        cache_storage=str(cache_path),
        check_files=False,
        expiry_time=expiry_time,
        same_names=False,
    )


def is_streaming(ds) -> bool:
    """Return whether ``ds`` looks like a HuggingFace streaming ``IterableDataset``."""
    return hasattr(ds, "_ex_iterable")


def infer_builder_from_ext(path: str) -> str | None:
    """Map a file extension to its HuggingFace ``datasets`` builder name, or ``None``."""
    if path.endswith(".arrow"):
        return "arrow"
    if path.endswith(".csv"):
        return "csv"
    if path.endswith((".json", ".jsonl")):
        return "json"
    if path.endswith((".parquet", ".pq")):
        return "parquet"
    return None


def glob_files(pattern: str, recursive: bool = True) -> list[str]:
    """Expand a local or remote glob pattern through fsspec, preserving remote URI schemes."""
    so = fsspec.utils.infer_storage_options(pattern)
    proto = so.get("protocol", "file")
    fs = fsspec.filesystem(proto)
    path = so.get("path", pattern)
    matches = fs.glob(path, recursive=recursive)

    if proto not in ("file", "local", ""):
        if hasattr(fs, "unstrip_protocol"):
            matches = [fs.unstrip_protocol(m) for m in matches]
        else:
            matches = [f"{proto}://{m}" if "://" not in m else m for m in matches]
    return matches


def wrap_format_callback(fn, content_key: str = "content"):
    """Adapt a row callback so ``None`` keeps the row and non-dict returns map to ``{content_key: value}``."""

    def wrapped(ex):
        out = fn(ex)
        if out is None:
            return ex
        if isinstance(out, dict):
            return out
        return {content_key: out}

    return wrapped


def align_columns_intersection(datasets: list):
    """Project a list of HuggingFace ``Dataset`` objects onto their shared column intersection."""
    if not datasets:
        return datasets
    common = set(datasets[0].column_names)
    for ds in datasets[1:]:
        common &= set(ds.column_names)
    if not common:
        return datasets
    return [ds.remove_columns([c for c in ds.column_names if c not in common]) for ds in datasets]
