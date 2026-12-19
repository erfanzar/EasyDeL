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

"""Helpers for data-parallel page-shard math (global page 0 is reserved null/padding in shard 0)."""

from __future__ import annotations


def usable_pages_count(num_pages: int) -> int:
    """Return allocatable pages excluding reserved null page 0."""
    return max(0, int(num_pages) - 1)


def pages_per_dp_shard(num_pages: int, data_parallel_size: int | None) -> int | None:
    """Return ``num_pages // dp_size`` when DP-sharded and evenly divisible, else ``None``."""
    dp_size = max(1, int(data_parallel_size or 1))
    num_pages = int(num_pages)
    if dp_size <= 1 or num_pages <= 0 or num_pages % dp_size != 0:
        return None
    return num_pages // dp_size


def dp_shard_for_page_id(page_id: int, pages_per_shard: int, dp_size: int) -> int | None:
    """Map a positive global ``page_id`` to its DP shard index in ``[0, dp_size)``."""
    pid = int(page_id)
    if pid <= 0 or pages_per_shard <= 0 or dp_size <= 0:
        return None
    return min(pid // pages_per_shard, dp_size - 1)


def dp_shard_page_bounds(shard_index: int, pages_per_shard: int) -> tuple[int, int]:
    """Return usable ``[lo, hi)`` page-ID bounds for ``shard_index`` (shard 0 starts at 1)."""
    shard = max(0, int(shard_index))
    lo = shard * int(pages_per_shard)
    hi = lo + int(pages_per_shard)
    return (1 if shard == 0 else lo), hi
