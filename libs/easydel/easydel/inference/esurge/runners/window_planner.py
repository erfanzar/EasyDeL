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

"""Compile-bucket math and scheduler-window row planning for the eSurge runner."""

from __future__ import annotations

import numpy as np
from eformer.loggings import get_logger

logger = get_logger("eSurge")


class WindowPlanner:
    """Bucket ladders and schedulable-window row planning."""

    def __init__(
        self,
        *,
        num_tokens_paddings: list[int] | None = None,
        max_num_seq_buckets: list[int],
    ) -> None:
        """Capture the configured token and request compile-bucket ladders."""
        self.num_tokens_paddings = list(num_tokens_paddings or [])
        self.max_num_seq_buckets = list(max_num_seq_buckets)

    def get_token_bucket(
        self, num_tokens: int, active_buckets: list[int] | None = None, request_bucket: int | None = None
    ) -> int:
        """Select the smallest sufficient token bucket (never below ``request_bucket`` if present)."""
        buckets = self.num_tokens_paddings if active_buckets is None else active_buckets
        if not buckets:
            raise ValueError("At least one token compile bucket is required")
        if request_bucket is not None and int(request_bucket) in buckets:
            num_tokens = max(int(num_tokens), int(request_bucket))
        return next((bucket for bucket in buckets if num_tokens <= bucket), buckets[-1])

    @staticmethod
    def add_request_token_buckets(token_paddings: list[int], request_buckets: list[int]) -> list[int]:
        """Include in-range request buckets in ``token_paddings`` so decode steps reach ``(b, b)``."""
        if not token_paddings:
            return list(token_paddings)
        low, high = int(token_paddings[0]), int(token_paddings[-1])
        extra = {int(b) for b in request_buckets if low <= int(b) <= high}
        return sorted({int(b) for b in token_paddings} | extra)

    @staticmethod
    def get_token_paddings(min_token_size: int, max_token_size: int, padding_gap: int) -> list[int]:
        """Generate ascending token compile-bucket sizes up to ``max_token_size``."""
        min_token_size, max_token_size, padding_gap = int(min_token_size), int(max_token_size), int(padding_gap)
        if not ((min_token_size & (min_token_size - 1) == 0) and min_token_size > 0):
            logger.error(f"Invalid min_token_size={min_token_size}, must be power of 2")
            raise ValueError(f"min_token_size must be a power of 2, got {min_token_size}")
        if max_token_size <= 0:
            raise ValueError(f"max_token_size must be positive, got {max_token_size}")
        if padding_gap < 0:
            raise ValueError(f"padding_gap must be non-negative, got {padding_gap}")

        paddings: list[int] = []
        num = min_token_size
        exp_limit = max_token_size if padding_gap == 0 else min(padding_gap, max_token_size)
        while num <= exp_limit:
            paddings.append(num)
            num *= 2
        if padding_gap > 0:
            if paddings:
                num = paddings[-1]
            else:
                num = min_token_size
                if num <= max_token_size:
                    paddings.append(num)
            while num + padding_gap <= max_token_size:
                num += padding_gap
                paddings.append(num)
        if not paddings or paddings[-1] != max_token_size:
            paddings.append(max_token_size)
        return paddings

    @staticmethod
    def get_request_paddings(min_bucket: int, max_bucket: int) -> list[int]:
        """Generate doubling request-count buckets from ``min_bucket`` to ``max_bucket``."""
        min_bucket = max(1, min(min_bucket, max_bucket))
        buckets: list[int] = []
        current = min_bucket
        while current < max_bucket:
            buckets.append(current)
            current *= 2
        if not buckets or buckets[-1] != max_bucket:
            buckets.append(max_bucket)
        return buckets

    @staticmethod
    def init_seq_buckets(
        user_buckets: list[int] | None,
        max_num_seqs: int,
        min_input_pad: int,
    ) -> list[int]:
        """Initialize sorted sequence-count compile buckets, always including ``max_num_seqs``."""
        if user_buckets:
            buckets = sorted({int(b) for b in user_buckets if int(b) > 0})
        else:
            buckets = WindowPlanner.get_request_paddings(min_input_pad, max_num_seqs)
        if max_num_seqs not in buckets:
            buckets.append(max_num_seqs)
            buckets.sort()
        return buckets

    def get_current_bucket(self, num_reqs: int, active_buckets: list[int] | None = None) -> int:
        """Select the smallest request bucket accommodating ``num_reqs``."""
        buckets = active_buckets if active_buckets is not None else self.max_num_seq_buckets
        if num_reqs <= 0:
            return buckets[0]
        return next((bucket for bucket in buckets if num_reqs <= bucket), buckets[-1])

    @staticmethod
    def clamp_request_buckets_to_runtime_cap(buckets: list[int], runtime_cap: int) -> list[int]:
        """Clamp request-count buckets to ``runtime_cap`` (always included as the final entry)."""
        runtime_cap = max(1, int(runtime_cap))
        clamped = sorted({int(bucket) for bucket in buckets if 0 < int(bucket) <= runtime_cap})
        if not clamped or clamped[-1] != runtime_cap:
            clamped.append(runtime_cap)
        return clamped

    @staticmethod
    def collect_schedulable_window_rows(
        *,
        req_ids: list[str | None],
        start_index: int,
        stop_index: int,
        scheduled_tokens_by_req: dict[str, int],
        allow_sparse_packing: bool,
    ) -> tuple[np.ndarray, list[str | None], list[int], int, bool]:
        """Collect runnable rows for a window, optionally compacting interior zero-token gaps.

        Returns:
            ``(row_indices, req_ids_window, scheduled_list, next_start_index, packed)``.
        """
        start_index = max(0, int(start_index))
        stop_index = max(start_index, int(stop_index))

        window_req_ids: list[str | None] = []
        window_scheduled: list[int] = []
        last_positive_offset = -1

        for global_row_index in range(start_index, stop_index):
            rid = req_ids[global_row_index]
            scheduled = int(scheduled_tokens_by_req.get(rid, 0)) if rid is not None else 0
            window_req_ids.append(rid)
            window_scheduled.append(scheduled)
            if rid is not None and scheduled > 0:
                last_positive_offset = global_row_index - start_index

        if last_positive_offset < 0:
            return np.empty((0,), dtype=np.int32), [], [], stop_index, False

        prefix_stop = last_positive_offset + 1
        prefix_rids = window_req_ids[:prefix_stop]
        prefix_sched = window_scheduled[:prefix_stop]
        has_interior_zero_rows = any(
            rid is None or scheduled <= 0 for rid, scheduled in zip(prefix_rids, prefix_sched, strict=False)
        )

        if not has_interior_zero_rows or not allow_sparse_packing:
            row_indices = np.arange(start_index, start_index + prefix_stop, dtype=np.int32)
            return row_indices, list(prefix_rids), [int(s) for s in prefix_sched], start_index + prefix_stop, False

        row_indices_list: list[int] = []
        req_ids_window: list[str | None] = []
        scheduled_list: list[int] = []
        for offset, (rid, scheduled) in enumerate(zip(prefix_rids, prefix_sched, strict=True)):
            if rid is None or scheduled <= 0:
                continue
            row_indices_list.append(start_index + offset)
            req_ids_window.append(rid)
            scheduled_list.append(int(scheduled))
        return (
            np.asarray(row_indices_list, dtype=np.int32),
            req_ids_window,
            scheduled_list,
            start_index + prefix_stop,
            True,
        )
