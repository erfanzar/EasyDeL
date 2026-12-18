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

"""Sharded source wrappers: TransformedShardedSource, ShuffledShardedSource, LimitedShardedSource."""

from __future__ import annotations

import itertools
import logging
import random
import typing as tp
from collections.abc import Iterator, Sequence
from dataclasses import replace

from ..core.protocols import ShardedDataSource, ShardInfo, _DelegatingShardedSource
from .base import ExpandTransform, Transform

logger = logging.getLogger(__name__)

DEFAULT_MAP_BATCH_SIZE = 32


def transform_preserves_row_count(transform: tp.Any) -> bool:
    """Return whether ``transform`` emits exactly one output row per input row."""
    return (
        isinstance(transform, Transform)
        and not transform.is_filter
        and not transform.is_expand
        and (
            not callable(getattr(transform, "map_batch", None))
            or type(transform).__dict__.get("preserves_row_count", False) is True
        )
    )


class TransformedShardedSource(_DelegatingShardedSource[dict]):
    """:class:`ShardedDataSource` wrapper applying a transform (or batched ``map_batch``) lazily."""

    def __init__(
        self,
        source: ShardedDataSource[dict],
        transform: Transform | ExpandTransform,
        map_batch_size: int | None = None,
    ):
        super().__init__(source)
        self._transform = transform
        self._map_batch_size = DEFAULT_MAP_BATCH_SIZE if map_batch_size is None else max(int(map_batch_size), 1)
        self._preserves_row_count = transform_preserves_row_count(transform)

    def _iter_transformed(self, rows: Iterator[dict]) -> Iterator[dict]:
        transform = self._transform
        if isinstance(transform, ExpandTransform):
            for example in rows:
                yield from transform(example)
            return

        map_batch = getattr(transform, "map_batch", None)
        if callable(map_batch):
            chunk: list[dict] = []
            for example in rows:
                chunk.append(example)
                if len(chunk) >= self._map_batch_size:
                    for result in map_batch(chunk):
                        if result is not None:
                            yield result
                    chunk = []
            if chunk:
                for result in map_batch(chunk):
                    if result is not None:
                        yield result
            return

        for example in rows:
            result = transform(example)
            if result is not None:
                yield result

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Open ``shard_name`` and apply the configured transform lazily."""
        return self._iter_transformed(self._source.open_shard(shard_name))

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Open ``shard_name`` at delivered output offset ``row``."""
        row = max(int(row), 0)
        if not self._preserves_row_count:
            return itertools.islice(self.open_shard(shard_name), row, None)
        if callable(getattr(self._transform, "map_batch", None)):
            aligned_row = (row // self._map_batch_size) * self._map_batch_size
            transformed = self._iter_transformed(self._source.open_shard_at_row(shard_name, aligned_row))
            return itertools.islice(transformed, row - aligned_row, None)
        return self._iter_transformed(self._source.open_shard_at_row(shard_name, row))

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return self._preserves_row_count and self._source.delivers_all_metadata_rows

    def __len__(self) -> int:
        if not self._preserves_row_count:
            raise TypeError(f"{type(self).__name__} with row-count-changing transform has no len()")
        return len(self._source)

    def __repr__(self) -> str:
        return f"TransformedShardedSource({self._source!r}, {self._transform!r})"


class ShuffledShardedSource(ShardedDataSource[dict]):
    """:class:`ShardedDataSource` wrapper that globally shuffles rows via a seeded reservoir."""

    def __init__(
        self,
        source: ShardedDataSource[dict],
        buffer_size: int = 1000,
        seed: int | None = None,
        shuffle_shards: bool = True,
    ):
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self._source = source
        self._buffer_size = int(buffer_size)
        self._seed = seed
        self._shuffle_shards = shuffle_shards

    @property
    def shard_names(self) -> Sequence[str]:
        return ["shuffled_shard_0"]

    def num_shards(self) -> int:
        return 1

    def _ordered_shard_names(self, rng: random.Random) -> list[str]:
        shard_names = list(self._source.shard_names)
        if self._shuffle_shards and len(shard_names) > 1:
            rng.shuffle(shard_names)
        return shard_names

    def _underlying_stream_from_order(self, shard_names: Sequence[str]) -> Iterator[dict]:
        for shard_name in shard_names:
            yield from self._source.open_shard(shard_name)

    def _underlying_stream_at_row(self, shard_names: Sequence[str], row: int) -> Iterator[dict]:
        row = max(int(row), 0)
        if row == 0:
            yield from self._underlying_stream_from_order(shard_names)
            return
        if len(shard_names) == 1:
            yield from self._source.open_shard_at_row(shard_names[0], row)
            return
        if not self._source.delivers_all_metadata_rows:
            logger.warning(
                "Cannot seek shuffled source through %s by row metadata because its iteration may "
                "deliver fewer rows than num_rows; falling back to sequential skip of %d rows.",
                type(self._source).__name__,
                row,
            )
            yield from itertools.islice(self._underlying_stream_from_order(shard_names), row, None)
            return

        rows_by_shard: list[tuple[str, int]] = []
        for shard_name in shard_names:
            try:
                info = self._source.get_shard_info(shard_name)
            except Exception:
                info = None
            if info is None or info.num_rows is None:
                logger.warning(
                    "Cannot seek shuffled source through %s because shard %r has no row metadata; "
                    "falling back to sequential skip of %d rows.",
                    type(self._source).__name__,
                    shard_name,
                    row,
                )
                yield from itertools.islice(self._underlying_stream_from_order(shard_names), row, None)
                return
            rows_by_shard.append((shard_name, int(info.num_rows)))

        remaining = row
        started = False
        for shard_name, rows in rows_by_shard:
            if not started:
                if remaining >= rows:
                    remaining -= rows
                    continue
                yield from self._source.open_shard_at_row(shard_name, remaining)
                started = True
                continue
            yield from self._source.open_shard(shard_name)

    def _underlying_rows_at_positions(self, shard_names: Sequence[str], positions: Sequence[int]) -> dict[int, dict]:
        unique_positions = sorted(set(int(position) for position in positions))
        if not unique_positions:
            return {}
        span = unique_positions[-1] - unique_positions[0] + 1
        max_sequential_span = max(self._buffer_size * 64, 8192)
        rows_by_position: dict[int, dict] = {}
        if span <= max_sequential_span:
            wanted = set(unique_positions)
            stream = self._underlying_stream_at_row(shard_names, unique_positions[0])
            for position in range(unique_positions[0], unique_positions[-1] + 1):
                item = next(stream)
                if position in wanted:
                    rows_by_position[position] = item
            return rows_by_position
        for position in unique_positions:
            rows_by_position[position] = next(self._underlying_stream_at_row(shard_names, position))
        return rows_by_position

    def _underlying_stream(self, rng: random.Random) -> Iterator[dict]:
        yield from self._underlying_stream_from_order(self._ordered_shard_names(rng))

    def _shuffled_iter(self, skip: int = 0) -> Iterator[dict]:
        rng = random.Random(self._seed)
        buffer: list[dict] = []
        emitted = 0
        for item in self._underlying_stream(rng):
            if len(buffer) < self._buffer_size:
                buffer.append(item)
                continue
            idx = rng.randrange(self._buffer_size)
            out = buffer[idx]
            buffer[idx] = item
            if emitted >= skip:
                yield out
            emitted += 1
        rng.shuffle(buffer)
        for out in buffer:
            if emitted >= skip:
                yield out
            emitted += 1

    def _known_total_rows(self, shard_names: Sequence[str]) -> int | None:
        if not self._source.delivers_all_metadata_rows:
            return None
        total = 0
        for shard_name in shard_names:
            try:
                info = self._source.get_shard_info(shard_name)
            except Exception:
                return None
            if info is None or info.num_rows is None:
                return None
            total += int(info.num_rows)
        return total

    def _drain_phase_resume_rows(
        self,
        rng: random.Random,
        shard_names: Sequence[str],
        total_rows: int,
        row: int,
    ) -> list[dict] | None:
        buffer_size = self._buffer_size
        steady = max(total_rows - buffer_size, 0)
        slot_positions = list(range(min(total_rows, buffer_size)))
        for emitted in range(steady):
            slot_positions[rng.randrange(buffer_size)] = buffer_size + emitted
        rng.shuffle(slot_positions)
        wanted = slot_positions[row - steady :]

        tail = self._underlying_stream_at_row(shard_names, total_rows)
        try:
            if next(tail, None) is not None:
                return None
            if not wanted:
                return []
            rows_by_position = self._underlying_rows_at_positions(shard_names, wanted)
            return [rows_by_position[position] for position in wanted]
        except (KeyError, StopIteration, IndexError):
            return None
        finally:
            tail.close()

    def _shuffled_iter_at_row(self, row: int) -> Iterator[dict]:
        row = max(int(row), 0)
        if row == 0:
            yield from self._shuffled_iter(skip=0)
            return

        rng = random.Random(self._seed)
        shard_names = self._ordered_shard_names(rng)
        total_rows = self._known_total_rows(shard_names)
        if total_rows is not None and row > max(total_rows - self._buffer_size, 0):
            remaining = self._drain_phase_resume_rows(rng, shard_names, total_rows, row)
            if remaining is None:
                logger.warning(
                    "Could not reconstruct shuffled drain-phase resume state at row %d; "
                    "falling back to sequential skip.",
                    row,
                )
                yield from self._shuffled_iter(skip=row)
                return
            yield from remaining
            return

        slot_positions = list(range(self._buffer_size))
        for emitted in range(row):
            slot_positions[rng.randrange(self._buffer_size)] = self._buffer_size + emitted

        try:
            rows_by_position = self._underlying_rows_at_positions(shard_names, slot_positions)
            buffer = [rows_by_position[position] for position in slot_positions]
            upstream = self._underlying_stream_at_row(shard_names, self._buffer_size + row)
        except (KeyError, StopIteration, IndexError) as exc:
            logger.warning(
                "Could not reconstruct shuffled resume state at row %d (%s); falling back to sequential skip.",
                row,
                type(exc).__name__,
            )
            yield from self._shuffled_iter(skip=row)
            return

        for item in upstream:
            idx = rng.randrange(self._buffer_size)
            out = buffer[idx]
            buffer[idx] = item
            yield out
        rng.shuffle(buffer)
        yield from buffer

    def open_shard(self, _shard_name: str) -> Iterator[dict]:
        """Stream reservoir-shuffled rows."""
        return self._shuffled_iter(skip=0)

    def open_shard_at_row(self, _shard_name: str, row: int) -> Iterator[dict]:
        """Resume reservoir-shuffled iteration after ``row`` emitted rows."""
        return self._shuffled_iter_at_row(row)

    def get_shard_info(self, shard_name: str) -> tp.Any:
        del shard_name
        return None

    def __len__(self) -> int:
        return len(self._source)

    def __repr__(self) -> str:
        return f"ShuffledShardedSource({self._source!r}, buffer_size={self._buffer_size})"


class LimitedShardedSource(ShardedDataSource[dict]):
    """:class:`ShardedDataSource` wrapper exposing at most ``max_rows`` examples across shards."""

    def __init__(self, source: ShardedDataSource[dict], max_rows: int):
        self._source = source
        self._max_rows = max(int(max_rows), 0)
        self._shard_names = tuple(source.shard_names)
        self._shard_name_to_index = {name: idx for idx, name in enumerate(self._shard_names)}
        self._exact_shard_sizes: dict[str, int] = {}
        self._resolved_prefix_rows: dict[str, int] = {}
        self._resolved_prefix_count = 0
        self._remaining_before_index = [self._max_rows]

    def _count_shard_rows_up_to(self, shard_name: str, limit: int) -> int:
        if limit <= 0:
            return 0
        count = 0
        for _ in self._source.open_shard(shard_name):
            count += 1
            if count > limit:
                return count
        return count

    def _get_known_shard_size(self, shard_name: str) -> int | None:
        if shard_name in self._exact_shard_sizes:
            return self._exact_shard_sizes[shard_name]
        if not self._source.delivers_all_metadata_rows:
            return None
        info = self._source.get_shard_info(shard_name)
        if info is None or info.num_rows is None:
            return None
        size = int(info.num_rows)
        self._exact_shard_sizes[shard_name] = size
        return size

    def _resolve_prefix_until(self, shard_index: int) -> None:
        target = min(max(shard_index, 0), len(self._shard_names))
        while self._resolved_prefix_count < target:
            shard_name = self._shard_names[self._resolved_prefix_count]
            remaining = self._remaining_before_index[-1]
            exposed_rows = 0
            if remaining > 0:
                shard_rows = self._get_known_shard_size(shard_name)
                if shard_rows is None:
                    counted = self._count_shard_rows_up_to(shard_name, remaining)
                    if counted <= remaining:
                        self._exact_shard_sizes[shard_name] = counted
                        exposed_rows = counted
                    else:
                        exposed_rows = remaining
                else:
                    exposed_rows = min(shard_rows, remaining)
            self._resolved_prefix_rows[shard_name] = exposed_rows
            self._resolved_prefix_count += 1
            self._remaining_before_index.append(max(0, remaining - exposed_rows))

    def _get_shard_limit(self, shard_name: str) -> int:
        shard_index = self._shard_name_to_index[shard_name]
        self._resolve_prefix_until(shard_index)
        remaining = self._remaining_before_index[shard_index]
        if remaining <= 0:
            return 0
        if shard_name in self._resolved_prefix_rows:
            return self._resolved_prefix_rows[shard_name]
        shard_rows = self._get_known_shard_size(shard_name)
        return remaining if shard_rows is None else min(shard_rows, remaining)

    @property
    def shard_names(self) -> Sequence[str]:
        return self._shard_names

    def num_shards(self) -> int:
        return len(self._shard_names)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Open ``shard_name`` capped at this shard's remaining row budget."""
        return itertools.islice(self._source.open_shard(shard_name), self._get_shard_limit(shard_name))

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Open ``shard_name`` at ``row`` within this shard's row budget."""
        shard_limit = self._get_shard_limit(shard_name)
        if row >= shard_limit:
            return iter(())
        return itertools.islice(self._source.open_shard_at_row(shard_name, row), shard_limit - row)

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return self._source.delivers_all_metadata_rows

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        """Return :class:`ShardInfo` with ``num_rows`` capped to the exposed budget."""
        shard_index = self._shard_name_to_index[shard_name]
        self._resolve_prefix_until(shard_index)
        base_info = self._source.get_shard_info(shard_name)
        remaining = self._remaining_before_index[shard_index]
        if remaining <= 0:
            shard_limit: int | None = 0
        elif shard_name in self._resolved_prefix_rows:
            shard_limit = self._resolved_prefix_rows[shard_name]
        else:
            shard_rows = self._get_known_shard_size(shard_name)
            shard_limit = None if shard_rows is None else min(shard_rows, remaining)
        if base_info is None:
            return ShardInfo(shard_id=shard_index, shard_name=shard_name, num_rows=shard_limit)
        try:
            return replace(base_info, num_rows=shard_limit)
        except TypeError:
            return ShardInfo(
                shard_id=getattr(base_info, "shard_id", shard_index),
                shard_name=getattr(base_info, "shard_name", shard_name),
                num_rows=shard_limit,
                byte_size=getattr(base_info, "byte_size", None),
                url=getattr(base_info, "url", None),
                checksum=getattr(base_info, "checksum", None),
            )

    def __len__(self) -> int:
        self._resolve_prefix_until(len(self._shard_names))
        return self._max_rows - self._remaining_before_index[-1]

    def __repr__(self) -> str:
        return f"LimitedShardedSource({self._source!r}, max_rows={self._max_rows})"
