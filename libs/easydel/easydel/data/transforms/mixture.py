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

"""Deterministic block-based dataset mixing and dynamic curriculum weight scheduling."""

from __future__ import annotations

import copy
import itertools
import logging
import math
import typing as tp
import zlib
from dataclasses import dataclass

import numpy as np

from ..core.config import MixStageConfig, WeightSchedulePoint
from ..core.protocols import BaseStage, PipelineContext, ShardedDataSource

if tp.TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)

_PROBE_EMPTY = object()

STOP_STRATEGIES: tuple[str, ...] = ("restart", "first_exhausted", "all_exhausted", "error")
DATASET_ID_FIELD = "_dataset_id"
ASSISTANT_ONLY_FIELD = "_assistant_only"
DATASET_ID_TOKEN_FIELD = "dataset_ids"
ASSISTANT_ONLY_TOKEN_FIELD = "assistant_only_mask"
DEFAULT_DRAW_LOG_INTERVAL = 262_144


def largest_remainder_counts(weights: np.ndarray, block_size: int) -> np.ndarray:
    """Split ``block_size`` slots across datasets using largest-remainder rounding."""
    exact = weights * block_size
    counts = np.floor(exact).astype(int)
    remainder = int(block_size - counts.sum())
    if remainder > 0:
        order = np.argsort(-(exact - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def _validate_and_normalize_weights(names: Sequence[str], weights: dict[str, float] | None) -> np.ndarray:
    n = len(names)
    if weights is None:
        return np.ones(n, dtype=np.float64) / n
    if not isinstance(weights, dict):
        raise TypeError(f"weights must be a dict or None, got {type(weights).__name__}")
    missing = set(names) - set(weights.keys())
    if missing:
        raise ValueError(f"Weight keys must match source names. Missing: {sorted(missing)}")
    extra = set(weights.keys()) - set(names)
    if extra:
        raise ValueError(f"Weight keys must match source names. Extra: {sorted(extra)}")
    negative = {name: weights[name] for name in names if float(weights[name]) < 0}
    if negative:
        raise ValueError(f"Mixture weights must be non-negative; got {negative}.")
    ws = np.array([float(weights[name]) for name in names], dtype=np.float64)
    if not np.isfinite(ws).all() or ws.sum() <= 0:
        raise ValueError("Sum of mixture weights must be finite and > 0.")
    return ws / ws.sum()


class WeightScheduler:
    """Step-indexed interpolator producing curriculum mixing weights (``step``, ``linear``, ``cosine``)."""

    def __init__(self, schedule: list[WeightSchedulePoint], interpolation: str = "step"):
        if not schedule:
            raise ValueError("Schedule must have at least one point")
        self._schedule = sorted(schedule, key=lambda p: p.step)
        self._interpolation = interpolation
        self._dataset_names = list(self._schedule[0].weights.keys())
        for point in self._schedule:
            if set(point.weights.keys()) != set(self._dataset_names):
                raise ValueError("All schedule points must have the same dataset names")

    def get_weights(self, step: int) -> dict[str, float]:
        """Resolve normalized mixing weights at ``step``."""
        if step <= self._schedule[0].step:
            return self._schedule[0].weights.copy()
        if step >= self._schedule[-1].step:
            return self._schedule[-1].weights.copy()

        for i in range(len(self._schedule) - 1):
            if self._schedule[i].step <= step < self._schedule[i + 1].step:
                start, end = self._schedule[i], self._schedule[i + 1]
                break
        else:
            return self._schedule[-1].weights.copy()

        if self._interpolation == "step":
            return start.weights.copy()

        progress = (step - start.step) / (end.step - start.step)
        if self._interpolation == "cosine":
            progress = (1 - math.cos(progress * math.pi)) / 2

        result = {
            name: start.weights[name] + progress * (end.weights[name] - start.weights[name])
            for name in self._dataset_names
        }
        total = sum(result.values())
        return {k: v / total for k, v in result.items()} if total > 0 else result

    @property
    def dataset_names(self) -> list[str]:
        return self._dataset_names.copy()


@dataclass
class MixedShardState:
    """Resumable position marker for an in-progress :class:`MixedShardedSource` stream."""

    source_index: int
    shard_index: int
    row_index: int
    block_index: int = 0
    examples_yielded: int = 0
    seed: int | None = None


class MixedShardedSource(ShardedDataSource[dict]):
    """:class:`ShardedDataSource` implementing deterministic block-based weighted mixing."""

    def __init__(
        self,
        sources: dict[str, ShardedDataSource],
        weights: dict[str, float] | None = None,
        block_size: int = 1000,
        seed: int | None = None,
        stop_strategy: str = "restart",
        weight_scheduler: WeightScheduler | None = None,
        reshuffle_on_restart: bool = False,
        attach_dataset_ids: bool = False,
        draw_log_interval: int = DEFAULT_DRAW_LOG_INTERVAL,
    ):
        if not sources:
            raise ValueError("No datasets to mix")
        if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if stop_strategy not in STOP_STRATEGIES:
            raise ValueError(f"stop_strategy must be one of {STOP_STRATEGIES}, got {stop_strategy!r}")
        if weight_scheduler is not None and set(weight_scheduler.dataset_names) != set(sources.keys()):
            raise ValueError(
                "weight_scheduler dataset names must match source names exactly; schedule has "
                f"{sorted(weight_scheduler.dataset_names)}, sources are {sorted(sources.keys())}."
            )
        if int(draw_log_interval) < 0:
            raise ValueError("draw_log_interval must be >= 0")

        self._sources = sources
        self._names = list(sources.keys())
        self._block_size = block_size
        self._seed = seed if seed is not None else int(np.random.SeedSequence().entropy)
        self._stop_strategy = stop_strategy
        self._weight_scheduler = weight_scheduler
        self._reshuffle_on_restart = bool(reshuffle_on_restart)
        self._attach_dataset_ids = bool(attach_dataset_ids)
        self._dataset_ids = {name: index for index, name in enumerate(self._names)}
        self._draw_log_interval = int(draw_log_interval)
        self.last_draw_counts: dict[str, int] = dict.fromkeys(self._names, 0)
        self.last_epochs: dict[str, int] = dict.fromkeys(self._names, 0)

        norm_ws = _validate_and_normalize_weights(self._names, weights)
        self._weights = {name: float(norm_ws[i]) for i, name in enumerate(self._names)}

        base_counts = self._compute_counts(self._weights)
        if self._stop_strategy in ("restart", "error"):
            self._raise_if_starved(self._weights, base_counts, what="static weights")
            if weight_scheduler is not None:
                for point in weight_scheduler._schedule:
                    self._raise_if_starved(point.weights, self._compute_counts(point.weights), what=f"knot {point.step}")
        for name in self._names if weight_scheduler is None else ():
            exact = self._weights[name] * float(block_size)
            if exact > 0:
                rel_bias = abs(base_counts[name] - exact) / exact
                if rel_bias > 0.02:
                    logger.warning(
                        "Mixture rounding bias: source %r gets %d rows/block vs exact %.3f (%.1f%% relative, "
                        "same sign every block). Raise block_size to shrink it.",
                        name,
                        base_counts[name],
                        exact,
                        100.0 * rel_bias,
                    )

    @property
    def shard_names(self) -> Sequence[str]:
        return ["mixed_shard_0"]

    def num_shards(self) -> int:
        return 1

    def _get_weights_for_step(self, step: int) -> dict[str, float]:
        return self._weight_scheduler.get_weights(step) if self._weight_scheduler is not None else self._weights

    def _compute_counts(self, weights: dict[str, float]) -> dict[str, int]:
        ws = np.array([weights.get(name, 0) for name in self._names], dtype=np.float64)
        if not np.all(np.isfinite(ws)) or np.any(ws < 0) or ws.sum() <= 0:
            raise ValueError("Mixture weights must be finite, nonnegative and have a positive sum")
        counts_arr = largest_remainder_counts(ws / ws.sum(), self._block_size)
        return {name: int(counts_arr[i]) for i, name in enumerate(self._names)}

    def _raise_if_starved(self, weights: dict[str, float], counts: dict[str, int], *, what: str) -> None:
        starved = [name for name in self._names if float(weights.get(name, 0)) > 0 and counts.get(name, 0) == 0]
        if starved:
            raise ValueError(
                f"Mixture starvation ({what}): sources {starved} would receive ZERO rows per block "
                f"(weight * block_size < 1 at block_size={self._block_size}). Raise block_size, raise the "
                "weight, or drop the source."
            )

    def _block_source_ids(self, block_idx: int, examples_emitted: int, excluded: set[str] | None = None) -> list[str]:
        weights = self._get_weights_for_step(examples_emitted)
        if excluded:
            weights = {name: weight for name, weight in weights.items() if name not in excluded}
        if not any(weights.get(name, 0) > 0 for name in self._names):
            return []
        ids = [name for name, count in self._compute_counts(weights).items() for _ in range(count)]
        block_seed = self._seed + block_idx if self._seed is not None else None
        np.random.default_rng(block_seed).shuffle(ids)
        return ids

    def _source_offsets_for_row(self, row: int) -> dict[str, int]:
        row = max(int(row), 0)
        offsets = dict.fromkeys(self._names, 0)
        full_blocks, partial = divmod(row, self._block_size)
        for block_idx in range(full_blocks):
            for name, count in self._compute_counts(self._get_weights_for_step(block_idx * self._block_size)).items():
                offsets[name] += count
        if partial:
            for name in self._block_source_ids(full_blocks, full_blocks * self._block_size)[:partial]:
                offsets[name] += 1
        return offsets

    def resume_state(self, row: int) -> MixedShardState:
        """Capture the exact :class:`MixedShardState` immediately following ``row`` emitted examples."""
        row = max(int(row), 0)
        stream = self._iter_positioned()
        try:
            for _ in range(row):
                if next(stream, None) is None:
                    return MixedShardState(-1, 0, 0, examples_yielded=row, seed=self._seed)
            item = next(stream, None)
            if item is None or item[1] is None:
                return MixedShardState(-1, 0, 0, examples_yielded=row, seed=self._seed)
            return item[1]
        finally:
            stream.close()

    def open_shard_from_state(self, state: MixedShardState) -> Iterator[dict]:
        """Resume iteration from a :class:`MixedShardState` captured by :meth:`resume_state`."""
        if state.source_index == -1:
            return iter(())
        resumed = copy.copy(self)
        if state.seed is not None:
            resumed._seed = state.seed
        return resumed.open_shard_at_row(self.shard_names[0], state.examples_yielded)

    def _empty_constituents(self) -> set[str]:
        empty: set[str] = set()
        for name, source in self._sources.items():
            known = self._known_source_rows(source, list(source.shard_names))
            if getattr(source, "delivers_all_metadata_rows", False) and known is not None and known[1] > 0:
                continue
            probe = self._chain_shards(source)
            try:
                if next(probe, _PROBE_EMPTY) is _PROBE_EMPTY:
                    empty.add(name)
            finally:
                probe.close()
        return empty

    def _known_shard_rows(self, source: ShardedDataSource, shard_name: str) -> int | None:
        try:
            info = source.get_shard_info(shard_name)
        except Exception:
            return None
        if info is None or info.num_rows is None:
            return None
        return max(int(info.num_rows), 0)

    def _known_source_rows(
        self, source: ShardedDataSource, shard_names: list[str]
    ) -> tuple[list[tuple[str, int]], int] | None:
        rows_by_shard = []
        total = 0
        for shard_name in shard_names:
            rows = self._known_shard_rows(source, shard_name)
            if rows is None:
                return None
            rows_by_shard.append((shard_name, rows))
            total += rows
        return rows_by_shard, total

    def open_shard(self, _shard_name: str) -> Iterator[dict]:
        """Yield mixed rows tagged with ``__source__`` (and optionally ``_dataset_id``)."""
        stream = self._iter_positioned(capture_state=False)
        try:
            for example, _ in stream:
                yield example
        finally:
            stream.close()

    def _iter_positioned(self, capture_state: bool = True) -> Iterator[tuple[dict, MixedShardState | None]]:
        def constituent(source, name, epoch):
            canonical = {shard_name: index for index, shard_name in enumerate(source.shard_names)}
            for shard_name in self._epoch_shard_order(source, name=name, epoch=epoch):
                shard_index = canonical[shard_name]
                rows = iter(source.open_shard(shard_name))
                try:
                    for row_index, example in enumerate(rows):
                        yield example, shard_index, row_index
                finally:
                    close = getattr(rows, "close", None)
                    if close is not None:
                        close()

        epochs: dict[str, int] = dict.fromkeys(self._names, 0)
        draw_counts: dict[str, int] = dict.fromkeys(self._names, 0)
        if not capture_state:
            self.last_draw_counts = draw_counts
            self.last_epochs = epochs
        next_log_rows = self._draw_log_interval if not capture_state else 0
        iters = {name: constituent(source, name, 0) for name, source in self._sources.items()}
        block_idx = 0
        examples_emitted = 0
        dead: set[str] = set()
        source_indices = {name: index for index, name in enumerate(self._names)}
        try:
            while True:
                ids = self._block_source_ids(block_idx, examples_emitted, excluded=dead)
                if not ids:
                    return
                for name in ids:
                    if name in dead:
                        continue
                    item = next(iters[name], None)
                    if item is None:
                        if self._stop_strategy == "first_exhausted":
                            return
                        if self._stop_strategy == "error":
                            raise RuntimeError(
                                f"Mixture constituent '{name}' exhausted after {examples_emitted} emitted examples "
                                "(stop_strategy='error'). If repeating this dataset is intended, use "
                                "stop_strategy='restart'."
                            )
                        if self._stop_strategy == "restart":
                            iters[name].close()
                            epochs[name] += 1
                            iters[name] = constituent(self._sources[name], name, epochs[name])
                            item = next(iters[name], None)
                        if item is None:
                            dead.add(name)
                            continue
                    example, shard_index, row_index = item
                    state = (
                        MixedShardState(
                            source_index=source_indices[name],
                            shard_index=shard_index,
                            row_index=row_index,
                            block_index=block_idx,
                            examples_yielded=examples_emitted,
                            seed=self._seed,
                        )
                        if capture_state
                        else None
                    )
                    draw_counts[name] += 1
                    yield self._tag(example, name), state
                    examples_emitted += 1
                if len(dead) == len(self._names):
                    return
                block_idx += 1
                if next_log_rows and examples_emitted >= next_log_rows:
                    next_log_rows = examples_emitted + self._draw_log_interval
                    self._log_draws(block_idx, examples_emitted, draw_counts, epochs)
        finally:
            for stream in iters.values():
                stream.close()

    def _tag(self, example: dict, name: str) -> dict:
        tagged = {**example, "__source__": name}
        if self._attach_dataset_ids:
            tagged[DATASET_ID_FIELD] = self._dataset_ids[name]
        return tagged

    @staticmethod
    def _log_draws(block_idx: int, rows: int, draw_counts: dict[str, int], epochs: dict[str, int]) -> None:
        logger.info(
            "mixture draws after %d blocks (%d rows): %s | source epochs: %s",
            block_idx,
            rows,
            dict(sorted(draw_counts.items())),
            {k: v for k, v in sorted(epochs.items()) if v},
        )

    def open_shard_at_row(self, _shard_name: str, row: int) -> Iterator[dict]:
        """Seek the virtual mixed stream to emitted offset ``row``."""
        row = max(int(row), 0)
        if row == 0:
            yield from self.open_shard(_shard_name)
            return

        if self._stop_strategy != "restart":
            logger.warning(
                "Seeked resume for MixedShardedSource is only exact for stop_strategy='restart'; "
                "falling back to sequential skip of %d mixed examples.",
                row,
            )
            yield from itertools.islice(self.open_shard(_shard_name), row, None)
            return

        empty = self._empty_constituents()
        if empty:
            logger.warning(
                "MixedShardedSource resume falls back to sequential skip of %d mixed examples "
                "because constituent(s) %s are empty.",
                row,
                sorted(empty),
            )
            yield from itertools.islice(self.open_shard(_shard_name), row, None)
            return

        if any(
            not getattr(source, "delivers_all_metadata_rows", False)
            and self._known_source_rows(source, list(source.shard_names)) is None
            for source in self._sources.values()
        ):
            yield from itertools.islice(self.open_shard(_shard_name), row, None)
            return

        offsets = self._source_offsets_for_row(row)
        epochs: dict[str, int] = dict.fromkeys(self._names, 0)
        iters = {
            name: self._chain_shards_at_row(self._sources[name], offsets[name], name=name, epochs=epochs)
            for name in self._names
        }
        block_idx, partial = divmod(row, self._block_size)
        dead: set[str] = set()

        while True:
            ids = self._block_source_ids(block_idx, block_idx * self._block_size)
            if partial:
                ids = ids[partial:]
                partial = 0
            for name in ids:
                if name in dead:
                    continue
                try:
                    yield self._tag(next(iters[name]), name)
                except StopIteration:
                    epochs[name] += 1
                    iters[name] = self._chain_epoch(self._sources[name], name=name, epoch=epochs[name])
                    try:
                        yield self._tag(next(iters[name]), name)
                    except StopIteration:
                        logger.warning(f"Dataset '{name}' is empty")
                        dead.add(name)
            if len(dead) == len(self._names):
                return
            block_idx += 1

    def _epoch_shard_order(self, source: ShardedDataSource, *, name: str, epoch: int) -> list[str]:
        shard_names = list(source.shard_names)
        if not self._reshuffle_on_restart or epoch <= 0 or len(shard_names) < 2:
            return shard_names
        np.random.default_rng((int(self._seed), zlib.crc32(name.encode("utf-8")), int(epoch))).shuffle(shard_names)
        return shard_names

    def _chain_epoch(self, source: ShardedDataSource, *, name: str, epoch: int) -> Iterator[dict]:
        if not self._reshuffle_on_restart or epoch <= 0 or len(source.shard_names) < 2:
            return self._chain_shards(source)
        return self._chain_ordered(source, self._epoch_shard_order(source, name=name, epoch=epoch))

    @staticmethod
    def _chain_ordered(source: ShardedDataSource, order: list[str]) -> Iterator[dict]:
        for shard_name in order:
            yield from source.open_shard(shard_name)

    def _chain_shards(self, source: ShardedDataSource) -> Iterator[dict]:
        for shard_name in source.shard_names:
            yield from source.open_shard(shard_name)

    def _chain_shards_at_row(
        self,
        source: ShardedDataSource,
        row: int,
        *,
        name: str = "",
        epochs: dict[str, int] | None = None,
    ) -> Iterator[dict]:
        row = max(int(row), 0)
        shard_names = list(source.shard_names)

        def _record(epoch: int) -> None:
            if epochs is not None:
                epochs[name] = int(epoch)

        if row == 0:
            _record(0)
            yield from self._chain_shards(source)
            return

        known_rows = self._known_source_rows(source, shard_names)
        if known_rows is None:
            logger.warning(
                "Cannot seek mixed constituent %s by metadata; falling back to sequential skip of %d rows.",
                type(source).__name__,
                row,
            )

        if known_rows is None or not getattr(source, "delivers_all_metadata_rows", False):
            _record(0)
            stream = self._chain_shards(source)
            consumed = 0
            try:
                while consumed < row:
                    try:
                        next(stream)
                    except StopIteration:
                        if consumed == 0:
                            return
                        stream.close()
                        epoch, residual = divmod(row, consumed)
                        _record(epoch)
                        stream = self._chain_epoch(source, name=name, epoch=epoch)
                        for _ in range(residual):
                            next(stream)
                        break
                    consumed += 1
                yield from stream
            finally:
                stream.close()
            return

        rows_by_shard, total_rows = known_rows
        if total_rows <= 0:
            _record(0)
            return

        epoch = 0
        if self._stop_strategy == "restart":
            epoch, row = divmod(row, total_rows)
        _record(epoch)

        rows_map = dict(rows_by_shard)
        remaining = row
        started = False
        for shard_name in self._epoch_shard_order(source, name=name, epoch=epoch):
            rows = rows_map[shard_name]
            if not started:
                if remaining >= rows:
                    remaining -= rows
                    continue
                yield from source.open_shard_at_row(shard_name, remaining)
                started = True
                continue
            yield from source.open_shard(shard_name)

    def __len__(self) -> int:
        return sum(len(source) for source in self._sources.values())

    def __repr__(self) -> str:
        weights_str = ", ".join(f"{k}={v:.2f}" for k, v in self._weights.items())
        return (
            f"MixedShardedSource(sources={len(self._sources)}, weights=[{weights_str}], block_size={self._block_size})"
        )


class MixStage(BaseStage):
    """Pipeline stage combining multiple named sources into ``{"mixed": MixedShardedSource}``."""

    def __init__(self, config: MixStageConfig | None = None):
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or MixStageConfig()

    @property
    def name(self) -> str:
        return "mix"

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, ShardedDataSource]:
        """Mix multiple sources in ``data`` (no-op for a single source)."""
        if not data:
            raise ValueError("No datasets to mix")
        if len(data) == 1:
            return data

        cfg = self._stage_config
        weight_scheduler = (
            WeightScheduler(schedule=cfg.weight_schedule, interpolation=cfg.weight_schedule_type)
            if cfg.weight_schedule
            else None
        )
        mixed = MixedShardedSource(
            sources=data,
            weights=cfg.weights,
            block_size=cfg.block_size,
            seed=cfg.seed if cfg.seed is not None else context.seed,
            stop_strategy=cfg.stop_strategy,
            weight_scheduler=weight_scheduler,
            reshuffle_on_restart=cfg.reshuffle_on_restart,
            attach_dataset_ids=cfg.attach_dataset_ids,
        )
        logger.info(f"Mixed {len(data)} datasets with block_size={cfg.block_size}")
        return {"mixed": mixed}


def block_mixture_interleave(
    datasets: dict[str, tp.Any],
    weights: dict[str, float] | None = None,
    block_size: int = 1000,
    seed: int | None = 42,
    stop: str = "restart",
    attach_dataset_ids: bool = False,
):
    """Create a deterministic block-interleaved HuggingFace ``IterableDataset``."""
    from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

    if not isinstance(datasets, dict):
        raise TypeError(f"datasets must be a dict, got {type(datasets).__name__}")
    dataset_names = list(datasets.keys())
    datasets_list = list(datasets.values())
    n = len(datasets_list)
    if n == 0:
        raise ValueError("No datasets to mix")
    if stop not in STOP_STRATEGIES:
        raise ValueError(f"stop must be one of {STOP_STRATEGIES}, got {stop!r}")

    ws = _validate_and_normalize_weights(dataset_names, weights)
    counts = largest_remainder_counts(ws, block_size)
    starved = [dataset_names[i] for i in range(n) if ws[i] > 0 and counts[i] == 0]
    if starved:
        raise ValueError(
            f"Mixture starvation: datasets {starved} would receive ZERO rows per block "
            f"(weight * block_size < 1 at block_size={block_size}). Raise block_size, raise the weight, "
            "or drop the dataset."
        )
    positive = {i for i in range(n) if counts[i] > 0}

    def gen():
        iters = [iter(ds) for ds in datasets_list]
        exhausted: set[int] = set()
        block_idx = 0

        def _tag(example, i):
            return {**example, DATASET_ID_FIELD: i} if attach_dataset_ids and isinstance(example, dict) else example

        def _recycle(i):
            iters[i] = iter(datasets_list[i])
            try:
                return next(iters[i])
            except StopIteration as e:
                raise ValueError(f"Dataset at index {i} is empty and cannot be restarted") from e

        while True:
            ids = [i for i, c in enumerate(counts) for _ in range(c)]
            np.random.default_rng(seed + block_idx if seed is not None else None).shuffle(ids)
            for i in ids:
                try:
                    yield _tag(next(iters[i]), i)
                except StopIteration:
                    if stop == "restart":
                        yield _tag(_recycle(i), i)
                    elif stop == "error":
                        raise RuntimeError(
                            f"stop_strategy='error': dataset {dataset_names[i]!r} exhausted during block "
                            f"{block_idx}; refusing to continue with a drifted mixture."
                        ) from None
                    elif stop == "all_exhausted":
                        exhausted.add(i)
                        if exhausted >= positive:
                            return
                        yield _tag(_recycle(i), i)
                    else:
                        return
            block_idx += 1

    return IterableDataset.from_generator(gen)
