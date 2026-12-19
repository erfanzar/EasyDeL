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

"""Data loading, batch collation, background prefetching, and JAX pre-sharding."""

from __future__ import annotations

import asyncio
import logging
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np

from easydel.infra.sharding import MeshLike

from ..core.config import LoadStageConfig
from ..core.protocols import AsyncDataset, BaseStage, PipelineContext, ShardedDataSource

if tp.TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from jax.sharding import NamedSharding

logger = logging.getLogger(__name__)


def collate_batch(examples: list[dict]) -> dict[str, np.ndarray]:
    """Stack row dicts into a batch dict, using 1-D object arrays for null or ragged fields."""
    if not examples:
        return {}
    keys = dict.fromkeys(key for example in examples for key in example)
    batch = {}
    for key in keys:
        values = [ex.get(key) for ex in examples]
        if any(value is None for value in values):
            batch[key] = np.empty(len(values), dtype=object)
            batch[key][:] = values
            continue
        try:
            batch[key] = np.stack(values, axis=0)
        except (ValueError, TypeError):
            batch[key] = np.array(values, dtype=object)
    return batch


def batch_iterator(
    source: Iterator[dict],
    batch_size: int,
    drop_last: bool = True,
    collate_fn: tp.Callable[[list[dict]], tp.Any] | None = None,
) -> Iterator[tp.Any]:
    """Group items from ``source`` into batches of ``batch_size`` and apply ``collate_fn``."""
    collate = collate_fn if collate_fn is not None else collate_batch
    batch = []
    for item in source:
        batch.append(item)
        if len(batch) >= batch_size:
            yield collate(batch)
            batch = []
    if batch and not drop_last:
        yield collate(batch)


def _put_interruptible(buffer: Queue, stop_event: Event, item) -> bool:
    while not stop_event.is_set():
        try:
            buffer.put(item, timeout=0.5)
            return True
        except Full:
            continue
    return False


def _prefetch_worker_body(source, buffer: Queue, stop_event: Event, sentinel) -> None:
    try:
        for item in source:
            if not _put_interruptible(buffer, stop_event, item):
                return
    except Exception as e:
        _put_interruptible(buffer, stop_event, e)
    finally:
        try:
            close = getattr(source, "close", None)
            if close is not None:
                close()
        except Exception as error:
            _put_interruptible(buffer, stop_event, error)
        finally:
            _put_interruptible(buffer, stop_event, sentinel)


class PrefetchIterator:
    """Single-thread background prefetcher with bounded queue and exception propagation."""

    def __init__(self, source: Iterator, buffer_size: int = 4, num_workers: int = 2):
        del num_workers
        self._source = source
        self._buffer: Queue = Queue(maxsize=buffer_size)
        self._stop_event = Event()
        self._sentinel = object()
        self._worker: Thread | None = None
        self._started = False
        self._finished = False

    def _start(self):
        if not self._started:
            # Avoid holding a bound-method reference to self so __del__ can reclaim abandoned iterators.
            self._worker = Thread(
                target=_prefetch_worker_body,
                args=(self._source, self._buffer, self._stop_event, self._sentinel),
                daemon=True,
            )
            self._worker.start()
            self._started = True

    def __iter__(self):
        return self

    def __next__(self):
        if self._finished:
            raise StopIteration
        self._start()
        while True:
            try:
                item = self._buffer.get(timeout=60.0)
                break
            except Empty:
                if self._worker is not None and not self._worker.is_alive():
                    self.close()
                    raise StopIteration from None
        if item is self._sentinel:
            self.close()
            raise StopIteration
        if isinstance(item, Exception):
            self.close()
            raise item
        return item

    def close(self):
        """Signal the producer thread to exit and wait up to 1 second."""
        self._finished = True
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


@dataclass
class ShardingSpec:
    """Per-field :class:`jax.sharding.PartitionSpec` mapping applied via MPMD-aware ``device_put``."""

    mesh: MeshLike | None = None
    partition_specs: dict[str, tp.Any] = field(default_factory=dict)

    def apply(self, batch: dict[str, np.ndarray]) -> dict[str, tp.Any]:
        """Place batch arrays onto ``self.mesh`` according to ``partition_specs``."""
        if self.mesh is None:
            return batch
        import jax
        import spectrax as spx
        from jax.sharding import PartitionSpec

        result = {}
        with spx.sharding.use_mesh(self.mesh):
            for key, arr in batch.items():
                spec = self.partition_specs.get(key, PartitionSpec())
                sharding = spx.get_corrected_named_sharding(tuple(arr.shape), spec, raise_mesh_error=False)
                result[key] = jax.device_put(arr, sharding)
        return result


def preshard_batch(
    batch: dict[str, np.ndarray],
    sharding_map: Mapping[str, NamedSharding] | None,
) -> dict[str, tp.Any]:
    """Place each array in ``batch`` onto devices when present in ``sharding_map``."""
    if sharding_map is None:
        return batch
    import jax

    return {
        key: jax.device_put(arr, sharding) if (sharding := sharding_map.get(key)) is not None else arr
        for key, arr in batch.items()
    }


class AsyncDataLoader(AsyncDataset[dict]):
    """Streaming async/sync data loader with shuffling, batching, pre-sharding, and prefetching."""

    def __init__(
        self,
        source: ShardedDataSource,
        batch_size: int = 8,
        prefetch_enabled: bool = True,
        prefetch_workers: int = 2,
        prefetch_buffer_size: int = 4,
        shuffle_buffer_size: int | None = None,
        drop_last: bool = True,
        sharding_map: Mapping[str, NamedSharding] | None = None,
        seed: int | None = None,
        collate_fn: tp.Callable[[list[dict]], dict] | None = None,
        prefetch_to_device: bool = False,
        context: PipelineContext | None = None,
        dataset_name: str = "dataset",
    ):
        self._source = source
        self._batch_size = batch_size
        self._prefetch_enabled = prefetch_enabled
        self._prefetch_workers = prefetch_workers
        self._prefetch_buffer_size = prefetch_buffer_size
        self._shuffle_buffer_size = shuffle_buffer_size
        self._drop_last = drop_last
        self._sharding_map = sharding_map
        self._seed = seed
        self._collate_fn = collate_fn
        self._prefetch_to_device = prefetch_to_device
        self._context = context
        self._dataset_name = dataset_name
        self._exhausted = False
        self._epoch_counter = 0

    async def aget(self, _index: int) -> dict:
        raise NotImplementedError("AsyncDataLoader does not support random access")

    async def __aiter__(self):
        iterator = self._create_iterator()
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor(max_workers=1)

        def get_next():
            try:
                return next(iterator)
            except StopIteration:
                return None

        try:
            while True:
                batch = await loop.run_in_executor(executor, get_next)
                if batch is None:
                    self._exhausted = True
                    break
                yield batch
        finally:
            executor.shutdown(wait=False)

    def _create_iterator(self) -> Iterator[dict]:
        examples: Iterator[dict] = (
            example for shard_name in self._source.shard_names for example in self._source.open_shard(shard_name)
        )
        if self._shuffle_buffer_size:
            examples = self._shuffle_stream(examples, self._shuffle_buffer_size)

        batches: Iterator[dict] = batch_iterator(
            examples, self._batch_size, self._drop_last, collate_fn=self._collate_fn
        )
        if self._sharding_map:
            batches = (preshard_batch(b, self._sharding_map) for b in batches)
        elif self._prefetch_to_device:
            import jax

            batches = (jax.device_put(batch) for batch in batches)

        if self._prefetch_enabled:
            batches = PrefetchIterator(
                batches,
                buffer_size=self._prefetch_buffer_size,
                num_workers=self._prefetch_workers,
            )
        return self._track_batches(batches) if self._context is not None else batches

    def _track_batches(self, batches: Iterator[dict]) -> Iterator[dict]:
        context = self._context
        assert context is not None
        self._exhausted = False
        try:
            for batch in context.observe_rows(batches, "load", self._dataset_name):
                context.update_step(context.step + 1)
                yield batch
            self._exhausted = True
            context.update_epoch(context.epoch + 1)
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                close()

    def _shuffle_stream(self, stream: Iterator[dict], buffer_size: int) -> Iterator[dict]:
        import random

        epoch = self._epoch_counter
        self._epoch_counter += 1
        rng = random.Random(self._seed + epoch) if self._seed is not None else random.Random()
        buffer: list[dict] = []
        for item in stream:
            if len(buffer) < buffer_size:
                buffer.append(item)
            else:
                idx = rng.randrange(0, buffer_size)
                yield buffer[idx]
                buffer[idx] = item
        rng.shuffle(buffer)
        yield from buffer

    def get_output_sharding(self) -> Mapping[str, NamedSharding] | None:
        return self._sharding_map

    @property
    def is_exhausted(self) -> bool:
        return self._exhausted

    def __iter__(self) -> Iterator[dict]:
        return self._create_iterator()


class LoadStage(BaseStage):
    """Pipeline stage wrapping each :class:`ShardedDataSource` in an :class:`AsyncDataLoader`."""

    def __init__(self, config: LoadStageConfig | None = None):
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or LoadStageConfig()

    @property
    def name(self) -> str:
        return "load"

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, AsyncDataLoader]:
        """Wrap every source in ``data`` into a configured :class:`AsyncDataLoader`."""
        cfg = self._stage_config
        result = {}
        for ds_name, source in data.items():
            result[ds_name] = AsyncDataLoader(
                source=source,
                batch_size=cfg.batch_size,
                prefetch_enabled=cfg.prefetch_enabled,
                prefetch_workers=cfg.prefetch_workers,
                prefetch_buffer_size=cfg.prefetch_buffer_size,
                shuffle_buffer_size=cfg.shuffle_buffer_size,
                drop_last=cfg.drop_last,
                seed=context.seed,
                collate_fn=cfg.collate_fn,
                prefetch_to_device=cfg.prefetch_to_device,
                context=context,
                dataset_name=ds_name,
            )
            logger.info(f"Created loader for '{ds_name}' with batch_size={cfg.batch_size}")
        return result


def create_data_iterator(
    dataset,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = False,
    prefetch: bool = True,
    prefetch_workers: int = 2,
    prefetch_buffer: int = 4,
    shuffle_buffer: int | None = None,
    seed: int | None = None,
) -> Iterator:
    """Shuffle, batch into lists, and optionally background-prefetch an iterable dataset."""
    if shuffle:
        try:
            dataset = dataset.shuffle(buffer_size=shuffle_buffer or 10000, seed=seed)
        except TypeError:
            dataset = dataset.shuffle(seed=seed)

    it = iter(dataset)
    if batch_size and batch_size > 1:
        it = batch_iterator(it, batch_size, drop_last=drop_last, collate_fn=lambda batch: batch)
    if prefetch:
        return PrefetchIterator(it, buffer_size=prefetch_buffer, num_workers=prefetch_workers)
    return it
