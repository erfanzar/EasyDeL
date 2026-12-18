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

"""Core protocols and abstractions for the data management pipeline."""

from __future__ import annotations

import importlib
import typing as tp
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

if tp.TYPE_CHECKING:
    from jax.sharding import NamedSharding

    from .config import PipelineConfig

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)
DatasetLike = "Dataset | IterableDataset | Iterator[dict]"


@dataclass
class ShardInfo:
    """Metadata descriptor for a single shard of a sharded dataset."""

    shard_id: int
    shard_name: str
    num_rows: int | None = None
    byte_size: int | None = None
    url: str | None = None
    checksum: str | None = None


class ShardedDataSource(ABC, Generic[T_co]):
    """Abstract base class for shard-oriented data sources with a fluent transform DSL.

    Exposes deterministic ``shard_names`` and lazy ``open_shard`` / ``open_shard_at_row``
    iteration for distributed reading and ``(shard_index, row)`` checkpoint resumption.
    """

    @property
    @abstractmethod
    def shard_names(self) -> Sequence[str]:
        """Return deterministic, ordered shard identifiers accepted by :meth:`open_shard`."""
        ...

    @abstractmethod
    def num_shards(self) -> int:
        """Return the number of shards (equal to ``len(self.shard_names)``)."""
        ...

    @abstractmethod
    def open_shard(self, shard_name: str) -> Iterator[T_co]:
        """Open a shard and lazily yield its examples in shard-local order."""
        ...

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        """Return best-effort metadata for ``shard_name``, or ``None`` if unavailable."""
        return None

    @property
    def delivers_all_metadata_rows(self) -> bool:
        """Whether iterating a shard delivers exactly ``ShardInfo.num_rows`` rows.

        Wrappers fall back to sequential replay when ``False`` so metadata-based seek
        arithmetic never misaligns with delivered rows.
        """
        return True

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[T_co]:
        """Open ``shard_name`` and skip the first ``row`` examples (subclasses may seek)."""
        it = self.open_shard(shard_name)
        for _ in range(row):
            next(it, None)
        return it

    def iter_shards(
        self,
        shard_indices: Sequence[int] | None = None,
        start_shard: int = 0,
        start_row: int = 0,
    ) -> Iterator[T_co]:
        """Iterate over a subset of shards starting at ``(start_shard, start_row)``."""
        indices = shard_indices if shard_indices is not None else range(self.num_shards())
        for i, shard_idx in enumerate(indices):
            if i < start_shard:
                continue
            shard_name = self.shard_names[shard_idx]
            shard_iter = (
                self.open_shard_at_row(shard_name, start_row)
                if i == start_shard and start_row > 0
                else self.open_shard(shard_name)
            )
            yield from shard_iter

    def map(self, fn: tp.Callable[[T_co], T]) -> MappedShardedDataSource[T]:
        """Lazily apply ``fn`` to every example while preserving shard layout."""
        return MappedShardedDataSource(self, fn)

    def transform(self, transform: tp.Any) -> ShardedDataSource:
        """Wrap this source with a :class:`Transform` or :class:`ExpandTransform`."""
        transformed_source = importlib.import_module("easydel.data.transforms.source").TransformedShardedSource
        return transformed_source(tp.cast("ShardedDataSource[dict[str, Any]]", self), transform)

    def filter(self, predicate: tp.Callable[[T_co], bool]) -> ShardedDataSource[T_co]:
        """Lazily retain only examples satisfying ``predicate``."""
        filter_transform = importlib.import_module("easydel.data.transforms.filter_ops").FilterTransform
        return tp.cast(
            "ShardedDataSource[T_co]",
            self.transform(filter_transform(tp.cast(tp.Callable[[dict[str, Any]], bool], predicate))),
        )

    def __len__(self) -> int:
        """Return total row count when known; streaming sources raise ``TypeError``."""
        raise TypeError(f"{type(self).__name__} has no len()")

    def shuffle(
        self,
        buffer_size: int = 1000,
        seed: int | None = None,
        shuffle_shards: bool = True,
    ) -> ShardedDataSource:
        """Globally shuffle rows through a seeded streaming reservoir."""
        shuffled_source = importlib.import_module("easydel.data.transforms.source").ShuffledShardedSource
        return shuffled_source(
            tp.cast("ShardedDataSource[dict[str, Any]]", self),
            buffer_size=buffer_size,
            seed=seed,
            shuffle_shards=shuffle_shards,
        )

    def rename_fields(self, mapping: dict[str, str]) -> ShardedDataSource:
        """Rename keys in each row according to ``mapping``."""
        rename_fields = importlib.import_module("easydel.data.transforms.field_ops").RenameFields
        return self.transform(rename_fields(mapping))

    def select_fields(self, fields: list[str]) -> ShardedDataSource:
        """Project each row to only the keys in ``fields``."""
        select_fields = importlib.import_module("easydel.data.transforms.field_ops").SelectFields
        return self.transform(select_fields(fields))

    def drop_fields(self, fields: list[str]) -> ShardedDataSource:
        """Remove the keys in ``fields`` from each row."""
        drop_fields = importlib.import_module("easydel.data.transforms.field_ops").DropFields
        return self.transform(drop_fields(fields))

    def apply_chat_template(
        self,
        tokenizer: tp.Any,
        messages_field: str = "messages",
        output_field: str = "text",
        **kwargs,
    ) -> ShardedDataSource:
        """Render conversational rows into text via ``tokenizer.apply_chat_template``."""
        chat_transform = importlib.import_module("easydel.data.transforms.chat_template").ChatTemplateTransform
        return self.transform(
            chat_transform(
                tokenizer=tokenizer,
                messages_field=messages_field,
                output_field=output_field,
                **kwargs,
            )
        )


class _DelegatingShardedSource(ShardedDataSource[T_co], Generic[T_co]):
    """Base wrapper forwarding shard discovery, metadata, seeking, and length to ``self._source``."""

    def __init__(self, source: ShardedDataSource):
        self._source = source

    @property
    def shard_names(self) -> Sequence[str]:
        return self._source.shard_names

    def num_shards(self) -> int:
        return self._source.num_shards()

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        return self._source.get_shard_info(shard_name)

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return self._source.delivers_all_metadata_rows

    @property
    def estimated_length(self) -> int | None:
        if not self.delivers_all_metadata_rows:
            return None
        return getattr(self._source, "estimated_length", None)

    def open_shard(self, shard_name: str) -> Iterator[T_co]:
        return self._source.open_shard(shard_name)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[T_co]:
        return self._source.open_shard_at_row(shard_name, row)

    def __len__(self) -> int:
        return len(self._source)


class MappedShardedDataSource(_DelegatingShardedSource[T], Generic[T]):
    """Lazy :class:`ShardedDataSource` wrapper that applies a pure function to every row."""

    def __init__(self, source: ShardedDataSource, fn: tp.Callable[[Any], T]):
        super().__init__(source)
        self._fn = fn

    def open_shard(self, shard_name: str) -> Iterator[T]:
        """Yield ``fn(x)`` for each example in ``shard_name``."""
        for example in self._source.open_shard(shard_name):
            yield self._fn(example)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[T]:
        """Yield ``fn(x)`` for each example in ``shard_name`` starting at ``row``."""
        for example in self._source.open_shard_at_row(shard_name, row):
            yield self._fn(example)


@runtime_checkable
class AsyncDatasetProtocol(Protocol[T_co]):
    """Structural protocol for async-first JAX-friendly datasets."""

    async def aget(self, index: int) -> T_co: ...

    async def __aiter__(self) -> AsyncIterator[T_co]: ...

    def get_output_sharding(self) -> Mapping[str, NamedSharding] | None: ...

    @property
    def is_exhausted(self) -> bool: ...


class AsyncDataset(ABC, Generic[T]):
    """Base class for async-first datasets with synchronous compatibility bridges."""

    @abstractmethod
    async def aget(self, index: int) -> T:
        """Asynchronously retrieve the dataset item at ``index``."""
        ...

    @abstractmethod
    async def __aiter__(self) -> AsyncIterator[T]:
        """Asynchronously iterate over dataset items."""
        ...

    async def abatch(self, indices: Sequence[int]) -> list[T]:
        """Concurrently fetch ``indices`` via :meth:`aget` in input order."""
        import asyncio

        return list(await asyncio.gather(*[self.aget(i) for i in indices]))

    def get_output_sharding(self) -> Mapping[str, NamedSharding] | None:
        """Return optional per-field :class:`jax.sharding.NamedSharding` hints."""
        return None

    @property
    def is_exhausted(self) -> bool:
        """Whether the dataset has reached end-of-stream."""
        return False

    @staticmethod
    def _event_loop():
        import asyncio

        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    def get(self, index: int) -> T:
        """Synchronously retrieve the item at ``index`` by driving :meth:`aget`."""
        return self._event_loop().run_until_complete(self.aget(index))

    def __iter__(self) -> Iterator[T]:
        """Materialise :meth:`__aiter__` and return a synchronous iterator."""

        async def _collect():
            return [item async for item in self]

        return iter(self._event_loop().run_until_complete(_collect()))


@runtime_checkable
class PipelineStage(Protocol):
    """Structural protocol implemented by every pipeline stage."""

    @property
    def name(self) -> str: ...

    def process(self, data: Any, context: PipelineContext) -> Any: ...

    def validate_config(self, config: dict) -> bool: ...


class BaseStage(ABC):
    """Concrete base class for pipeline stages with config and metrics storage."""

    def __init__(self, config: dict | None = None):
        self._config = config or {}
        self._metrics: dict[str, Any] = {}

    @property
    @abstractmethod
    def name(self) -> str:
        """Short stage identifier used in logs and metric namespaces."""
        ...

    @abstractmethod
    def process(self, data: Any, context: PipelineContext) -> Any:
        """Transform upstream ``data`` using shared ``context``."""
        ...

    def validate_config(self, config: dict) -> bool:
        """Validate stage-local configuration; returns ``True`` by default."""
        return True

    def get_metrics(self) -> dict[str, Any]:
        """Return a shallow copy of recorded stage metrics."""
        return self._metrics.copy()

    def _update_metric(self, key: str, value: Any):
        self._metrics[key] = value


@dataclass
class PipelineContext:
    """Mutable cross-stage state carrying config, counters, metrics, tokenizers, and caches."""

    config: PipelineConfig
    seed: int | None = None
    step: int = 0
    epoch: int = 0
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    _tokenizers: dict[str, Any] = field(default_factory=dict, repr=False)
    _cache_manager: Any = field(default=None, repr=False)
    _dataset_cache_managers: dict[str, Any] = field(default_factory=dict, repr=False)

    def get_tokenizer(self, name_or_path: str) -> Any:
        """Load and cache a HuggingFace tokenizer for ``name_or_path``."""
        if name_or_path not in self._tokenizers:
            from transformers import AutoTokenizer

            self._tokenizers[name_or_path] = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
        return self._tokenizers[name_or_path]

    def update_step(self, step: int):
        """Set the pipeline step counter."""
        self.step = step

    def update_epoch(self, epoch: int):
        """Set the pipeline epoch counter."""
        self.epoch = epoch

    def record_metric(self, stage: str, key: str, value: Any):
        """Store ``value`` under ``metrics[stage][key]`` when metrics are enabled."""
        observability = getattr(self.config, "observability", None)
        if observability is not None and not observability.metrics_enabled:
            return
        self.metrics.setdefault(stage, {})[key] = value

    def observe_rows(self, rows: Iterator[T], stage: str, dataset: str) -> Iterator[T]:
        """Yield ``rows`` unchanged while tracking configured progress, logs, and throughput metrics."""
        import json
        import logging
        import time

        from .config import ObservabilityConfig

        options = getattr(self.config, "observability", None) or ObservabilityConfig()
        log = logging.getLogger(f"easydel.data.pipeline.{id(self)}")
        log.setLevel(options.log_level)
        progress = None
        task = None
        if options.progress_enabled and options.progress_type == "tqdm":
            from tqdm.auto import tqdm

            progress = tqdm(desc=f"{stage}: {dataset}", unit="rows")
        elif options.progress_enabled and options.progress_type == "rich":
            from rich.progress import Progress

            progress = Progress()
            task = progress.add_task(f"{stage}: {dataset}", total=None)
            progress.start()
        count = 0
        started = time.monotonic()
        try:
            for item in rows:
                count += 1
                if progress is not None:
                    if options.progress_type == "rich":
                        progress.update(task, advance=1)
                    else:
                        progress.update(1)
                if count % max(options.log_interval, 1) == 0:
                    if options.progress_enabled and options.progress_type == "json":
                        log.info(json.dumps({"stage": stage, "dataset": dataset, "rows": count}))
                    else:
                        log.info("%s: %s processed %d rows", stage, dataset, count)
                yield item
        finally:
            if progress is not None:
                if options.progress_type == "rich":
                    progress.stop()
                else:
                    progress.close()
            elapsed = time.monotonic() - started
            previous = self.metrics.get(stage, {})
            total_rows = previous.get(f"{dataset}_rows", 0) + count
            total_seconds = previous.get(f"{dataset}_seconds", 0.0) + elapsed
            self.record_metric(stage, f"{dataset}_rows", total_rows)
            self.record_metric(stage, f"{dataset}_seconds", total_seconds)
            self.record_metric(stage, f"{dataset}_rows_per_second", total_rows / max(total_seconds, 1e-9))
            close = getattr(rows, "close", None)
            if close is not None:
                close()

    def get_metrics(self) -> dict[str, dict[str, Any]]:
        """Return a shallow copy of recorded metrics grouped by stage."""
        return self.metrics.copy()

    def get_cache_manager(self, dataset_name: str | None = None) -> Any:
        """Resolve the cache manager, honoring per-dataset disable and ``cache_path`` overrides."""
        from dataclasses import replace

        from .config import PipelineConfig

        if dataset_name is None or not isinstance(self.config, PipelineConfig):
            return self.cache_manager
        dataset = self.config.get_dataset_by_name(dataset_name)
        if not self.config.cache.enabled or (dataset is not None and not dataset.cache_enabled):
            return None
        if dataset is None or dataset.cache_path is None:
            return self.cache_manager
        if dataset_name not in self._dataset_cache_managers:
            cache_config = replace(self.config.cache, cache_dir=dataset.cache_path)
            self._dataset_cache_managers[dataset_name] = PipelineContext(
                config=replace(self.config, cache=cache_config)
            ).cache_manager
        return self._dataset_cache_managers[dataset_name]

    @property
    def cache_manager(self) -> Any:
        """Lazily construct the shared :class:`TreeCacheManager` (or ``None`` when disabled)."""
        if self._cache_manager is None:
            from ..execution.cache import TreeCacheManager
            from .config import CacheStageConfig

            cache_config = self.config.get("cache") if isinstance(self.config, dict) else self.config.cache
            if isinstance(cache_config, dict):
                cache_config = CacheStageConfig(**cache_config)
            cache_config = cache_config or CacheStageConfig()
            if not cache_config.enabled:
                return None
            self._cache_manager = TreeCacheManager(
                cache_dir=cache_config.cache_dir,
                memory_size=cache_config.memory_cache_size,
                disk_expiry=cache_config.disk_cache_expiry,
                compression=cache_config.compression,
                cache_type=cache_config.cache_type,
                hash_fn=cache_config.hash_fn,
            )
        return self._cache_manager


@dataclass
class ResumeState:
    """Serializable checkpoint of sharded pipeline iteration position."""

    shard_index: int = 0
    row_index: int = 0
    epoch: int = 0
    step: int = 0
    dataset_states: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "shard_index": self.shard_index,
            "row_index": self.row_index,
            "epoch": self.epoch,
            "step": self.step,
            "dataset_states": self.dataset_states,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ResumeState:
        """Deserialize from a dictionary produced by :meth:`to_dict`."""
        return cls(
            shard_index=data.get("shard_index", 0),
            row_index=data.get("row_index", 0),
            epoch=data.get("epoch", 0),
            step=data.get("step", 0),
            dataset_states=data.get("dataset_states", {}),
        )
