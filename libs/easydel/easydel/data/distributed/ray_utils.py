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

"""Ray integration for distributed tokenization and parallel shard preprocessing."""

from __future__ import annotations

import itertools
import logging
import typing as tp
from dataclasses import dataclass

from ..core.config import PipelineConfig, RayConfig, TokenizerConfig, TokenizeStageConfig
from ..core.protocols import PipelineContext, ShardedDataSource, ShardInfo

if tp.TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


def _ensure_ray_init(object_store_memory: int | None = None):
    import ray

    if not ray.is_initialized():
        options = {"object_store_memory": object_store_memory} if object_store_memory is not None else {}
        ray.init(**options)
    return ray


def _stream_ray_futures(ray, items: tp.Iterable, submit_fn: tp.Callable, max_in_flight: int) -> Iterator[dict]:
    pending = iter(items)
    futures = [submit_fn(item) for item in itertools.islice(pending, max(int(max_in_flight), 1))]
    while futures:
        ready, futures = ray.wait(futures, num_returns=1)
        futures.extend(submit_fn(item) for item in itertools.islice(pending, len(ready)))
        for future in ready:
            yield from ray.get(future)


def _worker_options(config: RayConfig) -> dict:
    resources = dict(config.resources_per_worker or {})
    options = {"num_cpus": resources.pop("CPU", 1)}
    gpu = resources.pop("GPU", 1 if config.use_gpu else 0)
    if gpu:
        options["num_gpus"] = gpu
    if "memory" in resources:
        options["memory"] = resources.pop("memory")
    if resources:
        options["resources"] = resources
    return options


class _PipelineTokenizeWorker:
    """Actor running :class:`TokenizeStage` lazily in bounded chunks per shard."""

    def __init__(self, config: PipelineConfig, stage_config: TokenizeStageConfig, dataset_name: str):
        from ..transforms.tokenize import TokenizeStage

        self._stage = TokenizeStage(stage_config)
        self._context = PipelineContext(config=config, seed=config.seed)
        self._name = dataset_name
        self._rows = None
        self._chunk_size = max(1, int(stage_config.batch_size))

    def process(self, source: ShardedDataSource, shard_name: str) -> list[dict]:
        self.close()
        transformed = self._stage.process({self._name: source}, self._context)[self._name]
        self._rows = iter(transformed.open_shard(shard_name))
        return self.next_chunk()

    def next_chunk(self) -> list[dict]:
        if self._rows is None:
            return []
        try:
            rows = list(itertools.islice(self._rows, self._chunk_size))
            if not rows:
                self.close()
            return rows
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        rows, self._rows = self._rows, None
        close = getattr(rows, "close", None)
        if close is not None:
            close()


class RayTokenizedShardedSource(ShardedDataSource[dict]):
    """Lazy, bounded-memory Ray actor pool running :class:`TokenizeStage` in shard order."""

    def __init__(
        self,
        source: ShardedDataSource,
        config: PipelineConfig,
        stage_config: TokenizeStageConfig,
        dataset_name: str,
    ):
        if config.ray.num_workers < 1:
            raise ValueError("RayConfig.num_workers must be positive")
        self._source = source
        self._config = config
        self._stage_config = stage_config
        self._name = dataset_name

    @property
    def shard_names(self):
        return [f"ray:{self._name}"]

    def num_shards(self):
        return 1

    @property
    def delivers_all_metadata_rows(self):
        return self._source.delivers_all_metadata_rows

    def get_shard_info(self, shard_name):
        counts = [self._source.get_shard_info(name) for name in self._source.shard_names]
        num_rows = (
            sum(info.num_rows for info in counts)
            if all(info is not None and info.num_rows is not None for info in counts)
            else None
        )
        return ShardInfo(shard_id=0, shard_name=shard_name, num_rows=num_rows)

    def open_shard(self, shard_name):
        if shard_name not in self.shard_names:
            raise ValueError(f"Unknown shard: {shard_name!r}")
        ray = _ensure_ray_init(self._config.ray.object_store_memory)
        actor = ray.remote(_PipelineTokenizeWorker).options(**_worker_options(self._config.ray))
        workers = []
        pending = []
        names = iter(self._source.shard_names)
        try:
            for _ in range(self._config.ray.num_workers):
                workers.append(actor.remote(self._config, self._stage_config, self._name))
            for worker, name in zip(workers, names, strict=False):
                pending.append((worker, worker.process.remote(self._source, name)))
            while pending:
                worker, future = pending[0]
                rows = ray.get(future)
                if rows:
                    yield from rows
                    pending[0] = (worker, worker.next_chunk.remote())
                else:
                    pending.pop(0)
                    name = next(names, None)
                    if name is not None:
                        pending.append((worker, worker.process.remote(self._source, name)))
        finally:
            for _worker, future in pending:
                ray.cancel(future)
            for worker in workers:
                ray.kill(worker)

    def open_shard_at_row(self, shard_name, row):
        return itertools.islice(self.open_shard(shard_name), max(int(row), 0), None)


@dataclass
class TokenizeBatch:
    """Request payload for batched tokenization RPCs."""

    texts: list[str]
    metadata: list[dict] | None = None


@dataclass
class TokenizedBatch:
    """Response payload returned by batched tokenization RPCs."""

    input_ids: list[list[int]]
    attention_masks: list[list[int]] | None = None
    metadata: list[dict] | None = None


class _RayTokenizeWorker:
    """Ray actor owning one HuggingFace tokenizer for batched/shard RPCs."""

    def __init__(self, tokenizer_name: str, max_length: int = 2048, trust_remote_code: bool = True):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=trust_remote_code)
        self.max_length = max_length

    def tokenize_batch(self, texts: list[str]) -> TokenizedBatch:
        result = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        return TokenizedBatch(input_ids=result["input_ids"], attention_masks=result.get("attention_mask"))

    def tokenize_shard(self, shard_data: list[dict], content_field: str = "text") -> list[dict]:
        results = []
        for i in range(0, len(shard_data), 1000):
            batch = shard_data[i : i + 1000]
            tokenized = self.tokenize_batch([ex.get(content_field, "") for ex in batch])
            for j, ex in enumerate(batch):
                result: dict[str, tp.Any] = {"input_ids": tokenized.input_ids[j]}
                if tokenized.attention_masks:
                    result["attention_mask"] = tokenized.attention_masks[j]
                for key, value in ex.items():
                    if key != content_field and key not in result:
                        result[key] = value
                results.append(result)
        return results


class RayTokenizeWorker:
    """Lazy Ray actor factory exposing ``remote``, ``options``, and ``bind`` without eager Ray import."""

    @classmethod
    def remote(cls, *args, **kwargs):
        import ray

        return ray.remote(_RayTokenizeWorker).remote(*args, **kwargs)

    @classmethod
    def options(cls, **kwargs):
        import ray

        return ray.remote(_RayTokenizeWorker).options(**kwargs)

    @classmethod
    def bind(cls, *args, **kwargs):
        import ray

        return ray.remote(_RayTokenizeWorker).bind(*args, **kwargs)


class RayPreprocessor:
    """Coordinator fanning shard tokenization across a pool of :class:`RayTokenizeWorker` actors."""

    def __init__(self, config: RayConfig, tokenizer_config: TokenizerConfig | None = None):
        self._config = config
        self._tokenizer_config = tokenizer_config
        self._workers: list = []
        self._initialized = False

    def _init_ray(self):
        return _ensure_ray_init(self._config.object_store_memory or None)

    def _create_workers(self):
        if self._initialized:
            return
        self._init_ray()
        if self._tokenizer_config is None:
            raise ValueError("tokenizer_config is required for tokenization workers")
        if self._config.num_workers < 1:
            raise ValueError("RayConfig.num_workers must be positive")
        worker_options = _worker_options(self._config)
        self._workers = [
            RayTokenizeWorker.options(**worker_options).remote(
                tokenizer_name=self._tokenizer_config.name_or_path,
                max_length=self._tokenizer_config.max_length,
                trust_remote_code=self._tokenizer_config.trust_remote_code,
            )
            for _ in range(self._config.num_workers)
        ]
        self._initialized = True

    def tokenize_source(self, source: ShardedDataSource, content_field: str = "text") -> Iterator[dict]:
        """Tokenize every shard of ``source`` across the Ray actor pool with bounded in-flight shards."""
        import ray

        self._create_workers()
        num_workers = len(self._workers)
        yield from _stream_ray_futures(
            ray,
            enumerate(source.shard_names),
            lambda pair: self._workers[pair[0] % num_workers].tokenize_shard.remote(
                list(source.open_shard(pair[1])), content_field=content_field
            ),
            max_in_flight=2 * num_workers,
        )

    def shutdown(self):
        """Kill active worker actors and reset the pool."""
        if not self._initialized:
            return
        import ray

        if ray.is_initialized():
            for worker in self._workers:
                ray.kill(worker)
            self._workers = []
            self._initialized = False


def tokenize_with_ray(
    source: ShardedDataSource,
    tokenizer: str,
    num_workers: int = 4,
    max_length: int = 2048,
    content_field: str = "text",
) -> Iterator[dict]:
    """Tokenize ``source`` using a temporary :class:`RayPreprocessor` actor pool."""
    preprocessor = RayPreprocessor(
        RayConfig(enabled=True, num_workers=num_workers),
        TokenizerConfig(name_or_path=tokenizer, max_length=max_length),
    )
    try:
        yield from preprocessor.tokenize_source(source, content_field)
    finally:
        preprocessor.shutdown()


def parallel_process_shards(
    source: ShardedDataSource,
    process_fn: tp.Callable[[list[dict]], list[dict]],
    num_workers: int = 4,
) -> Iterator[dict]:
    """Run ``process_fn`` over each shard of ``source`` as bounded Ray tasks."""
    ray = _ensure_ray_init()

    @ray.remote
    def process_shard(shard_data: list[dict]) -> list[dict]:
        return process_fn(shard_data)

    yield from _stream_ray_futures(
        ray,
        source.shard_names,
        lambda shard_name: process_shard.remote(list(source.open_shard(shard_name))),
        max_in_flight=2 * int(num_workers),
    )
