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

"""Fluent Pipeline builder, pretokenization helpers, and legacy DatasetMixture builder."""

from __future__ import annotations

import itertools
import logging
import math
import multiprocessing as mp
import os
import typing as tp
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor

from ..core.config import (
    DatasetConfig,
    LoadStageConfig,
    MixStageConfig,
    PackStageConfig,
    PipelineConfig,
    SaveStageConfig,
    TokenizeStageConfig,
    get_dataset_name,
)
from ..core.protocols import PipelineContext, PipelineStage, ShardedDataSource, _DelegatingShardedSource
from ..core.types import DatasetMixture, TextDatasetInform
from ..sources import create_source, load_for_inform
from ..sources.base import _apply_hf_row_limit
from ..transforms.base import ExpandTransform
from ..transforms.mixture import ASSISTANT_ONLY_FIELD, DATASET_ID_FIELD, MixStage, block_mixture_interleave
from ..transforms.pack import PackStage, pack_constant_length, pack_pre_tokenized
from ..transforms.source import TransformedShardedSource, transform_preserves_row_count
from ..transforms.tokenize import TokenizeStage
from ..utils import align_columns_intersection, is_streaming, wrap_format_callback
from .loader import AsyncDataLoader, LoadStage
from .save import SaveStage, WriteStats

if tp.TYPE_CHECKING:
    from collections.abc import Iterator

    from datasets import Dataset as DS  # pyright: ignore[reportMissingTypeStubs]
    from datasets import IterableDataset as IDS  # pyright: ignore[reportMissingTypeStubs]

    from ..profiling import DatasetProfile

logger = logging.getLogger(__name__)
PipelineDataValue = ShardedDataSource | AsyncDataLoader


class _ObservedShardedSource(_DelegatingShardedSource[dict]):
    """Terminal source adapter recording consumption metrics without affecting source-stage caching."""

    def __init__(self, source: ShardedDataSource, context: PipelineContext, name: str):
        super().__init__(source)
        self._context = context
        self._name = name

    def open_shard(self, shard_name: str):
        return self._context.observe_rows(self._source.open_shard(shard_name), "consume", self._name)

    def open_shard_at_row(self, shard_name: str, row: int):
        return self._context.observe_rows(self._source.open_shard_at_row(shard_name, row), "consume", self._name)


class Pipeline:
    """Fluent stage builder executing ``source -> tokenize -> mix -> pack -> save -> load``."""

    def __init__(self, config: PipelineConfig):
        errors = config.validate()
        if errors:
            raise ValueError("Invalid pipeline configuration: " + "; ".join(errors))
        self._config = config
        self._context = PipelineContext(config=config, seed=config.seed)
        self._data: dict[str, PipelineDataValue] | None = None
        self._stages: list[str] = []

    @classmethod
    def from_config(cls, config: PipelineConfig | dict) -> Pipeline:
        """Build a :class:`Pipeline` from a :class:`PipelineConfig` or plain dict."""
        if isinstance(config, dict):
            config = PipelineConfig(**config)
        return cls(config)

    def source(self) -> Pipeline:
        """Instantiate :class:`ShardedDataSource` instances for every configured dataset."""
        if self._data is not None:
            raise RuntimeError("source() has already been called")
        self._data = {}
        for i, ds_config in enumerate(self._config.datasets):
            name = get_dataset_name(ds_config, i)
            if name in self._data:
                raise ValueError(
                    f"Duplicate dataset name {name!r}: a second dataset with the same name would "
                    "silently replace the first in the pipeline. Give each DatasetConfig a unique name."
                )
            source = create_source(ds_config, self._config.source, streaming=self._config.streaming)
            if ds_config.num_rows is not None:
                from ..transforms.source import LimitedShardedSource

                source = LimitedShardedSource(source, max_rows=int(ds_config.num_rows))
            self._data[name] = source
            logger.info(f"Loaded source for dataset '{name}'")
        self._stages.append("source")
        return self

    def tokenize(self, config: TokenizeStageConfig | None = None) -> Pipeline:
        """Apply tokenization (locally or via Ray when ``config.ray.enabled``) to every source."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        stage_config = config or self._config.tokenize
        if self._config.ray.enabled:
            from ..distributed.ray_utils import RayTokenizedShardedSource

            self._data = {
                name: RayTokenizedShardedSource(source, self._config, stage_config, name)
                for name, source in data.items()
            }
        else:
            self._data = self._run_stage(TokenizeStage(stage_config), data, stage_config)
        self._stages.append("tokenize")
        return self

    def mix(self, config: MixStageConfig | None = None) -> Pipeline:
        """Combine loaded sources into a single mixed source via :class:`MixStage`."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        if len(data) <= 1:
            logger.info("Only one dataset, skipping mix stage")
            self._stages.append("mix")
            return self
        stage_config = config or self._config.mix
        self._data = self._run_stage(MixStage(stage_config), data, stage_config)
        self._stages.append("mix")
        return self

    def pack(self, config: PackStageConfig | None = None) -> Pipeline:
        """Pack tokenized rows into fixed-length windows via :class:`PackStage`."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        stage_config = config or self._config.pack
        if stage_config is not None and not stage_config.enabled:
            logger.warning(
                "Pipeline.pack() invoked but PackStageConfig.enabled is False — the stage is a "
                "no-op. Pass PackStageConfig(enabled=True, ...) if you meant to pack."
            )
        self._data = self._run_stage(PackStage(stage_config), data, stage_config)
        self._stages.append("pack")
        return self

    def save(self, config: SaveStageConfig | None = None) -> Pipeline:
        """Persist current rolling sources via :class:`SaveStage`."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        stage_config = config or self._config.save
        if stage_config is not None and not stage_config.enabled:
            logger.warning(
                "Pipeline.save() invoked but SaveStageConfig.enabled is False — the stage is a "
                "no-op and nothing will be written. Pass SaveStageConfig(enabled=True, ...) if you "
                "meant to save."
            )
        self._data = self._run_stage(SaveStage(stage_config), data, stage_config)
        self._stages.append("save")
        return self

    def profile(
        self,
        max_rows: int = 10_000,
        seq_length: int | None = None,
        length_fields: tp.Sequence[str] | None = None,
    ) -> dict[str, DatasetProfile]:
        """Sample up to ``max_rows`` from each current source and return its :class:`DatasetProfile`."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        from ..profiling import DatasetProfiler

        profiler = DatasetProfiler(max_rows=max_rows, seq_length=seq_length, length_fields=length_fields)
        results: dict[str, tp.Any] = {}
        for name, value in data.items():
            if not isinstance(value, ShardedDataSource):
                raise RuntimeError(
                    f"Cannot profile dataset '{name}': expected ShardedDataSource, "
                    f"got {type(value).__name__}. Call profile() before load()."
                )
            results[name] = profiler.profile(value)
        return results

    def load(self, config: LoadStageConfig | None = None) -> Pipeline:
        """Wrap current sources into :class:`AsyncDataLoader` instances via :class:`LoadStage`."""
        self._ensure_data()
        data = tp.cast(dict[str, ShardedDataSource], self._data)
        stage_config = config or self._config.load
        self._data = self._run_stage(LoadStage(stage_config), data, stage_config)
        self._stages.append("load")
        return self

    def build(self) -> ShardedDataSource | Iterator[dict] | AsyncDataLoader:
        """Finalize the pipeline and return the first source or loader."""
        self._ensure_data()
        if len(self._data) > 1:
            logger.warning(
                "build() returns only the first dataset of a multi-source pipeline; "
                "call mix() to combine datasets or get_data() to consume each one."
            )
        name, result = next(iter(self._data.items()))
        if isinstance(result, ShardedDataSource):
            return _ObservedShardedSource(result, self._context, name)
        return result

    def get_data(self) -> dict[str, tp.Any]:
        """Return the rolling ``{dataset_name: source_or_loader}`` mapping."""
        return self._data or {}

    def get_context(self) -> PipelineContext:
        """Return the live :class:`PipelineContext` shared across stages."""
        return self._context

    def get_stages(self) -> list[str]:
        """Return a copy of the ordered stage names applied so far."""
        return self._stages.copy()

    def _run_stage(self, stage: PipelineStage, data: tp.Any, config: tp.Any) -> tp.Any:
        import time

        if not stage.validate_config(vars(config)):
            raise ValueError(f"Invalid configuration for pipeline stage {stage.name!r}")
        start = time.monotonic()
        result = stage.process(data, self._context)
        self._context.record_metric(stage.name, "setup_seconds", time.monotonic() - start)
        for key, value in getattr(stage, "get_metrics", dict)().items():
            self._context.record_metric(stage.name, key, value)
        return result

    def _ensure_data(self):
        if self._data is None:
            raise RuntimeError("Call source() before other pipeline stages")


def create_pipeline(
    datasets: list[DatasetConfig | dict],
    default_tokenizer: str | None = None,
    **kwargs,
) -> Pipeline:
    """Build a :class:`Pipeline` from dataset configs (or dicts) and optional stage kwargs."""
    ds_configs = [DatasetConfig(**ds) if isinstance(ds, dict) else ds for ds in datasets]
    return Pipeline(PipelineConfig(datasets=ds_configs, default_tokenizer=default_tokenizer, **kwargs))


def tokenize_and_save(
    data_files: str | os.PathLike | list[str | os.PathLike],
    tokenizer: str,
    output_path: str,
    output_format: str = "parquet",
    max_length: int = 2048,
) -> None:
    """Tokenize a single dataset and save shards to ``output_path``."""
    config = PipelineConfig(
        datasets=[
            DatasetConfig(
                data_files=data_files,
                tokenizer=tokenizer,
                save_path=output_path,
                save_format=output_format,
            )
        ],
        tokenize=TokenizeStageConfig(max_length=max_length),
        save=SaveStageConfig(enabled=True, format=output_format),
    )
    Pipeline.from_config(config).source().tokenize().save().build()
    logger.info(f"Tokenized and saved to {output_path}")


def pretokenize(
    source: ShardedDataSource,
    transform: tp.Any,
    output_path: str,
    output_format: str = "parquet",
    max_shard_size: str | int = "500MB",
    compression: str | None = None,
    num_proc: int | None = None,
    show_progress: bool = True,
    num_shards: int | None = None,
    log_process: bool | int = False,
    transform_batch_size: int | None = None,
    transform_backend: str = "thread",
    drop_fields: tp.Iterable[str] | None = None,
    arrays_only: bool = False,
) -> WriteStats:
    """Pretokenize ``source`` with ``transform`` (optionally in parallel) and save to ``output_path``."""
    from .save import save_dataset

    if show_progress:
        logger.info(f"Pretokenizing with {transform.__class__.__name__}...")
        logger.info(f"Output: {output_path} ({output_format})")

    if num_proc and num_proc > 1:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        parallel_source_cls = (
            _ProcessParallelTransformedShardedSource
            if str(transform_backend).lower() in {"process", "processes", "multiprocess", "multiprocessing"}
            else _ParallelTransformedShardedSource
        )
        transformed_source: ShardedDataSource = parallel_source_cls(
            source,
            transform,
            num_workers=int(num_proc),
            batch_size=transform_batch_size,
        )
    else:
        transformed_source = TransformedShardedSource(source, transform)
    if drop_fields:
        transformed_source = transformed_source.drop_fields(list(drop_fields))
    if arrays_only:
        transformed_source = _ArrayFieldsOnlyShardedSource(transformed_source)
    progress_update_interval = _resolve_log_process_update_interval(log_process)
    if progress_update_interval is not None:
        transformed_source = _ProgressBarShardedSource(transformed_source, progress_update_interval)

    stats = save_dataset(
        source=transformed_source,
        output_path=output_path,
        format=output_format,
        max_shard_size=max_shard_size,
        num_shards=num_shards,
        compression=compression,
    )
    if show_progress:
        logger.info(
            f"Pretokenization complete: {stats.num_examples:,} examples, "
            f"{stats.num_shards} shards, {stats.total_bytes / 1024 / 1024:.2f} MB"
        )
    return stats


def _resolve_log_process_update_interval(log_process: bool | int) -> int | None:
    if log_process is False:
        return None
    if log_process is True:
        return 1_000
    interval = int(log_process)
    return interval if interval > 0 else None


def _make_pre_tokenize_progress_bar():
    from tqdm.auto import tqdm

    return tqdm(desc="Pretokenizing", unit="examples", unit_scale=True)


def _apply_transform_to_example(transform: tp.Any, example: dict) -> list[dict]:
    if isinstance(transform, ExpandTransform):
        return list(transform(example))
    result = transform(example)
    return [] if result is None else [result]


def _apply_transform_to_examples(transform: tp.Any, examples: list[dict]) -> list[dict]:
    map_batch = getattr(transform, "map_batch", None)
    if callable(map_batch) and not isinstance(transform, ExpandTransform):
        return [result for result in map_batch(examples) if result is not None]
    transformed: list[dict] = []
    for example in examples:
        transformed.extend(_apply_transform_to_example(transform, example))
    return transformed


def _iter_chunks(examples: Iterator[dict], batch_size: int) -> Iterator[list[dict]]:
    chunk: list[dict] = []
    for example in examples:
        chunk.append(example)
        if len(chunk) >= batch_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _drain_executor_chunks(
    submit_chunk: tp.Callable[[list[dict]], Future[list[dict]]],
    examples: Iterator[dict],
    batch_size: int,
    max_pending: int,
) -> Iterator[dict]:
    pending: deque[Future[list[dict]]] = deque()
    for chunk in _iter_chunks(examples, batch_size):
        pending.append(submit_chunk(chunk))
        if len(pending) >= max_pending:
            yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


_PROCESS_TRANSFORM: tp.Any = None


def _init_process_transform(transform: tp.Any) -> None:
    global _PROCESS_TRANSFORM
    _PROCESS_TRANSFORM = transform


def _apply_process_transform_to_examples(examples: list[dict]) -> list[dict]:
    return _apply_transform_to_examples(_PROCESS_TRANSFORM, examples)


class _ParallelTransformedShardedSource(_DelegatingShardedSource[dict]):
    """Thread-pool backed parallel transform wrapper preserving shard-local FIFO order."""

    def __init__(
        self,
        source: ShardedDataSource[dict],
        transform: tp.Any,
        num_workers: int,
        max_pending: int | None = None,
        batch_size: int | None = None,
    ):
        super().__init__(source)
        self._transform = transform
        self._num_workers = max(1, int(num_workers))
        self._batch_size = max(1, int(batch_size or 4))
        self._max_pending = max_pending or self._num_workers * 2

    @property
    def delivers_all_metadata_rows(self) -> bool:
        return transform_preserves_row_count(self._transform) and self._source.delivers_all_metadata_rows

    def __len__(self) -> int:
        if not transform_preserves_row_count(self._transform):
            raise TypeError(f"{type(self).__name__} with row-count-changing transform has no len()")
        return len(self._source)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        yield from self._iter_parallel(self._source.open_shard(shard_name))

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        row = max(int(row), 0)
        if not transform_preserves_row_count(self._transform):
            yield from itertools.islice(self.open_shard(shard_name), row, None)
            return
        yield from self._iter_parallel(self._source.open_shard_at_row(shard_name, row))

    def _iter_parallel(self, examples: Iterator[dict]) -> Iterator[dict]:
        with ThreadPoolExecutor(max_workers=self._num_workers) as executor:
            yield from _drain_executor_chunks(
                lambda chunk: executor.submit(_apply_transform_to_examples, self._transform, chunk),
                examples,
                self._batch_size,
                self._max_pending,
            )


class _ProcessParallelTransformedShardedSource(_ParallelTransformedShardedSource):
    """Spawned process-pool variant of :class:`_ParallelTransformedShardedSource`."""

    def _iter_parallel(self, examples: Iterator[dict]) -> Iterator[dict]:
        with ProcessPoolExecutor(
            max_workers=self._num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_process_transform,
            initargs=(self._transform,),
        ) as executor:
            yield from _drain_executor_chunks(
                lambda chunk: executor.submit(_apply_process_transform_to_examples, chunk),
                examples,
                self._batch_size,
                self._max_pending,
            )


def _is_numeric_scalar(value: tp.Any) -> bool:
    return isinstance(value, bool | int | float) and not isinstance(value, str | bytes | bytearray)


def _is_numeric_sequence(value: tp.Any) -> bool:
    if not isinstance(value, list | tuple):
        return False
    return not value or all(_is_numeric_scalar(item) or _is_numeric_sequence(item) for item in value)


def _is_array_field_value(value: tp.Any) -> bool:
    if _is_numeric_scalar(value) or _is_numeric_sequence(value):
        return True
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.dtype.kind in {"b", "i", "u", "f"}
    except Exception:
        pass
    dtype = getattr(value, "dtype", None)
    shape = getattr(value, "shape", None)
    return dtype is not None and shape is not None and str(dtype).lower() not in {"object", "str", "string"}


class _ArrayFieldsOnlyShardedSource(_DelegatingShardedSource[dict]):
    """Wrapper retaining only tensor/numeric fields in every yielded row."""

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        yield from self._array_fields_only(self._source.open_shard(shard_name))

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        yield from self._array_fields_only(self._source.open_shard_at_row(shard_name, row))

    @staticmethod
    def _array_fields_only(rows: Iterator[dict]) -> Iterator[dict]:
        for row in rows:
            yield {key: value for key, value in row.items() if _is_array_field_value(value)}


class _DropFieldsShardedSource(TransformedShardedSource):
    """Compatibility wrapper adapting ``(source, fields)`` onto :class:`TransformedShardedSource`."""

    def __init__(self, source: ShardedDataSource[dict], fields: tp.Iterable[str]):
        from ..transforms.field_ops import DropFields

        super().__init__(source, DropFields(list(fields)))


class _ProgressBarShardedSource(_DelegatingShardedSource[dict]):
    """Wrapper advancing a lazy tqdm bar as rows stream through pretokenization."""

    def __init__(self, source: ShardedDataSource[dict], update_interval: int):
        super().__init__(source)
        self._update_interval = update_interval
        self._count = 0
        self._pending_updates = 0
        self._bar = None

    def _get_bar(self):
        if self._bar is None:
            self._bar = _make_pre_tokenize_progress_bar()
        return self._bar

    def _update_bar(self, force: bool = False) -> None:
        if self._pending_updates and (force or self._pending_updates >= self._update_interval):
            self._get_bar().update(self._pending_updates)
            self._pending_updates = 0

    def _close_bar(self) -> None:
        self._update_bar(force=True)
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def _is_last_shard(self, shard_name: str) -> bool:
        shard_names = self.shard_names
        return bool(shard_names) and shard_name == shard_names[-1]

    def _track(self, rows: Iterator[dict], shard_name: str) -> Iterator[dict]:
        try:
            for example in rows:
                self._count += 1
                self._pending_updates += 1
                self._update_bar()
                yield example
        except Exception:
            self._close_bar()
            raise
        finally:
            if self._is_last_shard(shard_name):
                self._close_bar()

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        yield from self._track(self._source.open_shard(shard_name), shard_name)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        yield from self._track(self._source.open_shard_at_row(shard_name, row), shard_name)


def _stamp_sideband(example: dict, values: dict[str, int]) -> dict:
    return {**example, **values}


def build_dataset(mixture: DatasetMixture) -> DS | IDS:
    """Build a mixed, optionally packed and batched HuggingFace Dataset/IterableDataset."""
    per_ds = []
    per_ds_by_name = {}
    content_target = mixture.text_target_field
    stamp_dataset_ids = bool(getattr(mixture, "attach_dataset_ids", False))
    stamp_assistant_only = any(getattr(inform, "assistant_only", None) is not None for inform in mixture.informs)

    for index, inform in enumerate(mixture.informs):
        ds = load_for_inform(inform, mixture)
        if inform.filter_fn is not None:
            ds = ds.filter(inform.filter_fn)
        if inform.max_samples is not None:
            ds = _apply_hf_row_limit(ds, inform.max_samples, streaming=is_streaming(ds), label="max_samples")

        if getattr(inform, "format_fields", None):
            mapping_local = dict(inform.format_fields)

            def rename_fields(ex, _mapping=mapping_local):
                for old_name, new_name in _mapping.items():
                    if old_name in ex:
                        ex[new_name] = ex.pop(old_name)
                for k in list(ex.keys()):
                    v = ex[k]
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        ex[k] = [{(_mapping.get(kk) or kk): vv for kk, vv in d.items()} for d in v]
                return ex

            ds = ds.map(rename_fields, batched=False)

        if getattr(inform, "format_callback", None):
            fmt = wrap_format_callback(inform.format_callback, getattr(inform, "content_field", "content"))
            try:
                ex0 = next(iter(ds.take(1))) if is_streaming(ds) else ds[0]
            except (StopIteration, IndexError):
                ex0 = None
            if ex0 is not None:
                after = fmt(dict(ex0))
                cols_to_remove = list(set(ex0.keys()) - set(after.keys()))
                ds = ds.map(fmt, batched=False, remove_columns=cols_to_remove or None)

        sideband: dict[str, int] = {}
        if stamp_dataset_ids:
            sideband[DATASET_ID_FIELD] = int(index)
        if stamp_assistant_only:
            choice = getattr(inform, "assistant_only", None)
            sideband[ASSISTANT_ONLY_FIELD] = -1 if choice is None else int(bool(choice))
        if sideband:
            ds = ds.map(_stamp_sideband, batched=False, fn_kwargs={"values": sideband})

        if isinstance(inform, TextDatasetInform):
            keep = {content_target}
            addl = list(getattr(inform, "additional_fields", None) or [])
            addl.extend(name for name in sideband if name not in addl)
            keep.update(addl)
            content_field = inform.content_field
            addl_fields = tuple(addl or ())

            def to_target(ex, _content_field=content_field, _addl=addl_fields, _target=content_target):
                if _content_field is None:
                    return ex
                try:
                    out = {_target: ex[_content_field]}
                except KeyError as e:
                    if "chosen" in ex and "rejected" in ex:
                        out = dict(ex)
                    else:
                        raise KeyError(
                            f"Missing content field '{_content_field}'. Available keys: {list(ex.keys())}"
                        ) from e
                for f in _addl:
                    if f in ex:
                        out[f] = ex[f]
                return out

            ds = ds.map(to_target, batched=False)
            try:
                ds = ds.select_columns(list(keep))
            except (ValueError, KeyError, AttributeError):
                pass

        per_ds.append(ds)
        dataset_name = getattr(inform, "name", None) or getattr(inform, "data_files", None) or f"dataset_{index}"
        key = str(dataset_name)
        if key in per_ds_by_name:
            raise ValueError(
                f"Duplicate dataset key {key!r} in mixture informs (name or data_files repeats). "
                "Give each inform a unique `name` so block mixture and mixture_weights can "
                "address every dataset; otherwise one of them would be silently dropped."
            )
        per_ds_by_name[key] = ds

    probabilities = None
    active_weights = None
    if mixture.mixture_weights is not None:
        if set(mixture.mixture_weights) != set(per_ds_by_name):
            raise ValueError(
                "mixture_weights keys do not match the mixture datasets: "
                f"weights={sorted(mixture.mixture_weights)} vs datasets={sorted(per_ds_by_name)}. "
                "A partial/typo'd weight map used to silently fall back to uniform mixing."
            )
        ordered = {name: float(mixture.mixture_weights[name]) for name in per_ds_by_name}
        if not ordered or any(not math.isfinite(w) or w < 0 for w in ordered.values()):
            raise ValueError("mixture_weights must be finite, non-negative numbers with a positive total")
        scale = max(ordered.values())
        if scale == 0:
            raise ValueError("mixture_weights must have a positive total")
        active_weights = {name: w / scale for name, w in ordered.items() if w > 0}
        total = math.fsum(active_weights.values())
        active_weights = {name: w / total for name, w in active_weights.items()}
        per_ds_by_name = {name: per_ds_by_name[name] for name in active_weights}
        per_ds = list(per_ds_by_name.values())
        probabilities = list(active_weights.values())

    if mixture.streaming:
        if getattr(mixture, "block_mixture", False):
            mixed = block_mixture_interleave(
                per_ds_by_name,
                weights=active_weights,
                block_size=getattr(mixture, "mixture_block_size", 2048),
                seed=mixture.seed or 0,
                stop=getattr(mixture, "stop_strategy", "restart"),
            )
        else:
            from datasets import interleave_datasets  # pyright: ignore[reportMissingTypeStubs]

            stop_strategy = getattr(mixture, "stop_strategy", "first_exhausted")
            if stop_strategy == "error":
                raise ValueError(
                    "stop_strategy='error' is not supported on the HF interleave path; "
                    "use block_mixture=True (the block mixer implements it)."
                )
            if stop_strategy == "restart":
                logger.warning(
                    "stop_strategy='restart' is not supported by datasets.interleave_datasets; "
                    "using 'all_exhausted' (each dataset is cycled until the largest finishes). "
                    "Use block_mixture=True for true restart semantics."
                )
            hf_stop = "first_exhausted" if stop_strategy == "first_exhausted" else "all_exhausted"
            mixed = interleave_datasets(
                per_ds,
                probabilities=probabilities,
                seed=mixture.seed,
                stopping_strategy=hf_stop,
            )
        if mixture.shuffle_buffer_size:
            mixed = mixed.shuffle(buffer_size=mixture.shuffle_buffer_size, seed=mixture.seed)
    else:
        from datasets import concatenate_datasets, interleave_datasets  # pyright: ignore[reportMissingTypeStubs]

        nonempty_indices = [index for index, dataset in enumerate(per_ds) if len(dataset)]
        had_empty = len(nonempty_indices) != len(per_ds)
        if nonempty_indices:
            per_ds = [per_ds[index] for index in nonempty_indices]
            if probabilities is not None:
                probabilities = [probabilities[index] for index in nonempty_indices]
        per_ds = align_columns_intersection(per_ds)

        if probabilities is None:
            mixed = concatenate_datasets(per_ds)
        else:
            stop_strategy = getattr(mixture, "stop_strategy", "restart")
            if stop_strategy == "error":
                raise ValueError(
                    "stop_strategy='error' is not supported for materialized weighted mixtures; "
                    "use streaming=True with block_mixture=True (the block mixer implements it)."
                )
            if stop_strategy not in {"first_exhausted", "all_exhausted", "restart"}:
                raise ValueError(f"Unknown mixture stop_strategy: {stop_strategy!r}")
            hf_stop = "first_exhausted" if stop_strategy == "first_exhausted" else "all_exhausted"
            if not nonempty_indices or (stop_strategy == "first_exhausted" and had_empty):
                mixed = concatenate_datasets(per_ds).select([])
            else:
                total = math.fsum(probabilities)
                mixed = interleave_datasets(
                    per_ds,
                    probabilities=[p / total for p in probabilities],
                    seed=mixture.seed,
                    stopping_strategy=hf_stop,
                )
        if mixture.shuffle_buffer_size:
            mixed = mixed.shuffle(seed=mixture.seed)

    if getattr(mixture, "pack_tokens", False):
        from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

        def _packed_gen(mixed=mixed, mixture=mixture):
            yield from pack_pre_tokenized(
                iter(mixed),
                seq_length=mixture.pack_seq_length or 1024,
                eos_token_id=mixture.pack_eos_token_id,
                batch_size=mixture.batch_size,
                shuffle=mixture.pack_shuffle,
                buffer_factor=mixture.pack_shuffle_buffer_factor,
                tokens_field=getattr(mixture, "tokens_field_name", None) or "tokens",
                seed=mixture.seed,
            )()

        return IterableDataset.from_generator(_packed_gen)

    if getattr(mixture, "pack_on_the_fly", False):
        if mixture.tokenize_callback is None:
            raise ValueError("pack_on_the_fly=True requires mixture.tokenize_callback")
        from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

        def _packed_otf_gen(mixed=mixed, mixture=mixture):
            yield from pack_constant_length(
                iter(mixed),
                tokenize_fn=mixture.tokenize_callback,
                seq_length=mixture.pack_seq_length or 1024,
                eos_token_id=mixture.pack_eos_token_id,
                batch_size=mixture.batch_size,
                shuffle=mixture.pack_shuffle,
                buffer_factor=mixture.pack_shuffle_buffer_factor,
                tokenize_batch_size=getattr(mixture, "pack_tokenize_batch_size", None),
                seed=mixture.seed,
            )()

        return IterableDataset.from_generator(_packed_otf_gen)

    if mixture.batch_size and mixture.batch_size > 1:
        if hasattr(mixed, "batch"):
            mixed = mixed.batch(mixture.batch_size)
        else:
            logger.warning(
                f"batch_size={mixture.batch_size} requested but {type(mixed).__name__} has no "
                ".batch(); rows are yielded unbatched."
            )
    return mixed
