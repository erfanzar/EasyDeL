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

"""Tokenization stage, tokenizer manager, and cached/batched tokenized sharded source."""

from __future__ import annotations

import collections
import copy
import functools
import hashlib
import inspect
import itertools
import json
import logging
import pickle
import threading
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from ..core.config import DatasetConfig, TokenizerConfig, TokenizeStageConfig, merge_tokenizer_config
from ..core.protocols import BaseStage, PipelineContext, ShardedDataSource, _DelegatingShardedSource

if tp.TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def _effective_tokenizer_hash(tokenizer: tp.Any) -> str | None:
    try:
        implementation = []
        for cls in type(tokenizer).__mro__:
            if cls is object:
                continue
            try:
                source = inspect.getsource(cls)
            except (OSError, TypeError):
                source = None
            implementation.append((cls.__module__, cls.__qualname__, source))
        from transformers import PreTrainedTokenizerFast

        state = tokenizer
        if isinstance(tokenizer, PreTrainedTokenizerFast):
            state = dict(tokenizer.__getstate__())
            backend_state = json.loads(tokenizer.backend_tokenizer.to_str())
            backend_state.pop("padding", None)
            backend_state.pop("truncation", None)
            state["_tokenizer"] = backend_state
            state.pop("deprecation_warnings", None)
        return hashlib.sha256(pickle.dumps((implementation, state), protocol=5)).hexdigest()
    except Exception:
        logger.debug("Tokenizer fingerprint unavailable; bypassing tokenized cache.", exc_info=True)
        return None


@dataclass
class TokenizerManager:
    """In-process cache of HuggingFace tokenizers keyed by :class:`TokenizerConfig`."""

    _cache: dict[str, PreTrainedTokenizer]

    def __init__(self):
        self._cache = {}

    def get_tokenizer(self, config: TokenizerConfig, **extra_kwargs) -> PreTrainedTokenizer:
        """Return a cached tokenizer for ``config``, loading it via ``AutoTokenizer`` on miss."""
        cache_key = self._make_cache_key(config, extra_kwargs)
        if cache_key in self._cache:
            return self._cache[cache_key]
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.name_or_path,
            trust_remote_code=config.trust_remote_code,
            **extra_kwargs,
        )
        self._cache[cache_key] = tokenizer
        return tokenizer

    def _make_cache_key(self, config: TokenizerConfig, extra_kwargs: dict | None = None) -> str:
        key_parts = [config.name_or_path, str(config.trust_remote_code)]
        if extra_kwargs:
            key_parts.append(repr(sorted(extra_kwargs.items())))
        return ":".join(key_parts)

    def tokenize_text(
        self,
        tokenizer: PreTrainedTokenizer,
        text: str,
        config: TokenizerConfig,
        call_kwargs: dict | None = None,
    ) -> dict[str, list[int]]:
        """Tokenize a single string using ``config`` and optional ``call_kwargs``."""
        kwargs = {**config.to_dict(), **(call_kwargs or {})}
        return tp.cast(dict[str, list[int]], dict(tokenizer(text, **kwargs)))

    def tokenize_batch(
        self,
        tokenizer: PreTrainedTokenizer,
        texts: list[str],
        config: TokenizerConfig,
        call_kwargs: dict | None = None,
    ) -> dict[str, list[list[int]]]:
        """Tokenize a batch of strings in one call using ``config`` and optional ``call_kwargs``."""
        kwargs = {**config.to_dict(), **(call_kwargs or {})}
        return tp.cast(dict[str, list[list[int]]], dict(tokenizer(texts, **kwargs)))


class TokenizedShardedSource(_DelegatingShardedSource[dict]):
    """:class:`ShardedDataSource` adapter tokenizing rows lazily with batching, threads, and caching."""

    def __init__(
        self,
        source: ShardedDataSource[dict],
        tokenizer: PreTrainedTokenizer,
        tokenizer_config: TokenizerConfig,
        content_field: str = "text",
        additional_fields: list[str] | None = None,
        format_callback: Callable[[dict], dict] | None = None,
        format_fields: dict[str, str] | None = None,
        tokenizer_call_kwargs: dict | None = None,
        batch_size: int = 1,
        num_workers: int = 1,
        remove_columns: list[str] | None = None,
        cache: tp.Any = None,
        preserve_source_columns: bool = False,
    ):
        super().__init__(source)
        self._tokenizer = tokenizer
        self._tokenizer_config = tokenizer_config
        self._content_field = content_field
        self._additional_fields = additional_fields or []
        self._format_callback = format_callback
        self._format_fields = format_fields or {}
        self._tokenizer_call_kwargs = tokenizer_call_kwargs or None
        self._manager = TokenizerManager()
        self._batch_size = max(1, int(batch_size))
        self._num_workers = max(1, int(num_workers))
        self._remove_columns = tuple(remove_columns or ())
        self._preserve_source_columns = preserve_source_columns
        self._cache = cache
        self._tokenizer_local = threading.local()
        self._cache_config_hash: str | None = None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_tokenizer_local", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._tokenizer_local = threading.local()

    def _compute_cache_config_hash(self) -> str | None:
        cfg = self._tokenizer_config
        effective_hash = _effective_tokenizer_hash(self._tokenizer)
        if effective_hash is None:
            return None
        payload = {
            "tokenizer": asdict(cfg) if cfg is not None else None,
            "tokenizer_hash": compute_tokenizer_hash(cfg.name_or_path) if cfg is not None else None,
            "effective_tokenizer_hash": effective_hash,
            "call_kwargs": self._tokenizer_call_kwargs,
            "content_field": self._content_field,
            "additional_fields": self._additional_fields,
            "format_fields": self._format_fields,
            "remove_columns": list(self._remove_columns),
            "preserve_source_columns": self._preserve_source_columns,
            "batch_size": self._batch_size,
        }
        return self._chunk_fingerprint(payload)

    def _cache_config_is_current(self) -> bool:
        if self._cache is None or self._cache_config_hash is None:
            return False
        if self._compute_cache_config_hash() != self._cache_config_hash:
            self._cache_config_hash = None
            return False
        return True

    def _source_cache_identity(self, shard_name: str, hash_fn: str) -> tuple[list, tp.Any]:
        from ..sources.base import (
            ArrowShardedSource,
            CsvShardedSource,
            JsonShardedSource,
            ParquetShardedSource,
            RetryingShardedSource,
            TextShardedSource,
        )
        from .source import LimitedShardedSource

        source = self._source
        options = []
        while type(source) in (RetryingShardedSource, LimitedShardedSource):
            if isinstance(source, LimitedShardedSource):
                options.append(("max_rows", source._max_rows))
            source = source._source
        if type(source) not in (
            ArrowShardedSource,
            CsvShardedSource,
            JsonShardedSource,
            ParquetShardedSource,
            TextShardedSource,
        ):
            return options, None
        options.append(("reader", type(source).__name__))
        for name in ("_columns", "_jsonl", "_delimiter", "_text_field", "_max_row_group_bytes", "_storage_options"):
            if hasattr(source, name):
                options.append((name, getattr(source, name)))
        if isinstance(source, ParquetShardedSource):
            options.append(("guard_bytes", source._guard_bytes()))
        if hash_fn == "content":
            return options, None
        try:
            if not source._storage_options and ("://" not in shard_name or shard_name.startswith("gs://")):
                from eformer.paths import ePath

                path = ePath(shard_name).resolve()
                info = path.stat()
                canonical_path = str(path)
            else:
                import fsspec

                fs, path = fsspec.core.url_to_fs(shard_name, **source._storage_options)
                fs.invalidate_cache(path)
                info = fs.info(path)
                canonical_path = fs.unstrip_protocol(path)
            version = {
                key: info[key]
                for key in (
                    "size",
                    "mtime",
                    "ctime",
                    "updated",
                    "LastModified",
                    "etag",
                    "ETag",
                    "generation",
                    "version_id",
                )
                if info.get(key) is not None
            }
            if not any(key != "size" for key in version):
                return options, None
            return options, (canonical_path, version)
        except Exception:
            logger.debug("Source version unavailable; using delivered contents for caching.", exc_info=True)
            return options, None

    def _chunk_cache_fingerprint(self, prepared: list, source_identity: tuple[list, tp.Any], hash_fn: str) -> str | None:
        options, path_version = source_identity
        payload: list = [hash_fn, options]
        if hash_fn != "content" and path_version is not None:
            payload.append(path_version)
        if hash_fn != "path" or path_version is None or self._format_callback is not None:
            payload.append(prepared)
        return self._chunk_fingerprint(payload)

    def _chunk_fingerprint(self, rows: tp.Any) -> str | None:
        try:
            return hashlib.sha256(pickle.dumps(rows, protocol=5)).hexdigest()
        except Exception:
            return None

    def _transform_example(self, example: dict) -> dict:
        if self._format_callback is not None:
            example = self._format_callback(example)
        if self._format_fields:
            snapshot = {old: example[old] for old in self._format_fields if old in example}
            example = {k: v for k, v in example.items() if k not in snapshot}
            for old_name, new_name in self._format_fields.items():
                if old_name in snapshot:
                    example[new_name] = snapshot[old_name]
        return example

    def _prepare(self, example: dict) -> tuple[dict, str]:
        example = self._transform_example(example)
        text = example.get(self._content_field, "")
        if isinstance(text, (list, tuple)):
            raise TypeError(
                f"Content field '{self._content_field}' holds a {type(text).__name__}, not a string. "
                "A list here silently tokenized as a BATCH, producing list-of-list input_ids that "
                "corrupt downstream packing. Join or explode the field before tokenization."
            )
        if not text:
            logger.warning(f"Empty content field '{self._content_field}' in example")
            text = ""
        return example, text

    def _finish_row(self, tokenized: dict, example: dict) -> dict:
        result = dict(example) if self._preserve_source_columns else {}
        result.update(tokenized)
        for field in self._additional_fields:
            if field in example:
                result[field] = example[field]
        for column in self._remove_columns:
            result.pop(column, None)
        return result

    def _worker_tokenizer(self) -> PreTrainedTokenizer:
        if self._num_workers <= 1:
            return self._tokenizer
        local = self._tokenizer_local
        tok = getattr(local, "tokenizer", None)
        if tok is None:
            tok = copy.deepcopy(self._tokenizer)
            local.tokenizer = tok
        return tok

    def _tokenize_texts(self, texts: list[str]) -> list[dict]:
        tokenizer = self._worker_tokenizer()
        cfg = self._tokenizer_config
        if self._batch_size == 1:
            return [self._manager.tokenize_text(tokenizer, texts[0], cfg, call_kwargs=self._tokenizer_call_kwargs)]
        batch = self._manager.tokenize_batch(tokenizer, texts, cfg, call_kwargs=self._tokenizer_call_kwargs)
        return [{key: values[i] for key, values in batch.items()} for i in range(len(texts))]

    def _cache_key(self, fingerprint: str, start_row: int) -> str:
        return f"tokenized:{self._cache_config_hash}:{fingerprint}:{start_row}"

    def _cache_lookup(self, fingerprint: str | None, start_row: int, n_raw: int) -> list[dict] | None:
        if fingerprint is None or not self._cache_config_is_current():
            return None
        try:
            hit = self._cache.get(self._cache_key(fingerprint, start_row))
        except Exception:
            logger.debug("Tokenized-chunk cache read failed; recomputing.", exc_info=True)
            return None
        if hit is None:
            return None
        rows, metadata = hit
        if (
            metadata is None
            or not metadata.is_valid_for(self._cache_config_hash or "", fingerprint)
            or metadata.num_examples != n_raw
            or len(rows) != n_raw
        ):
            return None
        return rows

    def _cache_store(self, fingerprint: str | None, start_row: int, rows: list[dict]) -> None:
        if fingerprint is None or not self._cache_config_is_current():
            return
        from ..execution.cache import CacheMetadata

        metadata = CacheMetadata(
            source_hash=fingerprint,
            tokenizer_hash=compute_tokenizer_hash(self._tokenizer_config.name_or_path),
            num_examples=len(rows),
            config_hash=self._cache_config_hash or "",
        )
        try:
            self._cache.put(self._cache_key(fingerprint, start_row), copy.deepcopy(rows), metadata)
        except Exception:
            logger.debug("Tokenized-chunk cache write failed; continuing without caching.", exc_info=True)

    def _iter_tokenized(self, shard_name: str, raw_rows: Iterator[dict], start_row: int) -> Iterator[dict]:
        runtime = copy.copy(self)
        runtime._tokenizer_local = threading.local()
        try:
            try:
                (
                    runtime._tokenizer_config,
                    runtime._tokenizer_call_kwargs,
                    runtime._additional_fields,
                    runtime._format_fields,
                ) = copy.deepcopy(
                    (self._tokenizer_config, self._tokenizer_call_kwargs, self._additional_fields, self._format_fields)
                )
            except Exception:
                runtime._cache = None
            if self._num_workers > 1:
                runtime._tokenizer = copy.deepcopy(self._tokenizer)
            runtime._cache_config_hash = runtime._compute_cache_config_hash() if runtime._cache is not None else None
            yield from runtime._iter_tokenized_chunks(shard_name, raw_rows, start_row)
        finally:
            close = getattr(raw_rows, "close", None)
            if close is not None:
                close()

    def _iter_tokenized_chunks(self, shard_name: str, raw_rows: Iterator[dict], start_row: int) -> Iterator[dict]:
        hash_fn = getattr(self._cache, "hash_fn", "content")
        source_identity = self._source_cache_identity(shard_name, hash_fn) if self._cache is not None else ([], None)
        executor = ThreadPoolExecutor(max_workers=self._num_workers) if self._num_workers > 1 else None
        window = self._num_workers * 2 if executor is not None else 1
        pending: collections.deque = collections.deque()
        cache_lock = threading.Lock()

        def process_chunk(prepared, chunk_start, fingerprint) -> list[dict]:
            runtime = self
            if executor is not None:
                runtime = copy.copy(self)
                runtime._tokenizer = self._worker_tokenizer()
                runtime._num_workers = 1
            with cache_lock:
                cached_rows = runtime._cache_lookup(fingerprint, chunk_start, len(prepared))
            if cached_rows is not None:
                return copy.deepcopy(cached_rows)
            outputs = runtime._tokenize_texts([text for _, text in prepared])
            rows = [runtime._finish_row(out, example) for out, (example, _) in zip(outputs, prepared, strict=True)]
            with cache_lock:
                runtime._cache_store(fingerprint, chunk_start, rows)
            return rows

        def collect(job) -> Iterator[dict]:
            yield from job.result() if executor is not None else job()

        try:
            chunk_start = start_row
            while True:
                raw = list(itertools.islice(raw_rows, self._batch_size))
                if not raw:
                    break
                prepared = [self._prepare(example) for example in raw]
                fingerprint = (
                    self._chunk_cache_fingerprint(prepared, source_identity, hash_fn)
                    if self._cache is not None
                    else None
                )
                job = (
                    executor.submit(process_chunk, prepared, chunk_start, fingerprint)
                    if executor is not None
                    else functools.partial(process_chunk, prepared, chunk_start, fingerprint)
                )
                pending.append(job)
                chunk_start += len(raw)
                while len(pending) >= window:
                    yield from collect(pending.popleft())
            while pending:
                yield from collect(pending.popleft())
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Stream tokenized rows from ``shard_name``."""
        yield from self._iter_tokenized(shard_name, iter(self._source.open_shard(shard_name)), 0)

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Stream tokenized rows from ``shard_name`` starting at ``row`` (aligned to chunk boundaries)."""
        row = max(int(row), 0)
        chunk_start = row - row % self._batch_size
        tokenized = self._iter_tokenized(
            shard_name, iter(self._source.open_shard_at_row(shard_name, chunk_start)), chunk_start
        )
        try:
            yield from itertools.islice(tokenized, row - chunk_start, None)
        finally:
            tokenized.close()

    def __repr__(self) -> str:
        max_len = self._tokenizer_config.max_length if self._tokenizer_config else "?"
        return f"TokenizedShardedSource({self._source!r}, max_length={max_len}, content_field={self._content_field!r})"


def batched_tokenize_iterator(
    source: ShardedDataSource[dict],
    tokenizer: PreTrainedTokenizer,
    tokenizer_config: TokenizerConfig,
    content_field: str = "text",
    batch_size: int = 1000,
    additional_fields: list[str] | None = None,
    format_callback: Callable[[dict], dict] | None = None,
    tokenizer_call_kwargs: dict | None = None,
) -> Iterator[dict]:
    """Iterate ``source`` in batches of ``batch_size``, yielding per-row tokenized dicts."""
    additional_fields = additional_fields or []
    manager = TokenizerManager()
    batch: list[dict] = []
    batch_meta: list[dict] = []

    def flush_batch():
        if not batch:
            return
        texts = [ex.get(content_field, "") for ex in batch]
        tokenized = manager.tokenize_batch(tokenizer, texts, tokenizer_config, call_kwargs=tokenizer_call_kwargs)
        for i in range(len(batch)):
            result = {k: v[i] for k, v in tokenized.items()}
            for field in additional_fields:
                if field in batch_meta[i]:
                    result[field] = batch_meta[i][field]
            yield result

    for shard_name in source.shard_names:
        for example in source.open_shard(shard_name):
            if format_callback is not None:
                example = format_callback(example)
            batch.append(example)
            batch_meta.append({f: example.get(f) for f in additional_fields})
            if len(batch) >= batch_size:
                yield from flush_batch()
                batch = []
                batch_meta = []
    yield from flush_batch()


class TokenizeStage(BaseStage):
    """Pipeline stage wrapping each configured dataset in a :class:`TokenizedShardedSource`."""

    def __init__(self, config: TokenizeStageConfig | None = None):
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or TokenizeStageConfig()
        self._tokenizer_manager = TokenizerManager()

    @property
    def name(self) -> str:
        return "tokenize"

    def _resolve_cache(self, context: PipelineContext, dataset_name: str) -> tp.Any:
        return context.get_cache_manager(dataset_name) if self._stage_config.cache_tokenized else None

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, ShardedDataSource]:
        """Wrap each dataset in ``data`` with its resolved tokenizer."""
        result = {}
        for ds_name, source in data.items():
            ds_config = context.config.get_dataset_by_name(ds_name)
            if ds_config is None:
                logger.warning(f"No config found for dataset '{ds_name}', skipping tokenization")
                result[ds_name] = source
                continue
            tok_config = merge_tokenizer_config(ds_config, context.config.default_tokenizer, self._stage_config)
            if tok_config is None:
                logger.warning(f"No tokenizer configured for dataset '{ds_name}', skipping")
                result[ds_name] = source
                continue
            result[ds_name] = tokenize_dataset_config(
                source=source,
                config=ds_config,
                global_tokenizer=context.config.default_tokenizer,
                stage_config=self._stage_config,
                tokenizer_manager=self._tokenizer_manager,
                cache=self._resolve_cache(context, ds_name),
            )
            logger.info(f"Tokenized dataset '{ds_name}' with {tok_config.name_or_path}")
            self._update_metric(f"{ds_name}_tokenizer", tok_config.name_or_path)
        return result


def tokenize_dataset_config(
    source: ShardedDataSource,
    config: DatasetConfig,
    global_tokenizer: str | None = None,
    stage_config: TokenizeStageConfig | None = None,
    tokenizer_manager: TokenizerManager | None = None,
    cache: tp.Any = None,
) -> ShardedDataSource:
    """Wrap ``source`` in a :class:`TokenizedShardedSource` resolved from ``config``."""
    tok_config = merge_tokenizer_config(config, global_tokenizer, stage_config or TokenizeStageConfig())
    if tok_config is None:
        raise ValueError("No tokenizer specified in config or as fallback")
    manager = tokenizer_manager if tokenizer_manager is not None else TokenizerManager()
    tokenizer = manager.get_tokenizer(tok_config)
    return TokenizedShardedSource(
        source=source,
        tokenizer=tokenizer,
        tokenizer_config=tok_config,
        content_field=config.content_field,
        additional_fields=config.additional_fields,
        format_callback=config.format_callback,
        format_fields=config.format_fields,
        tokenizer_call_kwargs=config.tokenizer_kwargs or None,
        batch_size=stage_config.batch_size if stage_config is not None else 1,
        num_workers=stage_config.num_workers if stage_config is not None else 1,
        remove_columns=stage_config.remove_columns if stage_config is not None else None,
        cache=cache if stage_config is None or stage_config.cache_tokenized else None,
        preserve_source_columns=stage_config is not None,
    )


def compute_tokenizer_hash(tokenizer_name: str) -> str:
    """Return a short 16-hex SHA-256 fingerprint of ``tokenizer_name``."""
    return hashlib.sha256(tokenizer_name.encode()).hexdigest()[:16]
