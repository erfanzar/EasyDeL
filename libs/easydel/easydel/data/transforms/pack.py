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

"""Token packing utilities (greedy, pool, first-fit) and pipeline PackStage."""

from __future__ import annotations

import logging
import random
import typing as tp
from dataclasses import dataclass

import numpy as np

from ..core.config import PackStageConfig
from ..core.protocols import BaseStage, PipelineContext, ShardedDataSource

if tp.TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)


def _default_separator_values(
    pad_values: dict[str, int],
    separator_overrides: dict[str, int] | None,
) -> dict[str, int]:
    separators = dict(pad_values)
    if separator_overrides:
        separators.update(separator_overrides)
    return separators


def _align_field_values(values: tp.Iterable[int] | None, token_count: int, pad_value: int) -> list[int]:
    aligned = [] if values is None else list(values)
    if len(aligned) < token_count:
        aligned = aligned + [pad_value] * (token_count - len(aligned))
    return aligned[:token_count]


def _align_extra_fields(
    pad_values: dict[str, int],
    token_count: int,
    extra_fields: dict[str, tp.Any] | None,
) -> dict[str, list[int]]:
    provided = extra_fields or {}
    return {
        field_name: _align_field_values(provided.get(field_name), token_count, pad_value)
        for field_name, pad_value in pad_values.items()
    }


@dataclass
class PackedSequence:
    """One fixed-length packed token window with optional attention mask, segment IDs, and provenance."""

    input_ids: np.ndarray
    attention_mask: np.ndarray | None = None
    segment_ids: np.ndarray | None = None
    extra_fields: dict[str, np.ndarray] | None = None
    source_ids: list[str] | None = None
    num_segments: int = 0

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return a stack-friendly dictionary of non-``None`` arrays."""
        result: dict[str, np.ndarray] = {"input_ids": self.input_ids}
        if self.attention_mask is not None:
            result["attention_mask"] = self.attention_mask
        if self.segment_ids is not None:
            result["segment_ids"] = self.segment_ids
        if self.extra_fields is not None:
            result.update(self.extra_fields)
        return result


@dataclass
class PackingStats:
    """Aggregated packing efficiency and window statistics for a packer run."""

    seq_length: int
    total_input_tokens: int = 0
    total_packed_tokens: int = 0
    total_emitted_windows: int = 0
    total_eos_separators: int = 0
    perfect_fills: int = 0
    total_segments: int = 0

    @property
    def efficiency(self) -> float:
        """Fraction of emitted token positions that are non-padding."""
        denom = self.total_emitted_windows * self.seq_length
        return self.total_packed_tokens / denom if denom > 0 else 0.0

    @property
    def avg_segments_per_window(self) -> float:
        """Average number of original examples packed into each window."""
        return self.total_segments / self.total_emitted_windows if self.total_emitted_windows > 0 else 0.0

    def record_window(self, token_count: int, num_segments: int) -> None:
        """Update counters for one emitted window with ``token_count`` real tokens."""
        self.total_packed_tokens += token_count
        self.total_emitted_windows += 1
        self.total_segments += num_segments
        if token_count == self.seq_length:
            self.perfect_fills += 1

    def merge(self, other: PackingStats) -> None:
        """Accumulate counters from ``other`` into ``self``."""
        self.total_input_tokens += other.total_input_tokens
        self.total_packed_tokens += other.total_packed_tokens
        self.total_emitted_windows += other.total_emitted_windows
        self.total_eos_separators += other.total_eos_separators
        self.perfect_fills += other.perfect_fills
        self.total_segments += other.total_segments

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize packing stats to a JSON-friendly dictionary."""
        return {
            "seq_length": self.seq_length,
            "total_input_tokens": self.total_input_tokens,
            "total_packed_tokens": self.total_packed_tokens,
            "total_emitted_windows": self.total_emitted_windows,
            "total_eos_separators": self.total_eos_separators,
            "perfect_fills": self.perfect_fills,
            "total_segments": self.total_segments,
            "efficiency": self.efficiency,
            "avg_segments_per_window": self.avg_segments_per_window,
        }


class _BaseTokenPacker:
    """Shared window-assembly, padding, extra-field alignment, provenance, and stats base."""

    def __init__(
        self,
        seq_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        include_segment_ids: bool = True,
        extra_field_pad_values: dict[str, int] | None = None,
        extra_field_separator_values: dict[str, int] | None = None,
    ):
        self.seq_length = seq_length
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.include_segment_ids = include_segment_ids
        self.extra_field_pad_values = extra_field_pad_values or {}
        self.extra_field_separator_values = _default_separator_values(
            self.extra_field_pad_values, extra_field_separator_values
        )
        self._stats = PackingStats(seq_length=seq_length)

    @property
    def stats(self) -> PackingStats:
        """Return accumulated packing statistics."""
        return self._stats

    def _normalize_extra_fields(
        self,
        tokens: list[int],
        extra_fields: dict[str, list[int]] | None,
    ) -> dict[str, list[int]]:
        return _align_extra_fields(self.extra_field_pad_values, len(tokens), extra_fields)

    def _assemble_window(
        self,
        tokens: list[int],
        segments: list[int] | None,
        extra_buffers: dict[str, list[int]],
        source_ids: list[str],
        num_segments: int,
        *,
        pad_segment_id: int = 0,
        include_attention_mask: bool = False,
    ) -> PackedSequence:
        """Pad (if needed), assemble arrays, update stats, and return a :class:`PackedSequence`."""
        n_tokens = len(tokens)
        pad_len = self.seq_length - n_tokens
        input_ids = np.array(tokens + [self.pad_token_id] * pad_len if pad_len else tokens, dtype=np.int32)

        attention_mask = None
        if include_attention_mask:
            attention_mask = np.ones(self.seq_length, dtype=np.int32)
            attention_mask[n_tokens:] = 0

        segment_ids = None
        if self.include_segment_ids and segments is not None:
            seg_values = segments + [pad_segment_id] * pad_len if pad_len else segments
            segment_ids = np.array(seg_values, dtype=np.int32)

        extra_fields = {
            field_name: np.array(
                values + [self.extra_field_pad_values[field_name]] * pad_len if pad_len else values,
                dtype=np.int32,
            )
            for field_name, values in extra_buffers.items()
        } or None

        self._stats.record_window(n_tokens, num_segments)
        return PackedSequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            extra_fields=extra_fields,
            source_ids=list(source_ids) if source_ids else None,
            num_segments=num_segments,
        )


class GreedyPacker(_BaseTokenPacker):
    """Streaming first-come-first-served packer filling one ``seq_length`` window at a time."""

    def __init__(
        self,
        seq_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        include_segment_ids: bool = True,
        extra_field_pad_values: dict[str, int] | None = None,
        extra_field_separator_values: dict[str, int] | None = None,
    ):
        super().__init__(
            seq_length=seq_length,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            include_segment_ids=include_segment_ids,
            extra_field_pad_values=extra_field_pad_values,
            extra_field_separator_values=extra_field_separator_values,
        )
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._buffer: list[int] = []
        self._segment_ids: list[int] = []
        self._extra_buffers: dict[str, list[int]] = {key: [] for key in self.extra_field_pad_values}
        self._source_ids: list[str] = []
        self._current_segment = 0

    def add(
        self,
        tokens: list[int],
        source_id: str | None = None,
        extra_fields: dict[str, list[int]] | None = None,
    ) -> list[PackedSequence]:
        """Append one tokenized example and return all completed windows."""
        results: list[PackedSequence] = []
        self._stats.total_input_tokens += len(tokens)
        if not tokens:
            return results

        aligned_extra = self._normalize_extra_fields(tokens, extra_fields)
        for index, tok in enumerate(tokens):
            self._buffer.append(tok)
            if self.include_segment_ids:
                self._segment_ids.append(self._current_segment)
            for field_name, values in aligned_extra.items():
                self._extra_buffers[field_name].append(values[index])
            if len(self._buffer) >= self.seq_length:
                results.append(self._flush(mid_example=True))

        if self._buffer:
            self._buffer.append(self.eos_token_id)
            self._stats.total_eos_separators += 1
            if self.include_segment_ids:
                self._segment_ids.append(self._current_segment)
            for field_name, sep_val in self.extra_field_separator_values.items():
                self._extra_buffers[field_name].append(sep_val)
            self._current_segment += 1
            if source_id:
                self._source_ids.append(source_id)

        if len(self._buffer) >= self.seq_length:
            results.append(self._flush())

        return results

    def _flush(self, mid_example: bool = False) -> PackedSequence:
        num_segments = self._current_segment + int(mid_example)
        result = self._assemble_window(
            self._buffer[: self.seq_length],
            self._segment_ids[: self.seq_length] if self.include_segment_ids else None,
            {k: v[: self.seq_length] for k, v in self._extra_buffers.items()},
            self._source_ids,
            num_segments,
            include_attention_mask=False,
        )
        self._buffer = self._buffer[self.seq_length :]
        if self.include_segment_ids:
            self._segment_ids = self._segment_ids[self.seq_length :]
        for field_name in self._extra_buffers:
            self._extra_buffers[field_name] = self._extra_buffers[field_name][self.seq_length :]
        self._source_ids = []
        self._current_segment = 0
        return result

    def flush_final(self) -> PackedSequence | None:
        """Emit the padded trailing partial window when iteration ends, or ``None`` if empty."""
        if not self._buffer:
            return None
        result = self._assemble_window(
            self._buffer,
            self._segment_ids if self.include_segment_ids else None,
            self._extra_buffers,
            self._source_ids,
            self._current_segment,
            pad_segment_id=self._current_segment,
            include_attention_mask=True,
        )
        self._reset_buffers()
        return result


class PoolPacker:
    """Pool of ``num_packers`` :class:`GreedyPacker` instances using best-fit routing."""

    def __init__(
        self,
        seq_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        num_packers: int = 4,
        include_segment_ids: bool = True,
        extra_field_pad_values: dict[str, int] | None = None,
        extra_field_separator_values: dict[str, int] | None = None,
    ):
        self.seq_length = seq_length
        self.num_packers = num_packers
        self._packers = [
            GreedyPacker(
                seq_length,
                eos_token_id,
                pad_token_id,
                include_segment_ids,
                extra_field_pad_values,
                extra_field_separator_values,
            )
            for _ in range(num_packers)
        ]

    def add(
        self,
        tokens: list[int],
        source_id: str | None = None,
        extra_fields: dict[str, list[int]] | None = None,
    ) -> list[PackedSequence]:
        """Route ``tokens`` to the best-fit inner packer and return any completed windows."""
        token_len = len(tokens)
        best_idx = 0
        best_fit = float("inf")
        for i, packer in enumerate(self._packers):
            remaining_after = self.seq_length - (len(packer._buffer) + token_len + 1)
            if 0 <= remaining_after < best_fit:
                best_fit = remaining_after
                best_idx = i
        return self._packers[best_idx].add(tokens, source_id, extra_fields)

    def flush_all(self) -> list[PackedSequence]:
        """Drain trailing padded windows from every non-empty inner packer."""
        return [res for packer in self._packers if (res := packer.flush_final()) is not None]

    @property
    def stats(self) -> PackingStats:
        """Aggregate :class:`PackingStats` across all inner packers."""
        aggregated = PackingStats(seq_length=self.seq_length)
        for packer in self._packers:
            aggregated.merge(packer.stats)
        return aggregated


class FirstFitPacker(_BaseTokenPacker):
    """Buffered first-fit-decreasing bin packer for higher packing density."""

    def __init__(
        self,
        seq_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        include_segment_ids: bool = True,
        buffer_size: int = 1000,
        extra_field_pad_values: dict[str, int] | None = None,
        extra_field_separator_values: dict[str, int] | None = None,
    ):
        super().__init__(
            seq_length=seq_length,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            include_segment_ids=include_segment_ids,
            extra_field_pad_values=extra_field_pad_values,
            extra_field_separator_values=extra_field_separator_values,
        )
        self.buffer_size = buffer_size
        self._pending: list[tuple[list[int], str | None, dict[str, list[int]]]] = []

    def add(
        self,
        tokens: list[int],
        source_id: str | None = None,
        extra_fields: dict[str, list[int]] | None = None,
    ) -> list[PackedSequence]:
        """Buffer one example (splitting oversized inputs into ``seq_length`` chunks) and pack when full."""
        self._stats.total_input_tokens += len(tokens)
        aligned = self._normalize_extra_fields(tokens, extra_fields)
        for start in range(0, len(tokens), self.seq_length):
            chunk = tokens[start : start + self.seq_length]
            chunk_fields = {name: values[start : start + self.seq_length] for name, values in aligned.items()}
            self._pending.append((chunk, source_id, chunk_fields))
        return self._pack_buffer() if len(self._pending) >= self.buffer_size else []

    def _pack_buffer(self) -> list[PackedSequence]:
        if not self._pending:
            return []
        sorted_pending = sorted(self._pending, key=lambda x: len(x[0]), reverse=True)
        bins: list[tuple[list[int], list[int], list[str], dict[str, list[int]]]] = []

        for tokens, source_id, extra_fields in sorted_pending:
            append_eos = len(tokens) < self.seq_length
            token_len = len(tokens) + int(append_eos)
            target_bin = None
            for b in bins:
                if len(b[0]) + token_len <= self.seq_length:
                    target_bin = b
                    break
            if target_bin is None:
                target_bin = ([], [], [], {k: [] for k in extra_fields})
                bins.append(target_bin)

            bin_tokens, bin_segments, bin_sources, bin_extra = target_bin
            segment_id = max(bin_segments) + 1 if bin_segments else 0
            bin_tokens.extend(tokens)
            if append_eos:
                bin_tokens.append(self.eos_token_id)
                self._stats.total_eos_separators += 1
            bin_segments.extend([segment_id] * token_len)
            for field_name, values in extra_fields.items():
                bin_extra[field_name].extend(values)
                if append_eos:
                    bin_extra[field_name].append(self.extra_field_separator_values[field_name])
            if source_id:
                bin_sources.append(source_id)

        results = []
        for bin_tokens, bin_segments, bin_sources, bin_extra in bins:
            max_seg = max(bin_segments) if bin_segments else 0
            num_segments = max_seg + 1 if bin_segments else 0
            results.append(
                self._assemble_window(
                    bin_tokens,
                    bin_segments if self.include_segment_ids else None,
                    bin_extra,
                    bin_sources,
                    num_segments,
                    pad_segment_id=max_seg + 1,
                    include_attention_mask=True,
                )
            )
        self._pending = []
        return results

    def flush_all(self) -> list[PackedSequence]:
        """Pack and return all remaining buffered examples."""
        return self._pack_buffer()


class PackedShardedSource(ShardedDataSource[dict]):
    """:class:`ShardedDataSource` packing upstream tokenized rows with optional reservoir shuffle."""

    def __init__(
        self,
        source: ShardedDataSource[dict],
        seq_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        strategy: str = "greedy",
        num_packers: int = 4,
        include_segment_ids: bool = True,
        input_field: str = "input_ids",
        extra_field_pad_values: dict[str, int] | None = None,
        extra_field_separator_values: dict[str, int] | None = None,
        shuffle: bool = True,
        shuffle_buffer_factor: int = 10,
        seed: int | None = None,
        return_stats: bool = True,
        warn_on_padded_input: bool = True,
        on_iteration_end: tp.Callable[[PackingStats], None] | None = None,
    ):
        self._source = source
        self._seq_length = seq_length
        self._eos_token_id = eos_token_id
        self._pad_token_id = pad_token_id
        self._strategy = strategy
        self._num_packers = num_packers
        self._include_segment_ids = include_segment_ids
        self._input_field = input_field
        self._extra_field_pad_values = extra_field_pad_values or {}
        self._extra_field_separator_values = _default_separator_values(
            self._extra_field_pad_values, extra_field_separator_values
        )
        self._shuffle = shuffle
        self._shuffle_buffer_factor = shuffle_buffer_factor
        self._seed = seed
        self._return_stats = return_stats
        self._warn_on_padded_input = warn_on_padded_input
        self._on_iteration_end = on_iteration_end
        self._last_packing_stats: PackingStats | None = None
        self._epoch_counter = 0

    @property
    def packing_stats(self) -> PackingStats | None:
        """Return :class:`PackingStats` from the most recent iteration, or ``None``."""
        return self._last_packing_stats if self._return_stats else None

    @property
    def shard_names(self) -> Sequence[str]:
        return ["packed_shard_0"]

    def num_shards(self) -> int:
        return 1

    def _create_packer(self):
        common = dict(
            seq_length=self._seq_length,
            eos_token_id=self._eos_token_id,
            pad_token_id=self._pad_token_id,
            include_segment_ids=self._include_segment_ids,
            extra_field_pad_values=self._extra_field_pad_values,
            extra_field_separator_values=self._extra_field_separator_values,
        )
        if self._strategy == "pool":
            return PoolPacker(num_packers=self._num_packers, **common)
        if self._strategy == "first_fit":
            return FirstFitPacker(**common)
        return GreedyPacker(**common)

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Drive upstream shards through the configured packer and yield packed row dicts."""
        del shard_name
        epoch = self._epoch_counter
        self._epoch_counter += 1
        rng = random.Random(self._seed + epoch) if self._seed is not None else random.Random()
        packer = self._create_packer()
        shuffle_buffer: list[dict] = []
        max_buffer = self._shuffle_buffer_factor * 100

        def emit(packed: PackedSequence) -> dict | None:
            result = packed.to_dict()
            if not self._shuffle:
                return result
            if len(shuffle_buffer) < max_buffer:
                shuffle_buffer.append(result)
                return None
            idx = rng.randrange(0, max_buffer)
            out = shuffle_buffer[idx]
            shuffle_buffer[idx] = result
            return out

        def _run() -> Iterator[dict]:
            padded_check_budget = 5
            padded_check_seen = 0
            padded_check_full = 0

            for source_shard in self._source.shard_names:
                for example in self._source.open_shard(source_shard):
                    tokens = example.get(self._input_field, [])
                    if len(tokens) == 0:
                        continue
                    if self._warn_on_padded_input and padded_check_seen < padded_check_budget:
                        padded_check_seen += 1
                        if len(tokens) == self._seq_length:
                            padded_check_full += 1
                        else:
                            padded_check_seen = padded_check_budget

                    extra_fields = self._extract_extra_fields(example, len(tokens))
                    for packed in packer.add(list(tokens), example.get("__source__"), extra_fields):
                        if (out := emit(packed)) is not None:
                            yield out

            if self._warn_on_padded_input and padded_check_seen > 0 and padded_check_full == padded_check_seen:
                logger.warning(
                    "PackedShardedSource: first %d non-empty upstream rows all have length == seq_length (%d). "
                    "Inputs appear pre-padded, which makes packing inefficient. "
                    "Use SFTPreprocessTransform(packing_mode=True) or pass padding=False.",
                    padded_check_seen,
                    self._seq_length,
                )

            trailing = (
                packer.flush_all()
                if isinstance(packer, (PoolPacker, FirstFitPacker))
                else ([final] if (final := packer.flush_final()) is not None else [])
            )
            for packed in trailing:
                if (out := emit(packed)) is not None:
                    yield out

            if self._shuffle:
                rng.shuffle(shuffle_buffer)
                yield from shuffle_buffer

        try:
            yield from _run()
        finally:
            if self._return_stats:
                self._last_packing_stats = packer.stats
                if self._on_iteration_end is not None:
                    self._on_iteration_end(packer.stats)

    def __len__(self) -> int:
        return max(1, int(len(self._source) / 1.4))

    def __repr__(self) -> str:
        return (
            f"PackedShardedSource(seq_length={self._seq_length}, strategy={self._strategy!r}, source={self._source!r})"
        )

    def _extract_extra_fields(self, example: dict, token_count: int) -> dict[str, list[int]]:
        return _align_extra_fields(self._extra_field_pad_values, token_count, example)


class PackStage(BaseStage):
    """Pipeline stage wrapping each dataset in a :class:`PackedShardedSource`."""

    def __init__(self, config: PackStageConfig | None = None):
        super().__init__(config.__dict__ if config else {})
        self._stage_config = config or PackStageConfig()

    @property
    def name(self) -> str:
        return "pack"

    def process(
        self,
        data: dict[str, ShardedDataSource],
        context: PipelineContext,
    ) -> dict[str, ShardedDataSource]:
        """Wrap each source in ``data`` when packing is enabled; pass through otherwise."""
        if not self._stage_config.enabled:
            return data

        result = {}
        cfg = self._stage_config
        for ds_name, source in data.items():
            on_iteration_end = None
            if cfg.return_stats and cfg.record_context_stats:

                def _record(stats: PackingStats, ds: str = ds_name) -> None:
                    context.record_metric(self.name, f"{ds}_packing_stats", stats.to_dict())

                on_iteration_end = _record

            result[ds_name] = PackedShardedSource(
                source=source,
                seq_length=cfg.seq_length,
                eos_token_id=cfg.eos_token_id,
                pad_token_id=cfg.pad_token_id,
                strategy=cfg.strategy,
                num_packers=cfg.num_packers,
                include_segment_ids=cfg.include_segment_ids,
                shuffle=cfg.shuffle_packed,
                shuffle_buffer_factor=cfg.shuffle_buffer_factor,
                seed=context.seed,
                return_stats=cfg.return_stats,
                warn_on_padded_input=cfg.warn_on_padded_input,
                extra_field_pad_values=cfg.extra_field_pad_values,
                extra_field_separator_values=cfg.extra_field_separator_values,
                on_iteration_end=on_iteration_end,
            )
            logger.info(f"Packed dataset '{ds_name}' with strategy={cfg.strategy}")
        return result


def report_packing_stats(
    source: ShardedDataSource[dict],
    seq_length: int,
    eos_token_id: int = 2,
    pad_token_id: int = 0,
    strategy: str = "greedy",
    num_packers: int = 4,
    input_field: str = "input_ids",
    max_rows: int = 10000,
) -> PackingStats:
    """Pack up to ``max_rows`` from ``source`` and return its :class:`PackingStats`."""
    from .source import LimitedShardedSource

    packed = PackedShardedSource(
        source=LimitedShardedSource(source, max_rows=max_rows),
        seq_length=seq_length,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        strategy=strategy,
        num_packers=num_packers,
        input_field=input_field,
        shuffle=False,
        return_stats=True,
    )
    for _ in packed.open_shard(packed.shard_names[0]):
        pass
    return packed.packing_stats or PackingStats(seq_length=seq_length)


def pack_pre_tokenized(
    stream,
    seq_length: int,
    eos_token_id: int,
    batch_size: int,
    shuffle: bool,
    buffer_factor: int,
    tokens_field: str = "tokens",
    seed: int | None = None,
):
    """Return a generator function packing pre-tokenized rows into constant-length JAX arrays."""

    def gen():
        import jax.numpy as jnp

        buf = np.array([], dtype=np.int32)
        eos = np.array([eos_token_id], dtype=np.int32)
        shuffle_buf = []
        rng = random.Random(seed) if seed is not None else random.Random()
        max_buf = (batch_size or 1) * buffer_factor

        for sample in stream:
            toks = np.asarray(sample[tokens_field], dtype=np.int32)
            buf = np.concatenate([buf, toks], axis=0)
            if len(buf) % seq_length != 0:
                buf = np.concatenate([buf, eos], axis=0)
            while len(buf) >= seq_length:
                ex = {"input_ids": jnp.array(buf[:seq_length])}
                buf = buf[seq_length:]
                if shuffle:
                    if len(shuffle_buf) < max_buf:
                        shuffle_buf.append(ex)
                    else:
                        i = rng.randrange(0, max_buf)
                        yield shuffle_buf[i]
                        shuffle_buf[i] = ex
                else:
                    yield ex

        if len(buf):
            logger.info(
                f"pack_pre_tokenized: dropping trailing partial window of {len(buf)} tokens "
                f"(< seq_length={seq_length}); constant-length packing has no padded tail."
            )
        rng.shuffle(shuffle_buf)
        yield from shuffle_buf

    return gen


def pack_constant_length(
    stream,
    tokenize_fn,
    seq_length: int,
    eos_token_id: int,
    batch_size: int,
    shuffle: bool,
    buffer_factor: int,
    tokenize_batch_size: int | None = None,
    seed: int | None = None,
):
    """Return a generator function tokenizing on the fly and packing into constant-length chunks."""

    def token_iter():
        if tokenize_batch_size and tokenize_batch_size > 1:
            buf = []
            for ex in stream:
                buf.append(ex)
                if len(buf) >= tokenize_batch_size:
                    for toks in tokenize_fn(buf):
                        yield {"tokens": toks}
                    buf = []
            if buf:
                for toks in tokenize_fn(buf):
                    yield {"tokens": toks}
        else:
            for ex in stream:
                yield {"tokens": tokenize_fn(ex)}

    return pack_pre_tokenized(token_iter(), seq_length, eos_token_id, batch_size, shuffle, buffer_factor, seed=seed)
