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

"""Lightweight, non-mutating dataset profiling and packing-efficiency diagnostics."""

from __future__ import annotations

import logging
import typing as tp
from collections import Counter
from dataclasses import dataclass
from itertools import islice

from .core.protocols import ShardedDataSource
from .transforms.pack import FirstFitPacker, GreedyPacker, PoolPacker

if tp.TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

DEFAULT_LENGTH_FIELDS = ("input_ids", "attention_mask", "labels")


@dataclass
class DatasetProfile:
    """Aggregate health and packing-efficiency report for a sampled data source."""

    num_rows_sampled: int
    field_counts: dict[str, int]
    length_histogram: dict[str, dict[int, int]]
    length_percentiles: dict[str, dict[str, float]]
    truncation_rate: float
    padding_rate: float
    chat_template_fallback_rate: float
    source_distribution: dict[str, int]
    source_token_counts: dict[str, int]
    total_input_tokens: int
    estimated_packing_efficiency: dict[str, float]
    packing_efficiency_gap: dict[str, float]
    seq_length: int | None = None

    def to_dict(self) -> dict[str, tp.Any]:
        """Render the profile as a JSON-friendly dict."""
        return {
            "num_rows_sampled": self.num_rows_sampled,
            "field_counts": dict(self.field_counts),
            "length_histogram": {field: dict(sorted(hist.items())) for field, hist in self.length_histogram.items()},
            "truncation_rate": self.truncation_rate,
            "padding_rate": self.padding_rate,
            "chat_template_fallback_rate": self.chat_template_fallback_rate,
            "source_distribution": dict(self.source_distribution),
            "source_token_counts": dict(self.source_token_counts),
            "total_input_tokens": self.total_input_tokens,
            "length_percentiles": {field: dict(percs) for field, percs in self.length_percentiles.items()},
            "estimated_packing_efficiency": dict(self.estimated_packing_efficiency),
            "packing_efficiency_gap": dict(self.packing_efficiency_gap),
            "seq_length": self.seq_length,
        }

    def __str__(self) -> str:
        lines = [
            "DatasetProfile(",
            f"  num_rows_sampled={self.num_rows_sampled}",
            f"  field_counts={self.field_counts}",
            f"  length_histogram={self.length_histogram}",
            f"  truncation_rate={self.truncation_rate:.4f}",
            f"  padding_rate={self.padding_rate:.4f}",
            f"  chat_template_fallback_rate={self.chat_template_fallback_rate:.4f}",
            f"  source_distribution={self.source_distribution}",
            f"  source_token_counts={self.source_token_counts}",
            f"  total_input_tokens={self.total_input_tokens}",
            f"  length_percentiles={self.length_percentiles}",
            f"  estimated_packing_efficiency={self.estimated_packing_efficiency}",
            f"  packing_efficiency_gap={self.packing_efficiency_gap}",
            f"  seq_length={self.seq_length}",
            ")",
        ]
        return "\n".join(lines)


class DatasetProfiler:
    """Stream up to ``max_rows`` from a sharded source and build a :class:`DatasetProfile`.

    Args:
        max_rows: Maximum number of upstream rows to sample.
        seq_length: Window length for greedy/pool/first-fit packing simulation, or None.
        length_fields: Fields for length histograms (defaults to ``input_ids``, ``attention_mask``, ``labels``).
        eos_token_id: EOS token id passed to packing simulators.
        pad_token_id: PAD token id passed to packing simulators.
    """

    def __init__(
        self,
        max_rows: int = 10_000,
        seq_length: int | None = None,
        length_fields: Sequence[str] | None = None,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
    ):
        if max_rows < 0:
            raise ValueError("max_rows must be non-negative")
        self.max_rows = max_rows
        self.seq_length = seq_length
        self.length_fields = list(length_fields or DEFAULT_LENGTH_FIELDS)
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def profile(self, source: ShardedDataSource) -> DatasetProfile:
        """Collect a profile for ``source`` without mutating it."""
        field_counts: Counter[str] = Counter()
        length_histogram: dict[str, Counter] = {field: Counter() for field in self.length_fields}
        source_distribution: Counter[str] = Counter()
        source_token_counts: Counter[str] = Counter()

        truncated_rows = padded_rows = chat_template_fallback_rows = total_rows = total_input_tokens = 0
        input_id_lengths: list[int] = []
        length_values: dict[str, list[int]] = {field: [] for field in self.length_fields}

        upstream = source.iter_shards()
        try:
            for row in islice(upstream, self.max_rows):
                total_rows += 1
                if not isinstance(row, dict):
                    continue
                field_counts.update(row.keys())

                for field in self.length_fields:
                    length = self._get_length(row.get(field))
                    if length is not None:
                        length_histogram[field][length] += 1
                        length_values[field].append(length)

                input_length = self._get_length(row.get("input_ids"))
                if input_length is not None:
                    input_id_lengths.append(input_length)
                    total_input_tokens += input_length

                if row.get("truncated"):
                    truncated_rows += 1
                if self._is_padded(row):
                    padded_rows += 1
                if self._is_chat_template_fallback(row):
                    chat_template_fallback_rows += 1

                source_id = row.get("__source__")
                if source_id is not None:
                    key = str(source_id)
                    source_distribution[key] += 1
                    if input_length is not None:
                        source_token_counts[key] += input_length
        finally:
            close = getattr(upstream, "close", None)
            if close is not None:
                close()

        estimated: dict[str, float] = {}
        gaps: dict[str, float] = {}
        if self.seq_length is not None and input_id_lengths:
            estimated = self._estimate_packing_efficiency(input_id_lengths)
            greedy_eff = estimated.get("greedy", 0.0)
            gaps = {
                "pool_vs_greedy": estimated.get("pool", 0.0) - greedy_eff,
                "first_fit_vs_greedy": estimated.get("first_fit", 0.0) - greedy_eff,
            }

        return DatasetProfile(
            num_rows_sampled=total_rows,
            field_counts=dict(field_counts),
            length_histogram={field: dict(hist) for field, hist in length_histogram.items()},
            length_percentiles=self._compute_percentiles(length_values),
            truncation_rate=truncated_rows / total_rows if total_rows else 0.0,
            padding_rate=padded_rows / total_rows if total_rows else 0.0,
            chat_template_fallback_rate=chat_template_fallback_rows / total_rows if total_rows else 0.0,
            source_distribution=dict(source_distribution),
            source_token_counts=dict(source_token_counts),
            total_input_tokens=total_input_tokens,
            estimated_packing_efficiency=estimated,
            packing_efficiency_gap=gaps,
            seq_length=self.seq_length,
        )

    @staticmethod
    def _get_length(value: tp.Any) -> int | None:
        if value is None or isinstance(value, (str, bytes)):
            return None
        if isinstance(value, (list, tuple)):
            return len(value)
        try:
            return len(value)
        except Exception:
            return None

    @staticmethod
    def _sum_mask(value: tp.Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, list):
            return sum(1 for x in value if x)
        if hasattr(value, "sum"):
            try:
                return int(value.sum())
            except Exception:
                return None
        return None

    def _is_padded(self, row: dict[str, tp.Any]) -> bool:
        input_len = self._get_length(row.get("input_ids"))
        attention_mask = row.get("attention_mask")
        mask_len = self._get_length(attention_mask)
        if input_len is None or mask_len is None or input_len != mask_len:
            return False
        mask_sum = self._sum_mask(attention_mask)
        return mask_sum is not None and mask_sum < input_len

    @staticmethod
    def _is_chat_template_fallback(row: dict[str, tp.Any]) -> bool:
        return row.get("chat_template_applied") is False or row.get("template_fallback") is True

    @staticmethod
    def _compute_percentiles(length_values: dict[str, list[int]]) -> dict[str, dict[str, float]]:
        import numpy as np

        result: dict[str, dict[str, float]] = {}
        for field, values in length_values.items():
            if not values:
                result[field] = {"p50": 0.0, "p90": 0.0, "p99": 0.0}
                continue
            arr = np.asarray(values, dtype=np.float64)
            result[field] = {
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
            }
        return result

    def _estimate_packing_efficiency(self, lengths: list[int]) -> dict[str, float]:
        assert self.seq_length is not None
        seq_length = self.seq_length
        dummy_tokens = [self.eos_token_id]
        buffer_size = max(1, min(len(lengths), 1000))
        simulators = (
            ("greedy", GreedyPacker(seq_length, self.eos_token_id, self.pad_token_id), "flush_final"),
            ("pool", PoolPacker(seq_length, self.eos_token_id, self.pad_token_id, num_packers=4), "flush_all"),
            (
                "first_fit",
                FirstFitPacker(seq_length, self.eos_token_id, self.pad_token_id, buffer_size=buffer_size),
                "flush_all",
            ),
        )
        result: dict[str, float] = {}
        for name, packer, flush_name in simulators:
            for length in lengths:
                packer.add(dummy_tokens * length)
            getattr(packer, flush_name)()
            result[name] = packer.stats.efficiency
        return result


def profile_dataset(
    source: ShardedDataSource,
    max_rows: int = 10_000,
    seq_length: int | None = None,
    length_fields: Sequence[str] | None = None,
    eos_token_id: int = 1,
    pad_token_id: int = 0,
) -> DatasetProfile:
    """Profile ``source``, print the summary, and return the :class:`DatasetProfile`."""
    profile = DatasetProfiler(
        max_rows=max_rows,
        seq_length=seq_length,
        length_fields=length_fields,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    ).profile(source)
    print(profile)
    return profile
