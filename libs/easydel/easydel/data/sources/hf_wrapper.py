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

"""Wrapper adapting HuggingFace ``Dataset``/``IterableDataset`` to :class:`ShardedDataSource`."""

from __future__ import annotations

import typing as tp
from collections.abc import Iterator, Sequence

from ..core.protocols import ShardedDataSource, ShardInfo
from .base import _coerce_example

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]


class HFDatasetShardedSource(ShardedDataSource[dict]):
    """Single-shard :class:`ShardedDataSource` adapter around a pre-loaded HF dataset."""

    def __init__(self, dataset: Dataset | IterableDataset, name: str | None = None):
        self._dataset = dataset
        self._name = name or "hf_dataset"
        self._is_iterable = self._check_is_iterable(dataset)
        self._length: int | None = None
        if not self._is_iterable:
            try:
                self._length = len(dataset)
            except (TypeError, AttributeError):
                pass

    @staticmethod
    def _check_is_iterable(dataset) -> bool:
        try:
            from datasets import IterableDataset  # pyright: ignore[reportMissingTypeStubs]

            if isinstance(dataset, IterableDataset):
                return True
        except ImportError:
            pass
        return not (hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"))

    @property
    def shard_names(self) -> Sequence[str]:
        return [f"{self._name}:0"]

    def num_shards(self) -> int:
        return 1

    def open_shard(self, shard_name: str) -> Iterator[dict]:
        """Yield examples from the wrapped dataset as plain dicts."""
        del shard_name
        if self._is_iterable:
            for example in self._dataset:
                yield _coerce_example(example)
        else:
            for i in range(len(self._dataset)):
                yield _coerce_example(self._dataset[i])

    def open_shard_at_row(self, shard_name: str, row: int) -> Iterator[dict]:
        """Yield examples starting at ``row`` (direct indexing for map-style datasets)."""
        del shard_name
        if self._is_iterable:
            for i, example in enumerate(self._dataset):
                if i >= row:
                    yield _coerce_example(example)
        else:
            for i in range(row, len(self._dataset)):
                yield _coerce_example(self._dataset[i])

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        return ShardInfo(shard_id=0, shard_name=shard_name, num_rows=self._length)

    @property
    def is_streaming(self) -> bool:
        """Whether the wrapped dataset is streaming/iterable."""
        return self._is_iterable

    @property
    def estimated_length(self) -> int | None:
        """Cached row count for map-style datasets, or ``None`` for streaming datasets."""
        return self._length

    def __len__(self) -> int:
        if self._length is not None:
            return self._length
        raise TypeError("Streaming HuggingFace datasets don't support len()")

    def __repr__(self) -> str:
        ds_type = "IterableDataset" if self._is_iterable else "Dataset"
        length_str = f", length={self._length}" if self._length else ""
        return f"HFDatasetShardedSource({ds_type}{length_str})"


def wrap_hf_dataset(dataset: Dataset | IterableDataset | ShardedDataSource) -> ShardedDataSource:
    """Return ``dataset`` unchanged if already a :class:`ShardedDataSource`, else wrap it."""
    if isinstance(dataset, ShardedDataSource):
        return dataset
    try:
        from datasets import Dataset, IterableDataset  # pyright: ignore[reportMissingTypeStubs]

        if isinstance(dataset, (Dataset, IterableDataset)):
            return HFDatasetShardedSource(dataset)
    except ImportError:
        pass
    if hasattr(dataset, "__iter__") or (hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")):
        return HFDatasetShardedSource(dataset)
    raise TypeError(
        f"Unsupported dataset type: {type(dataset)}. "
        "Expected HuggingFace Dataset, IterableDataset, or ShardedDataSource."
    )
