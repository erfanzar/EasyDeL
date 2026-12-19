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

"""Type definitions and legacy mixture containers for data management."""

from __future__ import annotations

import json
import os
import typing as tp
from enum import StrEnum

from eformer.paths import ePath, ePathLike
from eformer.pytree import auto_pytree, field

from easydel.utils.helpers import get_cache_dir


def _uncompressed_filename(path: str) -> str:
    name = str(path).lower()
    for suffix in (".gz", ".zst", ".bz2", ".xz"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


class DatasetType(StrEnum):
    """Supported dataset container formats."""

    JSON = "json"
    PARQUET = "parquet"
    CSV = "csv"
    ARROW = "arrow"
    HF = "huggingface"
    TSV = "tsv"
    TXT = "txt"

    @classmethod
    def from_string(cls, value: str) -> DatasetType | str:
        """Coerce ``value`` to a :class:`DatasetType` (case-insensitive), or return unchanged."""
        try:
            return cls(value.lower())
        except ValueError:
            return value

    @classmethod
    def infer_from_path(cls, path: str) -> DatasetType | None:
        """Infer a :class:`DatasetType` from ``path`` (handling outer compression suffixes)."""
        path = _uncompressed_filename(path)
        mapping = {
            (".json", ".jsonl"): cls.JSON,
            (".parquet", ".pq"): cls.PARQUET,
            (".csv",): cls.CSV,
            (".arrow",): cls.ARROW,
            (".tsv",): cls.TSV,
            (".txt",): cls.TXT,
        }
        for exts, dtype in mapping.items():
            if any(path.endswith(ext) for ext in exts):
                return dtype
        return None


@auto_pytree
class BaseDatasetInform:
    """Per-dataset declaration for :class:`DatasetMixture`."""

    name: str | None = None
    type: DatasetType | str | None = None
    data_files: os.PathLike | str | list[os.PathLike | str] | None = None
    num_rows: int | None = None
    dataset_split_name: str | None = None
    split: str = "train"
    format_callback: tp.Callable[[dict[str, tp.Any]], dict[str, tp.Any]] | None = None
    format_fields: dict[str, str] | None = None
    filter_fn: tp.Callable[[dict[str, tp.Any]], bool] | None = field(default=None, kw_only=True)
    max_samples: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.max_samples is not None and self.max_samples < 0:
            raise ValueError("max_samples must be >= 0")
        if self.type is None:
            inferred_type = None
            if self.data_files:
                first_file = (
                    (self.data_files[0] if self.data_files else None)
                    if isinstance(self.data_files, list)
                    else self.data_files
                )
                if first_file is not None:
                    inferred_type = DatasetType.infer_from_path(os.fspath(first_file))
            if inferred_type:
                self.type = inferred_type
            if self.type is None:
                raise ValueError(
                    "we couldn't automatically find type based on data files, "
                    "please provide correct type or format for data files"
                )
        if isinstance(self.type, str):
            try:
                self.type = DatasetType.from_string(self.type)
            except ValueError:
                pass

        if self.dataset_split_name and str(self.get_str_type()) not in {"huggingface", "hf"}:
            import warnings

            warnings.warn(
                "dataset_split_name is ignored for file-based dataset types; it will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )

    def get_str_type(self):
        """Return the dataset format tag as a lowercase string."""
        try:
            return self.type.value.lower()
        except Exception:
            return self.type


@auto_pytree
class TextDatasetInform(BaseDatasetInform):
    """Text dataset declaration for :class:`DatasetMixture`."""

    content_field: str | None = "content"
    additional_fields: list[str] | None = None
    preprocessing_fn: tp.Callable[[dict[str, tp.Any]], dict[str, tp.Any]] | None = None
    assistant_only: bool | None = None


@auto_pytree
class VisualDatasetInform(BaseDatasetInform):
    """Image/multimodal dataset declaration for :class:`DatasetMixture`."""

    pixel_field: str = "images"
    content_field: str | None = None
    image_size: tuple[int, int] | None = None
    preprocessing_fn: tp.Callable[[dict[str, tp.Any]], dict[str, tp.Any]] | None = None


@auto_pytree
class DatasetMixture:
    """Declarative multi-dataset training mixture (legacy API; see :class:`PipelineConfig`)."""

    informs: list[VisualDatasetInform | TextDatasetInform]
    cache_dir: str | ePathLike = field(default_factory=get_cache_dir)
    streaming: bool = True
    text_target_field: str = "text"
    image_target_field: str = "image"
    batch_size: int = 1
    shuffle_buffer_size: int | None = None
    seed: int | None = 42

    pack_tokens: bool = False
    tokens_field_name: str = "tokens"
    pack_seq_length: int | None = None
    pack_eos_token_id: int = 0
    pack_shuffle: bool = True
    pack_shuffle_buffer_factor: int = 16
    pack_tokenize_batch_size: int | None = None
    dask_storage_options: dict[str, tp.Any] | None = None

    pack_on_the_fly: bool = False
    tokenize_callback: tp.Callable[[dict[str, tp.Any]], list[int]] | None = None

    prefetch_workers: int = 2
    prefetch_buffer_size: int = 4

    cloud_max_retries: int = 3
    cloud_retry_delay: float = 0.1
    cache_remote_files: bool = True
    cache_expiry_seconds: int = 86400

    block_mixture: bool = True
    mixture_block_size: int = 2048
    stop_strategy: str = "restart"
    attach_dataset_ids: bool = False

    mixture_weights: dict[str, float] | None = None
    use_fast_loader: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if isinstance(self.cache_dir, str):
            self.cache_dir = ePath(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _dict_from_json_file(cls, json_file: str | os.PathLike):
        with open(json_file, encoding="utf-8") as reader:
            return json.loads(reader.read())

    def to_json_string(self) -> str:
        """Serialize this mixture into a deterministic, pretty-printed JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def load_mixture(cls, json_file: str | os.PathLike):
        """Reconstruct a :class:`DatasetMixture` from a JSON file written by :meth:`save_mixture`."""
        config_dict = cls._dict_from_json_file(json_file)
        mixture = cls(**config_dict)
        mixture.informs = [
            VisualDatasetInform(**inform)
            if isinstance(inform, dict) and "pixel_field" in inform
            else TextDatasetInform(**inform)
            for inform in mixture.informs
        ]
        return mixture

    def save_mixture(self, json_file_path: str | os.PathLike):
        """Write this mixture to ``json_file_path`` as UTF-8 JSON."""
        with open(json_file_path, "w", encoding="utf-8") as writer:
            writer.write(self.to_json_string())

    def build(self):
        """Build the runnable dataset via :func:`easydel.data.execution.pipeline.build_dataset`."""
        pipeline_mod = __import__("easydel.data.execution.pipeline", fromlist=["build_dataset"])
        return pipeline_mod.build_dataset(self)


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or materialized."""
