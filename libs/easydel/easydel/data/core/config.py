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

"""Dataclass configuration schemas for the data management pipeline."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class TokenizerConfig:
    """Resolved HuggingFace tokenizer identity and call-time keyword arguments."""

    name_or_path: str
    max_length: int = 2048
    truncation: bool = True
    padding: bool | Literal["max_length", "longest", "do_not_pad"] = False
    add_special_tokens: bool = True
    return_attention_mask: bool = True
    trust_remote_code: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return call-time kwargs suitable for ``tokenizer(text, **cfg.to_dict())``."""
        return {
            "max_length": self.max_length,
            "truncation": self.truncation,
            "padding": self.padding,
            "add_special_tokens": self.add_special_tokens,
            "return_attention_mask": self.return_attention_mask,
        }


@dataclass
class DatasetConfig:
    """Per-dataset source, tokenization, caching, and save settings for :class:`PipelineConfig`."""

    data_files: str | os.PathLike | list[str | os.PathLike]

    name: str | None = None

    type: Literal["json", "jsonl", "parquet", "csv", "arrow", "huggingface", "hf", "txt"] | None = None
    split: str = "train"
    num_rows: int | None = None
    dataset_split_name: str | None = None

    tokenizer: str | TokenizerConfig | None = None
    tokenizer_kwargs: dict[str, Any] | None = None

    cache_path: str | None = None
    cache_enabled: bool = True

    save_path: str | None = None
    save_format: Literal["parquet", "arrow", "jsonl"] | None = None

    content_field: str = "text"
    additional_fields: list[str] | None = None
    format_callback: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    format_fields: dict[str, str] | None = None

    shard_column: str | None = None
    num_shards: int | None = None

    # Appended to preserve the positional constructor order of existing dataset fields.
    max_row_group_bytes: int | None = None

    def __post_init__(self):
        if not self.data_files:
            raise ValueError("data_files is required")
        if isinstance(self.tokenizer, dict):
            self.tokenizer = TokenizerConfig(**self.tokenizer)

    def get_tokenizer_config(self) -> TokenizerConfig | None:
        """Return :attr:`tokenizer` normalized as a :class:`TokenizerConfig`, or ``None``."""
        if self.tokenizer is None:
            return None
        if isinstance(self.tokenizer, str):
            return TokenizerConfig(name_or_path=self.tokenizer)
        return self.tokenizer


@dataclass
class SourceStageConfig:
    """Global settings for reading raw datasets in the source stage."""

    streaming: bool = True
    cloud_max_retries: int = 3
    cloud_retry_delay: float = 1.0
    dask_storage_options: dict[str, Any] | None = None
    metadata_cache_dir: str | None = None
    process_index: int | None = None


@dataclass
class TokenizeStageConfig:
    """Defaults for the tokenization stage shared across datasets."""

    default_tokenizer: str | None = None
    max_length: int = 2048
    batch_size: int = 1000
    num_workers: int = 4
    cache_tokenized: bool = True
    remove_columns: list[str] | None = None


@dataclass
class CacheStageConfig:
    """Configuration for the multi-tier (memory/disk/hierarchical) dataset cache."""

    enabled: bool = True
    cache_type: Literal["memory", "disk", "hierarchical"] = "hierarchical"
    cache_dir: str = ".cache/easydel_pipeline"
    memory_cache_size: int = 100
    disk_cache_expiry: int = 86400
    compression: Literal["none", "gzip", "lz4", "zstd"] = "none"
    hash_fn: Literal["content", "path", "combined"] = "combined"


@dataclass
class WeightSchedulePoint:
    """One ``(step, weights)`` knot in a curriculum mixing schedule."""

    step: int
    weights: dict[str, float]

    def __post_init__(self):
        negative = {k: v for k, v in self.weights.items() if v < 0}
        if negative:
            raise ValueError(f"Schedule weights must be non-negative, got {negative}")
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total}")


@dataclass
class MixStageConfig:
    """Configuration for static or scheduled block-based dataset mixing."""

    weights: dict[str, float] | None = None
    weight_schedule: list[WeightSchedulePoint] | None = None
    weight_schedule_type: Literal["step", "linear", "cosine"] = "step"
    block_size: int = 1000
    stop_strategy: Literal["restart", "first_exhausted", "all_exhausted", "error"] = "restart"
    seed: int | None = None
    reshuffle_on_restart: bool = False
    attach_dataset_ids: bool = False

    def __post_init__(self):
        if self.weights is not None:
            total = sum(self.weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"Weights must sum to 1.0, got {total}")
        if self.weight_schedule is not None:
            self.weight_schedule = [
                WeightSchedulePoint(**point) if isinstance(point, dict) else point for point in self.weight_schedule
            ]


@dataclass
class PackStageConfig:
    """Configuration for concatenating tokenized rows into fixed-length windows."""

    enabled: bool = False
    seq_length: int = 2048
    eos_token_id: int = 2
    pad_token_id: int = 0
    strategy: Literal["greedy", "pool", "first_fit"] = "greedy"
    num_packers: int = 4
    include_segment_ids: bool = True
    shuffle_packed: bool = True
    shuffle_buffer_factor: int = 10
    return_stats: bool = True
    record_context_stats: bool = True
    warn_on_padded_input: bool = True
    extra_field_pad_values: dict[str, int] | None = None
    extra_field_separator_values: dict[str, int] | None = None


@dataclass
class LoadStageConfig:
    """Runtime settings for batching, shuffling, prefetching, and device placement."""

    batch_size: int = 8
    prefetch_enabled: bool = True
    prefetch_workers: int = 2
    prefetch_buffer_size: int = 4
    shuffle_buffer_size: int | None = None
    drop_last: bool = True
    prefetch_to_device: bool = False
    collate_fn: Callable[[list[dict]], dict] | None = None


@dataclass
class SaveStageConfig:
    """Settings for persisting processed datasets to disk/cloud and optional Hub upload."""

    enabled: bool = False
    output_dir: str = "./output"
    format: Literal["parquet", "arrow", "jsonl"] = "parquet"
    num_shards: int | None = None
    compression: str | None = None
    max_shard_size: str | int = "500MB"
    overwrite: bool = False
    push_to_hub: bool = False
    hub_repo_id: str | None = None
    hub_private: bool = False
    hub_token: str | None = None
    row_group_size: int | None = None
    row_group_target_bytes: int = 64 * 1024 * 1024


@dataclass
class RayConfig:
    """Settings for distributing preprocessing across a Ray actor pool."""

    enabled: bool = False
    num_workers: int = 4
    resources_per_worker: dict[str, float] | None = None
    use_gpu: bool = False
    object_store_memory: int | None = None


@dataclass
class ObservabilityConfig:
    """Logging, metrics, and progress-display settings for the pipeline."""

    progress_enabled: bool = True
    progress_type: Literal["tqdm", "rich", "json", "none"] = "tqdm"
    metrics_enabled: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_interval: int = 100


_STAGE_CONFIG_TYPES: dict[str, type] = {
    "source": SourceStageConfig,
    "tokenize": TokenizeStageConfig,
    "cache": CacheStageConfig,
    "mix": MixStageConfig,
    "pack": PackStageConfig,
    "load": LoadStageConfig,
    "save": SaveStageConfig,
    "ray": RayConfig,
    "observability": ObservabilityConfig,
}


@dataclass
class PipelineConfig:
    """Top-level declarative configuration for :class:`~easydel.data.execution.pipeline.Pipeline`."""

    datasets: list[DatasetConfig]

    default_tokenizer: str | None = None
    streaming: bool = True
    seed: int | None = None

    source: SourceStageConfig = field(default_factory=SourceStageConfig)
    tokenize: TokenizeStageConfig = field(default_factory=TokenizeStageConfig)
    cache: CacheStageConfig = field(default_factory=CacheStageConfig)
    mix: MixStageConfig = field(default_factory=MixStageConfig)
    pack: PackStageConfig = field(default_factory=PackStageConfig)
    load: LoadStageConfig = field(default_factory=LoadStageConfig)
    save: SaveStageConfig = field(default_factory=SaveStageConfig)
    ray: RayConfig = field(default_factory=RayConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)

    def __post_init__(self):
        if not self.datasets:
            raise ValueError("At least one dataset is required")
        self.datasets = [DatasetConfig(**ds) if isinstance(ds, dict) else ds for ds in self.datasets]
        for name, config_type in _STAGE_CONFIG_TYPES.items():
            value = getattr(self, name)
            if value is None:
                setattr(self, name, config_type())
            elif isinstance(value, dict):
                setattr(self, name, config_type(**value))
        for i, ds in enumerate(self.datasets):
            if not ds.name:
                ds.name = get_dataset_name(ds, i)

    def get_dataset_by_name(self, name: str) -> DatasetConfig | None:
        """Return the first :class:`DatasetConfig` matching ``name``, or ``None``."""
        for ds in self.datasets:
            if ds.name == name:
                return ds
        return None

    def validate(self) -> list[str]:
        """Validate dataset name uniqueness and mix/schedule references; return error strings."""
        errors: list[str] = []
        names = [ds.name for ds in self.datasets]
        if len(names) != len(set(names)):
            errors.append("Duplicate dataset names found")
        if self.mix.weights:
            for name in self.mix.weights:
                if name not in names:
                    errors.append(f"Mix weight references unknown dataset: {name}")
        if self.mix.weight_schedule:
            for point in self.mix.weight_schedule:
                for name in point.weights:
                    if name not in names:
                        errors.append(f"Weight schedule at step {point.step} references unknown dataset: {name}")
        return errors


def get_dataset_name(ds_cfg: DatasetConfig, index: int) -> str:
    """Return ``ds_cfg.name`` when set, otherwise ``f"dataset_{index}"``."""
    return ds_cfg.name if ds_cfg.name else f"dataset_{index}"


def merge_tokenizer_config(
    ds_cfg: DatasetConfig,
    global_tokenizer: str | None,
    stage_cfg: TokenizeStageConfig,
) -> TokenizerConfig | None:
    """Resolve the effective :class:`TokenizerConfig` (dataset > stage > global fallback)."""
    # A bare-string tokenizer only names the model, so stage_cfg.max_length applies.
    if isinstance(ds_cfg.tokenizer, str):
        return TokenizerConfig(name_or_path=ds_cfg.tokenizer, max_length=stage_cfg.max_length)
    tok_cfg = ds_cfg.get_tokenizer_config()
    if tok_cfg is not None:
        return tok_cfg
    fallback = stage_cfg.default_tokenizer or global_tokenizer
    if fallback:
        return TokenizerConfig(name_or_path=fallback, max_length=stage_cfg.max_length)
    return None
