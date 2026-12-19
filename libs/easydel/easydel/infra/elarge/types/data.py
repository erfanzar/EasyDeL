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

"""Dataset, tokenization, and mixture TypedDict schemas for the ELM data plane."""

from __future__ import annotations

import os
import typing as tp
from typing import Any, Literal, NotRequired, Required, TypedDict

from eformer.paths import ePathLike

from .aliases import DatasetTypeLike


class _BaseDatasetInformCfg(TypedDict, total=False):
    """Shared fields across text and visual dataset source descriptors."""

    name: NotRequired[str | None]
    weight: NotRequired[float]
    max_samples: NotRequired[int | None]
    filter_fn: NotRequired[tp.Callable[[dict[str, Any]], bool] | None]
    map_fn: NotRequired[tp.Callable[[dict[str, Any]], dict[str, Any]] | None]
    type: NotRequired[DatasetTypeLike | str | None]
    data_files: NotRequired[str | os.PathLike | list[str | os.PathLike] | None]
    dataset_split_name: NotRequired[str | None]
    split: NotRequired[str]
    num_rows: NotRequired[int | None]
    format_callback: NotRequired[tp.Callable[[dict[str, Any]], dict[str, Any]] | None]
    format_fields: NotRequired[dict[str, str] | None]
    preprocessing_fn: NotRequired[tp.Callable[[dict[str, Any]], dict[str, Any]] | None]


class TextDatasetInformCfg(_BaseDatasetInformCfg, total=False):
    """Configuration for a single text dataset source in the data pipeline."""

    content_field: NotRequired[str]
    additional_fields: NotRequired[list[str] | None]
    assistant_only: NotRequired[bool | None]
    parquet_access: NotRequired[Literal["stream", "random_access", "rowgroup_shuffle"]]
    group_pool_size: NotRequired[int]
    metadata_cache_dir: NotRequired[str | None]


class VisualDatasetInformCfg(_BaseDatasetInformCfg, total=False):
    """Configuration for a single visual/multimodal dataset source."""

    pixel_field: NotRequired[str]
    content_field: NotRequired[str | None]
    image_size: NotRequired[tuple[int, int] | None]


class TokenizationCfg(TypedDict, total=False):
    """Configuration for tokenizing dataset text into model-ready token IDs."""

    tokenizer: NotRequired[str | None]
    max_length: NotRequired[int]
    truncation: NotRequired[bool]
    padding: NotRequired[bool | Literal["max_length", "longest"]]
    add_special_tokens: NotRequired[bool]
    return_attention_mask: NotRequired[bool]
    text_field: NotRequired[str]
    output_field: NotRequired[str]
    num_proc: NotRequired[int | None]
    batched: NotRequired[bool]
    batch_size: NotRequired[int]
    remove_columns: NotRequired[list[str] | None]
    keep_in_memory: NotRequired[bool]


class DatasetSaveCfg(TypedDict, total=False):
    """Configuration for persisting processed datasets to disk/cloud or Hub."""

    output_path: Required[str]
    format: NotRequired[Literal["parquet", "arrow", "json", "jsonl"]]
    num_shards: NotRequired[int | None]
    compression: NotRequired[Literal["snappy", "gzip", "lz4", "zstd"] | None]
    max_shard_size: NotRequired[str | int]
    overwrite: NotRequired[bool]
    push_to_hub: NotRequired[bool]
    hub_repo_id: NotRequired[str | None]
    hub_private: NotRequired[bool]
    hub_token: NotRequired[str | None]


class DatasetMixtureCfg(TypedDict, total=False):
    """Configuration for mixing, shuffling, and packing multiple datasets."""

    informs: Required[list[TextDatasetInformCfg | VisualDatasetInformCfg]]
    cache_dir: NotRequired[str | ePathLike]
    streaming: NotRequired[bool]
    text_target_field: NotRequired[str]
    image_target_field: NotRequired[str]
    batch_size: NotRequired[int]
    shuffle_buffer_size: NotRequired[int | None]
    shuffle: NotRequired[bool]
    max_samples: NotRequired[int | None]
    seed: NotRequired[int | None]
    pack_tokens: NotRequired[bool]
    tokens_field_name: NotRequired[str]
    pack_seq_length: NotRequired[int | None]
    pack_eos_token_id: NotRequired[int]
    pack_shuffle: NotRequired[bool]
    pack_shuffle_buffer_factor: NotRequired[int]
    pack_tokenize_batch_size: NotRequired[int | None]
    dask_storage_options: NotRequired[dict[str, Any] | None]
    pack_on_the_fly: NotRequired[bool]
    tokenize_callback: NotRequired[tp.Callable[[dict[str, Any]], list[int]] | None]
    prefetch_workers: NotRequired[int]
    prefetch_buffer_size: NotRequired[int]
    cloud_max_retries: NotRequired[int]
    cloud_retry_delay: NotRequired[float]
    cache_remote_files: NotRequired[bool]
    cache_expiry_seconds: NotRequired[int]
    block_mixture: NotRequired[bool]
    mixture_block_size: NotRequired[int]
    stop_strategy: NotRequired[str]
    mixture_weights: NotRequired[dict[str, float] | None]
    reshuffle_on_restart: NotRequired[bool]
    attach_dataset_ids: NotRequired[bool]
    assistant_only: NotRequired[bool | None]
    parquet_access: NotRequired[Literal["stream", "random_access", "rowgroup_shuffle"]]
    group_pool_size: NotRequired[int]
    metadata_cache_dir: NotRequired[str | None]


class DataMixtureCfg(DatasetMixtureCfg, total=False):
    """Extended dataset mixture configuration with tokenization, saving, and sharded-source knobs."""

    tokenization: NotRequired[TokenizationCfg | None]
    save: NotRequired[DatasetSaveCfg | None]
    use_sharded_source: NotRequired[bool]
    use_fast_loader: NotRequired[bool]
    num_workers: NotRequired[int]
    prefetch_size: NotRequired[int]
    enable_caching: NotRequired[bool]
