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

"""Model identification, loading, and operation-override TypedDict schemas."""

from __future__ import annotations

import typing as tp
from typing import Any, Literal, NotRequired, Required, TypedDict

from easydel.infra.factory import TaskType

from .aliases import DTypeLike, PrecisionLike

if tp.TYPE_CHECKING:
    from ejkernel.modules.operations.configs import BaseOperationConfig  # pyright: ignore[reportMissingTypeStubs]


class OperationConfigsDict(TypedDict, total=False):
    """Per-operation ejkernel configuration overrides."""

    flash_attn2: NotRequired[BaseOperationConfig | None]
    ring: NotRequired[BaseOperationConfig | None]
    blocksparse: NotRequired[BaseOperationConfig | None]
    ragged_page_attention_v2: NotRequired[BaseOperationConfig | None]
    ragged_page_attention_v3: NotRequired[BaseOperationConfig | None]
    multi_latent_ragged_page_attention_v1: NotRequired[BaseOperationConfig | None]
    unified_attention: NotRequired[BaseOperationConfig | None]
    paged_flash_attention: NotRequired[BaseOperationConfig | None]
    sdpa: NotRequired[BaseOperationConfig | None]
    vanilla: NotRequired[BaseOperationConfig | None]


class ModelCfg(TypedDict, total=False):
    """Model source, tokenizer, task binding, and extra ``from_pretrained`` kwargs."""

    name_or_path: Required[str]
    tokenizer: NotRequired[str]
    task: NotRequired[
        TaskType
        | str
        | Literal[
            "causal-language-model",
            "vision-language-model",
            "diffusion-language-model",
            "image-text-to-text",
            "base-module",
            "vision-module",
            "sequence-to-sequence",
            "speech-sequence-to-sequence",
            "zero-shot-image-classification",
            "sequence-classification",
            "audio-classification",
            "image-classification",
            "auto-bind",
        ]
    ]
    extra_kwargs: NotRequired[dict[str, Any]]


class LoaderCfg(TypedDict, total=False):
    """Model loading configuration for dtypes, precision, device, and TensorStore I/O."""

    device: NotRequired[Any]
    dtype: NotRequired[DTypeLike]
    param_dtype: NotRequired[DTypeLike]
    precision: NotRequired[PrecisionLike]
    verbose: NotRequired[bool]
    checkpoint_load_chunk_size: NotRequired[int | None]
    checkpoint_load_concurrent_gb: NotRequired[int]
    checkpoint_load_tensorstore_io_concurrency: NotRequired[int | None]
    checkpoint_load_tensorstore_copy_concurrency: NotRequired[int | None]
    checkpoint_load_tensorstore_cache_gb: NotRequired[int | None]
    checkpoint_load_tensorstore_assume_metadata: NotRequired[bool]
    checkpoint_load_tensorstore_metadata_workers: NotRequired[int]
    checkpoint_load_progress: NotRequired[bool | None]
    from_torch: NotRequired[bool | None]
    trust_remote_code: NotRequired[bool]
