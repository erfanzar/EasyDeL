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

"""Fundamental type aliases for the ELM configuration system."""

from __future__ import annotations

import typing as tp
from typing import Any

import jax
from jax import numpy as jnp

DTypeLike = str | jnp.dtype | type | tp.Literal["fp8", "bf16", "fp16", "fp32", "mxfp4", "mxfp8", "nvfp8"]

PrecisionLike = (
    str
    | jax.lax.Precision
    | None
    | tp.Literal[
        "HIGH",
        "DEFAULT",
        "HIGHEST",
        "highest",
        "float32",
        "high",
        "bfloat16_3x",
        "tensorfloat32",
        "default",
        "fastest",
    ]
)

PartitionRules = tuple[tuple[str, Any], ...]

DatasetTypeLike = tp.Literal[
    "json",
    "jsonl",
    "parquet",
    "csv",
    "arrow",
    "huggingface",
    "hf",
    "tsv",
    "txt",
    "text",
]

OperationImplName = tp.Literal[
    "flash_attn2",
    "ring",
    "blocksparse",
    "ragged_page_attention_v2",
    "ragged_page_attention_v3",
    "multi_latent_ragged_page_attention_v1",
    "multi_latent_ragged_page_attention_v2",
    "compressed_window_attention",
    "compressed_window_decode",
    "unified_attention",
    "paged_flash_attention",
    "sdpa",
    "cudnn",
    "cuda_flash_attn2",
    "vanilla",
    "autoregressive_decodeattn",
]
