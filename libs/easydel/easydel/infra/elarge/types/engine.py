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

"""TypedDict schemas for base model overrides and sectioned eSurge engine configs."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from easydel.inference.esurge.config import (
    eSurgeCacheRuntimeConfig,
    eSurgeContextConfig,
    eSurgeDistributedConfig,
    eSurgeDrafterConfig,
    eSurgeParsingConfig,
    eSurgeRuntimeConfig,
    eSurgeVisionConfig,
    eSurgeWorkerConfig,
)
from easydel.infra.base_config import EasyDeLBaseConfigDict

from .model import OperationConfigsDict


class BaseCfg(TypedDict, total=False):
    """Base model config overrides and ejkernel operation overrides."""

    values: NotRequired[EasyDeLBaseConfigDict | dict[str, Any]]
    operation_configs: NotRequired[OperationConfigsDict | None]


class eSurgeCfg(TypedDict, total=False):
    """Sectioned configuration for :class:`~easydel.inference.esurge.eSurge`."""

    model: NotRequired[dict[str, Any]]
    kv_cache_dtype: NotRequired[Any | None]
    decoding_engine: NotRequired[str | None]
    runtime: NotRequired[eSurgeRuntimeConfig]
    cache: NotRequired[eSurgeCacheRuntimeConfig]
    context: NotRequired[eSurgeContextConfig]
    workers: NotRequired[eSurgeWorkerConfig]
    parsing: NotRequired[eSurgeParsingConfig]
    vision: NotRequired[eSurgeVisionConfig]
    distributed: NotRequired[eSurgeDistributedConfig]
    drafter: NotRequired[eSurgeDrafterConfig]
