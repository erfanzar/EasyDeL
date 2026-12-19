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

"""Top-level eLMConfig TypedDict combining all ELM subsystem sections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NotRequired, Required, TypedDict

from .data import DataMixtureCfg
from .engine import BaseCfg, eSurgeCfg
from .eval import EvalKwargs
from .infra import PlatformCfg, ShardingCfg
from .model import LoaderCfg, ModelCfg
from .quantization import QuantizationCfg

if TYPE_CHECKING:
    from .training import TrainerConfig
else:
    TrainerConfig = dict[str, Any]


class eLMConfig(TypedDict, total=False):
    """Complete ELM (EasyDeL Large Model) configuration structure.

    Combines model identification (plus optional auxiliary ``teacher_model``,
    ``target_model``, ``reference_model``, and per-role ``<role>_{loader,sharding,base_config}``
    overrides), loading, sharding, platform, quantization, base model config,
    data mixture, eSurge inference, trainer, and evaluation sections.
    """

    model: Required[ModelCfg]
    target_model: NotRequired[ModelCfg]
    teacher_model: NotRequired[ModelCfg]
    reference_model: NotRequired[ModelCfg]
    loader: NotRequired[LoaderCfg]
    sharding: NotRequired[ShardingCfg]
    teacher_loader: NotRequired[LoaderCfg]
    teacher_sharding: NotRequired[ShardingCfg]
    target_loader: NotRequired[LoaderCfg]
    target_sharding: NotRequired[ShardingCfg]
    reference_loader: NotRequired[LoaderCfg]
    reference_sharding: NotRequired[ShardingCfg]
    reward_loader: NotRequired[LoaderCfg]
    reward_sharding: NotRequired[ShardingCfg]
    platform: NotRequired[PlatformCfg]
    quantization: NotRequired[QuantizationCfg]
    base_config: NotRequired[BaseCfg]
    teacher_base_config: NotRequired[BaseCfg]
    target_base_config: NotRequired[BaseCfg]
    reference_base_config: NotRequired[BaseCfg]
    reward_base_config: NotRequired[BaseCfg]
    mixture: NotRequired[DataMixtureCfg]
    esurge: NotRequired[eSurgeCfg]
    trainer: NotRequired[TrainerConfig]
    eval: NotRequired[EvalKwargs]
