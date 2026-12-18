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

"""ELM type definitions package re-exporting all TypedDicts, aliases, and helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from easydel.infra.factory import TaskType

from . import training as _training
from .aliases import (
    DatasetTypeLike,
    DTypeLike,
    OperationImplName,
    PartitionRules,
    PrecisionLike,
)
from .data import (
    DataMixtureCfg,
    DatasetMixtureCfg,
    DatasetSaveCfg,
    TextDatasetInformCfg,
    TokenizationCfg,
    VisualDatasetInformCfg,
)
from .engine import BaseCfg, eSurgeCfg
from .eval import (
    BenchmarkConfig,
    BenchmarkTask,
    BenchmarkTasks,
    EvalKwargs,
    ResolvedBenchmarkConfig,
)
from .infra import PlatformCfg, ShardingCfg
from .model import LoaderCfg, ModelCfg, OperationConfigsDict
from .quantization import EasyDeLQuantizationCfg, QuantizationCfg
from .root import eLMConfig
from .training import (
    ELARGE_ONLY_TRAINER_KEYS,
    get_trainer_class,
    get_trainer_defaults,
    get_training_arguments_class,
    normalize_trainer_config,
    register_trainer_defaults,
)

if TYPE_CHECKING:
    from .training import (
        BASE_TRAINER_DEFAULTS,
        TRAINER_SPECIFIC_DEFAULTS,
        AgenticMoshPitTrainerCfg,
        AsyncGRPOTrainerCfg,
        BaseTrainerCfg,
        BCOTrainerCfg,
        CompactionRLTrainerCfg,
        CPOTrainerCfg,
        DistillationTrainerCfg,
        DPOTrainerCfg,
        DPPOTrainerCfg,
        EmbeddingTrainerCfg,
        GFPOTrainerCfg,
        GKDTrainerCfg,
        GOLDTrainerCfg,
        GRPOTrainerCfg,
        GRPOWithReplayBufferTrainerCfg,
        GSPOTokenTrainerCfg,
        GSPOTrainerCfg,
        KTOTrainerCfg,
        LossConfig,
        MiniLLMTrainerCfg,
        NashMDTrainerCfg,
        NeMoGymTrainerCfg,
        OnlineActorCriticTrainerCfg,
        OnlineDPOTrainerCfg,
        OnPolicyDistillationTrainerCfg,
        ORPOTrainerCfg,
        PAPOTrainerCfg,
        PPOTrainerCfg,
        PRMTrainerCfg,
        RewardTrainerCfg,
        RLOOTrainerCfg,
        RLVRTrainerCfg,
        SAOTrainerCfg,
        SDFTTrainerCfg,
        SDPOTrainerCfg,
        SeqKDTrainerCfg,
        SFTTrainerCfg,
        SparseDistillationTrainerCfg,
        SpeculativeDecodingTrainerCfg,
        SSDTrainerCfg,
        TPOTrainerCfg,
        TrainerConfig,
        XPOTrainerCfg,
    )

_LAZY_TRAINING_EXPORTS: frozenset[str] = frozenset(name for name in _training._LAZY_EXPORTS if not name.startswith("_"))

__all__ = (
    "BASE_TRAINER_DEFAULTS",
    "ELARGE_ONLY_TRAINER_KEYS",
    "TRAINER_SPECIFIC_DEFAULTS",
    "AgenticMoshPitTrainerCfg",
    "AsyncGRPOTrainerCfg",
    "BCOTrainerCfg",
    "BaseCfg",
    "BaseTrainerCfg",
    "BenchmarkConfig",
    "BenchmarkTask",
    "BenchmarkTasks",
    "CPOTrainerCfg",
    "CompactionRLTrainerCfg",
    "DPOTrainerCfg",
    "DPPOTrainerCfg",
    "DTypeLike",
    "DataMixtureCfg",
    "DatasetMixtureCfg",
    "DatasetSaveCfg",
    "DatasetTypeLike",
    "DistillationTrainerCfg",
    "EasyDeLQuantizationCfg",
    "EmbeddingTrainerCfg",
    "EvalKwargs",
    "GFPOTrainerCfg",
    "GKDTrainerCfg",
    "GOLDTrainerCfg",
    "GRPOTrainerCfg",
    "GRPOWithReplayBufferTrainerCfg",
    "GSPOTokenTrainerCfg",
    "GSPOTrainerCfg",
    "KTOTrainerCfg",
    "LoaderCfg",
    "LossConfig",
    "MiniLLMTrainerCfg",
    "ModelCfg",
    "NashMDTrainerCfg",
    "NeMoGymTrainerCfg",
    "ORPOTrainerCfg",
    "OnPolicyDistillationTrainerCfg",
    "OnlineActorCriticTrainerCfg",
    "OnlineDPOTrainerCfg",
    "OperationConfigsDict",
    "OperationImplName",
    "PAPOTrainerCfg",
    "PPOTrainerCfg",
    "PRMTrainerCfg",
    "PartitionRules",
    "PlatformCfg",
    "PrecisionLike",
    "QuantizationCfg",
    "RLOOTrainerCfg",
    "RLVRTrainerCfg",
    "ResolvedBenchmarkConfig",
    "RewardTrainerCfg",
    "SAOTrainerCfg",
    "SDFTTrainerCfg",
    "SDPOTrainerCfg",
    "SFTTrainerCfg",
    "SSDTrainerCfg",
    "SeqKDTrainerCfg",
    "ShardingCfg",
    "SparseDistillationTrainerCfg",
    "SpeculativeDecodingTrainerCfg",
    "TPOTrainerCfg",
    "TaskType",
    "TextDatasetInformCfg",
    "TokenizationCfg",
    "TrainerConfig",
    "VisualDatasetInformCfg",
    "XPOTrainerCfg",
    "eLMConfig",
    "eSurgeCfg",
    "get_trainer_class",
    "get_trainer_defaults",
    "get_training_arguments_class",
    "normalize_trainer_config",
    "register_trainer_defaults",
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_TRAINING_EXPORTS:
        value = getattr(_training, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
