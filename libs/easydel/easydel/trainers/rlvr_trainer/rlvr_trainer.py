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
"""Reinforcement Learning with Verifiable Rewards (RLVR) trainer."""

from __future__ import annotations

import typing as tp
from copy import copy

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry

from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..reward_protocol import RewardProtocol
from .reward_verifiers import CodeVerifier, FormatVerifier, LengthPenaltyVerifier, MathVerifier
from .rlvr_config import RLVRConfig

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset

    from easydel.data.core.protocols import ShardedDataSource

RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]


@Registry.register("trainer", "rlvr")
class RLVRTrainer(GRPOTrainer):
    """GRPO trainer that builds a verifiable rule-based reward ensemble from :class:`RLVRConfig`."""

    arguments: RLVRConfig

    def __init__(
        self,
        arguments: RLVRConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: RewardFunc | list[RewardFunc] | None = None,
        external_reward_funcs: RewardFunc | list[RewardFunc] | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        external_reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None = None,
        external_reward_weights: list[float] | None = None,
        data_tokenize_fn: tp.Callable | None = None,
    ):
        if not isinstance(arguments, RLVRConfig):
            raise TypeError(f"arguments must be RLVRConfig, got {type(arguments)}")

        verifiers, weights = self._build_verifiers(arguments)
        external_rewards = self._coerce_reward_func_list(reward_funcs) + self._coerce_reward_func_list(
            external_reward_funcs
        )
        verifier_count = len(verifiers)

        if external_rewards:
            verifiers.extend(external_rewards)
            if external_reward_weights is not None:
                user_w = [float(w) for w in external_reward_weights]
                if len(user_w) != len(external_rewards):
                    raise ValueError(
                        "The number of external reward weights must match the number of external reward functions."
                    )
                if arguments.reward_weights is not None:
                    if verifier_count > 0 and len(arguments.reward_weights) == verifier_count:
                        weights = [float(w) for w in arguments.reward_weights]
                    else:
                        raise ValueError(
                            "Cannot combine `external_reward_weights` with `arguments.reward_weights` unless "
                            "`arguments.reward_weights` has one entry per built-in verifier "
                            f"(expected {verifier_count}, got {len(arguments.reward_weights)})."
                        )
            elif arguments.reward_weights is not None and len(arguments.reward_weights) == len(verifiers):
                weights = [float(w) for w in arguments.reward_weights[:verifier_count]]
                user_w = [float(w) for w in arguments.reward_weights[verifier_count:]]
            else:
                raw_w = (
                    arguments.reward_weights if arguments.reward_weights is not None else [1.0] * len(external_rewards)
                )
                user_w = [float(w) for w in raw_w]
                if len(user_w) != len(external_rewards):
                    raise ValueError(
                        "The number of external reward weights must match the number of external reward functions."
                    )
            weights.extend(user_w)
        else:
            if external_reward_weights is not None and len(external_reward_weights) > 0:
                raise ValueError("`external_reward_weights` was provided without any external reward functions.")
            if arguments.reward_weights is not None:
                if len(arguments.reward_weights) != verifier_count:
                    raise ValueError("The number of reward weights must match the number of configured verifiers.")
                weights = [float(w) for w in arguments.reward_weights]

        if not verifiers:
            raise ValueError(
                "RLVR requires at least one verifier or external reward function. "
                "Set `answer_key`, `format_pattern`, or pass external rewarders."
            )

        merged_procs = self._merge_reward_processing_classes(
            verifier_count=verifier_count,
            external_reward_count=len(external_rewards),
            reward_processing_classes=reward_processing_classes,
            external_reward_processing_classes=external_reward_processing_classes,
        )
        arguments = copy(arguments)
        arguments.reward_weights = weights
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=verifiers,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=merged_procs,
            data_tokenize_fn=data_tokenize_fn,
        )

    @staticmethod
    def _build_verifiers(config: RLVRConfig) -> tuple[list[tp.Callable], list[float]]:
        verifiers: list[tp.Callable] = []
        weights: list[float] = []
        if config.answer_key:
            verifiers.append(MathVerifier(answer_key=config.answer_key))
            weights.append(1.0)
        if config.test_key:
            verifiers.append(CodeVerifier(test_key=config.test_key))
            weights.append(1.0)
        if config.format_pattern and config.format_reward_weight > 0:
            verifiers.append(FormatVerifier(pattern=config.format_pattern))
            weights.append(config.format_reward_weight)
        if config.length_penalty_target is not None and config.length_penalty_weight > 0:
            verifiers.append(
                LengthPenaltyVerifier(
                    target_length=config.length_penalty_target,
                    min_length=config.length_penalty_min_length,
                    max_length=config.length_penalty_max_length,
                )
            )
            weights.append(config.length_penalty_weight)
        return verifiers, weights

    @staticmethod
    def _coerce_reward_func_list(reward_funcs: RewardFunc | list[RewardFunc] | None) -> list[RewardFunc]:
        if reward_funcs is None:
            return []
        return list(reward_funcs) if isinstance(reward_funcs, list) else [reward_funcs]

    @staticmethod
    def _coerce_processing_class_list(
        processing_classes: ProcessingClassType | list[ProcessingClassType] | None,
        *,
        expected_len: int,
        field_name: str,
    ) -> list[ProcessingClassType | None]:
        if expected_len == 0:
            return []
        if processing_classes is None:
            return [None] * expected_len
        if isinstance(processing_classes, list):
            if len(processing_classes) != expected_len:
                raise ValueError(f"`{field_name}` must have length {expected_len}, got {len(processing_classes)}.")
            return list(processing_classes)
        if expected_len == 1:
            return [processing_classes]
        raise ValueError(
            f"`{field_name}` must be a list of length {expected_len} when multiple reward functions are used."
        )

    @classmethod
    def _merge_reward_processing_classes(
        cls,
        *,
        verifier_count: int,
        external_reward_count: int,
        reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None,
        external_reward_processing_classes: ProcessingClassType | list[ProcessingClassType] | None,
    ) -> list[ProcessingClassType | None] | None:
        if external_reward_processing_classes is not None and reward_processing_classes is not None:
            raise ValueError(
                "Pass either `reward_processing_classes` for the full reward list or "
                "`external_reward_processing_classes` for external rewards only, not both."
            )
        total = verifier_count + external_reward_count
        if total == 0:
            return None
        if reward_processing_classes is not None:
            return cls._coerce_processing_class_list(
                reward_processing_classes, expected_len=total, field_name="reward_processing_classes"
            )
        if external_reward_processing_classes is not None:
            return [None] * verifier_count + cls._coerce_processing_class_list(
                external_reward_processing_classes,
                expected_len=external_reward_count,
                field_name="external_reward_processing_classes",
            )
        return None
