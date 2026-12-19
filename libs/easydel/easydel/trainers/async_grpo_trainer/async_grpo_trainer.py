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
"""Async GRPO trainer backed by local eSurge async execution."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax  # noqa: F401 - kept for test monkeypatching compatibility
from eformer.loggings import get_logger

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.utils import Registry

from ..async_rollout_mixin import AsyncRolloutResult as _AsyncRolloutResult  # noqa: F401
from ..group_relative_policy_optimization import GRPOTrainer
from .async_grpo_config import AsyncGRPOConfig

logger = get_logger(__name__)


def environment_reward_placeholder(
    *, prompts: tp.Sequence[tp.Any] | None = None, completions: tp.Sequence[tp.Any] | None = None, **_kwargs: tp.Any
) -> list[float]:
    """Zero-weight ``reward_funcs`` entry for environment-only GRPO runs."""
    return [0.0] * (len(completions) if completions is not None else len(prompts or ()))


environment_reward_placeholder.weight = 0.0


@Registry.register("trainer", "async_grpo")
class AsyncGRPOTrainer(GRPOTrainer):
    """GRPO trainer with ``async_mode=True`` and plug-and-play environment wiring."""

    arguments: AsyncGRPOConfig
    _required_config = AsyncGRPOConfig
    emit_legacy_async_grpo_metrics: tp.ClassVar[bool] = True

    def __init__(
        self,
        arguments: AsyncGRPOConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: object | list[object] | None = None,
        train_dataset: object | None = None,
        eval_dataset: object | dict[str, object] | None = None,
        processing_class: object | None = None,
        reward_processing_classes: object | list[object] | None = None,
        data_tokenize_fn: tp.Callable[..., object] | None = None,
        tools: list[dict | str | tp.Callable[..., object]] | None = None,
        environment_factory: tp.Callable[[], object] | None = None,
        environment: str | tp.Mapping[str, tp.Any] | tp.Any | None = None,
    ) -> None:
        if not isinstance(arguments, AsyncGRPOConfig):
            raise TypeError(f"arguments must be AsyncGRPOConfig, got {type(arguments)}")
        self._owned_env_runtime: tp.Any = None
        env_spec = environment if environment is not None else arguments.environment
        try:
            if env_spec is not None and environment_factory is None:
                if callable(env_spec) and not isinstance(env_spec, type):
                    environment_factory = env_spec
                else:
                    from easydel.environments import AutoEnvironment, KiriRuntime, SandboxPool

                    resolved_rt = None
                    if not (isinstance(env_spec, collections.abc.Mapping) and env_spec.get("runtime") is not None):
                        resolved_rt = (
                            SandboxPool(endpoints=arguments.environment_endpoints, backend=arguments.environment_backend)
                            if arguments.environment_endpoints
                            else KiriRuntime(backend=arguments.environment_backend)
                        )
                        self._owned_env_runtime = resolved_rt
                    environment_factory = AutoEnvironment.as_factory(env_spec, runtime=resolved_rt)

            if reward_funcs is None:
                if environment_factory is None:
                    raise ValueError("AsyncGRPOTrainer requires `reward_funcs` unless `environment` is provided.")
                reward_funcs = environment_reward_placeholder

            super().__init__(
                arguments=arguments,
                model=model,
                reward_funcs=reward_funcs,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                processing_class=processing_class,
                reward_processing_classes=reward_processing_classes,
                data_tokenize_fn=data_tokenize_fn,
                tools=tools,
                environment_factory=environment_factory,
            )
        except BaseException:
            self._close_owned_env_runtime()
            raise

    def _close_owned_env_runtime(self) -> None:
        rt = getattr(self, "_owned_env_runtime", None)
        self._owned_env_runtime = None
        if callable(close_fn := getattr(rt, "close", None)):
            try:
                close_fn()
            except Exception as exc:
                logger.warning("AsyncGRPOTrainer owned env runtime close() failed (%s): %s", type(exc).__name__, exc)

    def _teardown_resources(self) -> None:
        try:
            super()._teardown_resources()
        finally:
            self._close_owned_env_runtime()
