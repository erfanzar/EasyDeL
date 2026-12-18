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

"""Factory and registry system for EasyDeL modules and configurations."""

from __future__ import annotations

import inspect
import typing as tp
from enum import StrEnum

from eformer.pytree import auto_pytree

from .base_config import EasyDeLBaseConfig

if tp.TYPE_CHECKING:
    from .base_module import EasyDeLBaseModule
else:
    EasyDeLBaseModule = tp.Any

T = tp.TypeVar("T")
_SENTINEL = object()


class ConfigType(StrEnum):
    """Configuration categories registered in the EasyDeL registry."""

    MODULE_CONFIG = "module-config"


class TaskType(StrEnum):
    """Supported model task types in the EasyDeL registry."""

    CAUSAL_LM = "causal-language-model"
    VISION_LM = "vision-language-model"
    DIFFUSION_LM = "diffusion-language-model"
    IMAGE_TEXT_TO_TEXT = "image-text-to-text"
    BASE_MODULE = "base-module"
    BASE_VISION = "vision-module"
    SEQUENCE_TO_SEQUENCE = "sequence-to-sequence"
    SPEECH_SEQUENCE_TO_SEQUENCE = "speech-sequence-to-sequence"
    ZERO_SHOT_IMAGE_CLASSIFICATION = "zero-shot-image-classification"
    SEQUENCE_CLASSIFICATION = "sequence-classification"
    TOKEN_CLASSIFICATION = "token-classification"
    QUESTION_ANSWERING = "question-answering"
    AUDIO_CLASSIFICATION = "audio-classification"
    IMAGE_CLASSIFICATION = "image-classification"
    EMBEDDING = "embedding"
    ANY_TO_ANY = "any-to-any"
    AUTO_BIND = "auto-bind"


TASK_ALIASES: dict[str, TaskType] = {
    "causal_lm": TaskType.CAUSAL_LM,
    "lm": TaskType.CAUSAL_LM,
    "seq2seq": TaskType.SEQUENCE_TO_SEQUENCE,
    "sequence_to_sequence": TaskType.SEQUENCE_TO_SEQUENCE,
    "speech_seq2seq": TaskType.SPEECH_SEQUENCE_TO_SEQUENCE,
    "image_text_to_text": TaskType.IMAGE_TEXT_TO_TEXT,
    "zero_shot_image_classification": TaskType.ZERO_SHOT_IMAGE_CLASSIFICATION,
    "diffusion_lm": TaskType.DIFFUSION_LM,
    "sequence_classification": TaskType.SEQUENCE_CLASSIFICATION,
    "embedding": TaskType.EMBEDDING,
    "base": TaskType.BASE_MODULE,
}
"""Legacy task aliases shared by model loading and eLarge configuration."""


def normalize_task(t: TaskType | str | None) -> TaskType | None:
    """Resolve task enums, legacy aliases, and canonical task strings."""
    if t is None:
        return None
    if isinstance(t, TaskType):
        return t
    key = str(t).strip().lower()
    alias = TASK_ALIASES.get(key.replace("-", "_"))
    if alias is not None:
        return alias
    try:
        return TaskType(key.replace("_", "-"))
    except ValueError:
        return None


@auto_pytree
class ModuleRegistration:
    """Metadata container for a registered EasyDeL module."""

    module: type[EasyDeLBaseModule]
    config: type[EasyDeLBaseConfig]
    embedding_layer_names: list[str] | None = None
    layernorm_names: list[str] | None = None


class Registry:
    """Central registry for EasyDeL configurations and task-specific modules."""

    def __init__(self):
        """Initialize empty configuration and task registries."""
        self._config_registry: dict[ConfigType, dict] = {ConfigType.MODULE_CONFIG: {}}
        self._task_registry: dict[TaskType, dict[str, ModuleRegistration]] = {task_type: {} for task_type in TaskType}

    def register_config(
        self,
        config_type: str,
        config_field: ConfigType = ConfigType.MODULE_CONFIG,
    ) -> tp.Callable[[T], T]:
        """Return a class decorator that registers a configuration class."""

        def wrapper(obj: T) -> T:
            def _str(self):
                _stre = f"{obj.__name__}(\n"
                for key in list(inspect.signature(obj.__init__).parameters.keys()):
                    attrb = getattr(self, key, _SENTINEL)
                    if attrb is not _SENTINEL:
                        if hasattr(attrb, "__str__") and not isinstance(
                            attrb,
                            str | int | float | bool | list | dict | tuple,
                        ):
                            nested_str = str(attrb).replace("\n", "\n  ")
                            _stre += f"  {key}={nested_str},\n"
                        else:
                            _stre += f"  {key}={attrb!r},\n"
                return _stre + ")"

            obj.__str__ = _str
            obj.__repr__ = lambda self: _str(self)
            self._config_registry[config_field][config_type] = obj
            return obj

        return wrapper

    def register_module(
        self,
        task_type: TaskType,
        config: type[EasyDeLBaseConfig],
        model_type: str,
        embedding_layer_names: list[str] | None = None,
        layernorm_names: list[str] | None = None,
    ) -> tp.Callable[[T], T]:
        """Return a class decorator that registers an EasyDeL module for a task."""

        def wrapper(module: T) -> T:
            module._model_task = task_type
            module._model_type = model_type
            self._task_registry[task_type][model_type] = ModuleRegistration(
                module=module,
                config=config,
                embedding_layer_names=embedding_layer_names,
                layernorm_names=layernorm_names,
            )
            return module

        return wrapper

    def get_config(
        self,
        config_type: str,
        config_field: ConfigType = ConfigType.MODULE_CONFIG,
    ) -> type[EasyDeLBaseConfig]:
        """Retrieve a registered configuration class by identifier."""
        return self._config_registry[config_field][config_type]

    def get_module_registration(
        self,
        task_type: TaskType
        | tp.Literal[
            "causal-language-model",
            "sequence-classification",
            "vision-language-model",
            "audio-classification",
            "base-module",
            "sequence-to-sequence",
        ],
        model_type: str,
    ) -> ModuleRegistration:
        """Retrieve the ``ModuleRegistration`` for ``(task_type, model_type)``."""
        task_in = self._task_registry.get(task_type, None)
        if task_in is None:
            raise KeyError(f"task type {task_type} is not defined.")
        type_in = task_in.get(model_type, None)
        if type_in is None:
            raise KeyError(f"model type {model_type} is not defined. (upper task {task_type})")

        return type_in

    @property
    def task_registry(self) -> dict[TaskType, dict[str, ModuleRegistration]]:
        """Read-only view of the task-based module registry."""
        return self._task_registry

    @property
    def config_registry(self) -> dict[ConfigType, dict]:
        """Read-only view of the configuration registry."""
        return self._config_registry


registry = Registry()
register_config = registry.register_config
register_module = registry.register_module
