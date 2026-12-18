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

"""Dynamic factory helpers for generating task-specific model wrapper classes."""

from typing import Any, TypeVar

from easydel.infra.factory import TaskType

from .causal_lm_module import BaseCausalLMModule
from .conditional_generation_module import BaseConditionalGenerationModule
from .image_classification_module import BaseImageClassificationModule
from .question_answering_module import BaseQuestionAnsweringModule
from .sequence_classification_module import BaseSequenceClassificationModule
from .token_classification_module import BaseTokenClassificationModule

ModelT = TypeVar("ModelT")
ConfigT = TypeVar("ConfigT")


def _build_task_model_class(
    class_name: str,
    task_base_class: type,
    task_type: TaskType | None,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str,
    default_feature_kwargs: dict[str, Any],
) -> type:
    """Build and return a dynamic subclass of ``task_base_class``."""

    def __init__(self, config, dtype=None, param_dtype=None, precision=None, *, rngs, **kwargs):
        import jax.numpy as jnp

        merged_kwargs = {**default_feature_kwargs, **kwargs}
        dtype = dtype or jnp.bfloat16
        param_dtype = param_dtype or jnp.bfloat16
        super(cls, self).__init__(
            config=config,
            base_model_class=base_model_class,
            base_model_name=base_model_name,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            **merged_kwargs,
        )

    cls = type(
        class_name,
        (task_base_class,),
        {
            "__init__": __init__,
            "__module__": base_model_class.__module__,
            "__qualname__": class_name,
            "_task_type": task_type,
            "_model_type": model_type,
            "_config_class": config_class,
        },
    )
    return cls


def create_causal_lm_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type[BaseCausalLMModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForCausalLM`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForCausalLM",
        BaseCausalLMModule,
        TaskType.CAUSAL_LM,
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_sequence_classification_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type[BaseSequenceClassificationModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForSequenceClassification`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForSequenceClassification",
        BaseSequenceClassificationModule,
        TaskType.SEQUENCE_CLASSIFICATION,
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_token_classification_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type[BaseTokenClassificationModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForTokenClassification`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForTokenClassification",
        BaseTokenClassificationModule,
        getattr(TaskType, "TOKEN_CLASSIFICATION", None),
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_question_answering_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type[BaseQuestionAnsweringModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForQuestionAnswering`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForQuestionAnswering",
        BaseQuestionAnsweringModule,
        getattr(TaskType, "QUESTION_ANSWERING", None),
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_conditional_generation_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type[BaseConditionalGenerationModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForConditionalGeneration`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForConditionalGeneration",
        BaseConditionalGenerationModule,
        TaskType.SEQUENCE_TO_SEQUENCE,
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_image_classification_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "vision_model",
    **default_feature_kwargs: Any,
) -> type[BaseImageClassificationModule[ModelT, ConfigT]]:  # type: ignore
    """Dynamically create a ``{model_name}ForImageClassification`` wrapper class."""
    return _build_task_model_class(
        f"{model_name}ForImageClassification",
        BaseImageClassificationModule,
        TaskType.IMAGE_CLASSIFICATION,
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


def create_embedding_class(
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
) -> type:
    """Dynamically create a ``{model_name}ForEmbedding`` wrapper class."""
    from .embedding_module import BaseEmbeddingModule

    return _build_task_model_class(
        f"{model_name}ForEmbedding",
        BaseEmbeddingModule,
        TaskType.EMBEDDING,
        base_model_class,
        config_class,
        model_type,
        base_model_name,
        default_feature_kwargs,
    )


AUTO_MODEL_FACTORY_REGISTRY: dict[TaskType, callable] = {
    TaskType.CAUSAL_LM: create_causal_lm_class,
    TaskType.SEQUENCE_CLASSIFICATION: create_sequence_classification_class,
    TaskType.SEQUENCE_TO_SEQUENCE: create_conditional_generation_class,
    TaskType.IMAGE_CLASSIFICATION: create_image_classification_class,
    TaskType.EMBEDDING: create_embedding_class,
}

for _member_name, _member_factory in (
    ("TOKEN_CLASSIFICATION", create_token_classification_class),
    ("QUESTION_ANSWERING", create_question_answering_class),
):
    _member = getattr(TaskType, _member_name, None)
    if _member is not None:
        AUTO_MODEL_FACTORY_REGISTRY[_member] = _member_factory


def create_task_model_class(
    task_type: TaskType,
    model_name: str,
    base_model_class: type[ModelT],
    config_class: type[ConfigT],
    model_type: str,
    base_model_name: str = "model",
    **default_feature_kwargs: Any,
):
    """Dispatch to the registered task factory for ``task_type``."""
    if task_type not in AUTO_MODEL_FACTORY_REGISTRY:
        raise ValueError(f"Unsupported task type: {task_type}. Supported: {list(AUTO_MODEL_FACTORY_REGISTRY.keys())}")

    factory_fn = AUTO_MODEL_FACTORY_REGISTRY[task_type]
    return factory_fn(
        model_name=model_name,
        base_model_class=base_model_class,
        config_class=config_class,
        model_type=model_type,
        base_model_name=base_model_name,
        **default_feature_kwargs,
    )
