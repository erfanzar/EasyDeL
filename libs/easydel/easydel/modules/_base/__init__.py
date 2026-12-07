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

"""Generic base modules for task-specific model wrappers.

This package provides a modular, type-safe system for creating task-specific
model wrappers (ForCausalLM, ForSequenceClassification, etc.) with minimal
boilerplate and maximum flexibility.

The module implements a hierarchical class structure where:
    - BaseTaskModule: Abstract foundation for all task modules
    - Task-specific modules: Inherit from BaseTaskModule for specific tasks
    - Feature classes: Provide reusable functionality (logit cap, pooling, etc.)
    - Protocol classes: Define structural interfaces for type safety
    - Factory functions: Enable dynamic class generation

Features:
    - Generic typing with Protocol-based interfaces for type safety
    - Automatic model registration with the EasyDeL factory system
    - Modular features (logit cap, tie embeddings, router aux loss, etc.)
    - Factory functions for dynamic class generation
    - Support for various task types: causal LM, classification, QA, VLM, etc.

Module Structure:
    - _base_task_module.py: Core BaseTaskModule abstract class
    - _protocols.py: Protocol definitions for model interfaces
    - _features.py: Reusable feature implementations
    - _vlm_features.py: Vision-Language Model specific features
    - _auto_mapper.py: Factory functions for dynamic class creation
    - causal_lm_module.py: BaseCausalLMModule for language modeling
    - sequence_classification_module.py: BaseSequenceClassificationModule
    - token_classification_module.py: BaseTokenClassificationModule
    - question_answering_module.py: BaseQuestionAnsweringModule
    - conditional_generation_module.py: BaseConditionalGenerationModule
    - image_classification_module.py: BaseImageClassificationModule
    - vision_language_module.py: BaseVisionLanguageModule

Example Usage:

    Explicit Subclassing (Recommended):
        ```python
        from easydel.modules._base import BaseCausalLMModule
        from easydel.modules.arctic import ArcticModel, ArcticConfig

        class ArcticForCausalLM(BaseCausalLMModule[ArcticModel, ArcticConfig]):
            _task_type = TaskType.CAUSAL_LM
            _model_type = "arctic"
            _config_class = ArcticConfig

            def __init__(self, config, dtype=jnp.bfloat16, *, rngs):
                super().__init__(
                    config=config,
                    base_model_class=ArcticModel,
                    base_model_name="model",
                    dtype=dtype,
                    rngs=rngs,
                    router_aux_loss_coef=0.001,
                )
        ```

    Factory Function Approach:
        ```python
        from easydel.modules._base import create_causal_lm_class
        from easydel.modules.arctic import ArcticModel, ArcticConfig

        ArcticForCausalLM = create_causal_lm_class(
            "Arctic",
            ArcticModel,
            ArcticConfig,
            model_type="arctic",
            router_aux_loss_coef=0.001,
        )
        ```

See Also:
    - easydel.infra.factory: Model registration and TaskType definitions
    - easydel.infra.base_module: EasyDeLBaseModule parent class
    - easydel.infra.base_config: EasyDeLBaseConfig for configurations
"""

# Protocol definitions
# Factory functions
from ._auto_mapper import (
    AUTO_MODEL_FACTORY_REGISTRY,
    create_causal_lm_class,
    create_conditional_generation_class,
    create_embedding_class,
    create_image_classification_class,
    create_question_answering_class,
    create_sequence_classification_class,
    create_task_model_class,
    create_token_classification_class,
)

# Base task module
from ._base_task_module import (
    BaseTaskModule,
    apply_logit_softcapping,
    make_softcap_logit_postprocess,
    resolve_final_logit_softcapping,
)

# Feature implementations
from ._features import (
    GradientCheckpointingFeature,
    LogitCapFeature,
    RouterAuxLossFeature,
    SequenceLengthPoolingFeature,
    TieEmbeddingsFeature,
)
from ._protocols import (
    BaseModelProtocol,
    EncoderDecoderProtocol,
    VisionLanguageProtocol,
    VisionModelProtocol,
)

# VLM feature implementations
from ._vlm_features import (
    MultiDimensionalRoPEFeature,
    MultiModalMergeFeature,
    VideoProcessingFeature,
    VisionEncoderFeature,
    flatten_mrope_position_ids_for_text,
    has_concrete_no_tokens,
    mrope_position_ids_from_mm_token_types,
    pixel_unshuffle_grid,
    torch_bicubic_resize,
)

# Task-specific base modules
from .causal_lm_module import BaseCausalLMModule
from .conditional_generation_module import BaseConditionalGenerationModule
from .embedding_module import BaseEmbeddingModule
from .image_classification_module import BaseImageClassificationModule
from .question_answering_module import BaseQuestionAnsweringModule
from .qwen_vl import DeepStackVisualMixin, QwenVLMultimodalMixin
from .sequence_classification_module import BaseSequenceClassificationModule
from .token_classification_module import BaseTokenClassificationModule
from .vision_language_module import BaseVisionLanguageModule

__all__ = [
    "AUTO_MODEL_FACTORY_REGISTRY",
    "BaseCausalLMModule",
    "BaseConditionalGenerationModule",
    "BaseEmbeddingModule",
    "BaseImageClassificationModule",
    "BaseModelProtocol",
    "BaseQuestionAnsweringModule",
    "BaseSequenceClassificationModule",
    "BaseTaskModule",
    "BaseTokenClassificationModule",
    "BaseVisionLanguageModule",
    "DeepStackVisualMixin",
    "EncoderDecoderProtocol",
    "GradientCheckpointingFeature",
    "LogitCapFeature",
    "MultiDimensionalRoPEFeature",
    "MultiModalMergeFeature",
    "QwenVLMultimodalMixin",
    "RouterAuxLossFeature",
    "SequenceLengthPoolingFeature",
    "TieEmbeddingsFeature",
    "VideoProcessingFeature",
    "VisionEncoderFeature",
    "VisionLanguageProtocol",
    "VisionModelProtocol",
    "apply_logit_softcapping",
    "create_causal_lm_class",
    "create_conditional_generation_class",
    "create_embedding_class",
    "create_image_classification_class",
    "create_question_answering_class",
    "create_sequence_classification_class",
    "create_task_model_class",
    "create_token_classification_class",
    "flatten_mrope_position_ids_for_text",
    "has_concrete_no_tokens",
    "make_softcap_logit_postprocess",
    "mrope_position_ids_from_mm_token_types",
    "pixel_unshuffle_grid",
    "resolve_final_logit_softcapping",
    "torch_bicubic_resize",
]
