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

"""Generic base modules for task-specific model wrappers."""

from easydel.layers.attention._decoder_base import TransformerDecoderLayer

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
    make_scaled_logit_postprocess,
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
from .decoder_model import BaseDecoderModel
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
    "BaseDecoderModel",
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
    "TransformerDecoderLayer",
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
    "make_scaled_logit_postprocess",
    "make_softcap_logit_postprocess",
    "mrope_position_ids_from_mm_token_types",
    "pixel_unshuffle_grid",
    "resolve_final_logit_softcapping",
    "torch_bicubic_resize",
]
