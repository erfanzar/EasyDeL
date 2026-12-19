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

"""Multimodal (vision-language) preprocessing, caching, and batching utilities for eSurge."""

from .cache import VisionEncoderCache
from .manager import MultiModalManager
from .types import BatchedMultiModalInputs, MultiModalFeature, PlaceholderRange

__all__ = [
    "BatchedMultiModalInputs",
    "MultiModalFeature",
    "MultiModalManager",
    "PlaceholderRange",
    "VisionEncoderCache",
]
