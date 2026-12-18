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

"""FalconH1: Hybrid Architecture with Attention and State-Space Models."""

from .falcon_h1_configuration import FalconH1Config
from .modeling_falcon_h1 import FalconH1ForCausalLM, FalconH1Model

__all__ = ("FalconH1Config", "FalconH1ForCausalLM", "FalconH1Model")
