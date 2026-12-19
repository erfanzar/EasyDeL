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

"""Shared fused-divergence dispatch re-exports for offline and generalized distillation."""

from .._distillation_base import fused_kl_vocab_parallel, resolve_kl_direction, topk_xent_entropy

__all__ = (
    "fused_kl_vocab_parallel",
    "resolve_kl_direction",
    "topk_xent_entropy",
)
