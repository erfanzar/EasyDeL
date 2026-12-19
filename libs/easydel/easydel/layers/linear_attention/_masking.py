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

"""Masking helpers shared by linear-attention modules."""

from __future__ import annotations

from jaxtyping import Array


def apply_mask_to_padding_states(hidden_states: Array, attention_mask: Array | None) -> Array:
    """Zero out ``hidden_states`` at padding positions where ``attention_mask`` is 0 (no-op for ``seq_len <= 1``)."""
    if (
        attention_mask is not None
        and attention_mask.shape[0] == hidden_states.shape[0]
        and attention_mask.shape[1] == hidden_states.shape[1]
        and attention_mask.shape[1] > 1
    ):
        return (hidden_states * attention_mask[:, :, None]).astype(hidden_states.dtype)
    return hidden_states
