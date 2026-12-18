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

"""Common reward head semantics for training and rollout scoring."""

import jax


def reward_scores(logits: jax.Array) -> jax.Array:
    """Return one scalar reward per row from sequence-classification logits."""
    if logits.ndim == 1:
        return logits
    if logits.shape[-1] == 1:
        return jax.numpy.squeeze(logits, axis=-1)
    if logits.shape[-1] == 2:
        return logits[..., 1] - logits[..., 0]
    raise ValueError(f"Reward trainer expects scalar or binary classifier logits; got shape {logits.shape}.")
