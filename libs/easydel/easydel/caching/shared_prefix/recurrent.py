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

"""Prefix-shared capture and fork views for gated-delta linear-attention layers."""

from __future__ import annotations

import dataclasses

import jax
from eformer.pytree import auto_pytree
from jax import numpy as jnp

__all__ = (
    "PREFIX_SHARED_RECURRENT_MODEL_TYPES",
    "PrefixRecurrentCaptureView",
    "PrefixRecurrentForkView",
    "is_shared_prefix_recurrent_view",
)

PREFIX_SHARED_RECURRENT_MODEL_TYPES = frozenset({"qwen3_next"})


@auto_pytree
class PrefixRecurrentCaptureView:
    """Records one linear-attention layer's end-of-prompt conv and recurrent state."""

    conv_state: jax.Array | None = None
    recurrent_state: jax.Array | None = None


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class PrefixRecurrentForkView:
    """Starts every completion row from the captured conv/recurrent state of prompt ``r // num_generations``."""

    prefix_conv_state: jax.Array
    prefix_recurrent_state: jax.Array
    num_generations: int = 1

    def tree_flatten(self):
        return (self.prefix_conv_state, self.prefix_recurrent_state), self.num_generations

    @classmethod
    def tree_unflatten(cls, num_generations, children):
        return cls(*children, num_generations=num_generations)

    def _gather(self, state: jax.Array) -> jax.Array:
        rows = jnp.arange(state.shape[0] * self.num_generations, dtype=jnp.int32) // self.num_generations
        return jnp.take(state, rows, axis=0)

    @property
    def conv_state(self) -> jax.Array:
        return self._gather(self.prefix_conv_state)

    @property
    def recurrent_state(self) -> jax.Array:
        return self._gather(self.prefix_recurrent_state)

    def replace(self, **kwargs) -> PrefixRecurrentForkView:
        del kwargs
        return self


def is_shared_prefix_recurrent_view(view: object) -> bool:
    return isinstance(view, (PrefixRecurrentCaptureView, PrefixRecurrentForkView))
