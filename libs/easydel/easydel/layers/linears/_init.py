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

"""Shared kernel initializers for linear layers."""

from __future__ import annotations

import math

import jax
from jax import numpy as jnp

__all__ = ("rescaled_residual_init",)


def rescaled_residual_init(num_layers: int):
    """Residual-branch output projection initializer (``kaiming_uniform / sqrt(num_layers)``)."""
    scale = 1.0 / math.sqrt(num_layers)

    def init(key, shape, dtype=jnp.float32):
        bound = 1.0 / math.sqrt(shape[0])
        return (jax.random.uniform(key, shape, jnp.float32, -bound, bound) * scale).astype(dtype)

    return init
