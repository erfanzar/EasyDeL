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

"""Frozen PyTree holding per-batch token sampling parameters for eSurge."""

from __future__ import annotations

import jax
from eformer.pytree import auto_pytree


@auto_pytree(frozen=True)
class SamplingMetadata:
    """Consolidated per-batch sampling parameters and static dispatch flags."""

    temperatures: jax.Array
    top_ps: jax.Array
    top_ks: jax.Array
    min_ps: jax.Array
    sampling_seeds: jax.Array | None

    is_all_greedy: bool
    need_min_p_sampling: bool
    do_penalties: bool

    linear_penalty: jax.Array | None
