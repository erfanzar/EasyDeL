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

"""Layer-facing entry point of the registered ``indexer_distill_kl`` operation."""

from __future__ import annotations

import typing as tp

import jax
from jaxtyping import Array

__all__ = ("indexer_distillation_loss",)


def indexer_distillation_loss(
    q: Array,
    entries: Array,
    scores: tp.Any,
    *,
    scaling: float,
    window_kv: Array | None = None,
    sinks: Array | None = None,
    token_valid: Array | None = None,
    window: int | None = None,
    precision: jax.lax.PrecisionLike = None,
    block_q: int = 64,
    entry_group: int = 1,
    entry_valid: Array | None = None,
    q_positions: Array | None = None,
    entry_positions: Array | None = None,
    q_segment_ids: Array | None = None,
    entry_segment_ids: Array | None = None,
) -> Array:
    """Indexer warm-up KL ``KL(stop_grad(p) || softmax(scores))``; scalar fp32 mean over queries reaching an entry."""
    from jax import numpy as jnp

    from easydel.operations import resolve_operation

    return resolve_operation("indexer_distill_kl", runtime_dtype=jnp.float32, runtime_softmax_dtype=jnp.float32)(
        q,
        entries,
        scores,
        scaling=scaling,
        window_kv=window_kv,
        sinks=sinks,
        token_valid=token_valid,
        window=window,
        precision=precision,
        block_q=block_q,
        entry_group=entry_group,
        entry_valid=entry_valid,
        q_positions=q_positions,
        entry_positions=entry_positions,
        q_segment_ids=q_segment_ids,
        entry_segment_ids=entry_segment_ids,
    ).loss
