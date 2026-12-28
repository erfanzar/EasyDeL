# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Pure JAX/XLA reference for MoE route sorting (stable argsort, inverse permutation, and histogram)."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array


def moe_route_sort_xla(
    sort_keys: Array,
    num_experts: int,
) -> tuple[Array, Array, Array]:
    """Compute exact stable route sort, inverse permutation, and per-expert counts.

    Any entry ``< 0`` or ``>= num_experts`` is mapped to the sentinel bucket
    ``num_experts``, sorted stably after all valid experts ``0..num_experts - 1``
    and excluded from ``group_sizes``.

    Args:
        sort_keys: 1-D integer routing keys of shape ``[pairs]``.
        num_experts: Positive number of valid expert buckets ``0..num_experts - 1``.

    Returns:
        Tuple ``(order, positions, group_sizes)`` where:
            - ``order``: ``int32[pairs]`` stable argsort of clamped keys.
            - ``positions``: ``int32[pairs]`` inverse permutation (``order[positions[p]] == p``).
            - ``group_sizes``: ``int32[num_experts]`` counts per valid expert ``0..num_experts - 1``.
    """
    if sort_keys.ndim != 1:
        raise ValueError(f"moe_route_sort expects 1-D sort_keys, got shape {tuple(sort_keys.shape)}.")
    num_experts_int = int(num_experts)
    if num_experts_int <= 0:
        raise ValueError(f"moe_route_sort requires positive num_experts, got {num_experts_int}.")

    pairs = int(sort_keys.shape[0])
    if pairs == 0:
        return (
            jnp.empty((0,), dtype=jnp.int32),
            jnp.empty((0,), dtype=jnp.int32),
            jnp.zeros((num_experts_int,), dtype=jnp.int32),
        )

    valid = (sort_keys >= 0) & (sort_keys < num_experts_int)
    clamped = jnp.where(valid, sort_keys, num_experts_int).astype(jnp.int32)
    order = jnp.argsort(clamped, stable=True).astype(jnp.int32)
    positions = (
        jnp.zeros((pairs,), dtype=jnp.int32).at[order].set(jnp.arange(pairs, dtype=jnp.int32), unique_indices=True)
    )
    group_sizes = jnp.bincount(clamped, length=num_experts_int + 1)[:num_experts_int].astype(jnp.int32)
    return order, positions, group_sizes


__all__ = ("moe_route_sort_xla",)
