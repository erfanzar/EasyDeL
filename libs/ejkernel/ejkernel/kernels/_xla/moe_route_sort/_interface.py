# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""XLA reference and registry entry (priority 0 fallback) for MoE route sorting."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Int

from ..._registry import Backend, Platform, kernel_registry


@kernel_registry.register("moe_route_sort", Platform.XLA, Backend.ANY)
def moe_route_sort_xla(
    sort_keys: Int[Array, "pairs"], num_experts: int
) -> tuple[Int[Array, "pairs"], Int[Array, "pairs"], Int[Array, "num_experts"]]:
    """Stable route sort, inverse permutation, and expert histogram via JAX/XLA."""
    if sort_keys.ndim != 1 or int(num_experts) <= 0:
        raise ValueError(
            f"moe_route_sort expects 1-D sort_keys and num_experts>0, got {sort_keys.shape}, {num_experts}."
        )
    e, pairs = int(num_experts), int(sort_keys.shape[0])
    if pairs == 0:
        return jnp.empty((0,), jnp.int32), jnp.empty((0,), jnp.int32), jnp.zeros((e,), jnp.int32)
    clamped = jnp.where((sort_keys >= 0) & (sort_keys < e), sort_keys, e).astype(jnp.int32)
    order = jnp.argsort(clamped, stable=True).astype(jnp.int32)
    positions = jnp.zeros((pairs,), jnp.int32).at[order].set(jnp.arange(pairs, dtype=jnp.int32), unique_indices=True)
    return order, positions, jnp.bincount(clamped, length=e + 1)[:e].astype(jnp.int32)


moe_route_sort = moe_route_sort_xla
__all__ = ("moe_route_sort", "moe_route_sort_xla")
