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
"""Native in-memory pytree merge helpers for :mod:`easydel.trainers.merge_callback`."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .._preference_base import is_concrete_floating_array
from .merge_config import MergeConfig
from .merge_methods import MergeLeafContext, get_merge_method


def _as_graphstate(state_or_tree: object) -> object:
    """Normalize supported merge inputs (state, wrapper, or raw pytree) to a graphstate."""
    if hasattr(state_or_tree, "graphstate"):
        return state_or_tree.graphstate
    if hasattr(state_or_tree, "model") and hasattr(state_or_tree.model, "graphstate"):
        return state_or_tree.model.graphstate
    return state_or_tree


def merge_pytrees(policy_tree: object, target_tree: object, config: MergeConfig) -> object:
    """Merge matching floating-point array leaves of ``policy_tree`` and ``target_tree``."""
    policy_weight = float(config.policy_model_weight)
    target_weight = float(config.target_model_weight)
    denom = policy_weight + target_weight
    if config.normalize and denom > 0.0:
        policy_weight /= denom
        target_weight /= denom

    policy_leaves, policy_treedef = jax.tree_util.tree_flatten(policy_tree)
    target_leaves, target_treedef = jax.tree_util.tree_flatten(target_tree)
    if policy_treedef != target_treedef:
        raise ValueError("Policy and target pytrees must have the same structure to merge.")

    merged_leaves = list(policy_leaves)
    merge_method = get_merge_method(config.method)
    densities = tuple(float(d) for d in config.target_model_density) or (1.0,)
    for index, (policy_leaf, target_leaf) in enumerate(zip(policy_leaves, target_leaves, strict=True)):
        if not (is_concrete_floating_array(policy_leaf) and is_concrete_floating_array(target_leaf)):
            continue
        policy_arr = policy_leaf if isinstance(policy_leaf, jax.Array) else jnp.asarray(policy_leaf)
        target_arr = target_leaf if isinstance(target_leaf, jax.Array) else jnp.asarray(target_leaf)
        if policy_arr.shape != target_arr.shape:
            continue
        ctx = MergeLeafContext(
            policy_weight,
            target_weight,
            densities[index % len(densities)],
            float(config.t_values),
            int(config.seed),
            index,
        )
        merged_leaves[index] = merge_method(policy_arr, target_arr, ctx)
    return jax.tree_util.tree_unflatten(policy_treedef, merged_leaves)
