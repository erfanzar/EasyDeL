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
"""Reward normalization and advantage computation utilities for agentic MoshPit."""

from __future__ import annotations

import jax
import numpy as np
from jax import numpy as jnp


def compute_discounted_returns(
    step_rewards: np.ndarray,
    response_mask: np.ndarray,
    gamma: float = 0.95,
) -> np.ndarray:
    """Compute backwards discounted returns at response boundaries (``1 -> 0`` transitions)."""
    rewards = np.asarray(step_rewards, dtype=np.float32)
    mask = np.asarray(response_mask, dtype=bool)
    if rewards.ndim != 1 or mask.ndim != 1:
        raise ValueError("Rewards and response_mask must be one-dimensional.")
    boundaries = mask & ~np.r_[mask[1:], False] if mask.size else mask
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    if len(rewards) == len(mask):
        for t in reversed(range(len(rewards))):
            if boundaries[t]:
                running = rewards[t] + gamma * running
            if mask[t]:
                returns[t] = running
    else:
        if np.count_nonzero(boundaries) != len(rewards):
            raise ValueError("Per-step rewards must match the number of response segments.")
        for t in reversed(range(len(rewards))):
            running = rewards[t] + gamma * running
            returns[t] = running
    return returns


def normalize_rewards_group(rewards: jax.Array, group_size: int) -> jax.Array:
    """Normalize rewards within groups of ``group_size`` (GRPO-style)."""
    grouped = rewards.reshape(-1, group_size)
    mean = jnp.nanmean(grouped, axis=-1, keepdims=True)
    std = jnp.nanstd(grouped, axis=-1, keepdims=True)
    norm = jnp.where(jnp.isclose(std, 0.0), 0.0, (grouped - mean) / (std + 1e-4))
    return jnp.nan_to_num(norm.reshape(-1))


def normalize_rewards_batch(rewards: jax.Array) -> jax.Array:
    """Normalize rewards across the entire batch."""
    mean, std = jnp.nanmean(rewards), jnp.nanstd(rewards)
    return jnp.where(jnp.isclose(std, 0.0), 0.0, jnp.nan_to_num((rewards - mean) / (std + 1e-4)))


def compute_advantages_episode(
    rewards: jax.Array,
    group_size: int,
    scale_rewards: str = "group",
) -> tuple[jax.Array, jax.Array]:
    """Compute episode-level group-relative advantages and per-trajectory std."""
    grouped = rewards.reshape(-1, group_size)
    advantages = rewards - jnp.nanmean(grouped, axis=-1).repeat(group_size, axis=0)
    if scale_rewards == "group":
        std_rewards = jnp.nanstd(grouped, axis=-1).repeat(group_size, axis=0)
        advantages = normalize_rewards_group(rewards, group_size)
    elif scale_rewards in ("batch", "batch_advantage"):
        if scale_rewards == "batch_advantage":
            advantages = advantages - jnp.nanmean(advantages)
        std_rewards = jnp.broadcast_to(
            jnp.nanstd(advantages if scale_rewards == "batch_advantage" else rewards), advantages.shape
        )
        advantages = jnp.where(jnp.isclose(std_rewards, 0.0), 0.0, advantages / (std_rewards + 1e-4))
    elif scale_rewards == "none":
        std_rewards = jnp.ones_like(advantages)
    else:
        raise ValueError(f"Unknown episode reward scaling mode: {scale_rewards!r}.")
    return jnp.nan_to_num(advantages), std_rewards


def _compute_per_step_normalized_returns(
    step_rewards_list: list[np.ndarray],
    group_size: int,
    gamma: float = 0.95,
    scale_rewards: str = "group",
    eps: float = 1e-4,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute discounted returns ``G_t`` per step and normalize each timestep ``t`` separately."""
    if group_size <= 0 or len(step_rewards_list) % group_size != 0:
        raise ValueError("step_rewards_list must form complete trajectory groups.")
    if scale_rewards not in ("group", "batch", "none"):
        raise ValueError(f"Invalid scale_rewards: {scale_rewards!r}. Expected 'group', 'batch', or 'none'.")

    num_groups = len(step_rewards_list) // group_size
    raw_returns: list[np.ndarray] = []
    group_vals: list[dict[int, list[float]]] = [{} for _ in range(num_groups)]
    batch_vals: dict[int, list[float]] = {}

    for row, step_rewards in enumerate(step_rewards_list):
        sr = np.asarray(step_rewards, dtype=np.float32)
        rets = (
            compute_discounted_returns(sr, np.tile([1, 0], len(sr)), gamma) if sr.size else np.zeros(0, dtype=np.float32)
        )
        raw_returns.append(rets)
        g_idx = row // group_size
        for t, val in enumerate(rets):
            fv = float(val)
            group_vals[g_idx].setdefault(t, []).append(fv)
            batch_vals.setdefault(t, []).append(fv)

    batch_std = {
        t: (float(np.nanstd(a)) if a.size and not np.all(np.isnan(a)) else 0.0)
        for t, vals in (batch_vals.items() if scale_rewards == "batch" else ())
        for a in (np.asarray(vals, dtype=np.float64),)
    }
    group_stats: list[dict[int, tuple[float, float]]] = [{} for _ in range(num_groups)]
    for g_idx, step_map in enumerate(group_vals):
        for t, vals in step_map.items():
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size == 0 or np.all(np.isnan(arr)):
                group_stats[g_idx][t] = (0.0, 0.0)
            else:
                group_stats[g_idx][t] = (
                    float(np.nanmean(arr)),
                    float(np.nanstd(arr)) if scale_rewards == "group" else batch_std.get(t, 0.0),
                )

    normalized: list[np.ndarray] = []
    for row, rets in enumerate(raw_returns):
        if rets.size == 0:
            normalized.append(np.zeros(0, dtype=np.float32))
            continue
        g_idx = row // group_size
        norm = np.zeros_like(rets, dtype=np.float32)
        for t, val in enumerate(rets):
            if np.isnan(val):
                continue
            mean, std = group_stats[g_idx][t]
            centered = float(val) - mean
            if scale_rewards == "none":
                norm[t] = np.float32(centered)
            elif np.isfinite(std) and std >= eps:
                norm[t] = np.float32(centered / (std + eps))
        normalized.append(np.nan_to_num(norm))
    return raw_returns, normalized


def compute_advantages_step(
    step_rewards_list: list[np.ndarray],
    group_size: int,
    gamma: float = 0.95,
    response_masks: np.ndarray | None = None,
    turn_ids: np.ndarray | None = None,
    scale_rewards: str = "group",
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute step-level discounted advantages (2D token-aligned if ``response_masks`` given, else 1D mean)."""
    if response_masks is not None:
        return compute_advantages_agentic(
            step_rewards_list, response_masks, group_size, gamma, turn_ids=turn_ids, scale_rewards=scale_rewards, eps=eps
        )
    _, norm = _compute_per_step_normalized_returns(step_rewards_list, group_size, gamma, scale_rewards, eps)
    return np.array([float(np.mean(a)) if a.size else 0.0 for a in norm], dtype=np.float32)


def compute_advantages_agentic(
    step_rewards_list: list[np.ndarray],
    response_masks: np.ndarray,
    group_size: int,
    gamma: float = 0.95,
    turn_ids: np.ndarray | None = None,
    scale_rewards: str = "group",
    eps: float = 1e-4,
) -> np.ndarray:
    """Return per-step group-normalized credit per response turn aligned to ``response_masks``."""
    masks = np.asarray(response_masks, dtype=bool)
    if group_size <= 0 or masks.ndim != 2 or len(masks) != len(step_rewards_list) or len(masks) % group_size:
        raise ValueError("Response masks must form complete trajectory groups.")
    turn_id_arr = np.asarray(turn_ids, dtype=np.int32) if turn_ids is not None else None
    if turn_id_arr is not None and turn_id_arr.shape != masks.shape:
        raise ValueError(f"turn_ids shape {turn_id_arr.shape} must match response_masks shape {masks.shape}.")
    if masks.shape[0] == 0 or masks.shape[1] == 0:
        return np.zeros(masks.shape, dtype=np.float32)

    _, norm_per_traj = _compute_per_step_normalized_returns(step_rewards_list, group_size, gamma, scale_rewards, eps)
    values = np.zeros(masks.shape, dtype=np.float32)
    for row, (step_advs, mask) in enumerate(zip(norm_per_traj, masks, strict=True)):
        if not np.any(mask):
            continue
        if turn_id_arr is not None:
            row_turns = turn_id_arr[row]
            valid = mask & (row_turns >= 0)
            if not np.any(valid):
                continue
            unique_turns = np.unique(row_turns[valid])
            if int(unique_turns.max()) >= len(step_advs):
                raise ValueError("Every response segment needs a step reward.")
            for t in unique_turns:
                t_int = int(t)
                values[row, valid & (row_turns == t_int)] = step_advs[t_int]
        else:
            starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
            ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
            if len(starts) > len(step_advs):
                raise ValueError("Every response segment needs a step reward.")
            for idx, (s, e) in enumerate(zip(starts, ends, strict=True)):
                values[row, s:e] = step_advs[idx]
    return np.nan_to_num(values).astype(np.float32)


def compute_advantages_gigpo(
    episode_rewards: jax.Array,
    step_rewards_list: list[np.ndarray],
    group_size: int,
    episode_weight: float = 1.0,
    step_weight: float = 1.0,
    gamma: float = 0.95,
    scale_rewards: str = "group",
    response_masks: np.ndarray | None = None,
    turn_ids: np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute GiGPO-style weighted combination of episode-level and step-level advantages."""
    ep_adv, std_rewards = compute_advantages_episode(episode_rewards, group_size, scale_rewards)
    step_adv = jnp.array(
        compute_advantages_step(
            step_rewards_list,
            group_size,
            gamma,
            response_masks=response_masks,
            turn_ids=turn_ids,
            scale_rewards=scale_rewards,
        ),
        dtype=ep_adv.dtype,
    )
    if step_adv.ndim == 2:
        combined = jnp.where(
            jnp.asarray(response_masks, dtype=bool), episode_weight * ep_adv[:, None] + step_weight * step_adv, 0.0
        )
    else:
        combined = episode_weight * ep_adv + step_weight * step_adv
    return combined, std_rewards
