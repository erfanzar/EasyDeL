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
"""Composition wrapper trainer enabling multi-turn Agentic RL on any EasyDeL trainer."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import dataclasses
import functools
import inspect
import json
import math
import queue
import re
import threading
import time
import typing as tp

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import numpy as jnp

from easydel.utils import Registry

from .._shared.rollout_consistency import check_replicated_rows, match_array_sharding
from .._shared.sequence_bucketing import resolve_dynamic_sequence_widths
from ..eyvan_tracker import (
    EYVAN_CONFIG_FIELDS,
    EYVAN_MAX_OBS_PREVIEW_CHARS,
    EYVAN_MAX_TEXT_LEN,
    EyvanTracker,
    TrackedEpisode,
    TrackedTurn,
    clip_text,
    compute_icepop_active_ratios,
    extract_step,
    resolve_env_name,
    to_host_numpy,
)
from .agent_flow_config import (
    AgentFlowConfig,
    _normalize_base_trainer_type,
    _reconstruct_base_config,
    _unsupported_base_trainer_classes,
)

logger = get_logger(__name__)


def _is_episode_truncated(ep: AgentFlowEpisode, *, max_comp_width: int | None = None) -> bool:
    """Return ``True`` when an episode was truncated by turn limit, env timeout, or completion width."""
    if any(t.truncated for t in ep.turns):
        return True
    if max_comp_width is not None and len(ep.completion_token_ids) > max_comp_width:
        return True
    return False


def _is_informative_group(
    episodes: tp.Sequence[AgentFlowEpisode],
    *,
    exclude_truncated: bool = False,
    max_comp_width: int | None = None,
) -> tuple[bool, float, int]:
    """Return ``(is_informative, reward_std, valid_count)`` for one prompt group."""
    valid_rewards = [
        float(ep.episode_reward)
        for ep in episodes
        if (not ep.env_error)
        and math.isfinite(float(ep.episode_reward))
        and (not exclude_truncated or not _is_episode_truncated(ep, max_comp_width=max_comp_width))
    ]
    if len(valid_rewards) < 2:
        return False, 0.0, len(valid_rewards)
    std = float(np.std(np.asarray(valid_rewards, dtype=np.float64)))
    return (not math.isclose(std, 0.0, abs_tol=1e-8)), std, len(valid_rewards)


def select_target_episode_groups(
    episodes: tp.Sequence[AgentFlowEpisode],
    *,
    target_num_groups: int,
    group_size: int,
    prefer_informative: bool = True,
    completion_order: tp.Mapping[int, int] | None = None,
    exclude_truncated: bool = False,
    max_comp_width: int | None = None,
) -> tuple[list[AgentFlowEpisode], dict[str, float]]:
    """Select ``target_num_groups`` prompt groups from an oversampled rollout pool.

    Groups are prioritized in three tiers so the returned batch always preserves
    the exact static shape ``target_num_groups * group_size``:

    1. Complete groups with non-zero reward variance (when ``prefer_informative``),
       ordered by earliest completion.
    2. Complete groups with at least one valid episode, ordered by descending
       reward std then valid count then completion order.
    3. Any remaining prompt groups (padding missing slots with ``env_error=True``
       stubs if a group was interrupted).
    """
    by_prompt: dict[int, list[AgentFlowEpisode]] = {}
    for ep in episodes:
        by_prompt.setdefault(int(ep.prompt_index), []).append(ep)

    eff_group_size = max(1, int(group_size))
    oversampled_groups = len(by_prompt)
    if oversampled_groups <= target_num_groups:
        informative_count = sum(
            1
            for grp_eps in by_prompt.values()
            if _is_informative_group(
                grp_eps,
                exclude_truncated=exclude_truncated,
                max_comp_width=max_comp_width,
            )[0]
        )
        return list(episodes), {
            "agent_flow/oversampled_groups": float(oversampled_groups),
            "agent_flow/selected_informative_groups": float(informative_count),
        }

    order_map = completion_order or {}
    scored: list[tuple[int, float, int, int, int]] = []
    for p_idx, grp_eps in by_prompt.items():
        complete = len(grp_eps) >= eff_group_size
        informative, std, valid_n = _is_informative_group(
            grp_eps,
            exclude_truncated=exclude_truncated,
            max_comp_width=max_comp_width,
        )
        rank_ord = int(order_map.get(p_idx, p_idx))
        if complete and prefer_informative and informative:
            tier = 0
            key = (tier, 0.0, 0, rank_ord, p_idx)
        elif complete and valid_n > 0:
            tier = 1
            key = (tier, -std, -valid_n, rank_ord, p_idx)
        else:
            tier = 2
            key = (tier, -std, -valid_n, rank_ord, p_idx)
        scored.append(key)

    scored.sort()
    chosen_prompts = [item[4] for item in scored[:target_num_groups]]

    selected: list[AgentFlowEpisode] = []
    selected_informative = 0
    for new_p_idx, orig_p_idx in enumerate(chosen_prompts):
        grp_eps = sorted(by_prompt[orig_p_idx], key=lambda e: int(e.group_id))[:eff_group_size]
        if _is_informative_group(
            grp_eps,
            exclude_truncated=exclude_truncated,
            max_comp_width=max_comp_width,
        )[0]:
            selected_informative += 1
        template_prompt_ids = list(grp_eps[0].prompt_token_ids) if grp_eps else []
        for g_offset in range(eff_group_size):
            new_gid = new_p_idx * eff_group_size + g_offset
            if g_offset < len(grp_eps):
                ep = grp_eps[g_offset]
                src_p_idx = ep.source_prompt_index if ep.source_prompt_index is not None else orig_p_idx
                selected.append(
                    dataclasses.replace(
                        ep,
                        prompt_index=new_p_idx,
                        group_id=new_gid,
                        source_prompt_index=src_p_idx,
                    )
                )
            else:
                selected.append(
                    AgentFlowEpisode(
                        prompt_index=new_p_idx,
                        group_id=new_gid,
                        prompt_token_ids=list(template_prompt_ids),
                        completion_token_ids=[],
                        action_mask=[],
                        step_rewards=[0.0],
                        episode_reward=0.0,
                        turns=(),
                        logprobs=[],
                        env_error=True,
                        source_prompt_index=orig_p_idx,
                    )
                )

    return selected, {
        "agent_flow/oversampled_groups": float(oversampled_groups),
        "agent_flow/selected_informative_groups": float(selected_informative),
    }


def _reconstruct_turns_from_tito(
    *,
    prompt_ids: tp.Sequence[int],
    comp_ids: tp.Sequence[int],
    comp_amask: tp.Sequence[int],
    comp_lps: tp.Sequence[float] | None,
    final_reward: float,
    decode_ids: tp.Callable[[tp.Sequence[int]], str],
    truncated: bool = False,
) -> tuple[AgentFlowTurn, ...]:
    """Reconstruct multi-turn :class:`AgentFlowTurn` records from a TITO token/action-mask trajectory.

    In harness TITO mode, assistant generations correspond to contiguous spans where ``action_mask == 1``
    and tool/environment observations correspond to the intervening spans where ``action_mask == 0``.
    Reconstructing turns preserves exact token/mask/logprob alignment while enabling rich multi-turn
    transcripts, episode turn lengths, and per-turn rollout telemetry.
    """
    n = min(len(comp_ids), len(comp_amask))
    if n <= 0:
        return ()

    segments: list[tuple[list[int], list[float] | None, list[int]]] = []
    i = 0
    while i < n:
        if not comp_amask[i]:
            i += 1
            continue
        act_start = i
        while i < n and comp_amask[i]:
            i += 1
        act_end = i
        obs_start = i
        while i < n and not comp_amask[i]:
            i += 1
        obs_end = i
        act_ids = [int(t) for t in comp_ids[act_start:act_end]]
        obs_ids = [int(t) for t in comp_ids[obs_start:obs_end]]
        turn_lps = [float(x) for x in comp_lps[act_start:act_end]] if comp_lps is not None else None
        segments.append((act_ids, turn_lps, obs_ids))

    if not segments:
        return ()

    initial_prompt_text = decode_ids(prompt_ids) if prompt_ids else ""
    last_idx = len(segments) - 1
    turns: list[AgentFlowTurn] = []
    for turn_idx, (act_ids, turn_lps, obs_ids) in enumerate(segments):
        is_last = turn_idx == last_idx
        turns.append(
            AgentFlowTurn(
                turn_index=turn_idx,
                prompt_text=initial_prompt_text if turn_idx == 0 else "",
                action_text=decode_ids(act_ids),
                action_token_ids=act_ids,
                observation_text=decode_ids(obs_ids) if obs_ids else "",
                observation_token_ids=obs_ids,
                reward=float(final_reward) if is_last else 0.0,
                terminated=bool(is_last and not truncated),
                truncated=bool(is_last and truncated),
                logprobs=turn_lps,
            )
        )
    return tuple(turns)


def _format_agent_flow_transcript(
    ep: AgentFlowEpisode,
    *,
    decode_ids: tp.Callable[[tp.Sequence[int]], str] | None = None,
    max_obs_chars: int = EYVAN_MAX_OBS_PREVIEW_CHARS,
    max_total_chars: int = EYVAN_MAX_TEXT_LEN,
) -> str:
    """Format a multi-turn :class:`AgentFlowEpisode` as a compact completion transcript."""
    if not ep.turns:
        if ep.completion_token_ids and callable(decode_ids):
            reconstructed = _reconstruct_turns_from_tito(
                prompt_ids=ep.prompt_token_ids,
                comp_ids=ep.completion_token_ids,
                comp_amask=ep.action_mask
                if len(ep.action_mask) == len(ep.completion_token_ids)
                else [1] * len(ep.completion_token_ids),
                comp_lps=ep.logprobs,
                final_reward=ep.episode_reward,
                decode_ids=decode_ids,
            )
            if reconstructed:
                parts_fb: list[str] = []
                for turn in reconstructed:
                    segment = f"[Turn {turn.turn_index} | r={float(turn.reward):.4g}]\nAction: {turn.action_text}"
                    if turn.observation_text:
                        obs = turn.observation_text
                        if len(obs) > max_obs_chars:
                            obs = obs[: max_obs_chars - 3] + "..."
                        segment += f"\nObservation: {obs}"
                    parts_fb.append(segment)
                return clip_text("\n\n".join(parts_fb), limit=max_total_chars)
            decoded = decode_ids(ep.completion_token_ids)
            if decoded:
                return clip_text(decoded, limit=max_total_chars)
        if ep.env_error:
            reason = getattr(ep, "error_reason", None)
            if reason == "turn_timeout":
                return "[turn_timeout: aborted before first turn finished]"
            if reason == "straggler_cutoff":
                return "[straggler_cutoff: aborted before first turn finished]"
            if reason:
                return f"[env_error: {reason}]"
            return "[env_error: no turns]"
        return "[empty episode]"
    parts: list[str] = []
    for turn in ep.turns:
        segment = f"[Turn {turn.turn_index} | r={float(turn.reward):.4g}]\nAction: {turn.action_text}"
        if turn.observation_text:
            obs = turn.observation_text
            if len(obs) > max_obs_chars:
                obs = obs[: max_obs_chars - 3] + "..."
            segment += f"\nObservation: {obs}"
        parts.append(segment)
    return clip_text("\n\n".join(parts), limit=max_total_chars)


def _serialize_episodes(episodes: list[AgentFlowEpisode]) -> bytes:
    """Serialize episodes to UTF-8 JSON bytes (preserving NaN/Inf) for multi-host broadcast."""
    payload = [
        {
            "prompt_index": ep.prompt_index,
            "group_id": ep.group_id,
            "prompt_token_ids": ep.prompt_token_ids,
            "completion_token_ids": ep.completion_token_ids,
            "action_mask": ep.action_mask,
            "step_rewards": ep.step_rewards,
            "episode_reward": ep.episode_reward,
            "turns": [
                {
                    "turn_index": t.turn_index,
                    "prompt_text": t.prompt_text,
                    "action_text": t.action_text,
                    "action_token_ids": t.action_token_ids,
                    "observation_text": t.observation_text,
                    "observation_token_ids": t.observation_token_ids,
                    "reward": t.reward,
                    "terminated": t.terminated,
                    "truncated": t.truncated,
                    "logprobs": t.logprobs,
                }
                for t in ep.turns
            ],
            "logprobs": ep.logprobs,
            "env_error": ep.env_error,
            "error_reason": ep.error_reason,
            "prompt_clipped": ep.prompt_clipped,
            **(
                {"source_prompt_index": int(ep.source_prompt_index)}
                if ep.source_prompt_index is not None
                else {}
            ),
            "prior_segments": [
                {
                    "prompt_token_ids": seg.prompt_token_ids,
                    "completion_token_ids": seg.completion_token_ids,
                    "action_mask": seg.action_mask,
                    "logprobs": seg.logprobs,
                    "prompt_clipped": seg.prompt_clipped,
                    "segment_index": seg.segment_index,
                }
                for seg in ep.prior_segments
            ],
        }
        for ep in episodes
    ]
    return json.dumps(payload, allow_nan=True).encode("utf-8")


def _deserialize_episodes(raw: bytes) -> list[AgentFlowEpisode]:
    """Deserialize UTF-8 JSON bytes produced by :func:`_serialize_episodes`."""
    data = json.loads(raw.decode("utf-8"))
    episodes: list[AgentFlowEpisode] = []
    for item in data:
        turns = tuple(
            AgentFlowTurn(
                turn_index=int(t["turn_index"]),
                prompt_text=str(t["prompt_text"]),
                action_text=str(t["action_text"]),
                action_token_ids=[int(x) for x in t["action_token_ids"]],
                observation_text=str(t["observation_text"]),
                observation_token_ids=[int(x) for x in t["observation_token_ids"]],
                reward=float(t["reward"]),
                terminated=bool(t["terminated"]),
                truncated=bool(t["truncated"]),
                logprobs=None if t["logprobs"] is None else [float(x) for x in t["logprobs"]],
            )
            for t in item["turns"]
        )
        prior_segments = tuple(
            AgentFlowCompactedSegment(
                prompt_token_ids=[int(x) for x in seg["prompt_token_ids"]],
                completion_token_ids=[int(x) for x in seg["completion_token_ids"]],
                action_mask=[int(x) for x in seg["action_mask"]],
                logprobs=None if seg.get("logprobs") is None else [float(x) for x in seg["logprobs"]],
                prompt_clipped=bool(seg.get("prompt_clipped", False)),
                segment_index=int(seg.get("segment_index", seg_idx)),
            )
            for seg_idx, seg in enumerate(item.get("prior_segments") or ())
        )
        episodes.append(
            AgentFlowEpisode(
                prompt_index=int(item["prompt_index"]),
                group_id=int(item["group_id"]),
                prompt_token_ids=[int(x) for x in item["prompt_token_ids"]],
                completion_token_ids=[int(x) for x in item["completion_token_ids"]],
                action_mask=[int(x) for x in item["action_mask"]],
                step_rewards=[float(x) for x in item["step_rewards"]],
                episode_reward=float(item["episode_reward"]),
                turns=turns,
                logprobs=None if item["logprobs"] is None else [float(x) for x in item["logprobs"]],
                env_error=bool(item["env_error"]),
                error_reason=(str(item["error_reason"]) if item.get("error_reason") else None),
                prompt_clipped=bool(item.get("prompt_clipped", False)),
                prior_segments=prior_segments,
                source_prompt_index=(
                    int(item["source_prompt_index"]) if item.get("source_prompt_index") is not None else None
                ),
            )
        )
    return episodes


@dataclasses.dataclass(frozen=True)
class AgentFlowCompactedSegment:
    """Earlier TITO trajectory segment sealed before harness context compaction."""

    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    action_mask: list[int]
    logprobs: list[float] | None = None
    prompt_clipped: bool = False
    segment_index: int = 0


@dataclasses.dataclass(frozen=True)
class AgentFlowTurn:
    """Single assistant-environment interaction turn inside a multi-turn episode."""

    turn_index: int
    prompt_text: str
    action_text: str
    action_token_ids: list[int]
    observation_text: str
    observation_token_ids: list[int]
    reward: float
    terminated: bool
    truncated: bool
    logprobs: list[float] | None = None


@dataclasses.dataclass(frozen=True)
class AgentFlowEpisode:
    """Completed multi-turn trajectory with exact token-level action masking."""

    prompt_index: int
    group_id: int
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    action_mask: list[int]
    step_rewards: list[float]
    episode_reward: float
    turns: tuple[AgentFlowTurn, ...]
    logprobs: list[float] | None = None
    env_error: bool = False
    error_reason: str | None = None
    prompt_clipped: bool = False
    prior_segments: tuple[AgentFlowCompactedSegment, ...] = ()
    source_prompt_index: int | None = None


TurnGenerateFn = tp.Callable[[tp.Any, list[int], str, int], tuple[list[int], str, list[float] | None]]
ContextManagerFn = tp.Callable[[list[AgentFlowTurn], str, AgentFlowConfig], str]
EpisodeRunnerFn = tp.Callable[
    [
        tp.Any,
        tp.Callable[[list[int], str, int], tuple[list[int], str, list[float] | None]],
        dict[str, tp.Any],
        AgentFlowConfig,
    ],
    AgentFlowEpisode,
]


_TEMPLATE_PROBE = "\u2063agent-flow-template-probe\u2063"


def agent_flow_supplied_reward(**_kwargs: tp.Any) -> list[float]:
    """Placeholder ``reward_funcs`` entry for GRPO-family trainers built inside :class:`AgentFlowTrainer`.

    GRPO-family trainers require at least one reward function at construction.
    Under ``AgentFlowTrainer`` the wrapper replaces the inner trainer's
    ``_preprocess_batch_input`` and supplies episode rewards and advantages
    itself, so the inner reward path never runs. This function only satisfies
    the constructor contract and raises if it is ever invoked.

    Raises:
        RuntimeError: Always; reaching it means rewards were requested from
            the inner trainer instead of the AgentFlow episode loop.
    """
    raise RuntimeError(
        "agent_flow_supplied_reward was called: AgentFlowTrainer supplies episode rewards itself, so the inner "
        "trainer's reward path must not run. Pass real `reward_funcs` if the inner trainer scores completions."
    )


def _is_message_list(value: tp.Any) -> bool:
    """Whether ``value`` is a non-empty conversational message list (``{"role", "content"}`` mappings)."""
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(isinstance(m, collections.abc.Mapping) and "role" in m and "content" in m for m in value)
    )


def _default_context_manager(
    initial_prompt: str,
    history: list[AgentFlowTurn],
    config: AgentFlowConfig,
) -> str:
    """Format multi-turn context when non-append windowing is requested."""
    if not history:
        return initial_prompt
    if config.context_mode == "sliding_window":
        window = config.sliding_window_turns or max(1, len(history))
        kept = history[-window:]
    elif config.context_mode == "reset_with_summary":
        kept = history[-1:]
    else:
        kept = history

    parts = [initial_prompt]
    for turn in kept:
        parts.append(turn.action_text)
        if turn.observation_text:
            parts.append(turn.observation_text)
    return "".join(parts)


def _aggregate_episode_reward(step_rewards: list[float], *, reward_mode: str, gamma: float) -> float:
    """Aggregate per-turn step rewards into a scalar episode return."""
    if not step_rewards:
        return 0.0
    if reward_mode == "terminal":
        return float(step_rewards[-1])
    if reward_mode == "discounted_sum":
        total = 0.0
        discount = 1.0
        for r in step_rewards:
            total += discount * float(r)
            discount *= float(gamma)
        return float(total)
    return float(sum(step_rewards))


@dataclasses.dataclass(frozen=True)
class PreferencePairSelection:
    """Per-group outcome of turning grouped episodes into one DPO preference pair.

    Attributes:
        pairs: One entry per group: ``(chosen_index, rejected_index)`` into the flat episode list,
            or ``None`` when the group yields no pair.
        skipped_ties: Groups whose valid episodes all share the same reward.
        skipped_insufficient: Groups with fewer than two valid (finite-reward, non-``env_error``) episodes.
    """

    pairs: tuple[tuple[int, int] | None, ...]
    skipped_ties: int
    skipped_insufficient: int

    @property
    def num_pairs(self) -> int:
        """Number of groups that produced a preference pair."""
        return sum(1 for pair in self.pairs if pair is not None)


def select_group_preference_pairs(
    rewards: tp.Sequence[float],
    valid: tp.Sequence[bool | float],
    group_size: int,
) -> PreferencePairSelection:
    """Pick the highest- and lowest-reward valid episode of every group as a chosen/rejected pair.

    Episodes are laid out group-major (``group_size`` consecutive episodes per prompt). Within a
    group only valid episodes with a finite reward are candidates. The chosen episode is the first
    one reaching the maximum reward and the rejected episode the first one reaching the minimum.
    A group is skipped when it has fewer than two candidates, or when every candidate has the same
    reward (no preference signal).

    Args:
        rewards: Episode rewards, length ``num_groups * group_size``.
        valid: Truthy for episodes that may enter a pair (e.g. not ``env_error``), same length.
        group_size: Episodes per group; must be positive.

    Returns:
        A :class:`PreferencePairSelection` with one entry per group.

    Raises:
        ValueError: If ``group_size`` is not positive or the lengths are inconsistent.
    """
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError(f"`group_size` must be positive; got {group_size}.")
    rewards_list = [float(r) for r in rewards]
    valid_list = [bool(v) for v in valid]
    if len(rewards_list) != len(valid_list):
        raise ValueError(f"`rewards` ({len(rewards_list)}) and `valid` ({len(valid_list)}) lengths differ.")
    if len(rewards_list) % group_size != 0:
        raise ValueError(f"{len(rewards_list)} episodes do not split into groups of {group_size}.")

    pairs: list[tuple[int, int] | None] = []
    skipped_ties = 0
    skipped_insufficient = 0
    for start in range(0, len(rewards_list), group_size):
        candidates = [
            idx for idx in range(start, start + group_size) if valid_list[idx] and np.isfinite(rewards_list[idx])
        ]
        if len(candidates) < 2:
            pairs.append(None)
            skipped_insufficient += 1
            continue
        chosen = max(candidates, key=lambda idx: (rewards_list[idx], -idx))
        rejected = min(candidates, key=lambda idx: (rewards_list[idx], idx))
        if rewards_list[chosen] == rewards_list[rejected]:
            pairs.append(None)
            skipped_ties += 1
            continue
        pairs.append((chosen, rejected))
    return PreferencePairSelection(
        pairs=tuple(pairs),
        skipped_ties=skipped_ties,
        skipped_insufficient=skipped_insufficient,
    )


def _pad_right_2d(
    rows: list[list[int]] | list[list[float]],
    *,
    width: int,
    pad_value: int | float,
    dtype: tp.Any,
) -> np.ndarray:
    """Truncate and right-pad sequences to fixed ``width``."""
    out = np.full((len(rows), max(1, width)), pad_value, dtype=dtype)
    for idx, seq in enumerate(rows):
        clipped = seq[:width]
        if clipped:
            out[idx, : len(clipped)] = clipped
    return out


def _pad_left_2d(
    rows: list[list[int]],
    *,
    width: int,
    pad_value: int,
    dtype: tp.Any = np.int32,
) -> tuple[np.ndarray, np.ndarray]:
    """Truncate (from the left) and left-pad prompt sequences and masks to fixed ``width``."""
    w = max(1, width)
    ids = np.full((len(rows), w), pad_value, dtype=dtype)
    mask = np.zeros((len(rows), w), dtype=dtype)
    for idx, seq in enumerate(rows):
        clipped = seq[-w:] if len(seq) > w else seq
        if clipped:
            start = w - len(clipped)
            ids[idx, start:] = clipped
            mask[idx, start:] = 1
    return ids, mask


@Registry.register("trainer", "agent_flow")
class AgentFlowTrainer:
    """Wrap any EasyDeL trainer to run multi-turn agentic RL without rewriting algorithms.

    In default ``context_mode="append"``, ``AgentFlowTrainer`` maintains a single
    token-in-token-out (TITO) token sequence per episode: each turn generates
    directly from the running token list, appends the exact generated action
    token IDs (``action_mask=1``) and wrapped observation token IDs
    (``action_mask=0``), and trains on that exact same token sequence so
    ``old_per_token_logps`` remain aligned. Note: ``"sliding_window"`` and
    ``"reset_with_summary"`` truncate older context during generation while
    still emitting the full trajectory sequence.
    """

    def __init__(
        self,
        arguments: AgentFlowConfig | None = None,
        *,
        trainer: tp.Any = None,
        environment: tp.Any = None,
        environment_factory: tp.Any = None,
        generate_turn_fn: TurnGenerateFn | None = None,
        episode_runner: EpisodeRunnerFn | None = None,
        context_manager: ContextManagerFn | None = None,
        difficulty_tracker: tp.Any = None,
        model: tp.Any = None,
        model_state: tp.Any = None,
        train_dataset: tp.Any = None,
        eval_dataset: tp.Any = None,
        processing_class: tp.Any = None,
        reward_funcs: tp.Any = None,
        **trainer_kwargs: tp.Any,
    ) -> None:
        self.arguments = arguments or AgentFlowConfig()
        self._generate_turn_fn = generate_turn_fn
        self._episode_runner = episode_runner
        self._context_manager = context_manager
        self._rollout_lock = threading.RLock()
        self._rollout_call_count = 0
        self._owned_env_runtime: tp.Any = None
        self._env_spec = environment_factory or environment or self.arguments.environment
        self._prime_hub_source = self._resolve_prime_hub_source(
            self._env_spec,
            getattr(self.arguments, "prime_hub_envs", None),
        )
        if self._prime_hub_source is not None:
            if self._env_spec is None:
                self._env_spec = self._prime_hub_source
            if train_dataset is None:
                train_dataset = self._prime_hub_source
        self._difficulty_tracker = difficulty_tracker
        if self._difficulty_tracker is None:
            for candidate in (self._prime_hub_source, train_dataset):
                found = getattr(candidate, "_difficulty", None)
                if found is not None and callable(getattr(found, "record", None)):
                    self._difficulty_tracker = found
                    break
        resolved_env_fallback = resolve_env_name(self.arguments.environment, fallback="agent_flow")
        self._eyvan_env_name = resolve_env_name(self._env_spec, fallback=resolved_env_fallback)
        self._eyvan_tag_env_name = resolve_env_name(self._env_spec, fallback="") or (
            resolved_env_fallback if resolved_env_fallback != "agent_flow" else None
        )

        if trainer is not None:
            if isinstance(trainer, _unsupported_base_trainer_classes()):
                raise ValueError(
                    f"{type(trainer).__name__} is not supported as an inner trainer for AgentFlowTrainer "
                    "(its custom training step or constructor is incompatible with AgentFlow batch adaptation)."
                )
            self.trainer = trainer
            inferred = self._infer_trainer_type(trainer)
            if inferred is not None:
                self.arguments.base_trainer_type = _normalize_base_trainer_type(inferred)
                if self.arguments.base_config is None and hasattr(trainer, "arguments"):
                    self.arguments.base_config = trainer.arguments
            inner_args = getattr(trainer, "arguments", None)
            inner_model = getattr(trainer, "_model", None) or getattr(
                getattr(trainer, "model_state", None), "model", None
            )
            if inner_args is not None:
                self._sync_eyvan_config_and_context(
                    self.arguments,
                    inner_args,
                    model=inner_model or model or model_state,
                    env_name=self._eyvan_tag_env_name,
                )
        else:
            self.trainer = self._build_inner_trainer(
                self.arguments,
                model=model,
                model_state=model_state,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                processing_class=processing_class,
                reward_funcs=reward_funcs,
                **trainer_kwargs,
            )

        if hasattr(self.trainer, "arguments") and hasattr(self.trainer.arguments, "async_mode"):
            if bool(self.arguments.async_mode):
                if not bool(getattr(self.trainer, "supports_async_rollout", False)):
                    raise ValueError(
                        f"{type(self.trainer).__name__} does not support `async_mode=True`. "
                        "`async_mode=True` is only supported on rollout-capable trainers."
                    )
                self.trainer.arguments.async_mode = True
                if hasattr(self.trainer.arguments, "esurge_async_scheduling"):
                    self.trainer.arguments.esurge_async_scheduling = True
                if hasattr(self.trainer.arguments, "esurge_overlap_execution"):
                    self.trainer.arguments.esurge_overlap_execution = True
            else:
                self.arguments.async_mode = bool(self.trainer.arguments.async_mode)

        self.arguments.validate_inner_config(getattr(self.trainer, "arguments", None))
        self._env_factory = self._resolve_env_factory(self._env_spec)
        try:
            self._env_accepted_keys = self._resolve_accepted_env_keys(self._env_spec)
            self._logged_episode_error = False
            self._orig_preprocess_batch_input = self.trainer._preprocess_batch_input
            self.trainer._preprocess_batch_input = self._wrapped_preprocess_batch_input
            self._install_oversample_batch_hook()
            orig_teardown = getattr(self.trainer, "_teardown_resources", None)
            if callable(orig_teardown):

                def _wrapped_teardown(*args: tp.Any, **kwargs: tp.Any) -> None:
                    try:
                        orig_teardown(*args, **kwargs)
                    finally:
                        self._close_owned_env_runtime()

                self.trainer._teardown_resources = _wrapped_teardown
        except BaseException:
            self._close_owned_env_runtime()
            raise

    def _install_oversample_batch_hook(self) -> None:
        """Wrap inner ``_get_next_batch`` to pull oversampled prompt groups in multi-host lockstep."""
        oversample = float(getattr(self.arguments, "dynamic_sampling_oversample_factor", 1.0) or 1.0)
        if oversample <= 1.0:
            return
        orig_get_next = getattr(self.trainer, "_get_next_batch", None)
        if not callable(orig_get_next):
            return

        from ..base_trainer import BaseTrainer

        def _oversampled_get_next_batch(data_iter: tp.Any, dataloader: tp.Any):
            train_loader = getattr(self.trainer, "dataloader_train", None)
            is_train_loader = train_loader is not None and dataloader is train_loader
            cycle_pos = int(getattr(self.trainer, "_grpo_fetch_cycle_pos", 0) or 0)
            is_fresh_cycle = is_train_loader and cycle_pos == 0

            base_batch, data_iter = orig_get_next(data_iter, dataloader)
            if not is_fresh_cycle:
                return base_batch, data_iter

            base_tasks = self._extract_tasks(base_batch)
            target_groups = len(base_tasks)
            desired_groups = max(target_groups, math.ceil(target_groups * oversample))
            extra_needed = desired_groups - target_groups
            if extra_needed <= 0:
                return base_batch, data_iter

            extra_tasks: list[dict[str, tp.Any]] = []
            max_pulls = max(1, extra_needed * 2)
            for _ in range(max_pulls):
                if len(extra_tasks) >= extra_needed:
                    break
                try:
                    raw_chunk, data_iter = BaseTrainer._get_next_batch(self.trainer, data_iter, dataloader)
                except StopIteration:
                    break
                chunk_tasks = self._extract_tasks(raw_chunk)
                if not chunk_tasks:
                    break
                extra_tasks.extend(chunk_tasks)

            if not extra_tasks:
                return base_batch, data_iter

            combined_tasks = [*base_tasks, *extra_tasks[:extra_needed]]
            return {
                "tasks": combined_tasks,
                "_agent_flow_target_num_groups": target_groups,
            }, data_iter

        self._orig_get_next_batch = orig_get_next
        self.trainer._get_next_batch = _oversampled_get_next_batch

    @staticmethod
    def _resolve_prime_hub_source(spec: tp.Any, prime_hub_envs: tp.Any = None) -> tp.Any:
        """Resolve a :class:`PrimeHubEnvironments` source when Prime Hub slugs or specs are configured."""
        from easydel.environments.prime_hub import (
            PrimeHubEnvironments,
            PrimeHubEnvSpec,
            is_prime_hub_spec,
            parse_prime_hub_shorthand,
        )

        if isinstance(spec, PrimeHubEnvironments):
            return spec
        if isinstance(spec, PrimeHubEnvSpec):
            return PrimeHubEnvironments([spec])
        if isinstance(spec, str) and parse_prime_hub_shorthand(spec) is not None:
            return PrimeHubEnvironments.from_config(spec)
        if isinstance(spec, collections.abc.Mapping) and is_prime_hub_spec(spec):
            if "envs" in spec or "prime_hub_envs" in spec:
                return PrimeHubEnvironments.from_config(spec)
            if isinstance(spec.get("prime_env"), (str, PrimeHubEnvSpec)):
                return PrimeHubEnvironments([spec["prime_env"]])
        attached = getattr(spec, "prime_hub_source", None)
        if isinstance(attached, PrimeHubEnvironments):
            return attached
        if prime_hub_envs is not None:
            return PrimeHubEnvironments.from_config(prime_hub_envs)
        return None

    def _is_harness_rollout_mode(self) -> bool:
        """Deterministically detect TITO-gateway rollout mode identically on all hosts without instantiating envs."""
        from easydel.environments.harnesses import HarnessEnvironment
        from easydel.environments.prime_hub import PrimeHubEnvironments, PrimeHubEnvSpec, PrimeVerifiersEnvironment

        if getattr(self, "_prime_hub_source", None) is not None and bool(
            getattr(self._prime_hub_source, "uses_tito_gateway", False)
        ):
            return True

        for spec in (self._env_spec, getattr(self.arguments, "environment", None)):
            if spec is None:
                continue
            if isinstance(spec, PrimeHubEnvironments):
                if spec.uses_tito_gateway:
                    return True
                continue
            if isinstance(spec, PrimeHubEnvSpec):
                if spec.rollout_mode in {"auto", "gateway"}:
                    return True
                continue
            if bool(getattr(spec, "uses_tito_gateway", False)):
                return True
            if isinstance(spec, str):
                norm_s = spec.strip().lower()
                if norm_s in {"harness", "cli_harness", "prime_hub", "prime_verifiers", "verifiers"}:
                    return True
                if norm_s.startswith(("prime_hub:", "prime-hub:", "prime:", "verifiers:")):
                    return True
            if isinstance(spec, type) and issubclass(spec, (HarnessEnvironment, PrimeVerifiersEnvironment)):
                return True
            if isinstance(spec, collections.abc.Mapping):
                name = str(spec.get("name") or spec.get("type") or "").strip().lower()
                if name in {"harness", "cli_harness"}:
                    return True
                if name in {"prime_hub", "prime_verifiers", "verifiers"}:
                    mode = str(spec.get("rollout_mode") or spec.get("prime_rollout_mode") or "auto").strip().lower()
                    if mode in {"auto", "gateway"}:
                        return True
            env_name = getattr(spec, "environment_name", None)
            if isinstance(env_name, str):
                norm_name = env_name.strip().lower()
                if norm_name in {"harness", "cli_harness"} or norm_name.startswith(("harness:", "cli_harness:")):
                    return True
                if (
                    norm_name in {"prime_hub", "prime_verifiers", "verifiers"} or norm_name.startswith("prime_hub")
                ) and bool(getattr(spec, "uses_tito_gateway", True)):
                    return True
            if isinstance(spec, functools.partial):
                if (
                    spec.args
                    and isinstance(spec.args[0], str)
                    and spec.args[0].strip().lower() in {"harness", "cli_harness", "prime_hub", "prime_verifiers"}
                ):
                    return True
        return False

    def _can_use_continuous_esurge(self, state: tp.Any) -> bool:
        """Return True when non-blocking concurrent eSurge continuous batching is supported.

        Delegates directly to :meth:`BaseTrainer.can_use_continuous_rollout` so every
        environment (TITO-gateway harness, Prime Hub, direct-step ``python_tir``/``code_judge``/
        ``terminal``, or heterogeneous mixtures) shares the same continuous-batching policy.
        """
        if not bool(getattr(self.arguments, "continuous_batching", True)):
            return False
        if self._generate_turn_fn is not None or self._episode_runner is not None:
            return False
        can_cb = getattr(self.trainer, "can_use_continuous_rollout", None)
        if callable(can_cb):
            return bool(can_cb(state, extra_args=self.arguments))
        from ..base_trainer import BaseTrainer

        return bool(BaseTrainer.can_use_continuous_rollout(self.trainer, state, extra_args=self.arguments))

    @staticmethod
    def _resolve_accepted_env_keys(spec: tp.Any) -> frozenset[str] | None:
        """Return accepted constructor parameter names if the target env has no ``**kwargs``."""
        target_cls: type | None = None
        if isinstance(spec, str):
            target_cls = Registry.get("environment", spec)
        elif isinstance(spec, collections.abc.Mapping):
            name = spec.get("name") or spec.get("type")
            if isinstance(name, str) and name:
                target_cls = Registry.get("environment", name)
        elif isinstance(spec, type):
            target_cls = spec
        if target_cls is None:
            return None
        try:
            sig = inspect.signature(target_cls.__init__)
        except (TypeError, ValueError):
            return None
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return None
        return frozenset(name for name in sig.parameters if name != "self")

    @staticmethod
    def _infer_trainer_type(trainer: tp.Any) -> str | None:
        """Infer the registered trainer type name from an existing trainer instance."""
        trainer_cls = type(trainer)
        for name in Registry.list_implementations("trainer"):
            if Registry.get("trainer", name) is trainer_cls:
                return name
        return None

    @staticmethod
    def _ensure_online_dpo_lengths(
        cfg_cls: type,
        init_kwargs: dict[str, tp.Any],
        *,
        explicit_keys: collections.abc.Collection[str] = (),
    ) -> dict[str, tp.Any]:
        """Prevent ``OnlineDPOConfig`` defaults (64/512) from silently clobbering completion/total lengths."""
        params = inspect.signature(cfg_cls).parameters
        updated = dict(init_kwargs)
        if "max_new_tokens" in params and "max_new_tokens" not in updated and "max_new_tokens" not in explicit_keys:
            comp_len = updated.get("max_completion_length")
            if comp_len is not None:
                updated["max_new_tokens"] = int(comp_len)
        if "max_length" in params and "max_length" not in updated and "max_length" not in explicit_keys:
            default_ml = params["max_length"].default
            if isinstance(default_ml, int):
                eff_prompt = updated.get("max_prompt_length")
                if eff_prompt is None and "max_prompt_length" in params:
                    default_p = params["max_prompt_length"].default
                    if isinstance(default_p, int):
                        eff_prompt = default_p
                eff_comp = updated.get("max_new_tokens")
                if eff_comp is None:
                    eff_comp = updated.get("max_completion_length")
                if eff_comp is None and "max_new_tokens" in params:
                    default_c = params["max_new_tokens"].default
                    if isinstance(default_c, int):
                        eff_comp = default_c
                if eff_prompt is not None and eff_comp is not None:
                    needed = int(eff_prompt) + int(eff_comp)
                    if needed > default_ml:
                        updated["max_length"] = needed
        return updated

    @property
    def tracker(self) -> EyvanTracker:
        """Return the unified :class:`EyvanTracker` shared with the wrapped inner trainer."""
        inner = getattr(self, "trainer", None)
        inner_tracker = getattr(inner, "tracker", None) if inner is not None else None
        if isinstance(inner_tracker, EyvanTracker):
            return inner_tracker
        inner_args = getattr(inner, "arguments", None) if inner is not None else None
        return EyvanTracker.for_arguments(inner_args if inner_args is not None else self.arguments)

    @property
    def _eyvan_total_turns(self) -> int:
        return self.tracker.total_turns

    @_eyvan_total_turns.setter
    def _eyvan_total_turns(self, value: int) -> None:
        self.tracker.total_turns = int(value)

    @property
    def _eyvan_total_action_tokens(self) -> int:
        return self.tracker.total_action_tokens

    @_eyvan_total_action_tokens.setter
    def _eyvan_total_action_tokens(self, value: int) -> None:
        self.tracker.total_action_tokens = int(value)

    @staticmethod
    def _sync_eyvan_config_and_context(
        outer_cfg: tp.Any,
        inner_cfg: tp.Any,
        *,
        model: tp.Any = None,
        env_name: str | None = None,
    ) -> None:
        """Bind AgentFlow Eyvan context onto both configs and synchronize any auto-generated run name."""
        EyvanTracker.sync_wrapper_context(
            outer_cfg,
            inner_cfg,
            model=model,
            env_name=env_name,
            extra_trainer_tags=("agentflow",),
            trainer_slug="agentflow",
        )

    def _build_inner_trainer(
        self,
        cfg: AgentFlowConfig,
        *,
        model: tp.Any,
        model_state: tp.Any,
        train_dataset: tp.Any,
        eval_dataset: tp.Any,
        processing_class: tp.Any,
        reward_funcs: tp.Any,
        **trainer_kwargs: tp.Any,
    ) -> tp.Any:
        base_type = _normalize_base_trainer_type(cfg.base_trainer_type)
        trainer_cls = Registry.get_or_raise("trainer", base_type)
        if isinstance(trainer_cls, type) and issubclass(trainer_cls, _unsupported_base_trainer_classes()):
            raise ValueError(
                f"`base_trainer_type` {base_type!r} ({trainer_cls.__name__}) is not supported by AgentFlowTrainer."
            )
        base_cfg = cfg.base_config
        if base_cfg is None:
            cfg_cls = Registry.get_or_raise("trainer-arguments", base_type)
            sig = inspect.signature(cfg_cls)
            candidate_kwargs: dict[str, tp.Any] = {
                "model_name": cfg.model_name,
                "learning_rate": cfg.learning_rate,
                "max_training_steps": cfg.max_training_steps,
                "save_directory": cfg.save_directory,
                "async_mode": cfg.async_mode,
                "max_prompt_length": cfg.max_prompt_length,
                "max_completion_length": cfg.max_completion_length,
                "total_batch_size": cfg.total_batch_size,
                "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                "num_generations": cfg.num_generations,
                "gamma": cfg.gamma,
                "esurge_distributed_coordination": cfg.esurge_distributed_coordination,
                "esurge_distributed_control_port": cfg.esurge_distributed_control_port,
                "esurge_distributed_auth_token": cfg.esurge_distributed_auth_token,
                "continuous_batching": cfg.continuous_batching,
                "turn_timeout_seconds": cfg.turn_timeout_seconds,
                "straggler_cutoff_ratio": cfg.straggler_cutoff_ratio,
                "straggler_grace_seconds": cfg.straggler_grace_seconds,
                "esurge_sharding_axis_dims": cfg.esurge_sharding_axis_dims,
                "esurge_sharding_dcn_axis_dims": cfg.esurge_sharding_dcn_axis_dims,
                "esurge_data_parallelism_axis": cfg.esurge_data_parallelism_axis,
                "esurge_recurrent_prefix_snapshots": cfg.esurge_recurrent_prefix_snapshots,
                "esurge_decode_prefix_snapshots": cfg.esurge_decode_prefix_snapshots,
                "esurge_snapshot_aware_routing": cfg.esurge_snapshot_aware_routing,
                "esurge_dp_admission_hold": cfg.esurge_dp_admission_hold,
                "dynamic_sequence_buckets": cfg.dynamic_sequence_buckets,
                "sequence_length_buckets": cfg.sequence_length_buckets,
            }
            for eyvan_key in EYVAN_CONFIG_FIELDS:
                val = getattr(cfg, eyvan_key, None)
                if val is not None:
                    candidate_kwargs[eyvan_key] = list(val) if isinstance(val, list) else val
            init_kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters and v is not None}
            init_kwargs = self._ensure_online_dpo_lengths(cfg_cls, init_kwargs)
            base_cfg = cfg_cls(**init_kwargs)
        elif isinstance(base_cfg, collections.abc.Mapping):
            cfg_cls = Registry.get_or_raise("trainer-arguments", base_type)
            cfg_params = inspect.signature(cfg_cls).parameters
            raw_dict = dict(base_cfg)
            if "model_name" not in base_cfg and "model_name" in cfg_params and cfg.model_name is not None:
                raw_dict["model_name"] = cfg.model_name
            if bool(cfg.async_mode) and raw_dict.get("async_mode") is None:
                if "async_mode" in cfg_params:
                    raw_dict["async_mode"] = True
            for dist_key in (
                "esurge_distributed_coordination",
                "esurge_distributed_control_port",
                "esurge_distributed_auth_token",
                "continuous_batching",
                "turn_timeout_seconds",
                "straggler_cutoff_ratio",
                "straggler_grace_seconds",
                "esurge_sharding_axis_dims",
                "esurge_sharding_dcn_axis_dims",
                "esurge_data_parallelism_axis",
                "esurge_recurrent_prefix_snapshots",
                "esurge_decode_prefix_snapshots",
                "esurge_snapshot_aware_routing",
                "esurge_dp_admission_hold",
                "dynamic_sequence_buckets",
                "sequence_length_buckets",
            ):
                if dist_key not in base_cfg and dist_key in cfg_params:
                    val = getattr(cfg, dist_key, None)
                    if val is not None:
                        raw_dict[dist_key] = val
            for eyvan_key in EYVAN_CONFIG_FIELDS:
                if eyvan_key not in base_cfg and eyvan_key in cfg_params:
                    val = getattr(cfg, eyvan_key, None)
                    if val is not None:
                        raw_dict[eyvan_key] = list(val) if isinstance(val, list) else val
            raw_dict = self._ensure_online_dpo_lengths(
                cfg_cls,
                raw_dict,
                explicit_keys=base_cfg.keys(),
            )
            base_cfg = _reconstruct_base_config(cfg_cls, raw_dict)
        else:
            if bool(getattr(cfg, "dynamic_sequence_buckets", False)) and not bool(
                getattr(base_cfg, "dynamic_sequence_buckets", False)
            ):
                if hasattr(base_cfg, "dynamic_sequence_buckets"):
                    base_cfg.dynamic_sequence_buckets = True
            if (
                getattr(cfg, "sequence_length_buckets", None) is not None
                and getattr(base_cfg, "sequence_length_buckets", None) is None
                and hasattr(base_cfg, "sequence_length_buckets")
            ):
                base_cfg.sequence_length_buckets = cfg.sequence_length_buckets

        self._sync_eyvan_config_and_context(
            cfg,
            base_cfg,
            model=model or model_state,
            env_name=getattr(self, "_eyvan_tag_env_name", None),
        )

        ctor_params: collections.abc.Mapping[str, inspect.Parameter] = {}
        accepts_var_kw = False
        try:
            ctor_params = inspect.signature(trainer_cls.__init__).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ctor_params.values())
        except (TypeError, ValueError):
            accepts_var_kw = True

        ctor_kwargs: dict[str, tp.Any] = {
            "arguments": base_cfg,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "processing_class": processing_class,
            **trainer_kwargs,
        }
        uses_student_model = "student_model" in ctor_params and "model" not in ctor_params
        if model is not None:
            if uses_student_model:
                ctor_kwargs.setdefault("student_model", model)
            else:
                ctor_kwargs["model"] = model
        if model_state is not None:
            if "model_state" in ctor_params or accepts_var_kw:
                ctor_kwargs["model_state"] = model_state
            elif uses_student_model:
                ctor_kwargs.setdefault("student_model", model_state)
            else:
                ctor_kwargs.setdefault("model", model_state)
        if reward_funcs is None:
            from easydel.trainers.group_relative_policy_optimization import GRPOTrainer
            from easydel.trainers.online_dpo_trainer import OnlineDPOTrainer
            from easydel.trainers.proximal_policy_optimization_trainer import PPOTrainer

            accepts_reward_funcs = "reward_funcs" in ctor_params or accepts_var_kw
            if (
                accepts_reward_funcs
                and isinstance(trainer_cls, type)
                and issubclass(trainer_cls, (GRPOTrainer, PPOTrainer, OnlineDPOTrainer))
            ):
                # Environment-only setup: GRPO-family, PPO/VAPO, and OnlineDPO constructors require a reward,
                # but the wrapper supplies episode rewards (and pairs), so pass a placeholder that is never called.
                reward_funcs = agent_flow_supplied_reward
        if reward_funcs is not None:
            ctor_kwargs["reward_funcs"] = reward_funcs
        return trainer_cls(**ctor_kwargs)

    def _close_owned_env_runtime(self) -> None:
        """Close and clear any environment runtime (``SandboxPool``/``KiriRuntime``) owned by this wrapper."""
        runtime = getattr(self, "_owned_env_runtime", None)
        self._owned_env_runtime = None
        if runtime is None:
            return
        close_fn = getattr(runtime, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.warning("AgentFlow owned env runtime close() failed (%s): %s", type(exc).__name__, exc)

    def _create_owned_env_runtime(self) -> tp.Any:
        """Instantiate and record an environment runtime according to ``self.arguments``."""
        from easydel.environments import KiriRuntime, SandboxPool

        endpoints = self.arguments.environment_endpoints
        if endpoints:
            runtime: tp.Any = SandboxPool(endpoints, backend=self.arguments.environment_backend)
        else:
            runtime = KiriRuntime(backend=self.arguments.environment_backend)
        self._owned_env_runtime = runtime
        return runtime

    def _resolve_env_factory(self, spec: tp.Any) -> tp.Callable[..., tp.Any]:
        if spec is None:
            raise ValueError(
                "AgentFlowTrainer requires `environment`, `environment_factory`, `arguments.environment`, "
                "or `arguments.prime_hub_envs`."
            )
        from easydel.environments.prime_hub import PrimeHubEnvironments, is_prime_hub_spec

        if isinstance(spec, PrimeHubEnvironments):
            return spec.as_factory()
        if getattr(self, "_prime_hub_source", None) is not None and is_prime_hub_spec(spec):
            return self._prime_hub_source.as_factory()
        if callable(spec) and not isinstance(spec, str):
            return spec
        if isinstance(spec, str):
            from easydel.environments import AutoEnvironment, make_environment_factory

            if is_prime_hub_spec(spec):
                return AutoEnvironment.as_factory(spec)
            runtime = self._create_owned_env_runtime()
            try:
                return make_environment_factory(spec, runtime=runtime)
            except BaseException:
                self._close_owned_env_runtime()
                raise
        if isinstance(spec, collections.abc.Mapping):
            from easydel.environments import AutoEnvironment, make_environment_factory

            if is_prime_hub_spec(spec):
                return AutoEnvironment.as_factory(spec)
            merged = dict(spec)
            created_runtime = False
            if merged.get("runtime") is None:
                merged["runtime"] = self._create_owned_env_runtime()
                created_runtime = True
            try:
                return make_environment_factory(merged)
            except BaseException:
                if created_runtime:
                    self._close_owned_env_runtime()
                raise
        return lambda **_kw: spec

    def _gather_array(self, arr: tp.Any) -> jax.Array:
        """Route an array through ``self.trainer._all_gather`` when a mesh or custom gather override is present."""
        all_gather = getattr(self.trainer, "_all_gather", None)
        if callable(all_gather):
            is_custom_override = "_all_gather" in getattr(self.trainer, "__dict__", {})
            has_mesh = getattr(getattr(self.trainer, "model", None), "mesh", None) is not None
            if is_custom_override or has_mesh:
                return all_gather(arr)
        return jnp.asarray(arr)

    def _gather_batch(self, batch: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """Gather every array/NumPy leaf of ``batch`` onto the inner trainer's replicated sharding."""
        return {
            key: self._gather_array(value) if isinstance(value, (jax.Array, np.ndarray)) else value
            for key, value in batch.items()
        }

    def _resolve_eos_token_ids(self) -> list[int]:
        """Collect all EOS token IDs safely from the inner trainer and its tokenizer/processor."""
        eos_ids: list[int] = []

        def _extend(raw: tp.Any) -> None:
            if raw is None:
                return
            if isinstance(raw, (list, tuple, set)):
                for item in raw:
                    if item is not None:
                        eos_ids.append(int(item))
            elif isinstance(raw, np.ndarray):
                for item in raw.reshape(-1).tolist():
                    if item is not None:
                        eos_ids.append(int(item))
            else:
                eos_ids.append(int(raw))

        try:
            _extend(getattr(self.trainer, "_eos_token_id", None))
        except Exception:
            pass
        if not eos_ids:
            proc = getattr(self.trainer, "processing_class", None)
            if proc is not None:
                tok = getattr(proc, "tokenizer", None)
                for obj in (tok, proc):
                    if obj is not None:
                        _extend(getattr(obj, "eos_token_id", None))
                        if eos_ids:
                            break
        return list(dict.fromkeys(eos_ids))

    def _resolve_pad_token_id(self) -> int:
        """Resolve an integer pad token ID safely from the inner trainer and its tokenizer/processor."""
        try:
            pad_id = getattr(self.trainer, "_pad_token_id", None)
            if pad_id is not None:
                return int(pad_id)
        except Exception:
            pass
        proc = getattr(self.trainer, "processing_class", None)
        if proc is not None:
            tok = getattr(proc, "tokenizer", None)
            for obj in (tok, proc):
                if obj is not None:
                    val = getattr(obj, "pad_token_id", None)
                    if val is not None:
                        return int(val)
        eos_ids = self._resolve_eos_token_ids()
        if eos_ids:
            return eos_ids[0]
        return 0

    def _resolve_special_token_str(self, attr: str) -> str:
        """Resolve a special token string (e.g. ``eos_token`` or ``bos_token``) through processor/tokenizer."""
        proc = getattr(self.trainer, "processing_class", None)
        if proc is None:
            return ""
        tok = getattr(proc, "tokenizer", None)
        for obj in (proc, tok):
            if obj is not None:
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val:
                    return val
        return ""

    def _resolve_chat_template_kwargs(self) -> dict[str, tp.Any]:
        """Resolve optional ``chat_template_kwargs`` from inner or outer trainer arguments."""
        inner_args = getattr(self.trainer, "arguments", None)
        raw = getattr(inner_args, "chat_template_kwargs", None)
        if not raw:
            raw = getattr(self.arguments, "chat_template_kwargs", None)
        return dict(raw) if isinstance(raw, collections.abc.Mapping) else {}

    def _apply_chat_template(
        self,
        apply_fn: tp.Callable[..., tp.Any],
        messages: list[dict[str, tp.Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        tools: list[dict[str, tp.Any]] | None = None,
    ) -> tp.Any:
        kwargs: dict[str, tp.Any] = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        }
        if tools is not None:
            kwargs["tools"] = tools
        ct_kwargs = self._resolve_chat_template_kwargs()
        if ct_kwargs:
            kwargs.update(ct_kwargs)
        try:
            return apply_fn(messages, **kwargs)
        except TypeError:
            # Custom / stub tokenizers may not accept extra chat_template_kwargs or tools.
            return apply_fn(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    def _generation_prompt_suffix(self) -> str | None:
        """Return the text the chat template emits after a user message's content (with generation prompt).

        Used to recognise prompts that were already templated upstream (e.g. decoded from a tokenized
        GRPO batch), so the template is not applied twice. ``None`` when no template is available.
        """
        if "_cached_generation_suffix" in self.__dict__:
            return self.__dict__["_cached_generation_suffix"]
        suffix: str | None = None
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = str(
                    self._apply_chat_template(
                        apply_fn,
                        [{"role": "user", "content": _TEMPLATE_PROBE}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                pos = rendered.find(_TEMPLATE_PROBE)
                if pos >= 0:
                    tail = rendered[pos + len(_TEMPLATE_PROBE) :].rstrip()
                    suffix = tail or None
            except Exception:
                suffix = None
        self.__dict__["_cached_generation_suffix"] = suffix
        return suffix

    def _is_chat_templated(self, prompt: str) -> bool:
        """Whether ``prompt`` already ends with the chat template's generation-prompt markup."""
        suffix = self._generation_prompt_suffix()
        return bool(suffix) and prompt.rstrip().endswith(suffix)

    def _format_initial_prompt(self, prompt: str) -> str:
        if self.arguments.skip_apply_chat_template:
            return prompt
        if self._is_chat_templated(prompt):
            # Prompt recovered from a tokenized batch is already templated; templating again would nest it.
            return prompt
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                formatted = self._apply_chat_template(
                    apply_fn,
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return str(formatted)
            except Exception:
                return prompt
        return prompt

    def _format_initial_messages(self, messages: list[dict[str, str]]) -> str:
        """Render a conversational prompt with the chat template (generation prompt appended).

        Falls back to newline-joined message contents when templating is skipped or unavailable.
        """
        plain = "\n".join(m["content"] for m in messages)
        if self.arguments.skip_apply_chat_template:
            return plain
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                return str(
                    self._apply_chat_template(apply_fn, list(messages), tokenize=False, add_generation_prompt=True)
                )
            except Exception:
                return plain
        return plain

    def _render_observation_delta(
        self,
        raw_obs: str,
        *,
        history: list[dict[str, str]],
        ends_with_eos: bool,
    ) -> str | None:
        """Render an observation as the chat-template delta appended to the running conversation.

        Computes ``render(history + [obs as user], add_generation_prompt=True)`` minus ``render(history)``
        as a string-prefix difference, so template-level preambles (default system blocks, BOS) are never
        re-emitted mid-trajectory. ``history`` ends with the assistant turn that was just generated; the
        template's closing markup for that turn (everything rendered after the action text) is prepended
        to the delta, minus the EOS token when the generated action already ended with it.

        Args:
            raw_obs: Observation text from the environment.
            history: Conversation so far as ``{"role", "content"}`` messages, ending with the assistant turn.
            ends_with_eos: Whether the generated action token ids ended with the tokenizer EOS id.

        Returns:
            The text to append after the action tokens, or ``None`` when the template cannot be rendered
            or the prefix check fails (callers then fall back to standalone rendering).
        """
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if not callable(apply_fn) or not history or history[-1].get("role") != "assistant":
            return None
        try:
            base = str(self._apply_chat_template(apply_fn, list(history), tokenize=False, add_generation_prompt=False))
            full = str(
                self._apply_chat_template(
                    apply_fn,
                    [*history, {"role": "user", "content": raw_obs}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            return None
        if not full.startswith(base):
            return None
        delta = full[len(base) :]
        eos = self._resolve_special_token_str("eos_token")
        # Locate the assistant turn's closing markup with a probe so short action texts that also occur
        # inside template markup cannot be mistaken for the action.
        closing: str | None = None
        try:
            probed = str(
                self._apply_chat_template(
                    apply_fn,
                    [*history[:-1], {"role": "assistant", "content": _TEMPLATE_PROBE}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            pos = probed.find(_TEMPLATE_PROBE)
            if pos >= 0:
                closing = probed[pos + len(_TEMPLATE_PROBE) :]
        except Exception:
            closing = None
        if closing is not None:
            if ends_with_eos and eos and closing.startswith(eos):
                closing = closing[len(eos) :]
        else:
            # The template rewrote the action (e.g. stripped reasoning); only close the turn with EOS.
            closing = "" if ends_with_eos else eos
        return f"{closing}{delta}"

    def _format_observation_turn(
        self,
        raw_obs: str,
        *,
        ends_with_eos: bool,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if self.arguments.skip_apply_chat_template:
            return f"\n[Observation]: {raw_obs}\n"
        if history is not None:
            delta = self._render_observation_delta(raw_obs, history=history, ends_with_eos=ends_with_eos)
            if delta is not None:
                return delta
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = str(
                    self._apply_chat_template(
                        apply_fn,
                        [{"role": "user", "content": raw_obs}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                bos = self._resolve_special_token_str("bos_token")
                if bos and rendered.startswith(bos):
                    rendered = rendered[len(bos) :]
                eos = self._resolve_special_token_str("eos_token")
                prefix = "\n" if ends_with_eos else f"{eos}\n"
                return f"{prefix}{rendered}"
            except Exception:
                pass
        return f"\n[Observation]: {raw_obs}\n"

    def _encode_text(self, text: str) -> list[int]:
        tok = getattr(self.trainer, "processing_class", None)
        if tok is None:
            return [ord(ch) for ch in text]
        encoded = tok(text, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, collections.abc.Mapping) else encoded
        if ids and isinstance(ids[0], list):
            return [int(x) for x in ids[0]]
        return [int(x) for x in ids]

    def _decode_ids(self, ids: list[int]) -> str:
        tok = getattr(self.trainer, "processing_class", None)
        if tok is None:
            return "".join(chr(max(32, min(126, int(i)))) for i in ids)
        return str(tok.decode(ids, skip_special_tokens=True))

    def _resolve_turn_max_new_tokens(self, prompt_len: int) -> int | None:
        """Compute per-turn ``max_new_tokens`` clamped to the trainer's static generation length bound."""
        requested = self.arguments.per_turn_max_tokens
        inner_args = getattr(self.trainer, "arguments", None)
        if requested is None:
            requested = getattr(inner_args, "max_completion_length", None) or self.arguments.max_completion_length
        if requested is None:
            return None
        req_int = max(1, int(requested))
        if inner_args is not None:
            try:
                from easydel.trainers._shared import esurge_generation

                return esurge_generation.clamp_new_tokens_to_bound(
                    inner_args,
                    prompt_len=int(prompt_len),
                    max_new_tokens=req_int,
                )
            except Exception:
                pass
        p_w, c_w = self._resolve_widths()
        bound = p_w + c_w
        if bound > 0 and prompt_len + req_int > bound:
            return max(1, bound - int(prompt_len))
        return req_int

    def _default_generate_turns_batch(
        self,
        state: tp.Any,
        prompts_ids: list[list[int]],
        prompts_text: list[str],
        turn_index: int,
    ) -> list[tuple[list[int], str, list[float] | None]]:
        """Generate one turn for a batch of active episodes in a single ``rollout()`` call."""
        if not prompts_ids:
            return []
        if self._generate_turn_fn is not None:
            return [
                self._generate_turn_fn(state, p_ids, p_txt, turn_index)
                for p_ids, p_txt in zip(prompts_ids, prompts_text, strict=True)
            ]

        rollout_fn = getattr(self.trainer, "rollout", None)
        if not callable(rollout_fn):
            raise RuntimeError(
                "AgentFlowTrainer requires either a `generate_turn_fn` callback or an inner trainer with `rollout(...)`."
            )

        pad_id = self._resolve_pad_token_id()
        p_w, c_w = self._resolve_widths()
        total_bound = max(1, p_w + c_w)
        # Keep every prompt row strictly shorter than the static generation bound so at least 1 token can be generated.
        clipped_rows = [
            row[-(total_bound - 1) :] if len(row) >= total_bound else (row if row else [pad_id]) for row in prompts_ids
        ]
        max_len = max(len(r) for r in clipped_rows)
        batch_size = len(clipped_rows)
        arr_np = np.full((batch_size, max_len), pad_id, dtype=np.int32)
        mask_np = np.zeros((batch_size, max_len), dtype=np.int32)
        for i, row in enumerate(clipped_rows):
            n = len(row)
            arr_np[i, max_len - n :] = row
            mask_np[i, max_len - n :] = 1

        overrides: dict[str, tp.Any] = {"num_return_sequences": 1}
        if self.arguments.per_turn_max_tokens is not None or max_len > p_w:
            clamped = self._resolve_turn_max_new_tokens(max_len)
            if clamped is not None:
                overrides["max_new_tokens"] = int(clamped)

        arr = jnp.asarray(arr_np, dtype=jnp.int32)
        mask = jnp.asarray(mask_np, dtype=jnp.int32)
        with self._rollout_lock:
            self._rollout_call_count += 1
            results = rollout_fn(
                input_ids=arr,
                attention_mask=mask,
                state=state,
                apply_chat_template=False,
                shard_inputs=False,
                all_gather=False,
                release_runtime_after_generation=False,
                config_overrides=overrides,
            )

        c_all = to_host_numpy(results.completion_ids).astype(np.int32, copy=False)
        if getattr(results, "completion_mask", None) is not None:
            m_all = to_host_numpy(results.completion_mask).astype(np.int32, copy=False)
        else:
            m_all = (c_all != pad_id).astype(np.int32)
        raw_lps = getattr(results, "sampling_per_token_logps", None)
        if raw_lps is None:
            raw_lps = getattr(results, "logprobs", None)
        lp_all = to_host_numpy(raw_lps).astype(np.float32, copy=False) if raw_lps is not None else None

        outputs: list[tuple[list[int], str, list[float] | None]] = []
        for i in range(batch_size):
            c_row = c_all[i]
            m_row = m_all[i]
            kept = [int(t) for t, m in zip(c_row.tolist(), m_row.tolist(), strict=True) if m]
            lp_list: list[float] | None = None
            if lp_all is not None:
                lp_row = lp_all[i]
                lp_list = [float(x) for x, m in zip(lp_row.tolist(), m_row.tolist(), strict=True) if m]
            outputs.append((kept, self._decode_ids(kept), lp_list))
        return outputs

    def _default_generate_turn(
        self,
        state: tp.Any,
        prompt_ids: list[int],
        prompt_text: str,
        turn_index: int,
    ) -> tuple[list[int], str, list[float] | None]:
        if self._generate_turn_fn is not None:
            return self._generate_turn_fn(state, prompt_ids, prompt_text, turn_index)
        return self._default_generate_turns_batch(state, [prompt_ids], [prompt_text], turn_index)[0]

    def _instantiate_env(self, task: dict[str, tp.Any]) -> tp.Any:
        if not isinstance(task, dict):
            return self._env_factory()
        if self._env_accepted_keys is not None:
            filtered = {k: v for k, v in task.items() if k in self._env_accepted_keys}
            return self._env_factory(**filtered)
        return self._env_factory(**task)

    @staticmethod
    def _safe_close_env(env: tp.Any) -> None:
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as close_exc:
                logger.warning("AgentFlow env.close() failed (%s): %s", type(close_exc).__name__, close_exc)

    def _prepare_initial_prompt(
        self, reset_res: tp.Any, task: dict[str, tp.Any]
    ) -> tuple[str, list[dict[str, str]], list[int], bool]:
        """Format and clip initial prompt tokens to ``prompt_width`` before turn 0 for TITO alignment."""
        prompt_source = reset_res.observation or task.get("prompt", "")
        if _is_message_list(prompt_source):
            # Conversational prompt: render the messages once and mirror them in the chat history.
            prompt_messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt_source]
            initial_prompt = self._format_initial_messages(prompt_messages)
        else:
            raw_prompt = str(prompt_source)
            prompt_messages = [{"role": "user", "content": raw_prompt}]
            initial_prompt = self._format_initial_prompt(raw_prompt)
        initial_prompt_ids = self._encode_text(initial_prompt)
        prompt_width, _ = self._resolve_widths()
        prompt_clipped = len(initial_prompt_ids) > prompt_width
        if prompt_clipped:
            initial_prompt_ids = initial_prompt_ids[-prompt_width:]
        return initial_prompt, prompt_messages, initial_prompt_ids, prompt_clipped

    def _run_episode(
        self,
        state: tp.Any,
        task: dict[str, tp.Any],
        prompt_index: int,
        group_id: int,
        *,
        generate_turn_cb: tp.Callable[[list[int], str, int], tuple[list[int], str, list[float] | None]] | None = None,
        env: tp.Any | None = None,
        close_env: bool = True,
        stop_event: threading.Event | None = None,
    ) -> AgentFlowEpisode:
        # Let constructor errors (TypeError/ValueError) raise loudly rather than hiding bugs.
        if env is None:
            env = self._instantiate_env(task)
        gen_cb = (
            generate_turn_cb
            if generate_turn_cb is not None
            else (lambda p_ids, p_txt, t_idx: self._default_generate_turn(state, p_ids, p_txt, t_idx))
        )
        try:
            if stop_event is not None and stop_event.is_set():
                return AgentFlowEpisode(
                    prompt_index=prompt_index,
                    group_id=group_id,
                    prompt_token_ids=self._encode_text(str(task.get("prompt", ""))),
                    completion_token_ids=[],
                    action_mask=[],
                    step_rewards=[0.0],
                    episode_reward=0.0,
                    turns=(),
                    logprobs=[],
                    env_error=True,
                    error_reason="straggler_cutoff",
                )
            if self._episode_runner is not None:
                return self._episode_runner(
                    env,
                    gen_cb,
                    task,
                    self.arguments,
                )

            reset_res = env.reset()
            initial_prompt, prompt_messages, initial_prompt_ids, prompt_clipped = self._prepare_initial_prompt(
                reset_res, task
            )

            if reset_res.info.get("env_error") or (stop_event is not None and stop_event.is_set()):
                reset_reason = (
                    "straggler_cutoff"
                    if (stop_event is not None and stop_event.is_set() and not reset_res.info.get("env_error"))
                    else str(reset_res.info.get("error_reason") or "reset_error")
                )
                return AgentFlowEpisode(
                    prompt_index=prompt_index,
                    group_id=group_id,
                    prompt_token_ids=initial_prompt_ids,
                    completion_token_ids=[],
                    action_mask=[],
                    step_rewards=[0.0],
                    episode_reward=0.0,
                    turns=(),
                    logprobs=[],
                    env_error=True,
                    error_reason=reset_reason,
                    prompt_clipped=prompt_clipped,
                )

            turns: list[AgentFlowTurn] = []
            running_ids: list[int] = list(initial_prompt_ids)
            completion_ids: list[int] = []
            action_mask: list[int] = []
            all_logprobs: list[float] = []
            has_logprobs = True
            step_rewards: list[float] = []
            env_failed = False
            error_reason: str | None = None
            # Message-level mirror of the trajectory, used to render observations as chat-template deltas.
            chat_history: list[dict[str, str]] = list(prompt_messages)
            eos_id_set = set(self._resolve_eos_token_ids())

            from easydel.trainers._shared.continuous_rollout import SessionCutoffError, TurnTimeoutError

            for turn_idx in range(self.arguments.max_turns):
                if stop_event is not None and stop_event.is_set():
                    env_failed = True
                    error_reason = "straggler_cutoff"
                    break
                if self._context_manager is not None:
                    ctx_text = self._context_manager(turns, initial_prompt, self.arguments)
                    ctx_ids = self._encode_text(ctx_text)
                elif self.arguments.context_mode == "append":
                    # Single TITO token sequence: generate directly from running_ids without re-tokenizing.
                    ctx_ids = list(running_ids)
                    ctx_text = self._decode_ids(ctx_ids)
                else:
                    ctx_text = _default_context_manager(initial_prompt, turns, self.arguments)
                    ctx_ids = self._encode_text(ctx_text)

                try:
                    act_ids, act_text, act_lps = gen_cb(ctx_ids, ctx_text, turn_idx)
                except TurnTimeoutError:
                    env_failed = True
                    error_reason = "turn_timeout"
                    break
                except SessionCutoffError:
                    env_failed = True
                    error_reason = "straggler_cutoff"
                    break
                except RuntimeError as exc:
                    if stop_event is not None and (stop_event.is_set() or "aborted" in str(exc).lower()):
                        env_failed = True
                        error_reason = "straggler_cutoff" if stop_event.is_set() else "turn_aborted"
                        break
                    raise

                try:
                    step_res = env.step(act_text)
                except Exception as exc:
                    show_tb = not self._logged_episode_error
                    self._logged_episode_error = True
                    logger.warning("AgentFlow env.step raised %s: %s", type(exc).__name__, exc, exc_info=show_tb)
                    env_failed = True
                    error_reason = type(exc).__name__
                    step_rewards.append(0.0)
                    completion_ids.extend(act_ids)
                    action_mask.extend([0] * len(act_ids))
                    all_logprobs.extend([0.0] * len(act_ids))
                    break

                if step_res.info.get("env_error"):
                    env_failed = True
                    error_reason = str(step_res.info.get("error_reason") or "env_error")
                is_last_turn = (turn_idx + 1) >= self.arguments.max_turns
                is_terminal_turn = bool(step_res.terminated or step_res.truncated or is_last_turn or env_failed)
                raw_obs = str(step_res.observation or "").strip()
                obs_cap = self._resolve_obs_token_cap()
                if obs_cap is not None and raw_obs and not is_terminal_turn:
                    # Reserve ~24 tokens for chat wrapper markers so closing assistant header isn't truncated.
                    raw_ids = self._encode_text(raw_obs)
                    wrapper_reserve = 0 if self.arguments.skip_apply_chat_template else 24
                    raw_limit = max(0, obs_cap - wrapper_reserve)
                    if len(raw_ids) > raw_limit:
                        raw_obs = self._decode_ids(raw_ids[:raw_limit])

                ends_with_eos = bool(act_ids and eos_id_set and int(act_ids[-1]) in eos_id_set)
                chat_history.append({"role": "assistant", "content": act_text})
                obs_text = (
                    ""
                    if is_terminal_turn
                    else self._format_observation_turn(raw_obs, ends_with_eos=ends_with_eos, history=chat_history)
                )
                if not is_terminal_turn:
                    chat_history.append({"role": "user", "content": raw_obs})
                obs_ids = self._encode_text(obs_text) if obs_text else []
                if obs_cap is not None and len(obs_ids) > obs_cap and self.arguments.skip_apply_chat_template:
                    obs_ids = obs_ids[:obs_cap]
                    obs_text = self._decode_ids(obs_ids)
                step_r = float(step_res.reward)
                step_rewards.append(step_r)

                running_ids.extend(act_ids)
                completion_ids.extend(act_ids)
                action_mask.extend([1] * len(act_ids))
                if act_lps is not None and len(act_lps) == len(act_ids):
                    all_logprobs.extend(act_lps)
                else:
                    has_logprobs = False
                    all_logprobs.extend([0.0] * len(act_ids))

                if obs_ids:
                    running_ids.extend(obs_ids)
                    completion_ids.extend(obs_ids)
                    action_mask.extend([0] * len(obs_ids))
                    all_logprobs.extend([0.0] * len(obs_ids))

                turns.append(
                    AgentFlowTurn(
                        turn_index=turn_idx,
                        prompt_text=ctx_text,
                        action_text=act_text,
                        action_token_ids=act_ids,
                        observation_text=obs_text,
                        observation_token_ids=obs_ids,
                        reward=step_r,
                        terminated=bool(step_res.terminated),
                        truncated=bool(step_res.truncated),
                        logprobs=act_lps,
                    )
                )
                if step_res.terminated or step_res.truncated or env_failed:
                    break

            if env_failed:
                action_mask = [0] * len(action_mask)
                ep_reward = 0.0
            else:
                ep_reward = _aggregate_episode_reward(
                    step_rewards,
                    reward_mode=self.arguments.reward_mode,
                    gamma=float(self.arguments.gamma),
                )
            return AgentFlowEpisode(
                prompt_index=prompt_index,
                group_id=group_id,
                prompt_token_ids=initial_prompt_ids,
                completion_token_ids=completion_ids,
                action_mask=action_mask,
                step_rewards=step_rewards,
                episode_reward=ep_reward,
                turns=tuple(turns),
                logprobs=all_logprobs if has_logprobs else None,
                env_error=env_failed,
                error_reason=error_reason if env_failed else None,
                prompt_clipped=prompt_clipped,
            )
        except Exception as exc:
            show_tb = not self._logged_episode_error
            self._logged_episode_error = True
            logger.warning("AgentFlow episode failed (%s): %s", type(exc).__name__, exc, exc_info=show_tb)
            raise
        finally:
            if close_env:
                self._safe_close_env(env)

    def _decode_prompt_rows(self, ids: tp.Any, mask: tp.Any) -> list[str]:
        """Decode tokenized prompt rows back to text, keeping template special tokens only where needed.

        Padding is removed through ``mask`` (when given). Each row is first decoded with
        ``skip_special_tokens=False`` so chat-template markers survive and :meth:`_format_initial_prompt` can
        recognise an already-templated prompt. A row that is not templated and will be templated here is
        decoded again with ``skip_special_tokens=True``, so tokenizer specials such as BOS are not re-encoded
        inside the user turn. With ``skip_apply_chat_template`` the special-token text is kept.
        """
        arr = to_host_numpy(ids)
        mask_arr = None if mask is None else to_host_numpy(mask)
        tok = getattr(self.trainer, "processing_class", None)
        rows: list[str] = []
        for r, row in enumerate(arr):
            kept = [int(t) for c, t in enumerate(row.tolist()) if mask_arr is None or int(mask_arr[r, c])]
            if tok is None:
                rows.append(self._decode_ids(kept))
                continue
            try:
                raw = str(tok.decode(kept, skip_special_tokens=False))
            except TypeError:
                raw = str(tok.decode(kept))
            if self.arguments.skip_apply_chat_template or self._is_chat_templated(raw):
                rows.append(raw)
            else:
                rows.append(self._decode_ids(kept))
        return rows

    def _extract_tasks(self, batch: tp.Any) -> list[dict[str, tp.Any]]:
        if isinstance(batch, (list, tuple)):
            out: list[dict[str, tp.Any]] = []
            for item in batch:
                if isinstance(item, collections.abc.Mapping):
                    task = dict(item)
                    raw_p = task.get("prompt")
                    if not (isinstance(raw_p, str) or _is_message_list(raw_p)):
                        for id_key, mask_key in (("prompt_ids", "prompt_mask"), ("input_ids", "attention_mask")):
                            if id_key in task and task[id_key] is not None:
                                ids = np.asarray(task[id_key])
                                ids_2d = ids[None, :] if ids.ndim == 1 else ids
                                raw_mask = task.get(mask_key)
                                mask_2d = None
                                if raw_mask is not None:
                                    mask_arr = np.asarray(raw_mask)
                                    mask_2d = mask_arr[None, :] if mask_arr.ndim == 1 else mask_arr
                                task["prompt"] = self._decode_prompt_rows(ids_2d, mask_2d)[0]
                                break
                        else:
                            task.setdefault("prompt", "")
                    out.append(task)
                else:
                    out.append({"prompt": str(item)})
            return out

        if "tasks" in batch and isinstance(batch["tasks"], list):
            return [dict(t) if isinstance(t, collections.abc.Mapping) else {"prompt": str(t)} for t in batch["tasks"]]

        prompts = batch.get("prompts")
        raw_prompts = batch.get("prompt")
        if prompts is None and isinstance(raw_prompts, (list, tuple)) and raw_prompts:
            # Raw prompt text / conversational messages kept through preprocessing take priority over
            # decoding token ids; anything else (e.g. arrays) falls through to the tokenized columns.
            if all(isinstance(p, str) for p in raw_prompts) or all(_is_message_list(p) for p in raw_prompts):
                prompts = list(raw_prompts)
        if prompts is None and "prompt_ids" in batch:
            prompts = self._decode_prompt_rows(batch["prompt_ids"], batch.get("prompt_mask"))
        if prompts is None and "input_ids" in batch:
            prompts = self._decode_prompt_rows(batch["input_ids"], batch.get("attention_mask"))
        if prompts is None:
            prompts = [""]

        n = len(prompts)
        tasks: list[dict[str, tp.Any]] = []
        for idx in range(n):
            task: dict[str, tp.Any] = {"prompt": prompts[idx]}
            for k, v in batch.items():
                if k in {"prompts", "prompt", "prompt_ids", "prompt_mask", "input_ids", "attention_mask"}:
                    continue
                if isinstance(v, (list, tuple)) and len(v) == n:
                    task[k] = v[idx]
            tasks.append(task)
        return tasks

    def _resolve_group_size(self, is_train: bool) -> int:
        if self._is_online_dpo():
            # Preference pairs need at least two episodes per group, in training and evaluation alike.
            if self.arguments.group_size is not None:
                return max(2, int(self.arguments.group_size))
            inner_args = getattr(self.trainer, "arguments", None)
            val = getattr(inner_args, "generation_num_return_sequences", None)
            return max(2, int(val)) if val is not None else 2
        inner_args = getattr(self.trainer, "arguments", None)
        if not is_train:
            if getattr(inner_args, "advantage_estimator", None) != "leave_one_out":
                return 1
            if getattr(inner_args, "num_generations_eval", None) is not None:
                return int(inner_args.num_generations_eval)
        if self.arguments.group_size is not None:
            return int(self.arguments.group_size)
        for attr in ("num_generations", "num_return_sequences"):
            val = getattr(inner_args, attr, None)
            if val is not None and int(val) > 0:
                return int(val)
        return 1

    def _resolve_widths(self) -> tuple[int, int]:
        inner_args = getattr(self.trainer, "arguments", None)
        p_len = int(getattr(inner_args, "max_prompt_length", None) or self.arguments.max_prompt_length)
        c_len = int(getattr(inner_args, "max_completion_length", None) or self.arguments.max_completion_length)
        return max(1, p_len), max(1, c_len)

    def _resolve_obs_token_cap(self) -> int | None:
        if self.arguments.max_obs_tokens_per_turn is not None:
            return max(0, int(self.arguments.max_obs_tokens_per_turn))
        if self.arguments.per_turn_max_tokens is not None and self.arguments.max_turns > 1:
            _, comp_width = self._resolve_widths()
            remaining = comp_width - int(self.arguments.max_turns) * int(self.arguments.per_turn_max_tokens)
            return max(0, remaining // max(1, int(self.arguments.max_turns) - 1))
        return None

    def _compute_advantages(self, rewards: np.ndarray, valid_mask: np.ndarray, group_size: int) -> np.ndarray:
        """Compute per-episode advantages with statistics taken over valid (non-``env_error``) rows only.

        Failed episodes never enter a mean or standard deviation and always receive a zero advantage.
        With ``group_size > 1`` each group is centred (and, unless ``scale_rewards == "none"``, scaled)
        by the mean/std of its valid rows; a group with fewer than two valid rows gets zero advantage.
        ``scale_rewards == "batch"`` uses the valid rows of the whole batch instead (zero if fewer than
        two). ``scale_rewards == "batch_advantage"`` (the REINFORCE++ default) mirrors the inner GRPO-family
        trainer: each group is centred by the mean of its valid rows, then the centred valid rows of the
        whole batch are standardised by their own mean and std (zero if fewer than two); with
        ``group_size <= 1`` every centred row is zero. With ``group_size <= 1`` (PPO/VAPO, single
        rollouts) and ``"group"``/``"none"``, raw rewards are kept.

        Args:
            rewards: Episode rewards, shape ``[num_episodes]``.
            valid_mask: ``1.0`` for valid episodes and ``0.0`` for failed ones, same shape.
            group_size: Episodes per prompt group.

        Returns:
            Float32 advantages of shape ``[num_episodes]``.

        Raises:
            ValueError: If the inner trainer's ``scale_rewards`` is not ``"group"``, ``"batch"``,
                ``"batch_advantage"`` or ``"none"``.
        """
        rewards = np.asarray(rewards, dtype=np.float64)
        valid = (np.asarray(valid_mask, dtype=np.float64) > 0.0) & np.isfinite(rewards)
        out = np.zeros(rewards.shape, dtype=np.float64)
        scale_rewards = getattr(getattr(self.trainer, "arguments", None), "scale_rewards", "group")
        if isinstance(scale_rewards, bool):
            scale_rewards = "group" if scale_rewards else "none"
        scale_rewards = str(scale_rewards).lower()
        if scale_rewards not in {"group", "batch", "batch_advantage", "none"}:
            raise ValueError(
                f"Invalid value for scale_rewards: {scale_rewards}. "
                "Must be 'batch', 'batch_advantage', 'group', or 'none'."
            )

        if getattr(self.trainer.arguments, "advantage_estimator", None) == "leave_one_out":
            if group_size < 2 or rewards.size % group_size:
                raise ValueError("AgentFlow RLOO requires complete groups with at least two episodes each.")
            scored = np.zeros(rewards.shape, dtype=bool)
            for start in range(0, rewards.size, group_size):
                idx = np.flatnonzero(valid[start : start + group_size]) + start
                if idx.size < 2:
                    continue
                vals = rewards[idx]
                out[idx] = vals - (vals.sum() - vals) / (idx.size - 1)
                if scale_rewards == "group":
                    out[idx] /= vals.std() + 1e-4
                scored[idx] = True
            if scored.any() and scale_rewards == "batch":
                out[scored] /= rewards[valid].std() + 1e-4
            if scored.sum() >= 2 and scale_rewards == "batch_advantage":
                out[scored] = (out[scored] - out[scored].mean()) / (out[scored].std() + 1e-4)
            return out.astype(np.float32)

        def _normalize(idx: np.ndarray, *, scale: bool) -> None:
            sel = idx[valid[idx]]
            if sel.size < 2:
                return
            vals = rewards[sel]
            centred = vals - vals.mean()
            out[sel] = centred / (vals.std() + 1e-4) if scale else centred

        all_idx = np.arange(rewards.shape[0])
        if scale_rewards == "batch_advantage":
            size = max(1, int(group_size))
            centred = np.zeros(rewards.shape, dtype=np.float64)
            in_stats = np.zeros(rewards.shape, dtype=bool)
            for g in range(max(1, rewards.shape[0] // size)):
                idx = all_idx[g * size : (g + 1) * size]
                sel = idx[valid[idx]]
                if sel.size >= 2:
                    centred[sel] = rewards[sel] - rewards[sel].mean()
                    in_stats[sel] = True
            vals = centred[in_stats]
            if vals.size >= 2:
                std = float(vals.std())
                if not np.isclose(std, 0.0):
                    out[in_stats] = (vals - vals.mean()) / (std + 1e-4)
            return out.astype(np.float32)

        # With group_size == 1 (e.g. PPO/VAPO or single-rollout), group-centering would zero all rows.
        if group_size <= 1:
            if scale_rewards == "batch":
                _normalize(all_idx, scale=True)
                return out.astype(np.float32)
            return np.where(valid, rewards, 0.0).astype(np.float32)

        if scale_rewards == "batch":
            # Group-center each prompt group with >=2 valid episodes, then scale by batch valid reward std
            # (matching GRPOTrainer._compute_rewards_and_advantages).
            valid_rewards = rewards[valid]
            if valid_rewards.size < 2:
                return out.astype(np.float32)
            batch_std = float(valid_rewards.std())
            if np.isclose(batch_std, 0.0):
                return out.astype(np.float32)
            num_groups = max(1, rewards.shape[0] // max(1, group_size))
            for g in range(num_groups):
                idx = all_idx[g * group_size : (g + 1) * group_size]
                sel = idx[valid[idx]]
                if sel.size < 2:
                    continue
                vals = rewards[sel]
                out[sel] = (vals - vals.mean()) / (batch_std + 1e-4)
            return out.astype(np.float32)

        num_groups = max(1, rewards.shape[0] // max(1, group_size))
        for g in range(num_groups):
            _normalize(all_idx[g * group_size : (g + 1) * group_size], scale=scale_rewards != "none")
        return out.astype(np.float32)

    def _is_online_dpo(self) -> bool:
        from easydel.trainers.online_dpo_trainer import OnlineDPOTrainer

        return isinstance(self.trainer, OnlineDPOTrainer)

    def _build_preference_pair_batch(
        self,
        episodes: list[AgentFlowEpisode],
        group_size: int,
        *,
        prompt_ids_np: np.ndarray,
        prompt_mask_np: np.ndarray,
        comp_ids_np: np.ndarray,
        action_mask_np: np.ndarray,
        comp_attn_np: np.ndarray,
    ) -> tuple[dict[str, tp.Any], dict[str, float]]:
        """Turn grouped episodes into one DPO chosen/rejected pair per group.

        Each group contributes its highest-reward valid episode as ``chosen`` and its lowest-reward
        valid episode as ``rejected`` (see :func:`select_group_preference_pairs`). Completions hold
        the whole trajectory (actions and observations) under the attention mask, while
        ``chosen_loss_mask`` / ``rejected_loss_mask`` equal the action masks, so only model-generated
        tokens enter the DPO log-prob sums.

        The batch always has one row per group so the compiled step keeps a static shape: a group
        without a usable pair (ties, fewer than two valid episodes, or differing prompts) keeps a row
        whose loss masks are all zero. Such a row contributes no gradient; it adds the constant
        zero-log-ratio loss to the reported mean.

        Returns:
            ``(batch, metrics)`` in the DPO key layout (``prompt_*``, ``chosen_*``, ``rejected_*``,
            with completion-only ``*_input_ids``) and ``agent_flow/dpo_*`` pair counters.
        """
        rewards = [float(ep.episode_reward) for ep in episodes]
        valid = [not ep.env_error for ep in episodes]
        selection = select_group_preference_pairs(rewards, valid, group_size)

        num_groups = len(selection.pairs)
        chosen_rows: list[int] = []
        rejected_rows: list[int] = []
        use_pair: list[bool] = []
        skipped_prompt_mismatch = 0
        for g, pair in enumerate(selection.pairs):
            if pair is not None:
                c, r = pair
                if np.array_equal(prompt_ids_np[c], prompt_ids_np[r]) and np.array_equal(
                    prompt_mask_np[c], prompt_mask_np[r]
                ):
                    chosen_rows.append(c)
                    rejected_rows.append(r)
                    use_pair.append(True)
                    continue
                skipped_prompt_mismatch += 1
            filler = g * group_size
            chosen_rows.append(filler)
            rejected_rows.append(filler)
            use_pair.append(False)

        c_idx = np.asarray(chosen_rows, dtype=np.int64)
        r_idx = np.asarray(rejected_rows, dtype=np.int64)
        keep = np.asarray(use_pair, dtype=np.int32)[:, None]

        batch = self._gather_batch(
            {
                "prompt_input_ids": prompt_ids_np[c_idx],
                "prompt_attention_mask": prompt_mask_np[c_idx],
                "chosen_input_ids": comp_ids_np[c_idx],
                "chosen_attention_mask": comp_attn_np[c_idx],
                "chosen_loss_mask": action_mask_np[c_idx] * keep,
                "rejected_input_ids": comp_ids_np[r_idx],
                "rejected_attention_mask": comp_attn_np[r_idx],
                "rejected_loss_mask": action_mask_np[r_idx] * keep,
            }
        )
        num_pairs = int(sum(use_pair))
        rewards_np = np.asarray(rewards, dtype=np.float64)
        used = np.asarray(use_pair, dtype=bool)
        metrics = {
            "agent_flow/dpo_pairs": float(num_pairs),
            "agent_flow/dpo_groups": float(num_groups),
            "agent_flow/dpo_skipped_ties": float(selection.skipped_ties),
            "agent_flow/dpo_skipped_insufficient_valid": float(selection.skipped_insufficient),
            "agent_flow/dpo_skipped_prompt_mismatch": float(skipped_prompt_mismatch),
            "agent_flow/dpo_reward_margin": (
                float(np.mean(rewards_np[c_idx[used]] - rewards_np[r_idx[used]])) if num_pairs else 0.0
            ),
        }
        return batch, metrics

    def _is_ppo_family(self) -> bool:
        from easydel.trainers.proximal_policy_optimization_trainer import PPOTrainer

        return isinstance(self.trainer, PPOTrainer)

    def _is_ssd(self) -> bool:
        from easydel.trainers.ssd_trainer import SSDTrainer

        return isinstance(self.trainer, SSDTrainer)

    def _is_seq_kd(self) -> bool:
        from easydel.trainers.seq_kd_trainer import SeqKDTrainer

        return isinstance(self.trainer, SeqKDTrainer)

    def _is_on_policy_distillation(self) -> bool:
        from easydel.trainers.on_policy_distillation_trainer import OnPolicyDistillationTrainer

        return isinstance(self.trainer, OnPolicyDistillationTrainer)

    def _is_gkd(self) -> bool:
        from easydel.trainers.generalized_knowledge_distillation_trainer import GKDTrainer

        return isinstance(self.trainer, GKDTrainer)

    def _is_distillation_or_preference_family(self) -> bool:
        return self._is_gkd() or self._is_on_policy_distillation() or self._is_seq_kd() or self._is_ssd()

    def _adapt_episodes_to_trainer(
        self,
        episodes: list[AgentFlowEpisode],
        group_size: int,
        *,
        state: tp.Any = None,
        is_train: bool = True,
    ) -> tuple[dict[str, tp.Any], dict[str, float]]:
        pad_id = self._resolve_pad_token_id()
        prompt_width, max_comp_width = self._resolve_widths()

        prompt_rows = [ep.prompt_token_ids for ep in episodes]
        comp_rows = [ep.completion_token_ids for ep in episodes]
        compacted_episodes = sum(1 for ep in episodes if ep.prior_segments)
        compaction_segments = sum(len(ep.prior_segments) for ep in episodes)
        total_training_segments = len(episodes) + compaction_segments
        all_comp_lens = [len(r) for r in comp_rows]
        for ep in episodes:
            for seg in ep.prior_segments:
                all_comp_lens.append(len(seg.completion_token_ids))
        max_observed_comp = max(all_comp_lens, default=0)
        comp_width = max_comp_width
        supports_dynamic_buckets_fn = getattr(self.trainer, "supports_dynamic_sequence_buckets", None)
        resolve_widths_fn = getattr(self.trainer, "resolve_dynamic_sequence_widths", None)
        if callable(supports_dynamic_buckets_fn) and callable(resolve_widths_fn):
            outer_enabled = bool(getattr(self.arguments, "dynamic_sequence_buckets", False))
            inner_args_for_bucket = getattr(self.trainer, "arguments", None)
            if (
                outer_enabled
                and inner_args_for_bucket is not None
                and hasattr(inner_args_for_bucket, "dynamic_sequence_buckets")
            ):
                inner_args_for_bucket.dynamic_sequence_buckets = True
            if supports_dynamic_buckets_fn():
                prompt_width, comp_width = resolve_widths_fn(
                    prompt_width=prompt_width,
                    max_comp_width=max_comp_width,
                    max_observed_comp_len=max_observed_comp,
                    sequence_length_buckets=getattr(self.arguments, "sequence_length_buckets", None),
                    sync_multihost=False,
                )
        elif bool(getattr(self.arguments, "dynamic_sequence_buckets", False)):
            inner_args_for_bucket = getattr(self.trainer, "arguments", None)
            inner_loss_type = getattr(inner_args_for_bucket, "loss_type", None)
            prompt_width, comp_width = resolve_dynamic_sequence_widths(
                prompt_width=prompt_width,
                max_comp_width=max_comp_width,
                max_observed_comp_len=max_observed_comp,
                sequence_length_buckets=getattr(self.arguments, "sequence_length_buckets", None),
                loss_type=inner_loss_type,
            )
        inner_args_trunc = getattr(self.trainer, "arguments", None)
        mask_truncated = bool(getattr(inner_args_trunc, "mask_truncated_completions", False))
        exclude_trunc_adv = bool(
            mask_truncated or getattr(inner_args_trunc, "exclude_truncated_from_advantage", False)
        )
        ep_truncated = [
            _is_episode_truncated(ep, max_comp_width=comp_width) for ep in episodes
        ]
        invalid_rows = [bool(ep.env_error or not np.isfinite(ep.episode_reward)) for ep in episodes]
        masked_loss_rows = [
            bool(bad or (mask_truncated and trunc))
            for bad, trunc in zip(invalid_rows, ep_truncated, strict=True)
        ]
        act_rows = [
            ([0] * len(ep.action_mask) if masked else ep.action_mask)
            for ep, masked in zip(episodes, masked_loss_rows, strict=True)
        ]
        comp_attn_rows = [
            ([0] * len(ep.completion_token_ids) if bad else [1] * len(ep.completion_token_ids))
            for ep, bad in zip(episodes, invalid_rows, strict=True)
        ]

        prompt_ids_np, prompt_mask_np = _pad_left_2d(prompt_rows, width=prompt_width, pad_value=pad_id)
        comp_ids_np = _pad_right_2d(comp_rows, width=comp_width, pad_value=pad_id, dtype=np.int32)
        comp_mask_np = _pad_right_2d(act_rows, width=comp_width, pad_value=0, dtype=np.int32)
        comp_attn_np = _pad_right_2d(comp_attn_rows, width=comp_width, pad_value=0, dtype=np.int32)

        rewards_np = np.asarray([ep.episode_reward for ep in episodes], dtype=np.float32)
        finite_rewards = np.isfinite(rewards_np)
        scorable_bool = np.asarray([not bad for bad in invalid_rows], dtype=bool)
        loss_valid_np = np.asarray([0.0 if masked else 1.0 for masked in masked_loss_rows], dtype=np.float32)
        valid_np = np.asarray(
            [
                0.0
                if (
                    ep.env_error
                    or not np.isfinite(ep.episode_reward)
                    or (exclude_trunc_adv and trunc)
                )
                else 1.0
                for ep, trunc in zip(episodes, ep_truncated, strict=True)
            ],
            dtype=np.float32,
        )
        ep_action_tokens = [
            max(0, int(sum(ep.action_mask) + sum(sum(seg.action_mask) for seg in ep.prior_segments))) for ep in episodes
        ]
        from easydel.environments.rewards import shape_group_token_efficiency_rewards

        eff_weight = float(getattr(self.arguments, "token_efficiency_weight", 0.0) or 0.0)
        eff_overlong_weight = float(getattr(self.arguments, "token_efficiency_overlong_weight", 0.0) or 0.0)
        eff_pass_threshold = float(getattr(self.arguments, "token_efficiency_pass_threshold", 0.5))
        eff_soft_budget = getattr(self.arguments, "token_efficiency_soft_budget", None)
        eff_max_budget = (
            max(int(eff_soft_budget) + 1, int(max_comp_width))
            if (eff_soft_budget is not None and int(max_comp_width) > int(eff_soft_budget))
            else None
        )
        shaped_rewards_list, eff_stats = shape_group_token_efficiency_rewards(
            rewards_np.tolist(),
            valid_np.tolist(),
            ep_action_tokens,
            group_size=max(1, int(group_size)),
            weight=eff_weight,
            pass_threshold=eff_pass_threshold,
            soft_token_budget=eff_soft_budget,
            max_token_budget=eff_max_budget,
            overlong_weight=eff_overlong_weight,
        )
        if eff_weight > 0.0 or (eff_soft_budget is not None and eff_overlong_weight > 0.0):
            shaped_rewards_np = np.asarray(shaped_rewards_list, dtype=np.float32)
            rewards_safe_np = np.where(valid_np > 0.0, shaped_rewards_np, 0.0).astype(np.float32)
            advantages_np = self._compute_advantages(shaped_rewards_np, valid_np, group_size)
        else:
            rewards_safe_np = np.where(valid_np > 0.0, rewards_np, 0.0).astype(np.float32)
            advantages_np = self._compute_advantages(rewards_np, valid_np, group_size)

        clipped_count = sum(
            1
            for ep in episodes
            if ep.prompt_clipped
            or len(ep.prompt_token_ids) > prompt_width
            or len(ep.completion_token_ids) > max_comp_width
            or any(
                seg.prompt_clipped
                or len(seg.prompt_token_ids) > prompt_width
                or len(seg.completion_token_ids) > max_comp_width
                for seg in ep.prior_segments
            )
        )
        valid_bool = valid_np > 0.0
        ep_obs_tokens = [max(0, int(sum(len(t.observation_token_ids) for t in ep.turns))) for ep in episodes]
        pass_rate = float(np.mean(rewards_np[scorable_bool] > 0.0)) if np.any(scorable_bool) else 0.0
        truncation_rate = float(np.mean(ep_truncated)) if episodes else 0.0
        eff_group_size = max(1, int(group_size))
        zero_var_flags: list[bool] = []
        for g_start in range(0, len(episodes), eff_group_size):
            g_end = min(g_start + eff_group_size, len(episodes))
            g_vals = rewards_np[g_start:g_end][valid_bool[g_start:g_end]]
            zero_var_flags.append(g_vals.size < 2 or bool(np.isclose(float(np.std(g_vals)), 0.0, atol=1e-8)))
        zero_var_group_frac = float(np.mean(zero_var_flags)) if zero_var_flags else 0.0

        finite_vals = rewards_np[finite_rewards]
        metrics: dict[str, float] = {
            "agent_flow/mean_reward": float(np.mean(finite_vals)) if finite_vals.size else 0.0,
            "agent_flow/mean_turns": float(np.mean([len(ep.turns) for ep in episodes])) if episodes else 0.0,
            "agent_flow/action_tokens": float(np.sum(comp_mask_np)),
            "agent_flow/mean_action_tokens": float(np.mean(ep_action_tokens)) if episodes else 0.0,
            "agent_flow/mean_correct_action_tokens": float(eff_stats.mean_correct_tokens),
            "agent_flow/efficiency_shaped_groups": float(eff_stats.shaped_groups),
            "agent_flow/mean_efficiency_penalty": float(eff_stats.mean_penalty),
            "agent_flow/mean_obs_tokens": float(np.mean(ep_obs_tokens)) if episodes else 0.0,
            "agent_flow/env_errors": float(sum(1 for ep in episodes if ep.env_error)),
            "agent_flow/timed_out_episodes": float(
                sum(1 for ep in episodes if ep.env_error and ep.error_reason == "turn_timeout")
            ),
            "agent_flow/cutoff_episodes": float(
                sum(1 for ep in episodes if ep.env_error and ep.error_reason == "straggler_cutoff")
            ),
            "agent_flow/clipped_episodes": float(clipped_count),
            "agent_flow/compacted_episodes": float(compacted_episodes),
            "agent_flow/compaction_segments": float(compaction_segments),
            "agent_flow/total_training_segments": float(total_training_segments),
            "agent_flow/pass_rate": pass_rate,
            "rl/pass_rate": pass_rate,
            "agent_flow/zero_var_group_frac": zero_var_group_frac,
            "rl/zero_var_group_frac": zero_var_group_frac,
            "agent_flow/truncation_rate": truncation_rate,
            "rl/truncation_rate": truncation_rate,
            "agent_flow/seq_bucket_total": float(prompt_width + comp_width),
            "agent_flow/seq_bucket_completion": float(comp_width),
            "agent_flow/max_completion_tokens": float(max_observed_comp),
        }

        has_lps = all(ep.logprobs is not None for ep in episodes)
        lp_np = (
            _pad_right_2d(
                [ep.logprobs or [] for ep in episodes],
                width=comp_width,
                pad_value=0.0,
                dtype=np.float32,
            )
            if has_lps
            else None
        )
        check_replicated_rows(
            getattr(self.trainer, "mesh", None),
            prompt_ids=prompt_ids_np,
            prompt_mask=prompt_mask_np,
            completion_ids=comp_ids_np,
            completion_mask=comp_mask_np,
            completion_attention_mask=comp_attn_np,
            rewards=rewards_safe_np,
            advantages=advantages_np,
            logprobs=lp_np,
        )
        prompt_ids = self._gather_array(prompt_ids_np)
        prompt_mask = self._gather_array(prompt_mask_np)
        completion_ids = self._gather_array(comp_ids_np)
        completion_mask = self._gather_array(comp_mask_np)
        completion_attention_mask = self._gather_array(comp_attn_np)
        lp_arr = self._gather_array(lp_np) if lp_np is not None else None

        final_batch: dict[str, tp.Any]
        ref_logps_for_kl: tp.Any = None
        policy_logps_for_kl: tp.Any = lp_np

        icepop_comp_mask_np = comp_mask_np

        if compaction_segments > 0 and (
            self._is_online_dpo() or self._is_ppo_family() or self._is_distillation_or_preference_family()
        ):
            if not getattr(self, "_warned_dropped_compaction_segments", False):
                self._warned_dropped_compaction_segments = True
                logger.warning(
                    "AgentFlow collected %d compacted prior segments, but inner trainer %s does not expand "
                    "prior_segments; only the post-compaction final segment will be trained.",
                    compaction_segments,
                    type(self.trainer).__name__,
                )

        if self._is_online_dpo():
            final_batch, pair_metrics = self._build_preference_pair_batch(
                episodes,
                group_size,
                prompt_ids_np=prompt_ids_np,
                prompt_mask_np=prompt_mask_np,
                comp_ids_np=comp_ids_np,
                action_mask_np=comp_mask_np,
                comp_attn_np=comp_attn_np,
            )
            metrics.update(pair_metrics)
        elif self._is_ppo_family():
            input_ids = self._gather_array(jnp.concatenate([prompt_ids, completion_ids], axis=1))
            attention_mask = self._gather_array(jnp.concatenate([prompt_mask, completion_attention_mask], axis=1))
            inner_args = getattr(self.trainer, "arguments", None)
            adv_2d = match_array_sharding(
                completion_mask, np.broadcast_to(advantages_np[:, None], completion_ids.shape), dtype=jnp.float32
            )
            ret_2d = match_array_sharding(
                completion_mask, np.broadcast_to(rewards_safe_np[:, None], completion_ids.shape), dtype=jnp.float32
            )
            pos_thresh = float(getattr(inner_args, "positive_reward_threshold", 0.0))
            positive_mask = match_array_sharding(
                completion_mask, (rewards_safe_np > pos_thresh) & (valid_np > 0.0), dtype=jnp.float32
            )
            old_values = jnp.zeros_like(ret_2d)

            score_fn = getattr(self.trainer, "_score_rollout_policy_and_values", None)
            has_custom_scorer = "_score_rollout_policy_and_values" in getattr(self.trainer, "__dict__", {})
            has_compiled_scorer = callable(getattr(self.trainer, "compute_rollout_logps_values", None))
            can_score_rollout = callable(score_fn) and state is not None and (has_custom_scorer or has_compiled_scorer)

            if can_score_rollout:
                scored_logps, scored_values = score_fn(state, input_ids, attention_mask)
                scored_logps = match_array_sharding(completion_mask, scored_logps)[:, -comp_width:]
                # Always use the learner's scored log-probs for `old_logps` when available so
                # sampler/learner drift or prefix clipping does not distort initial PPO ratios or KL.
                old_logps = scored_logps
                if scored_values is not None:
                    old_values = match_array_sharding(completion_mask, scored_values)[:, -comp_width:]
            elif lp_arr is not None:
                old_logps = lp_arr
            else:
                raise RuntimeError(
                    "AgentFlowTrainer with a PPO-family trainer needs per-token sampling logprobs from "
                    "`generate_turn_fn`/rollout, or a trainer that can score rollouts "
                    "(`_score_rollout_policy_and_values`) and a policy state."
                )

            compute_adv_ret = getattr(self.trainer, "_compute_advantages_and_returns", None)
            has_gae_args = (
                callable(compute_adv_ret)
                and inner_args is not None
                and hasattr(inner_args, "lam")
                and hasattr(inner_args, "gamma")
            )
            if has_gae_args:
                mask_bool = completion_mask.astype(jnp.bool_)
                old_logps_masked = jnp.where(mask_bool, old_logps.astype(jnp.float32), 0.0)
                old_values_masked = jnp.where(mask_bool, old_values.astype(jnp.float32), 0.0)
                kl_coef = float(getattr(inner_args, "kl_coef", 0.0) or 0.0)
                uses_ref_bypass_fn = getattr(self.trainer, "_uses_ref_bypass_loop_core", None)
                use_ref_bypass = bool(uses_ref_bypass_fn()) if callable(uses_ref_bypass_fn) else False
                ref_state = state if use_ref_bypass else getattr(self.trainer, "ref_state", None)
                compute_ref = getattr(self.trainer, "compute_refmodel_logps", None)
                if kl_coef != 0.0 and ref_state is not None and callable(compute_ref):
                    from easydel.trainers._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO

                    ref_logps = compute_ref(
                        ref_state.graphstate,
                        ref_state.graphother,
                        input_ids,
                        attention_mask,
                    )
                    ref_logps = match_array_sharding(completion_mask, ref_logps)[:, -comp_width:]
                    ref_logps = jnp.where(mask_bool, ref_logps.astype(jnp.float32), 0.0)
                    ref_logps_for_kl = self._gather_array(ref_logps)
                    logr = jnp.where(mask_bool, ref_logps - old_logps_masked, 0.0)
                    kl_estimator = str(getattr(inner_args, "kl_estimator", "k1") or "k1").lower()
                    if kl_estimator == "k1":
                        kl = -logr
                    else:
                        safe_logr = jnp.clip(logr, _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO)
                        kl = jnp.where(mask_bool, jnp.exp(safe_logr) - 1.0 - logr, 0.0)
                    non_score_reward = -kl_coef * kl
                else:
                    non_score_reward = jnp.zeros_like(old_logps_masked)

                # Pack active action tokens contiguously before running GAE so observation gaps
                # (completion_mask == 0 between turns) do not sever return bootstrapping across turns.
                batch_sz = int(comp_mask_np.shape[0])
                active_pos = [np.flatnonzero(comp_mask_np[b] > 0) for b in range(batch_sz)]
                max_active = max((int(pos.size) for pos in active_pos), default=0)
                if max_active > 0:
                    gather_idx_np = np.zeros((batch_sz, max_active), dtype=np.int32)
                    packed_mask_np = np.zeros((batch_sz, max_active), dtype=np.float32)
                    packed_score_np = np.zeros((batch_sz, max_active), dtype=np.float32)
                    for b, pos in enumerate(active_pos):
                        if pos.size > 0:
                            gather_idx_np[b, : pos.size] = pos.astype(np.int32)
                            packed_mask_np[b, : pos.size] = 1.0
                            ep_b = episodes[b]
                            step_rews = ep_b.step_rewards
                            use_per_turn_rewards = (
                                valid_np[b] > 0.0
                                and self.arguments.reward_mode != "terminal"
                                and len(step_rews) > 1
                                and all(np.isfinite(r) for r in step_rews)
                            )
                            if use_per_turn_rewards:
                                placed_any = False
                                if ep_b.turns and len(ep_b.turns) == len(step_rews):
                                    cursor = 0
                                    for turn_rec, step_r in zip(ep_b.turns, step_rews, strict=True):
                                        t_len = len(turn_rec.action_token_ids)
                                        if t_len <= 0:
                                            continue
                                        end_idx = cursor + t_len
                                        if end_idx <= pos.size:
                                            packed_score_np[b, end_idx - 1] += float(step_r)
                                            placed_any = True
                                        cursor = end_idx
                                else:
                                    # Fallback: contiguous action spans in comp_mask_np[b].
                                    row_mask = comp_mask_np[b] > 0
                                    starts = np.flatnonzero(row_mask & ~np.r_[False, row_mask[:-1]])
                                    ends = np.flatnonzero(row_mask & ~np.r_[row_mask[1:], False]) + 1
                                    cursor = 0
                                    for seg_i, (s_idx, e_idx) in enumerate(zip(starts, ends, strict=True)):
                                        seg_len = int(e_idx - s_idx)
                                        cursor += seg_len
                                        if seg_i < len(step_rews) and cursor <= pos.size:
                                            packed_score_np[b, cursor - 1] += float(step_rews[seg_i])
                                            placed_any = True
                                if not placed_any:
                                    packed_score_np[b, pos.size - 1] = float(rewards_safe_np[b])
                                elif eff_weight > 0.0 or (eff_soft_budget is not None and eff_overlong_weight > 0.0):
                                    # Fold any efficiency-shaping delta onto the final active token.
                                    packed_score_np[b, pos.size - 1] += float(rewards_safe_np[b]) - float(rewards_np[b])
                            else:
                                packed_score_np[b, pos.size - 1] = float(rewards_safe_np[b])
                    row_idx = match_array_sharding(completion_mask, np.arange(batch_sz, dtype=np.int32)[:, None])
                    gather_idx = match_array_sharding(completion_mask, gather_idx_np)
                    packed_mask = match_array_sharding(completion_mask, packed_mask_np)
                    packed_score = match_array_sharding(completion_mask, packed_score_np)
                    packed_non_score = non_score_reward[row_idx, gather_idx] * packed_mask
                    packed_values = old_values_masked[row_idx, gather_idx] * packed_mask
                    packed_rewards = (packed_non_score + packed_score) * packed_mask
                    whiten_fn = getattr(self.trainer, "_masked_whiten", None)
                    if bool(getattr(inner_args, "whiten_rewards", False)) and callable(whiten_fn):
                        packed_rewards = whiten_fn(packed_rewards, packed_mask, shift_mean=False) * packed_mask
                    packed_adv, packed_ret, _ = compute_adv_ret(packed_rewards, packed_values, packed_mask)
                    if bool(getattr(inner_args, "whiten_advantages", False)) and callable(whiten_fn):
                        packed_adv = whiten_fn(packed_adv, packed_mask, shift_mean=True) * packed_mask
                    flat_rows = match_array_sharding(
                        completion_mask,
                        np.concatenate(
                            [np.full(pos.size, b, dtype=np.int32) for b, pos in enumerate(active_pos) if pos.size > 0]
                        ),
                    )
                    flat_cols = match_array_sharding(
                        completion_mask,
                        np.concatenate([pos.astype(np.int32) for pos in active_pos if pos.size > 0]),
                    )
                    flat_pcols = match_array_sharding(
                        completion_mask,
                        np.concatenate(
                            [np.arange(pos.size, dtype=np.int32) for pos in active_pos if pos.size > 0]
                        ),
                    )
                    zeros_2d = jnp.zeros_like(completion_mask, dtype=jnp.float32)
                    adv_2d = zeros_2d.at[flat_rows, flat_cols].set(packed_adv[flat_rows, flat_pcols])
                    ret_2d = zeros_2d.at[flat_rows, flat_cols].set(packed_ret[flat_rows, flat_pcols])
                else:
                    adv_2d = jnp.zeros_like(completion_mask, dtype=jnp.float32)
                    ret_2d = jnp.zeros_like(completion_mask, dtype=jnp.float32)

            comp_mask_f32 = completion_mask.astype(jnp.float32)
            out: dict[str, tp.Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "completion_mask": completion_mask,
                "rewards": match_array_sharding(completion_mask, rewards_safe_np),
                "returns": ret_2d,
                "advantages": adv_2d,
                "old_values": old_values,
                "old_logps": old_logps,
                "positive_mask": positive_mask,
                "num_items_in_batch": jnp.sum(comp_mask_f32),
                "num_positive_tokens": jnp.sum(comp_mask_f32 * positive_mask[:, None]),
            }
            if lp_arr is not None:
                out["sampling_per_token_logps"] = lp_arr
            final_batch = self._gather_batch(out)
            policy_logps_for_kl = final_batch.get("old_logps")
        elif self._is_ssd():
            out = {
                "prompt_ids": prompt_ids,
                "prompt_mask": prompt_mask,
                "completion_ids": completion_ids,
                "completion_mask": completion_mask,
                "completion_attention_mask": completion_attention_mask,
            }
            final_batch = self._gather_batch(out)
        elif self._is_seq_kd():
            input_ids = jnp.concatenate([prompt_ids, completion_ids], axis=1)
            attention_mask = jnp.concatenate([prompt_mask, completion_attention_mask], axis=1)
            full_completion_mask = jnp.concatenate([jnp.zeros_like(prompt_mask), completion_mask], axis=1)
            labels = jnp.where(full_completion_mask > 0, input_ids, jnp.asarray(-100, dtype=input_ids.dtype))
            out = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            final_batch = self._gather_batch(out)
        elif self._is_on_policy_distillation():
            input_ids = jnp.concatenate([prompt_ids, completion_ids], axis=1)
            attention_mask = jnp.concatenate([prompt_mask, completion_attention_mask], axis=1)
            full_completion_mask = jnp.concatenate([jnp.zeros_like(prompt_mask), completion_mask], axis=1)
            out = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "completion_mask": full_completion_mask,
            }
            final_batch = self._gather_batch(out)
        elif self._is_gkd():
            input_ids = jnp.concatenate([prompt_ids, completion_ids], axis=1)
            attention_mask = jnp.concatenate([prompt_mask, completion_attention_mask], axis=1)
            full_completion_mask = jnp.concatenate([jnp.zeros_like(prompt_mask), completion_mask], axis=1)
            labels = jnp.where(full_completion_mask > 0, input_ids, jnp.asarray(-100, dtype=input_ids.dtype))
            out = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "prompt_ids": prompt_ids,
                "prompt_mask": prompt_mask,
                "completion_ids": completion_ids,
                "completion_mask": full_completion_mask,
                "action_mask": full_completion_mask,
                "rewards": jnp.asarray(rewards_safe_np),
            }
            final_batch = self._gather_batch(out)
        else:
            # GRPO / GMPO / GDPO / REINFORCE++ / GSPO / GFPO / RLOO / DPPO / PAPO / MiniLLM family.
            inner_args = getattr(self.trainer, "arguments", None)
            force_old_logps = bool(getattr(self.trainer, "_async_grpo_force_old_logps", False))
            steps_per_gen = max(
                1,
                int(
                    getattr(self.trainer, "steps_per_generation", None)
                    or getattr(inner_args, "steps_per_generation", None)
                    or 1
                ),
            )
            base_rows = len(episodes)
            fixed_step_rows = (
                base_rows // steps_per_gen
                if (steps_per_gen > 1 and base_rows > 0 and base_rows % steps_per_gen == 0)
                else max(1, base_rows)
            )

            grpo_prompt_ids = prompt_ids
            grpo_prompt_mask = prompt_mask
            grpo_completion_ids = completion_ids
            grpo_completion_mask = completion_mask
            grpo_completion_attention_mask = completion_attention_mask
            grpo_advantages_np = advantages_np
            grpo_rewards_safe_np = rewards_safe_np
            grpo_valid_np = loss_valid_np
            grpo_lp_arr = lp_arr
            grpo_lp_np = lp_np

            if is_train and compaction_segments > 0 and not force_old_logps:
                exp_prompt_rows: list[list[int]] = list(prompt_rows)
                exp_comp_rows: list[list[int]] = list(comp_rows)
                exp_act_rows: list[list[int]] = list(act_rows)
                exp_comp_attn_rows: list[list[int]] = list(comp_attn_rows)
                exp_advantages: list[float] = [float(x) for x in advantages_np.tolist()]
                exp_rewards: list[float] = [float(x) for x in rewards_safe_np.tolist()]
                exp_valid: list[float] = [float(x) for x in loss_valid_np.tolist()]
                exp_has_lps = has_lps and all(seg.logprobs is not None for ep in episodes for seg in ep.prior_segments)
                exp_lp_rows: list[list[float]] = [ep.logprobs or [] for ep in episodes] if exp_has_lps else []

                for ep_idx, ep in enumerate(episodes):
                    bad = masked_loss_rows[ep_idx]
                    ep_adv = float(advantages_np[ep_idx])
                    ep_rew = float(rewards_safe_np[ep_idx])
                    ep_val = float(loss_valid_np[ep_idx])
                    for seg in ep.prior_segments:
                        exp_prompt_rows.append(seg.prompt_token_ids)
                        exp_comp_rows.append(seg.completion_token_ids)
                        exp_act_rows.append([0] * len(seg.action_mask) if bad else seg.action_mask)
                        exp_comp_attn_rows.append(
                            [0] * len(seg.completion_token_ids)
                            if invalid_rows[ep_idx]
                            else [1] * len(seg.completion_token_ids)
                        )
                        exp_advantages.append(ep_adv)
                        exp_rewards.append(ep_rew)
                        exp_valid.append(ep_val)
                        if exp_has_lps:
                            exp_lp_rows.append(seg.logprobs or [])

                # Pad expanded segments up to the next exact multiple of fixed_step_rows with
                # zero-masked filler rows so every minibatch keeps identical static shape (zero
                # XLA recompilation and exact FSDP divisibility).
                rem_rows = len(exp_prompt_rows) % fixed_step_rows
                pad_rows = (fixed_step_rows - rem_rows) % fixed_step_rows
                for _ in range(pad_rows):
                    exp_prompt_rows.append([pad_id])
                    exp_comp_rows.append([])
                    exp_act_rows.append([])
                    exp_comp_attn_rows.append([])
                    exp_advantages.append(0.0)
                    exp_rewards.append(0.0)
                    exp_valid.append(0.0)
                    if exp_has_lps:
                        exp_lp_rows.append([])

                grpo_prompt_ids_np, grpo_prompt_mask_np = _pad_left_2d(
                    exp_prompt_rows, width=prompt_width, pad_value=pad_id
                )
                grpo_comp_ids_np = _pad_right_2d(exp_comp_rows, width=comp_width, pad_value=pad_id, dtype=np.int32)
                grpo_comp_mask_np = _pad_right_2d(exp_act_rows, width=comp_width, pad_value=0, dtype=np.int32)
                grpo_comp_attn_np = _pad_right_2d(exp_comp_attn_rows, width=comp_width, pad_value=0, dtype=np.int32)

                grpo_prompt_ids = self._gather_array(grpo_prompt_ids_np)
                grpo_prompt_mask = self._gather_array(grpo_prompt_mask_np)
                grpo_completion_ids = self._gather_array(grpo_comp_ids_np)
                grpo_completion_mask = self._gather_array(grpo_comp_mask_np)
                grpo_completion_attention_mask = self._gather_array(grpo_comp_attn_np)
                grpo_advantages_np = np.asarray(exp_advantages, dtype=np.float32)
                grpo_rewards_safe_np = np.asarray(exp_rewards, dtype=np.float32)
                grpo_valid_np = np.asarray(exp_valid, dtype=np.float32)
                icepop_comp_mask_np = grpo_comp_mask_np
                metrics["agent_flow/action_tokens"] = float(np.sum(grpo_comp_mask_np))
                if exp_has_lps:
                    grpo_lp_np = _pad_right_2d(exp_lp_rows, width=comp_width, pad_value=0.0, dtype=np.float32)
                    grpo_lp_arr = self._gather_array(grpo_lp_np)
                else:
                    grpo_lp_np = None
                    grpo_lp_arr = None

            if is_train and callable(getattr(self.trainer, "_store_buffered_grpo_batch", None)):
                try:
                    self.trainer._pending_grpo_step_rows = fixed_step_rows
                except AttributeError:
                    pass

            total_grpo_rows = int(grpo_prompt_ids.shape[0])
            effective_num_chunks = (
                total_grpo_rows // fixed_step_rows
                if (fixed_step_rows > 0 and total_grpo_rows % fixed_step_rows == 0)
                else 1
            )
            # When compaction appends zero-masked filler rows into a sparse tail chunk, equalize
            # the per-chunk loss denominator across all chunks of the wave so the sparse tail
            # chunk never receives an inflated gradient multiplier.
            wave_loss_denom = 0.0
            if is_train and compaction_segments > 0 and effective_num_chunks > 1:
                inner_loss_type = str(getattr(inner_args, "loss_type", "grpo") or "grpo").lower()
                if inner_loss_type in {"grpo", "sapo", "gmpo", "luspo"}:
                    total_den = float(np.sum(grpo_valid_np))
                elif inner_loss_type == "dr_grpo":
                    total_den = float(np.sum(grpo_valid_np)) * float(comp_width)
                else:
                    total_den = float(np.sum(icepop_comp_mask_np * grpo_valid_np[:, None]))
                if total_den > 0.0:
                    wave_loss_denom = max(total_den / float(effective_num_chunks), 1.0)

            out = {
                "prompt_ids": grpo_prompt_ids,
                "prompt_mask": grpo_prompt_mask,
                "completion_ids": grpo_completion_ids,
                "completion_mask": grpo_completion_mask,
                "completion_attention_mask": grpo_completion_attention_mask,
                "advantages": jnp.asarray(grpo_advantages_np),
                "environment_rewards": jnp.asarray(grpo_rewards_safe_np),
                "difficulty_weights": jnp.asarray(grpo_valid_np, dtype=jnp.float32),
                "num_items_in_batch": jnp.sum(grpo_completion_mask),
                "loss_denominator_override": jnp.asarray(wave_loss_denom, dtype=jnp.float32),
            }
            compute_state_logps = getattr(self.trainer, "compute_state_logps", None)
            has_state_scorer = callable(compute_state_logps) and state is not None
            if grpo_lp_arr is not None:
                out["sampling_per_token_logps"] = grpo_lp_arr
                if not has_state_scorer:
                    out["old_per_token_logps"] = grpo_lp_arr
                if is_train and getattr(inner_args, "esurge_importance_sampling_correction", False):
                    out["behavior_per_token_logps"] = grpo_lp_arr.astype(jnp.float32)
            elif is_train and any(
                getattr(inner_args, key, None) is not None
                for key in ("off_policy_k3_threshold", "off_policy_min_acceptance", "startup_behavior_k3_max")
            ):
                raise ValueError("AgentFlow off-policy checks require sampling log probabilities for every action.")

            needs_esurge_is = (
                bool(getattr(inner_args, "esurge_importance_sampling_correction", False)) and grpo_lp_arr is not None
            )
            reuse_span_fn = getattr(self.trainer, "_generation_reuse_span", None)
            reuse_span = int(reuse_span_fn()) if callable(reuse_span_fn) else 1
            has_context_mismatch = (
                any(
                    ep.prompt_clipped or any(seg.prompt_clipped for seg in ep.prior_segments)
                    for ep in episodes
                )
                or self.arguments.context_mode != "append"
            )
            needs_state_old_logps = is_train and (
                needs_esurge_is
                or force_old_logps
                or reuse_span > 1
                or effective_num_chunks > 1
                or (has_context_mismatch and grpo_lp_arr is not None)
            )
            full_ids_cached: jax.Array | None = None
            full_mask_cached: jax.Array | None = None
            empty_model_kwargs_cached: dict[str, tp.Any] | None = None

            def _get_full_inputs() -> tuple[jax.Array, jax.Array, dict[str, tp.Any]]:
                nonlocal full_ids_cached, full_mask_cached, empty_model_kwargs_cached
                if full_ids_cached is None:
                    from easydel.trainers.group_relative_policy_optimization.grpo_trainer import (
                        normalize_generation_model_kwargs,
                    )

                    full_ids_cached = self._gather_array(jnp.concatenate([grpo_prompt_ids, grpo_completion_ids], axis=1))
                    full_mask_cached = self._gather_array(
                        jnp.concatenate([grpo_prompt_mask, grpo_completion_attention_mask], axis=1)
                    )
                    empty_model_kwargs_cached = normalize_generation_model_kwargs(None)
                return full_ids_cached, full_mask_cached, empty_model_kwargs_cached  # type: ignore[return-value]

            def _resolve_logps_chunk_rows(total_rows: int) -> int:
                step_rows = (
                    fixed_step_rows if (fixed_step_rows > 0 and total_rows % fixed_step_rows == 0) else total_rows
                )
                cfg_chunk = getattr(inner_args, "ref_logps_chunk_size", None)
                if isinstance(cfg_chunk, int) and 0 < cfg_chunk < step_rows and step_rows % cfg_chunk == 0:
                    return cfg_chunk
                return max(1, step_rows)

            def _run_chunked_logps(
                ids_all: jax.Array,
                mask_all: jax.Array,
                call_fn: tp.Callable[[jax.Array, jax.Array], jax.Array],
            ) -> jax.Array:
                total_rows = int(ids_all.shape[0])
                chunk_rows = _resolve_logps_chunk_rows(total_rows)
                if chunk_rows >= total_rows:
                    return call_fn(ids_all, mask_all)
                parts = [
                    call_fn(ids_all[start : start + chunk_rows], mask_all[start : start + chunk_rows])
                    for start in range(0, total_rows, chunk_rows)
                ]
                return jnp.concatenate(parts, axis=0)

            if needs_state_old_logps:
                if has_state_scorer:
                    full_ids, full_mask, empty_model_kwargs = _get_full_inputs()
                    vocab_chunk = getattr(inner_args, "logprob_vocab_chunk_size", None)
                    policy_old_logps = _run_chunked_logps(
                        full_ids,
                        full_mask,
                        lambda chunk_ids, chunk_mask: compute_state_logps(
                            state,
                            chunk_ids,
                            chunk_mask,
                            empty_model_kwargs,
                            prompt_length=prompt_width,
                            logprob_vocab_chunk_size=vocab_chunk,
                        ),
                    )
                    out["old_per_token_logps"] = self._gather_array(policy_old_logps)
                elif grpo_lp_arr is not None:
                    out["old_per_token_logps"] = grpo_lp_arr
                if needs_esurge_is and "old_per_token_logps" in out:
                    is_fn = getattr(self.trainer, "_esurge_importance_sampling_ratio", None)
                    if callable(is_fn):
                        out["importance_sampling_ratio"] = is_fn(
                            out["old_per_token_logps"],
                            grpo_lp_arr,
                            grpo_completion_mask,
                        )

            beta = float(getattr(inner_args, "beta", 0.0) or 0.0)
            if beta != 0.0:
                compute_ref = getattr(self.trainer, "compute_refmodel_logps", None)
                uses_ref_bypass_fn = getattr(self.trainer, "_uses_ref_bypass_loop_core", None)
                use_ref_bypass = bool(uses_ref_bypass_fn()) if callable(uses_ref_bypass_fn) else False
                ref_state = state if use_ref_bypass else getattr(self.trainer, "ref_state", None)
                if callable(compute_ref) and ref_state is not None:
                    full_ids, full_mask, empty_model_kwargs = _get_full_inputs()
                    call_ref = getattr(self.trainer, "_call_compute_refmodel_logps", None)
                    prompt_len = int(grpo_prompt_ids.shape[1])

                    def _call_ref_chunk(chunk_ids: jax.Array, chunk_mask: jax.Array) -> jax.Array:
                        if callable(call_ref):
                            try:
                                return call_ref(
                                    ref_state.graphstate,
                                    ref_state.graphother,
                                    chunk_ids,
                                    chunk_mask,
                                    empty_model_kwargs,
                                    prompt_length=prompt_len,
                                )
                            except ValueError as exc:
                                if "pjit does not support kwargs" not in str(exc):
                                    raise
                        return compute_ref(
                            ref_state.graphstate,
                            ref_state.graphother,
                            chunk_ids,
                            chunk_mask,
                            empty_model_kwargs,
                        )

                    ref_logps = _run_chunked_logps(full_ids, full_mask, _call_ref_chunk)
                    if ref_logps.shape[1] == full_ids.shape[1]:
                        ref_logps = ref_logps[:, prompt_len:]
                    out["ref_per_token_logps"] = self._gather_array(ref_logps)
                elif grpo_lp_arr is not None:
                    out["ref_per_token_logps"] = grpo_lp_arr
                else:
                    out["ref_per_token_logps"] = jnp.zeros_like(grpo_completion_ids, dtype=jnp.float32)

            final_batch = self._gather_batch(out)
            ref_logps_for_kl = final_batch.get("ref_per_token_logps")
            policy_logps_for_kl = final_batch.get("old_per_token_logps")
            if policy_logps_for_kl is None:
                policy_logps_for_kl = grpo_lp_np

        icepop_active_ratios: np.ndarray | None = None
        is_ratio_val = final_batch.get("importance_sampling_ratio")
        if is_ratio_val is not None:
            # Compute on all hosts unconditionally (final_batch is already gathered) so metrics match across ranks.
            is_ratio_np = to_host_numpy(is_ratio_val)
            icepop_active_ratios, ratio_mean, ratio_max, masked_frac = compute_icepop_active_ratios(
                is_ratio_np,
                icepop_comp_mask_np,
            )
            metrics["agent_flow/icepop_ratio_mean"] = ratio_mean
            metrics["agent_flow/icepop_ratio_max"] = ratio_max
            metrics["agent_flow/icepop_masked_frac"] = masked_frac
            metrics["rl/icepop_ratio_mean"] = ratio_mean
            metrics["rl/icepop_ratio_max"] = ratio_max
            metrics["rl/icepop_masked_frac"] = masked_frac

        num_primary = len(episodes)
        telemetry_policy_logps = (
            policy_logps_for_kl[:num_primary]
            if (
                policy_logps_for_kl is not None
                and hasattr(policy_logps_for_kl, "shape")
                and int(policy_logps_for_kl.shape[0]) > num_primary
            )
            else policy_logps_for_kl
        )
        telemetry_ref_logps = (
            ref_logps_for_kl[:num_primary]
            if (
                ref_logps_for_kl is not None
                and hasattr(ref_logps_for_kl, "shape")
                and int(ref_logps_for_kl.shape[0]) > num_primary
            )
            else ref_logps_for_kl
        )

        self._log_eyvan_agent_flow_telemetry(
            episodes=episodes,
            rewards_np=rewards_np,
            advantages_np=advantages_np,
            comp_mask_np=comp_mask_np,
            ep_action_tokens=ep_action_tokens,
            ep_obs_tokens=ep_obs_tokens,
            ep_truncated=ep_truncated,
            state=state,
            is_train=is_train,
            policy_logps=telemetry_policy_logps,
            ref_logps=telemetry_ref_logps,
            icepop_active_ratios=icepop_active_ratios,
        )

        return final_batch, metrics

    def _log_eyvan_agent_flow_telemetry(
        self,
        *,
        episodes: list[AgentFlowEpisode],
        rewards_np: np.ndarray,
        advantages_np: np.ndarray,
        comp_mask_np: np.ndarray,
        ep_action_tokens: list[int],
        ep_obs_tokens: list[int],
        ep_truncated: list[bool],
        state: tp.Any,
        is_train: bool,
        policy_logps: tp.Any = None,
        ref_logps: tp.Any = None,
        icepop_active_ratios: np.ndarray | None = None,
    ) -> None:
        """Emit AgentFlow telemetry via the unified :meth:`BaseTrainer.track_agentic_episodes` foundation."""
        if not episodes:
            return
        cur_step = extract_step(state, fallback=0)
        raw_pv = getattr(self.trainer, "_async_rollout_policy_version", None)
        if raw_pv is None and state is not None:
            raw_pv = getattr(state, "policy_step", None)
        policy_version = max(0, int(raw_pv)) if raw_pv is not None else cur_step
        env_name = getattr(self, "_eyvan_env_name", None) or resolve_env_name(
            getattr(self, "_env_spec", None),
            fallback="agent_flow",
        )

        prompt_cache: dict[int, str] = {}
        tracked: list[TrackedEpisode] = []
        for idx, ep in enumerate(episodes):
            p_idx = int(ep.prompt_index)
            if p_idx not in prompt_cache:
                if ep.prompt_token_ids:
                    prompt_cache[p_idx] = self._decode_ids(ep.prompt_token_ids)
                elif ep.turns:
                    prompt_cache[p_idx] = ep.turns[0].prompt_text
                else:
                    prompt_cache[p_idx] = ""
            ep_reward = float(ep.episode_reward)
            finite_step_rewards = [float(r) for r in ep.step_rewards if math.isfinite(float(r))]
            mean_turn_reward = float(sum(finite_step_rewards) / len(finite_step_rewards)) if finite_step_rewards else 0.0
            turns = tuple(
                TrackedTurn(
                    reward=float(t.reward),
                    action_text=t.action_text,
                    action_tokens=len(t.action_token_ids),
                    obs_tokens=len(t.observation_token_ids),
                    terminated=bool(t.terminated),
                    truncated=bool(t.truncated),
                    mean_logprob=(float(np.mean(np.asarray(t.logprobs, dtype=np.float64))) if t.logprobs else None),
                )
                for t in ep.turns
            )
            tracked.append(
                TrackedEpisode(
                    reward=ep_reward,
                    turns=turns,
                    num_steps=len(ep.turns),
                    action_tokens=ep_action_tokens[idx],
                    truncated=bool(ep_truncated[idx]),
                    success=bool((not ep.env_error) and math.isfinite(ep_reward) and ep_reward > 0.0),
                    env=env_name,
                    group_key=f"p{p_idx}",
                    episode_id=f"s{cur_step}-p{ep.prompt_index}-g{ep.group_id}",
                    prompt_text=prompt_cache[p_idx],
                    response_text=_format_agent_flow_transcript(ep, decode_ids=self._decode_ids),
                    extra={
                        "action_tokens": float(ep_action_tokens[idx]),
                        "obs_tokens": float(ep_obs_tokens[idx]),
                        "truncated": 1.0 if ep_truncated[idx] else 0.0,
                        "env_error": 1.0 if ep.env_error else 0.0,
                        "prompt_clipped": 1.0 if ep.prompt_clipped else 0.0,
                        "mean_turn_reward": mean_turn_reward,
                    },
                )
            )

        track_fn = getattr(self.trainer, "track_agentic_episodes", None)
        payload = dict(
            step=cur_step,
            is_train=is_train,
            env_name=env_name,
            policy_version=policy_version,
            advantages=advantages_np,
            comp_mask=comp_mask_np,
            policy_logps=policy_logps,
            ref_logps=ref_logps,
            reward_dist_values=rewards_np,
            length_dist_key="rl/action_tokens_dist",
            icepop_active_ratios=icepop_active_ratios,
        )
        if callable(track_fn):
            track_fn(tracked, **payload)
        else:
            self.tracker.log_agentic_episodes(tracked, **payload)

    def _decode_ids_raw(self, ids: list[int]) -> str:
        """Decode token IDs keeping structural special tokens (e.g. ``<think>``, ``<tool_call>``) intact."""
        tok = getattr(self.trainer, "processing_class", None)
        if tok is None:
            return "".join(chr(max(32, min(126, int(i)))) for i in ids)
        try:
            text = str(tok.decode(ids, skip_special_tokens=False))
        except TypeError:
            text = str(tok.decode(ids))
        eos = self._resolve_special_token_str("eos_token")
        if eos and text.endswith(eos):
            text = text[: -len(eos)]
        return text

    def _parse_harness_turn_output(
        self,
        raw_text: str,
        token_ids: list[int],
        logprobs: list[float] | None,
    ) -> tp.Any:
        """Convert raw model output into a :class:`GatewayTurnOutput` with parsed thinking and tool calls."""
        from easydel.environments.harnesses import GatewayTurnOutput

        reasoning_text: str | None = None
        visible = raw_text
        # Handle both explicit <think>...</think> and prompt-prefilled ... </think> (Qwen3.5/3.8 templates).
        m_full = re.search(r"<think>(.*?)</think>", visible, flags=re.DOTALL)
        if m_full is not None:
            reasoning_text = m_full.group(1).strip()
            visible = (visible[: m_full.start()] + visible[m_full.end() :]).strip()
        elif "</think>" in visible:
            head, tail = visible.split("</think>", 1)
            reasoning_text = head.removeprefix("<think>").strip()
            visible = tail.strip()

        tool_calls: list[dict[str, tp.Any]] = []

        def _parse_tc_block(block: str) -> dict[str, tp.Any] | None:
            body = block.strip()
            # 1) Qwen3.5/3.8 XML format: <function=name><parameter=k>v</parameter></function>
            fn_m = re.search(r"<function=([^>\s]+)>(.*?)</function>", body, flags=re.DOTALL)
            if fn_m is not None:
                fn_name = fn_m.group(1).strip()
                fn_body = fn_m.group(2)
                args_dict: dict[str, tp.Any] = {}
                for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", fn_body, flags=re.DOTALL):
                    pkey = pm.group(1).strip()
                    pval = pm.group(2).strip()
                    try:
                        args_dict[pkey] = json.loads(pval)
                    except Exception:
                        args_dict[pkey] = pval
                return {
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                }
            # 2) Hermes / OpenAI JSON format: {"name": ..., "arguments": ...}
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and "name" in obj:
                    raw_args = obj.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    return {"type": "function", "function": {"name": str(obj["name"]), "arguments": args_str}}
            except Exception:
                pass
            return None

        spans_to_remove: list[tuple[int, int]] = []
        for tc_m in re.finditer(r"<tool_call>(.*?)</tool_call>", visible, flags=re.DOTALL):
            parsed = _parse_tc_block(tc_m.group(1))
            if parsed is not None:
                tool_calls.append(parsed)
                spans_to_remove.append((tc_m.start(), tc_m.end()))
        if spans_to_remove:
            chunks: list[str] = []
            cur = 0
            for s, e in spans_to_remove:
                chunks.append(visible[cur:s])
                cur = e
            chunks.append(visible[cur:])
            visible = "".join(chunks).strip()

        return GatewayTurnOutput(
            token_ids=token_ids,
            text=visible,
            reasoning_text=reasoning_text,
            tool_calls=tool_calls or None,
            logprobs=logprobs,
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    def _encode_harness_messages(
        self,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
    ) -> list[int]:
        """Tokenize harness messages using the model's chat template without duplicating system preambles on deltas."""
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if not callable(apply_fn):
            text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
            return self._encode_text(text)

        # Initial prompt turn (tools passed, or messages starts with system/user conversation root).
        if tools is not None or (messages and messages[0].get("role") == "system"):
            rendered = str(
                self._apply_chat_template(
                    apply_fn,
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                    tools=tools,
                )
            )
            return self._encode_text(rendered)

        # Continuation delta (e.g. tool / user response messages): diff against a sentinel prefix so
        # chat templates with default system prompts never re-inject a system block mid-trajectory.
        prefix_msgs: list[dict[str, tp.Any]] = [
            {"role": "system", "content": ""},
            {"role": "user", "content": _TEMPLATE_PROBE},
            {"role": "assistant", "content": _TEMPLATE_PROBE},
        ]
        try:
            ct_kwargs = self._resolve_chat_template_kwargs()
            cache_key = (
                id(tok),
                getattr(tok, "chat_template", None),
                tuple(sorted((str(k), repr(v)) for k, v in (ct_kwargs or {}).items())),
            )
            sentinel_cache = getattr(self, "_harness_template_sentinel_cache", None)
            if sentinel_cache is None:
                sentinel_cache = {}
                self._harness_template_sentinel_cache = sentinel_cache
            base = sentinel_cache.get(cache_key)
            if base is None:
                base = str(self._apply_chat_template(apply_fn, prefix_msgs, tokenize=False, add_generation_prompt=False))
                if len(sentinel_cache) >= 128:
                    sentinel_cache.pop(next(iter(sentinel_cache)))
                sentinel_cache[cache_key] = base
            full = str(
                self._apply_chat_template(
                    apply_fn,
                    [*prefix_msgs, *messages],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            if full.startswith(base):
                return self._encode_text(full[len(base) :])
        except Exception:
            pass
        rendered = str(self._apply_chat_template(apply_fn, list(messages), tokenize=False, add_generation_prompt=True))
        return self._encode_text(rendered)

    def _run_single_harness_episode(
        self,
        env: tp.Any,
        p_idx: int,
        grp_id: int,
        task: dict[str, tp.Any],
        *,
        idx: int = 0,
        stop_event: threading.Event | None = None,
    ) -> AgentFlowEpisode:
        """Execute one ``HarnessEnvironment`` episode and reconstruct its TITO multi-turn trajectory."""
        if stop_event is not None and stop_event.is_set():
            return AgentFlowEpisode(
                prompt_index=p_idx,
                group_id=grp_id,
                prompt_token_ids=self._encode_text(str(task.get("prompt", ""))),
                completion_token_ids=[],
                action_mask=[],
                step_rewards=[0.0],
                episode_reward=0.0,
                turns=(),
                logprobs=[],
                env_error=True,
                error_reason="straggler_cutoff",
            )
        try:
            r0 = env.reset()
            if r0.info.get("env_error") or (stop_event is not None and stop_event.is_set()):
                reset_reason = (
                    "straggler_cutoff"
                    if (stop_event is not None and stop_event.is_set() and not r0.info.get("env_error"))
                    else str(r0.info.get("error_reason") or "reset_error")
                )
                return AgentFlowEpisode(
                    prompt_index=p_idx,
                    group_id=grp_id,
                    prompt_token_ids=self._encode_text(str(task.get("prompt", ""))),
                    completion_token_ids=[],
                    action_mask=[],
                    step_rewards=[0.0],
                    episode_reward=0.0,
                    turns=(),
                    logprobs=[],
                    env_error=True,
                    error_reason=reset_reason,
                )
            step_res = env.step("")
            trajs = list(getattr(env, "last_trajectories", ()))
            env_err = bool(step_res.info.get("env_error")) or not trajs
            if env_err:
                step_reason = step_res.info.get("error_reason")
                if not step_reason:
                    if stop_event is not None and stop_event.is_set():
                        step_reason = "straggler_cutoff"
                    elif step_res.info.get("harness_timed_out"):
                        step_reason = "harness_timeout"
                    else:
                        step_reason = "env_error"
                return AgentFlowEpisode(
                    prompt_index=p_idx,
                    group_id=grp_id,
                    prompt_token_ids=self._encode_text(str(task.get("prompt", ""))),
                    completion_token_ids=[],
                    action_mask=[],
                    step_rewards=[0.0],
                    episode_reward=0.0,
                    turns=(),
                    logprobs=[],
                    env_error=True,
                    error_reason=str(step_reason),
                )
            prompt_w, _ = self._resolve_widths()

            def _split_tito_trajectory(
                t: tp.Any,
            ) -> tuple[list[int], list[int], list[int], list[float] | None, bool]:
                ids_all = [int(tok) for tok in np.asarray(t.input_ids).tolist()]
                amask_all = [int(bool(m)) for m in np.asarray(t.action_mask).tolist()]
                lps_all = (
                    [float(x) for x in np.asarray(t.behavior_logps).tolist()] if t.behavior_logps is not None else None
                )
                first_act = next((i for i, m in enumerate(amask_all) if m), len(ids_all))
                p_ids = ids_all[:first_act]
                p_clipped = len(p_ids) > prompt_w
                if p_clipped:
                    p_ids = p_ids[-prompt_w:]
                c_ids = ids_all[first_act:]
                c_amask = amask_all[first_act:]
                c_lps = lps_all[first_act:] if lps_all is not None else None
                return p_ids, c_ids, c_amask, c_lps, p_clipped

            prior_segments: list[AgentFlowCompactedSegment] = []
            all_turns: list[AgentFlowTurn] = []
            for seg_idx, prior_traj in enumerate(trajs[:-1]):
                seg_p_ids, seg_c_ids, seg_c_amask, seg_c_lps, seg_p_clipped = _split_tito_trajectory(prior_traj)
                if not any(seg_c_amask):
                    continue
                prior_segments.append(
                    AgentFlowCompactedSegment(
                        prompt_token_ids=seg_p_ids,
                        completion_token_ids=seg_c_ids,
                        action_mask=seg_c_amask,
                        logprobs=seg_c_lps,
                        prompt_clipped=seg_p_clipped,
                        segment_index=seg_idx,
                    )
                )
                seg_turns = _reconstruct_turns_from_tito(
                    prompt_ids=seg_p_ids,
                    comp_ids=seg_c_ids,
                    comp_amask=seg_c_amask,
                    comp_lps=seg_c_lps,
                    final_reward=0.0,
                    decode_ids=self._decode_ids,
                    truncated=False,
                )
                for turn_item in seg_turns:
                    all_turns.append(
                        dataclasses.replace(turn_item, turn_index=len(all_turns), terminated=False, truncated=False)
                    )

            prompt_ids, comp_ids, comp_amask, comp_lps, prompt_clipped = _split_tito_trajectory(trajs[-1])
            final_turns = _reconstruct_turns_from_tito(
                prompt_ids=prompt_ids,
                comp_ids=comp_ids,
                comp_amask=comp_amask,
                comp_lps=comp_lps,
                final_reward=float(step_res.reward),
                decode_ids=self._decode_ids,
                truncated=bool(getattr(step_res, "truncated", False)),
            )
            for turn_item in final_turns:
                all_turns.append(dataclasses.replace(turn_item, turn_index=len(all_turns)))
            turns = tuple(all_turns)
            return AgentFlowEpisode(
                prompt_index=p_idx,
                group_id=grp_id,
                prompt_token_ids=prompt_ids,
                completion_token_ids=comp_ids,
                action_mask=comp_amask,
                step_rewards=[float(t.reward) for t in turns] if turns else [float(step_res.reward)],
                episode_reward=float(step_res.reward),
                turns=turns,
                logprobs=comp_lps,
                env_error=False,
                prompt_clipped=prompt_clipped,
                prior_segments=tuple(prior_segments),
            )
        except Exception as exc:
            logger.warning("Harness episode %d failed (%s): %s", idx, type(exc).__name__, exc)
            return AgentFlowEpisode(
                prompt_index=p_idx,
                group_id=grp_id,
                prompt_token_ids=self._encode_text(str(task.get("prompt", ""))),
                completion_token_ids=[],
                action_mask=[],
                step_rewards=[0.0],
                episode_reward=0.0,
                turns=(),
                logprobs=[],
                env_error=True,
                error_reason=type(exc).__name__,
            )

    def _collect_harness_episodes_continuous_esurge(
        self,
        state: tp.Any,
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
        *,
        target_num_groups: int,
        group_size: int,
        prefer_informative: bool,
    ) -> tuple[list[AgentFlowEpisode], dict[str, float]]:
        """Run concurrent heterogeneous episodes directly against live continuous-batching eSurge.

        Delegates engine lifecycle, per-turn timeouts, straggler cutoff timers, TITO HTTP gateway
        management, draining, and multi-host ZMQ leader/worker coordination to the shared
        :class:`~easydel.trainers._shared.continuous_rollout.ContinuousRolloutSession` runtime.
        """
        from easydel.trainers._shared import continuous_rollout, esurge_generation

        inner_args = getattr(self.trainer, "arguments", None) or self.arguments
        processor = getattr(self.trainer, "processing_class", None)
        p_w, c_w = self._resolve_widths()
        total_bound = max(1, p_w + c_w)
        pad_id = self._resolve_pad_token_id()
        default_turn_cap = self._resolve_turn_max_new_tokens(p_w) or c_w
        eff_group_size = max(1, int(group_size))

        get_rollout_esurge_fn = getattr(self.trainer, "get_rollout_esurge", None)
        if callable(get_rollout_esurge_fn):
            esurge = get_rollout_esurge_fn(
                state=state,
                processor=processor,
                prompt_len=p_w,
                max_new_tokens=default_turn_cap,
            )
        else:
            esurge_kwargs = esurge_generation.engine_kwargs(
                inner_args,
                processor=processor,
                prompt_len=p_w,
                max_new_tokens=default_turn_cap,
            )
            esurge = state.model.get_esurge(**esurge_kwargs)
        self._rollout_call_count += 1

        resolve_sp_fn = getattr(self.trainer, "resolve_rollout_sampling_params", None)
        if callable(resolve_sp_fn):
            base_sampling_params = resolve_sp_fn(
                config_overrides={"num_return_sequences": 1},
                require_logprobs=True,
                detokenize=False,
            )
        else:
            base_sampling_params = esurge_generation.resolve_sampling(
                inner_args,
                overrides={"num_return_sequences": 1},
            )
            if base_sampling_params.logprobs is None:
                base_sampling_params.logprobs = 0
            if not getattr(base_sampling_params, "stop", None):
                base_sampling_params.detokenize = False

        def _serialize_wave(pair: tuple[list[AgentFlowEpisode], dict[str, float]]) -> bytes:
            eps, meta = pair
            return json.dumps(
                {
                    "episodes": json.loads(_serialize_episodes(eps).decode("utf-8")),
                    "meta": meta,
                },
                ensure_ascii=False,
            ).encode("utf-8")

        def _deserialize_wave(raw: bytes) -> tuple[list[AgentFlowEpisode], dict[str, float]]:
            if not raw:
                return [], {}
            parsed = json.loads(raw.decode("utf-8"))
            ep_bytes = json.dumps(parsed.get("episodes") or [], ensure_ascii=False).encode("utf-8")
            return _deserialize_episodes(ep_bytes), dict(parsed.get("meta") or {})

        def _leader_collect() -> tuple[list[AgentFlowEpisode], dict[str, float]]:
            turn_timeout_s = getattr(self.arguments, "turn_timeout_seconds", None)
            if turn_timeout_s is None:
                turn_timeout_s = getattr(inner_args, "turn_timeout_seconds", None)
            cutoff_ratio = getattr(self.arguments, "straggler_cutoff_ratio", None)
            if cutoff_ratio is None:
                cutoff_ratio = getattr(inner_args, "straggler_cutoff_ratio", None)
            grace_s = getattr(self.arguments, "straggler_grace_seconds", None)
            if grace_s is None:
                grace_s = getattr(inner_args, "straggler_grace_seconds", 15.0)

            session = continuous_rollout.ContinuousRolloutSession(
                esurge=esurge,
                base_sampling_params=base_sampling_params,
                pad_token_id=pad_id,
                total_length_bound=total_bound,
                turn_timeout_seconds=turn_timeout_s,
                straggler_cutoff_ratio=cutoff_ratio,
                straggler_grace_seconds=float(grace_s or 0.0),
                decode_raw_fn=self._decode_ids_raw,
                decode_fn=self._decode_ids,
                resolve_turn_max_tokens_fn=self._resolve_turn_max_new_tokens,
                request_prefix="af-turn",
            )

            num_jobs = len(jobs)
            envs: list[tp.Any] = [None] * num_jobs
            finished_ep_indices: set[int] = set()
            completed_by_prompt: dict[int, list[AgentFlowEpisode]] = {}
            group_completion_order: dict[int, int] = {}

            def _close_unfinished_envs() -> None:
                with session.state_lock:
                    unfinished = [
                        envs[i] for i in range(num_jobs) if i not in finished_ep_indices and envs[i] is not None
                    ]
                for env_obj in unfinished:
                    self._safe_close_env(env_obj)

            def _step_generate(
                context_tokens: list[int],
                _prompt_text: str,
                _turn_index: int,
            ) -> tuple[list[int], str, list[float] | None]:
                turn = session.generate_raw(context_tokens)
                return turn.token_ids, turn.text, turn.logprobs

            try:
                for idx, (_p_idx, _grp_id, task) in enumerate(jobs):
                    envs[idx] = self._instantiate_env(task)

                is_gateway_env = [continuous_rollout.is_gateway_environment(env) for env in envs]
                compaction_limit = (
                    total_bound if bool(getattr(self.arguments, "allow_harness_compaction", True)) else None
                )
                session.start_tito_gateway(
                    envs,
                    parse_output_fn=self._parse_harness_turn_output,
                    encode_messages_fn=self._encode_harness_messages,
                    model_name=str(getattr(self.arguments, "model_name", None) or "easydel-rl-policy"),
                    max_context_tokens=compaction_limit,
                )

                def _run_one(idx: int) -> AgentFlowEpisode:
                    p_idx, grp_id, task = jobs[idx]
                    if is_gateway_env[idx]:
                        ep = self._run_single_harness_episode(
                            envs[idx],
                            p_idx,
                            grp_id,
                            task,
                            idx=idx,
                            stop_event=session.stop_event,
                        )
                    else:
                        ep = self._run_episode(
                            state,
                            task,
                            p_idx,
                            grp_id,
                            generate_turn_cb=_step_generate,
                            env=envs[idx],
                            close_env=False,
                            stop_event=session.stop_event,
                        )
                    should_cut_reason: str | None = None
                    with session.state_lock:
                        finished_ep_indices.add(idx)
                        done_now = len(finished_ep_indices)
                        grp_list = completed_by_prompt.setdefault(p_idx, [])
                        grp_list.append(ep)
                        if len(grp_list) >= eff_group_size and p_idx not in group_completion_order:
                            group_completion_order[p_idx] = len(group_completion_order)
                            if not session.stop_event.is_set():
                                ready_groups = 0
                                for g_eps in completed_by_prompt.values():
                                    if len(g_eps) < eff_group_size:
                                        continue
                                    if prefer_informative:
                                        if _is_informative_group(g_eps)[0]:
                                            ready_groups += 1
                                    else:
                                        if any((not e.env_error) for e in g_eps):
                                            ready_groups += 1
                                if ready_groups >= target_num_groups and done_now < num_jobs:
                                    should_cut_reason = f"reached {ready_groups}/{target_num_groups} ready groups"
                    if should_cut_reason is not None:
                        session.trigger_cutoff(
                            should_cut_reason,
                            unfinished_count=max(0, num_jobs - done_now),
                            extra_cleanup=_close_unfinished_envs,
                        )
                    else:
                        session.arm_straggler_cutoff(
                            done_now,
                            num_jobs,
                            extra_cleanup=_close_unfinished_envs,
                            unfinished_count_fn=lambda: max(0, num_jobs - len(finished_ep_indices)),
                        )
                    return ep

                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    ep_futs = [pool.submit(_run_one, idx) for idx in range(num_jobs)]
                    collected = [fut.result() for fut in ep_futs]
            except BaseException:
                session.trigger_cutoff(
                    "exception",
                    unfinished_count=max(0, num_jobs - len(finished_ep_indices)),
                    extra_cleanup=_close_unfinished_envs,
                )
                raise
            finally:
                session.drain_and_close()
                for env in envs:
                    if env is not None:
                        self._safe_close_env(env)

            exclude_trunc_sel = bool(
                getattr(inner_args, "mask_truncated_completions", False)
                or getattr(inner_args, "exclude_truncated_from_advantage", False)
            )
            _, sel_comp_width = self._resolve_widths()
            selected, sel_metrics = select_target_episode_groups(
                collected,
                target_num_groups=target_num_groups,
                group_size=eff_group_size,
                prefer_informative=prefer_informative,
                completion_order=group_completion_order,
                exclude_truncated=exclude_trunc_sel,
                max_comp_width=sel_comp_width,
            )
            sel_metrics.update(session.metrics("agent_flow"))
            return selected, sel_metrics

        return continuous_rollout.run_coordinated_esurge_session(
            esurge,
            leader_fn=_leader_collect,
            serialize_fn=_serialize_wave,
            deserialize_fn=_deserialize_wave,
        )

    def _collect_harness_episodes_host0(
        self,
        envs: list[tp.Any],
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
        gen_batch_cb: tp.Callable[
            [list[list[int]], list[str], int],
            list[tuple[list[int], str, list[float] | None]],
        ],
    ) -> list[AgentFlowEpisode]:
        """Run concurrent ``HarnessEnvironment`` episodes through a micro-batching TITO HTTP gateway.

        All active CLI harness processes run concurrently inside ``ThreadPoolExecutor``. Whenever
        harnesses POST LLM turn requests to the intercepting :class:`HarnessTITOGateway`, their
        context token lists are micro-batched on Host 0 and dispatched in a single batched SPMD
        ``gen_batch_cb`` call across all TPU/GPU hosts.
        """
        from easydel.environments.harnesses import HarnessTITOGateway
        from easydel.trainers._shared.continuous_rollout import env_uses_container

        num_jobs = len(jobs)
        pending_q: queue.Queue[tuple[list[int], concurrent.futures.Future[tp.Any]] | None] = queue.Queue()
        active_lock = threading.Lock()
        remaining_episodes = num_jobs
        turn_counter = 0

        def _gw_generate(
            context_tokens: list[int],
            _messages: list[dict[str, tp.Any]],
            _tools: list[dict[str, tp.Any]] | None,
        ) -> tp.Any:
            fut: concurrent.futures.Future[tp.Any] = concurrent.futures.Future()
            pending_q.put((list(context_tokens), fut))
            return fut.result()

        uses_container = any(env_uses_container(env) for env in envs)
        bind_host = "0.0.0.0" if uses_container else "127.0.0.1"
        adv_host: str | None = None
        if uses_container:
            import socket as _socket

            try:
                adv_host = _socket.gethostbyname(_socket.gethostname())
            except Exception:
                adv_host = "host.docker.internal"

        p_w, c_w = self._resolve_widths()
        total_bound = max(1, p_w + c_w)
        compaction_limit = total_bound if bool(getattr(self.arguments, "allow_harness_compaction", True)) else None
        gateway = HarnessTITOGateway(
            generate_fn=_gw_generate,
            encode_messages_fn=self._encode_harness_messages,
            model_name=str(getattr(self.arguments, "model_name", None) or "easydel-rl-policy"),
            host=bind_host,
            advertise_host=adv_host,
            max_context_tokens=compaction_limit,
        ).start()

        for env in envs:
            if getattr(env, "_gateway", None) is None:
                env._gateway = gateway

        def _run_one(idx: int) -> AgentFlowEpisode:
            nonlocal remaining_episodes
            p_idx, grp_id, task = jobs[idx]
            try:
                return self._run_single_harness_episode(envs[idx], p_idx, grp_id, task, idx=idx)
            finally:
                with active_lock:
                    remaining_episodes -= 1
                    if remaining_episodes <= 0:
                        pending_q.put(None)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                ep_futs = [pool.submit(_run_one, idx) for idx in range(num_jobs)]

                # Micro-batching SPMD dispatch loop on Host 0's main thread.
                while True:
                    with active_lock:
                        rem = remaining_episodes
                    if rem <= 0 and pending_q.empty():
                        break
                    try:
                        first = pending_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if first is None:
                        continue

                    batch_items = [first]
                    # Coalesce concurrent harness HTTP turns arriving within the window so fast tool calls
                    # (pytest/sqlite/workspace setup) join the same batched eSurge call; breaks immediately once
                    # all active episodes have posted.
                    coalesce_s = 2.0 if turn_counter == 0 else 1.0
                    deadline = time.monotonic() + coalesce_s
                    while True:
                        with active_lock:
                            target = remaining_episodes
                        if len(batch_items) >= max(1, target):
                            break
                        left = deadline - time.monotonic()
                        if left <= 0:
                            break
                        try:
                            nxt = pending_q.get(timeout=min(0.05, left))
                            if nxt is not None:
                                batch_items.append(nxt)
                        except queue.Empty:
                            continue

                    ctx_ids_batch = [item[0] for item in batch_items]
                    ctx_txt_batch = [self._decode_ids(ids) for ids in ctx_ids_batch]
                    try:
                        raw_outs = gen_batch_cb(ctx_ids_batch, ctx_txt_batch, turn_counter)
                        turn_counter += 1
                    except BaseException as exc:
                        for _, fut in batch_items:
                            if not fut.done():
                                fut.set_exception(exc)
                        raise
                    for (_, fut), (tok_ids, _decoded_txt, lps) in zip(batch_items, raw_outs, strict=True):
                        if not fut.done():
                            raw_txt = self._decode_ids_raw(tok_ids)
                            fut.set_result(self._parse_harness_turn_output(raw_txt, tok_ids, lps))

                return [fut.result() for fut in ep_futs]
        finally:
            gateway.close()

    def _collect_episodes_multihost(
        self,
        state: tp.Any,
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
    ) -> list[AgentFlowEpisode]:
        """Coordinate multi-host episode collection so all hosts enter SPMD ``rollout()`` in deterministic lockstep.

        Host 0 owns all environment instances (running ``env.reset()`` / ``env.step()`` concurrently when
        ``workers > 1``) and broadcasts batched turn prompts to worker hosts via ``broadcast_one_to_all`` so every
        host invokes :meth:`_default_generate_turns_batch` in identical SPMD lockstep. Completed episodes are
        serialized and broadcast back to all hosts so every host builds identical training batches.
        """
        from jax.experimental import multihost_utils

        def _bcast(arr: np.ndarray) -> np.ndarray:
            return np.asarray(multihost_utils.broadcast_one_to_all(arr))

        if jax.process_index() != 0:
            while True:
                ctrl = _bcast(np.zeros((4,), dtype=np.int32))
                op, dim_a, dim_b, turn_idx = int(ctrl[0]), int(ctrl[1]), int(ctrl[2]), int(ctrl[3])
                if op == 1:
                    ids_list = _bcast(np.zeros((dim_b,), dtype=np.int32)).tolist() if dim_b > 0 else []
                    self._default_generate_turn(state, ids_list, self._decode_ids(ids_list), turn_idx)
                    multihost_utils.sync_global_devices(f"agent_flow_post_turn_{turn_idx}")
                elif op == 2:
                    ids_2d = _bcast(np.zeros((dim_a, dim_b), dtype=np.int32))
                    lens_1d = _bcast(np.zeros((dim_a,), dtype=np.int32))
                    batch_ids = [ids_2d[i, : int(lens_1d[i])].tolist() for i in range(dim_a)]
                    batch_txts = [self._decode_ids(r) for r in batch_ids]
                    self._default_generate_turns_batch(state, batch_ids, batch_txts, turn_idx)
                    multihost_utils.sync_global_devices(f"agent_flow_post_turn_batch_{turn_idx}")
                elif op == 0:
                    payload_len = int(_bcast(np.zeros((1,), dtype=np.int32))[0])
                    payload = _bcast(np.zeros((payload_len,), dtype=np.uint8)).tobytes() if payload_len > 0 else b"[]"
                    return _deserialize_episodes(payload)
                else:
                    err_len = int(_bcast(np.zeros((1,), dtype=np.int32))[0])
                    err_msg = (
                        _bcast(np.zeros((err_len,), dtype=np.uint8)).tobytes().decode("utf-8", errors="replace")
                        if err_len > 0
                        else "host 0 episode collection failed"
                    )
                    raise RuntimeError(f"AgentFlow multi-host rollout aborted on host 0: {err_msg}")

        workers_in_turn = False

        def _synced_generate_turn(
            p_ids: list[int],
            p_txt: str,
            t_idx: int,
        ) -> tuple[list[int], str, list[float] | None]:
            nonlocal workers_in_turn
            ids_np = np.asarray(p_ids, dtype=np.int32).reshape(-1)
            with self._rollout_lock:
                _bcast(np.asarray([1, 1, int(ids_np.size), int(t_idx)], dtype=np.int32))
                if ids_np.size > 0:
                    _bcast(ids_np)
                workers_in_turn = True
                result = self._default_generate_turn(state, ids_np.tolist(), p_txt, int(t_idx))
                multihost_utils.sync_global_devices(f"agent_flow_post_turn_{int(t_idx)}")
                workers_in_turn = False
                return result

        def _synced_generate_turns_batch(
            batch_ids: list[list[int]],
            batch_txts: list[str],
            t_idx: int,
        ) -> list[tuple[list[int], str, list[float] | None]]:
            nonlocal workers_in_turn
            if not batch_ids:
                return []
            pad_id = self._resolve_pad_token_id()
            n_rows = len(batch_ids)
            max_len = max(max(len(r), 1) for r in batch_ids)
            ids_2d = np.full((n_rows, max_len), pad_id, dtype=np.int32)
            lens_1d = np.zeros((n_rows,), dtype=np.int32)
            for i, row in enumerate(batch_ids):
                lens_1d[i] = len(row)
                if row:
                    ids_2d[i, : len(row)] = row
            with self._rollout_lock:
                _bcast(np.asarray([2, n_rows, max_len, int(t_idx)], dtype=np.int32))
                _bcast(ids_2d)
                _bcast(lens_1d)
                workers_in_turn = True
                results = self._default_generate_turns_batch(state, batch_ids, batch_txts, int(t_idx))
                multihost_utils.sync_global_devices(f"agent_flow_post_turn_batch_{int(t_idx)}")
                workers_in_turn = False
                return results

        use_batched = self._generate_turn_fn is None and callable(getattr(self.trainer, "rollout", None))
        try:
            if self._episode_runner is not None:
                episodes = [
                    self._run_episode(state, task, p_idx, grp_id, generate_turn_cb=_synced_generate_turn)
                    for p_idx, grp_id, task in jobs
                ]
            else:
                episodes = self._collect_episodes_lockstep_host0(
                    jobs,
                    max(1, workers),
                    _synced_generate_turn,
                    gen_batch_cb=_synced_generate_turns_batch if use_batched else None,
                )
        except BaseException as exc:
            if not workers_in_turn:
                err_bytes = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")
                _bcast(np.asarray([-1, 0, 0, 0], dtype=np.int32))
                _bcast(np.asarray([len(err_bytes)], dtype=np.int32))
                if err_bytes:
                    _bcast(np.frombuffer(err_bytes, dtype=np.uint8).copy())
            raise

        payload_bytes = _serialize_episodes(episodes)
        _bcast(np.asarray([0, 0, 0, 0], dtype=np.int32))
        _bcast(np.asarray([len(payload_bytes)], dtype=np.int32))
        if payload_bytes:
            _bcast(np.frombuffer(payload_bytes, dtype=np.uint8).copy())
        return episodes

    def _collect_episodes_lockstep_host0(
        self,
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
        gen_cb: tp.Callable[[list[int], str, int], tuple[list[int], str, list[float] | None]],
        *,
        gen_batch_cb: tp.Callable[
            [list[list[int]], list[str], int],
            list[tuple[list[int], str, list[float] | None]],
        ]
        | None = None,
        _preinstantiated_envs: list[tp.Any] | None = None,
    ) -> list[AgentFlowEpisode]:
        """Run host-0 env I/O concurrently across ``workers`` while batching model generation per turn."""
        from easydel.trainers._shared import continuous_rollout

        num_jobs = len(jobs)
        envs: list[tp.Any] = list(_preinstantiated_envs) if _preinstantiated_envs is not None else [None] * num_jobs
        eos_id_set = set(self._resolve_eos_token_ids())
        try:
            # Instantiate synchronously so constructor errors propagate immediately, then reset concurrently.
            if _preinstantiated_envs is None:
                for idx, (_p_idx, _grp_id, task) in enumerate(jobs):
                    envs[idx] = self._instantiate_env(task)

            is_gw = [continuous_rollout.is_gateway_environment(env) for env in envs]
            if envs and any(is_gw):
                batch_fn = gen_batch_cb or (
                    lambda ids_b, txts_b, t_idx: [
                        gen_cb(ids_i, txt_i, t_idx) for ids_i, txt_i in zip(ids_b, txts_b, strict=True)
                    ]
                )
                return continuous_rollout.run_heterogeneous_lockstep_partition(
                    jobs,
                    is_gw,
                    gateway_runner=lambda gw_idxs, gw_jobs: self._collect_harness_episodes_host0(
                        [envs[i] for i in gw_idxs],
                        gw_jobs,
                        workers,
                        batch_fn,
                    ),
                    step_runner=lambda step_idxs, step_jobs: self._collect_episodes_lockstep_host0(
                        step_jobs,
                        workers,
                        gen_cb,
                        gen_batch_cb=gen_batch_cb,
                        _preinstantiated_envs=[envs[i] for i in step_idxs],
                    ),
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                reset_futs = {pool.submit(envs[idx].reset): idx for idx in range(num_jobs)}
                reset_results: list[tp.Any] = [None] * num_jobs
                for fut in concurrent.futures.as_completed(reset_futs):
                    reset_results[reset_futs[fut]] = fut.result()

                states: list[dict[str, tp.Any]] = []
                active_indices: list[int] = []
                episodes: list[AgentFlowEpisode | None] = [None] * num_jobs
                for idx, (p_idx, grp_id, task) in enumerate(jobs):
                    reset_res = reset_results[idx]
                    initial_prompt, prompt_messages, initial_prompt_ids, prompt_clipped = self._prepare_initial_prompt(
                        reset_res, task
                    )
                    if reset_res.info.get("env_error"):
                        episodes[idx] = AgentFlowEpisode(
                            prompt_index=p_idx,
                            group_id=grp_id,
                            prompt_token_ids=initial_prompt_ids,
                            completion_token_ids=[],
                            action_mask=[],
                            step_rewards=[0.0],
                            episode_reward=0.0,
                            turns=(),
                            logprobs=[],
                            env_error=True,
                            prompt_clipped=prompt_clipped,
                        )
                        states.append({})
                        continue
                    states.append(
                        {
                            "prompt_index": p_idx,
                            "group_id": grp_id,
                            "initial_prompt": initial_prompt,
                            "initial_prompt_ids": initial_prompt_ids,
                            "prompt_clipped": prompt_clipped,
                            "turns": [],
                            "running_ids": list(initial_prompt_ids),
                            "completion_ids": [],
                            "action_mask": [],
                            "all_logprobs": [],
                            "has_logprobs": True,
                            "step_rewards": [],
                            "env_failed": False,
                            "chat_history": list(prompt_messages),
                        }
                    )
                    active_indices.append(idx)

                for turn_idx in range(self.arguments.max_turns):
                    if not active_indices:
                        break
                    turn_actions: dict[int, tuple[list[int], str, list[float] | None, str]] = {}
                    batch_ctx_ids: list[list[int]] = []
                    batch_ctx_txts: list[str] = []
                    for idx in active_indices:
                        st = states[idx]
                        if self._context_manager is not None:
                            ctx_text = self._context_manager(st["turns"], st["initial_prompt"], self.arguments)
                            ctx_ids = self._encode_text(ctx_text)
                        elif self.arguments.context_mode == "append":
                            ctx_ids = list(st["running_ids"])
                            ctx_text = self._decode_ids(ctx_ids)
                        else:
                            ctx_text = _default_context_manager(st["initial_prompt"], st["turns"], self.arguments)
                            ctx_ids = self._encode_text(ctx_text)
                        batch_ctx_ids.append(ctx_ids)
                        batch_ctx_txts.append(ctx_text)

                    if gen_batch_cb is not None:
                        batch_outs = gen_batch_cb(batch_ctx_ids, batch_ctx_txts, turn_idx)
                        for idx, ctx_text, (act_ids, act_text, act_lps) in zip(
                            active_indices, batch_ctx_txts, batch_outs, strict=True
                        ):
                            turn_actions[idx] = (act_ids, act_text, act_lps, ctx_text)
                    else:
                        for idx, ctx_ids, ctx_text in zip(active_indices, batch_ctx_ids, batch_ctx_txts, strict=True):
                            act_ids, act_text, act_lps = gen_cb(ctx_ids, ctx_text, turn_idx)
                            turn_actions[idx] = (act_ids, act_text, act_lps, ctx_text)

                    def _step_one(ep_idx: int, action_text: str) -> tuple[tp.Any | None, Exception | None]:
                        try:
                            return envs[ep_idx].step(action_text), None
                        except Exception as exc:
                            return None, exc

                    step_futs = {pool.submit(_step_one, idx, turn_actions[idx][1]): idx for idx in active_indices}
                    step_outcomes: dict[int, tuple[tp.Any | None, Exception | None]] = {}
                    for fut in concurrent.futures.as_completed(step_futs):
                        step_outcomes[step_futs[fut]] = fut.result()

                    next_active: list[int] = []
                    obs_cap = self._resolve_obs_token_cap()
                    is_last_turn = (turn_idx + 1) >= self.arguments.max_turns
                    for idx in active_indices:
                        st = states[idx]
                        act_ids, act_text, act_lps, ctx_text = turn_actions[idx]
                        step_res, step_exc = step_outcomes[idx]
                        if step_exc is not None:
                            show_tb = not self._logged_episode_error
                            self._logged_episode_error = True
                            logger.warning(
                                "AgentFlow env.step raised %s: %s",
                                type(step_exc).__name__,
                                step_exc,
                                exc_info=show_tb,
                            )
                            st["env_failed"] = True
                            st["step_rewards"].append(0.0)
                            st["completion_ids"].extend(act_ids)
                            st["action_mask"].extend([0] * len(act_ids))
                            st["all_logprobs"].extend([0.0] * len(act_ids))
                            continue

                        if step_res.info.get("env_error"):
                            st["env_failed"] = True
                        is_terminal_turn = bool(
                            step_res.terminated or step_res.truncated or is_last_turn or st["env_failed"]
                        )
                        raw_obs = str(step_res.observation or "").strip()
                        if obs_cap is not None and raw_obs and not is_terminal_turn:
                            raw_ids = self._encode_text(raw_obs)
                            wrapper_reserve = 0 if self.arguments.skip_apply_chat_template else 24
                            raw_limit = max(0, obs_cap - wrapper_reserve)
                            if len(raw_ids) > raw_limit:
                                raw_obs = self._decode_ids(raw_ids[:raw_limit])

                        ends_with_eos = bool(act_ids and eos_id_set and int(act_ids[-1]) in eos_id_set)
                        st["chat_history"].append({"role": "assistant", "content": act_text})
                        obs_text = (
                            ""
                            if is_terminal_turn
                            else self._format_observation_turn(
                                raw_obs, ends_with_eos=ends_with_eos, history=st["chat_history"]
                            )
                        )
                        if not is_terminal_turn:
                            st["chat_history"].append({"role": "user", "content": raw_obs})
                        obs_ids = self._encode_text(obs_text) if obs_text else []
                        if obs_cap is not None and len(obs_ids) > obs_cap and self.arguments.skip_apply_chat_template:
                            obs_ids = obs_ids[:obs_cap]
                            obs_text = self._decode_ids(obs_ids)
                        step_r = float(step_res.reward)
                        st["step_rewards"].append(step_r)

                        st["running_ids"].extend(act_ids)
                        st["completion_ids"].extend(act_ids)
                        st["action_mask"].extend([1] * len(act_ids))
                        if act_lps is not None and len(act_lps) == len(act_ids):
                            st["all_logprobs"].extend(act_lps)
                        else:
                            st["has_logprobs"] = False
                            st["all_logprobs"].extend([0.0] * len(act_ids))

                        if obs_ids:
                            st["running_ids"].extend(obs_ids)
                            st["completion_ids"].extend(obs_ids)
                            st["action_mask"].extend([0] * len(obs_ids))
                            st["all_logprobs"].extend([0.0] * len(obs_ids))

                        st["turns"].append(
                            AgentFlowTurn(
                                turn_index=turn_idx,
                                prompt_text=ctx_text,
                                action_text=act_text,
                                action_token_ids=act_ids,
                                observation_text=obs_text,
                                observation_token_ids=obs_ids,
                                reward=step_r,
                                terminated=bool(step_res.terminated),
                                truncated=bool(step_res.truncated),
                                logprobs=act_lps,
                            )
                        )
                        if not (step_res.terminated or step_res.truncated or st["env_failed"]):
                            next_active.append(idx)
                    active_indices = next_active

                for idx in range(num_jobs):
                    if episodes[idx] is not None:
                        continue
                    st = states[idx]
                    if st["env_failed"]:
                        action_mask_list = [0] * len(st["action_mask"])
                        ep_reward = 0.0
                    else:
                        action_mask_list = st["action_mask"]
                        ep_reward = _aggregate_episode_reward(
                            st["step_rewards"],
                            reward_mode=self.arguments.reward_mode,
                            gamma=float(self.arguments.gamma),
                        )
                    episodes[idx] = AgentFlowEpisode(
                        prompt_index=st["prompt_index"],
                        group_id=st["group_id"],
                        prompt_token_ids=st["initial_prompt_ids"],
                        completion_token_ids=st["completion_ids"],
                        action_mask=action_mask_list,
                        step_rewards=st["step_rewards"],
                        episode_reward=ep_reward,
                        turns=tuple(st["turns"]),
                        logprobs=st["all_logprobs"] if st["has_logprobs"] else None,
                        env_error=st["env_failed"],
                        prompt_clipped=st["prompt_clipped"],
                    )
                return episodes  # type: ignore[return-value]
        finally:
            if _preinstantiated_envs is None:
                for env in envs:
                    if env is not None:
                        self._safe_close_env(env)

    def _wrapped_preprocess_batch_input(
        self,
        state: tp.Any,
        batch: collections.abc.Mapping[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, tp.Any]]:
        if is_train:
            take_buffered = getattr(self.trainer, "_take_buffered_grpo_batch", None)
            if callable(take_buffered):
                cached = take_buffered()
                if cached is not None:
                    attach_gate = getattr(self.trainer, "_with_behavior_parity_gate", None)
                    return attach_gate(*cached) if callable(attach_gate) else cached

            check_eyvan_reclaim = getattr(self.trainer, "_should_save_eyvan_reclaim_checkpoint", None)
            if callable(check_eyvan_reclaim):
                raw_step = getattr(state, "step", 0)
                try:
                    cur_step = int(jax.device_get(raw_step))
                except Exception:
                    cur_step = int(raw_step) if isinstance(raw_step, (int, np.integer)) else 0
                eyvan_notice = check_eyvan_reclaim(cur_step)
                if eyvan_notice is not None:
                    handle_reclaim = getattr(self.trainer, "_handle_eyvan_reclaim_preemption", None)
                    if callable(handle_reclaim):
                        raise handle_reclaim(state=state, step=cur_step, notice=eyvan_notice)
        tasks = self._extract_tasks(batch)
        group_size = self._resolve_group_size(is_train)
        raw_target_groups = (
            batch.get("_agent_flow_target_num_groups") if isinstance(batch, collections.abc.Mapping) else None
        )
        target_num_groups = (
            max(1, min(len(tasks), int(raw_target_groups))) if raw_target_groups is not None else len(tasks)
        )
        inner_args = getattr(self.trainer, "arguments", None)
        prefer_informative = is_train and bool(getattr(inner_args, "dynamic_sampling", False))

        jobs: list[tuple[int, int, dict[str, tp.Any]]] = []
        for p_idx, task in enumerate(tasks):
            for g_idx in range(group_size):
                jobs.append((p_idx, p_idx * group_size + g_idx, task))

        episodes: list[AgentFlowEpisode] = [None] * len(jobs)  # type: ignore[list-item]
        extra_rollout_metrics: dict[str, float] = {}
        workers = min(self.arguments.max_workers, max(1, len(jobs)))
        rollout_calls_before = self._rollout_call_count
        try:
            if self._can_use_continuous_esurge(state):
                episodes, extra_rollout_metrics = self._collect_harness_episodes_continuous_esurge(
                    state,
                    jobs,
                    workers,
                    target_num_groups=target_num_groups,
                    group_size=group_size,
                    prefer_informative=prefer_informative,
                )
            elif jax.process_count() > 1:
                episodes = self._collect_episodes_multihost(state, jobs, workers)
            elif (
                self._episode_runner is None
                and self._generate_turn_fn is None
                and callable(getattr(self.trainer, "rollout", None))
            ):
                episodes = self._collect_episodes_lockstep_host0(
                    jobs,
                    max(1, workers),
                    lambda p_ids, p_txt, t_idx: self._default_generate_turn(state, p_ids, p_txt, t_idx),
                    gen_batch_cb=lambda b_ids, b_txts, t_idx: self._default_generate_turns_batch(
                        state, b_ids, b_txts, t_idx
                    ),
                )
            elif workers == 1:
                for idx, (p_idx, grp_id, task) in enumerate(jobs):
                    episodes[idx] = self._run_episode(state, task, p_idx, grp_id)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {
                        pool.submit(self._run_episode, state, task, p_idx, grp_id): idx
                        for idx, (p_idx, grp_id, task) in enumerate(jobs)
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        episodes[futs[fut]] = fut.result()
        finally:
            used_rollout = self._rollout_call_count > rollout_calls_before
            in_async_mode = bool(getattr(self.arguments, "async_mode", False)) or bool(
                getattr(getattr(self.trainer, "arguments", None), "async_mode", False)
            )
            if used_rollout and not in_async_mode:
                release_fn = getattr(self.trainer, "release_generation_runtime", None)
                if callable(release_fn):
                    release_fn(state=state)

        if target_num_groups < len(tasks) and not extra_rollout_metrics:
            exclude_trunc_sel = bool(
                getattr(inner_args, "mask_truncated_completions", False)
                or getattr(inner_args, "exclude_truncated_from_advantage", False)
            )
            _, sel_comp_width = self._resolve_widths()
            episodes, extra_rollout_metrics = select_target_episode_groups(
                episodes,
                target_num_groups=target_num_groups,
                group_size=group_size,
                prefer_informative=prefer_informative,
                exclude_truncated=exclude_trunc_sel,
                max_comp_width=sel_comp_width,
            )

        if episodes and all(ep.env_error for ep in episodes):
            raise RuntimeError(
                f"All {len(episodes)} AgentFlow episodes failed with env_error=True; aborting step to avoid "
                "training on all-zero masks."
            )

        final_batch, metrics = self._adapt_episodes_to_trainer(episodes, group_size, state=state, is_train=is_train)
        if extra_rollout_metrics:
            metrics.update(extra_rollout_metrics)
        if is_train and self._difficulty_tracker is not None:
            metrics.update(self._record_difficulty_feedback(tasks, episodes))
        if is_train and state is not None:
            metrics.update(self._collect_loop_gate_metrics(state))
        if is_train:
            store_buffered = getattr(self.trainer, "_store_buffered_grpo_batch", None)
            if callable(store_buffered):
                final_batch, metrics = store_buffered(final_batch, metrics)
                attach_gate = getattr(self.trainer, "_with_behavior_parity_gate", None)
                if callable(attach_gate):
                    return attach_gate(final_batch, metrics)
        return final_batch, metrics

    def _record_difficulty_feedback(
        self,
        tasks: list[dict[str, tp.Any]],
        episodes: list[AgentFlowEpisode],
    ) -> dict[str, float]:
        """Record per-task rollout outcomes into ``self._difficulty_tracker`` and return curriculum metrics."""
        tracker = self._difficulty_tracker
        if tracker is None or not callable(getattr(tracker, "record", None)):
            return {}
        grouped: dict[int, list[float | None]] = {}
        for ep in episodes:
            p_idx = int(ep.source_prompt_index if ep.source_prompt_index is not None else ep.prompt_index)
            val = None if (ep.env_error or not np.isfinite(ep.episode_reward)) else float(ep.episode_reward)
            grouped.setdefault(p_idx, []).append(val)
        for p_idx, vals in grouped.items():
            if 0 <= p_idx < len(tasks):
                task_id = tasks[p_idx].get("task_id")
                if task_id is not None and str(task_id):
                    tracker.record(str(task_id), vals)
        summary_fn = getattr(tracker, "summary", None)
        if not callable(summary_fn):
            return {}
        summary = summary_fn()
        if not isinstance(summary, collections.abc.Mapping):
            return {}
        out: dict[str, float] = {}
        for k, v in summary.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                out[f"agent_flow/curriculum_{k}"] = float(v)
        return out

    @staticmethod
    def _collect_loop_gate_metrics(state: tp.Any) -> dict[str, float]:
        """Extract lightweight per-pass ``sigmoid(bias)`` stats for Looped Transformer models."""
        graphstate = getattr(state, "graphstate", None)
        if graphstate is None:
            return {}
        try:
            flat = jax.tree_util.tree_leaves_with_path(graphstate)
        except Exception:
            return {}
        out: dict[str, float] = {}
        for path, leaf in flat:
            parts = [str(getattr(k, "key", getattr(k, "idx", getattr(k, "name", k)))) for k in path]
            if "loop_gates" not in parts or not parts or parts[-1] != "bias":
                continue
            try:
                idx = parts[parts.index("loop_gates") + 1]
                arr = np.asarray(to_host_numpy(leaf), dtype=np.float64).reshape(-1)
                if arr.size == 0 or not np.all(np.isfinite(arr)):
                    continue
                sig = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
                out[f"agent_flow/loop_gate_{idx}_sigmoid_mean"] = float(np.mean(sig))
                out[f"agent_flow/loop_gate_{idx}_bias_mean"] = float(np.mean(arr))
                out[f"agent_flow/loop_gate_{idx}_bias_std"] = float(np.std(arr))
            except Exception:
                continue
        return out

    @staticmethod
    def _uninstall_eyvan_preemption_handler() -> None:
        """Uninstall Eyvan's graceful preemption signal handler and clear live signal notices without raising."""
        try:
            from easydel.utils.eyvan_helpers import uninstall_preemption_handler

            uninstall_preemption_handler()
        except Exception:
            pass

    def train(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Delegate training to the wrapped trainer after installing Eyvan's preemption handler."""
        try:
            from easydel.utils.eyvan_helpers import install_preemption_handler

            install_preemption_handler()
        except Exception:
            pass
        try:
            return self.trainer.train(*args, **kwargs)
        finally:
            self._uninstall_eyvan_preemption_handler()

    def eval(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Delegate evaluation to the wrapped trainer."""
        return self.trainer.eval(*args, **kwargs)

    def evaluate(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Alias for :meth:`eval`, falling back to a wrapped ``evaluate`` method if present."""
        eval_fn = getattr(self.trainer, "eval", None)
        if callable(eval_fn):
            return eval_fn(*args, **kwargs)
        return self.trainer.evaluate(*args, **kwargs)

    def close(self) -> None:
        """Close any owned environment runtime and tear down wrapped trainer resources."""
        try:
            close_fn = getattr(self.trainer, "close", None)
            if callable(close_fn):
                close_fn()
            else:
                teardown_fn = getattr(self.trainer, "_teardown_resources", None)
                if callable(teardown_fn):
                    teardown_fn()
        finally:
            try:
                self._close_owned_env_runtime()
            finally:
                self._uninstall_eyvan_preemption_handler()

    def finish(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Delegate finalization to the wrapped trainer and close any owned environment runtime."""
        try:
            finish_fn = getattr(self.trainer, "finish", None)
            if callable(finish_fn):
                return finish_fn(*args, **kwargs)
            return None
        finally:
            try:
                self._close_owned_env_runtime()
            finally:
                self._uninstall_eyvan_preemption_handler()

    def save_pretrained(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        """Delegate checkpoint/model export to the wrapped trainer."""
        return self.trainer.save_pretrained(*args, **kwargs)

    def __getattr__(self, name: str) -> tp.Any:
        if "trainer" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["trainer"], name)


__all__ = [
    "AgentFlowEpisode",
    "AgentFlowTrainer",
    "AgentFlowTurn",
    "PreferencePairSelection",
    "agent_flow_supplied_reward",
    "select_group_preference_pairs",
    "select_target_episode_groups",
]
