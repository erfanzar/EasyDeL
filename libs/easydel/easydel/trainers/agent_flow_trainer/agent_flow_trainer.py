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
import importlib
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

from .._policy_gradient_base import (
    check_eyvan_reclaim,
    compute_masked_kl_penalty,
    emit_icepop_metrics,
    resolve_policy_version,
)
from .._shared.rollout_consistency import check_replicated_rows
from .._shared.sequence_bucketing import resolve_dynamic_sequence_widths
from ..eyvan_tracker import (
    EYVAN_CONFIG_FIELDS,
    EYVAN_MAX_OBS_PREVIEW_CHARS,
    EYVAN_MAX_TEXT_LEN,
    EyvanTracker,
    TrackedEpisode,
    TrackedTurn,
    clip_text,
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

_TEMPLATE_PROBE = "\u2063agent-flow-template-probe\u2063"
_HARNESS_ENV_NAMES = frozenset({"harness", "cli_harness"})
_PRIME_ENV_NAMES = frozenset({"prime_hub", "prime_verifiers", "verifiers"})
_PRIME_ENV_PREFIXES = ("prime_hub:", "prime-hub:", "prime:", "verifiers:")

_DIST_FORWARD_KEYS = (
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
)
_BASE_CFG_FORWARD_KEYS = (
    "model_name",
    "learning_rate",
    "max_training_steps",
    "save_directory",
    "async_mode",
    "max_prompt_length",
    "max_completion_length",
    "total_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "gamma",
    *_DIST_FORWARD_KEYS,
)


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


def _error_episode(
    prompt_index: int,
    group_id: int,
    prompt_token_ids: list[int],
    *,
    error_reason: str | None = None,
    prompt_clipped: bool = False,
) -> AgentFlowEpisode:
    """Build a standardized failed-episode stub with empty completion and zero reward."""
    return AgentFlowEpisode(
        prompt_index=prompt_index,
        group_id=group_id,
        prompt_token_ids=prompt_token_ids,
        completion_token_ids=[],
        action_mask=[],
        step_rewards=[0.0],
        episode_reward=0.0,
        turns=(),
        logprobs=[],
        env_error=True,
        error_reason=error_reason,
        prompt_clipped=prompt_clipped,
    )


def _is_informative_group(episodes: tp.Sequence[AgentFlowEpisode]) -> tuple[bool, float, int]:
    """Return ``(is_informative, reward_std, valid_count)`` for one prompt group."""
    valid = [
        float(ep.episode_reward) for ep in episodes if (not ep.env_error) and math.isfinite(float(ep.episode_reward))
    ]
    if len(valid) < 2:
        return False, 0.0, len(valid)
    std = float(np.std(np.asarray(valid, dtype=np.float64)))
    return (not math.isclose(std, 0.0, abs_tol=1e-8)), std, len(valid)


def select_target_episode_groups(
    episodes: tp.Sequence[AgentFlowEpisode],
    *,
    target_num_groups: int,
    group_size: int,
    prefer_informative: bool = True,
    completion_order: tp.Mapping[int, int] | None = None,
) -> tuple[list[AgentFlowEpisode], dict[str, float]]:
    """Select ``target_num_groups`` prompt groups from an oversampled rollout pool in three priority tiers."""
    by_prompt: dict[int, list[AgentFlowEpisode]] = {}
    for ep in episodes:
        by_prompt.setdefault(int(ep.prompt_index), []).append(ep)

    eff_g = max(1, int(group_size))
    oversampled = len(by_prompt)
    if oversampled <= target_num_groups:
        inf_n = sum(1 for grp in by_prompt.values() if _is_informative_group(grp)[0])
        return list(episodes), {
            "agent_flow/oversampled_groups": float(oversampled),
            "agent_flow/selected_informative_groups": float(inf_n),
        }

    order_map = completion_order or {}
    scored: list[tuple[int, float, int, int, int]] = []
    for p_idx, grp in by_prompt.items():
        complete = len(grp) >= eff_g
        informative, std, valid_n = _is_informative_group(grp)
        rank = int(order_map.get(p_idx, p_idx))
        if complete and prefer_informative and informative:
            scored.append((0, 0.0, 0, rank, p_idx))
        else:
            scored.append((1 if (complete and valid_n > 0) else 2, -std, -valid_n, rank, p_idx))
    scored.sort()

    selected: list[AgentFlowEpisode] = []
    selected_inf = 0
    for new_p_idx, (_, _, _, _, orig_p_idx) in enumerate(scored[:target_num_groups]):
        grp = sorted(by_prompt[orig_p_idx], key=lambda e: int(e.group_id))[:eff_g]
        selected_inf += int(_is_informative_group(grp)[0])
        tmpl_ids = list(grp[0].prompt_token_ids) if grp else []
        for g_off in range(eff_g):
            new_gid = new_p_idx * eff_g + g_off
            if g_off < len(grp):
                selected.append(dataclasses.replace(grp[g_off], prompt_index=new_p_idx, group_id=new_gid))
            else:
                selected.append(_error_episode(new_p_idx, new_gid, list(tmpl_ids)))

    return selected, {
        "agent_flow/oversampled_groups": float(oversampled),
        "agent_flow/selected_informative_groups": float(selected_inf),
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
    """Reconstruct multi-turn :class:`AgentFlowTurn` records from a TITO token/action-mask trajectory."""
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
        act_end = obs_start = i
        while i < n and not comp_amask[i]:
            i += 1
        act_ids = [int(t) for t in comp_ids[act_start:act_end]]
        obs_ids = [int(t) for t in comp_ids[obs_start:i]]
        turn_lps = [float(x) for x in comp_lps[act_start:act_end]] if comp_lps is not None else None
        segments.append((act_ids, turn_lps, obs_ids))

    if not segments:
        return ()

    init_text = decode_ids(prompt_ids) if prompt_ids else ""
    last_idx = len(segments) - 1
    return tuple(
        AgentFlowTurn(
            turn_index=t_idx,
            prompt_text=init_text if t_idx == 0 else "",
            action_text=decode_ids(act_ids),
            action_token_ids=act_ids,
            observation_text=decode_ids(obs_ids) if obs_ids else "",
            observation_token_ids=obs_ids,
            reward=float(final_reward) if t_idx == last_idx else 0.0,
            terminated=bool(t_idx == last_idx and not truncated),
            truncated=bool(t_idx == last_idx and truncated),
            logprobs=turn_lps,
        )
        for t_idx, (act_ids, turn_lps, obs_ids) in enumerate(segments)
    )


def _format_turns_transcript(
    turns: tp.Sequence[AgentFlowTurn],
    *,
    max_obs_chars: int,
    max_total_chars: int,
) -> str:
    """Render a sequence of turns into a clipped text transcript."""
    parts: list[str] = []
    for turn in turns:
        seg = f"[Turn {turn.turn_index} | r={float(turn.reward):.4g}]\nAction: {turn.action_text}"
        if turn.observation_text:
            obs = turn.observation_text
            if len(obs) > max_obs_chars:
                obs = obs[: max_obs_chars - 3] + "..."
            seg += f"\nObservation: {obs}"
        parts.append(seg)
    return clip_text("\n\n".join(parts), limit=max_total_chars)


def _format_agent_flow_transcript(
    ep: AgentFlowEpisode,
    *,
    decode_ids: tp.Callable[[tp.Sequence[int]], str] | None = None,
    max_obs_chars: int = EYVAN_MAX_OBS_PREVIEW_CHARS,
    max_total_chars: int = EYVAN_MAX_TEXT_LEN,
) -> str:
    """Format a multi-turn :class:`AgentFlowEpisode` as a compact completion transcript."""
    turns = ep.turns
    if not turns and ep.completion_token_ids and callable(decode_ids):
        amask = (
            ep.action_mask if len(ep.action_mask) == len(ep.completion_token_ids) else [1] * len(ep.completion_token_ids)
        )
        turns = _reconstruct_turns_from_tito(
            prompt_ids=ep.prompt_token_ids,
            comp_ids=ep.completion_token_ids,
            comp_amask=amask,
            comp_lps=ep.logprobs,
            final_reward=ep.episode_reward,
            decode_ids=decode_ids,
        )
        if not turns:
            decoded = decode_ids(ep.completion_token_ids)
            if decoded:
                return clip_text(decoded, limit=max_total_chars)
    if turns:
        return _format_turns_transcript(turns, max_obs_chars=max_obs_chars, max_total_chars=max_total_chars)
    if ep.env_error:
        reason = getattr(ep, "error_reason", None)
        if reason in {"turn_timeout", "straggler_cutoff"}:
            return f"[{reason}: aborted before first turn finished]"
        return f"[env_error: {reason}]" if reason else "[env_error: no turns]"
    return "[empty episode]"


def _episodes_to_payload(episodes: tp.Sequence[AgentFlowEpisode]) -> list[dict[str, tp.Any]]:
    return [dataclasses.asdict(ep) for ep in episodes]


@dataclasses.dataclass
class _EpisodeBatch:
    """Bundled episode arrays/metadata passed across AgentFlow batch adapters and telemetry."""

    episodes: list[AgentFlowEpisode]
    pad_id: int
    prompt_width: int
    comp_width: int
    compaction_segments: int
    prompt_rows: list[list[int]]
    comp_rows: list[list[int]]
    act_rows: list[list[int]]
    comp_attn_rows: list[list[int]]
    invalid_rows: list[bool]
    prompt_ids_np: np.ndarray
    prompt_mask_np: np.ndarray
    comp_ids_np: np.ndarray
    comp_mask_np: np.ndarray
    comp_attn_np: np.ndarray
    prompt_ids: jax.Array
    prompt_mask: jax.Array
    completion_ids: jax.Array
    completion_mask: jax.Array
    completion_attention_mask: jax.Array
    rewards_np: np.ndarray
    rewards_safe_np: np.ndarray
    valid_np: np.ndarray
    advantages_np: np.ndarray
    has_lps: bool
    lp_np: np.ndarray | None
    lp_arr: jax.Array | None
    ep_action_tokens: list[int]
    ep_obs_tokens: list[int]
    ep_truncated: list[bool]


def _resolve_cutoff_reason(info: tp.Mapping[str, tp.Any], stop_event: threading.Event | None, default: str) -> str:
    if stop_event is not None and stop_event.is_set() and not info.get("env_error"):
        return "straggler_cutoff"
    return str(info.get("error_reason") or default)


def _episodes_from_payload(data: tp.Sequence[tp.Mapping[str, tp.Any]]) -> list[AgentFlowEpisode]:
    _ints = lambda xs: [int(x) for x in xs]  # noqa: E731
    _floats_opt = lambda xs: None if xs is None else [float(x) for x in xs]  # noqa: E731
    return [
        AgentFlowEpisode(
            prompt_index=int(item["prompt_index"]),
            group_id=int(item["group_id"]),
            prompt_token_ids=_ints(item["prompt_token_ids"]),
            completion_token_ids=_ints(item["completion_token_ids"]),
            action_mask=_ints(item["action_mask"]),
            step_rewards=[float(x) for x in item["step_rewards"]],
            episode_reward=float(item["episode_reward"]),
            turns=tuple(
                AgentFlowTurn(
                    int(t["turn_index"]),
                    str(t["prompt_text"]),
                    str(t["action_text"]),
                    _ints(t["action_token_ids"]),
                    str(t["observation_text"]),
                    _ints(t["observation_token_ids"]),
                    float(t["reward"]),
                    bool(t["terminated"]),
                    bool(t["truncated"]),
                    _floats_opt(t["logprobs"]),
                )
                for t in item["turns"]
            ),
            logprobs=_floats_opt(item["logprobs"]),
            env_error=bool(item["env_error"]),
            error_reason=str(item["error_reason"]) if item.get("error_reason") else None,
            prompt_clipped=bool(item.get("prompt_clipped", False)),
            prior_segments=tuple(
                AgentFlowCompactedSegment(
                    _ints(seg["prompt_token_ids"]),
                    _ints(seg["completion_token_ids"]),
                    _ints(seg["action_mask"]),
                    _floats_opt(seg.get("logprobs")),
                    bool(seg.get("prompt_clipped", False)),
                    int(seg.get("segment_index", idx)),
                )
                for idx, seg in enumerate(item.get("prior_segments") or ())
            ),
        )
        for item in data
    ]


def _serialize_episodes(episodes: list[AgentFlowEpisode]) -> bytes:
    """Serialize episodes to UTF-8 JSON bytes (preserving NaN/Inf) for multi-host broadcast."""
    return json.dumps(_episodes_to_payload(episodes), allow_nan=True).encode("utf-8")


def _deserialize_episodes(raw: bytes) -> list[AgentFlowEpisode]:
    """Deserialize UTF-8 JSON bytes produced by :func:`_serialize_episodes`."""
    return _episodes_from_payload(json.loads(raw.decode("utf-8")))


def agent_flow_supplied_reward(**_kwargs: tp.Any) -> list[float]:
    """Placeholder ``reward_funcs`` entry for GRPO/PPO/OnlineDPO inner trainers; raises if invoked."""
    raise RuntimeError(
        "agent_flow_supplied_reward was called: AgentFlowTrainer supplies episode rewards itself, so the inner "
        "trainer's reward path must not run. Pass real `reward_funcs` if the inner trainer scores completions."
    )


def _is_message_list(value: tp.Any) -> bool:
    """Whether ``value`` is a non-empty list/tuple of ``{"role", "content"}`` mappings."""
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(isinstance(m, collections.abc.Mapping) and "role" in m and "content" in m for m in value)
    )


def _default_context_manager(initial_prompt: str, history: list[AgentFlowTurn], config: AgentFlowConfig) -> str:
    """Format multi-turn context when non-append windowing is requested."""
    if not history:
        return initial_prompt
    if config.context_mode == "sliding_window":
        kept = history[-(config.sliding_window_turns or max(1, len(history))) :]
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
        total, discount = 0.0, 1.0
        for r in step_rewards:
            total += discount * float(r)
            discount *= float(gamma)
        return float(total)
    return float(sum(step_rewards))


@dataclasses.dataclass(frozen=True)
class PreferencePairSelection:
    """Per-group outcome of turning grouped episodes into one DPO preference pair."""

    pairs: tuple[tuple[int, int] | None, ...]
    skipped_ties: int
    skipped_insufficient: int

    @property
    def num_pairs(self) -> int:
        return sum(1 for pair in self.pairs if pair is not None)


def select_group_preference_pairs(
    rewards: tp.Sequence[float],
    valid: tp.Sequence[bool | float],
    group_size: int,
) -> PreferencePairSelection:
    """Pick the highest- and lowest-reward valid episode of every group as a chosen/rejected pair."""
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError(f"`group_size` must be positive; got {group_size}.")
    r_list = [float(r) for r in rewards]
    v_list = [bool(v) for v in valid]
    if len(r_list) != len(v_list):
        raise ValueError(f"`rewards` ({len(r_list)}) and `valid` ({len(v_list)}) lengths differ.")
    if len(r_list) % group_size != 0:
        raise ValueError(f"{len(r_list)} episodes do not split into groups of {group_size}.")

    pairs: list[tuple[int, int] | None] = []
    skipped_ties = skipped_insufficient = 0
    for start in range(0, len(r_list), group_size):
        cands = [i for i in range(start, start + group_size) if v_list[i] and np.isfinite(r_list[i])]
        if len(cands) < 2:
            pairs.append(None)
            skipped_insufficient += 1
            continue
        chosen = max(cands, key=lambda i: (r_list[i], -i))
        rejected = min(cands, key=lambda i: (r_list[i], i))
        if r_list[chosen] == r_list[rejected]:
            pairs.append(None)
            skipped_ties += 1
            continue
        pairs.append((chosen, rejected))
    return PreferencePairSelection(tuple(pairs), skipped_ties, skipped_insufficient)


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


class _EpisodeAccumulator:
    """Mutable per-episode TITO state shared by single-episode and lockstep multi-turn collectors."""

    __slots__ = (
        "action_mask",
        "all_logprobs",
        "chat_history",
        "completion_ids",
        "env_failed",
        "error_reason",
        "group_id",
        "has_logprobs",
        "initial_prompt",
        "initial_prompt_ids",
        "prompt_clipped",
        "prompt_index",
        "running_ids",
        "step_rewards",
        "turns",
    )

    def __init__(
        self,
        prompt_index: int,
        group_id: int,
        initial_prompt: str,
        initial_prompt_ids: list[int],
        prompt_clipped: bool,
        prompt_messages: list[dict[str, str]],
    ) -> None:
        self.prompt_index = prompt_index
        self.group_id = group_id
        self.initial_prompt = initial_prompt
        self.initial_prompt_ids = initial_prompt_ids
        self.prompt_clipped = prompt_clipped
        self.chat_history = list(prompt_messages)
        self.running_ids = list(initial_prompt_ids)
        self.completion_ids: list[int] = []
        self.action_mask: list[int] = []
        self.all_logprobs: list[float] = []
        self.has_logprobs = True
        self.step_rewards: list[float] = []
        self.turns: list[AgentFlowTurn] = []
        self.env_failed = False
        self.error_reason: str | None = None

    def build_context(self, trainer: AgentFlowTrainer) -> tuple[list[int], str]:
        if trainer._context_manager is not None:
            txt = trainer._context_manager(self.turns, self.initial_prompt, trainer.arguments)
            return trainer._encode_text(txt), txt
        if trainer.arguments.context_mode == "append":
            ids = list(self.running_ids)
            return ids, trainer._decode_ids(ids)
        txt = _default_context_manager(self.initial_prompt, self.turns, trainer.arguments)
        return trainer._encode_text(txt), txt

    def record_step_error(self, trainer: AgentFlowTrainer, act_ids: list[int], exc: Exception) -> None:
        show_tb = not trainer._logged_episode_error
        trainer._logged_episode_error = True
        logger.warning("AgentFlow env.step raised %s: %s", type(exc).__name__, exc, exc_info=show_tb)
        self.env_failed = True
        self.error_reason = type(exc).__name__
        self.step_rewards.append(0.0)
        self.completion_ids.extend(act_ids)
        self.action_mask.extend([0] * len(act_ids))
        self.all_logprobs.extend([0.0] * len(act_ids))

    def record_turn(
        self,
        trainer: AgentFlowTrainer,
        turn_idx: int,
        ctx_text: str,
        act_ids: list[int],
        act_text: str,
        act_lps: list[float] | None,
        step_res: tp.Any,
        *,
        eos_id_set: set[int],
        obs_cap: int | None,
        is_last_turn: bool,
    ) -> bool:
        if step_res.info.get("env_error"):
            self.env_failed = True
            self.error_reason = str(step_res.info.get("error_reason") or "env_error")
        is_terminal = bool(step_res.terminated or step_res.truncated or is_last_turn or self.env_failed)
        raw_obs = str(step_res.observation or "").strip()
        if obs_cap is not None and raw_obs and not is_terminal:
            raw_ids = trainer._encode_text(raw_obs)
            reserve = 0 if trainer.arguments.skip_apply_chat_template else 24
            raw_limit = max(0, obs_cap - reserve)
            if len(raw_ids) > raw_limit:
                raw_obs = trainer._decode_ids(raw_ids[:raw_limit])

        ends_with_eos = bool(act_ids and eos_id_set and int(act_ids[-1]) in eos_id_set)
        self.chat_history.append({"role": "assistant", "content": act_text})
        obs_text = (
            ""
            if is_terminal
            else trainer._format_observation_turn(raw_obs, ends_with_eos=ends_with_eos, history=self.chat_history)
        )
        if not is_terminal:
            self.chat_history.append({"role": "user", "content": raw_obs})
        obs_ids = trainer._encode_text(obs_text) if obs_text else []
        if obs_cap is not None and len(obs_ids) > obs_cap and trainer.arguments.skip_apply_chat_template:
            obs_ids = obs_ids[:obs_cap]
            obs_text = trainer._decode_ids(obs_ids)

        step_r = float(step_res.reward)
        self.step_rewards.append(step_r)
        self.running_ids.extend(act_ids)
        self.completion_ids.extend(act_ids)
        self.action_mask.extend([1] * len(act_ids))
        if act_lps is not None and len(act_lps) == len(act_ids):
            self.all_logprobs.extend(act_lps)
        else:
            self.has_logprobs = False
            self.all_logprobs.extend([0.0] * len(act_ids))

        if obs_ids:
            self.running_ids.extend(obs_ids)
            self.completion_ids.extend(obs_ids)
            self.action_mask.extend([0] * len(obs_ids))
            self.all_logprobs.extend([0.0] * len(obs_ids))

        self.turns.append(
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
        return not (step_res.terminated or step_res.truncated or self.env_failed)

    def finalize(self, *, reward_mode: str, gamma: float) -> AgentFlowEpisode:
        if self.env_failed:
            mask = [0] * len(self.action_mask)
            ep_reward = 0.0
        else:
            mask = self.action_mask
            ep_reward = _aggregate_episode_reward(self.step_rewards, reward_mode=reward_mode, gamma=gamma)
        return AgentFlowEpisode(
            prompt_index=self.prompt_index,
            group_id=self.group_id,
            prompt_token_ids=self.initial_prompt_ids,
            completion_token_ids=self.completion_ids,
            action_mask=mask,
            step_rewards=self.step_rewards,
            episode_reward=ep_reward,
            turns=tuple(self.turns),
            logprobs=self.all_logprobs if self.has_logprobs else None,
            env_error=self.env_failed,
            error_reason=self.error_reason if self.env_failed else None,
            prompt_clipped=self.prompt_clipped,
        )


def _group_ready_count(
    completed_by_prompt: tp.Mapping[int, list[AgentFlowEpisode]],
    eff_group_size: int,
    prefer_informative: bool,
) -> int:
    ready = 0
    for grp in completed_by_prompt.values():
        if len(grp) < eff_group_size:
            continue
        if prefer_informative:
            ready += int(_is_informative_group(grp)[0])
        else:
            ready += int(any(not e.env_error for e in grp))
    return ready


@Registry.register("trainer", "agent_flow")
class AgentFlowTrainer:
    """Wrap any EasyDeL trainer to run multi-turn TITO agentic RL without rewriting algorithms."""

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
            self._env_spec, getattr(self.arguments, "prime_hub_envs", None)
        )
        if self._prime_hub_source is not None:
            self._env_spec = self._env_spec or self._prime_hub_source
            train_dataset = self._prime_hub_source if train_dataset is None else train_dataset

        self._difficulty_tracker = difficulty_tracker
        if self._difficulty_tracker is None:
            for cand in (self._prime_hub_source, train_dataset):
                found = getattr(cand, "_difficulty", None)
                if found is not None and callable(getattr(found, "record", None)):
                    self._difficulty_tracker = found
                    break

        env_fb = resolve_env_name(self.arguments.environment, fallback="agent_flow")
        self._eyvan_env_name = resolve_env_name(self._env_spec, fallback=env_fb)
        self._eyvan_tag_env_name = resolve_env_name(self._env_spec, fallback="") or (
            env_fb if env_fb != "agent_flow" else None
        )

        if trainer is not None:
            if isinstance(trainer, _unsupported_base_trainer_classes()):
                raise ValueError(
                    f"{type(trainer).__name__} is not supported as an inner trainer for AgentFlowTrainer "
                    "(its custom training step or constructor is incompatible with AgentFlow batch adaptation)."
                )
            self.trainer = trainer
            if (inferred := self._infer_trainer_type(trainer)) is not None:
                self.arguments.base_trainer_type = _normalize_base_trainer_type(inferred)
                if self.arguments.base_config is None and hasattr(trainer, "arguments"):
                    self.arguments.base_config = trainer.arguments
            if (inner_args := getattr(trainer, "arguments", None)) is not None:
                inner_model = getattr(trainer, "_model", None) or getattr(
                    getattr(trainer, "model_state", None), "model", None
                )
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
                for attr in ("esurge_async_scheduling", "esurge_overlap_execution"):
                    if hasattr(self.trainer.arguments, attr):
                        setattr(self.trainer.arguments, attr, True)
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
            if callable(orig_td := getattr(self.trainer, "_teardown_resources", None)):

                def _wrapped_teardown(*args: tp.Any, **kwargs: tp.Any) -> None:
                    try:
                        orig_td(*args, **kwargs)
                    finally:
                        self._close_owned_env_runtime()

                self.trainer._teardown_resources = _wrapped_teardown
        except BaseException:
            self._close_owned_env_runtime()
            raise

    def _install_oversample_batch_hook(self) -> None:
        """Wrap inner ``_get_next_batch`` to pull oversampled prompt groups in multi-host lockstep."""
        oversample = float(getattr(self.arguments, "dynamic_sampling_oversample_factor", 1.0) or 1.0)
        orig_get_next = getattr(self.trainer, "_get_next_batch", None)
        if oversample <= 1.0 or not callable(orig_get_next):
            return

        from ..base_trainer import BaseTrainer

        def _oversampled_get_next_batch(data_iter: tp.Any, dataloader: tp.Any):
            train_loader = getattr(self.trainer, "dataloader_train", None)
            is_fresh = (
                train_loader is not None
                and dataloader is train_loader
                and not int(getattr(self.trainer, "_grpo_fetch_cycle_pos", 0) or 0)
            )
            base_batch, data_iter = orig_get_next(data_iter, dataloader)
            if not is_fresh:
                return base_batch, data_iter

            base_tasks = self._extract_tasks(base_batch)
            target_groups = len(base_tasks)
            extra_needed = max(target_groups, math.ceil(target_groups * oversample)) - target_groups
            if extra_needed <= 0:
                return base_batch, data_iter

            extra_tasks: list[dict[str, tp.Any]] = []
            for _ in range(max(1, extra_needed * 2)):
                if len(extra_tasks) >= extra_needed:
                    break
                try:
                    raw_chunk, data_iter = BaseTrainer._get_next_batch(self.trainer, data_iter, dataloader)
                except StopIteration:
                    break
                if not (chunk_tasks := self._extract_tasks(raw_chunk)):
                    break
                extra_tasks.extend(chunk_tasks)

            if not extra_tasks:
                return base_batch, data_iter
            return {
                "tasks": [*base_tasks, *extra_tasks[:extra_needed]],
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
        if isinstance(attached := getattr(spec, "prime_hub_source", None), PrimeHubEnvironments):
            return attached
        return PrimeHubEnvironments.from_config(prime_hub_envs) if prime_hub_envs is not None else None

    def _is_harness_rollout_mode(self) -> bool:
        """Deterministically detect TITO-gateway rollout mode identically on all hosts without instantiating envs."""
        from easydel.environments.harnesses import HarnessEnvironment
        from easydel.environments.prime_hub import PrimeHubEnvironments, PrimeHubEnvSpec, PrimeVerifiersEnvironment

        if bool(getattr(getattr(self, "_prime_hub_source", None), "uses_tito_gateway", False)):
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
                s = spec.strip().lower()
                if s in _HARNESS_ENV_NAMES or s in _PRIME_ENV_NAMES or s.startswith(_PRIME_ENV_PREFIXES):
                    return True
            elif isinstance(spec, type) and issubclass(spec, (HarnessEnvironment, PrimeVerifiersEnvironment)):
                return True
            elif isinstance(spec, collections.abc.Mapping):
                name = str(spec.get("name") or spec.get("type") or "").strip().lower()
                mode = str(spec.get("rollout_mode") or spec.get("prime_rollout_mode") or "auto").strip().lower()
                if name in _HARNESS_ENV_NAMES or (name in _PRIME_ENV_NAMES and mode in {"auto", "gateway"}):
                    return True
            elif isinstance(spec, functools.partial) and spec.args and isinstance(spec.args[0], str):
                if spec.args[0].strip().lower() in (_HARNESS_ENV_NAMES | {"prime_hub", "prime_verifiers"}):
                    return True
            if isinstance(env_name := getattr(spec, "environment_name", None), str):
                n = env_name.strip().lower()
                if n in _HARNESS_ENV_NAMES or n.startswith(("harness:", "cli_harness:")):
                    return True
                if (n in _PRIME_ENV_NAMES or n.startswith("prime_hub")) and bool(
                    getattr(spec, "uses_tito_gateway", True)
                ):
                    return True
        return False

    def _can_use_continuous_esurge(self, state: tp.Any) -> bool:
        """Return True when non-blocking concurrent eSurge continuous batching is supported."""
        if not bool(getattr(self.arguments, "continuous_batching", True)):
            return False
        if self._generate_turn_fn is not None or self._episode_runner is not None:
            return False
        if callable(can_cb := getattr(self.trainer, "can_use_continuous_rollout", None)):
            return bool(can_cb(state, extra_args=self.arguments))
        from ..base_trainer import BaseTrainer

        return bool(BaseTrainer.can_use_continuous_rollout(self.trainer, state, extra_args=self.arguments))

    @staticmethod
    def _resolve_accepted_env_keys(spec: tp.Any) -> frozenset[str] | None:
        """Return accepted constructor parameter names if the target env has no ``**kwargs``."""
        target_cls: type | None = None
        if isinstance(spec, str):
            target_cls = Registry.get("environment", spec)
        elif (
            isinstance(spec, collections.abc.Mapping)
            and isinstance(name := (spec.get("name") or spec.get("type")), str)
            and name
        ):
            target_cls = Registry.get("environment", name)
        elif isinstance(spec, type):
            target_cls = spec
        if target_cls is None:
            return None
        try:
            sig = inspect.signature(target_cls.__init__)
        except (TypeError, ValueError):
            return None
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return None
        return frozenset(name for name in sig.parameters if name != "self")

    @staticmethod
    def _infer_trainer_type(trainer: tp.Any) -> str | None:
        trainer_cls = type(trainer)
        return next(
            (n for n in Registry.list_implementations("trainer") if Registry.get("trainer", n) is trainer_cls), None
        )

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
            if (comp_len := updated.get("max_completion_length")) is not None:
                updated["max_new_tokens"] = int(comp_len)
        if "max_length" in params and "max_length" not in updated and "max_length" not in explicit_keys:
            if isinstance(default_ml := params["max_length"].default, int):
                eff_p = updated.get("max_prompt_length")
                if (
                    eff_p is None
                    and "max_prompt_length" in params
                    and isinstance(params["max_prompt_length"].default, int)
                ):
                    eff_p = params["max_prompt_length"].default
                eff_c = updated.get("max_new_tokens") or updated.get("max_completion_length")
                if eff_c is None and "max_new_tokens" in params and isinstance(params["max_new_tokens"].default, int):
                    eff_c = params["max_new_tokens"].default
                if eff_p is not None and eff_c is not None and (needed := int(eff_p) + int(eff_c)) > default_ml:
                    updated["max_length"] = needed
        return updated

    @property
    def tracker(self) -> EyvanTracker:
        inner = getattr(self, "trainer", None)
        if isinstance(inner_tracker := getattr(inner, "tracker", None), EyvanTracker):
            return inner_tracker
        inner_args = getattr(inner, "arguments", None)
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
        if base_cfg is None or isinstance(base_cfg, collections.abc.Mapping):
            cfg_cls = Registry.get_or_raise("trainer-arguments", base_type)
            cfg_params = inspect.signature(cfg_cls).parameters
            if base_cfg is None:
                raw_dict: dict[str, tp.Any] = {}
                for key in (*_BASE_CFG_FORWARD_KEYS, *EYVAN_CONFIG_FIELDS):
                    if key in cfg_params and (val := getattr(cfg, key, None)) is not None:
                        raw_dict[key] = list(val) if isinstance(val, list) else val
                base_cfg = cfg_cls(**self._ensure_online_dpo_lengths(cfg_cls, raw_dict))
            else:
                raw_dict = dict(base_cfg)
                if "model_name" not in base_cfg and "model_name" in cfg_params and cfg.model_name is not None:
                    raw_dict["model_name"] = cfg.model_name
                if bool(cfg.async_mode) and raw_dict.get("async_mode") is None and "async_mode" in cfg_params:
                    raw_dict["async_mode"] = True
                for key in (*_DIST_FORWARD_KEYS, *EYVAN_CONFIG_FIELDS):
                    if key not in base_cfg and key in cfg_params and (val := getattr(cfg, key, None)) is not None:
                        raw_dict[key] = list(val) if isinstance(val, list) else val
                raw_dict = self._ensure_online_dpo_lengths(cfg_cls, raw_dict, explicit_keys=base_cfg.keys())
                base_cfg = _reconstruct_base_config(cfg_cls, raw_dict)
        else:
            if bool(getattr(cfg, "dynamic_sequence_buckets", False)) and hasattr(base_cfg, "dynamic_sequence_buckets"):
                base_cfg.dynamic_sequence_buckets = True
            if (
                getattr(cfg, "sequence_length_buckets", None) is not None
                and getattr(base_cfg, "sequence_length_buckets", None) is None
                and hasattr(base_cfg, "sequence_length_buckets")
            ):
                base_cfg.sequence_length_buckets = cfg.sequence_length_buckets

        self._sync_eyvan_config_and_context(
            cfg, base_cfg, model=model or model_state, env_name=getattr(self, "_eyvan_tag_env_name", None)
        )

        ctor_params: collections.abc.Mapping[str, inspect.Parameter] = {}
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
        uses_student = "student_model" in ctor_params and "model" not in ctor_params
        if model is not None:
            ctor_kwargs.setdefault("student_model", model) if uses_student else ctor_kwargs.__setitem__("model", model)
        if model_state is not None:
            if "model_state" in ctor_params or accepts_var_kw:
                ctor_kwargs["model_state"] = model_state
            else:
                ctor_kwargs.setdefault("student_model" if uses_student else "model", model_state)
        if reward_funcs is None and ("reward_funcs" in ctor_params or accepts_var_kw):
            from easydel.trainers.group_relative_policy_optimization import GRPOTrainer
            from easydel.trainers.online_dpo_trainer import OnlineDPOTrainer
            from easydel.trainers.proximal_policy_optimization_trainer import PPOTrainer

            if isinstance(trainer_cls, type) and issubclass(trainer_cls, (GRPOTrainer, PPOTrainer, OnlineDPOTrainer)):
                reward_funcs = agent_flow_supplied_reward
        if reward_funcs is not None:
            ctor_kwargs["reward_funcs"] = reward_funcs
        return trainer_cls(**ctor_kwargs)

    def _close_owned_env_runtime(self) -> None:
        runtime = getattr(self, "_owned_env_runtime", None)
        self._owned_env_runtime = None
        if callable(close_fn := getattr(runtime, "close", None)):
            try:
                close_fn()
            except Exception as exc:
                logger.warning("AgentFlow owned env runtime close() failed (%s): %s", type(exc).__name__, exc)

    def _create_owned_env_runtime(self) -> tp.Any:
        from easydel.environments import KiriRuntime, SandboxPool

        endpoints = self.arguments.environment_endpoints
        runtime = (
            SandboxPool(endpoints, backend=self.arguments.environment_backend)
            if endpoints
            else KiriRuntime(backend=self.arguments.environment_backend)
        )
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
        if isinstance(spec, (str, collections.abc.Mapping)):
            from easydel.environments import AutoEnvironment, make_environment_factory

            if is_prime_hub_spec(spec):
                return AutoEnvironment.as_factory(spec)
            created_runtime = False
            try:
                if isinstance(spec, str):
                    created_runtime = True
                    return make_environment_factory(spec, runtime=self._create_owned_env_runtime())
                merged = dict(spec)
                if merged.get("runtime") is None:
                    merged["runtime"] = self._create_owned_env_runtime()
                    created_runtime = True
                return make_environment_factory(merged)
            except BaseException:
                if created_runtime:
                    self._close_owned_env_runtime()
                raise
        return lambda **_kw: spec

    def _gather_array(self, arr: tp.Any) -> jax.Array:
        all_gather = getattr(self.trainer, "_all_gather", None)
        if callable(all_gather) and (
            "_all_gather" in getattr(self.trainer, "__dict__", {})
            or getattr(getattr(self.trainer, "model", None), "mesh", None) is not None
        ):
            return all_gather(arr)
        return jnp.asarray(arr)

    def _gather_batch(self, batch: dict[str, tp.Any]) -> dict[str, tp.Any]:
        return {k: self._gather_array(v) if isinstance(v, (jax.Array, np.ndarray)) else v for k, v in batch.items()}

    def _proc_objs(self, *, tok_first: bool = True) -> tuple[tp.Any, ...]:
        proc = getattr(self.trainer, "processing_class", None)
        if proc is None:
            return ()
        tok = getattr(proc, "tokenizer", None)
        pair = (tok, proc) if tok_first else (proc, tok)
        return tuple(obj for obj in pair if obj is not None)

    def _resolve_eos_token_ids(self) -> list[int]:
        eos_ids: list[int] = []

        def _extend(raw: tp.Any) -> None:
            if raw is None:
                return
            items = (
                raw.reshape(-1).tolist()
                if isinstance(raw, np.ndarray)
                else (raw if isinstance(raw, (list, tuple, set)) else (raw,))
            )
            eos_ids.extend(int(x) for x in items if x is not None)

        try:
            _extend(getattr(self.trainer, "_eos_token_id", None))
        except Exception:
            pass
        if not eos_ids:
            for obj in self._proc_objs(tok_first=True):
                _extend(getattr(obj, "eos_token_id", None))
                if eos_ids:
                    break
        return list(dict.fromkeys(eos_ids))

    def _resolve_pad_token_id(self) -> int:
        try:
            if (pad_id := getattr(self.trainer, "_pad_token_id", None)) is not None:
                return int(pad_id)
        except Exception:
            pass
        for obj in self._proc_objs(tok_first=True):
            if (val := getattr(obj, "pad_token_id", None)) is not None:
                return int(val)
        eos_ids = self._resolve_eos_token_ids()
        return eos_ids[0] if eos_ids else 0

    def _resolve_special_token_str(self, attr: str) -> str:
        for obj in self._proc_objs(tok_first=False):
            if isinstance(val := getattr(obj, attr, None), str) and val:
                return val
        return ""

    def _resolve_chat_template_kwargs(self) -> dict[str, tp.Any]:
        raw = getattr(getattr(self.trainer, "arguments", None), "chat_template_kwargs", None) or getattr(
            self.arguments, "chat_template_kwargs", None
        )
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
        kwargs: dict[str, tp.Any] = {"tokenize": tokenize, "add_generation_prompt": add_generation_prompt}
        if tools is not None:
            kwargs["tools"] = tools
        kwargs.update(self._resolve_chat_template_kwargs())
        try:
            return apply_fn(messages, **kwargs)
        except TypeError:
            return apply_fn(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    def _generation_prompt_suffix(self) -> str | None:
        if "_cached_generation_suffix" in self.__dict__:
            return self.__dict__["_cached_generation_suffix"]
        suffix: str | None = None
        apply_fn = getattr(getattr(self.trainer, "processing_class", None), "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = str(
                    self._apply_chat_template(apply_fn, [{"role": "user", "content": _TEMPLATE_PROBE}], tokenize=False)
                )
                if (pos := rendered.find(_TEMPLATE_PROBE)) >= 0:
                    suffix = rendered[pos + len(_TEMPLATE_PROBE) :].rstrip() or None
            except Exception:
                suffix = None
        self.__dict__["_cached_generation_suffix"] = suffix
        return suffix

    def _is_chat_templated(self, prompt: str) -> bool:
        suffix = self._generation_prompt_suffix()
        return bool(suffix) and prompt.rstrip().endswith(suffix)

    def _format_initial_prompt(self, prompt: str) -> str:
        if self.arguments.skip_apply_chat_template or self._is_chat_templated(prompt):
            return prompt
        apply_fn = getattr(getattr(self.trainer, "processing_class", None), "apply_chat_template", None)
        if callable(apply_fn):
            try:
                return str(self._apply_chat_template(apply_fn, [{"role": "user", "content": prompt}], tokenize=False))
            except Exception:
                return prompt
        return prompt

    def _format_initial_messages(self, messages: list[dict[str, str]]) -> str:
        plain = "\n".join(m["content"] for m in messages)
        if self.arguments.skip_apply_chat_template:
            return plain
        apply_fn = getattr(getattr(self.trainer, "processing_class", None), "apply_chat_template", None)
        if callable(apply_fn):
            try:
                return str(self._apply_chat_template(apply_fn, list(messages), tokenize=False))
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
        """Render an observation as a prefix-diffed chat-template delta appended to ``history``."""
        apply_fn = getattr(getattr(self.trainer, "processing_class", None), "apply_chat_template", None)
        if not callable(apply_fn) or not history or history[-1].get("role") != "assistant":
            return None
        try:
            base = str(self._apply_chat_template(apply_fn, list(history), tokenize=False, add_generation_prompt=False))
            full = str(
                self._apply_chat_template(apply_fn, [*history, {"role": "user", "content": raw_obs}], tokenize=False)
            )
        except Exception:
            return None
        if not full.startswith(base):
            return None
        delta = full[len(base) :]
        eos = self._resolve_special_token_str("eos_token")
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
            if (pos := probed.find(_TEMPLATE_PROBE)) >= 0:
                closing = probed[pos + len(_TEMPLATE_PROBE) :]
        except Exception:
            closing = None
        if closing is not None:
            if ends_with_eos and eos and closing.startswith(eos):
                closing = closing[len(eos) :]
        else:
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
            if (
                delta := self._render_observation_delta(raw_obs, history=history, ends_with_eos=ends_with_eos)
            ) is not None:
                return delta
        apply_fn = getattr(getattr(self.trainer, "processing_class", None), "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = str(
                    self._apply_chat_template(apply_fn, [{"role": "user", "content": raw_obs}], tokenize=False)
                )
                bos = self._resolve_special_token_str("bos_token")
                if bos and rendered.startswith(bos):
                    rendered = rendered[len(bos) :]
                eos = self._resolve_special_token_str("eos_token")
                return f"{'' if ends_with_eos else eos}\n{rendered}"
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
        inner_args = getattr(self.trainer, "arguments", None)
        requested = (
            self.arguments.per_turn_max_tokens
            or getattr(inner_args, "max_completion_length", None)
            or self.arguments.max_completion_length
        )
        if requested is None:
            return None
        req_int = max(1, int(requested))
        if inner_args is not None:
            try:
                from easydel.trainers._shared import esurge_generation

                return esurge_generation.clamp_new_tokens_to_bound(
                    inner_args, prompt_len=int(prompt_len), max_new_tokens=req_int
                )
            except Exception:
                pass
        p_w, c_w = self._resolve_widths()
        bound = p_w + c_w
        return max(1, bound - int(prompt_len)) if (bound > 0 and prompt_len + req_int > bound) else req_int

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
        clipped = [row[-(total_bound - 1) :] if len(row) >= total_bound else (row or [pad_id]) for row in prompts_ids]
        max_len = max(len(r) for r in clipped)
        arr_np = np.full((len(clipped), max_len), pad_id, dtype=np.int32)
        mask_np = np.zeros((len(clipped), max_len), dtype=np.int32)
        for i, row in enumerate(clipped):
            arr_np[i, : len(row)] = row
            mask_np[i, : len(row)] = 1

        overrides: dict[str, tp.Any] = {"num_return_sequences": 1}
        if self.arguments.per_turn_max_tokens is not None or max_len > p_w:
            if (clamped := self._resolve_turn_max_new_tokens(max_len)) is not None:
                overrides["max_new_tokens"] = int(clamped)

        with self._rollout_lock:
            self._rollout_call_count += 1
            results = rollout_fn(
                input_ids=jnp.asarray(arr_np, dtype=jnp.int32),
                attention_mask=jnp.asarray(mask_np, dtype=jnp.int32),
                state=state,
                apply_chat_template=False,
                shard_inputs=False,
                all_gather=False,
                release_runtime_after_generation=False,
                config_overrides=overrides,
            )

        c_all = to_host_numpy(results.completion_ids).astype(np.int32, copy=False)
        raw_mask = getattr(results, "completion_mask", None)
        m_all = (
            to_host_numpy(raw_mask).astype(np.int32, copy=False)
            if raw_mask is not None
            else (c_all != pad_id).astype(np.int32)
        )
        raw_lps = getattr(results, "sampling_per_token_logps", None)
        if raw_lps is None:
            raw_lps = getattr(results, "logprobs", None)
        lp_all = to_host_numpy(raw_lps).astype(np.float32, copy=False) if raw_lps is not None else None

        outputs: list[tuple[list[int], str, list[float] | None]] = []
        for i in range(len(clipped)):
            m_row = m_all[i].tolist()
            kept = [int(t) for t, m in zip(c_all[i].tolist(), m_row, strict=True) if m]
            lp_list = (
                [float(x) for x, m in zip(lp_all[i].tolist(), m_row, strict=True) if m] if lp_all is not None else None
            )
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
            return self._env_factory(**{k: v for k, v in task.items() if k in self._env_accepted_keys})
        return self._env_factory(**task)

    @staticmethod
    def _safe_close_env(env: tp.Any) -> None:
        if callable(close_fn := getattr(env, "close", None)):
            try:
                close_fn()
            except Exception as exc:
                logger.warning("AgentFlow env.close() failed (%s): %s", type(exc).__name__, exc)

    def _prepare_initial_prompt(
        self, reset_res: tp.Any, task: dict[str, tp.Any]
    ) -> tuple[str, list[dict[str, str]], list[int], bool]:
        prompt_source = reset_res.observation or task.get("prompt", "")
        if _is_message_list(prompt_source):
            prompt_messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt_source]
            initial_prompt = self._format_initial_messages(prompt_messages)
        else:
            raw_prompt = str(prompt_source)
            prompt_messages = [{"role": "user", "content": raw_prompt}]
            initial_prompt = self._format_initial_prompt(raw_prompt)
        ids = self._encode_text(initial_prompt)
        prompt_width, _ = self._resolve_widths()
        clipped = len(ids) > prompt_width
        return initial_prompt, prompt_messages, (ids[-prompt_width:] if clipped else ids), clipped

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
        if env is None:
            env = self._instantiate_env(task)
        gen_cb = generate_turn_cb or (
            lambda p_ids, p_txt, t_idx: self._default_generate_turn(state, p_ids, p_txt, t_idx)
        )
        try:
            if stop_event is not None and stop_event.is_set():
                return _error_episode(
                    prompt_index,
                    group_id,
                    self._encode_text(str(task.get("prompt", ""))),
                    error_reason="straggler_cutoff",
                )
            if self._episode_runner is not None:
                return self._episode_runner(env, gen_cb, task, self.arguments)

            reset_res = env.reset()
            initial_prompt, prompt_messages, initial_prompt_ids, prompt_clipped = self._prepare_initial_prompt(
                reset_res, task
            )
            if reset_res.info.get("env_error") or (stop_event is not None and stop_event.is_set()):
                return _error_episode(
                    prompt_index,
                    group_id,
                    initial_prompt_ids,
                    error_reason=_resolve_cutoff_reason(reset_res.info, stop_event, "reset_error"),
                    prompt_clipped=prompt_clipped,
                )

            acc = _EpisodeAccumulator(
                prompt_index, group_id, initial_prompt, initial_prompt_ids, prompt_clipped, prompt_messages
            )
            eos_id_set = set(self._resolve_eos_token_ids())
            obs_cap = self._resolve_obs_token_cap()
            from easydel.trainers._shared.continuous_rollout import SessionCutoffError, TurnTimeoutError

            for turn_idx in range(self.arguments.max_turns):
                if stop_event is not None and stop_event.is_set():
                    acc.env_failed, acc.error_reason = True, "straggler_cutoff"
                    break
                ctx_ids, ctx_text = acc.build_context(self)
                try:
                    act_ids, act_text, act_lps = gen_cb(ctx_ids, ctx_text, turn_idx)
                except TurnTimeoutError:
                    acc.env_failed, acc.error_reason = True, "turn_timeout"
                    break
                except SessionCutoffError:
                    acc.env_failed, acc.error_reason = True, "straggler_cutoff"
                    break
                except RuntimeError as exc:
                    if stop_event is not None and (stop_event.is_set() or "aborted" in str(exc).lower()):
                        acc.env_failed = True
                        acc.error_reason = "straggler_cutoff" if stop_event.is_set() else "turn_aborted"
                        break
                    raise

                try:
                    step_res = env.step(act_text)
                except Exception as exc:
                    acc.record_step_error(self, act_ids, exc)
                    break

                keep_going = acc.record_turn(
                    self,
                    turn_idx,
                    ctx_text,
                    act_ids,
                    act_text,
                    act_lps,
                    step_res,
                    eos_id_set=eos_id_set,
                    obs_cap=obs_cap,
                    is_last_turn=(turn_idx + 1) >= self.arguments.max_turns,
                )
                if not keep_going:
                    break

            return acc.finalize(reward_mode=self.arguments.reward_mode, gamma=float(self.arguments.gamma))
        except Exception as exc:
            show_tb = not self._logged_episode_error
            self._logged_episode_error = True
            logger.warning("AgentFlow episode failed (%s): %s", type(exc).__name__, exc, exc_info=show_tb)
            raise
        finally:
            if close_env:
                self._safe_close_env(env)

    def _decode_prompt_rows(self, ids: tp.Any, mask: tp.Any) -> list[str]:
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
            rows.append(
                raw
                if (self.arguments.skip_apply_chat_template or self._is_chat_templated(raw))
                else self._decode_ids(kept)
            )
        return rows

    def _extract_tasks(self, batch: tp.Any) -> list[dict[str, tp.Any]]:
        if isinstance(batch, (list, tuple)):
            out: list[dict[str, tp.Any]] = []
            for item in batch:
                if not isinstance(item, collections.abc.Mapping):
                    out.append({"prompt": str(item)})
                    continue
                task = dict(item)
                raw_p = task.get("prompt")
                if not (isinstance(raw_p, str) or _is_message_list(raw_p)):
                    for id_k, mask_k in (("prompt_ids", "prompt_mask"), ("input_ids", "attention_mask")):
                        if task.get(id_k) is not None:
                            ids = np.asarray(task[id_k])
                            ids_2d = ids[None, :] if ids.ndim == 1 else ids
                            raw_m = task.get(mask_k)
                            m_arr = np.asarray(raw_m) if raw_m is not None else None
                            mask_2d = m_arr[None, :] if (m_arr is not None and m_arr.ndim == 1) else m_arr
                            task["prompt"] = self._decode_prompt_rows(ids_2d, mask_2d)[0]
                            break
                    else:
                        task.setdefault("prompt", "")
                out.append(task)
            return out

        if "tasks" in batch and isinstance(batch["tasks"], list):
            return [dict(t) if isinstance(t, collections.abc.Mapping) else {"prompt": str(t)} for t in batch["tasks"]]

        prompts = batch.get("prompts")
        raw_prompts = batch.get("prompt")
        if prompts is None and isinstance(raw_prompts, (list, tuple)) and raw_prompts:
            if all(isinstance(p, str) for p in raw_prompts) or all(_is_message_list(p) for p in raw_prompts):
                prompts = list(raw_prompts)
        if prompts is None and "prompt_ids" in batch:
            prompts = self._decode_prompt_rows(batch["prompt_ids"], batch.get("prompt_mask"))
        if prompts is None and "input_ids" in batch:
            prompts = self._decode_prompt_rows(batch["input_ids"], batch.get("attention_mask"))
        prompts = prompts if prompts is not None else [""]

        n = len(prompts)
        skip = {"prompts", "prompt", "prompt_ids", "prompt_mask", "input_ids", "attention_mask"}
        return [
            {
                "prompt": prompts[i],
                **{k: v[i] for k, v in batch.items() if k not in skip and isinstance(v, (list, tuple)) and len(v) == n},
            }
            for i in range(n)
        ]

    def _resolve_group_size(self, is_train: bool) -> int:
        inner_args = getattr(self.trainer, "arguments", None)
        if self._is_online_dpo():
            if self.arguments.group_size is not None:
                return max(2, int(self.arguments.group_size))
            val = getattr(inner_args, "generation_num_return_sequences", None)
            return max(2, int(val)) if val is not None else 2
        if not is_train:
            if getattr(inner_args, "advantage_estimator", None) != "leave_one_out":
                return 1
            if getattr(inner_args, "num_generations_eval", None) is not None:
                return int(inner_args.num_generations_eval)
        if self.arguments.group_size is not None:
            return int(self.arguments.group_size)
        for attr in ("num_generations", "num_return_sequences"):
            if (val := getattr(inner_args, attr, None)) is not None and int(val) > 0:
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
            rem = comp_width - int(self.arguments.max_turns) * int(self.arguments.per_turn_max_tokens)
            return max(0, rem // max(1, int(self.arguments.max_turns) - 1))
        return None

    def _compute_advantages(self, rewards: np.ndarray, valid_mask: np.ndarray, group_size: int) -> np.ndarray:
        """Compute per-episode advantages over valid (non-``env_error``) rows only."""
        rewards = np.asarray(rewards, dtype=np.float64)
        valid = (np.asarray(valid_mask, dtype=np.float64) > 0.0) & np.isfinite(rewards)
        out = np.zeros(rewards.shape, dtype=np.float64)
        scale_raw = getattr(getattr(self.trainer, "arguments", None), "scale_rewards", "group")
        scale = ("group" if scale_raw else "none") if isinstance(scale_raw, bool) else str(scale_raw).lower()
        if scale not in {"group", "batch", "batch_advantage", "none"}:
            raise ValueError(
                f"Invalid value for scale_rewards: {scale}. Must be 'batch', 'batch_advantage', 'group', or 'none'."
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
                if scale == "group":
                    out[idx] /= vals.std() + 1e-4
                scored[idx] = True
            if scored.any() and scale == "batch":
                out[scored] /= rewards[valid].std() + 1e-4
            if scored.sum() >= 2 and scale == "batch_advantage":
                out[scored] = (out[scored] - out[scored].mean()) / (out[scored].std() + 1e-4)
            return out.astype(np.float32)

        def _norm(idx: np.ndarray, *, do_scale: bool) -> None:
            sel = idx[valid[idx]]
            if sel.size >= 2:
                vals = rewards[sel]
                centred = vals - vals.mean()
                out[sel] = centred / (vals.std() + 1e-4) if do_scale else centred

        all_idx = np.arange(rewards.shape[0])
        if scale == "batch_advantage":
            size = max(1, int(group_size))
            centred = np.zeros(rewards.shape, dtype=np.float64)
            in_stats = np.zeros(rewards.shape, dtype=bool)
            for g in range(max(1, rewards.shape[0] // size)):
                sel = all_idx[g * size : (g + 1) * size]
                sel = sel[valid[sel]]
                if sel.size:
                    centred[sel] = rewards[sel] - rewards[sel].mean()
                    in_stats[sel] = True
            if (vals := centred[in_stats]).size >= 2:
                out[in_stats] = (vals - vals.mean()) / (vals.std() + 1e-4)
            return out.astype(np.float32)

        if scale == "batch":
            _norm(all_idx, do_scale=True)
            return out.astype(np.float32)
        if group_size <= 1:
            return np.where(valid, rewards, 0.0).astype(np.float32)

        for g in range(max(1, rewards.shape[0] // max(1, group_size))):
            _norm(all_idx[g * group_size : (g + 1) * group_size], do_scale=scale != "none")
        return out.astype(np.float32)

    def _is_trainer_cls(self, module_path: str, cls_name: str) -> bool:
        return isinstance(self.trainer, getattr(importlib.import_module(module_path), cls_name))

    def _is_online_dpo(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.online_dpo_trainer", "OnlineDPOTrainer")

    def _is_ppo_family(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.proximal_policy_optimization_trainer", "PPOTrainer")

    def _is_ssd(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.ssd_trainer", "SSDTrainer")

    def _is_seq_kd(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.seq_kd_trainer", "SeqKDTrainer")

    def _is_on_policy_distillation(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.on_policy_distillation_trainer", "OnPolicyDistillationTrainer")

    def _is_gkd(self) -> bool:
        return self._is_trainer_cls("easydel.trainers.generalized_knowledge_distillation_trainer", "GKDTrainer")

    def _is_distillation_or_preference_family(self) -> bool:
        return self._is_gkd() or self._is_on_policy_distillation() or self._is_seq_kd() or self._is_ssd()

    def _resolve_ref_state(self, state: tp.Any) -> tp.Any:
        bypass_fn = getattr(self.trainer, "_uses_ref_bypass_loop_core", None)
        return state if (callable(bypass_fn) and bool(bypass_fn())) else getattr(self.trainer, "ref_state", None)

    def _build_preference_pair_batch(
        self, eb: _EpisodeBatch, group_size: int
    ) -> tuple[dict[str, tp.Any], dict[str, float]]:
        """Turn grouped episodes into one static-shape DPO chosen/rejected pair per group."""
        rewards = [float(ep.episode_reward) for ep in eb.episodes]
        selection = select_group_preference_pairs(rewards, [not ep.env_error for ep in eb.episodes], group_size)
        chosen_rows, rejected_rows, use_pair = [], [], []
        skipped_mismatch = 0
        for g, pair in enumerate(selection.pairs):
            if pair is not None:
                c, r = pair
                if np.array_equal(eb.prompt_ids_np[c], eb.prompt_ids_np[r]) and np.array_equal(
                    eb.prompt_mask_np[c], eb.prompt_mask_np[r]
                ):
                    chosen_rows.append(c)
                    rejected_rows.append(r)
                    use_pair.append(True)
                    continue
                skipped_mismatch += 1
            filler = g * group_size
            chosen_rows.append(filler)
            rejected_rows.append(filler)
            use_pair.append(False)

        c_idx, r_idx = np.asarray(chosen_rows, dtype=np.int64), np.asarray(rejected_rows, dtype=np.int64)
        keep = np.asarray(use_pair, dtype=np.int32)[:, None]
        batch = self._gather_batch(
            {
                "prompt_input_ids": eb.prompt_ids_np[c_idx],
                "prompt_attention_mask": eb.prompt_mask_np[c_idx],
                "chosen_input_ids": eb.comp_ids_np[c_idx],
                "chosen_attention_mask": eb.comp_attn_np[c_idx],
                "chosen_loss_mask": eb.comp_mask_np[c_idx] * keep,
                "rejected_input_ids": eb.comp_ids_np[r_idx],
                "rejected_attention_mask": eb.comp_attn_np[r_idx],
                "rejected_loss_mask": eb.comp_mask_np[r_idx] * keep,
            }
        )
        num_pairs = int(sum(use_pair))
        rewards_np, used = np.asarray(rewards, dtype=np.float64), np.asarray(use_pair, dtype=bool)
        return batch, {
            "agent_flow/dpo_pairs": float(num_pairs),
            "agent_flow/dpo_groups": float(len(selection.pairs)),
            "agent_flow/dpo_skipped_ties": float(selection.skipped_ties),
            "agent_flow/dpo_skipped_insufficient_valid": float(selection.skipped_insufficient),
            "agent_flow/dpo_skipped_prompt_mismatch": float(skipped_mismatch),
            "agent_flow/dpo_reward_margin": float(np.mean(rewards_np[c_idx[used]] - rewards_np[r_idx[used]]))
            if num_pairs
            else 0.0,
        }

    def _resolve_episode_bucket_widths(
        self, prompt_width: int, max_comp_width: int, max_observed_comp: int
    ) -> tuple[int, int]:
        supports_fn = getattr(self.trainer, "supports_dynamic_sequence_buckets", None)
        resolve_fn = getattr(self.trainer, "resolve_dynamic_sequence_widths", None)
        inner_args = getattr(self.trainer, "arguments", None)
        outer_enabled = bool(getattr(self.arguments, "dynamic_sequence_buckets", False))
        if callable(supports_fn) and callable(resolve_fn):
            if outer_enabled and inner_args is not None and hasattr(inner_args, "dynamic_sequence_buckets"):
                inner_args.dynamic_sequence_buckets = True
            if supports_fn():
                return resolve_fn(
                    prompt_width=prompt_width,
                    max_comp_width=max_comp_width,
                    max_observed_comp_len=max_observed_comp,
                    sequence_length_buckets=getattr(self.arguments, "sequence_length_buckets", None),
                    sync_multihost=False,
                )
        elif outer_enabled:
            return resolve_dynamic_sequence_widths(
                prompt_width=prompt_width,
                max_comp_width=max_comp_width,
                max_observed_comp_len=max_observed_comp,
                sequence_length_buckets=getattr(self.arguments, "sequence_length_buckets", None),
                loss_type=getattr(inner_args, "loss_type", None),
            )
        return prompt_width, max_comp_width

    def _adapt_ppo_batch(self, eb: _EpisodeBatch, *, state: tp.Any) -> tuple[dict[str, tp.Any], tp.Any, tp.Any]:
        input_ids = self._gather_array(jnp.concatenate([eb.prompt_ids, eb.completion_ids], axis=1))
        attention_mask = self._gather_array(jnp.concatenate([eb.prompt_mask, eb.completion_attention_mask], axis=1))
        inner_args = getattr(self.trainer, "arguments", None)
        adv_2d = jnp.broadcast_to(jnp.asarray(eb.advantages_np)[:, None], eb.completion_ids.shape)
        ret_2d = jnp.broadcast_to(jnp.asarray(eb.rewards_safe_np)[:, None], eb.completion_ids.shape)
        pos_thresh = float(getattr(inner_args, "positive_reward_threshold", 0.0))
        positive_mask = jnp.asarray((eb.rewards_safe_np > pos_thresh) & (eb.valid_np > 0.0), dtype=jnp.float32)
        old_values = jnp.zeros_like(ret_2d)

        score_fn = getattr(self.trainer, "_score_rollout_policy_and_values", None)
        can_score = (
            callable(score_fn)
            and state is not None
            and (
                "_score_rollout_policy_and_values" in getattr(self.trainer, "__dict__", {})
                or callable(getattr(self.trainer, "compute_rollout_logps_values", None))
            )
        )
        if can_score:
            scored_lps, scored_vals = score_fn(state, input_ids, attention_mask)
            old_logps = eb.lp_arr if eb.lp_arr is not None else jnp.asarray(scored_lps)[:, -eb.comp_width :]
            if scored_vals is not None:
                old_values = jnp.asarray(scored_vals)[:, -eb.comp_width :]
        elif eb.lp_arr is not None:
            old_logps = eb.lp_arr
        else:
            raise RuntimeError(
                "AgentFlowTrainer with a PPO-family trainer needs per-token sampling logprobs from "
                "`generate_turn_fn`/rollout, or a trainer that can score rollouts "
                "(`_score_rollout_policy_and_values`) and a policy state."
            )

        ref_logps_for_kl: tp.Any = None
        compute_adv_ret = getattr(self.trainer, "_compute_advantages_and_returns", None)
        if (
            callable(compute_adv_ret)
            and inner_args is not None
            and hasattr(inner_args, "lam")
            and hasattr(inner_args, "gamma")
        ):
            mask_bool = eb.completion_mask.astype(jnp.bool_)
            old_lps_m = jnp.where(mask_bool, old_logps.astype(jnp.float32), 0.0)
            old_vals_m = jnp.where(mask_bool, old_values.astype(jnp.float32), 0.0)
            kl_coef = float(getattr(inner_args, "kl_coef", 0.0) or 0.0)
            ref_state = self._resolve_ref_state(state)
            compute_ref = getattr(self.trainer, "compute_refmodel_logps", None)
            if kl_coef != 0.0 and ref_state is not None and callable(compute_ref):
                ref_lps = compute_ref(ref_state.graphstate, ref_state.graphother, input_ids, attention_mask)
                ref_lps = jnp.where(mask_bool, jnp.asarray(ref_lps)[:, -eb.comp_width :].astype(jnp.float32), 0.0)
                ref_logps_for_kl = self._gather_array(ref_lps)
                kl = compute_masked_kl_penalty(
                    ref_lps, old_lps_m, mask_bool, kl_estimator=getattr(inner_args, "kl_estimator", "k1")
                )
                non_score_reward = -kl_coef * kl
            else:
                non_score_reward = jnp.zeros_like(old_lps_m)

            batch_sz = int(eb.comp_mask_np.shape[0])
            active_pos = [np.flatnonzero(eb.comp_mask_np[b] > 0) for b in range(batch_sz)]
            max_active = max((int(pos.size) for pos in active_pos), default=0)
            if max_active > 0:
                g_idx_np = np.zeros((batch_sz, max_active), dtype=np.int32)
                p_mask_np = np.zeros((batch_sz, max_active), dtype=np.float32)
                p_score_np = np.zeros((batch_sz, max_active), dtype=np.float32)
                for b, pos in enumerate(active_pos):
                    if pos.size:
                        g_idx_np[b, : pos.size] = pos.astype(np.int32)
                        p_mask_np[b, : pos.size] = 1.0
                        p_score_np[b, pos.size - 1] = float(eb.rewards_safe_np[b])
                r_idx, g_idx, p_mask = jnp.arange(batch_sz)[:, None], jnp.asarray(g_idx_np), jnp.asarray(p_mask_np)
                p_rewards = (non_score_reward[r_idx, g_idx] * p_mask + jnp.asarray(p_score_np)) * p_mask
                p_vals = old_vals_m[r_idx, g_idx] * p_mask
                whiten_fn = getattr(self.trainer, "_masked_whiten", None)
                if bool(getattr(inner_args, "whiten_rewards", False)) and callable(whiten_fn):
                    p_rewards = whiten_fn(p_rewards, p_mask, shift_mean=False) * p_mask
                p_adv, p_ret, _ = compute_adv_ret(p_rewards, p_vals, p_mask)
                if bool(getattr(inner_args, "whiten_advantages", False)) and callable(whiten_fn):
                    p_adv = whiten_fn(p_adv, p_mask, shift_mean=True) * p_mask
                flat_r = np.concatenate(
                    [np.full(pos.size, b, dtype=np.int32) for b, pos in enumerate(active_pos) if pos.size]
                )
                flat_c = np.concatenate([pos.astype(np.int32) for pos in active_pos if pos.size])
                flat_pc = np.concatenate([np.arange(pos.size, dtype=np.int32) for pos in active_pos if pos.size])
                zeros = jnp.zeros((batch_sz, eb.comp_width), dtype=jnp.float32)
                adv_2d = zeros.at[flat_r, flat_c].set(p_adv[flat_r, flat_pc])
                ret_2d = zeros.at[flat_r, flat_c].set(p_ret[flat_r, flat_pc])
            else:
                adv_2d = ret_2d = jnp.zeros((batch_sz, eb.comp_width), dtype=jnp.float32)

        cm_f32 = eb.completion_mask.astype(jnp.float32)
        final_batch = self._gather_batch(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "completion_mask": eb.completion_mask,
                "rewards": jnp.asarray(eb.rewards_safe_np),
                "returns": ret_2d,
                "advantages": adv_2d,
                "old_values": old_values,
                "old_logps": old_logps,
                "positive_mask": positive_mask,
                "num_items_in_batch": jnp.sum(cm_f32),
                "num_positive_tokens": jnp.sum(cm_f32 * positive_mask[:, None]),
            }
        )
        return final_batch, ref_logps_for_kl, final_batch.get("old_logps")

    def _adapt_distillation_batch(self, eb: _EpisodeBatch) -> dict[str, tp.Any]:
        if self._is_ssd():
            return self._gather_batch(
                {
                    "prompt_ids": eb.prompt_ids,
                    "prompt_mask": eb.prompt_mask,
                    "completion_ids": eb.completion_ids,
                    "completion_mask": eb.completion_mask,
                    "completion_attention_mask": eb.completion_attention_mask,
                }
            )
        input_ids = jnp.concatenate([eb.prompt_ids, eb.completion_ids], axis=1)
        attention_mask = jnp.concatenate([eb.prompt_mask, eb.completion_attention_mask], axis=1)
        full_cm = jnp.concatenate([jnp.zeros_like(eb.prompt_mask), eb.completion_mask], axis=1)
        if self._is_on_policy_distillation():
            out = {"input_ids": input_ids, "attention_mask": attention_mask, "completion_mask": full_cm}
        else:
            labels = jnp.where(full_cm > 0, input_ids, jnp.asarray(-100, dtype=input_ids.dtype))
            out = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
            if self._is_gkd():
                out.update(
                    {
                        "prompt_ids": eb.prompt_ids,
                        "prompt_mask": eb.prompt_mask,
                        "completion_ids": eb.completion_ids,
                        "completion_mask": full_cm,
                        "action_mask": full_cm,
                        "rewards": jnp.asarray(eb.rewards_safe_np),
                    }
                )
        return self._gather_batch(out)

    def _adapt_grpo_batch(
        self, eb: _EpisodeBatch, *, state: tp.Any, is_train: bool, metrics: dict[str, float]
    ) -> tuple[dict[str, tp.Any], tp.Any, tp.Any, np.ndarray]:
        inner_args = getattr(self.trainer, "arguments", None)
        force_old = bool(getattr(self.trainer, "_async_grpo_force_old_logps", False))
        steps_per_gen = max(
            1,
            int(
                getattr(self.trainer, "steps_per_generation", None)
                or getattr(inner_args, "steps_per_generation", None)
                or 1
            ),
        )
        base_rows = len(eb.episodes)
        fixed_step_rows = (
            base_rows // steps_per_gen
            if (steps_per_gen > 1 and base_rows > 0 and base_rows % steps_per_gen == 0)
            else max(1, base_rows)
        )

        g_p_ids, g_p_mask, g_c_ids, g_c_mask, g_c_attn = (
            eb.prompt_ids,
            eb.prompt_mask,
            eb.completion_ids,
            eb.completion_mask,
            eb.completion_attention_mask,
        )
        g_adv, g_rew, g_val, g_lp_arr, g_lp_np = eb.advantages_np, eb.rewards_safe_np, eb.valid_np, eb.lp_arr, eb.lp_np
        icepop_mask_np = eb.comp_mask_np

        if is_train and eb.compaction_segments > 0 and not force_old:
            e_p, e_c, e_a, e_ca = list(eb.prompt_rows), list(eb.comp_rows), list(eb.act_rows), list(eb.comp_attn_rows)
            e_adv, e_rew, e_val = eb.advantages_np.tolist(), eb.rewards_safe_np.tolist(), eb.valid_np.tolist()
            exp_has_lps = eb.has_lps and all(seg.logprobs is not None for ep in eb.episodes for seg in ep.prior_segments)
            e_lp = [ep.logprobs or [] for ep in eb.episodes] if exp_has_lps else []

            for i, ep in enumerate(eb.episodes):
                bad = eb.invalid_rows[i]
                for seg in ep.prior_segments:
                    e_p.append(seg.prompt_token_ids)
                    e_c.append(seg.completion_token_ids)
                    e_a.append([0] * len(seg.action_mask) if bad else seg.action_mask)
                    e_ca.append([0] * len(seg.completion_token_ids) if bad else [1] * len(seg.completion_token_ids))
                    e_adv.append(float(eb.advantages_np[i]))
                    e_rew.append(float(eb.rewards_safe_np[i]))
                    e_val.append(float(eb.valid_np[i]))
                    if exp_has_lps:
                        e_lp.append(seg.logprobs or [])

            for _ in range((fixed_step_rows - (len(e_p) % fixed_step_rows)) % fixed_step_rows):
                e_p.append([eb.pad_id])
                e_c.append([])
                e_a.append([])
                e_ca.append([])
                e_adv.append(0.0)
                e_rew.append(0.0)
                e_val.append(0.0)
                if exp_has_lps:
                    e_lp.append([])

            gp_np, gpm_np = _pad_left_2d(e_p, width=eb.prompt_width, pad_value=eb.pad_id)
            gc_np = _pad_right_2d(e_c, width=eb.comp_width, pad_value=eb.pad_id, dtype=np.int32)
            gcm_np = _pad_right_2d(e_a, width=eb.comp_width, pad_value=0, dtype=np.int32)
            gca_np = _pad_right_2d(e_ca, width=eb.comp_width, pad_value=0, dtype=np.int32)
            g_p_ids, g_p_mask = self._gather_array(gp_np), self._gather_array(gpm_np)
            g_c_ids, g_c_mask, g_c_attn = (
                self._gather_array(gc_np),
                self._gather_array(gcm_np),
                self._gather_array(gca_np),
            )
            g_adv, g_rew, g_val = (
                np.asarray(e_adv, dtype=np.float32),
                np.asarray(e_rew, dtype=np.float32),
                np.asarray(e_val, dtype=np.float32),
            )
            icepop_mask_np = gcm_np
            metrics["agent_flow/action_tokens"] = float(np.sum(gcm_np))
            g_lp_np = _pad_right_2d(e_lp, width=eb.comp_width, pad_value=0.0, dtype=np.float32) if exp_has_lps else None
            g_lp_arr = self._gather_array(g_lp_np) if g_lp_np is not None else None

        if is_train and callable(getattr(self.trainer, "_store_buffered_grpo_batch", None)):
            try:
                self.trainer._pending_grpo_step_rows = fixed_step_rows
            except AttributeError:
                pass

        out: dict[str, tp.Any] = {
            "prompt_ids": g_p_ids,
            "prompt_mask": g_p_mask,
            "completion_ids": g_c_ids,
            "completion_mask": g_c_mask,
            "completion_attention_mask": g_c_attn,
            "advantages": jnp.asarray(g_adv),
            "environment_rewards": jnp.asarray(g_rew),
            "difficulty_weights": jnp.asarray(g_val, dtype=jnp.float32),
            "num_items_in_batch": jnp.sum(g_c_mask),
        }
        if g_lp_arr is not None:
            out["sampling_per_token_logps"] = out["old_per_token_logps"] = g_lp_arr
            if is_train and getattr(inner_args, "esurge_importance_sampling_correction", False):
                out["behavior_per_token_logps"] = g_lp_arr.astype(jnp.float32)
        elif is_train and any(
            getattr(inner_args, k, None) is not None
            for k in ("off_policy_k3_threshold", "off_policy_min_acceptance", "startup_behavior_k3_max")
        ):
            raise ValueError("AgentFlow off-policy checks require sampling log probabilities for every action.")

        needs_is = bool(getattr(inner_args, "esurge_importance_sampling_correction", False)) and g_lp_arr is not None
        reuse_span = (
            int(reuse_fn()) if callable(reuse_fn := getattr(self.trainer, "_generation_reuse_span", None)) else 1
        )
        total_rows = int(g_p_ids.shape[0])
        eff_chunks = total_rows // fixed_step_rows if (fixed_step_rows > 0 and total_rows % fixed_step_rows == 0) else 1
        needs_old = is_train and (needs_is or ((force_old or reuse_span > 1 or eff_chunks > 1) and g_lp_arr is None))

        cached_full: tuple[jax.Array, jax.Array, dict[str, tp.Any]] | None = None

        def _get_full() -> tuple[jax.Array, jax.Array, dict[str, tp.Any]]:
            nonlocal cached_full
            if cached_full is None:
                from easydel.trainers.group_relative_policy_optimization.grpo_trainer import (
                    normalize_generation_model_kwargs,
                )

                cached_full = (
                    self._gather_array(jnp.concatenate([g_p_ids, g_c_ids], axis=1)),
                    self._gather_array(jnp.concatenate([g_p_mask, g_c_attn], axis=1)),
                    normalize_generation_model_kwargs(None),
                )
            return cached_full

        def _run_chunked(
            ids_all: jax.Array, mask_all: jax.Array, fn: tp.Callable[[jax.Array, jax.Array], jax.Array]
        ) -> jax.Array:
            tot = int(ids_all.shape[0])
            step_rows = fixed_step_rows if (fixed_step_rows > 0 and tot % fixed_step_rows == 0) else tot
            cfg_c = getattr(inner_args, "ref_logps_chunk_size", None)
            chunk = (
                cfg_c
                if (isinstance(cfg_c, int) and 0 < cfg_c < step_rows and step_rows % cfg_c == 0)
                else max(1, step_rows)
            )
            if chunk >= tot:
                return fn(ids_all, mask_all)
            return jnp.concatenate(
                [fn(ids_all[s : s + chunk], mask_all[s : s + chunk]) for s in range(0, tot, chunk)], axis=0
            )

        if needs_old:
            if callable(compute_state := getattr(self.trainer, "compute_state_logps", None)) and state is not None:
                full_ids, full_mask, empty_kw = _get_full()
                v_chunk = getattr(inner_args, "logprob_vocab_chunk_size", None)
                out["old_per_token_logps"] = self._gather_array(
                    _run_chunked(
                        full_ids,
                        full_mask,
                        lambda ci, cm: compute_state(
                            state, ci, cm, empty_kw, prompt_length=eb.prompt_width, logprob_vocab_chunk_size=v_chunk
                        ),
                    )
                )
            if needs_is and callable(is_fn := getattr(self.trainer, "_esurge_importance_sampling_ratio", None)):
                out["importance_sampling_ratio"] = is_fn(out["old_per_token_logps"], g_lp_arr, g_c_mask)

        if float(getattr(inner_args, "beta", 0.0) or 0.0) != 0.0:
            compute_ref = getattr(self.trainer, "compute_refmodel_logps", None)
            ref_state = self._resolve_ref_state(state)
            if callable(compute_ref) and ref_state is not None:
                full_ids, full_mask, empty_kw = _get_full()
                call_ref = getattr(self.trainer, "_call_compute_refmodel_logps", None)
                p_len = int(g_p_ids.shape[1])

                def _call_ref_chunk(ci: jax.Array, cm: jax.Array) -> jax.Array:
                    if callable(call_ref):
                        try:
                            return call_ref(
                                ref_state.graphstate, ref_state.graphother, ci, cm, empty_kw, prompt_length=p_len
                            )
                        except ValueError as exc:
                            if "pjit does not support kwargs" not in str(exc):
                                raise
                    return compute_ref(ref_state.graphstate, ref_state.graphother, ci, cm, empty_kw)

                ref_lps = _run_chunked(full_ids, full_mask, _call_ref_chunk)
                if ref_lps.shape[1] == full_ids.shape[1]:
                    ref_lps = ref_lps[:, p_len:]
                out["ref_per_token_logps"] = self._gather_array(ref_lps)
            else:
                out["ref_per_token_logps"] = (
                    g_lp_arr if g_lp_arr is not None else jnp.zeros_like(g_c_ids, dtype=jnp.float32)
                )

        final_batch = self._gather_batch(out)
        pol_lps = final_batch.get("old_per_token_logps")
        return (
            final_batch,
            final_batch.get("ref_per_token_logps"),
            (g_lp_np if pol_lps is None else pol_lps),
            icepop_mask_np,
        )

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
        max_observed_comp = max(
            [len(r) for r in comp_rows]
            + [len(seg.completion_token_ids) for ep in episodes for seg in ep.prior_segments],
            default=0,
        )
        prompt_width, comp_width = self._resolve_episode_bucket_widths(prompt_width, max_comp_width, max_observed_comp)

        invalid_rows = [bool(ep.env_error or not np.isfinite(ep.episode_reward)) for ep in episodes]
        act_rows = [
            [0] * len(ep.action_mask) if bad else ep.action_mask for ep, bad in zip(episodes, invalid_rows, strict=True)
        ]
        comp_attn_rows = [
            [0] * len(ep.completion_token_ids) if bad else [1] * len(ep.completion_token_ids)
            for ep, bad in zip(episodes, invalid_rows, strict=True)
        ]

        prompt_ids_np, prompt_mask_np = _pad_left_2d(prompt_rows, width=prompt_width, pad_value=pad_id)
        comp_ids_np = _pad_right_2d(comp_rows, width=comp_width, pad_value=pad_id, dtype=np.int32)
        comp_mask_np = _pad_right_2d(act_rows, width=comp_width, pad_value=0, dtype=np.int32)
        comp_attn_np = _pad_right_2d(comp_attn_rows, width=comp_width, pad_value=0, dtype=np.int32)

        rewards_np = np.asarray([ep.episode_reward for ep in episodes], dtype=np.float32)
        valid_np = np.asarray([0.0 if bad else 1.0 for bad in invalid_rows], dtype=np.float32)
        ep_action_tokens = [
            max(0, int(sum(ep.action_mask) + sum(sum(seg.action_mask) for seg in ep.prior_segments))) for ep in episodes
        ]

        from easydel.environments.rewards import shape_group_token_efficiency_rewards

        eff_w = float(getattr(self.arguments, "token_efficiency_weight", 0.0) or 0.0)
        eff_over_w = float(getattr(self.arguments, "token_efficiency_overlong_weight", 0.0) or 0.0)
        eff_soft = getattr(self.arguments, "token_efficiency_soft_budget", None)
        eff_max = (
            max(int(eff_soft) + 1, int(max_comp_width))
            if (eff_soft is not None and int(max_comp_width) > int(eff_soft))
            else None
        )
        shaped_list, eff_stats = shape_group_token_efficiency_rewards(
            rewards_np.tolist(),
            valid_np.tolist(),
            ep_action_tokens,
            group_size=max(1, int(group_size)),
            weight=eff_w,
            pass_threshold=float(getattr(self.arguments, "token_efficiency_pass_threshold", 0.5)),
            soft_token_budget=eff_soft,
            max_token_budget=eff_max,
            overlong_weight=eff_over_w,
        )
        adv_source = (
            np.asarray(shaped_list, dtype=np.float32)
            if (eff_w > 0.0 or (eff_soft is not None and eff_over_w > 0.0))
            else rewards_np
        )
        rewards_safe_np = np.where(valid_np > 0.0, adv_source, 0.0).astype(np.float32)
        advantages_np = self._compute_advantages(adv_source, valid_np, group_size)

        clipped_count = sum(
            1
            for ep in episodes
            if ep.prompt_clipped
            or len(ep.prompt_token_ids) > prompt_width
            or len(ep.completion_token_ids) > max_comp_width
            or any(
                s.prompt_clipped
                or len(s.prompt_token_ids) > prompt_width
                or len(s.completion_token_ids) > max_comp_width
                for s in ep.prior_segments
            )
        )
        valid_bool = valid_np > 0.0
        ep_obs_tokens = [max(0, int(sum(len(t.observation_token_ids) for t in ep.turns))) for ep in episodes]
        ep_truncated = [
            bool(any(t.truncated for t in ep.turns) or len(ep.completion_token_ids) > max_comp_width) for ep in episodes
        ]
        pass_rate = float(np.mean(rewards_np[valid_bool] > 0.0)) if np.any(valid_bool) else 0.0
        truncation_rate = float(np.mean(ep_truncated)) if episodes else 0.0
        eff_g = max(1, int(group_size))
        zero_var_flags = [
            (gv := rewards_np[s : min(s + eff_g, len(episodes))][valid_bool[s : min(s + eff_g, len(episodes))]]).size < 2
            or bool(np.isclose(float(np.std(gv)), 0.0, atol=1e-8))
            for s in range(0, len(episodes), eff_g)
        ]
        zero_var_frac = float(np.mean(zero_var_flags)) if zero_var_flags else 0.0
        finite_vals = rewards_np[np.isfinite(rewards_np)]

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
            "agent_flow/total_training_segments": float(len(episodes) + compaction_segments),
            "agent_flow/pass_rate": pass_rate,
            "rl/pass_rate": pass_rate,
            "agent_flow/zero_var_group_frac": zero_var_frac,
            "rl/zero_var_group_frac": zero_var_frac,
            "agent_flow/truncation_rate": truncation_rate,
            "rl/truncation_rate": truncation_rate,
            "agent_flow/seq_bucket_total": float(prompt_width + comp_width),
            "agent_flow/seq_bucket_completion": float(comp_width),
            "agent_flow/max_completion_tokens": float(max_observed_comp),
        }

        has_lps = all(ep.logprobs is not None for ep in episodes)
        lp_np = (
            _pad_right_2d([ep.logprobs or [] for ep in episodes], width=comp_width, pad_value=0.0, dtype=np.float32)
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
        eb = _EpisodeBatch(
            episodes=episodes,
            pad_id=pad_id,
            prompt_width=prompt_width,
            comp_width=comp_width,
            compaction_segments=compaction_segments,
            prompt_rows=prompt_rows,
            comp_rows=comp_rows,
            act_rows=act_rows,
            comp_attn_rows=comp_attn_rows,
            invalid_rows=invalid_rows,
            prompt_ids_np=prompt_ids_np,
            prompt_mask_np=prompt_mask_np,
            comp_ids_np=comp_ids_np,
            comp_mask_np=comp_mask_np,
            comp_attn_np=comp_attn_np,
            prompt_ids=self._gather_array(prompt_ids_np),
            prompt_mask=self._gather_array(prompt_mask_np),
            completion_ids=self._gather_array(comp_ids_np),
            completion_mask=self._gather_array(comp_mask_np),
            completion_attention_mask=self._gather_array(comp_attn_np),
            rewards_np=rewards_np,
            rewards_safe_np=rewards_safe_np,
            valid_np=valid_np,
            advantages_np=advantages_np,
            has_lps=has_lps,
            lp_np=lp_np,
            lp_arr=self._gather_array(lp_np) if lp_np is not None else None,
            ep_action_tokens=ep_action_tokens,
            ep_obs_tokens=ep_obs_tokens,
            ep_truncated=ep_truncated,
        )

        ref_logps_for_kl: tp.Any = None
        policy_logps_for_kl: tp.Any = lp_np
        icepop_comp_mask_np = comp_mask_np

        if self._is_online_dpo():
            final_batch, pair_metrics = self._build_preference_pair_batch(eb, group_size)
            metrics.update(pair_metrics)
        elif self._is_ppo_family():
            final_batch, ref_logps_for_kl, policy_logps_for_kl = self._adapt_ppo_batch(eb, state=state)
        elif self._is_distillation_or_preference_family():
            final_batch = self._adapt_distillation_batch(eb)
        else:
            final_batch, ref_logps_for_kl, policy_logps_for_kl, icepop_comp_mask_np = self._adapt_grpo_batch(
                eb, state=state, is_train=is_train, metrics=metrics
            )

        icepop_active_ratios = (
            emit_icepop_metrics(metrics, is_ratio_val, icepop_comp_mask_np, prefixes=("agent_flow", "rl"))
            if (is_ratio_val := final_batch.get("importance_sampling_ratio")) is not None
            else None
        )
        num_primary = len(episodes)

        def _slice_primary(arr: tp.Any) -> tp.Any:
            return (
                arr[:num_primary]
                if (arr is not None and hasattr(arr, "shape") and int(arr.shape[0]) > num_primary)
                else arr
            )

        self._log_eyvan_agent_flow_telemetry(
            eb,
            state=state,
            is_train=is_train,
            policy_logps=_slice_primary(policy_logps_for_kl),
            ref_logps=_slice_primary(ref_logps_for_kl),
            icepop_active_ratios=icepop_active_ratios,
        )
        return final_batch, metrics

    def _log_eyvan_agent_flow_telemetry(
        self,
        eb: _EpisodeBatch,
        *,
        state: tp.Any,
        is_train: bool,
        policy_logps: tp.Any = None,
        ref_logps: tp.Any = None,
        icepop_active_ratios: np.ndarray | None = None,
    ) -> None:
        if not eb.episodes:
            return
        cur_step = extract_step(state, fallback=0)
        policy_version = resolve_policy_version(self.trainer, state, cur_step)
        env_name = getattr(self, "_eyvan_env_name", None) or resolve_env_name(
            getattr(self, "_env_spec", None), fallback="agent_flow"
        )

        prompt_cache: dict[int, str] = {}
        tracked: list[TrackedEpisode] = []
        for idx, ep in enumerate(eb.episodes):
            p_idx = int(ep.prompt_index)
            if p_idx not in prompt_cache:
                prompt_cache[p_idx] = (
                    self._decode_ids(ep.prompt_token_ids)
                    if ep.prompt_token_ids
                    else (ep.turns[0].prompt_text if ep.turns else "")
                )
            ep_r = float(ep.episode_reward)
            fin_sr = [float(r) for r in ep.step_rewards if math.isfinite(float(r))]
            tracked.append(
                TrackedEpisode(
                    reward=ep_r,
                    turns=tuple(
                        TrackedTurn(
                            reward=float(t.reward),
                            action_text=t.action_text,
                            action_tokens=len(t.action_token_ids),
                            obs_tokens=len(t.observation_token_ids),
                            terminated=bool(t.terminated),
                            truncated=bool(t.truncated),
                            mean_logprob=(
                                float(np.mean(np.asarray(t.logprobs, dtype=np.float64))) if t.logprobs else None
                            ),
                        )
                        for t in ep.turns
                    ),
                    num_steps=len(ep.turns),
                    action_tokens=eb.ep_action_tokens[idx],
                    truncated=bool(eb.ep_truncated[idx]),
                    success=bool((not ep.env_error) and math.isfinite(ep_r) and ep_r > 0.0),
                    env=env_name,
                    group_key=f"p{p_idx}",
                    episode_id=f"s{cur_step}-p{ep.prompt_index}-g{ep.group_id}",
                    prompt_text=prompt_cache[p_idx],
                    response_text=_format_agent_flow_transcript(ep, decode_ids=self._decode_ids),
                    extra={
                        "action_tokens": float(eb.ep_action_tokens[idx]),
                        "obs_tokens": float(eb.ep_obs_tokens[idx]),
                        "truncated": float(bool(eb.ep_truncated[idx])),
                        "env_error": float(bool(ep.env_error)),
                        "prompt_clipped": float(bool(ep.prompt_clipped)),
                        "mean_turn_reward": float(sum(fin_sr) / len(fin_sr)) if fin_sr else 0.0,
                    },
                )
            )

        payload = dict(
            step=cur_step,
            is_train=is_train,
            env_name=env_name,
            policy_version=policy_version,
            advantages=eb.advantages_np,
            comp_mask=eb.comp_mask_np,
            policy_logps=policy_logps,
            ref_logps=ref_logps,
            reward_dist_values=eb.rewards_np,
            length_dist_key="rl/action_tokens_dist",
            icepop_active_ratios=icepop_active_ratios,
        )
        if callable(track_fn := getattr(self.trainer, "track_agentic_episodes", None)):
            track_fn(tracked, **payload)
        else:
            self.tracker.log_agentic_episodes(tracked, **payload)

    def _decode_ids_raw(self, ids: list[int]) -> str:
        tok = getattr(self.trainer, "processing_class", None)
        if tok is None:
            return "".join(chr(max(32, min(126, int(i)))) for i in ids)
        try:
            text = str(tok.decode(ids, skip_special_tokens=False))
        except TypeError:
            text = str(tok.decode(ids))
        eos = self._resolve_special_token_str("eos_token")
        return text[: -len(eos)] if (eos and text.endswith(eos)) else text

    def _parse_harness_turn_output(self, raw_text: str, token_ids: list[int], logprobs: list[float] | None) -> tp.Any:
        from easydel.environments.harnesses import GatewayTurnOutput

        reasoning_text: str | None = None
        visible = raw_text
        if (m_full := re.search(r"<think>(.*?)</think>", visible, flags=re.DOTALL)) is not None:
            reasoning_text = m_full.group(1).strip()
            visible = (visible[: m_full.start()] + visible[m_full.end() :]).strip()
        elif "</think>" in visible:
            head, tail = visible.split("</think>", 1)
            reasoning_text = head.removeprefix("<think>").strip()
            visible = tail.strip()

        def _parse_tc(block: str) -> dict[str, tp.Any] | None:
            body = block.strip()
            if (fn_m := re.search(r"<function=([^>\s]+)>(.*?)</function>", body, flags=re.DOTALL)) is not None:
                args_dict: dict[str, tp.Any] = {}
                for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", fn_m.group(2), flags=re.DOTALL):
                    pval = pm.group(2).strip()
                    try:
                        args_dict[pm.group(1).strip()] = json.loads(pval)
                    except Exception:
                        args_dict[pm.group(1).strip()] = pval
                return {
                    "type": "function",
                    "function": {"name": fn_m.group(1).strip(), "arguments": json.dumps(args_dict, ensure_ascii=False)},
                }
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and "name" in obj:
                    raw_args = obj.get("arguments", {})
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    return {"type": "function", "function": {"name": str(obj["name"]), "arguments": args_str}}
            except Exception:
                pass
            return None

        tool_calls: list[dict[str, tp.Any]] = []
        spans: list[tuple[int, int]] = []
        for tc_m in re.finditer(r"<tool_call>(.*?)</tool_call>", visible, flags=re.DOTALL):
            if (parsed := _parse_tc(tc_m.group(1))) is not None:
                tool_calls.append(parsed)
                spans.append((tc_m.start(), tc_m.end()))
        if spans:
            chunks, cur = [], 0
            for s, e in spans:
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
        self, messages: list[dict[str, tp.Any]], tools: list[dict[str, tp.Any]] | None
    ) -> list[int]:
        tok = getattr(self.trainer, "processing_class", None)
        apply_fn = getattr(tok, "apply_chat_template", None)
        if not callable(apply_fn):
            return self._encode_text("\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages))

        if tools is not None or (messages and messages[0].get("role") == "system"):
            return self._encode_text(
                str(self._apply_chat_template(apply_fn, list(messages), tokenize=False, tools=tools))
            )

        prefix_msgs = [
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
            cache = getattr(self, "_harness_template_sentinel_cache", None)
            if cache is None:
                cache = self._harness_template_sentinel_cache = {}
            if (base := cache.get(cache_key)) is None:
                base = str(self._apply_chat_template(apply_fn, prefix_msgs, tokenize=False, add_generation_prompt=False))
                if len(cache) >= 128:
                    cache.pop(next(iter(cache)))
                cache[cache_key] = base
            full = str(self._apply_chat_template(apply_fn, [*prefix_msgs, *messages], tokenize=False))
            if full.startswith(base):
                return self._encode_text(full[len(base) :])
        except Exception:
            pass
        return self._encode_text(str(self._apply_chat_template(apply_fn, list(messages), tokenize=False)))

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
        prompt_fallback = lambda: self._encode_text(str(task.get("prompt", "")))  # noqa: E731
        if stop_event is not None and stop_event.is_set():
            return _error_episode(p_idx, grp_id, prompt_fallback(), error_reason="straggler_cutoff")
        try:
            r0 = env.reset()
            if r0.info.get("env_error") or (stop_event is not None and stop_event.is_set()):
                return _error_episode(
                    p_idx,
                    grp_id,
                    prompt_fallback(),
                    error_reason=_resolve_cutoff_reason(r0.info, stop_event, "reset_error"),
                )
            step_res = env.step("")
            trajs = list(getattr(env, "last_trajectories", ()))
            if bool(step_res.info.get("env_error")) or not trajs:
                step_reason = step_res.info.get("error_reason") or (
                    "straggler_cutoff"
                    if (stop_event is not None and stop_event.is_set())
                    else ("harness_timeout" if step_res.info.get("harness_timed_out") else "env_error")
                )
                return _error_episode(p_idx, grp_id, prompt_fallback(), error_reason=str(step_reason))

            prompt_w, _ = self._resolve_widths()

            def _split_tito(t: tp.Any) -> tuple[list[int], list[int], list[int], list[float] | None, bool]:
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
                return (
                    p_ids,
                    ids_all[first_act:],
                    amask_all[first_act:],
                    (lps_all[first_act:] if lps_all is not None else None),
                    p_clipped,
                )

            prior_segments: list[AgentFlowCompactedSegment] = []
            all_turns: list[AgentFlowTurn] = []
            for seg_idx, prior_traj in enumerate(trajs[:-1]):
                sp, sc, sa, slp, sclip = _split_tito(prior_traj)
                if not any(sa):
                    continue
                prior_segments.append(AgentFlowCompactedSegment(sp, sc, sa, slp, sclip, seg_idx))
                for t_item in _reconstruct_turns_from_tito(
                    prompt_ids=sp,
                    comp_ids=sc,
                    comp_amask=sa,
                    comp_lps=slp,
                    final_reward=0.0,
                    decode_ids=self._decode_ids,
                ):
                    all_turns.append(
                        dataclasses.replace(t_item, turn_index=len(all_turns), terminated=False, truncated=False)
                    )

            prompt_ids, comp_ids, comp_amask, comp_lps, prompt_clipped = _split_tito(trajs[-1])
            for t_item in _reconstruct_turns_from_tito(
                prompt_ids=prompt_ids,
                comp_ids=comp_ids,
                comp_amask=comp_amask,
                comp_lps=comp_lps,
                final_reward=float(step_res.reward),
                decode_ids=self._decode_ids,
                truncated=bool(getattr(step_res, "truncated", False)),
            ):
                all_turns.append(dataclasses.replace(t_item, turn_index=len(all_turns)))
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
            return _error_episode(p_idx, grp_id, prompt_fallback(), error_reason=type(exc).__name__)

    def _compaction_limit(self, total_bound: int) -> int | None:
        return total_bound if bool(getattr(self.arguments, "allow_harness_compaction", True)) else None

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
        from easydel.trainers._shared import continuous_rollout, esurge_generation

        inner_args = getattr(self.trainer, "arguments", None) or self.arguments
        processor = getattr(self.trainer, "processing_class", None)
        p_w, c_w = self._resolve_widths()
        total_bound = max(1, p_w + c_w)
        pad_id = self._resolve_pad_token_id()
        default_turn_cap = self._resolve_turn_max_new_tokens(p_w) or c_w
        eff_g = max(1, int(group_size))

        if callable(get_esurge := getattr(self.trainer, "get_rollout_esurge", None)):
            esurge = get_esurge(state=state, processor=processor, prompt_len=p_w, max_new_tokens=default_turn_cap)
        else:
            esurge = state.model.get_esurge(
                **esurge_generation.engine_kwargs(
                    inner_args, processor=processor, prompt_len=p_w, max_new_tokens=default_turn_cap
                )
            )
        self._rollout_call_count += 1

        if callable(resolve_sp := getattr(self.trainer, "resolve_rollout_sampling_params", None)):
            base_sp = resolve_sp(config_overrides={"num_return_sequences": 1}, require_logprobs=True, detokenize=False)
        else:
            base_sp = esurge_generation.resolve_sampling(inner_args, overrides={"num_return_sequences": 1})
            if base_sp.logprobs is None:
                base_sp.logprobs = 0
            if not getattr(base_sp, "stop", None):
                base_sp.detokenize = False

        def _serialize_wave(pair: tuple[list[AgentFlowEpisode], dict[str, float]]) -> bytes:
            eps, meta = pair
            return json.dumps(
                {"episodes": _episodes_to_payload(eps), "meta": meta}, allow_nan=True, ensure_ascii=False
            ).encode("utf-8")

        def _deserialize_wave(raw: bytes) -> tuple[list[AgentFlowEpisode], dict[str, float]]:
            if not raw:
                return [], {}
            parsed = json.loads(raw.decode("utf-8"))
            return _episodes_from_payload(parsed.get("episodes") or ()), dict(parsed.get("meta") or {})

        def _arg(name: str, default: tp.Any = None) -> tp.Any:
            val = getattr(self.arguments, name, None)
            return getattr(inner_args, name, default) if val is None else val

        def _leader_collect() -> tuple[list[AgentFlowEpisode], dict[str, float]]:
            session = continuous_rollout.ContinuousRolloutSession(
                esurge=esurge,
                base_sampling_params=base_sp,
                pad_token_id=pad_id,
                total_length_bound=total_bound,
                turn_timeout_seconds=_arg("turn_timeout_seconds"),
                straggler_cutoff_ratio=_arg("straggler_cutoff_ratio"),
                straggler_grace_seconds=float(_arg("straggler_grace_seconds", 15.0) or 0.0),
                decode_raw_fn=self._decode_ids_raw,
                decode_fn=self._decode_ids,
                resolve_turn_max_tokens_fn=self._resolve_turn_max_new_tokens,
                request_prefix="af-turn",
            )
            num_jobs = len(jobs)
            envs: list[tp.Any] = [None] * num_jobs
            finished: set[int] = set()
            by_prompt: dict[int, list[AgentFlowEpisode]] = {}
            comp_order: dict[int, int] = {}

            def _close_unfinished() -> None:
                with session.state_lock:
                    rem = [envs[i] for i in range(num_jobs) if i not in finished and envs[i] is not None]
                for env_obj in rem:
                    self._safe_close_env(env_obj)

            def _step_gen(ctx_tokens: list[int], _txt: str, _t_idx: int) -> tuple[list[int], str, list[float] | None]:
                t = session.generate_raw(ctx_tokens)
                return t.token_ids, t.text, t.logprobs

            try:
                for idx, (_, _, task) in enumerate(jobs):
                    envs[idx] = self._instantiate_env(task)
                is_gw = [continuous_rollout.is_gateway_environment(e) for e in envs]
                session.start_tito_gateway(
                    envs,
                    parse_output_fn=self._parse_harness_turn_output,
                    encode_messages_fn=self._encode_harness_messages,
                    model_name=str(getattr(self.arguments, "model_name", None) or "easydel-rl-policy"),
                    max_context_tokens=self._compaction_limit(total_bound),
                )

                def _run_one(idx: int) -> AgentFlowEpisode:
                    p_idx, grp_id, task = jobs[idx]
                    if is_gw[idx]:
                        ep = self._run_single_harness_episode(
                            envs[idx], p_idx, grp_id, task, idx=idx, stop_event=session.stop_event
                        )
                    else:
                        ep = self._run_episode(
                            state,
                            task,
                            p_idx,
                            grp_id,
                            generate_turn_cb=_step_gen,
                            env=envs[idx],
                            close_env=False,
                            stop_event=session.stop_event,
                        )
                    cut_reason: str | None = None
                    with session.state_lock:
                        finished.add(idx)
                        done_now = len(finished)
                        grp_list = by_prompt.setdefault(p_idx, [])
                        grp_list.append(ep)
                        if len(grp_list) >= eff_g and p_idx not in comp_order:
                            comp_order[p_idx] = len(comp_order)
                            if not session.stop_event.is_set() and done_now < num_jobs:
                                ready = _group_ready_count(by_prompt, eff_g, prefer_informative)
                                if ready >= target_num_groups:
                                    cut_reason = f"reached {ready}/{target_num_groups} ready groups"
                    if cut_reason is not None:
                        session.trigger_cutoff(
                            cut_reason, unfinished_count=max(0, num_jobs - done_now), extra_cleanup=_close_unfinished
                        )
                    else:
                        session.arm_straggler_cutoff(
                            done_now,
                            num_jobs,
                            extra_cleanup=_close_unfinished,
                            unfinished_count_fn=lambda: max(0, num_jobs - len(finished)),
                        )
                    return ep

                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    collected = [fut.result() for fut in [pool.submit(_run_one, i) for i in range(num_jobs)]]
            except BaseException:
                session.trigger_cutoff(
                    "exception", unfinished_count=max(0, num_jobs - len(finished)), extra_cleanup=_close_unfinished
                )
                raise
            finally:
                session.drain_and_close()
                for env in envs:
                    if env is not None:
                        self._safe_close_env(env)

            selected, sel_metrics = select_target_episode_groups(
                collected,
                target_num_groups=target_num_groups,
                group_size=eff_g,
                prefer_informative=prefer_informative,
                completion_order=comp_order,
            )
            sel_metrics.update(session.metrics("agent_flow"))
            return selected, sel_metrics

        return continuous_rollout.run_coordinated_esurge_session(
            esurge, leader_fn=_leader_collect, serialize_fn=_serialize_wave, deserialize_fn=_deserialize_wave
        )

    def _collect_harness_episodes_host0(
        self,
        envs: list[tp.Any],
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
        gen_batch_cb: tp.Callable[[list[list[int]], list[str], int], list[tuple[list[int], str, list[float] | None]]],
    ) -> list[AgentFlowEpisode]:
        from easydel.trainers._shared.continuous_rollout import start_tito_gateway_for_envs

        pending_q: queue.Queue[tuple[list[int], concurrent.futures.Future[tp.Any]] | None] = queue.Queue()
        active_lock = threading.Lock()
        remaining = len(jobs)
        turn_counter = 0

        def _gw_gen(ctx_tokens: list[int], _msgs: tp.Any, _tools: tp.Any) -> tp.Any:
            fut: concurrent.futures.Future[tp.Any] = concurrent.futures.Future()
            pending_q.put((list(ctx_tokens), fut))
            return fut.result()

        p_w, c_w = self._resolve_widths()
        gateway = start_tito_gateway_for_envs(
            envs,
            generate_fn=_gw_gen,
            encode_messages_fn=self._encode_harness_messages,
            model_name=str(getattr(self.arguments, "model_name", None) or "easydel-rl-policy"),
            max_context_tokens=self._compaction_limit(max(1, p_w + c_w)),
        )

        def _run_one(idx: int) -> AgentFlowEpisode:
            nonlocal remaining
            p_idx, grp_id, task = jobs[idx]
            try:
                return self._run_single_harness_episode(envs[idx], p_idx, grp_id, task, idx=idx)
            finally:
                with active_lock:
                    remaining -= 1
                    if remaining <= 0:
                        pending_q.put(None)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                ep_futs = [pool.submit(_run_one, i) for i in range(len(jobs))]
                while True:
                    with active_lock:
                        if remaining <= 0 and pending_q.empty():
                            break
                    try:
                        first = pending_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if first is None:
                        continue
                    batch_items = [first]
                    deadline = time.monotonic() + (2.0 if turn_counter == 0 else 1.0)
                    while True:
                        with active_lock:
                            target = remaining
                        if len(batch_items) >= max(1, target) or (left := deadline - time.monotonic()) <= 0:
                            break
                        try:
                            if (nxt := pending_q.get(timeout=min(0.05, left))) is not None:
                                batch_items.append(nxt)
                        except queue.Empty:
                            continue

                    ctx_ids = [item[0] for item in batch_items]
                    try:
                        raw_outs = gen_batch_cb(ctx_ids, [self._decode_ids(ids) for ids in ctx_ids], turn_counter)
                        turn_counter += 1
                    except BaseException as exc:
                        for _, fut in batch_items:
                            if not fut.done():
                                fut.set_exception(exc)
                        raise
                    for (_, fut), (tok_ids, _, lps) in zip(batch_items, raw_outs, strict=True):
                        if not fut.done():
                            fut.set_result(self._parse_harness_turn_output(self._decode_ids_raw(tok_ids), tok_ids, lps))
                return [fut.result() for fut in ep_futs]
        finally:
            gateway.close()

    def _collect_episodes_multihost(
        self, state: tp.Any, jobs: list[tuple[int, int, dict[str, tp.Any]]], workers: int
    ) -> list[AgentFlowEpisode]:
        from jax.experimental import multihost_utils

        _bcast = lambda arr: np.asarray(multihost_utils.broadcast_one_to_all(arr))  # noqa: E731

        def _bcast_bytes(op: int, data: bytes) -> None:
            _bcast(np.asarray([op, 0, 0, 0], dtype=np.int32))
            _bcast(np.asarray([len(data)], dtype=np.int32))
            if data:
                _bcast(np.frombuffer(data, dtype=np.uint8).copy())

        def _recv_bytes() -> bytes:
            n = int(_bcast(np.zeros((1,), dtype=np.int32))[0])
            return _bcast(np.zeros((n,), dtype=np.uint8)).tobytes() if n > 0 else b""

        if jax.process_index() != 0:
            while True:
                op, dim_a, dim_b, turn_idx = (int(x) for x in _bcast(np.zeros((4,), dtype=np.int32)))
                if op == 1:
                    ids_list = _bcast(np.zeros((dim_b,), dtype=np.int32)).tolist() if dim_b > 0 else []
                    self._default_generate_turn(state, ids_list, self._decode_ids(ids_list), turn_idx)
                    multihost_utils.sync_global_devices(f"agent_flow_post_turn_{turn_idx}")
                elif op == 2:
                    ids_2d = _bcast(np.zeros((dim_a, dim_b), dtype=np.int32))
                    lens_1d = _bcast(np.zeros((dim_a,), dtype=np.int32))
                    batch_ids = [ids_2d[i, : int(lens_1d[i])].tolist() for i in range(dim_a)]
                    self._default_generate_turns_batch(
                        state, batch_ids, [self._decode_ids(r) for r in batch_ids], turn_idx
                    )
                    multihost_utils.sync_global_devices(f"agent_flow_post_turn_batch_{turn_idx}")
                elif op == 0:
                    return _deserialize_episodes(_recv_bytes() or b"[]")
                else:
                    msg = _recv_bytes().decode("utf-8", errors="replace") or "host 0 episode collection failed"
                    raise RuntimeError(f"AgentFlow multi-host rollout aborted on host 0: {msg}")

        workers_in_turn = False

        def _synced_turn(p_ids: list[int], p_txt: str, t_idx: int) -> tuple[list[int], str, list[float] | None]:
            nonlocal workers_in_turn
            ids_np = np.asarray(p_ids, dtype=np.int32).reshape(-1)
            with self._rollout_lock:
                _bcast(np.asarray([1, 1, int(ids_np.size), int(t_idx)], dtype=np.int32))
                if ids_np.size > 0:
                    _bcast(ids_np)
                workers_in_turn = True
                res = self._default_generate_turn(state, ids_np.tolist(), p_txt, int(t_idx))
                multihost_utils.sync_global_devices(f"agent_flow_post_turn_{int(t_idx)}")
                workers_in_turn = False
                return res

        def _synced_batch(
            batch_ids: list[list[int]], batch_txts: list[str], t_idx: int
        ) -> list[tuple[list[int], str, list[float] | None]]:
            nonlocal workers_in_turn
            if not batch_ids:
                return []
            pad_id = self._resolve_pad_token_id()
            max_len = max(max(len(r), 1) for r in batch_ids)
            ids_2d = np.full((len(batch_ids), max_len), pad_id, dtype=np.int32)
            lens_1d = np.asarray([len(r) for r in batch_ids], dtype=np.int32)
            for i, row in enumerate(batch_ids):
                if row:
                    ids_2d[i, : len(row)] = row
            with self._rollout_lock:
                _bcast(np.asarray([2, len(batch_ids), max_len, int(t_idx)], dtype=np.int32))
                _bcast(ids_2d)
                _bcast(lens_1d)
                workers_in_turn = True
                res = self._default_generate_turns_batch(state, batch_ids, batch_txts, int(t_idx))
                multihost_utils.sync_global_devices(f"agent_flow_post_turn_batch_{int(t_idx)}")
                workers_in_turn = False
                return res

        use_batched = self._generate_turn_fn is None and callable(getattr(self.trainer, "rollout", None))
        try:
            if self._episode_runner is not None:
                episodes = [self._run_episode(state, t, p, g, generate_turn_cb=_synced_turn) for p, g, t in jobs]
            else:
                episodes = self._collect_episodes_lockstep_host0(
                    jobs, max(1, workers), _synced_turn, gen_batch_cb=_synced_batch if use_batched else None
                )
        except BaseException as exc:
            if not workers_in_turn:
                _bcast_bytes(-1, f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace"))
            raise

        _bcast_bytes(0, _serialize_episodes(episodes))
        return episodes

    def _collect_episodes_lockstep_host0(
        self,
        jobs: list[tuple[int, int, dict[str, tp.Any]]],
        workers: int,
        gen_cb: tp.Callable[[list[int], str, int], tuple[list[int], str, list[float] | None]],
        *,
        gen_batch_cb: tp.Callable[[list[list[int]], list[str], int], list[tuple[list[int], str, list[float] | None]]]
        | None = None,
        _preinstantiated_envs: list[tp.Any] | None = None,
    ) -> list[AgentFlowEpisode]:
        from easydel.trainers._shared import continuous_rollout

        num_jobs = len(jobs)
        envs: list[tp.Any] = list(_preinstantiated_envs) if _preinstantiated_envs is not None else [None] * num_jobs
        eos_id_set = set(self._resolve_eos_token_ids())
        try:
            if _preinstantiated_envs is None:
                for idx, (_, _, task) in enumerate(jobs):
                    envs[idx] = self._instantiate_env(task)

            is_gw = [continuous_rollout.is_gateway_environment(e) for e in envs]
            if envs and any(is_gw):
                batch_fn = gen_batch_cb or (
                    lambda ids_b, txts_b, t_idx: [gen_cb(i, x, t_idx) for i, x in zip(ids_b, txts_b, strict=True)]
                )
                return continuous_rollout.run_heterogeneous_lockstep_partition(
                    jobs,
                    is_gw,
                    gateway_runner=lambda gw_idxs, gw_jobs: self._collect_harness_episodes_host0(
                        [envs[i] for i in gw_idxs], gw_jobs, workers, batch_fn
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
                reset_futs = {pool.submit(envs[i].reset): i for i in range(num_jobs)}
                reset_res_list: list[tp.Any] = [None] * num_jobs
                for fut in concurrent.futures.as_completed(reset_futs):
                    reset_res_list[reset_futs[fut]] = fut.result()

                accs: list[_EpisodeAccumulator | None] = [None] * num_jobs
                active: list[int] = []
                episodes: list[AgentFlowEpisode | None] = [None] * num_jobs
                for idx, (p_idx, grp_id, task) in enumerate(jobs):
                    rr = reset_res_list[idx]
                    init_p, p_msgs, init_ids, p_clip = self._prepare_initial_prompt(rr, task)
                    if rr.info.get("env_error"):
                        episodes[idx] = _error_episode(p_idx, grp_id, init_ids, prompt_clipped=p_clip)
                    else:
                        accs[idx] = _EpisodeAccumulator(p_idx, grp_id, init_p, init_ids, p_clip, p_msgs)
                        active.append(idx)

                obs_cap = self._resolve_obs_token_cap()
                for turn_idx in range(self.arguments.max_turns):
                    if not active:
                        break
                    ctx_pairs = [accs[i].build_context(self) for i in active]  # type: ignore[union-attr]
                    b_ids, b_txts = [p[0] for p in ctx_pairs], [p[1] for p in ctx_pairs]
                    outs = (
                        gen_batch_cb(b_ids, b_txts, turn_idx)
                        if gen_batch_cb is not None
                        else [gen_cb(ci, ct, turn_idx) for ci, ct in ctx_pairs]
                    )
                    turn_actions = {
                        i: (act_ids, act_txt, act_lps, ctx_txt)
                        for i, ctx_txt, (act_ids, act_txt, act_lps) in zip(active, b_txts, outs, strict=True)
                    }

                    def _step_one(ep_idx: int, action_text: str) -> tuple[tp.Any | None, Exception | None]:
                        try:
                            return envs[ep_idx].step(action_text), None
                        except Exception as exc:
                            return None, exc

                    step_futs = {pool.submit(_step_one, i, turn_actions[i][1]): i for i in active}
                    outcomes = {step_futs[f]: f.result() for f in concurrent.futures.as_completed(step_futs)}

                    next_active: list[int] = []
                    is_last = (turn_idx + 1) >= self.arguments.max_turns
                    for idx in active:
                        acc = accs[idx]
                        assert acc is not None
                        act_ids, act_txt, act_lps, ctx_txt = turn_actions[idx]
                        step_res, step_exc = outcomes[idx]
                        if step_exc is not None:
                            acc.record_step_error(self, act_ids, step_exc)
                            continue
                        if acc.record_turn(
                            self,
                            turn_idx,
                            ctx_txt,
                            act_ids,
                            act_txt,
                            act_lps,
                            step_res,
                            eos_id_set=eos_id_set,
                            obs_cap=obs_cap,
                            is_last_turn=is_last,
                        ):
                            next_active.append(idx)
                    active = next_active

                for idx in range(num_jobs):
                    if episodes[idx] is None:
                        acc = accs[idx]
                        assert acc is not None
                        episodes[idx] = acc.finalize(
                            reward_mode=self.arguments.reward_mode, gamma=float(self.arguments.gamma)
                        )
                return episodes  # type: ignore[return-value]
        finally:
            if _preinstantiated_envs is None:
                for env in envs:
                    if env is not None:
                        self._safe_close_env(env)

    def _wrapped_preprocess_batch_input(
        self, state: tp.Any, batch: collections.abc.Mapping[str, tp.Any], is_train: bool
    ) -> tuple[dict[str, tp.Any], dict[str, tp.Any]]:
        if is_train:
            if callable(take_buf := getattr(self.trainer, "_take_buffered_grpo_batch", None)):
                if (cached := take_buf()) is not None:
                    attach_gate = getattr(self.trainer, "_with_behavior_parity_gate", None)
                    return attach_gate(*cached) if callable(attach_gate) else cached
            check_eyvan_reclaim(self.trainer, state, raise_on_notice=True)

        tasks = self._extract_tasks(batch)
        group_size = self._resolve_group_size(is_train)
        raw_target = batch.get("_agent_flow_target_num_groups") if isinstance(batch, collections.abc.Mapping) else None
        target_num_groups = max(1, min(len(tasks), int(raw_target))) if raw_target is not None else len(tasks)
        prefer_informative = is_train and bool(
            getattr(getattr(self.trainer, "arguments", None), "dynamic_sampling", False)
        )

        jobs = [(p, p * group_size + g, t) for p, t in enumerate(tasks) for g in range(group_size)]
        episodes: list[AgentFlowEpisode] = [None] * len(jobs)  # type: ignore[list-item]
        extra_metrics: dict[str, float] = {}
        workers = min(self.arguments.max_workers, max(1, len(jobs)))
        calls_before = self._rollout_call_count
        try:
            if self._can_use_continuous_esurge(state):
                episodes, extra_metrics = self._collect_harness_episodes_continuous_esurge(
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
                    lambda pi, pt, ti: self._default_generate_turn(state, pi, pt, ti),
                    gen_batch_cb=lambda bi, bt, ti: self._default_generate_turns_batch(state, bi, bt, ti),
                )
            elif workers == 1:
                episodes = [self._run_episode(state, t, p, g) for p, g, t in jobs]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(self._run_episode, state, t, p, g): i for i, (p, g, t) in enumerate(jobs)}
                    for fut in concurrent.futures.as_completed(futs):
                        episodes[futs[fut]] = fut.result()
        finally:
            in_async = bool(getattr(self.arguments, "async_mode", False)) or bool(
                getattr(getattr(self.trainer, "arguments", None), "async_mode", False)
            )
            if self._rollout_call_count > calls_before and not in_async:
                if callable(rel := getattr(self.trainer, "release_generation_runtime", None)):
                    rel(state=state)

        if target_num_groups < len(tasks) and not extra_metrics:
            episodes, extra_metrics = select_target_episode_groups(
                episodes,
                target_num_groups=target_num_groups,
                group_size=group_size,
                prefer_informative=prefer_informative,
            )

        if episodes and all(ep.env_error for ep in episodes):
            raise RuntimeError(
                f"All {len(episodes)} AgentFlow episodes failed with env_error=True; aborting step to avoid "
                "training on all-zero masks."
            )

        final_batch, metrics = self._adapt_episodes_to_trainer(episodes, group_size, state=state, is_train=is_train)
        metrics.update(extra_metrics)
        if is_train and self._difficulty_tracker is not None:
            metrics.update(self._record_difficulty_feedback(tasks, episodes))
        if is_train and state is not None:
            metrics.update(self._collect_loop_gate_metrics(state))
        if is_train and callable(store_buf := getattr(self.trainer, "_store_buffered_grpo_batch", None)):
            final_batch, metrics = store_buf(final_batch, metrics)
            if callable(attach_gate := getattr(self.trainer, "_with_behavior_parity_gate", None)):
                return attach_gate(final_batch, metrics)
        return final_batch, metrics

    def _record_difficulty_feedback(
        self, tasks: list[dict[str, tp.Any]], episodes: list[AgentFlowEpisode]
    ) -> dict[str, float]:
        tracker = self._difficulty_tracker
        if tracker is None or not callable(getattr(tracker, "record", None)):
            return {}
        grouped: dict[int, list[float | None]] = {}
        for ep in episodes:
            val = None if (ep.env_error or not np.isfinite(ep.episode_reward)) else float(ep.episode_reward)
            grouped.setdefault(int(ep.prompt_index), []).append(val)
        for p_idx, vals in grouped.items():
            if 0 <= p_idx < len(tasks) and (tid := tasks[p_idx].get("task_id")) is not None and str(tid):
                tracker.record(str(tid), vals)
        summary = summary_fn() if callable(summary_fn := getattr(tracker, "summary", None)) else None
        if not isinstance(summary, collections.abc.Mapping):
            return {}
        return {
            f"agent_flow/curriculum_{k}": float(v)
            for k, v in summary.items()
            if isinstance(v, (int, float)) and np.isfinite(v)
        }

    @staticmethod
    def _collect_loop_gate_metrics(state: tp.Any) -> dict[str, float]:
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
            if "loop_gates" not in parts or parts[-1] != "bias":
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
        try:
            from easydel.utils.eyvan_helpers import uninstall_preemption_handler

            uninstall_preemption_handler()
        except Exception:
            pass

    def train(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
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
        return self.trainer.eval(*args, **kwargs)

    def evaluate(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        eval_fn = getattr(self.trainer, "eval", None)
        return eval_fn(*args, **kwargs) if callable(eval_fn) else self.trainer.evaluate(*args, **kwargs)

    def _finalize_runtime(self) -> None:
        try:
            self._close_owned_env_runtime()
        finally:
            self._uninstall_eyvan_preemption_handler()

    def close(self) -> None:
        try:
            if callable(close_fn := getattr(self.trainer, "close", None)):
                close_fn()
            elif callable(td_fn := getattr(self.trainer, "_teardown_resources", None)):
                td_fn()
        finally:
            self._finalize_runtime()

    def finish(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        try:
            return finish_fn(*args, **kwargs) if callable(finish_fn := getattr(self.trainer, "finish", None)) else None
        finally:
            self._finalize_runtime()

    def save_pretrained(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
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
