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
"""Batched multi-turn rollout manager for agentic MoshPit trajectories."""

from __future__ import annotations

import json
import math
import typing as tp
from dataclasses import dataclass, field

import numpy as np

from easydel.utils.helpers import get_logger

from .environment import AgenticEnvironment, ToolEnvWrapper

if tp.TYPE_CHECKING:
    from easydel.infra.utils import ProcessingClassType

logger = get_logger(__name__)

_TURN_BOUNDARY_SENTINEL = "__EASYDEL_AGENTIC_TURN_BOUNDARY_9F3A7C__"
_COMMON_EOT_MARKERS = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "</s>")


def _coerce_mapping_like(value: tp.Any) -> tp.Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _normalize_tool_call_payloads(tool_calls: tp.Any) -> list[dict[str, tp.Any]]:
    """Normalize tool calls into dicts with mapping ``function.arguments`` for chat-template rendering."""
    if not isinstance(tool_calls, list):
        return []
    out: list[dict[str, tp.Any]] = []
    for raw in tool_calls:
        if isinstance(raw, dict):
            call = dict(raw)
        elif hasattr(raw, "model_dump"):
            try:
                call = dict(raw.model_dump(exclude_none=True))
            except Exception:
                continue
        else:
            call = {k: v for k in ("id", "type") if (v := getattr(raw, k, None)) is not None}
            if (fn := getattr(raw, "function", None)) is not None:
                if hasattr(fn, "model_dump"):
                    try:
                        call["function"] = dict(fn.model_dump(exclude_none=True))
                    except Exception:
                        pass
                else:
                    fn_dict = {k: v for k in ("name", "arguments") if (v := getattr(fn, k, None)) is not None}
                    if fn_dict:
                        call["function"] = fn_dict
            if not call:
                continue

        fn_payload = call.get("function")
        if isinstance(fn_payload, dict):
            fn_dict = dict(fn_payload)
            args = _coerce_mapping_like(fn_dict.get("arguments"))
            fn_dict["arguments"] = {} if args is None else (args if isinstance(args, dict) else {"value": str(args)})
            call["function"] = fn_dict
        elif isinstance(fn_payload, str) and isinstance(coerced := _coerce_mapping_like(fn_payload), dict):
            call["function"] = coerced
        out.append(call)
    return out


def _pad_1d(arr: np.ndarray, width: int, pad_value: int | float, *, dtype: tp.Any, left: bool = False) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype)
    if len(a) > width:
        a = a[-width:] if left else a[:width]
    pad = np.full(width - len(a), pad_value, dtype=dtype)
    return np.concatenate([pad, a] if left else [a, pad])


@dataclass
class GenerationStepOutput:
    """Rich per-sample generation result carrying sampled token IDs and optional log-probs."""

    text: str
    raw_text: str | None = None
    token_ids: np.ndarray | list[int] | None = None
    sampling_logps: np.ndarray | list[float] | None = None
    reasoning: str | None = None
    tool_calls: tp.Any | None = None


@dataclass
class TurnRecord:
    """Record of a single conversation turn in a trajectory."""

    role: str
    content: str
    token_ids: np.ndarray | None = None
    is_response: bool = False
    reward: float = 0.0
    visible_content: str | None = None
    raw_content: str | None = None
    reasoning: str | None = None
    tool_calls: tp.Any | None = None
    sampling_logps: np.ndarray | None = None


def turn_record_to_message(turn: TurnRecord) -> dict[str, tp.Any]:
    """Convert a :class:`TurnRecord` into a chat-template message dict."""
    msg: dict[str, tp.Any] = {"role": turn.role, "content": turn.content}
    if turn.role == "assistant" and turn.tool_calls not in (None, []):
        if norm_calls := _normalize_tool_call_payloads(turn.tool_calls):
            msg["content"] = turn.visible_content if turn.visible_content is not None else turn.content
            msg["tool_calls"] = norm_calls
    return msg


def _canonical_turn_message(turn: TurnRecord) -> dict[str, tp.Any]:
    return {"role": turn.role, "content": turn.content} if turn.content else turn_record_to_message(turn)


@dataclass
class TrajectoryResult:
    """Complete trajectory from a single episode rollout."""

    input_ids: np.ndarray
    attention_mask: np.ndarray
    prompt_mask: np.ndarray
    response_mask: np.ndarray
    episode_reward: float
    step_rewards: list[float]
    num_steps: int
    turns: list[TurnRecord]
    info: dict[str, tp.Any] = field(default_factory=dict)
    turn_ids: np.ndarray | None = None
    sampling_logps: np.ndarray | None = None


@dataclass
class _RecordedStep:
    turn: TurnRecord
    canonical_text: str
    transition_text: str


@dataclass
class _EpisodeState:
    env: AgenticEnvironment
    turns: list[TurnRecord]
    step_rewards: list[float]
    episode_reward: float
    num_steps: int
    done: bool
    info: dict[str, tp.Any]
    initial_prompt_text: str = ""
    rendered_prompt: str = ""
    uses_sentinel_tracking: bool = False
    steps: list[_RecordedStep] = field(default_factory=list)
    running_token_ids: list[int] | None = None


class RolloutManager:
    """Manages batched multi-turn rollouts for agentic MoshPit training."""

    def __init__(
        self,
        tokenizer: ProcessingClassType,
        max_steps: int = 10,
        max_seq_length: int = 4096,
        system_prompt: str | None = None,
        tool_schemas: list[dict[str, tp.Any]] | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_steps = max_steps
        self.max_seq_length = max_seq_length
        self.system_prompt = system_prompt
        self.tool_schemas = tool_schemas

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
            pad_id = (eos_id[0] if eos_id else None) if isinstance(eos_id, list | tuple) else eos_id
        self._pad_token_id = int(pad_id) if pad_id is not None else 0

    def _special_eot_strings(self) -> tuple[str, ...]:
        candidates: list[str] = []
        if isinstance(eos := getattr(self.tokenizer, "eos_token", None), str) and eos.strip():
            candidates.append(eos)
        for attr in ("additional_special_tokens", "all_special_tokens"):
            if isinstance(val := getattr(self.tokenizer, attr, None), list | tuple | set):
                candidates.extend(tok for tok in val if isinstance(tok, str) and tok.strip())
        candidates.extend(_COMMON_EOT_MARKERS)
        return tuple(sorted(dict.fromkeys(candidates), key=len, reverse=True))

    def _dedup_transition_text(
        self, transition_text: str, *, assistant_text: str = "", token_ids: np.ndarray | None = None
    ) -> str:
        if not transition_text:
            return transition_text
        encode = getattr(self.tokenizer, "encode", None) if token_ids is not None else None
        for sp in self._special_eot_strings():
            if not transition_text.startswith(sp):
                continue
            if token_ids is not None and callable(encode) and len(token_ids) > 0:
                sp_ids = encode(sp, add_special_tokens=False)
                if sp_ids and len(token_ids) >= len(sp_ids) and np.array_equal(token_ids[-len(sp_ids) :], sp_ids):
                    return transition_text[len(sp) :]
            if assistant_text.endswith(sp):
                return transition_text[len(sp) :]
        return transition_text

    def _make_sentinel(self, *avoid_texts: str) -> str:
        sentinel, counter = _TURN_BOUNDARY_SENTINEL, 0
        while any(sentinel in text for text in avoid_texts if text):
            counter += 1
            sentinel = f"{_TURN_BOUNDARY_SENTINEL}_{counter}"
        return sentinel

    def _apply_template(self, messages: list[dict[str, tp.Any]], *, add_generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, tools=self.tool_schemas
        )

    def _render_canonical_assistant_text(self, turn: TurnRecord) -> str:
        if turn.content:
            return turn.content
        if turn.role == "assistant" and turn.tool_calls not in (None, []):
            sentinel = self._make_sentinel()
            try:
                with_s = self._apply_template(
                    [{"role": "user", "content": "u"}, {"role": "assistant", "content": sentinel}],
                    add_generation_prompt=False,
                )
                with_t = self._apply_template(
                    [{"role": "user", "content": "u"}, turn_record_to_message(turn)], add_generation_prompt=False
                )
            except Exception:
                return ""
            if sentinel in with_s:
                idx = with_s.rindex(sentinel)
                prefix, suffix = with_s[:idx], with_s[idx + len(sentinel) :]
                body = with_t[len(prefix) :] if (prefix and with_t.startswith(prefix)) else with_t
                return body[: len(body) - len(suffix)] if (suffix and body.endswith(suffix)) else body
        return ""

    def _extract_transition_text(
        self, assistant_turn: TurnRecord, obs_turn: TurnRecord | None, *, add_generation_prompt: bool
    ) -> tuple[str, bool]:
        sentinel = self._make_sentinel(obs_turn.content if obs_turn is not None else "")
        probe: list[dict[str, tp.Any]] = [{"role": "user", "content": "u"}, {"role": "assistant", "content": sentinel}]
        if obs_turn is not None:
            probe.append({"role": obs_turn.role, "content": obs_turn.content})
        try:
            rendered = self._apply_template(probe, add_generation_prompt=add_generation_prompt)
        except Exception:
            if obs_turn is not None and obs_turn.role == "tool":
                tcs = _normalize_tool_call_payloads(assistant_turn.tool_calls) or [
                    {"type": "function", "function": {"name": "tool", "arguments": {}}}
                ]
                probe[1] = {"role": "assistant", "content": sentinel, "tool_calls": tcs}
                try:
                    rendered = self._apply_template(probe, add_generation_prompt=add_generation_prompt)
                    asst_only = self._apply_template(probe[:2], add_generation_prompt=False)
                    if rendered.startswith(asst_only):
                        with_plain = self._apply_template(
                            [{"role": "user", "content": "u"}, {"role": "assistant", "content": sentinel}],
                            add_generation_prompt=False,
                        )
                        suffix = (
                            with_plain[with_plain.rindex(sentinel) + len(sentinel) :] if sentinel in with_plain else ""
                        )
                        return suffix + rendered[len(asst_only) :], True
                except Exception:
                    return "", False
            return "", False
        if not isinstance(rendered, str) or sentinel not in rendered:
            return "", False
        return rendered[rendered.rindex(sentinel) + len(sentinel) :], True

    @staticmethod
    def _coerce_1d_int_array(value: tp.Any) -> np.ndarray | None:
        return None if value is None else np.asarray(value, dtype=np.int64).reshape(-1)

    @staticmethod
    def _coerce_1d_float_array(value: tp.Any) -> np.ndarray | None:
        return None if value is None else np.asarray(value, dtype=np.float32).reshape(-1)

    def _unpack_generation_item(
        self, item: tp.Any, metadata: tp.Any, token_entry: tp.Any
    ) -> tuple[str, str, str, str | None, tp.Any, np.ndarray | None, np.ndarray | None]:
        meta = metadata if isinstance(metadata, dict) else {}
        tok_meta = token_entry if isinstance(token_entry, dict) else {}
        if isinstance(item, str):
            src: dict[str, tp.Any] = {}
            action_text = item
        elif isinstance(item, tp.Mapping):
            src = dict(item)
            action_text = src.get("text") if isinstance(src.get("text"), str) else str(src.get("raw_text", ""))
        else:
            src = {
                k: getattr(item, k, None)
                for k in (
                    "text",
                    "raw_text",
                    "reasoning",
                    "tool_calls",
                    "token_ids",
                    "completion_ids",
                    "sampling_logps",
                    "sampling_per_token_logps",
                )
            }
            action_text = src["text"] if isinstance(src["text"], str) else str(src["raw_text"] or "")

        def _first(keys: tuple[str, ...], *maps: tp.Mapping[str, tp.Any]) -> tp.Any:
            for mp in maps:
                for k in keys:
                    if k in mp and mp[k] is not None:
                        return mp[k]
            return None

        raw_t = _first(("raw_text",), src, meta)
        raw_text = raw_t if isinstance(raw_t, str) else action_text
        vis_t = _first(("text",), src, meta)
        visible = vis_t if isinstance(vis_t, str) else action_text
        reas = _first(("reasoning",), src, meta)
        reasoning = reas if isinstance(reas, str) else None
        tool_calls = _first(("tool_calls",), src, meta)
        token_ids = self._coerce_1d_int_array(_first(("token_ids", "completion_ids"), src, tok_meta, meta))
        sampling_logps = self._coerce_1d_float_array(
            _first(("sampling_logps", "sampling_per_token_logps"), src, tok_meta, meta)
        )
        if token_ids is not None and sampling_logps is not None and len(sampling_logps) != len(token_ids):
            sampling_logps = None
        return action_text, raw_text, visible, reasoning, tool_calls, token_ids, sampling_logps

    def run_grouped_episodes(
        self,
        env_factory: tp.Callable[[], AgenticEnvironment],
        generate_fn: tp.Callable[..., list[tp.Any]],
        group_size: int,
        base_seed: int = 0,
        num_groups: int = 1,
    ) -> list[TrajectoryResult]:
        total = num_groups * group_size
        if total <= 0:
            return []
        envs: list[AgenticEnvironment] = []
        seeds: list[int] = []
        encode_fn = getattr(self.tokenizer, "encode", None)
        pass_prompt_ids = bool(getattr(generate_fn, "_accepts_prompt_token_ids", False)) and callable(encode_fn)
        try:
            for g in range(num_groups):
                for _ in range(group_size):
                    envs.append(env_factory())
                    seeds.append(base_seed + g)
            if not envs:
                return []

            reset_batch = getattr(envs[0], "reset_batch", None)
            reset_results = (
                reset_batch(envs, seeds)
                if callable(reset_batch)
                else [e.reset(seed=s) for e, s in zip(envs, seeds, strict=True)]
            )
            step_limits = [
                min(self.max_steps, lim) if (lim := getattr(e, "max_steps", None)) is not None else self.max_steps
                for e in envs
            ]

            episodes: list[_EpisodeState] = []
            for env, rr in zip(envs, reset_results, strict=True):
                turns = ([TurnRecord("system", self.system_prompt)] if self.system_prompt else []) + [
                    TurnRecord("user", rr.observation)
                ]
                init_prompt = self._apply_template(
                    [_canonical_turn_message(t) for t in turns], add_generation_prompt=True
                )
                episodes.append(
                    _EpisodeState(
                        env=env,
                        turns=turns,
                        step_rewards=[],
                        episode_reward=0.0,
                        num_steps=0,
                        done=False,
                        info=dict(rr.info) if isinstance(rr.info, dict) else rr.info,
                        initial_prompt_text=init_prompt,
                        rendered_prompt=init_prompt,
                        uses_sentinel_tracking=True,
                        running_token_ids=list(encode_fn(init_prompt, add_special_tokens=False))
                        if pass_prompt_ids
                        else None,
                    )
                )

            active = list(range(total))
            for _ in range(self.max_steps):
                if not active:
                    break
                prompts: list[str] = []
                prompt_id_batch: list[list[int]] = []
                for idx in active:
                    ep = episodes[idx]
                    prompts.append(
                        ep.rendered_prompt
                        if ep.uses_sentinel_tracking
                        else self._apply_template(
                            [_canonical_turn_message(t) for t in ep.turns], add_generation_prompt=True
                        )
                    )
                    if pass_prompt_ids and ep.running_token_ids is not None:
                        prompt_id_batch.append(list(ep.running_token_ids))

                responses = (
                    generate_fn(prompts, num_return_sequences=1, prompt_token_ids=prompt_id_batch)
                    if (pass_prompt_ids and len(prompt_id_batch) == len(prompts))
                    else generate_fn(prompts, num_return_sequences=1)
                )

                def _pad_meta(attr: str, n: int = len(responses)) -> list[tp.Any]:
                    raw = getattr(generate_fn, attr, None)
                    if not isinstance(raw, list):
                        return [{} for _ in range(n)]
                    return raw + [{} for _ in range(max(0, n - len(raw)))]

                gen_meta = _pad_meta("last_generation_metadata")
                gen_toks = _pad_meta("last_generation_tokens")
                next_active: list[int] = []
                pending_verify: list[int] = []

                for i, idx in enumerate(active):
                    ep = episodes[idx]
                    act_txt, raw_txt, vis_txt, reas, tcs, tok_ids, samp_lps = self._unpack_generation_item(
                        responses[i], gen_meta[i], gen_toks[i]
                    )
                    asst_turn = TurnRecord(
                        role="assistant",
                        content=raw_txt,
                        token_ids=tok_ids,
                        is_response=True,
                        visible_content=vis_txt,
                        raw_content=raw_txt,
                        reasoning=reas,
                        tool_calls=tcs,
                        sampling_logps=samp_lps,
                    )
                    ep.turns.append(asst_turn)
                    step_res = (
                        ep.env.step_with_tool_calls(act_txt, tool_calls=tcs)
                        if isinstance(ep.env, ToolEnvWrapper)
                        else ep.env.step(act_txt)
                    )
                    is_deferred = math.isnan(step_res.reward)
                    ep.step_rewards.append(0.0 if is_deferred else step_res.reward)
                    if not is_deferred:
                        ep.episode_reward += step_res.reward
                    ep.num_steps += 1
                    reached_limit = ep.num_steps >= step_limits[idx]
                    ep.info.update(step_res.info)
                    is_done = bool(step_res.terminated or step_res.truncated or reached_limit)

                    obs_turn: TurnRecord | None = None
                    if step_res.observation:
                        obs_turn = TurnRecord(
                            role="tool" if step_res.info.get("tool_calls") is not None else "user",
                            content=step_res.observation,
                        )
                        ep.turns.append(obs_turn)

                    canonical = self._render_canonical_assistant_text(asst_turn)
                    trans_txt, sent_ok = self._extract_transition_text(
                        asst_turn, obs_turn, add_generation_prompt=not is_done
                    )
                    ep.steps.append(_RecordedStep(asst_turn, canonical, trans_txt))
                    if sent_ok and ep.uses_sentinel_tracking:
                        ep.rendered_prompt += canonical + self._dedup_transition_text(
                            trans_txt, assistant_text=canonical
                        )
                    else:
                        ep.uses_sentinel_tracking = False
                        ep.running_token_ids = None

                    if pass_prompt_ids and ep.running_token_ids is not None and callable(encode_fn):
                        if tok_ids is not None:
                            ep.running_token_ids.extend(tok_ids.tolist())
                        elif canonical:
                            ep.running_token_ids.extend(encode_fn(canonical, add_special_tokens=False))
                        if tok_trans := self._dedup_transition_text(
                            trans_txt, assistant_text=canonical, token_ids=tok_ids
                        ):
                            ep.running_token_ids.extend(encode_fn(tok_trans, add_special_tokens=False))

                    if is_done:
                        ep.done = True
                        if reached_limit and not step_res.terminated:
                            ep.info["truncated"] = True
                        if is_deferred or (reached_limit and not step_res.terminated):
                            pending_verify.append(idx)
                    else:
                        next_active.append(idx)

                if pending_verify:
                    p_envs = [envs[idx] for idx in pending_verify]
                    fin_fn = getattr(p_envs[0], "finalize_batch", None)
                    fin_res = fin_fn(p_envs) if callable(fin_fn) else [None] * len(p_envs)
                    for idx, res in zip(pending_verify, fin_res, strict=True):
                        if res is None:
                            continue
                        ep = episodes[idx]
                        ep.episode_reward += res.reward - ep.step_rewards[-1]
                        ep.step_rewards[-1] = res.reward
                        ep.info.update(res.info)
                active = next_active

            return [self._build_trajectory(ep) for ep in episodes]
        finally:
            for env in envs:
                try:
                    env.close()
                except Exception as exc:
                    logger.debug("Failed to close environment cleanly: %s", exc)

    def collate_trajectories(
        self, trajectories: list[TrajectoryResult], max_prompt_length: int, max_completion_length: int
    ) -> dict[str, np.ndarray | list[list[float]]]:
        """Split trajectories at the first response token and pad/truncate into training batches."""
        if not trajectories:
            return {
                "prompt_ids": np.zeros((0, max_prompt_length), dtype=np.int64),
                "prompt_mask": np.zeros((0, max_prompt_length), dtype=np.int32),
                "completion_ids": np.zeros((0, max_completion_length), dtype=np.int64),
                "completion_attention_mask": np.zeros((0, max_completion_length), dtype=np.int32),
                "completion_mask": np.zeros((0, max_completion_length), dtype=np.int32),
                "completion_turn_ids": np.full((0, max_completion_length), -1, dtype=np.int32),
                "rewards": np.zeros((0,), dtype=np.float32),
                "step_rewards_list": [],
            }

        p_ids_l, p_mask_l, c_ids_l, c_attn_l, c_mask_l, c_turn_l, lp_l = [], [], [], [], [], [], []
        all_have_lps = all(t.sampling_logps is not None for t in trajectories)
        for traj in trajectories:
            first_resp = len(traj.input_ids)
            if traj.response_mask.size:
                idx0 = int(np.argmax(traj.response_mask))
                if traj.response_mask[idx0] != 0:
                    first_resp = idx0
            p_ids = traj.input_ids[:first_resp]
            c_ids = traj.input_ids[first_resp:]
            c_rmask = traj.response_mask[first_resp:]
            if traj.turn_ids is not None:
                c_turns = np.asarray(traj.turn_ids[first_resp:], dtype=np.int32)
            else:
                c_turns = np.full(len(c_rmask), -1, dtype=np.int32)
                mb = np.asarray(c_rmask, dtype=bool)
                if mb.size:
                    starts = np.flatnonzero(mb & ~np.r_[False, mb[:-1]])
                    ends = np.flatnonzero(mb & ~np.r_[mb[1:], False]) + 1
                    for s_i, (s, e) in enumerate(zip(starts, ends, strict=True)):
                        c_turns[s:e] = s_i

            p_ids_l.append(_pad_1d(p_ids, max_prompt_length, self._pad_token_id, dtype=np.int64, left=True))
            p_mask_l.append(
                _pad_1d(
                    np.ones(min(len(p_ids), max_prompt_length), dtype=np.int32),
                    max_prompt_length,
                    0,
                    dtype=np.int32,
                    left=True,
                )
            )
            c_ids_l.append(_pad_1d(c_ids, max_completion_length, self._pad_token_id, dtype=np.int64))
            c_attn_l.append(
                _pad_1d(
                    np.ones(min(len(c_ids), max_completion_length), dtype=np.int32),
                    max_completion_length,
                    0,
                    dtype=np.int32,
                )
            )
            c_mask_l.append(_pad_1d(c_rmask, max_completion_length, 0, dtype=np.int32))
            c_turn_l.append(_pad_1d(c_turns, max_completion_length, -1, dtype=np.int32))
            if all_have_lps:
                lp_l.append(_pad_1d(traj.sampling_logps[first_resp:], max_completion_length, 0.0, dtype=np.float32))

        result: dict[str, np.ndarray | list[list[float]]] = {
            "prompt_ids": np.stack(p_ids_l),
            "prompt_mask": np.stack(p_mask_l),
            "completion_ids": np.stack(c_ids_l),
            "completion_attention_mask": np.stack(c_attn_l),
            "completion_mask": np.stack(c_mask_l),
            "completion_turn_ids": np.stack(c_turn_l),
            "rewards": np.array([t.episode_reward for t in trajectories], dtype=np.float32),
            "step_rewards_list": [t.step_rewards for t in trajectories],
        }
        if all_have_lps:
            result["sampling_per_token_logps"] = np.stack(lp_l)
        return result

    def _reconstruct_steps_from_turns(self, turns: list[TurnRecord]) -> tuple[str, list[_RecordedStep]]:
        first_resp = next((i for i, t in enumerate(turns) if t.is_response), len(turns))
        init_turns = turns[:first_resp]
        init_prompt = (
            self._apply_template(
                [_canonical_turn_message(t) for t in init_turns], add_generation_prompt=first_resp < len(turns)
            )
            if init_turns
            else ""
        )
        steps: list[_RecordedStep] = []
        i = first_resp
        while i < len(turns):
            turn = turns[i]
            if not turn.is_response:
                i += 1
                continue
            obs_turn = turns[i + 1] if (i + 1 < len(turns) and not turns[i + 1].is_response) else None
            nxt = i + (2 if obs_turn is not None else 1)
            canonical = self._render_canonical_assistant_text(turn)
            trans, _ = self._extract_transition_text(
                turn, obs_turn, add_generation_prompt=any(t.is_response for t in turns[nxt:])
            )
            steps.append(_RecordedStep(turn, canonical, trans))
            i = nxt
        return init_prompt, steps

    def _build_trajectory(self, ep: _EpisodeState) -> TrajectoryResult:
        initial_prompt, steps = (
            (ep.initial_prompt_text, ep.steps) if ep.steps else self._reconstruct_steps_from_turns(ep.turns)
        )
        has_all_lps = (
            bool(steps)
            and any(s.turn.sampling_logps is not None for s in steps)
            and all(
                s.turn.sampling_logps is not None or (s.turn.token_ids is not None and len(s.turn.token_ids) == 0)
                for s in steps
            )
        )

        id_c, resp_c, turn_c, lp_c = [], [], [], []

        def _append(ids: np.ndarray, resp_v: int, turn_v: int, lps: np.ndarray | None = None) -> None:
            if not ids.size:
                return
            id_c.append(ids)
            resp_c.append(np.full(ids.size, resp_v, dtype=np.int32))
            turn_c.append(np.full(ids.size, turn_v, dtype=np.int32))
            if has_all_lps:
                lp_c.append(lps if lps is not None else np.zeros(ids.size, dtype=np.float32))

        if initial_prompt:
            _append(np.asarray(self.tokenizer.encode(initial_prompt, add_special_tokens=False), dtype=np.int64), 0, -1)

        for t_idx, step in enumerate(steps):
            turn = step.turn
            if turn.token_ids is not None:
                r_ids = np.asarray(turn.token_ids, dtype=np.int64).reshape(-1)
            elif step.canonical_text:
                r_ids = np.asarray(self.tokenizer.encode(step.canonical_text, add_special_tokens=False), dtype=np.int64)
            else:
                r_ids = np.zeros(0, dtype=np.int64)
            r_lps = (
                np.asarray(turn.sampling_logps, dtype=np.float32).reshape(-1)
                if turn.sampling_logps is not None
                else None
            )
            _append(r_ids, 1, t_idx, r_lps)
            if dedup := self._dedup_transition_text(
                step.transition_text, assistant_text=step.canonical_text, token_ids=turn.token_ids
            ):
                _append(np.asarray(self.tokenizer.encode(dedup, add_special_tokens=False), dtype=np.int64), 0, -1)

        if id_c:
            input_ids = np.concatenate(id_c)[: self.max_seq_length]
            response_mask = np.concatenate(resp_c)[: self.max_seq_length]
            turn_ids = np.concatenate(turn_c)[: self.max_seq_length]
            sampling_logps = np.concatenate(lp_c)[: self.max_seq_length] if has_all_lps else None
        else:
            input_ids = np.zeros(0, dtype=np.int64)
            response_mask = turn_ids = np.zeros(0, dtype=np.int32)
            sampling_logps = np.zeros(0, dtype=np.float32) if has_all_lps else None

        return TrajectoryResult(
            input_ids=input_ids,
            attention_mask=np.ones(len(input_ids), dtype=np.int32),
            prompt_mask=(1 - response_mask).astype(np.int32),
            response_mask=response_mask,
            episode_reward=ep.episode_reward,
            step_rewards=ep.step_rewards,
            num_steps=ep.num_steps,
            turns=ep.turns,
            info=ep.info,
            turn_ids=turn_ids,
            sampling_logps=sampling_logps,
        )
