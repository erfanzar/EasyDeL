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
"""Agentic MoshPit Trainer for multi-turn environment-based RL training."""

from __future__ import annotations

import json
import math
import typing as tp

import jax
import numpy as np
from jax import numpy as jnp
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec

from easydel.inference.reasoning.auto_detect import make_reasoning_stripper
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.utils import ProcessingClassType
from easydel.utils import Registry
from easydel.utils.helpers import capture_time, get_logger

try:
    import wandb
except ImportError:
    wandb = None

from .._policy_gradient_base import (
    broadcast_bytes_from_host0,
    broadcast_object_from_host0,
    emit_icepop_metrics,
    resolve_policy_version,
)
from .._shared.esurge_generation import (
    DEFAULT_MAX_NEW_TOKENS,
    clamp_new_tokens_to_bound,
    generation_length_bound,
    resolve_sampling,
)
from .._shared.reward_scores import reward_scores
from .._shared.rollout_consistency import check_replicated_rows
from ..eyvan_tracker import (
    EYVAN_MAX_OBS_PREVIEW_CHARS,
    EYVAN_MAX_TEXT_LEN,
    TrackedEpisode,
    TrackedTurn,
    clip_text,
    extract_step,
    resolve_env_name,
    sanitize_key,
    to_host_numpy_local_only,
)
from ..group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from ..metrics import _host_mean_float, _host_scalar_float
from ..prompt_utils import apply_chat_template
from ..reward_protocol import RewardProtocol
from ..training_utils import normalize_generation_model_kwargs
from .agentic_moshpit_config import AgenticMoshPitConfig
from .env_manager import RolloutManager, turn_record_to_message
from .environment import AgenticEnvironment, ToolEnvWrapper, create_tool_call_parser
from .tools import Tool, make_tool
from .utils import (
    compute_advantages_agentic,
    compute_advantages_episode,
    compute_advantages_gigpo,
    compute_advantages_step,
    normalize_rewards_batch,
)

if tp.TYPE_CHECKING:
    from datasets import Dataset, IterableDataset

    from easydel.data.core.protocols import ShardedDataSource

logger = get_logger(__name__)

RewardFunc = EasyDeLBaseModule | EasyDeLState | RewardProtocol | tp.Callable[[list, list], list[float]]


class _InfiniteRolloutDataset:
    """Infinite dummy dataset for environment-driven training."""

    def __init__(self, batch_size: int):
        self._batch_size = batch_size
        self._row = {"prompt": [{"role": "user", "content": ""}], "input_ids": [0], "attention_mask": [0]}
        self._len = batch_size * 10_000

    def __iter__(self):
        while True:
            yield self._row

    def __len__(self):
        return self._len

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self._row for _ in range(*key.indices(self._len))]
        return self._row

    @property
    def column_names(self) -> list[str]:
        return list(self._row.keys())

    @property
    def num_rows(self) -> int:
        return self._len


@Registry.register("trainer", "agentic-moshpit")
class AgenticMoshPitTrainer(GRPOTrainer):
    """Multi-turn RL trainer extending :class:`GRPOTrainer` with grouped environment rollouts."""

    arguments: AgenticMoshPitConfig

    def __init__(
        self,
        arguments: AgenticMoshPitConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        env_factory: tp.Callable[[], AgenticEnvironment],
        reward_funcs: RewardFunc | list[RewardFunc] | None = None,
        tools: list[Tool] | None = None,
        train_dataset: Dataset | IterableDataset | ShardedDataSource | None = None,
        eval_dataset: Dataset | IterableDataset | ShardedDataSource | dict[str, Dataset] | None = None,
        processing_class: ProcessingClassType | None = None,
        reward_processing_classes: ProcessingClassType | None = None,
        data_tokenize_fn: tp.Callable | None = None,
    ):
        if not isinstance(arguments, AgenticMoshPitConfig):
            raise TypeError(f"arguments must be AgenticMoshPitConfig, got {type(arguments)}")
        arguments.validate_agentic_knobs()

        _model = model.model if isinstance(model, EasyDeLState) else model
        model_type = getattr(getattr(_model, "config", None), "model_type", None)
        self._strip_thinking = make_reasoning_stripper(
            parser_name=arguments.reasoning_parser, model_type=model_type, tokenizer=processing_class
        )
        self.env_factory = env_factory
        self._rollout_step = 0
        self._eval_rollout_step = 0
        self._eyvan_env_name = resolve_env_name(env_factory, fallback="agentic_moshpit")
        arguments.eyvan_tracker.bind_context(
            trainer=self,
            model=_model,
            env_name=resolve_env_name(env_factory, fallback="") or None,
            extra_trainer_tags=("agentic_moshpit",),
        )
        arguments.eyvan_tracker.resolve_run_name(model=_model, trainer=self, trainer_slug="agentic_moshpit")

        self._tools: list[Tool] = list(tools or ()) + [make_tool(n) for n in (arguments.tool_names or ())]
        if arguments.tool_schemas is not None:
            self._tool_schemas: list[dict[str, tp.Any]] | None = list(arguments.tool_schemas)
        else:
            self._tool_schemas = [t.chat_schema for t in self._tools] if self._tools else None
        self._tool_call_parser = (
            create_tool_call_parser(tool_caller=arguments.tool_caller, tokenizer=processing_class)
            if self._tools
            else None
        )

        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=[self._env_reward_placeholder] if reward_funcs is None else reward_funcs,
            train_dataset=_InfiniteRolloutDataset(arguments.total_batch_size)
            if train_dataset is None
            else train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            data_tokenize_fn=data_tokenize_fn,
        )
        self._rollout_manager = RolloutManager(
            tokenizer=self.processing_class,
            max_steps=arguments.max_steps,
            max_seq_length=arguments.max_length,
            system_prompt=arguments.system_prompt,
            tool_schemas=self._tool_schemas,
        )

    @staticmethod
    def _env_reward_placeholder(prompts, completions, **kwargs) -> list[float]:
        return [0.0] * len(completions)

    _broadcast_bytes_from_host0 = staticmethod(broadcast_bytes_from_host0)
    _broadcast_object_from_host0 = staticmethod(broadcast_object_from_host0)

    def _to_global_replicated_array(self, arr: tp.Any, *, dtype: tp.Any = None) -> jax.Array:
        if jax.process_count() > 1:
            mesh = getattr(getattr(self, "model", None), "mesh", None)
            if isinstance(arr, jax.Array) and not getattr(arr.sharding, "is_fully_addressable", True):
                return self._all_gather(arr)
            np_arr = np.asarray(jax.device_get(arr), dtype=dtype)
            if mesh is not None:
                return multihost_utils.host_local_array_to_global_array(np_arr, mesh, PartitionSpec())
            return jnp.asarray(np_arr, dtype=dtype) if dtype is not None else jnp.asarray(np_arr)
        return self._all_gather(jnp.asarray(arr, dtype=dtype) if dtype is not None else jnp.asarray(arr))

    def _pad_prompt_token_ids(self, prompt_token_ids: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        pad_id = getattr(self, "_pad_token_id", None)
        if pad_id is None:
            proc = getattr(self, "processing_class", None)
            pad_id = getattr(proc, "pad_token_id", None)
            if pad_id is None:
                eos = getattr(proc, "eos_token_id", None)
                pad_id = (eos[0] if eos else None) if isinstance(eos, list | tuple) else eos
            pad_id = int(pad_id) if pad_id is not None else 0

        args = getattr(self, "arguments", None)
        max_cap: int | None = int(ml) if (ml := getattr(args, "max_length", None)) is not None else None
        bound = generation_length_bound(args) if args is not None else 0
        if bound > 1:
            max_cap = bound - 1 if max_cap is None else min(max_cap, bound - 1)
        clipped = [r[-max_cap:] if (max_cap is not None and len(r) > max_cap) else list(r) for r in prompt_token_ids]
        width = max(max((len(r) for r in clipped), default=1), 1)
        ids = np.full((len(clipped), width), pad_id, dtype=np.int32)
        mask = np.zeros((len(clipped), width), dtype=np.int32)
        for i, row in enumerate(clipped):
            if row:
                ids[i, width - len(row) :] = row
                mask[i, width - len(row) :] = 1
        return ids, mask

    @staticmethod
    def _extract_rollout_token_entries(results: tp.Any, target_len: int) -> list[dict[str, np.ndarray | None]]:
        comp_ids = getattr(results, "completion_ids", None)
        if comp_ids is None:
            return [{"token_ids": None, "sampling_logps": None} for _ in range(target_len)]
        to_2d = lambda x, dt: a[None, :] if (a := np.asarray(jax.device_get(x), dtype=dt)).ndim == 1 else a  # noqa: E731
        h_ids = to_2d(comp_ids, np.int64)
        h_mask = to_2d(cm, bool) if (cm := getattr(results, "completion_mask", None)) is not None else None
        h_lps = to_2d(sl, np.float32) if (sl := getattr(results, "sampling_per_token_logps", None)) is not None else None

        entries: list[dict[str, np.ndarray | None]] = []
        for i in range(target_len):
            if i >= h_ids.shape[0]:
                entries.append({"token_ids": None, "sampling_logps": None})
                continue
            has_lp = h_lps is not None and i < h_lps.shape[0]
            if h_mask is not None and i < h_mask.shape[0]:
                keep = h_mask[i]
                toks = h_ids[i][keep].astype(np.int64, copy=True)
                lps = h_lps[i][keep].astype(np.float32, copy=True) if has_lp else None
            else:
                toks = h_ids[i].astype(np.int64, copy=True)
                lps = h_lps[i].astype(np.float32, copy=True) if has_lp else None
            entries.append({"token_ids": toks, "sampling_logps": lps})
        return entries

    def _invoke_rollout_collective(
        self,
        *,
        state: EasyDeLState,
        prompts: list[str],
        prompt_token_ids: list[list[int]] | None = None,
        config_overrides: dict[str, tp.Any] | None = None,
    ) -> tp.Any:
        extra: dict[str, tp.Any] = {}
        eff_overrides = config_overrides
        if prompt_token_ids is not None:
            padded_ids, padded_mask = self._pad_prompt_token_ids(prompt_token_ids)
            extra = {"input_ids": padded_ids, "attention_mask": padded_mask}
            if (args := getattr(self, "arguments", None)) is not None:
                req_new = int(resolve_sampling(args, eff_overrides).max_tokens or DEFAULT_MAX_NEW_TOKENS)
                clamped = clamp_new_tokens_to_bound(args, prompt_len=int(padded_ids.shape[-1]), max_new_tokens=req_new)
                if clamped < req_new:
                    eff_overrides = {k: v for k, v in (eff_overrides or {}).items() if k != "max_tokens"}
                    eff_overrides["max_new_tokens"] = clamped
        return self.rollout(
            **extra,
            prompts=prompts,
            state=state,
            apply_chat_template=False,
            shard_inputs=True,
            release_runtime_after_generation=False,
            config_overrides=eff_overrides,
        )

    def _make_generate_fn(self, state: EasyDeLState, *, broadcast_rpc: bool = False) -> tp.Callable[..., list[str]]:
        state_ref: list[EasyDeLState | None] = [state]
        trainer_ref: list[AgenticMoshPitTrainer | None] = [self]

        def generate_fn(
            prompts: list[str],
            *,
            temperature: float | None = None,
            top_p: float | None = None,
            top_k: int | None = None,
            num_return_sequences: int | None = None,
            strip_thinking: bool = False,
            prompt_token_ids: list[list[int]] | None = None,
        ) -> list[str]:
            tr, st = trainer_ref[0], state_ref[0]
            if tr is None or st is None:
                raise RuntimeError("Rollout generate_fn has already been released after step completion.")
            overrides = {
                k: v
                for k, v in (
                    ("temperature", temperature),
                    ("top_p", top_p),
                    ("top_k", top_k),
                    ("num_return_sequences", num_return_sequences),
                )
                if v is not None
            } or None
            if broadcast_rpc:
                tr._broadcast_object_from_host0(
                    {
                        "op": "generate",
                        "prompts": list(prompts),
                        "prompt_token_ids": [list(r) for r in prompt_token_ids]
                        if prompt_token_ids is not None
                        else None,
                        "overrides": overrides,
                    }
                )
            results = tr._invoke_rollout_collective(
                state=st, prompts=prompts, prompt_token_ids=prompt_token_ids, config_overrides=overrides
            )
            raw_texts = tr._coerce_generation_texts(
                results.raw_text, fallback=results.text
            ) or tr._coerce_generation_texts(results.generation_results)
            action_texts = list(tr._coerce_generation_texts(results.text, fallback=raw_texts))
            if strip_thinking:
                action_texts = [tr._strip_thinking(t) for t in action_texts]
            reasoning_recs = tr._coerce_optional_generation_texts(results.reasoning, target_len=len(action_texts))
            tc_recs = tr._coerce_generation_metadata_list(results.tool_calls, target_len=len(action_texts))
            generate_fn.last_generation_metadata = [
                {
                    "text": action_texts[i],
                    "raw_text": raw_texts[i],
                    "reasoning": reasoning_recs[i],
                    "tool_calls": tc_recs[i],
                }
                for i in range(len(action_texts))
            ]
            generate_fn.last_generation_tokens = tr._extract_rollout_token_entries(results, len(action_texts))
            return action_texts

        def _release() -> None:
            state_ref[0] = trainer_ref[0] = None
            generate_fn.last_generation_metadata = generate_fn.last_generation_tokens = None

        generate_fn._accepts_prompt_token_ids = True
        generate_fn.release = _release
        return generate_fn

    @staticmethod
    def _detach_rollout_generation(configured_envs: list[tp.Any], generate_fn: tp.Callable[..., list[str]]) -> None:
        for env in configured_envs:
            try:
                if callable(clear_env := getattr(env, "clear_generation", None)):
                    clear_env(generate_fn)
                elif (gen := getattr(env, "_generator", None)) is not None:
                    if callable(clear_gen := getattr(gen, "clear_generation", None)):
                        clear_gen(generate_fn)
                    elif getattr(gen, "_generate_fn", None) is generate_fn:
                        if callable(set_fn := getattr(gen, "set_generate_fn", None)):
                            set_fn(None)
                        else:
                            gen._generate_fn = None
                if getattr(env, "_generate_fn", None) is generate_fn:
                    env._generate_fn = None
            except Exception as exc:
                logger.debug("Failed to detach rollout generate_fn from environment: %s", exc)
        if callable(rel := getattr(generate_fn, "release", None)):
            rel()
        else:
            for attr in ("last_generation_metadata", "last_generation_tokens"):
                if hasattr(generate_fn, attr):
                    setattr(generate_fn, attr, None)

    def _run_grouped_episodes_coordinated(self, *, state: EasyDeLState, base_seed: int) -> list:
        is_multihost = jax.process_count() > 1
        if not is_multihost or jax.process_index() == 0:
            generate_fn = self._make_generate_fn(state, broadcast_rpc=is_multihost)
            configured_envs: list[tp.Any] = []

            def wrapped_env_factory():
                env = self.env_factory()
                configured_envs.append(env)
                env.configure_generation(
                    generate_fn, tokenizer=self.processing_class, strip_reasoning_fn=self._strip_thinking
                )
                return self._wrap_env_with_tools(env)

            try:
                trajectories = self._rollout_manager.run_grouped_episodes(
                    env_factory=wrapped_env_factory,
                    generate_fn=generate_fn,
                    group_size=self.arguments.group_size,
                    base_seed=base_seed,
                    num_groups=self.arguments.num_env_groups,
                )
            except BaseException as exc:
                if is_multihost:
                    self._broadcast_object_from_host0({"op": "error", "type": type(exc).__name__, "message": str(exc)})
                raise
            finally:
                self._detach_rollout_generation(configured_envs, generate_fn)
            if not is_multihost:
                return trajectories
            self._broadcast_object_from_host0({"op": "done"})
            return self._broadcast_object_from_host0(trajectories)

        while True:
            cmd = self._broadcast_object_from_host0(None)
            op = cmd.get("op")
            if op == "generate":
                self._invoke_rollout_collective(
                    state=state,
                    prompts=cmd["prompts"],
                    prompt_token_ids=cmd.get("prompt_token_ids"),
                    config_overrides=cmd.get("overrides"),
                )
            elif op == "done":
                return self._broadcast_object_from_host0(None)
            elif op == "error":
                raise RuntimeError(f"Host 0 agentic rollout failed ({cmd.get('type')}): {cmd.get('message')}")
            else:
                raise RuntimeError(f"Unexpected multi-host rollout command: {op!r}")

    @staticmethod
    def _is_env_reward_placeholder(reward_func: tp.Any) -> bool:
        return getattr(reward_func, "__name__", None) == "_env_reward_placeholder"

    def _score_auxiliary_rewards(self, trajectories: list) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        active_indices = [i for i, fn in enumerate(self.reward_funcs) if not self._is_env_reward_placeholder(fn)]
        if not active_indices:
            return np.zeros(len(trajectories), dtype=np.float32), {}

        p_msgs, p_txts, c_txts, raw_txts, reas_recs, tc_recs, c_msgs = [], [], [], [], [], [], []
        for traj in trajectories:
            resp_idxs = [i for i, t in enumerate(traj.turns) if t.is_response]
            if not resp_idxs:
                p_msgs.append([{"role": "user", "content": ""}])
                p_txts.append("")
                c_txts.append("")
                raw_txts.append("")
                reas_recs.append(None)
                tc_recs.append(None)
                c_msgs.append({"role": "assistant", "content": ""})
                continue
            final_idx = resp_idxs[-1]
            ft = traj.turns[final_idx]
            prefix = [turn_record_to_message(t) for t in traj.turns[:final_idx]]
            p_msgs.append(prefix)
            try:
                p_txts.append(
                    self.processing_class.apply_chat_template(
                        prefix,
                        tokenize=False,
                        add_generation_prompt=True,
                        tools=getattr(self, "_tool_schemas", self.arguments.tool_schemas),
                    )
                )
            except Exception:
                p_txts.append(str(prefix))
            raw_txts.append(ft.raw_content if ft.raw_content is not None else ft.content)
            c_txts.append(ft.visible_content if ft.visible_content is not None else ft.content)
            reas_recs.append(ft.reasoning)
            tc_recs.append(ft.tool_calls)
            c_msgs.append(turn_record_to_message(ft))

        completions = [[dict(m)] for m in c_msgs]
        raw_completions = [[{**m, "content": rt}] for m, rt in zip(c_msgs, raw_txts, strict=False)]
        total_rewards = np.zeros(len(trajectories), dtype=np.float32)
        breakdown: dict[str, np.ndarray] = {}
        weights = np.asarray(jax.device_get(self.reward_weights), dtype=np.float32)

        for idx in active_indices:
            fn = self.reward_funcs[idx]
            r_proc = self.reward_processing_classes[idx] if self.reward_processing_classes is not None else None
            name = self.reward_func_names[idx]
            if isinstance(fn, EasyDeLState):
                texts = [
                    apply_chat_template({"messages": [*p, c]}, r_proc, tools=self._reward_chat_template_tools())["text"]
                    for p, c in zip(p_msgs, c_msgs, strict=False)
                ]
                tok_in = dict(
                    r_proc(
                        texts,
                        return_tensors="np",
                        padding="max_length",
                        padding_side="right",
                        add_special_tokens=False,
                        truncation=True,
                        return_attention_mask=True,
                        max_length=self.arguments.max_length,
                    )
                )
                values = np.asarray(
                    jax.device_get(reward_scores(fn.apply_fn(fn.graphdef, fn.graphstate, fn.graphother, tok_in).logits)),
                    dtype=np.float32,
                )
            else:

                def _eval_fn(reward_callable: tp.Any = fn) -> np.ndarray:
                    kw = self._build_reward_call_kwargs(
                        reward_callable,
                        prompts=p_msgs,
                        completions=completions,
                        raw_completions=raw_completions,
                        prompt_texts=p_txts,
                        completion_texts=c_txts,
                        raw_text=raw_txts,
                        reasoning=reas_recs,
                        tool_calls=tc_recs,
                        max_length=self.arguments.max_length,
                        trajectories=trajectories,
                    )
                    return np.asarray([v if v is not None else np.nan for v in reward_callable(**kw)], dtype=np.float32)

                if jax.process_count() > 1:
                    values = self._broadcast_object_from_host0(_eval_fn() if jax.process_index() == 0 else None)
                else:
                    values = _eval_fn()
            breakdown[name] = values
            total_rewards = total_rewards + np.nan_to_num(values) * weights[idx]
        return total_rewards, breakdown

    def _apply_auxiliary_rewards_to_trajectories(self, trajectories: list) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if getattr(self.arguments, "reward_mode", None) == "episode":
            for traj in trajectories:
                if len(traj.step_rewards):
                    traj.episode_reward = float(traj.step_rewards[-1])
        aux_rewards, breakdown = self._score_auxiliary_rewards(trajectories)
        if not trajectories or not breakdown:
            return aux_rewards, breakdown
        est = self.arguments.advantage_estimator
        for idx, (traj, aux_r) in enumerate(zip(trajectories, aux_rewards, strict=False)):
            env_r = float(traj.episode_reward)
            aux_v = float(np.nan_to_num(aux_r))
            traj.info["env_reward"] = env_r
            traj.info["aux_reward"] = aux_v
            for name, vals in breakdown.items():
                traj.info[f"aux_reward/{name}"] = float(np.nan_to_num(vals[idx]))
            traj.episode_reward = traj.info["combined_reward"] = env_r + aux_v
            if est in ("step_reinforce", "agentic_reinforce"):
                if traj.step_rewards:
                    traj.step_rewards[-1] += aux_v
                else:
                    traj.step_rewards.append(aux_v)
        return aux_rewards, breakdown

    def _wrap_env_with_tools(self, env: AgenticEnvironment) -> AgenticEnvironment:
        if not self._tools:
            return env
        return ToolEnvWrapper(
            env=env,
            tools=[t.clone_for_episode() for t in self._tools],
            tool_call_parser=self._tool_call_parser,
            max_tool_calls_per_step=self.arguments.max_tool_calls_per_step,
        )

    def _compute_agentic_advantages(self, env_rewards: jax.Array, collated: dict[str, tp.Any]) -> jax.Array:
        est = self.arguments.advantage_estimator
        g = self.arguments.group_size
        sr_list = collated["step_rewards_list"]
        cm, tids = collated["completion_mask"], collated.get("completion_turn_ids")
        if est == "grpo":
            adv, _ = compute_advantages_episode(env_rewards, g, self.scale_rewards)
        elif est == "gigpo":
            adv, _ = compute_advantages_gigpo(
                env_rewards,
                sr_list,
                g,
                episode_weight=self.arguments.episode_reward_weight,
                step_weight=self.arguments.step_reward_weight,
                gamma=self.arguments.step_reward_gamma,
                scale_rewards=self.scale_rewards,
                response_masks=cm,
                turn_ids=tids,
            )
        elif est == "step_reinforce":
            adv = jnp.asarray(
                compute_advantages_step(
                    sr_list,
                    g,
                    self.arguments.step_reward_gamma,
                    response_masks=cm,
                    turn_ids=tids,
                    scale_rewards=self.scale_rewards,
                ),
                dtype=jnp.float32,
            )
        elif est == "agentic_reinforce":
            adv = jnp.asarray(
                compute_advantages_agentic(
                    sr_list, cm, g, self.arguments.step_reward_gamma, turn_ids=tids, scale_rewards=self.scale_rewards
                ),
                dtype=jnp.float32,
            )
        elif est == "reinforce":
            adv = normalize_rewards_batch(env_rewards)
        else:
            raise ValueError(f"Unknown advantage_estimator: {est}")
        return self._to_global_replicated_array(adv, dtype=jnp.float32)

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        with capture_time() as total_time_fn:
            with capture_time() as rollout_time_fn:
                step_counter = self._rollout_step if is_train else getattr(self, "_eval_rollout_step", 0)
                try:
                    trajectories = self._run_grouped_episodes_coordinated(
                        state=state, base_seed=step_counter * self.arguments.num_env_groups
                    )
                    aux_rewards, aux_breakdown = self._apply_auxiliary_rewards_to_trajectories(trajectories)
                    if is_train:
                        self._rollout_step += 1
                    else:
                        self._eval_rollout_step = getattr(self, "_eval_rollout_step", 0) + 1
                finally:
                    if callable(rel := getattr(self, "release_generation_runtime", None)):
                        rel(state=state)
                    elif state is not None and hasattr(getattr(state, "model", None), "pause_esurge"):
                        try:
                            state.model.pause_esurge(release_model_state=True)
                        except Exception as exc:
                            logger.debug("Failed to release eSurge runtime after agentic rollout: %s", exc)
            rollout_time = rollout_time_fn()

            collated = self._rollout_manager.collate_trajectories(
                trajectories,
                max_prompt_length=self.arguments.max_prompt_length,
                max_completion_length=self.arguments.max_completion_length,
            )
            check_replicated_rows(
                getattr(self, "mesh", None),
                prompt_ids=collated["prompt_ids"],
                prompt_mask=collated["prompt_mask"],
                completion_ids=collated["completion_ids"],
                completion_mask=collated["completion_mask"],
                completion_attention_mask=collated["completion_attention_mask"],
                rewards=collated["rewards"],
                logprobs=collated.get("sampling_per_token_logps"),
            )
            prompt_ids = self._to_global_replicated_array(collated["prompt_ids"])
            prompt_mask = self._to_global_replicated_array(collated["prompt_mask"])
            completion_ids = self._to_global_replicated_array(collated["completion_ids"])
            completion_attention_mask = self._to_global_replicated_array(collated["completion_attention_mask"])
            completion_mask = self._to_global_replicated_array(collated["completion_mask"])
            env_rewards_np = np.asarray(collated["rewards"], dtype=np.float32)
            rollout_logps_np = collated.get("sampling_per_token_logps")

            rollout_reasoning = [
                [t.reasoning for t in tr.turns if t.is_response and t.reasoning is not None] or None
                for tr in trajectories
            ]
            rollout_tool_calls = [
                [t.tool_calls for t in tr.turns if t.is_response and t.tool_calls not in (None, [])] or None
                for tr in trajectories
            ]

            with capture_time() as advantage_time_fn:
                advantages = self._compute_agentic_advantages(jnp.asarray(env_rewards_np), collated)
            advantage_time = advantage_time_fn()

            with capture_time() as ref_logps_time_fn:
                sequences = jnp.concatenate([prompt_ids, completion_ids], axis=1)
                seq_mask = jnp.concatenate([prompt_mask, completion_attention_mask], axis=1)
                prompt_len = int(prompt_ids.shape[-1])
                if self.ref_state is None:
                    ref_per_token_logps = self._to_global_replicated_array(
                        np.zeros(completion_ids.shape, dtype=np.float32), dtype=jnp.float32
                    )
                else:
                    ref_per_token_logps = self._to_global_replicated_array(
                        self._reference_logps(self.ref_state, sequences, seq_mask, None, prompt_len), dtype=jnp.float32
                    )
            ref_logps_time = ref_logps_time_fn()

            rollout_logps = (
                self._to_global_replicated_array(rollout_logps_np, dtype=jnp.float32)
                if rollout_logps_np is not None
                else None
            )
            old_per_token_logps = importance_sampling_ratio = None
            if (
                is_train
                and bool(getattr(self.arguments, "esurge_importance_sampling_correction", False))
                and rollout_logps is not None
                and callable(getattr(self, "compute_state_logps", None))
            ):
                pol_kw = normalize_generation_model_kwargs(
                    None, model_callable=getattr(state.model, "forward", state.model)
                )
                old_per_token_logps = self._to_global_replicated_array(
                    self._call_compute_state_logps(
                        state,
                        sequences,
                        seq_mask,
                        pol_kw,
                        prompt_length=prompt_len,
                        logprob_vocab_chunk_size=self.arguments.logprob_vocab_chunk_size,
                    ),
                    dtype=jnp.float32,
                )
                importance_sampling_ratio = self._to_global_replicated_array(
                    self._esurge_importance_sampling_ratio(old_per_token_logps, rollout_logps, completion_mask),
                    dtype=jnp.float32,
                )

            if is_train:
                self._log_training_generations_to_wandb(
                    state=state,
                    prompts=prompt_ids,
                    prompt_mask=prompt_mask,
                    completion_ids=completion_ids,
                    completion_mask=completion_mask,
                    generation_time=rollout_time,
                    reasoning=rollout_reasoning,
                    tool_calls=rollout_tool_calls,
                    source="policy",
                )
        total_time = total_time_fn()

        comp_mask_np = np.asarray(collated["completion_mask"], dtype=np.int32)
        comp_lengths_np = np.sum(comp_mask_np > 0, axis=-1).astype(np.int64)
        group_size = self.arguments.group_size
        frac_zero_std = (
            float(
                np.mean(np.isclose(np.nanstd(env_rewards_np.reshape(-1, group_size), axis=-1), 0.0).astype(np.float32))
            )
            if (env_rewards_np.size and group_size > 0 and env_rewards_np.size % group_size == 0)
            else 0.0
        )
        fin_r = env_rewards_np[np.isfinite(env_rewards_np)]
        pass_rate = float(np.mean(fin_r > 0.0)) if fin_r.size else 0.0
        max_comp_len = int(getattr(self.arguments, "max_completion_length", 0) or 0)
        traj_truncated = [
            bool(
                tr.info.get("truncated", False)
                or (
                    max_comp_len > 0
                    and max(
                        0,
                        len(tr.input_ids)
                        - (
                            int(np.argmax(tr.response_mask))
                            if (tr.response_mask.size and tr.response_mask[int(np.argmax(tr.response_mask))] != 0)
                            else len(tr.input_ids)
                        ),
                    )
                    > max_comp_len
                )
            )
            for tr in trajectories
        ]

        metrics: dict[str, float | int | str] = {
            "reward_mean": float(np.nanmean(env_rewards_np)) if env_rewards_np.size else 0.0,
            "reward_std": float(np.nanstd(env_rewards_np)) if env_rewards_np.size else 0.0,
            "completion_length": _host_mean_float(jnp.sum(completion_mask, -1)),
            "rollout_time": rollout_time,
            "advantage_time": advantage_time,
            "ref_logps_time": ref_logps_time,
            "preprocessing_time": total_time,
            "avg_episode_steps": float(np.mean([t.num_steps for t in trajectories])) if trajectories else 0.0,
            "frac_reward_zero_std": frac_zero_std,
            "rl/pass_rate": pass_rate,
            "rl/truncation_rate": float(np.mean(traj_truncated)) if traj_truncated else 0.0,
            "rl/zero_var_group_frac": frac_zero_std,
        }
        if aux_breakdown:
            metrics["aux_reward_mean"] = float(np.nanmean(aux_rewards))
            for name, vals in aux_breakdown.items():
                metrics[f"aux_reward/{name}"] = float(np.nanmean(vals))

        icepop_active = (
            emit_icepop_metrics(metrics, importance_sampling_ratio, comp_mask_np)
            if importance_sampling_ratio is not None
            else None
        )

        if is_train:
            self._log_trajectories_to_wandb(trajectories, state)
        self._log_trajectories_to_eyvan(
            trajectories=trajectories,
            state=state,
            is_train=is_train,
            env_rewards_np=env_rewards_np,
            advantages=advantages,
            comp_mask_np=comp_mask_np,
            comp_lengths_np=comp_lengths_np,
            traj_truncated=traj_truncated,
            aux_reward_breakdown=aux_breakdown,
            policy_logps=old_per_token_logps if old_per_token_logps is not None else rollout_logps,
            ref_logps=ref_per_token_logps if self.ref_state is not None else None,
            icepop_active_ratios=icepop_active,
        )

        model_batch: dict[str, jax.Array] = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_attention_mask": completion_attention_mask,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "num_items_in_batch": jnp.sum(completion_mask),
        }
        if rollout_logps is not None:
            model_batch["sampling_per_token_logps"] = rollout_logps
            if is_train and getattr(self.arguments, "esurge_importance_sampling_correction", False):
                model_batch["behavior_per_token_logps"] = rollout_logps
        elif is_train and any(
            getattr(self.arguments, k, None) is not None
            for k in ("off_policy_k3_threshold", "off_policy_min_acceptance", "startup_behavior_k3_max")
        ):
            raise ValueError("AgenticMoshPit off-policy checks require sampling log probabilities for every action.")
        if old_per_token_logps is not None:
            model_batch["old_per_token_logps"] = old_per_token_logps
        if importance_sampling_ratio is not None:
            model_batch["importance_sampling_ratio"] = importance_sampling_ratio
        return self._with_behavior_parity_gate(model_batch, metrics) if is_train else (model_batch, metrics)

    def _log_trajectories_to_wandb(self, trajectories: list, state: EasyDeLState) -> None:
        if (
            not self.arguments.use_wandb
            or wandb is None
            or not self.arguments.can_log_metrics
            or not self.arguments.log_training_generations_to_wandb
        ):
            return
        cur_step = int(jax.device_get(state.step))
        rows = []
        for i, traj in enumerate(trajectories):
            turns = [
                {
                    "role": t.role,
                    "content": t.content,
                    **{
                        k: v
                        for k in ("visible_content", "raw_content", "reasoning", "tool_calls")
                        if (v := getattr(t, k)) is not None
                    },
                }
                for t in traj.turns
            ]
            rows.append(
                [
                    cur_step,
                    i,
                    traj.episode_reward,
                    traj.num_steps,
                    _host_scalar_float(jnp.sum(traj.response_mask)),
                    traj.info.get("question", ""),
                    traj.info.get("topic", ""),
                    json.dumps(turns, ensure_ascii=False),
                    traj.info.get("verifier_response", ""),
                ]
            )
        cols = [
            "step",
            "episode_idx",
            "reward",
            "num_turns",
            "response_tokens",
            "question",
            "topic",
            "conversation",
            "verifier_response",
        ]
        wandb.log({"trajectories": wandb.Table(columns=cols, data=rows)}, step=cur_step)

    def _log_trajectories_to_eyvan(
        self,
        *,
        trajectories: list,
        state: EasyDeLState,
        is_train: bool,
        env_rewards_np: np.ndarray,
        advantages: tp.Any,
        comp_mask_np: np.ndarray,
        comp_lengths_np: np.ndarray,
        traj_truncated: list[bool],
        aux_reward_breakdown: dict[str, np.ndarray] | None = None,
        policy_logps: tp.Any = None,
        ref_logps: tp.Any = None,
        icepop_active_ratios: np.ndarray | None = None,
    ) -> None:
        if not trajectories:
            return
        args = getattr(self, "arguments", None)
        fb_step = int(getattr(self, "_rollout_step" if is_train else "_eval_rollout_step", 0))
        cur_step = extract_step(state, fallback=max(0, fb_step - 1))
        policy_version = resolve_policy_version(self, state, cur_step)
        default_env = getattr(self, "_eyvan_env_name", None) or resolve_env_name(
            getattr(self, "env_factory", None), fallback="agentic_moshpit"
        )
        eff_g = max(1, int(getattr(args, "group_size", 1) or 1))

        weight_by_name: dict[str, float] = {}
        if aux_reward_breakdown:
            w_host = to_host_numpy_local_only(getattr(self, "reward_weights", None))
            for wi, r_name in enumerate(getattr(self, "reward_func_names", None) or ()):
                weight_by_name[str(r_name)] = (
                    float(w_host.reshape(-1)[wi]) if (w_host is not None and wi < w_host.size) else 1.0
                )

        tracked: list[TrackedEpisode] = []
        for idx, traj in enumerate(trajectories):
            act_toks = max(0, int(comp_lengths_np[idx])) if idx < comp_lengths_np.size else 0
            ep_r = float(traj.episode_reward)
            fin_sr = [float(r) for r in traj.step_rewards if math.isfinite(float(r))]
            info_dict = traj.info if isinstance(traj.info, dict) else {}
            t_env = info_dict.get("env")
            env_name = str(t_env).strip()[:128] if isinstance(t_env, str) and t_env.strip() else default_env
            extra: dict[str, float] = {
                "action_tokens": float(act_toks),
                "truncated": float(bool(traj_truncated[idx])),
                "mean_turn_reward": float(sum(fin_sr) / len(fin_sr)) if fin_sr else 0.0,
            }
            for ek in ("env_reward", "aux_reward"):
                if ek in info_dict:
                    try:
                        if math.isfinite(val := float(info_dict[ek])):
                            extra[ek] = val
                    except (TypeError, ValueError):
                        pass

            resp_turns = [t for t in traj.turns if t.is_response]
            n_steps = max(len(resp_turns), len(traj.step_rewards))
            turns_out: list[TrackedTurn] = []
            for si in range(n_steps):
                r_val = (
                    float(traj.step_rewards[si])
                    if si < len(traj.step_rewards)
                    else (float(resp_turns[si].reward) if si < len(resp_turns) else 0.0)
                )
                if si < len(resp_turns):
                    rt = resp_turns[si]
                    tok_cnt = len(rt.token_ids) if rt.token_ids is not None else len(rt.content)
                    act_txt = rt.visible_content if rt.visible_content is not None else rt.content
                    mean_lp = (
                        float(np.mean(np.asarray(rt.sampling_logps, dtype=np.float64)))
                        if (rt.sampling_logps is not None and len(rt.sampling_logps) > 0)
                        else None
                    )
                else:
                    tok_cnt, act_txt, mean_lp = 0, f"turn_{si}", None
                is_last = si == n_steps - 1
                turns_out.append(
                    TrackedTurn(
                        reward=r_val,
                        action_text=act_txt,
                        action_tokens=tok_cnt,
                        terminated=bool(is_last and not traj_truncated[idx]),
                        truncated=bool(is_last and traj_truncated[idx]),
                        mean_logprob=mean_lp,
                    )
                )

            first_resp = next((ti for ti, t in enumerate(traj.turns) if t.is_response), len(traj.turns))
            init_turns = traj.turns[:first_resp]
            prompt_text = (
                "\n".join(f"[{t.role}] {t.content}" for t in init_turns)
                if init_turns
                else (str(info_dict["question"]) if info_dict.get("question") else "")
            )
            resp_start = first_resp if first_resp < len(traj.turns) else 0
            parts = []
            for t in traj.turns[resp_start:]:
                c = t.visible_content if t.visible_content is not None else t.content
                if not t.is_response and len(c) > EYVAN_MAX_OBS_PREVIEW_CHARS:
                    c = c[: EYVAN_MAX_OBS_PREVIEW_CHARS - 3] + "..."
                parts.append(f"[{t.role}] {c}")
            response_text = clip_text("\n".join(parts) if parts else "[empty trajectory]", limit=EYVAN_MAX_TEXT_LEN)

            r_comps: dict[str, float] | None = None
            if aux_reward_breakdown:
                r_comps = {"env": float(info_dict.get("env_reward", ep_r))}
                for rn, rv in aux_reward_breakdown.items():
                    r_comps[sanitize_key(f"aux/{rn}")] = float(np.nan_to_num(rv[idx])) * weight_by_name.get(str(rn), 1.0)

            tracked.append(
                TrackedEpisode(
                    reward=ep_r,
                    turns=tuple(turns_out),
                    num_steps=max(0, int(traj.num_steps)),
                    action_tokens=act_toks,
                    truncated=bool(traj_truncated[idx]),
                    env=env_name,
                    group_key=f"g{idx // eff_g}",
                    episode_id=f"s{cur_step}-e{idx}",
                    prompt_text=prompt_text,
                    response_text=response_text,
                    extra=extra,
                    reward_components=r_comps,
                )
            )

        self.track_agentic_episodes(
            tracked,
            step=cur_step,
            is_train=is_train,
            env_name=default_env,
            policy_version=policy_version,
            advantages=advantages,
            comp_mask=comp_mask_np,
            policy_logps=policy_logps,
            ref_logps=ref_logps,
            reward_dist_values=env_rewards_np,
            length_dist_key="rl/completion_length_dist",
            icepop_active_ratios=icepop_active_ratios,
        )
