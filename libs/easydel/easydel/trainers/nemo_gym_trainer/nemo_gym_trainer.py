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
"""NeMo Gym style GRPO trainer backed by EasyDeL/eSurge generation."""

from __future__ import annotations

import inspect
import typing as tp
from collections.abc import Mapping

import jax
import numpy as np

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.utils import Registry

from .._policy_gradient_base import broadcast_object_from_host0 as _broadcast_object_from_host0
from .._shared.environment import ToolEnvWrapper
from ..group_relative_policy_optimization import GRPOTrainer
from ..training_utils import filter_kwargs_for_callable
from ._fn import (
    _as_mapping,
    _decode_json_container_if_needed,
    _environment_reward_func,
    _NeMoGymGrainCollator,
    _NeMoGymPreprocessTransform,
    _NeMoGymTFDSCollator,
    _normalize_step_result,
)
from .nemo_gym_config import NeMoGymConfig


def _is_array_like(value: object) -> bool:
    if isinstance(value, str | bytes | bytearray | Mapping | list | tuple | np.generic):
        return False
    return isinstance(value, np.ndarray | jax.Array)


def _to_host_arr(value: object) -> np.ndarray:
    return np.asarray(jax.device_get(value)) if isinstance(value, jax.Array) else np.asarray(value)


def _to_python_scalar_or_value(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray | jax.Array):
        arr = _to_host_arr(value)
        return arr.item() if arr.ndim == 0 else arr.tolist()
    return value


def _collect_pytree_batch_info(tree: Mapping[tp.Any, tp.Any]) -> tuple[bool, int | None, bool]:
    batch_len: int | None = None
    has_leaf = has_array_leaf = False

    def _visit(node: object) -> bool:
        nonlocal batch_len, has_leaf, has_array_leaf
        if isinstance(node, Mapping):
            return bool(node) and all(_visit(v) for v in node.values())
        has_leaf = True
        if _is_array_like(node):
            arr = _to_host_arr(node)
            if arr.ndim == 0:
                return False
            has_array_leaf = True
            length = int(arr.shape[0])
        elif isinstance(node, list | tuple):
            length = len(node)
        else:
            return False
        if batch_len is None:
            batch_len = length
        return batch_len == length

    return (_visit(tree) and has_leaf), batch_len, has_array_leaf


def _slice_pytree_mapping(tree: Mapping[tp.Any, tp.Any], index: int) -> dict[tp.Any, tp.Any]:
    return {
        k: _slice_pytree_mapping(v, index)
        if isinstance(v, Mapping)
        else _to_python_scalar_or_value(
            _to_host_arr(v)[index] if _is_array_like(v) else (v[index] if isinstance(v, list | tuple) else v)
        )
        for k, v in tree.items()
    }


def _unbatch_sidechannel_column(value: object, *, expected_len: int | None = None) -> list[object]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return [_to_python_scalar_or_value(x) for x in value]
    if _is_array_like(value):
        arr = _to_host_arr(value)
        return [arr.item()] if arr.ndim == 0 else [_to_python_scalar_or_value(x) for x in arr]
    if isinstance(value, Mapping):
        ok, batch_len, has_arr = _collect_pytree_batch_info(value)
        if ok and batch_len is not None and (has_arr or expected_len is None or batch_len == expected_len):
            return [_slice_pytree_mapping(value, i) for i in range(batch_len)]
        return [dict(value)]
    return [_to_python_scalar_or_value(value)]


@Registry.register("trainer", "nemo_gym")
class NeMoGymTrainer(GRPOTrainer):
    """GRPO trainer for NeMo Gym style environments using local eSurge rollouts."""

    arguments: NeMoGymConfig

    def __init__(
        self,
        arguments: NeMoGymConfig,
        model: EasyDeLBaseModule | EasyDeLState | None,
        reward_funcs: object | list[object] | None = None,
        train_dataset: object | None = None,
        eval_dataset: object | dict[str, object] | None = None,
        processing_class: object | None = None,
        reward_processing_classes: object | list[object] | None = None,
        data_tokenize_fn: tp.Callable[..., object] | None = None,
        tools: list[dict | str | tp.Callable[..., object]] | None = None,
        environment_factory: tp.Callable[..., object] | None = None,
    ) -> None:
        if not isinstance(arguments, NeMoGymConfig):
            raise TypeError(f"arguments must be NeMoGymConfig, got {type(arguments)}")
        self._nemo_active_metadata: list[dict[str, object]] = []
        self._nemo_active_agent_refs: list[object] = []
        using_default_reward = reward_funcs is None
        super().__init__(
            arguments=arguments,
            model=model,
            reward_funcs=_environment_reward_func if reward_funcs is None else reward_funcs,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            data_tokenize_fn=data_tokenize_fn,
            tools=tools,
            environment_factory=environment_factory,
        )
        if using_default_reward:
            self.reward_weights = self.reward_weights * 0.0

    def _get_preprocess_transform(self):
        base = super()._get_preprocess_transform()
        if base is None:
            return None
        return _NeMoGymPreprocessTransform(
            base, metadata_key=self.arguments.metadata_key, agent_ref_key=self.arguments.agent_ref_key
        )

    def create_grain_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        return _NeMoGymGrainCollator(
            super().create_grain_collect_function(max_sequence_length, truncation_mode),
            metadata_key=self.arguments.metadata_key,
            agent_ref_key=self.arguments.agent_ref_key,
        )

    def create_tfds_collect_function(
        self, max_sequence_length: int, truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end"
    ) -> tp.Callable:
        return _NeMoGymTFDSCollator(
            super().create_tfds_collect_function(max_sequence_length, truncation_mode),
            metadata_key=self.arguments.metadata_key,
            agent_ref_key=self.arguments.agent_ref_key,
        )

    def _extract_nemo_sidechannels(
        self, batch: Mapping[str, object] | tp.Sequence[Mapping[str, object]]
    ) -> tuple[list[dict[str, object]], list[object]]:
        m_key, a_key = self.arguments.metadata_key, self.arguments.agent_ref_key
        if isinstance(batch, list | tuple):
            has_meta = any(isinstance(r, Mapping) and r.get(m_key) is not None for r in batch)
            metadata = [_as_mapping(r.get(m_key)) if isinstance(r, Mapping) else {} for r in batch] if has_meta else []
            has_refs = any(isinstance(r, Mapping) and r.get(a_key) is not None for r in batch)
            raw_refs = (
                [_decode_json_container_if_needed(r.get(a_key)) if isinstance(r, Mapping) else None for r in batch]
                if has_refs
                else None
            )
        elif isinstance(batch, Mapping):
            input_ids = batch.get("input_ids")
            exp_len: int | None = None
            if _is_array_like(input_ids) and (arr := _to_host_arr(input_ids)).ndim >= 1:
                exp_len = int(arr.shape[0])
            elif isinstance(input_ids, list | tuple):
                exp_len = len(input_ids)
            metadata = (
                [_as_mapping(v) for v in _unbatch_sidechannel_column(mv, expected_len=exp_len)]
                if (mv := batch.get(m_key)) is not None
                else []
            )
            raw_refs = (
                [_decode_json_container_if_needed(v) for v in _unbatch_sidechannel_column(av, expected_len=exp_len)]
                if (av := batch.get(a_key)) is not None
                else None
            )
        else:
            return [], []

        if raw_refs is not None:
            agent_refs = (
                [ref if ref is not None else metadata[i].get(a_key) for i, ref in enumerate(raw_refs)]
                if (metadata and len(raw_refs) == len(metadata))
                else list(raw_refs)
            )
        else:
            agent_refs = [item.get(a_key) for item in metadata] if metadata else []
        return metadata, agent_refs

    @staticmethod
    def _expand_sidechannel(values: list[object], target_len: int) -> list[object | None]:
        if target_len < 0:
            raise ValueError(f"target_len must be non-negative, got {target_len}.")
        if not values:
            return [None] * target_len
        if target_len == 0:
            return []
        if len(values) == target_len:
            return list(values)
        if target_len % len(values) != 0:
            raise ValueError(
                f"Cannot align side-channel values of length {len(values)} to {target_len} completions: "
                f"{target_len} is not divisible by {len(values)}."
            )
        repeat = target_len // len(values)
        return [v for v in values for _ in range(repeat)]

    def _make_nemo_environment(self, metadata: object, agent_ref: object) -> object:
        if self.environment_factory is None:
            raise ValueError("NeMoGymTrainer requires `environment_factory` for environment reward feedback.")
        filtered = filter_kwargs_for_callable(
            self.environment_factory,
            {"metadata": metadata, "agent_ref": agent_ref, "request_timeout": self.arguments.request_timeout},
        )
        try:
            sig = inspect.signature(self.environment_factory)
        except (TypeError, ValueError):
            return self.environment_factory(**filtered)
        for args, kw in (((), filtered), ((metadata,), {}), ((), {})):
            try:
                sig.bind(*args, **kw)
            except TypeError:
                continue
            return self.environment_factory(*args, **kw)
        raise TypeError(f"Unsupported NeMo environment factory signature: {sig}")

    def _execute_environment_feedback_local(
        self, *, action_texts: list[str], tool_calls: list[object | None]
    ) -> dict[str, list[object]]:
        meta_rows = self._expand_sidechannel(self._nemo_active_metadata, len(action_texts))
        agent_refs = self._expand_sidechannel(self._nemo_active_agent_refs, len(action_texts))
        env_tools = getattr(self, "_environment_tools", None)
        tool_parser = getattr(self, "_environment_tool_parser", None)
        obs_l, rew_l, term_l, trunc_l, info_l = [], [], [], [], []

        for idx, action_text in enumerate(action_texts):
            env = self._make_nemo_environment(meta_rows[idx], agent_refs[idx])
            if env_tools and not isinstance(env, ToolEnvWrapper):
                env = ToolEnvWrapper(
                    env=env,
                    tools=[t.clone_for_episode() if hasattr(t, "clone_for_episode") else t for t in env_tools],
                    tool_call_parser=tool_parser,
                    max_tool_calls_per_step=self.arguments.max_tool_calls_per_step,
                )
            try:
                if callable(reset := getattr(env, "reset", None)):
                    payload = {"metadata": meta_rows[idx], "agent_ref": agent_refs[idx]}
                    if isinstance(env, ToolEnvWrapper):
                        if callable(inner_reset := getattr(env.env, "reset", None)):
                            env.reset(**filter_kwargs_for_callable(inner_reset, payload))
                        else:
                            env._tool_calls_this_step = 0
                            env._reset_tools()
                    else:
                        reset(**filter_kwargs_for_callable(reset, payload))
                if callable(step_tc := getattr(env, "step_with_tool_calls", None)):
                    step_res = step_tc(action_text, tool_calls=tool_calls[idx] if idx < len(tool_calls) else None)
                else:
                    runner = next((fn for name in ("run", "step") if callable(fn := getattr(env, name, None))), None)
                    if runner is None:
                        raise TypeError("NeMo Gym environments must provide run(action) or step(action).")
                    step_res = runner(action_text)
                obs, rew, done, trunc, info = _normalize_step_result(step_res)
                obs_l.append(obs)
                rew_l.append(float(rew) * float(self.arguments.environment_reward_weight))
                term_l.append(done)
                trunc_l.append(trunc)
                info_l.append(info)
            finally:
                if callable(close := getattr(env, "close", None)):
                    close()

        return {
            "environment_observations": obs_l,
            "environment_rewards": rew_l,
            "environment_terminated": term_l,
            "environment_truncated": trunc_l,
            "environment_infos": info_l,
        }

    def _run_environment_feedback(
        self, *, action_texts: list[str], tool_calls: list[object | None]
    ) -> dict[str, list[object]] | None:
        if self.environment_factory is None:
            return None
        if jax.process_count() <= 1:
            return self._execute_environment_feedback_local(action_texts=action_texts, tool_calls=tool_calls)
        if jax.process_index() == 0:
            try:
                feedback = self._execute_environment_feedback_local(action_texts=action_texts, tool_calls=tool_calls)
            except BaseException as exc:
                _broadcast_object_from_host0({"ok": False, "type": type(exc).__name__, "message": str(exc)})
                raise
            _broadcast_object_from_host0({"ok": True, "payload": feedback})
            return feedback
        env = _broadcast_object_from_host0(None)
        if not isinstance(env, dict) or not env.get("ok"):
            et = env.get("type", "RuntimeError") if isinstance(env, dict) else "RuntimeError"
            em = env.get("message", "unknown error") if isinstance(env, dict) else str(env)
            raise RuntimeError(f"Host 0 NeMo environment feedback failed ({et}): {em}")
        return env["payload"]

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, object] | list[dict[str, object]], is_train: bool
    ) -> tuple[dict[str, object], dict[str, float | int | str]]:
        batch = self._apply_user_data_collator(batch)
        metadata, agent_refs = self._extract_nemo_sidechannels(batch)
        if isinstance(batch, Mapping):
            parent_batch: object = dict(batch)
            if self.arguments.metadata_key in parent_batch and metadata:
                parent_batch[self.arguments.metadata_key] = metadata
            if self.arguments.agent_ref_key in parent_batch and agent_refs:
                parent_batch[self.arguments.agent_ref_key] = agent_refs
        else:
            parent_batch = batch
        self._nemo_active_metadata, self._nemo_active_agent_refs = metadata, agent_refs
        try:
            model_batch, metrics = super()._preprocess_batch_input(state=state, batch=parent_batch, is_train=is_train)
        finally:
            self._nemo_active_metadata, self._nemo_active_agent_refs = [], []
        return model_batch, {
            **metrics,
            "nemo_gym/environment_enabled": int(self.environment_factory is not None),
            "nemo_gym/metadata_rows": len(metadata),
        }
