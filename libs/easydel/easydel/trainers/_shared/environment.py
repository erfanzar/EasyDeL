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
"""Shared text environments, tool-call parsers, and guarded tool wrappers."""

from __future__ import annotations

import abc
import json
import re
import typing as tp
import uuid
from dataclasses import dataclass, field

from ..agentic_rollout.dispatcher import ToolDispatcher
from ..agentic_rollout.guards import TwoStageToolGuard
from ..agentic_rollout.schema import GuardContext, NormalizedToolCall

if tp.TYPE_CHECKING:
    from .tools import Tool


@dataclass
class StepResult:
    """Result from a single environment step."""

    observation: str
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    info: dict[str, tp.Any] = field(default_factory=dict)


@dataclass
class ResetResult:
    """Result from an environment reset."""

    observation: str
    info: dict[str, tp.Any] = field(default_factory=dict)


class AgenticEnvironment(abc.ABC):
    """Abstract base class for multi-turn text-based agentic training environments."""

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> ResetResult:
        """Reset the environment and return an initial observation."""

    @abc.abstractmethod
    def step(self, action: str) -> StepResult:
        """Process the agent's action and return the next state."""

    def reset_batch(self, environments: list[AgenticEnvironment], seeds: list[int | None]) -> list[ResetResult]:
        return [env.reset(seed=seed) for env, seed in zip(environments, seeds, strict=True)]

    def finalize_batch(self, environments: list[AgenticEnvironment]) -> list[StepResult | None]:
        return [None for _ in environments]

    def configure_generation(
        self,
        generate_fn: tp.Callable,
        *,
        tokenizer: tp.Any = None,
        strip_reasoning_fn: tp.Callable[[str], str] | None = None,
    ) -> None:
        return None

    def record_tool_turn(self, action: str, tool_result: StepResult) -> None:  # noqa: B027
        """Observe an assistant turn intercepted by :class:`ToolEnvWrapper`."""

    def close(self) -> None:  # noqa: B027
        """Clean up any resources held by the environment."""

    @property
    def max_steps(self) -> int | None:
        return None


def _make_regex_parser(pattern: str) -> tp.Callable[[str], list[tuple[str, str]]]:
    compiled = re.compile(pattern, re.DOTALL)

    def parser(action: str) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        for match in compiled.finditer(action):
            try:
                data = json.loads(match.group(1) if match.lastindex else match.group(0))
            except (json.JSONDecodeError, ValueError, TypeError, IndexError):
                continue
            if isinstance(data, dict) and isinstance(name := data.get("name"), str) and name.strip():
                results.append((name.strip(), json.dumps(data.get("arguments", {}))))
        return results

    return parser


_default_tool_call_parser = _make_regex_parser(r"<tool_call>\s*(.*?)\s*</tool_call>")


def _make_inference_tool_parser(parser_name: str, tokenizer: tp.Any | None) -> tp.Callable[[str], list[tuple[str, str]]]:
    from easydel.inference.tools import ToolParserManager

    parser_cls = ToolParserManager.get_tool_parser(parser_name)
    if tokenizer is None:
        raise ValueError(
            f"Tokenizer is required when using registered tool parser '{parser_name}'. Pass a tokenizer to the trainer."
        )
    parser_instance = parser_cls(tokenizer)

    def parser(action: str) -> list[tuple[str, str]]:
        result = parser_instance.extract_tool_calls(action, request=None)
        if not result.tools_called:
            return []
        return [
            (tc.function.name.strip(), ToolEnvWrapper._coerce_tool_args_json(tc.function.arguments))
            for tc in result.tool_calls
            if isinstance(tc.function.name, str) and tc.function.name.strip()
        ]

    return parser


def create_tool_call_parser(
    tool_caller: str | None, tokenizer: tp.Any | None = None
) -> tp.Callable[[str], list[tuple[str, str]]]:
    """Create a tool call parser from a registered parser name, ``regex:...`` pattern, or ``None``."""
    if tool_caller is None:
        return _default_tool_call_parser
    if tool_caller.startswith("regex:"):
        return _make_regex_parser(tool_caller[len("regex:") :])
    return _make_inference_tool_parser(tool_caller, tokenizer)


class ToolEnvWrapper(AgenticEnvironment):
    """Wraps an environment with tool-calling capabilities and guarded tool dispatch."""

    def __init__(
        self,
        env: AgenticEnvironment,
        tools: list[Tool],
        tool_call_parser: tp.Callable[[str], list[tuple[str, str]]] | None = None,
        max_tool_calls_per_step: int = 5,
        tool_guard: TwoStageToolGuard | None = None,
    ):
        self.env = env
        self.tools = {tool.name: tool for tool in tools}
        self.tool_call_parser = tool_call_parser or _default_tool_call_parser
        self.max_tool_calls_per_step = max_tool_calls_per_step
        self._tool_calls_this_step = 0
        self._wrapper_id = uuid.uuid4().hex
        self._episode_seq = 0
        self.guard_context = GuardContext(episode_id=f"uninitialized:{self._wrapper_id}:0")
        self.dispatcher = ToolDispatcher(
            {name: (lambda _t=tool, **kw: _t.execute(json.dumps(kw))) for name, tool in self.tools.items()},
            guard=tool_guard,
        )

    def _next_episode_id(self, seed: int | None) -> str:
        self._episode_seq += 1
        return f"{seed}:{self._wrapper_id}:{self._episode_seq}"

    @staticmethod
    def _extract_reset_intent(result: tp.Any) -> str:
        obs = getattr(result, "observation", "") if result is not None else ""
        return "" if obs is None else (obs if isinstance(obs, str) else str(obs))

    def reset_batch(self, environments: list[AgenticEnvironment], seeds: list[int | None]) -> list[ResetResult]:
        if not all(isinstance(env, ToolEnvWrapper) for env in environments) or not callable(
            reset_batch := getattr(self.env, "reset_batch", None)
        ):
            return super().reset_batch(environments, seeds)
        results = reset_batch([env.env for env in environments], seeds)
        for env, seed, result in zip(environments, seeds, results, strict=True):
            env._tool_calls_this_step = 0
            env._reset_tools()
            env.guard_context = GuardContext(
                episode_id=env._next_episode_id(seed), intent=self._extract_reset_intent(result)
            )
        return results

    def finalize_batch(self, environments: list[AgenticEnvironment]) -> list[StepResult | None]:
        if not all(isinstance(env, ToolEnvWrapper) for env in environments) or not callable(
            finalize_batch := getattr(self.env, "finalize_batch", None)
        ):
            return super().finalize_batch(environments)
        return finalize_batch([env.env for env in environments])

    def configure_generation(self, generate_fn: tp.Callable, **kwargs) -> None:
        self.env.configure_generation(generate_fn, **kwargs)

    def _reset_tools(self) -> None:
        for tool in self.tools.values():
            if callable(reset := getattr(tool, "reset_episode", None)):
                reset()

    def reset(self, seed: int | None = None, **kwargs: tp.Any) -> ResetResult:
        self._tool_calls_this_step = 0
        self._reset_tools()
        if kwargs:
            from ..training_utils import filter_kwargs_for_callable

            payload = {**kwargs, **({"seed": seed} if seed is not None else {})}
            result = self.env.reset(**filter_kwargs_for_callable(self.env.reset, payload))
        else:
            result = self.env.reset(seed=seed)
        self.guard_context = GuardContext(
            episode_id=self._next_episode_id(seed), intent=self._extract_reset_intent(result)
        )
        return result

    @staticmethod
    def _coerce_tool_args_json(tool_args: tp.Any) -> str:
        if tool_args is None:
            return "{}"
        if isinstance(tool_args, str):
            return tool_args
        try:
            return json.dumps(tool_args)
        except (TypeError, ValueError):
            return str(tool_args)

    def _normalize_structured_tool_calls(self, tool_calls: tp.Any | None) -> list[tuple[str, str]]:
        if not isinstance(tool_calls, list):
            return []

        def _get(obj: tp.Any, key: str, default: tp.Any = None) -> tp.Any:
            return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

        normalized: list[tuple[str, str]] = []
        for call in tool_calls:
            if isinstance(call, tuple) and len(call) == 2:
                name, args = call
            else:
                fn = _get(call, "function")
                if fn is not None and (isinstance(fn, dict) or not isinstance(call, dict)):
                    name = _get(fn, "name", "") or _get(call, "name", "") or ""
                    args = _get(fn, "arguments")
                    if args is None:
                        args = _get(call, "arguments", _get(call, "args", "{}"))
                else:
                    name = _get(call, "name", "") or ""
                    args = _get(call, "arguments", _get(call, "args", "{}"))
            if isinstance(name, str) and name.strip():
                normalized.append((name.strip(), self._coerce_tool_args_json(args)))
        return normalized

    def _parse_raw_tool_args(self, args_str: str, tool: tp.Any) -> tuple[tp.Any, Exception | None]:
        if tool is not None and callable(normalize := getattr(tool, "normalize_arguments", None)):
            try:
                return normalize(args_str), None
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return {"arguments": args_str}, exc
        try:
            parsed = json.loads(args_str)
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed = args_str
        if not isinstance(parsed, dict):
            key = (
                next(iter(tool.chat_schema.get("parameters", {}).get("properties", {})), "arguments")
                if tool is not None
                else "arguments"
            )
            parsed = {key: parsed}
        return parsed, None

    def _execute_tool_calls(self, parsed_calls: list[tuple[str, str]]) -> StepResult | None:
        if not parsed_calls or self._tool_calls_this_step >= self.max_tool_calls_per_step:
            return None
        selected = list(parsed_calls[: self.max_tool_calls_per_step - self._tool_calls_this_step])
        if not selected:
            return None

        canonical_calls: list[NormalizedToolCall] = []
        prepared: dict[int, tuple[str, str, Exception | None]] = {}
        invalid_slots: dict[int, str] = {}
        recorded_calls: list[dict[str, tp.Any]] = []

        for slot_idx, (raw_name, raw_args) in enumerate(selected):
            args_str = self._coerce_tool_args_json(raw_args)
            if not isinstance(raw_name, str) or not raw_name.strip():
                invalid_slots[slot_idx] = f"Error: invalid tool name {raw_name!r}."
                recorded_calls.append({"name": str(raw_name), "args": args_str})
                continue
            name = raw_name.strip()
            recorded_calls.append({"name": name, "args": args_str})
            arguments, prep_error = self._parse_raw_tool_args(args_str, self.tools.get(name))
            try:
                canonical = NormalizedToolCall.create(name, arguments, call_id=str(slot_idx))
            except (ValueError, TypeError) as exc:
                prep_error = prep_error or exc
                canonical = NormalizedToolCall.create(name, {"raw_arguments": args_str}, call_id=str(slot_idx))
            prepared[slot_idx] = (name, args_str, prep_error)
            canonical_calls.append(canonical)

        def execute(call: NormalizedToolCall):
            name, args_str, prep_error = prepared[int(call.call_id)]
            if prep_error is not None:
                return f"Error: invalid tool arguments: {prep_error}"
            if (tool := self.tools.get(name)) is None:
                return f"Error: unknown tool '{name}'."
            try:
                return tool.execute(args_str)
            except Exception as exc:
                return f"Error executing tool '{name}': {exc}"

        dispatched_by_slot = (
            {
                int(r.call.call_id): r
                for r in self.dispatcher.dispatch_many(canonical_calls, self.guard_context, execute=execute)
            }
            if canonical_calls
            else {}
        )
        observations: list[str] = []
        total_reward, any_term, any_trunc = 0.0, False, False
        for slot_idx in range(len(selected)):
            if slot_idx in invalid_slots:
                observations.append(f"[invalid_tool_call]: {invalid_slots[slot_idx]}")
            elif slot_idx in dispatched_by_slot:
                res = dispatched_by_slot[slot_idx]
                observations.append(f"[{res.call.name}]: {res.observation}")
                total_reward += float(res.execution.reward)
                any_term = any_term or bool(res.terminated)
                any_trunc = any_trunc or bool(res.truncated)

        self._tool_calls_this_step += len(selected)
        return StepResult(
            observation="\n".join(observations),
            reward=total_reward,
            terminated=any_term,
            truncated=any_trunc,
            info={"tool_calls": recorded_calls, "guard_events": tuple(self.guard_context.events)},
        )

    def _notify_inner_tool_turn(self, action: str, step_result: StepResult) -> None:
        if callable(fn := getattr(self.env, "record_tool_turn", None)):
            fn(action, step_result)

    def step_with_tool_calls(self, action: str, *, tool_calls: tp.Any | None = None) -> StepResult:
        self._tool_calls_this_step = 0
        self.guard_context.advance_step()
        for calls in (self._normalize_structured_tool_calls(tool_calls), self.tool_call_parser(action)):
            if (step_result := self._execute_tool_calls(calls)) is not None:
                self._notify_inner_tool_turn(action, step_result)
                return step_result
        for attr in ("step", "run"):
            if callable(fn := getattr(self.env, attr, None)):
                return fn(action)
        raise TypeError("Wrapped environment must provide step(action) or run(action).")

    def step(self, action: str) -> StepResult:
        return self.step_with_tool_calls(action)

    def close(self) -> None:
        self.env.close()

    @property
    def max_steps(self) -> int | None:
        return self.env.max_steps
