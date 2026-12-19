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

"""Hugging Face-style ``AutoEnvironment`` discovery, instantiation, and reward adapters."""

from __future__ import annotations

import collections.abc
import inspect
import math
import typing as tp

from easydel.utils import Registry

if tp.TYPE_CHECKING:
    from easydel.trainers._shared.environment import AgenticEnvironment, StepResult

    from .harnesses import HarnessPreset
    from .prime_hub import PrimeHubEnvironments, PrimeHubEnvSpec
    from .runtime import ContainerConfig, KiriRuntime, SandboxPool


def _extract_text(value: tp.Any) -> str:
    """Extract plain text from a string, chat message mapping, or list of messages/content blocks."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, collections.abc.Mapping):
        for key in ("content", "text"):
            if key in value:
                return _extract_text(value[key])
        return str(value)
    if isinstance(value, (list, tuple)):
        return "\n".join(part for item in value if (part := _extract_text(item)))
    return str(value)


def _as_column(val: tp.Any, n: int) -> list[tp.Any] | None:
    """Return ``val`` as an ``n``-element list if it represents a per-sample column."""
    if val is None or isinstance(val, (str, bytes, collections.abc.Mapping)):
        return None
    if isinstance(val, (list, tuple)):
        return list(val) if len(val) == n else None
    if hasattr(val, "tolist"):
        if hasattr(val, "shape"):
            shape = getattr(val, "shape", ())
            return list(val.tolist()) if isinstance(shape, tuple) and len(shape) >= 1 and shape[0] == n else None
        converted = val.tolist()
        if isinstance(converted, list) and len(converted) == n:
            return converted
    return None


def _row_prompt(row: collections.abc.Mapping[str, tp.Any]) -> str:
    for key in ("prompt", "problem_statement", "task_prompt", "question", "instruction", "query"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
        if isinstance(val, list) and val:
            last = val[-1]
            if isinstance(last, collections.abc.Mapping) and "content" in last:
                return _extract_text(last["content"])
    return ""


def _filter_ctor_kwargs(cls: type, kwargs: collections.abc.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params and k != "self"}


def _resolve_prime_hub(spec: tp.Any) -> PrimeHubEnvironments | None:
    from .prime_hub import PrimeHubEnvironments, is_prime_hub_spec, parse_prime_hub_shorthand

    if isinstance(spec, PrimeHubEnvironments):
        return spec
    if isinstance(spec, str) and parse_prime_hub_shorthand(spec) is not None:
        return PrimeHubEnvironments.from_config(spec)
    if (
        isinstance(spec, collections.abc.Mapping)
        and is_prime_hub_spec(spec)
        and ("envs" in spec or "prime_hub_envs" in spec)
    ):
        return PrimeHubEnvironments.from_config(spec)
    return None


class AutoEnvironment:
    """Hugging Face-style factory for EasyDeL RL environments."""

    @staticmethod
    def list() -> list[str]:
        """Return all registered environment names."""
        from ._base import list_environments

        return list_environments()

    @staticmethod
    def register(name: str | collections.abc.Sequence[str]):
        """Decorator registering a custom :class:`AgenticEnvironment` subclass."""
        from ._base import register_environment

        return register_environment(name)

    @classmethod
    def infer_name(cls, task: collections.abc.Mapping[str, tp.Any]) -> str:
        """Infer the most suitable registered environment name from a task/dataset row."""
        explicit = task.get("environment") or task.get("env_name") or task.get("env_type")
        if isinstance(explicit, str) and explicit:
            return explicit
        if "harness" in task:
            return "harness"
        if "prime_env" in task or "prime_hub_env" in task:
            return "prime_hub"
        if any(
            k in task for k in ("test_patch", "fail_to_pass", "pass_to_pass", "repo_dir", "repo_archive", "bug_patch")
        ):
            return "swe_repo"
        if any(k in task for k in ("verify_script", "setup_script")):
            return "terminal"
        if any(k in task for k in ("stdin_tests", "test_code")):
            return "code_judge"
        if "initial_state" in task and "tools" in task:
            return "synthetic_tool"
        if "answer" in task or "verifier" in task:
            return "python_tir"
        raise ValueError(
            "Cannot infer environment from task keys "
            f"{sorted(task.keys())}. Pass `environment=<name>` or include task-specific fields "
            "(e.g. `test_patch`/`fail_to_pass`, `stdin_tests`/`test_code`, `verify_script`, `answer`, or `harness`)."
        )

    @classmethod
    def from_name(
        cls,
        name: str | HarnessPreset | PrimeHubEnvironments | PrimeHubEnvSpec | collections.abc.Mapping[str, tp.Any],
        **kwargs: tp.Any,
    ) -> AgenticEnvironment:
        """Instantiate an environment from a registered name, dict spec, Prime Hub spec, or :class:`HarnessPreset`."""
        from ._base import _ensure_environments_registered, build_environment
        from .harnesses import HarnessPreset
        from .prime_hub import PrimeHubEnvSpec

        _ensure_environments_registered()
        if isinstance(name, HarnessPreset):
            return build_environment("harness", harness=name, **kwargs)
        if (hub := _resolve_prime_hub(name)) is not None:
            return hub.make_environment(**kwargs)
        if isinstance(name, PrimeHubEnvSpec):
            return build_environment("prime_hub", prime_env=name, **kwargs)
        if isinstance(name, collections.abc.Mapping):
            return build_environment(name, **kwargs)
        env_cls = Registry.get_or_raise("environment", name)
        return env_cls(**_filter_ctor_kwargs(env_cls, kwargs))

    @classmethod
    def from_task(
        cls,
        task: collections.abc.Mapping[str, tp.Any],
        *,
        environment: (
            str | HarnessPreset | PrimeHubEnvironments | PrimeHubEnvSpec | collections.abc.Mapping[str, tp.Any] | None
        ) = None,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str | None = None,
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        **overrides: tp.Any,
    ) -> AgenticEnvironment:
        """Build an environment directly from a dataset row or task dictionary."""
        from ._base import _ensure_environments_registered
        from .harnesses import HarnessPreset
        from .prime_hub import PrimeHubEnvSpec

        _ensure_environments_registered()
        merged: dict[str, tp.Any] = dict(task)
        prompt = _row_prompt(task)
        if prompt:
            for key in ("problem_statement", "task_prompt"):
                if not isinstance(merged.get(key), str):
                    merged[key] = prompt
        for key, val in (
            ("runtime", runtime),
            ("backend", backend),
            ("endpoint", endpoint),
            ("container_config", container_config),
        ):
            if val is not None:
                merged[key] = val
        merged.update(overrides)

        if (hub := _resolve_prime_hub(environment)) is not None:
            if prompt and not isinstance(merged.get("prompt"), (str, list)):
                merged["prompt"] = prompt
            return hub.make_environment(merged)

        if isinstance(environment, PrimeHubEnvSpec):
            env_name = "prime_hub"
            merged.setdefault("prime_env", environment)
        elif isinstance(environment, HarnessPreset):
            env_name = "harness"
            merged.setdefault("harness", environment)
        elif isinstance(environment, collections.abc.Mapping):
            spec_copy = dict(environment)
            env_name = str(spec_copy.pop("name", None) or spec_copy.pop("type", None) or cls.infer_name(merged))
            merged = {**spec_copy, **merged}
        elif environment is not None and environment != "auto":
            env_name = str(environment)
        else:
            env_name = cls.infer_name(merged)

        if prompt:
            allowed_prompt_types: tuple[type, ...] = (str, list) if env_name == "prime_hub" else (str,)
            if not isinstance(merged.get("prompt"), allowed_prompt_types):
                merged["prompt"] = prompt

        env_cls = Registry.get_or_raise("environment", env_name)
        return env_cls(**_filter_ctor_kwargs(env_cls, merged))

    @classmethod
    def from_dataset(
        cls,
        dataset: collections.abc.Iterable[collections.abc.Mapping[str, tp.Any]],
        *,
        environment: str | HarnessPreset | collections.abc.Mapping[str, tp.Any] | None = None,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str | None = None,
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        **overrides: tp.Any,
    ) -> collections.abc.Iterator[AgenticEnvironment]:
        """Lazily yield one configured :class:`AgenticEnvironment` per dataset row."""
        for row in dataset:
            yield cls.from_task(
                row,
                environment=environment,
                runtime=runtime,
                backend=backend,
                endpoint=endpoint,
                container_config=container_config,
                **overrides,
            )

    @classmethod
    def as_factory(
        cls,
        environment: (
            str | HarnessPreset | PrimeHubEnvironments | PrimeHubEnvSpec | collections.abc.Mapping[str, tp.Any]
        ) = "auto",
        *,
        runtime: KiriRuntime | SandboxPool | None = None,
        backend: str | None = None,
        endpoint: str | None = None,
        container_config: ContainerConfig | None = None,
        **defaults: tp.Any,
    ) -> tp.Callable[..., AgenticEnvironment]:
        """Create a trainer-compatible ``environment_factory(**task_or_empty)`` (precedence: defaults < task < kwargs)."""
        from ._base import _ensure_environments_registered
        from .prime_hub import PrimeHubEnvironments, PrimeHubEnvSpec

        _ensure_environments_registered()
        if (hub := _resolve_prime_hub(environment)) is not None:
            return hub.as_factory(**defaults)
        if isinstance(environment, PrimeHubEnvSpec):
            return PrimeHubEnvironments(environment).as_factory(**defaults)

        base_defaults: dict[str, tp.Any] = {
            **{
                k: v
                for k, v in (
                    ("runtime", runtime),
                    ("backend", backend),
                    ("endpoint", endpoint),
                    ("container_config", container_config),
                )
                if v is not None
            },
            **defaults,
        }

        def _factory(task: collections.abc.Mapping[str, tp.Any] | None = None, **kwargs: tp.Any) -> AgenticEnvironment:
            combined_task = {**base_defaults, **(task or {}), **kwargs}
            if environment == "auto" or task or kwargs:
                return cls.from_task(combined_task, environment=None if environment == "auto" else environment)
            return cls.from_name(environment, **base_defaults)

        if isinstance(environment, str):
            env_label = environment.strip()
            if env_label == "harness" and isinstance(defaults.get("harness"), str) and defaults["harness"].strip():
                env_label = f"harness:{defaults['harness'].strip()}"
        elif isinstance(environment, collections.abc.Mapping):
            raw_label = environment.get("name") or environment.get("type")
            env_label = str(raw_label).strip() if raw_label else "auto"
        else:
            env_label = getattr(environment, "name", None) or type(environment).__name__
        _factory.environment_name = env_label  # type: ignore[attr-defined]
        return _factory


def is_unscorable(result: StepResult) -> bool:
    """Whether ``result`` carries no usable reward (``info["discard"]`` or ``info["env_error"]``)."""
    info = result.info or {}
    return bool(info.get("discard") or info.get("env_error"))


def _grade_single_turn(item: tuple[AgenticEnvironment, str]) -> StepResult | None:
    env, completion = item
    try:
        grader = getattr(env, "grade_single_turn", None)
        return grader(completion) if callable(grader) else env.step(completion)
    except Exception:
        return None


def make_environment_reward_fn(
    environment: str | HarnessPreset | collections.abc.Mapping[str, tp.Any] = "auto",
    *,
    runtime: KiriRuntime | SandboxPool | None = None,
    backend: str | None = None,
    container_config: ContainerConfig | None = None,
    max_workers: int = 16,
    **defaults: tp.Any,
) -> tp.Callable[..., list[float | None]]:
    """Build a GRPO/AsyncGRPO-compatible ``reward_funcs`` callable for environments.

    Reuses precomputed ``environment_rewards`` when provided; otherwise grades single-turn completions
    concurrently via :class:`AutoEnvironment`. Unscorable samples return ``None``, and the callable
    carries ``discard_unscorable = True``.
    """

    def _reward_fn(
        *,
        prompts: collections.abc.Sequence[tp.Any] | None = None,
        completions: collections.abc.Sequence[tp.Any] | None = None,
        environment_rewards: collections.abc.Sequence[float | None] | None = None,
        **kwargs: tp.Any,
    ) -> list[float | None]:
        if environment_rewards is not None:
            return [
                None if r is None else (val if math.isfinite(val := float(r)) else None) for r in environment_rewards
            ]
        if completions is None:
            return []

        comp_texts = [_extract_text(c) for c in completions]
        n = len(comp_texts)
        if n == 0:
            return []

        columns: dict[str, list[tp.Any]] = {}
        sources = (
            (kwargs.get("batch"), {k: v for k, v in kwargs.items() if k != "batch"})
            if isinstance(kwargs.get("batch"), collections.abc.Mapping)
            else (kwargs,)
        )
        for src in sources:
            for key, val in src.items():
                if (col := _as_column(val, n)) is not None:
                    columns[key] = col

        envs: list[AgenticEnvironment | None] = []
        for idx in range(n):
            row: dict[str, tp.Any] = {**defaults, **{key: col[idx] for key, col in columns.items()}}
            if prompts is not None and idx < len(prompts):
                row["prompt"] = _extract_text(prompts[idx])
            try:
                env = AutoEnvironment.from_task(
                    row,
                    environment=None if environment == "auto" else environment,
                    runtime=runtime,
                    backend=backend,
                    container_config=container_config,
                )
            except Exception:
                envs.append(None)
                continue
            envs.append(env)

        try:
            active_items: list[tuple[AgenticEnvironment, str]] = []
            active_indices: list[int] = []
            for idx, (env, comp) in enumerate(zip(envs, comp_texts, strict=True)):
                if env is None:
                    continue
                try:
                    reset_res = env.reset()
                except Exception:
                    continue
                if not reset_res.info.get("env_error"):
                    active_items.append((env, comp))
                    active_indices.append(idx)
            scores: list[float | None] = [None] * n
            if active_items:
                from ._base import _map_threads

                results = _map_threads(
                    _grade_single_turn,
                    active_items,
                    max_workers=max_workers,
                    prefix="edenv-grade",
                    default_on_error=None,
                )
                for idx, res in zip(active_indices, results, strict=True):
                    if res is not None and not is_unscorable(res) and math.isfinite(val := float(res.reward)):
                        scores[idx] = val
            return scores
        finally:
            for env in envs:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass

    _reward_fn.__dict__["discard_unscorable"] = True
    return _reward_fn


__all__ = (
    "AutoEnvironment",
    "is_unscorable",
    "make_environment_reward_fn",
)
