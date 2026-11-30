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

"""Plug-and-play Prime Intellect Environments Hub (``verifiers``) integration for EasyDeL.

Provides two composable abstractions so users can pass Prime Intellect Hub slugs directly into
EasyDeL trainers, :class:`~easydel.environments.AutoEnvironment`, eLarge YAML configs, or
:class:`~easydel.data.MixedShardedSource`:

- :class:`PrimeHubEnvSpec` — typed, JSON-serializable specification for one Hub environment
  (e.g. ``"primeintellect/swe-rebench-v2"``, ``"will/wordle@0.1.3"``, with optional ``weight``,
  ``split``, ``env_args``, and ``rollout_mode``).
- :class:`PrimeHubEnvironments` — dynamic, weighted :class:`~easydel.data.ShardedDataSource`
  and plug-and-play environment source that auto-loads (and optionally auto-installs) Prime
  Intellect Hub environments, guards against held-out eval benchmark contamination, mixes tasks
  across multiple Hub environments, and exposes :meth:`PrimeHubEnvironments.as_factory` and
  :meth:`PrimeHubEnvironments.as_reward_fn`.
- :class:`PrimeVerifiersEnvironment` — registered :class:`AgenticEnvironment` adapter
  (``"prime_hub"`` / ``"prime_verifiers"`` / ``"verifiers"``) supporting BOTH:
  1. **Gateway TITO Mode**: bridges ``verifiers`` ``env.rollout(client=AsyncOpenAI(...))``
     directly to EasyDeL's :class:`~easydel.environments.HarnessTITOGateway` for exact
     Token-in-Token-out (TITO) logprobs, multi-turn tool/sandbox/MCP execution, and
     continuous-batching eSurge rollouts in :class:`~easydel.trainers.AgentFlowTrainer`.
  2. **Direct Step Mode**: drives ``SingleTurnEnv`` / ``MultiTurnEnv`` / ``ToolEnv`` turn-by-turn
     through ``reset()`` / ``step()`` and ``grade_single_turn()`` for GRPO/GSPO/RLVR trainers
     without an HTTP hop.

All ``verifiers`` and ``openai`` imports are lazy so EasyDeL works cleanly without installing
those optional dependencies until a Prime Hub environment is actually loaded.
"""

from __future__ import annotations

import asyncio
import collections.abc
import contextlib
import dataclasses
import importlib
import inspect
import json
import math
import random
import re
import shutil
import subprocess
import threading
import types
import typing as tp
import urllib.error
import urllib.request

from eformer.loggings import get_logger

from easydel.data.core.protocols import ShardedDataSource, ShardInfo
from easydel.trainers._online_rl.trajectory import OnlineRLTrajectory
from easydel.trainers._shared.environment import AgenticEnvironment, ResetResult, StepResult

from ._base import register_environment
from .harnesses import HarnessTITOGateway, SubagentTrainingMode

if tp.TYPE_CHECKING:
    from .synthetic import DifficultyTracker

logger = get_logger(__name__)

PrimeRolloutMode = tp.Literal["auto", "gateway", "step"]

# Held-out evaluation benchmarks that must not silently leak into RL training splits.
DEFAULT_BLOCKED_EVAL_ENVS: frozenset[str] = frozenset(
    {
        "aime",
        "aime24",
        "aime25",
        "aime2024",
        "aime2025",
        "aime-2024",
        "aime-2025",
        "deep-swe",
        "deep-swe-1-1",
        "deepswe",
        "gameasg",
        "gamedevbench",
        "gpqa",
        "gpqa-diamond",
        "gpqa_diamond",
        "hle",
        "humanitys-last-exam",
        "humanitys_last_exam",
        "livecodebench",
        "livecodebench-v5",
        "livecodebench-v6",
        "math-500",
        "math500",
        "mmlu-pro",
        "mmlu_pro",
        "supergpqa",
        "super-gpqa",
        "swe-bench-pro",
        "swebench-pro",
        "swe-bench-verified",
        "swebench-verified",
        "terminal-bench",
        "terminal-bench-2",
        "terminal-bench-2-1",
        "terminal-bench-2.1",
        "terminal-bench-pro",
    }
)

_ENV_CACHE_LOCK = threading.Lock()
_ENV_CACHE: dict[str, tp.Any] = {}
_INSTALL_LOCKS_GUARD = threading.Lock()
_INSTALL_LOCKS: dict[str, threading.Lock] = {}

_BG_LOOP_LOCK = threading.Lock()
_BG_LOOP: asyncio.AbstractEventLoop | None = None
_BG_LOOP_THREAD: threading.Thread | None = None

_PRIME_SHORTHAND_PREFIXES = ("prime_hub:", "prime-hub:", "prime:", "verifiers:")


def _run_async(coro: collections.abc.Coroutine[tp.Any, tp.Any, tp.Any], timeout: float | None = None) -> tp.Any:
    """Execute ``coro`` safely on a shared background asyncio event loop thread.

    Avoids nested-event-loop failures when ``AgentFlowTrainer`` or callers invoke synchronous
    ``reset()`` / ``step()`` methods from inside an active asyncio loop or concurrent worker threads.
    """
    global _BG_LOOP, _BG_LOOP_THREAD
    with _BG_LOOP_LOCK:
        if _BG_LOOP is None or _BG_LOOP.is_closed() or _BG_LOOP_THREAD is None or not _BG_LOOP_THREAD.is_alive():
            loop = asyncio.new_event_loop()

            def _loop_runner() -> None:
                asyncio.set_event_loop(loop)
                loop.run_forever()

            thread = threading.Thread(target=_loop_runner, name="ed-prime-hub-async", daemon=True)
            thread.start()
            _BG_LOOP = loop
            _BG_LOOP_THREAD = thread
        active_loop = _BG_LOOP
    fut = asyncio.run_coroutine_threadsafe(coro, active_loop)
    return fut.result(timeout=timeout)


def _canonical_json(obj: tp.Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, default=str)
    except Exception:
        return repr(obj)


def _normalize_slug_and_version(raw: str, explicit_version: str | None = None) -> tuple[str, str | None]:
    cleaned = str(raw).strip()
    if not cleaned:
        raise ValueError("Prime Hub environment name must be a non-empty string.")
    version = str(explicit_version).strip() if explicit_version is not None and str(explicit_version).strip() else None
    if "@" in cleaned:
        base, ver = cleaned.rsplit("@", 1)
        cleaned = base.strip()
        if version is None and ver.strip():
            version = ver.strip()
    if not cleaned:
        raise ValueError(f"Invalid Prime Hub environment slug {raw!r}.")
    return cleaned, version


def _slug_basename(slug: str) -> str:
    base = slug.rsplit("/", 1)[-1].strip().lower()
    return re.sub(r"[\s_]+", "-", base)


def check_eval_contamination(
    slug: str,
    *,
    split: str = "train",
    block_eval_benchmarks: bool = True,
    blocked_names: collections.abc.Collection[str] = DEFAULT_BLOCKED_EVAL_ENVS,
) -> None:
    """Raise ``ValueError`` when a held-out evaluation benchmark slug is requested for ``split='train'``."""
    if not block_eval_benchmarks or str(split).strip().lower() != "train":
        return
    norm_full = slug.strip().lower().replace("_", "-")
    norm_base = _slug_basename(slug)
    blocked_norm = {str(item).strip().lower().replace("_", "-") for item in blocked_names}
    if norm_full in blocked_norm or norm_base in blocked_norm:
        raise ValueError(
            f"Refusing to load held-out evaluation benchmark {slug!r} with split='train' "
            "(block_eval_benchmarks=True). Use split='eval' for evaluation, or pass "
            "`block_eval_benchmarks=False` explicitly if you intentionally want to train on this environment."
        )


def _import_verifiers() -> tp.Any:
    try:
        return importlib.import_module("verifiers")
    except ImportError as exc:
        raise ImportError(
            "Prime Intellect Environments Hub support requires the optional `verifiers` package. "
            "Install it with `uv pip install verifiers` (and optionally `uv tool install prime` "
            "for automatic Hub slug installation)."
        ) from exc


def _get_install_lock(slug: str) -> threading.Lock:
    with _INSTALL_LOCKS_GUARD:
        lock = _INSTALL_LOCKS.get(slug)
        if lock is None:
            lock = threading.Lock()
            _INSTALL_LOCKS[slug] = lock
        return lock


def install_prime_environment(
    slug: str,
    *,
    version: str | None = None,
    timeout: float = 300.0,
) -> None:
    """Install a Prime Intellect Environments Hub package via ``prime env install`` or ``vf-install``.

    Thread-safe per slug so concurrent rollout workers never race installation.
    """
    norm_slug, norm_ver = _normalize_slug_and_version(slug, version)
    install_target = f"{norm_slug}@{norm_ver}" if norm_ver else norm_slug
    lock = _get_install_lock(install_target)
    with lock:
        prime_bin = shutil.which("prime")
        vf_install_bin = shutil.which("vf-install")
        if prime_bin:
            cmd = [prime_bin, "env", "install", install_target]
        elif vf_install_bin:
            cmd = [vf_install_bin, install_target]
        else:
            raise RuntimeError(
                f"Prime Hub environment {install_target!r} is not installed locally and neither "
                "`prime` nor `vf-install` CLI was found on PATH. Install the Prime CLI with "
                "`uv tool install prime` and run `prime env install "
                f"{install_target}`, or install the environment package manually."
            )
        logger.info("Auto-installing Prime Intellect Hub environment %s via %s", install_target, " ".join(cmd))
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout),
            check=False,
        )
        if proc.returncode != 0:
            stderr_tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
            raise RuntimeError(
                f"Failed to install Prime Hub environment {install_target!r} (rc={proc.returncode}): {stderr_tail}"
            )
        importlib.invalidate_caches()


def clear_prime_environment_cache() -> None:
    """Clear the process-local cache of loaded Prime Intellect ``verifiers`` environment instances."""
    with _ENV_CACHE_LOCK:
        _ENV_CACHE.clear()


def _is_missing_env_error(exc: Exception) -> bool:
    if isinstance(exc, (ImportError, ModuleNotFoundError, FileNotFoundError)):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "no module named",
            "not installed",
            "not found",
            "could not find environment",
            "failed to import",
            "prime env install",
            "vf-install",
        )
    )


def _call_verifiers_v1_load_environment(
    slug: str,
    env_args: collections.abc.Mapping[str, tp.Any],
) -> tp.Any:
    """Load an environment through ``verifiers.v1`` (``verifiers>=0.4``) ``resolve_env_config`` + ``load_environment``."""
    loaders = importlib.import_module("verifiers.v1.utils.loaders")
    resolve_cfg = loaders.resolve_env_config
    load_v1 = loaders.load_environment

    raw_args = dict(env_args)
    env_top_keys = {
        "id",
        "taskset",
        "agent",
        "solver",
        "judge",
        "retries",
        "timeout",
        "interception",
        "max_concurrent_agents",
        "runtime",
        "harness",
    }
    if "taskset" in raw_args and isinstance(raw_args["taskset"], collections.abc.Mapping):
        cfg_dict = dict(raw_args)
        ts_dict = dict(raw_args["taskset"])
        ts_dict.setdefault("id", slug)
        cfg_dict["taskset"] = ts_dict
    else:
        env_overrides = {k: v for k, v in raw_args.items() if k in env_top_keys}
        ts_kwargs = {k: v for k, v in raw_args.items() if k not in env_top_keys}
        runtime_override = env_overrides.pop("runtime", None)
        harness_override = env_overrides.pop("harness", None)
        cfg_dict = {**env_overrides, "taskset": {"id": slug, **ts_kwargs}}
        if runtime_override is not None or harness_override is not None:
            agent_cfg = dict(cfg_dict.get("agent") or {})
            if runtime_override is not None:
                agent_cfg["runtime"] = (
                    {"type": runtime_override} if isinstance(runtime_override, str) else runtime_override
                )
            if harness_override is not None:
                agent_cfg["harness"] = (
                    {"id": harness_override} if isinstance(harness_override, str) else harness_override
                )
            cfg_dict["agent"] = agent_cfg

    env_cfg = resolve_cfg(cfg_dict)
    return load_v1(env_cfg)


def _call_verifiers_load_environment(
    vf_mod: tp.Any, slug: str, env_args: collections.abc.Mapping[str, tp.Any]
) -> tp.Any:
    load_fn = getattr(vf_mod, "load_environment", None)
    if not callable(load_fn):
        # verifiers >= 0.4 places the stack under verifiers.v1 (Taskset + Harness + Env).
        try:
            importlib.import_module("verifiers.v1.utils.loaders")
        except ImportError as exc:
            raise AttributeError(
                "Installed `verifiers` module exposes neither `verifiers.load_environment` (v0) "
                "nor `verifiers.v1.utils.loaders.load_environment` (v1)."
            ) from exc
        return _call_verifiers_v1_load_environment(slug, env_args)

    candidates: list[str] = [slug]
    if "/" in slug:
        tail = slug.rsplit("/", 1)[-1]
        if tail and tail not in candidates:
            candidates.append(tail)
        underscored = tail.replace("-", "_")
        if underscored and underscored not in candidates:
            candidates.append(underscored)
    elif "-" in slug:
        underscored = slug.replace("-", "_")
        if underscored not in candidates:
            candidates.append(underscored)

    last_exc: Exception | None = None
    for idx, candidate in enumerate(candidates):
        try:
            return load_fn(candidate, **dict(env_args))
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(candidates) and _is_missing_env_error(exc):
                continue
            raise
    assert last_exc is not None
    raise last_exc


def load_prime_environment(
    slug: str,
    *,
    env_args: collections.abc.Mapping[str, tp.Any] | None = None,
    version: str | None = None,
    auto_install: bool = True,
    install_timeout: float = 300.0,
    use_cache: bool = True,
    env_loader: tp.Callable[..., tp.Any] | None = None,
) -> tp.Any:
    """Load (and optionally auto-install) a Prime Intellect ``verifiers`` environment by Hub slug.

    Args:
        slug: Prime Hub slug such as ``"primeintellect/swe-rebench-v2"`` or ``"will/wordle@0.1.3"``.
        env_args: Keyword arguments forwarded to ``verifiers.load_environment``.
        version: Optional version pin (overrides any ``@version`` suffix in ``slug``).
        auto_install: When ``True``, invokes ``prime env install <slug[@version]>`` automatically if
            the environment package is not yet installed locally.
        install_timeout: Timeout in seconds for automatic installation.
        use_cache: Cache instantiated ``verifiers`` environments keyed by ``(slug, version, env_args)``.
        env_loader: Optional custom loader ``(slug, **env_args) -> vf_env`` (useful for custom
            registries or deterministic offline tests).

    Returns:
        The instantiated ``verifiers`` environment object.
    """
    norm_slug, norm_ver = _normalize_slug_and_version(slug, version)
    norm_args = dict(env_args) if env_args else {}
    cache_key = f"{norm_slug}@{norm_ver or ''}:{_canonical_json(norm_args)}"

    if env_loader is not None:
        return env_loader(norm_slug, **norm_args)

    if use_cache:
        with _ENV_CACHE_LOCK:
            cached = _ENV_CACHE.get(cache_key)
            if cached is not None:
                return cached

    vf_mod = _import_verifiers()
    try:
        vf_env = _call_verifiers_load_environment(vf_mod, norm_slug, norm_args)
    except Exception as exc:
        if auto_install and _is_missing_env_error(exc):
            install_prime_environment(norm_slug, version=norm_ver, timeout=install_timeout)
            vf_env = _call_verifiers_load_environment(vf_mod, norm_slug, norm_args)
        else:
            raise

    if use_cache:
        with _ENV_CACHE_LOCK:
            _ENV_CACHE[cache_key] = vf_env
    return vf_env


@dataclasses.dataclass(frozen=True)
class PrimeHubEnvSpec:
    """Typed, JSON-serializable specification for one Prime Intellect Environments Hub entry.

    Examples:
        >>> PrimeHubEnvSpec.from_any("primeintellect/swe-rebench-v2")
        >>> PrimeHubEnvSpec.from_any(("will/wordle@0.1.3", 0.25))
        >>> PrimeHubEnvSpec.from_any({"name": "primeintellect/terminal-lego-15k", "weight": 0.5})
    """

    name: str
    weight: float = 1.0
    split: str = "train"
    env_args: dict[str, tp.Any] = dataclasses.field(default_factory=dict)
    max_examples: int | None = None
    max_turns: int | None = None
    version: str | None = None
    rollout_mode: PrimeRolloutMode = "auto"
    sampling_args: dict[str, tp.Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_name, norm_ver = _normalize_slug_and_version(self.name, self.version)
        object.__setattr__(self, "name", norm_name)
        object.__setattr__(self, "version", norm_ver)

        weight_f = float(self.weight)
        if not math.isfinite(weight_f) or weight_f <= 0.0:
            raise ValueError(f"`weight` must be a finite positive float; got {self.weight!r}.")
        object.__setattr__(self, "weight", weight_f)

        norm_split = str(self.split).strip().lower()
        if norm_split not in {"train", "eval", "test", "validation"}:
            raise ValueError(f"`split` must be 'train', 'eval', 'test', or 'validation'; got {self.split!r}.")
        object.__setattr__(self, "split", norm_split)

        if self.max_examples is not None and int(self.max_examples) <= 0:
            raise ValueError(f"`max_examples` must be positive when set; got {self.max_examples!r}.")
        if self.max_turns is not None and int(self.max_turns) <= 0:
            raise ValueError(f"`max_turns` must be positive when set; got {self.max_turns!r}.")

        mode = str(self.rollout_mode).strip().lower()
        if mode not in {"auto", "gateway", "step"}:
            raise ValueError(f"`rollout_mode` must be 'auto', 'gateway', or 'step'; got {self.rollout_mode!r}.")
        object.__setattr__(self, "rollout_mode", mode)
        object.__setattr__(self, "env_args", dict(self.env_args) if self.env_args else {})
        object.__setattr__(self, "sampling_args", dict(self.sampling_args) if self.sampling_args else {})

    @property
    def full_name(self) -> str:
        """Slug including ``@version`` when pinned."""
        return f"{self.name}@{self.version}" if self.version else self.name

    def to_dict(self) -> dict[str, tp.Any]:
        """Serialize into a plain JSON/YAML-compatible dictionary."""
        out: dict[str, tp.Any] = {
            "name": self.name,
            "weight": float(self.weight),
            "split": self.split,
            "rollout_mode": self.rollout_mode,
        }
        if self.version is not None:
            out["version"] = self.version
        if self.env_args:
            out["env_args"] = dict(self.env_args)
        if self.max_examples is not None:
            out["max_examples"] = int(self.max_examples)
        if self.max_turns is not None:
            out["max_turns"] = int(self.max_turns)
        if self.sampling_args:
            out["sampling_args"] = dict(self.sampling_args)
        return out

    @classmethod
    def from_any(
        cls,
        raw: PrimeHubEnvSpec | str | tuple[str, float] | collections.abc.Mapping[str, tp.Any],
        *,
        default_split: str = "train",
        default_rollout_mode: PrimeRolloutMode = "auto",
        default_max_turns: int | None = None,
    ) -> PrimeHubEnvSpec:
        """Coerce a slug string, ``(slug, weight)`` pair, mapping, or spec into :class:`PrimeHubEnvSpec`."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            return cls(
                name=raw,
                split=default_split,
                rollout_mode=default_rollout_mode,
                max_turns=default_max_turns,
            )
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str):
            return cls(
                name=raw[0],
                weight=float(raw[1]),
                split=default_split,
                rollout_mode=default_rollout_mode,
                max_turns=default_max_turns,
            )
        if isinstance(raw, collections.abc.Mapping):
            slug = raw.get("name") or raw.get("env_id") or raw.get("slug") or raw.get("id")
            if not isinstance(slug, str) or not slug.strip():
                raise ValueError(f"PrimeHubEnvSpec mapping must provide a non-empty 'name' or 'env_id'; got {raw!r}.")
            return cls(
                name=slug,
                weight=float(raw.get("weight", 1.0)),
                split=str(raw.get("split", default_split)),
                env_args=dict(raw.get("env_args") or raw.get("args") or {}),
                max_examples=int(raw["max_examples"]) if raw.get("max_examples") is not None else None,
                max_turns=int(raw["max_turns"]) if raw.get("max_turns") is not None else default_max_turns,
                version=raw.get("version"),
                rollout_mode=tp.cast(PrimeRolloutMode, raw.get("rollout_mode", default_rollout_mode)),
                sampling_args=dict(raw.get("sampling_args") or {}),
            )
        raise TypeError(
            f"Unsupported Prime Hub environment spec {type(raw).__name__}; expected str, (str, weight), "
            "Mapping, or PrimeHubEnvSpec."
        )


def parse_prime_hub_shorthand(spec: str) -> list[PrimeHubEnvSpec] | None:
    """Parse ``'prime_hub:owner/env1,owner/env2@0.1.0'`` into a list of :class:`PrimeHubEnvSpec`.

    Returns ``None`` if ``spec`` is not a Prime Hub shorthand string.
    """
    stripped = str(spec).strip()
    lower = stripped.lower()
    for prefix in _PRIME_SHORTHAND_PREFIXES:
        if lower.startswith(prefix):
            body = stripped[len(prefix) :].strip()
            if not body:
                raise ValueError(f"Empty Prime Hub shorthand specification {spec!r}.")
            parts = [part.strip() for part in body.split(",") if part.strip()]
            return [PrimeHubEnvSpec.from_any(part) for part in parts]
    return None


def is_prime_hub_spec(spec: tp.Any) -> bool:
    """Return ``True`` if ``spec`` denotes a Prime Intellect Environments Hub source or config."""
    if isinstance(spec, (PrimeHubEnvironments, PrimeHubEnvSpec)):
        return True
    if isinstance(spec, str):
        low = spec.strip().lower()
        return low in {"prime_hub", "prime_verifiers", "verifiers"} or any(
            low.startswith(prefix) for prefix in _PRIME_SHORTHAND_PREFIXES
        )
    if isinstance(spec, collections.abc.Mapping):
        kind = str(spec.get("type") or spec.get("name") or spec.get("environment") or "").strip().lower()
        if kind in {"prime_hub", "prime_verifiers", "verifiers"}:
            return True
        if "prime_hub_envs" in spec or ("envs" in spec and kind in {"", "prime_hub", "prime_verifiers", "verifiers"}):
            return True
    return False


# ---------------------------------------------------------------------------
# Lightweight stdlib AsyncOpenAI fallback client for HarnessTITOGateway
# ---------------------------------------------------------------------------


def _ns_from_json(value: tp.Any) -> tp.Any:
    """Convert nested JSON dicts/lists into attribute-accessible objects matching OpenAI SDK shapes."""
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: _ns_from_json(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_ns_from_json(item) for item in value]
    return value


class _GatewayAsyncOpenAIClient:
    """Minimal async OpenAI-compatible client speaking directly to :class:`HarnessTITOGateway`.

    Used automatically as a zero-dependency fallback when the optional ``openai`` SDK is not
    installed; supports ``await client.chat.completions.create(...)`` and ``async with client``.
    """

    def __init__(self, *, base_url: str, api_key: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.chat = types.SimpleNamespace(completions=self)

    def _post_chat_sync(self, payload: dict[str, tp.Any]) -> tp.Any:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        return _ns_from_json(json.loads(raw))

    async def create(self, **kwargs: tp.Any) -> tp.Any:
        payload = {k: v for k, v in kwargs.items() if v is not None}
        payload["stream"] = False
        return await asyncio.to_thread(self._post_chat_sync, payload)

    async def close(self) -> None:
        return None

    async def __aenter__(self) -> _GatewayAsyncOpenAIClient:
        return self

    async def __aexit__(self, *_exc: tp.Any) -> None:
        await self.close()


def _build_gateway_async_client(base_url: str, api_key: str, timeout: float = 300.0) -> tp.Any:
    try:
        openai_mod = importlib.import_module("openai")
        async_cls = getattr(openai_mod, "AsyncOpenAI", None)
        if async_cls is not None:
            return async_cls(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    except Exception:
        pass
    return _GatewayAsyncOpenAIClient(base_url=base_url, api_key=api_key, timeout=timeout)


# ---------------------------------------------------------------------------
# Helpers for normalizing verifiers datasets, messages, rollouts, and rubrics
# ---------------------------------------------------------------------------


def _extract_vf_dataset(
    vf_env: tp.Any, split: str = "train", max_examples: int | None = None
) -> list[dict[str, tp.Any]]:
    """Extract normalized task dictionaries from a ``verifiers`` environment (v0 or v1)."""
    want_eval = str(split).strip().lower() in {"eval", "test", "validation"}
    raw_ds: tp.Any = None

    getter_names = ("get_eval_dataset", "get_dataset") if want_eval else ("get_dataset", "get_eval_dataset")
    for getter_name in getter_names:
        getter = getattr(vf_env, getter_name, None)
        if callable(getter):
            try:
                sig = inspect.signature(getter)
                kwargs: dict[str, tp.Any] = {}
                if max_examples is not None:
                    if "n" in sig.parameters:
                        kwargs["n"] = int(max_examples)
                    elif "num_examples" in sig.parameters:
                        kwargs["num_examples"] = int(max_examples)
                raw_ds = getter(**kwargs)
            except TypeError:
                raw_ds = getter()
            if raw_ds is not None:
                break

    if raw_ds is None:
        attr_names = ("eval_dataset", "dataset", "taskset") if want_eval else ("dataset", "taskset", "eval_dataset")
        for attr in attr_names:
            candidate = getattr(vf_env, attr, None)
            if candidate is not None:
                raw_ds = candidate
                break

    if raw_ds is None:
        raise ValueError(
            f"Loaded verifiers environment {type(vf_env).__name__} exposes no dataset "
            "(expected get_dataset(), get_eval_dataset(), dataset, eval_dataset, or taskset)."
        )

    rows: list[dict[str, tp.Any]] = []
    for idx, item in enumerate(raw_ds):
        if max_examples is not None and idx >= int(max_examples):
            break
        if isinstance(item, collections.abc.Mapping):
            rows.append(dict(item))
        elif hasattr(item, "data") and hasattr(item.data, "model_dump") and callable(item.data.model_dump):
            # verifiers.v1.Task carries a Pydantic TaskData at `.data` plus `.key` / `.hash`.
            dumped = dict(item.data.model_dump())
            if getattr(item, "key", None) and "task_id" not in dumped:
                dumped["task_id"] = str(item.key)
            dumped["_vf_v1_task"] = item
            rows.append(dumped)
        elif dataclasses.is_dataclass(item):
            rows.append(dataclasses.asdict(item))
        elif hasattr(item, "model_dump") and callable(item.model_dump):
            rows.append(dict(item.model_dump()))
        else:
            rows.append({"prompt": str(item)})
    return rows


def _normalize_prompt_messages(prompt: tp.Any, system_prompt: str | None = None) -> list[dict[str, tp.Any]]:
    messages: list[dict[str, tp.Any]] = []
    if (
        isinstance(prompt, list)
        and prompt
        and all(isinstance(m, collections.abc.Mapping) and "role" in m for m in prompt)
    ):
        messages = [dict(m) for m in prompt]
    else:
        messages = [{"role": "user", "content": str(prompt or "")}]
    if system_prompt and not any(str(m.get("role", "")) == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": str(system_prompt)})
    return messages


def _format_env_response_messages(resp: tp.Any) -> tuple[list[dict[str, tp.Any]], str]:
    """Normalize ``MultiTurnEnv.env_response`` return payload into ``(messages, observation_text)``."""
    if resp is None:
        return [], ""
    if isinstance(resp, str):
        msg = {"role": "user", "content": resp}
        return [msg], resp
    if isinstance(resp, collections.abc.Mapping):
        msg = dict(resp)
        msg.setdefault("role", "user")
        content = str(msg.get("content", ""))
        return [msg], content
    if isinstance(resp, (list, tuple)):
        msgs: list[dict[str, tp.Any]] = []
        texts: list[str] = []
        for item in resp:
            if isinstance(item, collections.abc.Mapping):
                m = dict(item)
                m.setdefault("role", "user")
                msgs.append(m)
                c = str(m.get("content", "")).strip()
                if c:
                    texts.append(c)
            elif item is not None:
                s = str(item)
                msgs.append({"role": "user", "content": s})
                if s.strip():
                    texts.append(s)
        return msgs, "\n".join(texts)
    s = str(resp)
    return [{"role": "user", "content": s}], s


def _extract_reward_and_metrics(
    score_obj: tp.Any, state: collections.abc.Mapping[str, tp.Any] | None = None
) -> tuple[float, dict[str, tp.Any]]:
    """Extract a finite scalar reward and optional metric dict from a ``verifiers`` rubric or state."""
    metrics: dict[str, tp.Any] = {}
    reward_val: tp.Any = None

    if isinstance(score_obj, (int, float)) and not isinstance(score_obj, bool):
        reward_val = float(score_obj)
    elif isinstance(score_obj, collections.abc.Mapping):
        if "reward" in score_obj and score_obj["reward"] is not None:
            reward_val = score_obj["reward"]
        elif "score" in score_obj and score_obj["score"] is not None:
            reward_val = score_obj["score"]
        if isinstance(score_obj.get("metrics"), collections.abc.Mapping):
            metrics.update(score_obj["metrics"])
    elif score_obj is not None:
        for attr in ("reward", "score"):
            if hasattr(score_obj, attr) and getattr(score_obj, attr) is not None:
                reward_val = getattr(score_obj, attr)
                break
        if hasattr(score_obj, "metrics") and isinstance(score_obj.metrics, collections.abc.Mapping):
            metrics.update(score_obj.metrics)

    if reward_val is None and isinstance(state, collections.abc.Mapping):
        if state.get("reward") is not None:
            reward_val = state["reward"]
        if isinstance(state.get("metrics"), collections.abc.Mapping):
            metrics.update(state["metrics"])

    if reward_val is None:
        return 0.0, metrics
    val = float(reward_val)
    if not math.isfinite(val):
        return 0.0, metrics
    return val, metrics


async def _maybe_await(result: tp.Any) -> tp.Any:
    if inspect.isawaitable(result):
        return await result
    return result


async def _score_with_verifiers_rubric(
    vf_env: tp.Any,
    *,
    prompt: tp.Any,
    completion: list[dict[str, tp.Any]],
    answer: tp.Any,
    state: dict[str, tp.Any],
    task: str,
    info: dict[str, tp.Any],
) -> tuple[float, dict[str, tp.Any]]:
    """Score a completed trajectory using ``vf_env.rubric`` across ``verifiers`` v0 and v1 signatures."""
    rubric = getattr(vf_env, "rubric", None)
    if rubric is None:
        return _extract_reward_and_metrics(None, state)

    score_fn = getattr(rubric, "score_rollout", None) or getattr(rubric, "score", None)
    if not callable(score_fn):
        return _extract_reward_and_metrics(None, state)

    state.setdefault("prompt", prompt)
    state.setdefault("completion", completion)
    state.setdefault("answer", answer)
    state.setdefault("task", task)
    state.setdefault("info", info)

    sig = inspect.signature(score_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    all_candidates = {
        "prompt": prompt,
        "completion": completion,
        "answer": answer,
        "state": state,
        "task": task,
        "info": info,
    }
    if len(params) == 1 and "state" in params:
        raw = await _maybe_await(score_fn(state))
    else:
        call_kw = dict(all_candidates) if has_var_kw else {k: v for k, v in all_candidates.items() if k in params}
        raw = await _maybe_await(score_fn(**call_kw))
    return _extract_reward_and_metrics(raw, state)


_V1_SERVING_STATE: dict[int, dict[str, tp.Any]] = {}


@contextlib.asynccontextmanager
async def _shared_v1_serving(vf_env: tp.Any):
    """Refcounted async context around ``verifiers.v1.Env.serving()`` safe for concurrent episodes."""
    key = id(vf_env)
    entry = _V1_SERVING_STATE.get(key)
    if entry is None:
        entry = {"lock": asyncio.Lock(), "count": 0, "cm": None}
        _V1_SERVING_STATE[key] = entry
    async with entry["lock"]:
        if entry["count"] == 0:
            cm = vf_env.serving()
            await cm.__aenter__()
            entry["cm"] = cm
        entry["count"] += 1
    try:
        yield
    finally:
        async with entry["lock"]:
            entry["count"] -= 1
            if entry["count"] <= 0:
                cm = entry["cm"]
                entry["cm"] = None
                _V1_SERVING_STATE.pop(key, None)
                if cm is not None:
                    await cm.__aexit__(None, None, None)


async def _run_verifiers_v1_episode_via_gateway(
    vf_env: tp.Any,
    *,
    vf_task: tp.Any,
    base_url: str,
    api_key: str,
    model_name: str,
    sampling_args: dict[str, tp.Any],
) -> tuple[float, dict[str, tp.Any], str | None]:
    """Run a ``verifiers.v1.Env`` episode against :class:`HarnessTITOGateway` via ``EvalClientConfig``."""
    v1_clients = importlib.import_module("verifiers.v1.clients")
    v1_client_cfg = importlib.import_module("verifiers.v1.configs.client")
    v1_sampling = importlib.import_module("verifiers.v1.configs.sampling")

    client_cfg = v1_client_cfg.EvalClientConfig(
        base_url=base_url,
        api_key_var="EASYDEL_PRIME_GATEWAY_UNUSED_ENV",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    sampling_obj = v1_sampling.Sampling(**sampling_args) if sampling_args else v1_sampling.Sampling()
    ctx = v1_clients.ModelContext(model=model_name, client=client_cfg, sampling=sampling_obj)

    try:
        async with _shared_v1_serving(vf_env):
            episode = await vf_env.run_episode(vf_task, ctx)
    except Exception as exc:
        return 0.0, {"prime_error": f"{type(exc).__name__}: {exc}"}, f"{type(exc).__name__}: {exc}"

    ep_errors = list(getattr(episode, "errors", ()) or ())
    if not bool(getattr(episode, "ok", True)) and ep_errors:
        last_err = ep_errors[-1]
        err_msg = f"{getattr(last_err, 'type', 'Error')}: {getattr(last_err, 'message', last_err)}"
        return 0.0, {"prime_error": err_msg}, err_msg

    traces = list(getattr(episode, "traces", ()) or ())
    if not traces:
        return 0.0, {"prime_error": "verifiers.v1 episode produced no traces"}, "verifiers.v1 episode produced no traces"

    trainable = [t for t in traces if getattr(t, "trainable", True)]
    target_trace = trainable[-1] if trainable else traces[-1]
    reward = float(getattr(target_trace, "reward", 0.0) or 0.0)
    if not math.isfinite(reward):
        reward = 0.0
    raw_metrics = getattr(target_trace, "metrics", None)
    metrics = (
        {str(k): getattr(v, "value", v) for k, v in raw_metrics.items()}
        if isinstance(raw_metrics, collections.abc.Mapping)
        else {}
    )
    return (
        reward,
        {
            "prime_metrics": metrics,
            "truncated": bool(getattr(episode, "is_timeout", False) or getattr(target_trace, "is_timeout", False)),
        },
        None,
    )


async def _run_verifiers_rollout_via_gateway(
    vf_env: tp.Any,
    *,
    client: tp.Any,
    model_name: str,
    prompt: tp.Any,
    answer: tp.Any,
    info: dict[str, tp.Any],
    task_name: str,
    sampling_args: dict[str, tp.Any],
) -> tuple[float, dict[str, tp.Any], str | None]:
    """Invoke ``vf_env.rollout(...)`` (v0 or v1) through ``client`` and return ``(reward, info_dict, infra_err)``."""
    rollout_fn = getattr(vf_env, "rollout", None)
    if not callable(rollout_fn):
        return 0.0, {}, f"verifiers environment {type(vf_env).__name__} has no callable rollout()."

    rollout_input = {
        "prompt": prompt,
        "answer": answer,
        "info": dict(info),
        "task": task_name,
    }
    sig = inspect.signature(rollout_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, tp.Any] = {}
    if "input" in params:
        kwargs["input"] = rollout_input
    else:
        for k, v in (("prompt", prompt), ("answer", answer), ("info", dict(info)), ("task", task_name)):
            if k in params or has_var_kw:
                kwargs[k] = v

    for k, v in (("client", client), ("model", model_name), ("sampling_args", dict(sampling_args))):
        if k in params or has_var_kw:
            kwargs[k] = v

    if "state" in params:
        kwargs["state"] = dict(rollout_input)

    try:
        raw_out = await _maybe_await(rollout_fn(**kwargs))
    except Exception as exc:
        return 0.0, {"prime_error": f"{type(exc).__name__}: {exc}"}, f"{type(exc).__name__}: {exc}"

    # Normalize v0 `(completion, state)` tuple vs v1 `State` mapping/object.
    completion: list[dict[str, tp.Any]] = []
    state_dict: dict[str, tp.Any] = {}
    if isinstance(raw_out, tuple) and len(raw_out) == 2:
        raw_comp, raw_state = raw_out
        if isinstance(raw_comp, list):
            completion = [
                dict(m) if isinstance(m, collections.abc.Mapping) else {"role": "assistant", "content": str(m)}
                for m in raw_comp
            ]
        elif isinstance(raw_comp, str):
            completion = [{"role": "assistant", "content": raw_comp}]
        if isinstance(raw_state, collections.abc.Mapping):
            state_dict = dict(raw_state)
    elif isinstance(raw_out, collections.abc.Mapping):
        state_dict = dict(raw_out)
        raw_comp = state_dict.get("completion")
        if isinstance(raw_comp, list):
            completion = [
                dict(m) if isinstance(m, collections.abc.Mapping) else {"role": "assistant", "content": str(m)}
                for m in raw_comp
            ]
        elif isinstance(raw_comp, str):
            completion = [{"role": "assistant", "content": raw_comp}]
    elif raw_out is not None:
        for attr in ("reward", "metrics", "completion", "error", "is_truncated"):
            if hasattr(raw_out, attr):
                state_dict[attr] = getattr(raw_out, attr)
        raw_comp = state_dict.get("completion")
        if isinstance(raw_comp, list):
            completion = [
                dict(m) if isinstance(m, collections.abc.Mapping) else {"role": "assistant", "content": str(m)}
                for m in raw_comp
            ]

    if state_dict.get("error"):
        err_val = state_dict["error"]
        return 0.0, {"prime_error": str(err_val)}, str(err_val)

    if state_dict.get("reward") is not None:
        reward, metrics = _extract_reward_and_metrics(state_dict, state_dict)
    else:
        reward, metrics = await _score_with_verifiers_rubric(
            vf_env,
            prompt=prompt,
            completion=completion,
            answer=answer,
            state=state_dict,
            task=task_name,
            info=info,
        )
    return (
        reward,
        {
            "prime_metrics": metrics,
            "truncated": bool(state_dict.get("is_truncated", False)),
        },
        None,
    )


# ---------------------------------------------------------------------------
# Registered AgenticEnvironment wrapping any Prime Intellect verifiers env
# ---------------------------------------------------------------------------


@register_environment(["prime_hub", "prime_verifiers", "verifiers"])
class PrimeVerifiersEnvironment(AgenticEnvironment):
    """EasyDeL :class:`AgenticEnvironment` adapter for any Prime Intellect ``verifiers`` environment.

    Supports two execution paths transparently:

    1. **Gateway TITO Mode** (when ``gateway`` is attached by :class:`AgentFlowTrainer` and
       ``rollout_mode`` is ``"auto"`` or ``"gateway"``): runs ``vf_env.rollout(client=...)``
       against EasyDeL's :class:`HarnessTITOGateway`, capturing exact Token-in-Token-out token IDs,
       action masks, and behavior logprobs for any ``SingleTurnEnv``, ``MultiTurnEnv``, ``ToolEnv``,
       ``StatefulToolEnv``, ``SandboxEnv``, or ``CliAgentEnv``.
    2. **Direct Step Mode** (when ``gateway`` is ``None`` or ``rollout_mode == "step"``): drives
       ``reset()`` / ``step(action)`` directly via ``vf_env.env_response(...)`` and
       ``vf_env.rubric.score_rollout(...)`` (plus :meth:`grade_single_turn` for GRPO/RLVR reward
       functions).
    """

    def __init__(
        self,
        prime_env: str | PrimeHubEnvSpec | None = None,
        *,
        prompt: tp.Any = "",
        answer: tp.Any = "",
        info: collections.abc.Mapping[str, tp.Any] | None = None,
        task: str | None = None,
        prime_env_args: collections.abc.Mapping[str, tp.Any] | None = None,
        prime_env_version: str | None = None,
        prime_rollout_mode: PrimeRolloutMode = "auto",
        rollout_mode: PrimeRolloutMode | None = None,
        sampling_args: collections.abc.Mapping[str, tp.Any] | None = None,
        max_turns: int | None = None,
        auto_install: bool = True,
        install_timeout: float = 300.0,
        block_eval_benchmarks: bool = True,
        split: str = "train",
        gateway: HarnessTITOGateway | None = None,
        subagent_mode: SubagentTrainingMode = "root_only",
        rollout_timeout: float = 600.0,
        vf_env: tp.Any = None,
        vf_v1_task: tp.Any = None,
        _vf_v1_task: tp.Any = None,
        env_loader: tp.Callable[..., tp.Any] | None = None,
        **_extra: tp.Any,
    ):
        if isinstance(prime_env, PrimeHubEnvSpec):
            spec = prime_env
            self._slug = spec.name
            self._version = prime_env_version or spec.version
            self._env_args = dict(prime_env_args or spec.env_args)
            self._rollout_mode: PrimeRolloutMode = rollout_mode or spec.rollout_mode
            self._sampling_args = dict(sampling_args or spec.sampling_args)
            self._max_turns = max_turns if max_turns is not None else spec.max_turns
            self._split = spec.split
        else:
            raw_slug = prime_env or (task if isinstance(task, str) and "/" in task else "")
            if vf_env is None and not raw_slug:
                raise ValueError(
                    "PrimeVerifiersEnvironment requires `prime_env` (Hub slug) or an instantiated `vf_env`."
                )
            if raw_slug:
                self._slug, parsed_ver = _normalize_slug_and_version(str(raw_slug), prime_env_version)
                self._version = parsed_ver
            else:
                self._slug = str(getattr(vf_env, "env_id", None) or type(vf_env).__name__)
                self._version = prime_env_version
            self._env_args = dict(prime_env_args or {})
            self._rollout_mode = rollout_mode or prime_rollout_mode
            self._sampling_args = dict(sampling_args or {})
            self._max_turns = int(max_turns) if max_turns is not None else None
            self._split = str(split)

        if vf_env is None:
            check_eval_contamination(
                self._slug,
                split=self._split,
                block_eval_benchmarks=block_eval_benchmarks,
            )

        self._prompt = prompt
        self._answer = answer
        self._info = dict(info) if isinstance(info, collections.abc.Mapping) else {}
        self._task_name = str(task or self._slug)
        self._auto_install = bool(auto_install)
        self._install_timeout = float(install_timeout)
        self._gateway = gateway
        self._subagent_mode: SubagentTrainingMode = subagent_mode
        self._rollout_timeout = float(rollout_timeout)
        self._vf_env = vf_env
        self._vf_v1_task = vf_v1_task if vf_v1_task is not None else _vf_v1_task
        self._env_loader = env_loader

        self._last_trajectories: list[OnlineRLTrajectory] = []
        self._prompt_messages: list[dict[str, tp.Any]] = []
        self._messages: list[dict[str, tp.Any]] = []
        self._completion_messages: list[dict[str, tp.Any]] = []
        self._state: dict[str, tp.Any] = {}
        self._turn = 0
        self._closed = False

    @property
    def uses_tito_gateway(self) -> bool:
        """Whether this environment should execute via :class:`HarnessTITOGateway` in AgentFlow."""
        return self._rollout_mode in {"auto", "gateway"}

    @property
    def last_trajectories(self) -> list[OnlineRLTrajectory]:
        """TITO trajectory segments captured during the most recent gateway rollout."""
        return list(self._last_trajectories)

    @property
    def max_steps(self) -> int | None:
        if self._max_turns is not None:
            return int(self._max_turns)
        if self._vf_env is not None:
            mt = getattr(self._vf_env, "max_turns", None)
            if isinstance(mt, int) and mt > 0:
                return mt
        return None

    def _ensure_vf_env(self) -> tp.Any:
        if self._vf_env is None:
            self._vf_env = load_prime_environment(
                self._slug,
                env_args=self._env_args,
                version=self._version,
                auto_install=self._auto_install,
                install_timeout=self._install_timeout,
                env_loader=self._env_loader,
            )
        return self._vf_env

    def reset(self, seed: int | None = None) -> ResetResult:
        self._last_trajectories = []
        self._turn = 0
        self._closed = False
        try:
            vf_env = self._ensure_vf_env()
        except Exception as exc:
            return ResetResult(
                observation=str(self._prompt or ""),
                info={"env_error": True, "discard": True, "env_error_message": f"{type(exc).__name__}: {exc}"},
            )

        sys_prompt = getattr(vf_env, "system_prompt", None)
        self._prompt_messages = _normalize_prompt_messages(self._prompt, system_prompt=sys_prompt)
        self._messages = [dict(m) for m in self._prompt_messages]
        self._completion_messages = []
        self._state = {
            "prompt": self._prompt_messages,
            "answer": self._answer,
            "info": dict(self._info),
            "task": self._task_name,
            "seed": seed,
            "turn": 0,
        }

        setup_state = getattr(vf_env, "setup_state", None)
        if callable(setup_state):
            try:
                updated = _run_async(_maybe_await(setup_state(self._state)), timeout=self._rollout_timeout)
                if isinstance(updated, collections.abc.Mapping):
                    self._state = dict(updated)
            except Exception as exc:
                return ResetResult(
                    observation=str(self._prompt or ""),
                    info={"env_error": True, "discard": True, "env_error_message": f"{type(exc).__name__}: {exc}"},
                )

        obs: tp.Any = self._prompt_messages if isinstance(self._prompt, list) else self._prompt
        if not obs and self._prompt_messages:
            obs = self._prompt_messages[-1].get("content", "")
        return ResetResult(
            observation=obs,
            info={"prime_env": self._slug, "env_error": False},
        )

    def _step_via_gateway(self) -> StepResult:
        assert self._gateway is not None
        vf_env = self._ensure_vf_env()
        _ep_id, api_key = self._gateway.open_episode()
        base_url = getattr(self._gateway, "advertised_base_url_v1", None) or self._gateway.base_url_v1
        model_name = self._gateway.model_name
        infra_err: str | None = None
        reward = 0.0
        extra_info: dict[str, tp.Any] = {}

        async def _execute_episode() -> tuple[float, dict[str, tp.Any], str | None]:
            if callable(getattr(vf_env, "run_episode", None)) and callable(getattr(vf_env, "serving", None)):
                vf_task = self._vf_v1_task
                if vf_task is None:
                    task_cls = getattr(vf_env, "_task_cls", None)
                    if callable(task_cls):
                        vf_task = task_cls(
                            {
                                "prompt": self._prompt_messages if self._prompt_messages else self._prompt,
                                "answer": self._answer,
                                "info": self._info,
                            }
                        )
                return await _run_verifiers_v1_episode_via_gateway(
                    vf_env,
                    vf_task=vf_task,
                    base_url=base_url,
                    api_key=api_key,
                    model_name=model_name,
                    sampling_args=self._sampling_args,
                )

            client = _build_gateway_async_client(
                base_url=base_url,
                api_key=api_key,
                timeout=self._rollout_timeout,
            )
            try:
                return await _run_verifiers_rollout_via_gateway(
                    vf_env,
                    client=client,
                    model_name=model_name,
                    prompt=self._prompt_messages if self._prompt_messages else self._prompt,
                    answer=self._answer,
                    info=self._info,
                    task_name=self._task_name,
                    sampling_args=self._sampling_args,
                )
            finally:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    try:
                        await _maybe_await(close_fn())
                    except Exception:
                        pass

        try:
            reward, extra_info, infra_err = _run_async(_execute_episode(), timeout=self._rollout_timeout)
        except Exception as exc:
            infra_err = f"{type(exc).__name__}: {exc}"
        finally:
            trajs, gw_meta = self._gateway.finalize_episode(
                api_key,
                reward=0.0 if infra_err else float(reward),
                subagent_mode=self._subagent_mode,
            )
            self._last_trajectories = trajs

        if infra_err is not None:
            return StepResult(
                observation="",
                reward=0.0,
                terminated=True,
                truncated=False,
                info={
                    "prime_env": self._slug,
                    "env_error": True,
                    "discard": True,
                    "env_error_message": infra_err,
                    **extra_info,
                },
            )
        return StepResult(
            observation="",
            reward=float(reward),
            terminated=True,
            truncated=bool(extra_info.get("truncated", False)),
            info={
                "prime_env": self._slug,
                "env_error": False,
                "gateway_segments": gw_meta.get("segments", 0),
                **extra_info,
            },
        )

    def _is_multi_turn_vf_env(self, vf_env: tp.Any) -> bool:
        if self._max_turns == 1:
            return False
        env_resp = getattr(vf_env, "env_response", None)
        if not callable(env_resp):
            return False
        mt = getattr(vf_env, "max_turns", None)
        if isinstance(mt, int) and mt <= 1:
            return False
        # SingleTurnEnv inherits Environment (no interactive env_response or max_turns == 1).
        cls_name = type(vf_env).__name__.lower()
        if "singleturn" in cls_name and not (isinstance(mt, int) and mt > 1):
            return False
        return True

    def _score_current_trajectory(self, vf_env: tp.Any) -> tuple[float, dict[str, tp.Any]]:
        return _run_async(
            _score_with_verifiers_rubric(
                vf_env,
                prompt=self._prompt_messages,
                completion=self._completion_messages,
                answer=self._answer,
                state=self._state,
                task=self._task_name,
                info=self._info,
            ),
            timeout=self._rollout_timeout,
        )

    def grade_single_turn(self, completion: str) -> StepResult:
        """Score a single-turn completion directly against the Prime Hub rubric."""
        try:
            vf_env = self._ensure_vf_env()
            if not self._prompt_messages:
                sys_prompt = getattr(vf_env, "system_prompt", None)
                self._prompt_messages = _normalize_prompt_messages(self._prompt, system_prompt=sys_prompt)
            self._completion_messages = [{"role": "assistant", "content": str(completion)}]
            reward, metrics = self._score_current_trajectory(vf_env)
            return StepResult(
                observation="",
                reward=float(reward),
                terminated=True,
                truncated=False,
                info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
            )
        except Exception as exc:
            return StepResult(
                observation="",
                reward=0.0,
                terminated=True,
                truncated=False,
                info={
                    "prime_env": self._slug,
                    "env_error": True,
                    "discard": True,
                    "env_error_message": f"{type(exc).__name__}: {exc}",
                },
            )

    def step(self, action: str) -> StepResult:
        if self._gateway is not None and self._rollout_mode in {"auto", "gateway"}:
            return self._step_via_gateway()

        try:
            vf_env = self._ensure_vf_env()
            if not self._prompt_messages:
                self.reset()

            assistant_msg = {"role": "assistant", "content": str(action)}
            self._messages.append(assistant_msg)
            self._completion_messages.append(assistant_msg)
            self._turn += 1
            self._state["turn"] = self._turn
            self._state["completion"] = list(self._completion_messages)

            if not self._is_multi_turn_vf_env(vf_env):
                reward, metrics = self._score_current_trajectory(vf_env)
                return StepResult(
                    observation="",
                    reward=float(reward),
                    terminated=True,
                    truncated=False,
                    info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
                )

            # Check optional verifiers is_completed() predicate before stepping env_response.
            is_completed_fn = getattr(vf_env, "is_completed", None)
            if callable(is_completed_fn):
                done_now = bool(
                    _run_async(
                        _maybe_await(is_completed_fn(self._messages, self._state)),
                        timeout=self._rollout_timeout,
                    )
                )
                if done_now:
                    reward, metrics = self._score_current_trajectory(vf_env)
                    return StepResult(
                        observation="",
                        reward=float(reward),
                        terminated=True,
                        truncated=False,
                        info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
                    )

            max_t = self.max_steps
            if max_t is not None and self._turn >= max_t:
                reward, metrics = self._score_current_trajectory(vf_env)
                return StepResult(
                    observation="",
                    reward=float(reward),
                    terminated=False,
                    truncated=True,
                    info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
                )

            env_resp_fn = vf_env.env_response
            raw_resp = _run_async(
                _maybe_await(env_resp_fn(self._messages, self._state)),
                timeout=self._rollout_timeout,
            )
            if isinstance(raw_resp, tuple) and len(raw_resp) == 2:
                resp_payload, new_state = raw_resp
                if isinstance(new_state, collections.abc.Mapping):
                    self._state = dict(new_state)
            else:
                resp_payload = raw_resp

            resp_msgs, obs_text = _format_env_response_messages(resp_payload)
            if resp_msgs:
                self._messages.extend(resp_msgs)
                self._completion_messages.extend(resp_msgs)

            state_done = bool(
                self._state.get("done") or self._state.get("is_completed") or self._state.get("terminated")
            )
            if not state_done and callable(is_completed_fn):
                state_done = bool(
                    _run_async(
                        _maybe_await(is_completed_fn(self._messages, self._state)),
                        timeout=self._rollout_timeout,
                    )
                )
            if state_done or not resp_msgs:
                reward, metrics = self._score_current_trajectory(vf_env)
                return StepResult(
                    observation=obs_text,
                    reward=float(reward),
                    terminated=True,
                    truncated=False,
                    info={"prime_env": self._slug, "prime_metrics": metrics, "env_error": False},
                )

            return StepResult(
                observation=obs_text,
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"prime_env": self._slug, "turn": self._turn, "env_error": False},
            )
        except Exception as exc:
            return StepResult(
                observation="",
                reward=0.0,
                terminated=True,
                truncated=False,
                info={
                    "prime_env": self._slug,
                    "env_error": True,
                    "discard": True,
                    "env_error_message": f"{type(exc).__name__}: {exc}",
                },
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._vf_env is not None:
            cleanup = getattr(self._vf_env, "cleanup_state", None)
            if callable(cleanup):
                try:
                    _run_async(_maybe_await(cleanup(self._state)), timeout=10.0)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Plug-and-play dynamic multi-env Hub source & trainer bridge
# ---------------------------------------------------------------------------


class PrimeHubEnvironments(ShardedDataSource[dict[str, tp.Any]]):
    """Dynamic, plug-and-play Prime Intellect Environments Hub data source and trainer bridge.

    Pass Hub slugs directly and hand the resulting object straight to ``AgentFlowTrainer``,
    ``AgentFlowConfig(environment=...)``, ``GRPOTrainer`` / ``GSPOTrainer``, or
    :class:`~easydel.data.MixedShardedSource`::

        hub = PrimeHubEnvironments(
            envs=[
                "primeintellect/swe-rebench-v2",
                ("primeintellect/terminal-lego-15k", 0.4),
                PrimeHubEnvSpec("will/wordle@0.1.3", weight=0.2, env_args={"max_turns": 8}),
            ],
            auto_install=True,
        )
        trainer = AgentFlowTrainer(
            arguments=AgentFlowConfig(base_trainer_type="gspo", environment=hub),
            model=model,
            processing_class=tokenizer,
        )
    """

    def __init__(
        self,
        envs: (
            PrimeHubEnvSpec
            | str
            | collections.abc.Mapping[str, tp.Any]
            | collections.abc.Sequence[PrimeHubEnvSpec | str | tuple[str, float] | collections.abc.Mapping[str, tp.Any]]
        ),
        *,
        split: str = "train",
        auto_install: bool = True,
        install_timeout: float = 300.0,
        block_eval_benchmarks: bool = True,
        blocked_eval_envs: collections.abc.Collection[str] = DEFAULT_BLOCKED_EVAL_ENVS,
        rollout_mode: PrimeRolloutMode = "auto",
        max_turns: int | None = None,
        sampling_args: collections.abc.Mapping[str, tp.Any] | None = None,
        seed: int = 42,
        shuffle: bool = True,
        cycle: bool = True,
        max_tasks: int | None = None,
        difficulty_tracker: DifficultyTracker | None = None,
        task_filter: tp.Callable[[dict[str, tp.Any]], bool] | None = None,
        env_loader: tp.Callable[..., tp.Any] | None = None,
    ):
        self._split = str(split).strip().lower()
        self._auto_install = bool(auto_install)
        self._install_timeout = float(install_timeout)
        self._block_eval_benchmarks = bool(block_eval_benchmarks)
        self._blocked_eval_envs = frozenset(blocked_eval_envs)
        self._rollout_mode: PrimeRolloutMode = rollout_mode
        self._max_turns = int(max_turns) if max_turns is not None else None
        self._sampling_args = dict(sampling_args or {})
        self._seed = int(seed)
        self._shuffle = bool(shuffle)
        self._cycle = bool(cycle)
        self._max_tasks = int(max_tasks) if max_tasks is not None else None
        self._difficulty = difficulty_tracker
        self._task_filter = task_filter
        self._env_loader = env_loader

        self._lock = threading.RLock()
        self._specs: list[PrimeHubEnvSpec] = []
        self._loaded_envs: dict[str, tp.Any] = {}
        self._cached_rows: dict[str, list[dict[str, tp.Any]]] = {}
        self._emitted_per_env: dict[str, int] = {}

        if isinstance(envs, (PrimeHubEnvSpec, str, collections.abc.Mapping)):
            raw_list: list[tp.Any] = [envs]
        else:
            raw_list = list(envs)
        if not raw_list:
            raise ValueError("PrimeHubEnvironments requires at least one Hub environment specification.")
        for item in raw_list:
            self.add_env(item)

    @property
    def environment_name(self) -> str:
        """Human-readable identifier used for trainer logging and Eyvan tags."""
        with self._lock:
            if len(self._specs) == 1:
                return f"prime_hub:{self._specs[0].name}"
            return f"prime_hub({len(self._specs)})"

    @property
    def uses_tito_gateway(self) -> bool:
        """Whether episodes from this Hub source should use :class:`HarnessTITOGateway` in AgentFlow."""
        return self._rollout_mode in {"auto", "gateway"}

    @property
    def specs(self) -> tuple[PrimeHubEnvSpec, ...]:
        """Current ordered snapshot of configured :class:`PrimeHubEnvSpec` entries."""
        with self._lock:
            return tuple(self._specs)

    def list_envs(self) -> list[str]:
        """Return currently configured Prime Hub environment slugs."""
        with self._lock:
            return [s.full_name for s in self._specs]

    def add_env(
        self,
        env: PrimeHubEnvSpec | str | tuple[str, float] | collections.abc.Mapping[str, tp.Any],
    ) -> PrimeHubEnvSpec:
        """Dynamically add (or update) a Prime Hub environment in this mixture."""
        if isinstance(env, str):
            shorthand = parse_prime_hub_shorthand(env)
            if shorthand is not None:
                added: PrimeHubEnvSpec | None = None
                for sub_spec in shorthand:
                    added = self.add_env(sub_spec)
                assert added is not None
                return added
        spec = PrimeHubEnvSpec.from_any(
            env,
            default_split=self._split,
            default_rollout_mode=self._rollout_mode,
            default_max_turns=self._max_turns,
        )
        check_eval_contamination(
            spec.name,
            split=spec.split,
            block_eval_benchmarks=self._block_eval_benchmarks,
            blocked_names=self._blocked_eval_envs,
        )
        with self._lock:
            self._specs = [s for s in self._specs if s.name != spec.name]
            self._specs.append(spec)
            self._emitted_per_env.setdefault(spec.name, 0)
        return spec

    def remove_env(self, name: str) -> bool:
        """Remove a Hub environment by slug. Returns ``True`` if removed."""
        norm_name, _ = _normalize_slug_and_version(name)
        with self._lock:
            before = len(self._specs)
            self._specs = [s for s in self._specs if s.name != norm_name]
            self._loaded_envs.pop(norm_name, None)
            self._cached_rows.pop(norm_name, None)
            return len(self._specs) < before

    def set_weights(self, weights: collections.abc.Mapping[str, float]) -> None:
        """Update sampling weights dynamically across configured Hub environments."""
        with self._lock:
            updated: list[PrimeHubEnvSpec] = []
            for spec in self._specs:
                new_w = weights.get(spec.name, weights.get(spec.full_name))
                if new_w is not None:
                    updated.append(dataclasses.replace(spec, weight=float(new_w)))
                else:
                    updated.append(spec)
            self._specs = updated

    def _get_spec(self, slug: str) -> PrimeHubEnvSpec | None:
        norm_slug, _ = _normalize_slug_and_version(slug)
        with self._lock:
            for spec in self._specs:
                if spec.name == norm_slug:
                    return spec
        return None

    def _load_spec_env(self, spec: PrimeHubEnvSpec) -> tp.Any:
        with self._lock:
            existing = self._loaded_envs.get(spec.name)
            if existing is not None:
                return existing
        vf_env = load_prime_environment(
            spec.name,
            env_args=spec.env_args,
            version=spec.version,
            auto_install=self._auto_install,
            install_timeout=self._install_timeout,
            env_loader=self._env_loader,
        )
        with self._lock:
            self._loaded_envs[spec.name] = vf_env
        return vf_env

    def _load_spec_rows(self, spec: PrimeHubEnvSpec) -> list[dict[str, tp.Any]]:
        with self._lock:
            cached = self._cached_rows.get(spec.name)
            if cached is not None:
                return cached
        vf_env = self._load_spec_env(spec)
        raw_rows = _extract_vf_dataset(vf_env, split=spec.split, max_examples=spec.max_examples)
        normalized: list[dict[str, tp.Any]] = []
        for idx, row in enumerate(raw_rows):
            prompt_val = row.get("prompt", row.get("question", row.get("problem_statement", "")))
            task_id = str(row.get("task_id") or row.get("id") or f"{spec.name}:{spec.split}:{idx}")
            info_val = row.get("info")
            if isinstance(info_val, str):
                try:
                    parsed = json.loads(info_val)
                    info_dict = parsed if isinstance(parsed, dict) else {"raw_info": info_val}
                except Exception:
                    info_dict = {"raw_info": info_val}
            elif isinstance(info_val, collections.abc.Mapping):
                info_dict = dict(info_val)
            else:
                info_dict = {}

            item: dict[str, tp.Any] = {
                **row,
                "environment": "prime_hub",
                "prime_env": spec.name,
                "prime_env_version": spec.version,
                "prime_env_args": dict(spec.env_args),
                "prime_rollout_mode": spec.rollout_mode,
                "prime_split": spec.split,
                "task_id": task_id,
                "prompt": prompt_val,
                "answer": row.get("answer", ""),
                "info": info_dict,
                "task": str(row.get("task") or spec.name),
                "__source__": spec.name,
            }
            if self._task_filter is not None and not self._task_filter(item):
                continue
            normalized.append(item)
        with self._lock:
            self._cached_rows[spec.name] = normalized
        return normalized

    # -- ShardedDataSource protocol -------------------------------------------

    @property
    def shard_names(self) -> collections.abc.Sequence[str]:
        with self._lock:
            return tuple(f"prime_hub:{spec.name}" for spec in self._specs)

    def num_shards(self) -> int:
        with self._lock:
            return len(self._specs)

    def get_shard_info(self, shard_name: str) -> ShardInfo | None:
        names = list(self.shard_names)
        if shard_name not in names:
            return None
        idx = names.index(shard_name)
        spec = self.specs[idx]
        cached = self._cached_rows.get(spec.name)
        num_rows = len(cached) if cached is not None else spec.max_examples
        return ShardInfo(shard_id=idx, shard_name=shard_name, num_rows=num_rows)

    def open_shard(self, shard_name: str) -> collections.abc.Iterator[dict[str, tp.Any]]:
        prefix = "prime_hub:"
        slug = shard_name[len(prefix) :] if shard_name.startswith(prefix) else shard_name
        spec = self._get_spec(slug)
        if spec is None:
            raise KeyError(f"Unknown Prime Hub shard {shard_name!r}; available: {list(self.shard_names)}")
        rows = list(self._load_spec_rows(spec))
        if not rows:
            return
        rng = random.Random(self._seed ^ hash(spec.name))
        emitted = 0
        while True:
            order = list(range(len(rows)))
            if self._shuffle:
                rng.shuffle(order)
            yielded_in_pass = 0
            for idx in order:
                row = rows[idx]
                if self._difficulty is not None and not self._difficulty.is_admissible(str(row["task_id"])):
                    continue
                yield dict(row)
                emitted += 1
                yielded_in_pass += 1
                with self._lock:
                    self._emitted_per_env[spec.name] = self._emitted_per_env.get(spec.name, 0) + 1
                if self._max_tasks is not None and emitted >= self._max_tasks:
                    return
            if not self._cycle or yielded_in_pass == 0:
                return

    def __iter__(self) -> collections.abc.Iterator[dict[str, tp.Any]]:
        """Yield weighted, deterministically mixed task rows across all configured Prime Hub envs."""
        with self._lock:
            active_specs = list(self._specs)
        if not active_specs:
            return

        rng = random.Random(self._seed)
        pools: dict[str, list[dict[str, tp.Any]]] = {}
        cursors: dict[str, int] = {}
        for spec in active_specs:
            rows = list(self._load_spec_rows(spec))
            if self._shuffle:
                rng.shuffle(rows)
            if rows:
                pools[spec.name] = rows
                cursors[spec.name] = 0

        if not pools:
            return

        emitted = 0
        exhausted: set[str] = set()
        while True:
            with self._lock:
                live_specs = [s for s in self._specs if s.name not in exhausted]
                # Lazily hydrate any environment dynamically added mid-stream.
                for s in live_specs:
                    if s.name not in pools:
                        new_rows = list(self._load_spec_rows(s))
                        if self._shuffle:
                            rng.shuffle(new_rows)
                        if new_rows:
                            pools[s.name] = new_rows
                            cursors[s.name] = 0
                        else:
                            exhausted.add(s.name)
                live_specs = [s for s in live_specs if s.name in pools and s.name not in exhausted]

            if not live_specs:
                return

            weights = [s.weight for s in live_specs]
            chosen = rng.choices(live_specs, weights=weights, k=1)[0]
            pool = pools[chosen.name]

            found_row: dict[str, tp.Any] | None = None
            attempts = 0
            while attempts < len(pool):
                cur = cursors[chosen.name]
                if cur >= len(pool):
                    if not self._cycle:
                        exhausted.add(chosen.name)
                        break
                    if self._shuffle:
                        rng.shuffle(pool)
                    cur = 0
                candidate = pool[cur]
                cursors[chosen.name] = cur + 1
                attempts += 1
                if self._difficulty is not None and not self._difficulty.is_admissible(str(candidate["task_id"])):
                    continue
                found_row = candidate
                break

            if found_row is None:
                exhausted.add(chosen.name)
                continue

            yield dict(found_row)
            emitted += 1
            with self._lock:
                self._emitted_per_env[chosen.name] = self._emitted_per_env.get(chosen.name, 0) + 1
            if self._max_tasks is not None and emitted >= self._max_tasks:
                return

    # -- Trainer & Factory bridges --------------------------------------------

    def make_environment(
        self,
        task: collections.abc.Mapping[str, tp.Any] | None = None,
        **overrides: tp.Any,
    ) -> PrimeVerifiersEnvironment:
        """Instantiate a :class:`PrimeVerifiersEnvironment` for one task row."""
        row = dict(task) if task is not None else {}
        row.update(overrides)
        slug = str(row.get("prime_env") or self.specs[0].name)
        spec = self._get_spec(slug) or PrimeHubEnvSpec.from_any(
            slug,
            default_split=self._split,
            default_rollout_mode=self._rollout_mode,
            default_max_turns=self._max_turns,
        )
        vf_env = self._load_spec_env(spec)
        eff_mode = tp.cast(
            PrimeRolloutMode,
            row.get("rollout_mode") or row.get("prime_rollout_mode") or spec.rollout_mode,
        )
        eff_sampling = {**self._sampling_args, **spec.sampling_args, **dict(row.get("sampling_args") or {})}
        return PrimeVerifiersEnvironment(
            prime_env=spec,
            prompt=row.get("prompt", ""),
            answer=row.get("answer", ""),
            info=row.get("info") if isinstance(row.get("info"), collections.abc.Mapping) else {},
            task=str(row.get("task") or spec.name),
            rollout_mode=eff_mode,
            sampling_args=eff_sampling,
            max_turns=row.get("max_turns", spec.max_turns or self._max_turns),
            auto_install=self._auto_install,
            install_timeout=self._install_timeout,
            block_eval_benchmarks=self._block_eval_benchmarks,
            split=spec.split,
            gateway=row.get("gateway"),
            vf_env=vf_env,
            vf_v1_task=row.get("_vf_v1_task"),
            env_loader=self._env_loader,
        )

    def as_factory(self, **defaults: tp.Any) -> tp.Callable[..., PrimeVerifiersEnvironment]:
        """Return a trainer-compatible ``environment_factory(**task)`` callable."""
        base_defaults = dict(defaults)

        def _factory(
            task: collections.abc.Mapping[str, tp.Any] | None = None, **kwargs: tp.Any
        ) -> PrimeVerifiersEnvironment:
            merged = {**base_defaults, **(dict(task) if task else {}), **kwargs}
            return self.make_environment(merged)

        _factory.environment_name = self.environment_name  # type: ignore[attr-defined]
        _factory.uses_tito_gateway = self.uses_tito_gateway  # type: ignore[attr-defined]
        _factory.prime_hub_source = self  # type: ignore[attr-defined]
        return _factory

    def as_reward_fn(self, *, max_workers: int = 16, **defaults: tp.Any) -> tp.Callable[..., list[float | None]]:
        """Return a GRPO/GSPO/RLVR-compatible ``reward_funcs`` callable backed by this Hub mixture."""
        from .auto import make_environment_reward_fn

        return make_environment_reward_fn(
            "prime_hub",
            max_workers=max_workers,
            auto_install=self._auto_install,
            block_eval_benchmarks=self._block_eval_benchmarks,
            rollout_mode="step",
            env_loader=self._env_loader,
            **defaults,
        )

    def preview(self, n: int = 2) -> dict[str, list[dict[str, tp.Any]]]:
        """Inspect up to ``n`` normalized sample tasks per configured Hub environment."""
        out: dict[str, list[dict[str, tp.Any]]] = {}
        for spec in self.specs:
            rows = self._load_spec_rows(spec)
            out[spec.name] = [dict(r) for r in rows[: max(0, int(n))]]
        return out

    def stats(self) -> dict[str, tp.Any]:
        """Return current weights, loaded counts, emitted counts, and difficulty tracker stats."""
        with self._lock:
            out: dict[str, tp.Any] = {
                "envs": [
                    {
                        "name": spec.full_name,
                        "weight": spec.weight,
                        "split": spec.split,
                        "loaded_rows": len(self._cached_rows.get(spec.name, ())),
                        "emitted": self._emitted_per_env.get(spec.name, 0),
                    }
                    for spec in self._specs
                ],
                "rollout_mode": self._rollout_mode,
                "block_eval_benchmarks": self._block_eval_benchmarks,
            }
        if self._difficulty is not None:
            out["difficulty"] = self._difficulty.summary()
        return out

    def to_config(self) -> dict[str, tp.Any]:
        """Serialize this Hub mixture into a JSON/YAML-safe dictionary (for configs & checkpoints)."""
        with self._lock:
            cfg: dict[str, tp.Any] = {
                "type": "prime_hub",
                "envs": [spec.to_dict() for spec in self._specs],
                "split": self._split,
                "auto_install": self._auto_install,
                "install_timeout": self._install_timeout,
                "block_eval_benchmarks": self._block_eval_benchmarks,
                "rollout_mode": self._rollout_mode,
                "seed": self._seed,
                "shuffle": self._shuffle,
                "cycle": self._cycle,
            }
            if self._max_turns is not None:
                cfg["max_turns"] = self._max_turns
            if self._max_tasks is not None:
                cfg["max_tasks"] = self._max_tasks
            if self._sampling_args:
                cfg["sampling_args"] = dict(self._sampling_args)
            return cfg

    @classmethod
    def from_config(
        cls,
        config: PrimeHubEnvironments
        | PrimeHubEnvSpec
        | str
        | collections.abc.Mapping[str, tp.Any]
        | collections.abc.Sequence[tp.Any],
        **overrides: tp.Any,
    ) -> PrimeHubEnvironments:
        """Reconstruct a :class:`PrimeHubEnvironments` from a dict/YAML config, shorthand string, or list."""
        if isinstance(config, cls):
            return config
        if isinstance(config, PrimeHubEnvSpec):
            return cls(envs=[config], **overrides)
        if isinstance(config, str):
            parsed = parse_prime_hub_shorthand(config)
            if parsed is not None:
                return cls(envs=parsed, **overrides)
            return cls(envs=[config], **overrides)
        if isinstance(config, collections.abc.Mapping):
            payload = dict(config)
            payload.pop("type", None)
            payload.pop("name", None) if "envs" in payload or "prime_hub_envs" in payload else None
            envs = payload.pop("envs", None)
            if envs is None:
                envs = payload.pop("prime_hub_envs", None)
            if envs is None and "name" in payload:
                envs = [payload]
                payload = {}
            if envs is None:
                raise ValueError(f"Prime Hub config mapping must contain 'envs' or 'name'; got {config!r}.")
            payload.update(overrides)
            return cls(envs=envs, **payload)
        if isinstance(config, collections.abc.Sequence):
            return cls(envs=config, **overrides)
        raise TypeError(f"Cannot build PrimeHubEnvironments from {type(config).__name__}.")


__all__ = (
    "DEFAULT_BLOCKED_EVAL_ENVS",
    "PrimeHubEnvSpec",
    "PrimeHubEnvironments",
    "PrimeRolloutMode",
    "PrimeVerifiersEnvironment",
    "check_eval_contamination",
    "clear_prime_environment_cache",
    "install_prime_environment",
    "is_prime_hub_spec",
    "load_prime_environment",
    "parse_prime_hub_shorthand",
)
